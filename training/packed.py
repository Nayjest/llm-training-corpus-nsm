"""Packed training layout for the project's full-attention Qwen3 decoders.

The outer Qwen3 model supplies RoPE phases, attention masks, loss and generation.
Each block issues one QKV projection and one gate/up projection. The Q and K
gains remain independent and rank one so AdamW does not decay them.
"""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM


def _check(cfg: Qwen3Config) -> None:
    if (cfg.num_attention_heads != cfg.num_key_value_heads or cfg.head_dim % 2
            or cfg.num_attention_heads * cfg.head_dim != cfg.hidden_size):
        raise ValueError("Packing requires full multi-head attention with even head_dim and heads * head_dim = width")
    if (cfg._attn_implementation != "sdpa" or cfg.attention_bias or cfg.hidden_act != "silu"
            or any(t != "full_attention" for t in cfg.layer_types)
            or cfg.rope_parameters.get("rope_type") != "default"):
        raise ValueError("Packing requires SDPA, full default RoPE, bias-free projections and SiLU")


class PackedBlock(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.index = index
        self.heads, self.dim = cfg.num_attention_heads, cfg.head_dim
        self.dropout = cfg.attention_dropout
        width, ffn = cfg.hidden_size, cfg.intermediate_size
        self.attn_norm = nn.RMSNorm(width, eps=cfg.rms_norm_eps)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.qk_norm = nn.RMSNorm(self.dim, eps=cfg.rms_norm_eps, elementwise_affine=False)
        self.qk_gain = nn.Parameter(torch.ones(2 * self.dim))
        self.out = nn.Linear(width, width, bias=False)
        self.ffn_norm = nn.RMSNorm(width, eps=cfg.rms_norm_eps)
        self.gate_up = nn.Linear(width, 2 * ffn, bias=False)
        self.down = nn.Linear(ffn, width, bias=False)

    def forward(self, hidden_states, attention_mask, position_embeddings, past_key_values=None, **kwargs):
        x = hidden_states
        batch, length, width = x.shape
        projected = self.qkv(self.attn_norm(x)).view(batch, length, 3 * self.heads, self.dim)
        qk, v = projected.split((2 * self.heads, self.heads), dim=2)
        qk = self.qk_norm(qk).unflatten(2, (2, self.heads))
        qk = (qk * self.qk_gain.view(2, 1, self.dim)).flatten(2, 3)
        # Default Qwen3 RoPE repeats each phase over the two feature halves.
        cos, sin = (p[..., :self.dim // 2].unsqueeze(2) for p in position_embeddings)
        a, b = qk.chunk(2, dim=-1)
        qk = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
        q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        v = v.transpose(1, 2)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.index)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, is_causal=attention_mask is None and length > 1,
            dropout_p=self.dropout if self.training else 0.)
        x = x + self.out(y.transpose(1, 2).reshape(batch, length, width))
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)

    def weights(self, layer):
        """Pair views in the training layout with their native Qwen3 counterparts."""
        attn, mlp = layer.self_attn, layer.mlp
        yield self.attn_norm.weight, layer.input_layernorm.weight
        yield self.ffn_norm.weight, layer.post_attention_layernorm.weight
        yield self.out.weight, attn.o_proj.weight
        yield self.down.weight, mlp.down_proj.weight
        yield from zip(self.qk_gain.chunk(2), (attn.q_norm.weight, attn.k_norm.weight), strict=True)
        yield from zip(self.qkv.weight.chunk(3), (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight),
                       strict=True)
        yield from zip(self.gate_up.weight.chunk(2), (mlp.gate_proj.weight, mlp.up_proj.weight), strict=True)


class PackedForCausalLM(Qwen3ForCausalLM):
    """Use pack() to start from the native initialization or a loaded model."""

    def __init__(self, config):
        super().__init__(config)
        _check(config)
        self.model.layers = nn.ModuleList(PackedBlock(config, i) for i in range(config.num_hidden_layers))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        """Read a native export before packing its split keys. The saved gain stays folded."""
        loaded = Qwen3ForCausalLM.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        if isinstance(loaded, tuple):
            native, info = loaded
            return pack(native), info
        return pack(loaded)

    def save_pretrained(self, save_directory, **kwargs):
        """Even direct HF saves produce a native checkpoint with the readout gain folded."""
        if "state_dict" in kwargs:
            raise ValueError("Use training.model.export for packed models with a custom readout")
        native = unpack(self)
        scale = getattr(native, "training_logit_scale", 1.)
        state = native.state_dict()
        if scale != 1.:
            state["model.norm.weight"] = state["model.norm.weight"] * scale
        native.save_pretrained(save_directory, state_dict=state, **kwargs)


def _weights(packed, native):
    yield packed.model.embed_tokens.weight, native.model.embed_tokens.weight
    if not native.config.tie_word_embeddings:
        yield packed.lm_head.weight, native.lm_head.weight
    yield packed.model.norm.weight, native.model.norm.weight
    for block, layer in zip(packed.model.layers, native.model.layers, strict=True):
        yield from block.weights(layer)


def _empty_like(source, cls):
    from training.model import scale_readout

    # Converting or exporting weights should never perturb training's random stream.
    with torch.random.fork_rng(devices=[]):
        model = cls(deepcopy(source.config))
    w = source.model.embed_tokens.weight
    model.to(device=w.device, dtype=w.dtype)
    model.generation_config = deepcopy(source.generation_config)
    scale_readout(model, {"logit_scale": getattr(source, "training_logit_scale", 1.)})
    return model.train(source.training)


@torch.no_grad()
def pack(native: Qwen3ForCausalLM) -> PackedForCausalLM:
    """Copy a native model before constructing its optimizer."""
    if not isinstance(native, Qwen3ForCausalLM) or isinstance(native, PackedForCausalLM):
        raise TypeError("pack expects a native Qwen3ForCausalLM")
    _check(native.config)
    model = _empty_like(native, PackedForCausalLM)
    for target, source in _weights(model, native):
        target.copy_(source)
    return model


@torch.no_grad()
def unpack(model: PackedForCausalLM) -> Qwen3ForCausalLM:
    """Return an independent native model. The training readout hook remains active."""
    if not isinstance(model, PackedForCausalLM):
        raise TypeError("unpack expects a PackedForCausalLM")
    native = _empty_like(model, Qwen3ForCausalLM)
    for source, target in _weights(model, native):
        target.copy_(source)
    return native
