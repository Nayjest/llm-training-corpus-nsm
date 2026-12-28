"""Parallel attention and SwiGLU with a distinct, locally registered HF format.

Use from_native() before constructing the optimizer. Reopen a trained model
with ParallelForCausalLM.from_pretrained() or import this module before Auto.
"""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from training.packed import _check


class ParallelConfig(Qwen3Config):
    model_type = "nsm_parallel"
    base_model_tp_plan = {}
    tie_word_embeddings: bool = True

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        if config_dict.get("model_type", cls.model_type) != cls.model_type:
            raise ValueError("Parallel checkpoints require model_type nsm_parallel")
        return super().from_dict(config_dict, **kwargs)


class _Phases(nn.Module):
    """Keep the original FP32 phase calculation, including under autocast."""

    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.head_dim
        self.theta = cfg.rope_parameters["rope_theta"]

    def forward(self, hidden_states, position_ids):
        i = torch.arange(0, self.dim, 2, device=position_ids.device, dtype=torch.float32)
        phase = position_ids[:, :, None, None].float() * self.theta ** (-i / self.dim)
        return phase.cos(), phase.sin()


@torch.no_grad()
def _norm(source, eps):
    weight = source.weight
    norm = nn.RMSNorm(weight.numel(), eps=eps, device=weight.device, dtype=weight.dtype)
    norm.weight.copy_(weight)
    return norm


class ParallelBlock(nn.Module):
    """One shared input norm, one input matrix and one output matrix."""

    def __init__(self, cfg, index, layer):
        super().__init__()
        self.index = index
        self.heads, self.dim, self.dropout = cfg.num_attention_heads, cfg.head_dim, cfg.attention_dropout
        self.norm = _norm(layer.input_layernorm, cfg.rms_norm_eps)
        self.qk_norm = nn.RMSNorm(self.dim, eps=cfg.rms_norm_eps, elementwise_affine=False)
        attn, mlp = layer.self_attn, layer.mlp
        self.qk_gain = nn.Parameter(torch.cat((attn.q_norm.weight, attn.k_norm.weight)))
        projections = (attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj)
        self.input_weight = nn.Parameter(torch.cat([p.weight for p in projections]))
        self.output_weight = nn.Parameter(torch.cat((attn.o_proj.weight, mlp.down_proj.weight), dim=1))

    def forward(self, hidden_states, attention_mask, position_embeddings, past_key_values=None, **kwargs):
        x = hidden_states
        batch, length, width = x.shape
        fused = F.linear(self.norm(x), self.input_weight)
        qkv, gate_up = fused.split((3 * width, fused.size(-1) - 3 * width), dim=-1)
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = F.silu(gate) * up

        qk, v = qkv.view(batch, length, 3 * self.heads, self.dim).split((2 * self.heads, self.heads), dim=2)
        qk = self.qk_norm(qk).unflatten(2, (2, self.heads))
        qk = (qk * self.qk_gain.view(2, 1, self.dim)).flatten(2, 3)
        cos, sin = position_embeddings
        a, b = qk.chunk(2, dim=-1)
        rotated = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
        q, k = rotated.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        v = v.transpose(1, 2)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.index)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, is_causal=attention_mask is None and length > 1,
            dropout_p=self.dropout if self.training else 0.)
        combined = torch.cat((y.transpose(1, 2).reshape(batch, length, width), hidden), dim=-1)
        return x + F.linear(combined, self.output_weight)


class ParallelForCausalLM(Qwen3ForCausalLM):
    """Retain the Transformers mask, cache, loss, generation and checkpoint APIs."""

    config_class = ParallelConfig
    _no_split_modules = ["ParallelBlock"]
    _supports_flash_attn = False
    _supports_flex_attn = False
    supports_gradient_checkpointing = False

    @torch.no_grad()
    def __init__(self, config, *, _source=None):
        if not isinstance(config, ParallelConfig) or not config.tie_word_embeddings:
            raise ValueError("Expected a tied ParallelConfig")
        super().__init__(config)
        _check(config)
        source = self.model if _source is None else _source.model
        if _source is not None:
            weight = source.embed_tokens.weight
            self.to(device=weight.device, dtype=weight.dtype)
            self.tie_weights()
            self.model.embed_tokens.weight.copy_(weight)
            self.generation_config = deepcopy(_source.generation_config)
        # Replace one block at a time to release the temporary serial weights.
        for i in range(config.num_hidden_layers):
            self.model.layers[i] = ParallelBlock(config, i, source.layers[i])
        self.model.rotary_emb = _Phases(config)
        self.model.norm = _norm(source.norm, config.rms_norm_eps)


def from_native(native: Qwen3ForCausalLM) -> ParallelForCausalLM:
    """Start from the same random matrices as a fresh unscaled Qwen3 control."""
    if type(native) is not Qwen3ForCausalLM:
        raise TypeError("Expected a native Qwen3ForCausalLM")
    _check(native.config)
    if not native.config.tie_word_embeddings or getattr(native, "training_logit_scale", 1.) != 1.:
        raise ValueError("Parallel initialization requires tied weights and logit scale 1")
    values = native.config.to_dict()
    values.update(model_type=ParallelConfig.model_type, architectures=["ParallelForCausalLM"])
    cfg = ParallelConfig.from_dict(values, attn_implementation="sdpa")
    with torch.random.fork_rng(devices=[]):
        return ParallelForCausalLM(cfg, _source=native).train(native.training)


AutoConfig.register(ParallelConfig.model_type, ParallelConfig)
AutoModelForCausalLM.register(ParallelConfig, ParallelForCausalLM)
