"""An opt-in value-residual decoder with the repository's tied Qwen3 initialization.

Each layer after the first learns one interpolation coefficient for its own
and the first layer's values. Removing one final SwiGLU neuron keeps the
parameter count within the original budget. These weights have their own
checkpoint type and need the ValueForCausalLM loader.
"""

from __future__ import annotations

from copy import copy, deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from training.packed import PackedBlock, PackedForCausalLM


class ValueConfig(PreTrainedConfig):
    model_type = "nsm_value"
    vocab_size: int = 8192
    hidden_size: int = 256
    intermediate_size: int = 768
    num_hidden_layers: int = 8
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    head_dim: int = 64
    max_position_embeddings: int = 512
    rope_theta: float = 10000.
    rms_norm_eps: float = 1e-6
    initializer_range: float = .02
    attention_dropout: float = 0.
    tie_word_embeddings: bool = True
    use_cache: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 0
    pad_token_id: int = 0
    logit_scale: float = 1.
    value_residual: bool = True

    def __post_init__(self, **kwargs):
        if self.num_attention_heads != self.num_key_value_heads:
            raise ValueError("Value requires full multi-head attention")
        if self.hidden_size != self.num_attention_heads * self.head_dim or self.head_dim % 2:
            raise ValueError("Value requires an even head_dim and hidden_size = heads * head_dim")
        if self.num_hidden_layers < 2 or self.intermediate_size < 2 or not self.tie_word_embeddings:
            raise ValueError("Value requires at least two blocks, a reducible FFN and tied embeddings")
        if self.logit_scale != 1. or not self.value_residual:
            raise ValueError("Value requires logit_scale=1 and value_residual=true")
        super().__post_init__(**kwargs)


def _rotary(position_ids, dim, theta):
    """Match the training run's float32 phase calculation for both full and cached inputs."""
    i = torch.arange(0, dim, 2, device=position_ids.device, dtype=torch.float32)
    phase = position_ids[:, :, None, None].float() * theta ** (-i / dim)
    return phase.cos(), phase.sin()


class ValueBlock(PackedBlock):
    def __init__(self, cfg, index):
        if index == cfg.num_hidden_layers - 1:
            cfg = copy(cfg)
            cfg.intermediate_size -= 1
        super().__init__(cfg, index)
        self.mix = nn.Parameter(torch.tensor(.5)) if index else None

    def forward(self, x, phases, mask, cache, first_v):
        batch, length, width = x.shape
        projected = self.qkv(self.attn_norm(x)).view(batch, length, 3 * self.heads, self.dim)
        qk, v = projected.split((2 * self.heads, self.heads), dim=2)
        qk = self.qk_norm(qk).unflatten(2, (2, self.heads))
        qk = (qk * self.qk_gain.view(2, 1, self.dim)).flatten(2, 3)
        cos, sin = phases
        a, b = qk.chunk(2, dim=-1)
        qk = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
        q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        # Interpolate this call's new tokens only. Each cache slot already
        # contains that layer's mixed values for the previous tokens.
        if self.mix is None:
            first_v = v
        else:
            v = torch.lerp(v, first_v, self.mix.to(v.dtype))
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
            dropout_p=self.dropout if self.training else 0.)
        x = x + self.out(y.transpose(1, 2).reshape(batch, length, width))
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up), first_v


class ValueDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id)
        self.layers = nn.ModuleList(ValueBlock(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        cfg = self.config
        if use_cache is None:
            use_cache = cfg.use_cache
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=cfg)
        if position_ids is None:
            start = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(x.size(1), device=x.device)[None, :] + start
        mask = create_causal_mask(cfg, x, attention_mask, past_key_values, position_ids)
        phases = _rotary(position_ids, cfg.head_dim, cfg.rope_theta)
        first_v = None
        for block in self.layers:
            x, first_v = block(x, phases, mask, past_key_values, first_v)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x) * cfg.logit_scale,
                                       past_key_values=past_key_values if use_cache else None)


class ValueForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = ValueConfig
    base_model_prefix = "model"
    _supports_sdpa = True
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        if not isinstance(config, ValueConfig):
            raise TypeError("ValueForCausalLM expects a ValueConfig")
        super().__init__(config)
        self.model = ValueDecoder(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        """Refuse a different architecture instead of returning partially initialized weights."""
        return_info = kwargs.pop("output_loading_info", False)
        model, info = super().from_pretrained(*args, output_loading_info=True, **kwargs)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
            if info.get(key):
                raise ValueError(f"Incompatible Value checkpoint ({key}): {info[key]}")
        return (model, info) if return_info else model

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        out = self.model(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache)
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, keep, :])
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        return CausalLMOutputWithPast(logits=logits, loss=loss, past_key_values=out.past_key_values)


@torch.no_grad()
def from_native(native: Qwen3ForCausalLM) -> ValueForCausalLM:
    """Copy an unscaled native initialization before creating the optimizer."""
    if not isinstance(native, Qwen3ForCausalLM) or isinstance(native, PackedForCausalLM):
        raise TypeError("Value initialization expects a native Qwen3ForCausalLM")
    c = native.config
    if getattr(native, "training_logit_scale", 1.) != 1.:
        raise ValueError("Value requires logit_scale=1")
    if (c.attention_bias or c.hidden_act != "silu" or c.rope_parameters.get("rope_type") != "default"
            or any(t != "full_attention" for t in c.layer_types)):
        raise ValueError("Value requires full default RoPE, bias-free projections and SiLU")
    cfg = ValueConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden_size, num_hidden_layers=c.num_hidden_layers,
        num_attention_heads=c.num_attention_heads, num_key_value_heads=c.num_key_value_heads, head_dim=c.head_dim,
        intermediate_size=c.intermediate_size, max_position_embeddings=c.max_position_embeddings,
        rope_theta=c.rope_parameters["rope_theta"], tie_word_embeddings=c.tie_word_embeddings,
        rms_norm_eps=c.rms_norm_eps, initializer_range=c.initializer_range, attention_dropout=c.attention_dropout,
        bos_token_id=c.bos_token_id, eos_token_id=c.eos_token_id, pad_token_id=c.pad_token_id,
        use_cache=c.use_cache, attn_implementation="sdpa")
    embedding = native.model.embed_tokens.weight
    model = ValueForCausalLM(cfg).to(device=embedding.device, dtype=embedding.dtype)
    model.generation_config = deepcopy(native.generation_config)
    model.model.embed_tokens.weight.copy_(embedding)
    model.model.norm.weight.copy_(native.model.norm.weight)
    for block, layer in zip(model.model.layers, native.model.layers, strict=True):
        for target, source in block.weights(layer):
            # Only the last FFN's gate, up and down matrices need trimming.
            if source.shape != target.shape:
                source = source[:target.size(0), :target.size(1)]
            target.copy_(source)
    return model.train(native.training)
