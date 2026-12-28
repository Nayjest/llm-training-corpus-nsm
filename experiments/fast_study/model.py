"""Packed Qwen3 decoder with first-layer value residuals, as in the 0.20.0 pilot."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from training.model import build as build_qwen
from training.model import config_of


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
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = True
    use_cache: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 0
    pad_token_id: int = 0
    logit_scale: float = 4.
    value_residual: bool = True

    def __post_init__(self, **kwargs):
        if self.num_attention_heads != self.num_key_value_heads:
            raise ValueError("This decoder uses full multi-head attention")
        if self.hidden_size != self.num_attention_heads * self.head_dim or self.head_dim % 2:
            raise ValueError("Expected an even head_dim and hidden_size = heads * head_dim")
        if self.num_hidden_layers < 2 or self.intermediate_size < 2 or not self.tie_word_embeddings:
            raise ValueError("Value mixing requires at least two blocks and tied input and output")
        if not math.isfinite(self.logit_scale) or self.logit_scale <= 0:
            raise ValueError("logit_scale must be positive and finite")
        super().__post_init__(**kwargs)


def rotary(position_ids, dim, theta):
    """Compute one set of phases for all layers, including during cached decoding."""
    i = torch.arange(0, dim, 2, device=position_ids.device, dtype=torch.float32)
    phase = position_ids[:, :, None, None].float() * theta ** (-i / dim)
    return phase.cos(), phase.sin()


class Block(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        d, f = cfg.hidden_size, cfg.intermediate_size
        # One less neuron in the final FFN pays for all the learned scalars.
        if cfg.value_residual and index == cfg.num_hidden_layers - 1:
            f -= 1
        self.heads, self.dim = cfg.num_attention_heads, cfg.head_dim
        self.dropout = cfg.attention_dropout
        self.attn_norm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qk_norm = nn.RMSNorm(self.dim, eps=cfg.rms_norm_eps, elementwise_affine=False)
        # A flat parameter keeps both headwise gains in the no-decay group.
        self.qk_gain = nn.Parameter(torch.ones(2 * self.dim))
        self.out = nn.Linear(d, d, bias=False)
        self.ffn_norm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.gate_up = nn.Linear(d, 2 * f, bias=False)
        self.down = nn.Linear(f, d, bias=False)
        self.mix = nn.Parameter(torch.tensor(.5)) if cfg.value_residual and index else None
        self.mix_scale = 1.

    def forward(self, x, phases, mask, cache, depth, first_v):
        batch, length, width = x.shape
        z = self.attn_norm(x)
        projected = self.qkv(z).view(batch, length, 3 * self.heads, self.dim)
        qk, v = projected.split((2 * self.heads, self.heads), dim=2)
        qk = self.qk_norm(qk).unflatten(2, (2, self.heads))
        qk = (qk * self.qk_gain.view(2, 1, self.dim)).flatten(2, 3)
        cos, sin = phases
        a, b = qk.chunk(2, dim=-1)
        qk = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
        q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        if first_v is None:
            first_v = v
        elif self.mix is not None:
            mix = self.mix if self.mix_scale == 1. else self.mix * self.mix_scale
            v = torch.lerp(v, first_v, mix.to(v.dtype))
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, depth)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
                                           dropout_p=self.dropout if self.training else 0.)
        y = y.transpose(1, 2)
        x = x + self.out(y.reshape(batch, length, width))
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up), first_v


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_hidden_layers))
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
        phases = rotary(position_ids, cfg.head_dim, cfg.rope_theta)
        first_v = None
        for depth, block in enumerate(self.layers):
            x, first_v = block(x, phases, mask, past_key_values, depth, first_v)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x) * cfg.logit_scale,
                                       past_key_values=past_key_values if use_cache else None)


class ValueForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = ValueConfig
    base_model_prefix = "model"
    _supports_sdpa = True
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Decoder(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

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
def _match(model, ref):
    model.model.embed_tokens.weight.copy_(ref.model.embed_tokens.weight)
    model.model.norm.weight.copy_(ref.model.norm.weight)
    for block, layer in zip(model.model.layers, ref.model.layers, strict=True):
        attn, mlp = layer.self_attn, layer.mlp
        block.attn_norm.weight.copy_(layer.input_layernorm.weight)
        block.ffn_norm.weight.copy_(layer.post_attention_layernorm.weight)
        block.qk_gain.copy_(torch.cat([attn.q_norm.weight, attn.k_norm.weight]))
        block.qkv.weight.copy_(torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight]))
        block.out.weight.copy_(attn.o_proj.weight)
        gate, up = block.gate_up.weight.chunk(2, 0)
        n = min(gate.size(0), mlp.gate_proj.weight.size(0))
        gate[:n].copy_(mlp.gate_proj.weight[:n])
        up[:n].copy_(mlp.up_proj.weight[:n])
        block.down.weight[:, :n].copy_(mlp.down_proj.weight[:, :n])


def build(cfg, vocab, eos, seed, arm):
    """Match all shared matrices to the reference initialized with this seed."""
    if arm not in ("q", "q4", "value", "packed", "value1"):
        raise ValueError(f"Unknown arm {arm}")
    m = cfg["model"]
    scale = 4. if arm in ("q4", "value") else 1.
    ref = build_qwen({"model": dict(m, arch="qwen3", logit_scale=scale, backend="native")}, vocab, eos, seed)
    if arm in ("q", "q4"):
        return ref
    conf = ValueConfig(
        vocab_size=vocab, hidden_size=m["hidden_size"], num_hidden_layers=m["layers"],
        num_attention_heads=m["heads"], num_key_value_heads=m["kv_heads"], head_dim=m["head_dim"],
        intermediate_size=m["ffn"], max_position_embeddings=m["context"], rope_theta=m["rope_theta"],
        tie_word_embeddings=m["tie_embeddings"], bos_token_id=eos, eos_token_id=eos, pad_token_id=eos,
        attn_implementation="sdpa", logit_scale=scale, attention_dropout=m.get("dropout", 0.),
        value_residual=arm != "packed")
    model = ValueForCausalLM(conf)
    _match(model, ref)
    return model.train()


@torch.no_grad()
def unpack(model, cfg):
    """Convert the unscaled packing control to an independent, ordinary Qwen3."""
    c = model.config
    if c.value_residual or c.logit_scale != 1.:
        raise ValueError("Only the plain packed control has this Qwen3 representation")
    m = cfg["model"]
    if (m["rope_theta"], m["heads"], m["kv_heads"], m["head_dim"], m["context"], m["tie_embeddings"]) != (
            c.rope_theta, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.max_position_embeddings, True):
        raise ValueError("Mismatched Qwen3 configuration")
    with torch.random.fork_rng(devices=[]):
        ref = Qwen3ForCausalLM(config_of(cfg, c.vocab_size, c.eos_token_id))
    ref.model.embed_tokens.weight.copy_(model.model.embed_tokens.weight)
    ref.model.norm.weight.copy_(model.model.norm.weight)
    for layer, block in zip(ref.model.layers, model.model.layers, strict=True):
        attn, mlp = layer.self_attn, layer.mlp
        layer.input_layernorm.weight.copy_(block.attn_norm.weight)
        layer.post_attention_layernorm.weight.copy_(block.ffn_norm.weight)
        for proj, w in zip((attn.q_norm, attn.k_norm), block.qk_gain.chunk(2), strict=True):
            proj.weight.copy_(w)
        for proj, w in zip((attn.q_proj, attn.k_proj, attn.v_proj), block.qkv.weight.chunk(3), strict=True):
            proj.weight.copy_(w)
        attn.o_proj.weight.copy_(block.out.weight)
        for proj, w in zip((mlp.gate_proj, mlp.up_proj), block.gate_up.weight.chunk(2), strict=True):
            proj.weight.copy_(w)
        mlp.down_proj.weight.copy_(block.down.weight)
    return ref.train(model.training)
