"""Value residuals and per-head attention gates, with a fixed Qwen3 parameter budget.

Keep this module self-contained. Hugging Face exports may include it alongside
the weights so readers can load the model independently of the trainer.
"""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast


class ValueGatedConfig(PreTrainedConfig):
    model_type = "nsm_value_gated"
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
    # Missing in exports from the original scalar-interpolation decoder.
    selective_values: bool = False
    use_cache: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 0
    pad_token_id: int = 0

    @property
    def final_ffn_width(self):
        """Largest multiple of eight that pays for all gates and mixing scalars."""
        d, n = self.hidden_size, self.num_hidden_layers
        head_matrix = self.num_attention_heads * d
        extra = n * head_matrix + (n - 1) * (head_matrix if self.selective_values else 1)
        return 8 * ((3 * d * self.intermediate_size - extra) // (24 * d))

    def __post_init__(self, **kwargs):
        if self.num_attention_heads != self.num_key_value_heads or self.num_attention_heads < 1:
            raise ValueError("ValueGated requires full multi-head attention")
        if self.head_dim < 2 or self.head_dim % 2 or self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError("Expected an even head_dim and hidden_size = heads * head_dim")
        if self.num_hidden_layers < 2 or not self.tie_word_embeddings:
            raise ValueError("ValueGated requires at least two blocks and tied input and output")
        if self.final_ffn_width <= 0:
            raise ValueError("The final FFN cannot pay for the head gates and value mixing")
        super().__post_init__(**kwargs)


def _rotary(position_ids, dim, theta):
    """Share one set of float32 phases across layers, including during cached decoding."""
    i = torch.arange(0, dim, 2, device=position_ids.device, dtype=torch.float32)
    phase = position_ids[:, :, None, None].float() * theta ** (-i / dim)
    return phase.cos(), phase.sin()


class _Block(nn.Module):
    """The packed matrices. Names and ordering match the study's optimizer state."""

    def __init__(self, cfg, index):
        super().__init__()
        d = cfg.hidden_size
        f = cfg.final_ffn_width if index == cfg.num_hidden_layers - 1 else cfg.intermediate_size
        self.heads, self.dim = cfg.num_attention_heads, cfg.head_dim
        self.dropout = cfg.attention_dropout
        self.attn_norm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qk_norm = nn.RMSNorm(self.dim, eps=cfg.rms_norm_eps, elementwise_affine=False)
        # One-dimensional gains and scalar mixes belong to AdamW's no-decay group.
        self.qk_gain = nn.Parameter(torch.ones(2 * self.dim))
        self.out = nn.Linear(d, d, bias=False)
        self.ffn_norm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.gate_up = nn.Linear(d, 2 * f, bias=False)
        self.down = nn.Linear(f, d, bias=False)
        self.mix = nn.Parameter(torch.tensor(.5)) if index and not cfg.selective_values else None


class ValueGatedLayer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.block = _Block(cfg, index)
        self.gate = nn.Parameter(torch.zeros(cfg.num_attention_heads, cfg.hidden_size))
        self.value_gate = None
        if index and cfg.selective_values:
            self.value_gate = nn.Parameter(torch.empty_like(self.gate))
            nn.init.kaiming_uniform_(self.value_gate, a=5 ** .5)

    @property
    def mix(self):
        return self.block.mix

    def forward(self, x, phases, mask, cache, depth, first_v):
        b = self.block
        batch, length, width = x.shape
        z = b.attn_norm(x)
        projected = b.qkv(z).view(batch, length, 3 * b.heads, b.dim)
        qk, v = projected.split((2 * b.heads, b.heads), dim=2)
        qk = b.qk_norm(qk).unflatten(2, (2, b.heads))
        qk = (qk * b.qk_gain.view(2, 1, b.dim)).flatten(2, 3)
        cos, sin = phases
        left, right = qk.chunk(2, dim=-1)
        qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        # Each cache slot already holds this layer's mixed values for past tokens.
        if first_v is None:
            first_v = v
        elif self.value_gate is not None:
            # One nonnegative coefficient per source token and head. Keep this
            # before the cache so incremental decoding reuses the same values.
            strength = F.relu(F.linear(z, self.value_gate)).unsqueeze(-1)
            v = torch.addcmul(v, first_v, strength)
        else:
            v = torch.lerp(v, first_v, b.mix.to(v.dtype))
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, depth)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
            dropout_p=b.dropout if self.training else 0.)
        # Zero-initialized gate weights give each head exactly unit amplitude.
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        gate, up = b.gate_up(b.ffn_norm(x)).chunk(2, dim=-1)
        return x + b.down(F.silu(gate) * up), first_v


class ValueGatedDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id)
        self.layers = nn.ModuleList(ValueGatedLayer(cfg, i) for i in range(cfg.num_hidden_layers))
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
        for depth, layer in enumerate(self.layers):
            x, first_v = layer(x, phases, mask, past_key_values, depth, first_v)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x),
                                       past_key_values=past_key_values if use_cache else None)


class ValueGatedForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = ValueGatedConfig
    base_model_prefix = "model"
    _supports_sdpa = True
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _no_split_modules = ["ValueGatedLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.model = ValueGatedDecoder(config)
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
def from_qwen3(native: Qwen3ForCausalLM, *, selective_values=False) -> ValueGatedForCausalLM:
    """Copy the matching native matrices before applying any training readout scale."""
    if type(native) is not Qwen3ForCausalLM:
        raise TypeError("Expected a native Qwen3ForCausalLM")
    if getattr(native, "training_logit_scale", 1.) != 1.:
        raise ValueError("Apply the readout scale after converting to ValueGated")
    c = native.config
    if (c.attention_bias or c.hidden_act != "silu" or c.rope_parameters.get("rope_type") != "default"
            or any(t != "full_attention" for t in c.layer_types)):
        raise ValueError("Expected full default RoPE, bias-free projections and SiLU")
    cfg = ValueGatedConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden_size, num_hidden_layers=c.num_hidden_layers,
        num_attention_heads=c.num_attention_heads, num_key_value_heads=c.num_key_value_heads, head_dim=c.head_dim,
        intermediate_size=c.intermediate_size, max_position_embeddings=c.max_position_embeddings,
        rope_theta=c.rope_parameters["rope_theta"], tie_word_embeddings=c.tie_word_embeddings,
        rms_norm_eps=c.rms_norm_eps, initializer_range=c.initializer_range, attention_dropout=c.attention_dropout,
        bos_token_id=c.bos_token_id, eos_token_id=c.eos_token_id, pad_token_id=c.pad_token_id,
        use_cache=c.use_cache, selective_values=selective_values, attn_implementation="sdpa")
    embedding = native.model.embed_tokens.weight
    model = ValueGatedForCausalLM(cfg).to(device=embedding.device, dtype=embedding.dtype)
    model.generation_config = deepcopy(native.generation_config)
    model.model.embed_tokens.weight.copy_(embedding)
    model.model.norm.weight.copy_(native.model.norm.weight)
    # Reproduce the measured SAT initialization independently of the Qwen3 weights.
    rng = torch.Generator(device="cpu").manual_seed(torch.initial_seed() ^ 0x534154)
    for layer, source in zip(model.model.layers, native.model.layers, strict=True):
        if layer.value_gate is not None:
            gate = torch.empty(layer.value_gate.shape, device="cpu")
            nn.init.kaiming_uniform_(gate, a=5 ** .5, generator=rng)
            layer.value_gate.copy_(gate)
        b, attn, mlp = layer.block, source.self_attn, source.mlp
        b.attn_norm.weight.copy_(source.input_layernorm.weight)
        b.ffn_norm.weight.copy_(source.post_attention_layernorm.weight)
        b.qk_gain.copy_(torch.cat((attn.q_norm.weight, attn.k_norm.weight)))
        b.qkv.weight.copy_(torch.cat((attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight)))
        b.out.weight.copy_(attn.o_proj.weight)
        gate, up = b.gate_up.weight.chunk(2, dim=0)
        n = b.down.in_features
        gate.copy_(mlp.gate_proj.weight[:n])
        up.copy_(mlp.up_proj.weight[:n])
        b.down.weight.copy_(mlp.down_proj.weight[:, :n])
    return model.train(native.training)
