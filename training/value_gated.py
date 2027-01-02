"""Value residuals and per-head attention gates, with a fixed Qwen3 parameter budget.

Keep this module self-contained. Hugging Face exports may include it alongside
the weights so readers can load the model independently of the trainer.

A change that alters what trained weights compute needs a new version of
`value_gated` in DECODERS of training/common.py: run names carry it.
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
    # Historical exports omit this field and use SwiGLU.
    ffn_activation: str = "silu"
    # vg3 spreads the FFN budget across layers. Older exports narrow only the last.
    ffn_widths: list[int] | None = None
    # vg4 uses a Gated Delta Rule-2 update in the middle attention layer.
    delta_rank: int = 0
    dual_delta: bool = False
    canon: bool = False
    binding_rank: int = 0
    refine: bool = False  # vg7 reuses the last recurrent layer's FFN on selected tokens.
    refine_both: bool = False  # vg9 shares one scorer across the recurrent layers.
    tie_word_embeddings: bool = True
    use_cache: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 0
    pad_token_id: int = 0

    @property
    def block_count(self):
        """Binding needs a cache layer but has no feed-forward block."""
        return self.num_hidden_layers - int(self.binding_rank > 0)

    @property
    def delta_slots(self):
        """Keep layer zero for the shared values, even in a two-block decoder."""
        n = self.block_count
        if self.dual_delta and n >= 3:
            return (n // 3, 2 * n // 3)
        return (n // 2,)

    @property
    def refine_slots(self):
        if not self.refine:
            return ()
        return self.delta_slots if self.refine_both else self.delta_slots[-1:]

    @property
    def layer_types(self):
        types = ["hybrid" if self.canon else "full_attention"] * self.block_count
        if self.delta_rank:
            for i in self.delta_slots:
                types[i] = "linear_attention"
        if self.binding_rank:
            types.append("full_attention")
        return types

    @property
    def final_ffn_width(self):
        """Use the last allocated width or pay for all gates and mixing in this layer."""
        if self.ffn_widths is not None:
            return self.ffn_widths[-1]
        d, n = self.hidden_size, self.block_count
        extra = n * self.num_attention_heads * d + n - 1
        return 8 * ((3 * d * self.intermediate_size - extra) // (24 * d))

    def __post_init__(self, **kwargs):
        if self.ffn_activation not in ("silu", "gelu"):
            raise ValueError("Unknown gated FFN activation")
        if self.num_attention_heads != self.num_key_value_heads or self.num_attention_heads < 1:
            raise ValueError("ValueGated requires full multi-head attention")
        if self.head_dim < 2 or self.head_dim % 2 or self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError("Expected an even head_dim and hidden_size = heads * head_dim")
        if self.block_count < 2 or not self.tie_word_embeddings:
            raise ValueError("ValueGated requires at least two blocks and tied input and output")
        if self.ffn_widths is not None and (len(self.ffn_widths) != self.block_count or
                                            any(w < 8 or w % 8 for w in self.ffn_widths)):
            raise ValueError("Expected one positive FFN width per layer in multiples of eight")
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
        if cfg.ffn_widths is not None:
            f = cfg.ffn_widths[index]
        else:
            f = cfg.final_ffn_width if index == cfg.block_count - 1 else cfg.intermediate_size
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
        self.mix = nn.Parameter(torch.tensor(.5)) if index else None


def _delta_step(q, k, e, z, log_decay, state):
    """One edit, then read. All token tensors have shape [batch, heads, 1, dim]."""
    state = state * log_decay.exp().transpose(-2, -1)
    state = state + k.transpose(-2, -1) @ (z - e @ state)
    return q @ state, state


def _delta_chunks(q, k, e, z, log_decay, state, chunk=64):
    """Solve all within-chunk edits in parallel. Carry only the boundary state."""
    batch, heads, length, dim = q.shape
    if length == 1:
        return _delta_step(q, k, e, z, log_decay, state)
    chunk = min(chunk, length)
    tail = -length % chunk
    n = (length + tail) // chunk

    def split(t):
        if tail:
            # Artificial suffix tokens leave the memory unchanged.
            t = F.pad(t, (0, 0, 0, tail))
        return t.reshape(batch, heads, n, chunk, dim)

    # In chunk coordinates S_t/gamma_t, the update adds
    # (k_t/gamma_t) (z_t - (e_t * gamma_t)ᵀ S'_{t-1})ᵀ.
    gamma = split(log_decay).cumsum(-2).exp()
    keys = (split(k) / gamma).transpose(-2, -1)
    erase = split(e) * gamma
    query = split(q) * gamma
    # U = Z - E S_start - tril(E Kᵀ, -1) U. Solve once for both
    # right-hand sides, independently of the state entering each chunk.
    lower = (erase @ keys).tril(-1)
    rhs = torch.cat((split(z), erase), -1)
    solved = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    values, reads = solved.chunk(2, dim=-1)
    scores = (query @ keys).tril()
    outputs = []
    ends = gamma[:, :, :, -1].unsqueeze(-1)
    # Unbind once so backward concatenates the chunk gradients in one pass.
    for u, r, q_i, s, end, k_i in zip(values.unbind(2), reads.unbind(2), query.unbind(2),
                                      scores.unbind(2), ends.unbind(2), keys.unbind(2)):
        edits = u - r @ state
        outputs.append(q_i @ state + s @ edits)
        state = end * (state + k_i @ edits)
    return torch.cat(outputs, dim=-2)[:, :, :length], state


def _canon(z, taps, mask=None, cache=None, depth=0):
    """Residual Canon-A, a four-tap causal depthwise convolution."""
    length = z.shape[1]
    if mask is not None:
        # The last causal query sees all unpadded keys. Ignore left padding
        # before caching inputs so it cannot change the first real tokens.
        if mask.ndim == 2:
            keep = mask[:, -length:].bool()
        else:
            visible = mask[:, 0, -1, -length:]
            keep = visible if visible.dtype == torch.bool else visible == 0
        z = z.masked_fill(~keep.unsqueeze(-1), 0)
    window = z
    if cache is not None:
        window = cache.update_conv_state(z.transpose(1, 2), depth, conv_kernel_size=3).transpose(1, 2)
    if window.shape[1] < length + 3:
        window = F.pad(window, (0, 0, length + 3 - window.shape[1], 0))
    # Fixed shifts let the compiler fuse this without a B×T×4×D tensor.
    y = torch.addcmul(z, z, taps[0])
    y = torch.addcmul(y, window[:, -length-1:-1], taps[1])
    y = torch.addcmul(y, window[:, -length-2:-2], taps[2])
    return torch.addcmul(y, window[:, -length-3:-3], taps[3])


class ValueGatedLayer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.block = _Block(cfg, index)
        self.geglu = cfg.ffn_activation == "gelu"
        self.training_delta = None
        self.training_canon = None
        self.training_geglu = None  # The trainer can install a callable. Exports stay self-contained.
        self.gate = nn.Parameter(torch.zeros(cfg.num_attention_heads, cfg.hidden_size))
        self.taps = nn.Parameter(torch.zeros(4, cfg.hidden_size)) if cfg.canon else None
        self.edit = self.edit_projection(cfg) if cfg.delta_rank and index in cfg.delta_slots else None

    @staticmethod
    def edit_projection(cfg):
        d, rank = cfg.hidden_size, cfg.delta_rank
        return nn.Sequential(nn.Linear(d, rank, bias=False), nn.Linear(rank, 3 * d, bias=False))

    def delta_attention(self, z, qk, v, mask, cache, depth):
        """Gated DeltaNet-2, arXiv:2605.22791, with separate erase and write gates."""
        b = self.block
        batch, length, _ = z.shape
        gates = self.edit(z).view(batch, length, 3 * b.heads, b.dim).transpose(1, 2)
        # Keep the cumulative decay and triangular solve out of BF16 autocast.
        with torch.autocast(device_type=z.device.type, enabled=False):
            q, k = F.normalize(qk.transpose(1, 2).float(), dim=-1).chunk(2, dim=1)
            erase, write, forget = gates.float().chunk(3, dim=1)
            # Bound inverse decay by exp(8) per 64-token chunk.
            decay = -F.softplus(forget - 4.0).clamp_max(0.125)
            if (self.training_delta is not None and self.training and torch.compiler.is_compiling()
                    and torch.is_grad_enabled() and mask is None and cache is None and q.is_cuda
                    and b.dim == 64 and length == 512 and batch * b.heads <= 1024
                    and not torch.are_deterministic_algorithms_enabled()):
                return self.training_delta(q.contiguous(), k.contiguous(), (erase.sigmoid() * k).contiguous(),
                                           (write.sigmoid() * v.float()).contiguous(), decay.contiguous()).to(v.dtype)
            if mask is not None:
                # Padding must leave memory intact. A 2D padding mask contains
                # only real input positions, even with a preallocated KV cache.
                if mask.ndim == 2:
                    valid = mask[:, None, -length:, None].bool()
                else:
                    valid = mask[:, :, -1, -length:].unsqueeze(-1)
                    if valid.dtype != torch.bool:
                        valid = valid == 0
                k = k * valid
                decay = decay * valid
            state = cache.layers[depth].recurrent_states[0] if cache is not None else None
            if state is None:
                state = k.new_zeros((batch, b.heads, b.dim, b.dim))
            y, state = _delta_chunks(q, k, erase.sigmoid() * k, write.sigmoid() * v.float(), decay, state)
            if cache is not None:
                cache.update_recurrent_state(state, depth)
        return y.to(v.dtype)

    @property
    def mix(self):
        return self.block.mix

    def mix_values(self, z, v, first_v):
        return torch.lerp(v, first_v, self.mix.to(v.dtype))

    def forward(self, x, phases, mask, cache, depth, first_v, padding=None):
        b = self.block
        batch, length, width = x.shape
        # Only the dense, fixed-shape text graph uses the fused operation.
        if (self.training_canon is not None and self.training and torch.compiler.is_compiling()
                and torch.is_grad_enabled() and mask is None and padding is None and cache is None
                and x.is_cuda and x.dtype == b.attn_norm.weight.dtype == self.taps.dtype == torch.float32
                and x.is_contiguous() and b.attn_norm.weight.is_contiguous() and self.taps.is_contiguous()
                and 0 < batch * length <= 65535 and not torch.are_deterministic_algorithms_enabled()):
            z = self.training_canon(x, b.attn_norm.weight, self.taps, b.attn_norm.eps)
        else:
            z = b.attn_norm(x)
            if self.taps is not None:
                z = _canon(z, self.taps, padding, cache, depth)
        projected = b.qkv(z).view(batch, length, 3 * b.heads, b.dim)
        qk, v = projected.split((2 * b.heads, b.heads), dim=2)
        qk = b.qk_norm(qk).unflatten(2, (2, b.heads))
        qk = (qk * b.qk_gain.view(2, 1, b.dim)).flatten(2, 3)
        cos, sin = phases
        left, right = qk.chunk(2, dim=-1)
        qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        # Each cache slot already holds this layer's mixed values for past tokens.
        if first_v is None:
            first_v = v
        else:
            v = self.mix_values(z, v, first_v)
        v = v.transpose(1, 2)
        if self.edit is not None:
            y = self.delta_attention(z, qk, v, mask, cache, depth)
        else:
            q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
            if cache is not None:
                k, v = cache.update(k, v, depth)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
                dropout_p=b.dropout if self.training else 0.)
        # Zero-initialized gate weights give each head exactly unit amplitude.
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        packed = b.gate_up(b.ffn_norm(x))
        # One Triton grid row per token. Keep inference and nonstandard layouts on PyTorch.
        if (self.training_geglu is not None and self.training and torch.is_grad_enabled()
                and packed.is_cuda and packed.dtype == torch.bfloat16 and packed.is_contiguous()
                and 0 < batch * length <= 65535):
            return x + b.down(self.training_geglu(packed)), first_v
        gate, up = packed.chunk(2, dim=-1)
        return x + b.down((F.gelu(gate) if self.geglu else F.silu(gate)) * up), first_v


class Binding(nn.Module):
    """Write pairs at two depths. A late content query retrieves only the available prefix."""

    def __init__(self, width, rank):
        super().__init__()
        self.query = nn.Linear(width, rank, bias=False)
        self.key = nn.Linear(width, rank, bias=False)
        self.value = nn.Linear(width, rank, bias=False)
        self.out = nn.Linear(rank, width, bias=False)
        for mod in (self.query, self.key, self.value):
            nn.init.normal_(mod.weight, std=.02)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, keys, payload, mask, cache, slot):
        shape = (x.shape[-1],)
        q = self.query(F.rms_norm(x, shape, eps=1e-6)).unsqueeze(1)
        k = self.key(F.rms_norm(keys, shape, eps=1e-6)).unsqueeze(1)
        v = self.value(F.rms_norm(payload, shape, eps=1e-6)).unsqueeze(1)
        q = F.rms_norm(q.float(), (v.size(-1),), eps=1e-6).to(v.dtype)
        k = F.rms_norm(k.float(), (v.size(-1),), eps=1e-6).to(v.dtype)
        if cache is not None:
            k, v = cache.update(k, v, slot)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           is_causal=mask is None and x.shape[1] > 1)
        return self.out(y.squeeze(1))


class Refine(nn.Module):
    """Token-local hard routing to a second application of the same GEGLU.

    The dense training graph has fixed shapes. Use a straight-through
    gradient for skipped tokens. Eager inference projects selected rows only.
    No token's decision depends on any other score in the batch or prefix.
    """

    def __init__(self, width):
        super().__init__()
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.normal_(self.score.weight, std=.02)

    def forward(self, x, block):
        z = block.ffn_norm(x)
        prob = self.score(z).float().sigmoid()
        if self.training:
            scale = torch.where(prob > .5, prob, prob - prob.detach())
            gate, up = block.gate_up(z).chunk(2, dim=-1)
            return x + scale * block.down(F.gelu(gate) * up)
        slots = (prob.flatten() > .5).nonzero(as_tuple=True)[0]
        selected = z.flatten(0, 1).index_select(0, slots)
        gate, up = block.gate_up(selected).chunk(2, dim=-1)
        update = prob.reshape(-1, 1).index_select(0, slots) * block.down(F.gelu(gate) * up)
        return x.flatten(0, 1).index_add(0, slots, update.to(x.dtype)).view_as(x)


class ValueGatedDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id)
        self.layers = nn.ModuleList(ValueGatedLayer(cfg, i) for i in range(cfg.block_count))
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.refine = Refine(cfg.hidden_size) if cfg.refine else None
        self.binding = Binding(cfg.hidden_size, cfg.binding_rank) if cfg.binding_rank else None

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        cfg = self.config
        if use_cache is None:
            use_cache = cfg.use_cache
        if use_cache and (past_key_values is None or
                          (cfg.delta_rank and isinstance(past_key_values, DynamicCache) and not past_key_values.layers)):
            past_key_values = DynamicCache(config=cfg)
        # Compiling can materialize a full triangle even for dense text.
        # With ordinary positions and no cache, SDPA can enforce it directly.
        dense = (self.training and torch.compiler.is_compiling() and attention_mask is None
                 and past_key_values is None and position_ids is None)
        if position_ids is None:
            start = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(x.size(1), device=x.device)[None, :] + start
        if isinstance(attention_mask, dict):
            # Generation can precompute separate masks for a static hybrid cache.
            mask = attention_mask["full_attention"]
            delta_mask = attention_mask.get("linear_attention")
        else:
            mask = None if dense else create_causal_mask(cfg, x, attention_mask, past_key_values, position_ids)
            delta_mask = attention_mask
        phases = _rotary(position_ids, cfg.head_dim, cfg.rope_theta)
        first_v = keys = payload = None
        for depth, layer in enumerate(self.layers):
            layer_mask = delta_mask if layer.edit is not None else mask
            x, first_v = layer(x, phases, layer_mask, past_key_values, depth, first_v, delta_mask)
            if self.refine is not None and depth in cfg.refine_slots:
                x = self.refine(x, layer.block)
            if self.binding is not None:
                if depth == cfg.delta_slots[0]:
                    keys = x
                if depth == cfg.delta_slots[-1]:
                    payload = x
        if self.binding is not None:
            x = x + self.binding(x, keys, payload, mask, past_key_values, len(self.layers))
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
def from_qwen3(native: Qwen3ForCausalLM, *, ffn_activation="silu", ffn_widths=None) -> ValueGatedForCausalLM:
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
        intermediate_size=max(ffn_widths) if ffn_widths else c.intermediate_size, ffn_widths=ffn_widths,
        max_position_embeddings=c.max_position_embeddings,
        rope_theta=c.rope_parameters["rope_theta"], tie_word_embeddings=c.tie_word_embeddings,
        rms_norm_eps=c.rms_norm_eps, initializer_range=c.initializer_range, attention_dropout=c.attention_dropout,
        bos_token_id=c.bos_token_id, eos_token_id=c.eos_token_id, pad_token_id=c.pad_token_id,
        use_cache=c.use_cache, attn_implementation="sdpa", ffn_activation=ffn_activation)
    embedding = native.model.embed_tokens.weight
    model = ValueGatedForCausalLM(cfg).to(device=embedding.device, dtype=embedding.dtype)
    model.generation_config = deepcopy(native.generation_config)
    model.model.embed_tokens.weight.copy_(embedding)
    model.model.norm.weight.copy_(native.model.norm.weight)
    for layer, source in zip(model.model.layers, native.model.layers, strict=True):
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
