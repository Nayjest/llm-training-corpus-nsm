"""Single-change vg8.1 research arms. Keep every initialized parameter identical."""
import torch
import torch.nn.functional as F

from training import train
from training.value_gated import (BaseModelOutputWithPast, DynamicCache, Refine,
                                  ValueGatedDecoder, _rotary, create_causal_mask)

ARMS = ("vg81", "early", "smooth", "twice")


class SoftRefine(Refine):
    def forward(self, x, block):
        z = block.ffn_norm(x)
        prob = self.score(z).float().sigmoid()
        gate, up = block.gate_up(z).chunk(2, dim=-1)
        return x + prob * block.down(F.gelu(gate) * up)


class ProbeDecoder(ValueGatedDecoder):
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
            if depth == cfg.delta_slots[-1] or (self.arm == "twice" and depth == cfg.delta_slots[0]):
                x = self.refine(x, layer.block)
            if self.binding is not None:
                if depth == cfg.delta_slots[0]:
                    keys = x
                if depth == cfg.delta_slots[-1]:
                    payload = x
                    if self.arm == "early":
                        x = x + self.binding(x, keys, payload, mask, past_key_values, len(self.layers))
        if self.arm != "early":
            x = x + self.binding(x, keys, payload, mask, past_key_values, len(self.layers))
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x),
                                       past_key_values=past_key_values if use_cache else None)



def adapt(net, arm):
    assert arm in ARMS and net.model.binding is not None and net.model.refine is not None
    if arm in ("early", "twice"):
        net.model.__class__ = ProbeDecoder
        net.model.arm = arm
    elif arm == "smooth":
        net.model.refine.__class__ = SoftRefine
    return net


def candidate(cfg, vocab, eos, seed, arm):
    assert train.common.DECODERS["value_gated"][1] == "8.1"
    return adapt(train.build(cfg, vocab, eos, seed), arm)
