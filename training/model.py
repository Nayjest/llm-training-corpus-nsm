"""The model a config names: a Qwen3-style decoder from transformers, randomly initialised.

Pre-norm RMSNorm, QK-norm, rotary positions, SwiGLU, no biases, tied
input and output embeddings. New training packs the projections. Exports
remain ordinary Transformers Qwen3 checkpoints.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from training.common import backend


def config_of(cfg: dict, vocab: int, eos: int) -> Qwen3Config:
    m = cfg["model"]
    if m["arch"] != "qwen3":
        raise SystemExit(f"unknown architecture {m['arch']!r}")
    return Qwen3Config(
        vocab_size=vocab, hidden_size=m["hidden_size"], num_hidden_layers=m["layers"],
        num_attention_heads=m["heads"], num_key_value_heads=m["kv_heads"], head_dim=m["head_dim"],
        intermediate_size=m["ffn"], max_position_embeddings=m["context"],
        rope_parameters={"rope_type": "default", "rope_theta": m["rope_theta"]},
        tie_word_embeddings=m["tie_embeddings"], rms_norm_eps=1e-6, initializer_range=0.02,
        attention_dropout=m.get("dropout", 0.0), bos_token_id=eos, eos_token_id=eos,
        pad_token_id=eos, attn_implementation="sdpa")


def build(cfg: dict, vocab: int, eos: int, seed: int) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(config_of(cfg, vocab, eos))
    return prepare(model, cfg["model"])


def prepare(model: Qwen3ForCausalLM, m: dict, *, from_export: bool = False) -> Qwen3ForCausalLM:
    """Set up a native initialization or exported checkpoint before creating AdamW."""
    layout = backend(m, historical=from_export)
    scale_readout(model, m, from_export=from_export)
    if layout == "packed":
        from training.packed import pack
        return pack(model)
    return model


def logit_scale(m: dict) -> float:
    scale = m.get("logit_scale", 1.0)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("model.logit_scale must be a positive finite number")
    return float(scale)


def scale_readout(model: Qwen3ForCausalLM, m: dict, *, from_export: bool = False) -> None:
    """Keep the original trainable RMSNorm gain and apply a fixed multiplier after it."""
    scale = logit_scale(m)
    if scale == 1.0:
        return
    norm = model.model.norm
    if from_export:
        # A separate chat phase starts from an exported checkpoint.
        with torch.no_grad():
            norm.weight.div_(scale)
    # Both the trainer's masked projection and HF generation use this norm.
    norm.register_forward_hook(lambda module, inputs, output: output * scale)
    model.training_logit_scale = scale


def export(model: Qwen3ForCausalLM, path: Path) -> None:
    """Fold the scale into a native Qwen3 checkpoint without changing the live model or last.pt."""
    from training.packed import PackedForCausalLM, unpack
    if isinstance(model, PackedForCausalLM):
        model = unpack(model)
    scale = getattr(model, "training_logit_scale", 1.0)
    if scale == 1.0:
        model.save_pretrained(path)
        return
    weights = model.state_dict()
    weights["model.norm.weight"] = weights["model.norm.weight"] * scale
    model.save_pretrained(path, state_dict=weights)


def device_of(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def autocast(device: torch.device):
    """bfloat16 autocast on a GPU; none on a CPU, where a smoke run trains."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def sizes(model: torch.nn.Module) -> dict:
    """Parameters in all, in the (tied) embedding, and the rest."""
    total = sum(p.numel() for p in model.parameters())
    embedding = model.get_input_embeddings().weight.numel()
    return {"total": total, "embedding": embedding, "non_embedding": total - embedding}
