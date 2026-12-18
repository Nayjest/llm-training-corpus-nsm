"""The model a config names: a Qwen3-style decoder from transformers, randomly initialised.

Pre-norm RMSNorm, QK-norm, rotary positions, SwiGLU, no biases, tied
input and output embeddings. The architecture is `Qwen3ForCausalLM`, so a
trained model saves and loads as any transformers checkpoint.
"""

from __future__ import annotations

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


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
    return Qwen3ForCausalLM(config_of(cfg, vocab, eos))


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
