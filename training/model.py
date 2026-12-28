"""Build a decoder from a common initialization and load its own checkpoint format."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from transformers import PreTrainedConfig, PreTrainedModel, Qwen3Config, Qwen3ForCausalLM

from training.common import architecture, backend


def config_of(cfg: dict, vocab: int, eos: int) -> Qwen3Config:
    m = cfg["model"]
    architecture(m)  # all decoders start with the same Qwen3 matrices
    return Qwen3Config(
        vocab_size=vocab, hidden_size=m["hidden_size"], num_hidden_layers=m["layers"],
        num_attention_heads=m["heads"], num_key_value_heads=m["kv_heads"], head_dim=m["head_dim"],
        intermediate_size=m["ffn"], max_position_embeddings=m["context"],
        rope_parameters={"rope_type": "default", "rope_theta": m["rope_theta"]},
        tie_word_embeddings=m["tie_embeddings"], rms_norm_eps=1e-6, initializer_range=0.02,
        attention_dropout=m.get("dropout", 0.0), bos_token_id=eos, eos_token_id=eos,
        pad_token_id=eos, attn_implementation="sdpa")


def build(cfg: dict, vocab: int, eos: int, seed: int) -> PreTrainedModel:
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(config_of(cfg, vocab, eos))
    return prepare(model, cfg["model"])


def load_export(path, **kwargs) -> PreTrainedModel:
    """Read only known local implementations, including for a Hub subfolder."""
    cfg, _ = PreTrainedConfig.get_config_dict(path, **kwargs)
    kind = cfg.get("model_type")
    if kind == "qwen3":
        cls = Qwen3ForCausalLM
    elif kind == "nsm_value":
        from training.value import ValueForCausalLM
        cls = ValueForCausalLM
    elif kind == "nsm_parallel":
        from training.parallel import ParallelForCausalLM
        cls = ParallelForCausalLM
    else:
        raise ValueError(f"Unknown checkpoint type {kind!r}")
    return cls.from_pretrained(path, **kwargs)


def prepare(model: PreTrainedModel, m: dict, *, from_export: bool = False) -> PreTrainedModel:
    """Set up a native initialization or exported checkpoint before creating AdamW."""
    arch = architecture(m)
    expected = f"nsm_{arch}" if from_export and arch != "qwen3" else "qwen3"
    if model.config.model_type != expected:
        raise ValueError(f"Expected {expected} weights for {arch}")
    if arch != "qwen3":
        if from_export:
            return model
        if arch == "value":
            from training.value import from_native
        else:
            from training.parallel import from_native
        return from_native(model)
    layout = backend(m)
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


def export(model: PreTrainedModel, path: Path) -> None:
    """Keep each architecture in its own format. Fold any Qwen3 scale on export only."""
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
