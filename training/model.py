"""Build the Value + Gated decoder and preserve historical Qwen3 checkpoints."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from training.common import DECODERS, backend, longest_row, network
from training.value_gated import Binding, Refine, ValueGatedConfig, ValueGatedForCausalLM, from_qwen3

# Install the local implementation for both local and Hub inference. Include
# the standalone definition in new exports for readers without this package.
AutoConfig.register(ValueGatedConfig.model_type, ValueGatedConfig, exist_ok=True)
AutoModelForCausalLM.register(ValueGatedConfig, ValueGatedForCausalLM, exist_ok=True)
ValueGatedConfig.register_for_auto_class()
ValueGatedForCausalLM.register_for_auto_class("AutoModelForCausalLM")

Decoder = ValueGatedForCausalLM | Qwen3ForCausalLM


def load_model(where, **kwargs):
    """Use the checkpoint's model type and installed code, including for Hub subfolders."""
    return AutoModelForCausalLM.from_pretrained(where, trust_remote_code=False, **kwargs)


def config_of(cfg: dict, vocab: int, eos: int) -> Qwen3Config:
    """Native initialization shared by both architectures, as in the paired trials. A change
    here or in value_gated.py that changes what trained weights compute needs a new version
    in common.DECODERS (training/README.md#decoder-versions)."""
    m = cfg["model"]
    if m["arch"] not in DECODERS:
        raise SystemExit(f"unknown architecture {m['arch']!r}")
    return Qwen3Config(
        vocab_size=vocab, hidden_size=m["hidden_size"], num_hidden_layers=m["layers"],
        num_attention_heads=m["heads"], num_key_value_heads=m["kv_heads"], head_dim=m["head_dim"],
        intermediate_size=m["ffn"], max_position_embeddings=longest_row(cfg),
        rope_parameters={"rope_type": "default", "rope_theta": m["rope_theta"]},
        tie_word_embeddings=m["tie_embeddings"], rms_norm_eps=1e-6, initializer_range=0.02,
        attention_dropout=m.get("dropout", 0.0), bos_token_id=eos, eos_token_id=eos,
        pad_token_id=eos, attn_implementation="sdpa")


def vg3_shape(m: dict, vocab: int) -> tuple[dict, list[int]]:
    """Trade depth for one extra head, staying within the vg2.1 parameter count."""
    d, n, h, k, f = (m[key] for key in ("hidden_size", "layers", "heads", "head_dim", "ffn"))
    if h != m["kv_heads"] or d != h * k or k < 2 or k % 2 or n < 2:
        raise ValueError("Expected at least two blocks and full attention with an even head dimension")
    # vg2.1 pays for the gates and scalar mixes by narrowing its last FFN.
    gates = n * h * d + n - 1
    last = 8 * ((3 * d * f - gates) // (24 * d))
    budget = d * (vocab + 1) + n * (4 * d * d + 2 * d + 2 * k) + gates + 3 * d * ((n - 1) * f + last)
    heads = h + 1
    # In 4XS an extra 32 channels would spend more than the entire budget
    # on embeddings. Step down in groups of eight until two blocks fit.
    dim = k
    while dim >= 2:
        width = heads * dim
        available = budget - width * (vocab + 1) + 1  # no mix scalar in layer zero
        fixed = 4 * width * width + 2 * width + 2 * dim + heads * width + 1
        depth = max(2, round(available / (fixed + 3 * width * width * (f / d))) + 1)
        units = (available - depth * fixed) // (24 * width)
        if units >= depth:
            break
        dim = 8 * ((dim - 1) // 8) if dim > 8 else dim - 2
    else:
        raise ValueError("Insufficient budget for vg3")
    widths = [8 * (((i + 1) * units) // depth - i * units // depth) for i in range(depth)]
    # Match the native projection sizes used for seeded initialization in the trial.
    extra = 8 * math.ceil((depth * heads * width + depth - 1) / (24 * width))
    return dict(m, hidden_size=width, layers=depth, heads=heads, kv_heads=heads,
                head_dim=dim, ffn=max(widths) + extra), widths


def build(cfg: dict, vocab: int, eos: int, seed: int) -> Decoder:
    torch.manual_seed(seed)
    m = cfg["model"]
    gated = m["arch"] == "value_gated"
    version = m.get("arch_version", DECODERS["value_gated"][1]) if gated else None
    widths = None
    if network(version) in (3, 4, 5, 6, 7, 8, 9):              # vg3.1 builds vg3's network (common.NETWORKS)
        m, widths = vg3_shape(m, vocab)
    model = Qwen3ForCausalLM(config_of({"model": m, "books": cfg.get("books")}, vocab, eos))
    if gated:
        if network(version) not in (1, 2, "2.1", 3, 4, 5, 6, 7, 8, 9):
            raise ValueError(f"Unknown Value + Gated version {version}")
        model = from_qwen3(model, ffn_activation="silu" if version == 1 else "gelu", ffn_widths=widths)
        if network(version) in (4, 5, 6, 7, 8, 9):
            _install_delta(model, dual=network(version) in (6, 7, 8, 9))
        if network(version) in (5, 6, 7, 8, 9):
            _install_canon(model)
        if network(version) in (7, 8, 9):
            _install_refine(model)
        if network(version) in (8, 9):
            _install_binding(model)
        if network(version) == 9:
            model.config.refine_both = True
    return prepare(model, cfg["model"])


@torch.no_grad()
def _install_delta(model: ValueGatedForCausalLM, *, dual: bool = False) -> None:
    """Trade GEGLU channels for each recurrent layer's erase, write and decay projections.

    Build the complete vg3.1 first to retain the measured seeded initialization.
    Removing r GEGLU channels frees 3 × r × d weights for d → 3r/4 → 3d.
    """
    cfg = model.config
    cfg.dual_delta = dual
    removed = min(64, *(cfg.ffn_widths[i] // 16 * 8 for i in cfg.delta_slots))
    if not removed:
        raise ValueError("Each recurrent layer needs at least 16 FFN channels")
    cfg.delta_rank = 3 * removed // 4
    for i in cfg.delta_slots:
        layer = model.model.layers[i]
        _narrow(layer, cfg, i, removed)
        layer.edit = layer.edit_projection(cfg).to(layer.block.out.weight)


@torch.no_grad()
def _install_canon(model: ValueGatedForCausalLM) -> None:
    """Trade eight channels in the widest GEGLU for every six four-tap filters."""
    cfg, layers = model.config, model.model.layers
    for _ in range((len(layers) + 5) // 6):
        i = max(range(len(layers)), key=cfg.ffn_widths.__getitem__)
        _narrow(layers[i], cfg, i, 8)
    cfg.canon = True
    for layer in layers:
        layer.taps = torch.nn.Parameter(layer.gate.new_zeros(4, cfg.hidden_size))


@torch.no_grad()
def _install_refine(model: ValueGatedForCausalLM) -> None:
    """One width-to-scalar projection, paid for by one aligned GEGLU slice."""
    cfg, layers = model.config, model.model.layers
    cfg.refine = True
    model.model.refine = Refine(cfg.hidden_size).to(layers[0].gate)
    i = max(range(len(layers)), key=cfg.ffn_widths.__getitem__)
    _narrow(layers[i], cfg, i, 8)


@torch.no_grad()
def _install_binding(model: ValueGatedForCausalLM) -> None:
    """Each eight-channel GEGLU slice funds six channels in all four projections."""
    cfg, layers = model.config, model.model.layers
    slices = min(8, sum(f // 8 - 1 for f in cfg.ffn_widths))
    if not slices:
        raise ValueError("Insufficient FFN width for Binding")
    cfg.binding_rank = slices * 6
    cfg.num_hidden_layers += 1  # Transformers counts every cache layer, including the final read.
    model.model.binding = Binding(cfg.hidden_size, cfg.binding_rank).to(layers[0].gate)
    for _ in range(slices):
        i = max(range(len(layers)), key=cfg.ffn_widths.__getitem__)
        _narrow(layers[i], cfg, i, 8)


def _narrow(layer, cfg, index, removed):
    b = layer.block
    f = b.down.in_features - removed
    if f < 8:
        raise ValueError("Insufficient FFN width for the requested projection")
    gate, up = b.gate_up.weight.chunk(2)
    b.gate_up.weight = torch.nn.Parameter(torch.cat((gate[:f], up[:f])))
    b.gate_up.out_features = 2 * f
    b.down.weight = torch.nn.Parameter(b.down.weight[:, :f].contiguous())
    b.down.in_features = f
    cfg.ffn_widths[index] = f
    cfg.intermediate_size = max(cfg.ffn_widths)


def prepare(model: Decoder, m: dict, *, from_export: bool = False) -> Decoder:
    """Validate the architecture before attaching a readout or restoring AdamW."""
    gated = isinstance(model, ValueGatedForCausalLM)
    arch = "value_gated" if gated else "qwen3"
    if m.get("arch", "qwen3") != arch:
        raise ValueError(f"model.arch does not match the {arch} checkpoint")
    layout = backend(m, historical=from_export and not gated)
    if gated and layout != "packed":
        raise ValueError("Value + Gated Attention requires the packed layout")
    scale_readout(model, m, from_export=from_export)
    if not gated and layout == "packed":
        from training.packed import pack
        return pack(model)
    return model


def logit_scale(m: dict) -> float:
    scale = m.get("logit_scale", 1.0)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("model.logit_scale must be a positive finite number")
    return float(scale)


def scale_readout(model: Decoder, m: dict, *, from_export: bool = False) -> None:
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


def export(model: Decoder, path: Path) -> None:
    """Fold the scale into the exported checkpoint without changing the live model or last.pt."""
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
