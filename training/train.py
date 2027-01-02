"""Train the model a config describes on the released datasets, and keep everything about the run.

    python -m training.train training/configs/s.toml --seed 0
    python -m training.train training/configs/s.toml --smoke    # a few minutes, into runs/_smoke/

The configs, and what each is for, are in training/configs/README.md. A config
named by its old name (`qwen3-s`, training/configs/renamed.tsv) is found.

A run is `training/runs/<date>_<config>_d<dataset version>_s<seed>/`:

  run.json            the config, the data and tokenizer with their sha256,
                      the code's commit (and diff, if dirty), the machine,
                      the time, the parameters, the result
  metrics.jsonl       a row every `log_every` steps, and an evaluation
                      before training and after every `eval_every`
                      epochs (the last two epochs always evaluate)
  samples/            the greedy continuations of fixed prompts, per epoch
  eval/d<version>/    the final model: summary.json, a row per answer
                      (answers.jsonl.gz) and the loss of every token
                      (token_losses.npz) of valid and probe

The weights are kept in training/checkpoints/<run>/ (final/, best/,
last.pt) and published with `python -m training.publish`.

The name ends with the decoder and its version (`common.DECODERS`), as in
`-vg3`, which run.json keeps as `config.model.arch_version`. The id names
the recipe and the decoder, not the rest of the code: a run of another
config under the same name, the same day, gets the same id. A new run
refuses folders that hold anything (`common.clash`); `--tag <word>` ends
the name with the word, for an id of its own (training/README.md#run-ids).

`--resume` continues the newest unfinished run of the same config,
dataset version and seed from its last.pt, at the step it was saved
(`--save-minutes` also saves it during an epoch), and starts a new run
when there is none: a machine that may be taken away (training/cloud/)
always passes it. The data order depends only on the seed and the
epoch, so a resumed run reads the batches it would have read anyway.
A resumed run keeps its decoder, and refuses a config that differs from
the one it began with, or a decoder version this code no longer has. A
run begun before decoder versions is found under its old name, and so is
one begun before its config lost the `qwen3-` prefix.

`--bench` asks the final model the bench in the chat template
(`training.bench <run> --chat`) before the run is marked done, so a
machine's results come home with it (`bench: true` in a launch file).

What a config may add, for experiments on the mix of the data (none of
it changes a run whose config leaves it out):

  [data] weights      times an epoch reads each record of a type, e.g.
                      {symbolic = 0} leaves the type out, {symbolic = 6}
                      reads it six times; a type not named is read once
  [data] first        passes over a type's records before the first
                      epoch, e.g. {symbolic = 10}; the first epoch's
                      sequences begin with them, in the same schedule
  [train] steps       train exactly this many steps: as many epochs as it
                      takes, the last one cut short (`--epochs` and
                      `--smoke` set epochs instead), so runs on different
                      mixes see the same number of tokens
  [train] eval_steps  also evaluate every this many steps, inside epochs
  [train] eval_types  each evaluation also keeps, per record type of
                      valid and probe, the sums `evaluate.type_sums` makes
  [train] eval_numbers  and the natural records' sums by the numbers they
                      hold, in digits, in words or none, and of the answers
                      that say a number (`evaluate.number_sums`)
  [data] pool         K: train reads training/pools/d<version>-xK/ instead
                      of the release's train (training/pool.py builds it
                      when missing): K times the stories and talks, drawn
                      anew, and the types that draw the same texts with any
                      seed (`pool.FIXED`) read K times an epoch, so every
                      type comes as often as in a run on the release and a
                      story K times less often; `weights` still overrides
  [data] fresh        true: the pool also draws K - 1 fresh passes of the
                      one-pass types (training/pool.py, docs/data-supply.md)
                      and reads each type as often as its release records
                      would be read K times: a renewed type about once, a
                      bounded one K times (`reads.json`); folder d<version>-
                      xK-fresh
  [data] contrast     include complete contrast chats in spare space on
                      standard runs (default true, --no-contrast disables)
  [books] enabled     read the bundled training manifest, use BookSchedule
                      for the fixed epochs, and evaluate held-out passages
                      after chat (training/README.md, External books)
  [books] min_passes  full prose reads over mixed training (default 1,
                      smoke 0). Set 0 for fixed steps or plateau stopping.
  [books] context     the row of a book passage, a whole multiple of the
                      model's context (default the model's): 2048 reads
                      consecutive passages together in rows of 2048 while
                      the corpus keeps its rows (training/README.md, Long
                      book rows); the run's name gains `-long2048`
  [books] records     true: the corpus's records too long for the model's
                      context but not for `[books] context` are read too,
                      in long rows of their own among the passages' rows
                      (training/README.md, Long records); without it they
                      are left out. The run's name gains `-longrec`
  [structured] share  override the standard recipes' fresh replacements
                      within each language's release token budget. A positive
                      share sizes the stream explicitly as before. Zero
                      keeps the release sample (training/structured_stream.py)
  [train] micro_batch m: each step's `batch` rows go forward and back m at a
                      time, each part weighted by its share of the step's
                      targets, so the step is the batch's and only memory
                      changes. For a 24 GB GPU (RTX 3090) and a size whose
                      whole batch fills it (3XL at batch 32); a GPU
                      with more memory trains the config without the key,
                      a few percent faster (training/README.md#micro-batches)
  [train] periodic    true: every ten epochs of the release are planned as the
                      ten-epoch run plans them, so runs of any length share
                      their first epochs and keep their densities: the early
                      boost at any length, a ten-epoch run's contrast chats
                      for every ten epochs, a ten-epoch run's chat phase; on a
                      fresh pool the access rotation advances K epochs in each
                      pool epoch (docs/proposals/scaling.md); not with steps
  [train] plateau     {patience, min_gain, max_steps}: how long to train is
                      found, not set. The learning rate holds while valid
                      answers improve; once `patience` evaluations in a row
                      (every `eval_steps`) gain less than `min_gain` on the
                      best so far, it decays over the `decay` share of the
                      run and the run stops; at most `max_steps`

The skill stream (`data.SkillStream`), what the foundations research
found teaches symbolic skills, on in a config with a `[skills]` share:

  [skills] share      the share of each epoch's rows that are fresh
                      records of the skills, drawn by their generators
                      while training; a problem held out by its key never
                      enters training. The release's records of the type
                      the generators draw anew (`symbolic`) are then left
                      out, unless `[data] weights` names it
  [skills] records    instead of `share`: records per skill over the whole
                      run. The run reads the corpus for its `epochs` and
                      the skill rows on top of them, so its steps grow with
                      the skills' data (no `[train] steps` or `plateau`); with
                      `--smoke`, a 50th of them an epoch
  [skills] profile    with `records`: where in the run the skill rows come,
                      `even` (the default), `rising` (`rise_from`), `late`
                      (`phase_share`) or `blocks` (`blocks`): `data.before`
  [skills] schedule   how often each skill comes: `uniform`, the default
                      (catalogue C3 found none better, F17), or, with
                      `records`, `ordered` (`warmup`, `floor`): the skills
                      with prerequisites come in later, none ever cut; or
                      `gated` (`gate`, `gate_checks`, `kept`): C3c's strict
                      mastery gate, its skill rows drawn as training
                      reaches them so each part follows the evaluations
  [skills] notation   `digits` (the default: the kinds in digits) or `both`:
                      the kinds in words too, each pair sharing a skill's
                      records
  [skills] scramble   with `records`: every record takes another's answers,
                      the control for a claim of transfer
  [skills] limits     leave out the kinds whose answer one pass does not
                      compute (`mul_large`, `binary_enc`, `div_mod`), and
                      their kinds in words; their written steps stay (paper
                      §3.3, `Kind.written`)
  [skills] kinds      the skills drawn (default: all the notation has)
  [skills] languages  their languages (default: `[data] languages`)
  [skills] eval_records  held-out records per skill at each evaluation (512)

A run with skills and a chat phase reads skill rows in the phase too, at
the main phase's share of the rows and in the chat layout, the loss on
their answers (rule 17: a phase without them erased half the skills,
F28); its final model is also scored on the skills asked in the chat
template (`skills_chat` in summary.json, `result.skills_chat`).

Every evaluation then also scores each skill on its held-out records
(`evaluate.skills`), greedy and exact: metrics.jsonl keeps each skill's
share right and the records of it trained on so far, summary.json the
final model's and the step each skill first passed 90% and the records
it had then, run.json how many skills pass and the records each had.
training/skills-over-text.md designs the runs that use them.

`--cpu` trains on the CPU even where there is a GPU: a smoke run of a
tiny config, the way the tests run one.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
import tomllib
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from training import access, access_pool, books, common, data, evaluate, pool, samples, structured_stream, tokenizer
from training.common import CHECKPOINTS, RUNS, SMOKE, append_jsonl, write_json
from training.coverage import Coverage, Rows
from training.model import autocast, build, device_of, export, logit_scale, sizes


def supports_inductor(model):
    return (device_of(model).type == "cuda" and model.config.model_type == "nsm_value_gated"
            and sys.platform == "linux" and torch.cuda.is_bf16_supported(including_emulation=False)
            and importlib.util.find_spec("triton") is not None)


def text_decoder(model, steps):
    """Compile the fixed-shape text pass only. Keep state, export and decoding eager."""
    # The longest measured median break-even was 1,872 steps. Leave room
    # for cold compilation and skip the last short batch of each epoch.
    if steps < 2500 or not supports_inductor(model):
        return model.model
    return torch.compile(model.model, backend="inductor", fullgraph=True, dynamic=False)


def training_geglu(model, version, text_backend, previous):
    """Match the original run on resume, including a short remaining tail."""
    if getattr(model.config, "ffn_activation", None) != "gelu":
        return None
    use = text_backend == "inductor" if previous is None else previous.get("geglu_backend") == "triton"
    if (common.network(version) not in ("2.1", 3, 4, 5, 6, 7, 8, 9) or not use or not supports_inductor(model)
            or torch.are_deterministic_algorithms_enabled()):
        return "torch"
    from training.fused_geglu import Fused
    for layer in model.model.layers:
        layer.training_geglu = Fused.apply
    return "triton"


def training_canon(model, version, text_backend, geglu_backend, previous):
    """Use the verified dense S/M/L kernels. Preserve the prior run's selection."""
    if (version not in ("5.1", 6, "6.1", 7, 8, "8.1", 9) or text_backend != "inductor" or geglu_backend != "triton"
            or model.config.hidden_size not in (320, 448, 576)
            or (previous is not None and previous.get("canon_backend") != "triton")
            or torch.are_deterministic_algorithms_enabled()):
        return "torch"
    from training.fused_canon import Fused
    for layer in model.model.layers:
        if layer.taps is not None:
            layer.training_canon = Fused.apply
    return "triton"


def training_delta(model, version, text_backend, geglu_backend, previous, context=None):
    """Enable only for a compiled fixed-length training pass, honoring the original run on resume.
    `context` is the length of the text rows, the model's positions unless long book rows
    ([books] context) make those longer; the long rows keep the PyTorch recurrence."""
    if (version not in ("6.1", 7, 8, "8.1", 9) or text_backend != "inductor" or geglu_backend != "triton"
            or torch.version.hip is not None or model.config.head_dim != 64
            or (context or model.config.max_position_embeddings) != 512
            or (previous is not None and previous.get("delta_backend") != "triton")
            or torch.are_deterministic_algorithms_enabled()):
        return "torch"
    from training.fused_delta import Fused
    for layer in model.model.layers:
        if layer.edit is not None:
            layer.training_delta = Fused.apply
    return "triton"


def text_ce_backend(version, vocab, geglu_backend, previous):
    """Follow the training kernel selection and preserve older runs' loss arithmetic."""
    if version not in ("4.1", 5, "5.1", 6, "6.1", 7, 8, "8.1", 9) or vocab != 8192 or geglu_backend != "triton":
        return "torch"
    return "triton" if previous is None or previous.get("text_ce_backend") == "triton" else "torch"


def text_labels(batch, instruction_mask=None):
    """The labels of a batch: padding and the rows' masked instruction tokens are -100."""
    labels = batch.masked_fill(batch < 0, -100)
    # The instruction window can end inside this batch. Keep the remaining
    # rows intact and include prompt tokens in the decoder's context.
    if instruction_mask is not None:
        labels[:len(instruction_mask)].masked_fill_(~instruction_mask, -100)
    return labels


def text_loss(model, decoder, batch, batch_size, eos, instruction_mask=None, *, ce_backend="torch"):
    """The variable-length head and loss stay outside the fixed decoder graph."""
    labels = text_labels(batch, instruction_mask)
    ids = batch.masked_fill(batch < 0, eos)
    with autocast(batch.device):
        forward = decoder if len(batch) == batch_size else model.model
        hidden = forward(input_ids=ids, use_cache=False).last_hidden_state
        targets = labels[:, 1:]
        keep = targets != -100
        logits = model.lm_head(hidden[:, :-1][keep])
        labels = targets[keep]
        if (ce_backend == "triton" and logits.is_cuda and logits.dtype == torch.bfloat16
                and logits.is_contiguous() and labels.is_contiguous() and labels.dtype == torch.int64
                and logits.shape[1] == 8192 and 0 < logits.shape[0] <= 262144):
            from training.fused_text_ce import CompactCE
            return CompactCE.apply(logits, labels), keep.sum()
        return F.cross_entropy(logits.float(), labels), keep.sum()


def micro_rows(t: dict) -> int:
    """The rows one forward and backward pass holds: `[train] micro_batch`, else the batch."""
    return int(t.get("micro_batch") or t["batch"])


def check_micro_batch(t: dict) -> None:
    micro = t.get("micro_batch")
    if micro is None:
        return
    if isinstance(micro, bool) or not isinstance(micro, int) or micro < 1 or t["batch"] % micro:
        raise ValueError(f"train.micro_batch {micro!r} must be a whole divisor of train.batch {t['batch']}")


def text_step(model, decoder, batch, t: dict, eos, instruction_mask=None, *, ce_backend="torch",
              long_rows=None, span: int = 1, eager_short_tail: bool = True):
    """A step's gradients and its loss: the whole batch at once, or with `[train] micro_batch`
    that many rows at a time, each part's loss weighted by its share of the batch's targets.
    The gradient is then the whole batch's (only the rounding of its sums differs), so the
    recipe is the same: this saves memory, it changes nothing that is learnt.

    `long_rows` marks the rows of book passages read in rows of `span` rows
    (`[books] context`): each `span` of them, in order, is one long row. They go
    through the model apart from the other rows, which keep their own rows."""
    if long_rows is not None and bool(long_rows.any()):
        return long_step(model, decoder, batch, t, eos, instruction_mask, long_rows, span, ce_backend,
                         eager_short_tail=eager_short_tail)
    micro = micro_rows(t)
    if micro >= len(batch):
        loss, n = text_loss(model, decoder, batch, t["batch"], eos, instruction_mask,
                            ce_backend=ce_backend)
        loss.backward()
        return loss, n
    total = (text_labels(batch, instruction_mask)[:, 1:] != -100).sum()
    summed = torch.zeros((), device=batch.device, dtype=torch.float64)
    for i in range(0, len(batch), micro):
        part = batch[i:i + micro]
        mask = instruction_mask[i:i + micro] if instruction_mask is not None and i < len(instruction_mask) else None
        if not (text_labels(part, mask)[:, 1:] != -100).any():
            continue                                    # nothing to learn in these rows
        loss, n = text_loss(model, decoder, part, micro, eos, mask, ce_backend=ce_backend)
        (loss * (n / total)).backward()
        summed += loss.detach().to(torch.float64) * n
    return (summed / total).float(), total


def long_step(model, decoder, batch, t: dict, eos, instruction_mask, long_rows, span: int, ce_backend,
              *, eager_short_tail: bool = True):
    """`text_step` of a batch with long rows: the short rows in parts of `[train] micro_batch`
    rows (all of them without it), then the long rows, as many a pass as hold that many
    tokens; each part weighted by its share of the batch's targets."""
    if int(long_rows.sum()) % span:
        raise ValueError(f"a batch holds {int(long_rows.sum())} rows of long rows of {span}")
    mask = None
    if instruction_mask is not None:
        mask = torch.ones(batch.shape, dtype=torch.bool, device=batch.device)
        mask[:len(instruction_mask)] = instruction_mask
    short, long = batch[~long_rows], batch[long_rows].reshape(-1, span * batch.shape[1])
    short_mask = mask[~long_rows] if mask is not None else None
    micro = micro_rows(t)
    # A partial final batch can introduce a short shape used just once.
    # Keep full micro-batches and the usual long book rows on the compiled path.
    tail = eager_short_tail and len(batch) < t["batch"]
    parts = [(short[i:i + micro], short_mask[i:i + micro] if short_mask is not None else None)
             for i in range(0, len(short), micro)]
    wide = max(1, micro // span)
    parts += [(long[i:i + wide], None) for i in range(0, len(long), wide)]
    counts = [(text_labels(part, m)[:, 1:] != -100).sum() for part, m in parts]
    total = sum(counts)
    summed = torch.zeros((), device=batch.device, dtype=torch.float64)
    for (part, m), n_part in zip(parts, counts):
        if not bool(n_part):
            continue                                    # nothing to learn in these rows
        expected = micro if tail and part.shape[1] == batch.shape[1] else len(part)
        loss, n = text_loss(model, decoder, part, expected, eos, m, ce_backend=ce_backend)
        (loss * (n / total)).backward()
        summed += loss.detach().to(torch.float64) * n
    return (summed / total).float(), total


def deterministic() -> None:
    """The kernels that give the same result in every run: cuBLAS with a fixed workspace
    (set before its first call) and PyTorch's deterministic algorithms, which raise where
    an op has none. Two runs of one config and seed then give bit-identical weights on any
    machine with the same GPU, image and packages (training/README.md#deterministic-runs)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


def lr_at(step: int, total: int, t: dict) -> float:
    """Warm up, hold, then decay linearly to `min_lr` over the last `decay` of the steps."""
    if step < t["warmup"]:
        return t["lr"] * (step + 1) / t["warmup"]
    start = int(total * (1 - t["decay"]))
    if step < start:
        return t["lr"]
    return t["min_lr"] + (t["lr"] - t["min_lr"]) * max(0.0, (total - step) / max(1, total - start))


def prepare_text_schedule(t: dict, arch: str, epochs: int, previous: dict | None) -> None:
    """Keep the original schedule on older runs and outside the ten-epoch Value + Gated recipe.
    A periodic run (`[train] periodic`) keeps the boost at any length: its first epochs
    are those of the ten-epoch run."""
    if ((epochs != 10 and not t.get("periodic")) or arch != "value_gated" or t.get("steps") or t.get("plateau")
            or (previous is not None and "early_lr_boost" not in previous)):
        t.pop("early_lr_boost", None)


def text_lr_at(step: int, total: int, t: dict, counts: list[int], boost: tuple[int, int] | None = None) -> float:
    """Scale the warm-up and first epoch, then taper to the original rate by epoch six.
    `boost` gives those two steps when an epoch is not the release's (a fresh pool's)."""
    rate = lr_at(step, total, t)
    if "early_lr_boost" not in t:
        return rate
    first, end = boost or (counts[0], sum(counts[:5]))
    if step >= end:
        return rate
    # a run shorter than the taper (a periodic smoke run of one epoch) holds the boost to its end
    fraction = 1.0 if end <= first else min(1.0, (end - step) / (end - first))
    return rate * (1.0 + t["early_lr_boost"] * fraction)


def chat_target(chat, total_steps, per_ten=None):
    """Keep the original tail length when sharing the family draw across phases. A periodic
    run's tail is a ten-epoch run's: `per_ten`, its steps per ten epochs of the release."""
    return max(1, round(float(chat.get("share", 0.05)) * (per_ten or total_steps)))


def periodic_plan(epochs: int, k_pool: int, counts: list[int]) -> dict:
    """What `[train] periodic` plans per ten epochs of the release, so that a run of any
    length reads its first epochs as the ten-epoch run does and keeps its densities:
    `cycles`, ten-epoch spans of the release (a fresh pool's epoch is `k_pool` of them),
    which scale the contrast chats; `per_ten`, the steps of one span, which set the chat
    phase; `boost`, the early boost's steps where a pool's epochs are longer."""
    k = max(1, k_pool)
    plan = {"cycles": epochs * k / 10, "per_ten": round(sum(counts) * 10 / (epochs * k))}
    if k > 1:
        release_epoch = counts[0] / k
        plan["boost"] = (round(release_epoch), round(5 * release_epoch))
    return plan


def step_counts(rows_of, batch: int, epochs: int, steps: int | None = None) -> list[int]:
    """Steps of each epoch, from `rows_of(epoch)`, its sequences: `epochs`
    whole epochs, or, given `steps`, as many epochs as reach that many
    steps, the last one cut short."""
    if not steps:
        return [math.ceil(rows_of(e) / batch) for e in range(epochs)]
    counts: list[int] = []
    while sum(counts) < steps:
        counts.append(math.ceil(rows_of(len(counts)) / batch))
    counts[-1] -= sum(counts) - steps
    return counts


class Plateau:
    """`[train] plateau`: the step to stop at, found from the evaluations. Valid answers
    that gain at least `min_gain` on the best so far keep the learning rate held; after
    `patience` evaluations in a row without such a gain the run decays over the `decay`
    share of its steps, the hold being the rest: it stops at step / (1 - decay)."""

    def __init__(self, cfg: dict, decay: float, saved: dict | None = None):
        self.patience = int(cfg.get("patience", 3))
        self.min_gain = float(cfg.get("min_gain", 0.005))
        self.decay = decay
        saved = saved or {}
        self.best = saved.get("best", -1.0)
        self.waited = saved.get("waited", 0)
        self.stop_at = saved.get("stop_at")

    def state(self) -> dict:
        return {"best": self.best, "waited": self.waited, "stop_at": self.stop_at}

    def seen(self, accuracy: float, step: int) -> int | None:
        """After an evaluation at `step`: the step to stop at, when this one makes the plateau."""
        if self.stop_at is not None:
            return None
        if accuracy >= self.best + self.min_gain:
            self.best, self.waited = accuracy, 0
            return None
        self.best = max(self.best, accuracy)
        self.waited += 1
        if self.waited < self.patience:
            return None
        self.stop_at = math.ceil(step / (1 - self.decay))
        return self.stop_at


def optimizer_of(model, t: dict) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"]},
                              {"params": rest, "weight_decay": 0.0}],
                             lr=t["lr"], betas=tuple(t["betas"]), eps=1e-8,
                             fused=device_of(model).type == "cuda")


def skill_stream(cfg: dict, tok, eos: int, seed: int, state: dict | None = None, scale: float = 1.0):
    """The config's skill stream, or None where `[skills]` gives no share and
    no records; `scale` multiplies the records per skill (a smoke run's)."""
    s = cfg.get("skills") or {}
    if not s.get("share") and not s.get("records"):
        return None
    records = max(1, round(float(s["records"]) * scale)) if s.get("records") else None
    try:
        return data.SkillStream(tok, s.get("languages") or cfg["data"]["languages"], cfg["model"]["context"],
                                eos, seed, float(s["share"]) if s.get("share") else None,
                                s.get("schedule", "uniform"), s.get("generators", "symbolic"), s.get("kinds"),
                                state, records, s.get("profile", "even"), s, s.get("notation", "digits"),
                                bool(s.get("scramble")), bool(s.get("limits")))
    except ValueError as e:
        raise SystemExit(str(e))


def structured_stream_of(cfg: dict, tok, seed: int, context: int, langs):
    """The config's stream of fresh `structured` records (`[structured] share`), or None."""
    share = (cfg.get("structured") or {}).get("share")
    if not share:
        return None
    try:
        return structured_stream.Stream(tok, langs, context, seed, float(share))
    except ValueError as e:
        raise SystemExit(str(e))


def skill_row(found: dict, trained: dict | None = None) -> dict:
    """An evaluation of the skills, as metrics.jsonl keeps it: each skill's
    share right, and the skill rows and each skill's records trained on so far."""
    return {"passed": found["passed"], "total": found["total"], "mean": found["mean"],
            "accuracy": {k: v["accuracy"] for k, v in found["kinds"].items()},
            **({"rows": trained["rows"], "records": trained["records"]} if trained else {})}


def hf_tokenizer(tok, chat: bool):
    """The tokenizer saved beside weights. It carries the chat template
    only where those weights were trained in it (`chat`): a model that
    never read the template's tokens answers a templated prompt with a
    story of its own, so `apply_chat_template` must not be offered."""
    from transformers import PreTrainedTokenizerFast
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=common.EOS, bos_token=common.EOS,
                                 pad_token=common.EOS)
    if chat and tok.token_to_id("<|user|>") is not None:
        hf.chat_template = common.CHAT_TEMPLATE
    return hf


def chat_step(model, ids, targets, t: dict):
    """A chat step's gradients, its loss and the targets it learnt from: the loss on the
    assistant turns, `[train] micro_batch` rows at a time when it is set, weighted as in
    `text_step`, so the gradient is the whole batch's."""
    keep = targets != -100
    total = keep.sum()
    micro = micro_rows(t)
    summed = torch.zeros((), device=ids.device, dtype=torch.float64)
    for i in range(0, len(ids), micro):
        part = keep[i:i + micro]
        if not part.any():
            continue
        with autocast(ids.device):
            hidden = model.model(input_ids=ids[i:i + micro], use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[:, :-1][part]).float()
            loss = F.cross_entropy(logits, targets[i:i + micro][part])
        (loss * (part.sum() / total) if micro < len(ids) else loss).backward()
        summed += loss.detach().to(torch.float64) * part.sum()
    return (summed / total).float(), keep


def chat_phase(model, opt, recs, tok, eos: int, context: int, seed: int, target: int, t: dict,
               lr_at, metrics: Path, step0: int, epoch: float, tokens: int,
               stream=None, share: float = 0.0, found: dict | None = None,
               questions: list | None = None, question_share: float = 0.0,
               asked: dict | None = None, *,
               instruction_rate: float = 0.0, languages=(), instruction_stats=None,
               instruction_rows: int | None = None, dialogue_config=None, dialogue_stats=None,
               contrast_config=None, contrast_stats=None, padding=None, ema: bool = False,
               usage=None) -> tuple[int, int]:
    """The chat phase (§7 of docs/proposals/chat.md): up to `target` steps
    of `t["batch"]` sequences of the chat layout alone, the loss on the
    assistant turns only (their `<|end|>` included), at the learning rate
    `lr_at(step)`. With a skill `stream`, `share` of those sequences are
    its fresh records, also in the chat layout, spread among the corpus's
    (`SkillStream.chat_rows`); `found` gets their rows and records. With
    book `questions` (`books.question_records`), `question_share` of the
    rows the phase reads, drawn among the corpus's, are theirs instead, in
    the chat layout; `asked` gets their rows and records.
    `instruction_rate` targets a fraction of corpus rows for extra turns
    in the padding. `instruction_stats` reports what actually fit. A row
    goes to `metrics` every `t["log_every"]` steps, numbered on from
    `step0`. With `ema`, replace the final parameters with their late
    exponential average. Returns the steps taken and updated token count."""
    # vg3 exports a late exponential average. The optimizer always sees
    # the live weights. Resumes replay chat from the last text checkpoint.
    params = list(model.parameters()) if ema and target >= 2 else []
    average = None
    steps = 0
    device = device_of(model)
    model.train()
    batches = chat_batches(recs, tok, eos, context, seed, target, t["batch"], stream, share, found,
                           questions, question_share, asked, instruction_rate, languages, instruction_stats,
                           instruction_rows, dialogue_config, dialogue_stats,
                           contrast_config=contrast_config, contrast_stats=contrast_stats, padding=padding,
                           trace=usage.begin() if usage is not None else None)
    for ids, targets, fill in batches:
        ids = ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        for group in opt.param_groups:
            group["lr"] = lr_at(steps)
        loss, keep = chat_step(model, ids, targets, t)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        steps += 1
        if usage is not None:
            usage.stop += len(ids)
        if params and steps >= target // 2:
            with torch.no_grad():
                if average is None:
                    average = [p.detach().clone() for p in params]
                else:
                    torch._foreach_lerp_(average, params, 0.01)
        tokens += int(keep.sum())
        if steps % t["log_every"] == 0 or steps == target:
            append_jsonl(metrics, {"kind": "train", "phase": "chat", "step": step0 + steps,
                                   "epoch": epoch, "tokens": tokens, "lr": opt.param_groups[0]["lr"],
                                   "loss": float(loss.detach()), "fill": round(fill, 4)})
            if steps % (t["log_every"] * 10) == 0:
                print(f"chat step {steps}/{target} loss {float(loss.detach()):.4f}", flush=True)
    if average is not None:
        with torch.no_grad():
            torch._foreach_copy_(params, average)
    return steps, tokens


def chat_batches(recs, tok, eos, context, seed, target, batch_size, stream=None, share=0., found=None,
                 questions=None, question_share=0., asked=None, instruction_rate=0., languages=(),
                 instruction_stats=None, instruction_rows=None, dialogue_config=None, dialogue_stats=None,
                 save=None, contrast_config=None, contrast_stats=None, padding=None, trace=None):
    """The actual model inputs and shifted targets, also used by the CPU audit."""
    # the phase reads at most `target` steps: a fresh pool's records, many times that, are sampled
    # down to about a fifth more than the phase can read before they are laid out in the template
    if dialogue_config:
        from training import dialogue
        seqs, fill, masks = dialogue.replay(recs, tok, eos, context, seed, target * batch_size, trace=trace)
    else:
        want = 1.2 * target * batch_size * context
        if sum(r.size + 16 for r in recs) > want:
            sample, have = [], 0
            for r in random.Random(f"chat-sample:{seed}").sample(recs, len(recs)):
                if have >= want:
                    break
                sample.append(r)
                have += r.size + 16
            recs = sample
        seqs, fill, masks = data.packed(recs, context, eos, seed, 0, tok, {"chat": 1.0},
                                       answer_only=True, trace=trace)
    total = min(target * batch_size, len(seqs))
    n_skills = 0
    if stream is not None and 0 < share < 1:
        # the phase reads at most one pass over the corpus's rows: the skill rows are `share` of what it reads
        total = min(target * batch_size, math.floor(len(seqs) / (1 - share)))
        n_skills = round(total * share)
    if n_skills:
        rows, row_masks, counts = stream.chat_rows(n_skills)
        n_text = min(len(seqs), total - len(rows))
        at = torch.zeros(n_text + len(rows), dtype=torch.bool)
        at[random.Random(f"chat-skills-at:{seed}").sample(range(len(at)), len(rows))] = True
        mixed, mixed_masks = torch.empty((len(at), context), dtype=seqs.dtype), torch.empty((len(at), context), dtype=masks.dtype)
        mixed[~at], mixed_masks[~at] = seqs[:n_text], masks[:n_text]
        mixed[at], mixed_masks[at] = rows, row_masks
        held = mixed >= 0
        fill = float(held.float().mean())
        if found is not None:
            found.update({"rows": len(rows), "share": round(len(rows) / len(at), 5), "records": counts,
                          "token_share": round(float(held[at].sum() / held.sum()), 5)})
        seqs, masks = mixed, mixed_masks
        if trace is not None:
            trace.remap((~at).nonzero().flatten().numpy())
    if trace is not None:
        trace.remap(torch.arange(total).numpy())
    n_questions = 0
    if questions and question_share:
        q_seqs, _, q_masks = data.packed(questions, context, eos, seed, 0, tok, {"chat": 1.0}, answer_only=True)
        rows = min(len(seqs), target * batch_size)
        skill_at = at[:rows] if n_skills else torch.zeros(rows, dtype=torch.bool)
        free = [i for i in range(rows) if not skill_at[i]]
        n_questions = min(len(q_seqs), len(free), round(rows * question_share))
        places = torch.tensor(sorted(random.Random(f"chat-questions-at:{seed}").sample(free, n_questions)),
                              dtype=torch.long)
        seqs, masks = seqs.clone(), masks.clone()
        seqs[places], masks[places] = q_seqs[:n_questions].to(seqs.dtype), q_masks[:n_questions].to(masks.dtype)
        if trace is not None:
            trace.replace(places.numpy())
        held = seqs[:rows] >= 0
        fill = float(held.float().mean())
        if asked is not None:
            used = int((data.rows_of(questions, context, seed, 0, tok, {"chat": 1.0}) < n_questions).sum())
            asked.update({"rows": n_questions, "share": round(n_questions / rows, 5), "records": used,
                          "token_share": round(float(held[places].sum() / held.sum()), 5),
                          "answer_tokens": int(masks[places].sum())})
    if instruction_rate or dialogue_config or contrast_config or padding:
        from training.instructions import insert
        # Select only the rows that survive both mixes, in corpus order.
        eligible = torch.ones(total, dtype=torch.bool)
        if n_skills:
            eligible[at[:total]] = False
        if n_questions:
            eligible[places] = False
    if dialogue_config:
        if dialogue_stats is None:
            dialogue_stats = {}
        cells, ledger = dialogue.insert(seqs[:total], masks[:total], eligible.nonzero().flatten().tolist(),
                                        tok, eos, seed, languages, dialogue_config, save, trace=trace)
        if trace is not None:
            trace.replace(list(ledger))
        eligible[list(ledger)] = False
        dialogue_stats.update(rows=len(ledger), total_rows=total, share=len(ledger)/total)
    if contrast_config:
        from training import contrast
        if contrast_stats is None:
            contrast_stats = {}
        reserved = contrast.insert(seqs[:total], masks[:total], eligible.nonzero().flatten().tolist(),
                                   tok, eos, seed, languages, contrast_config, contrast_stats, save, trace=trace)
        if trace is not None:
            trace.replace(list(reserved))
        eligible[list(reserved)] = False
    if instruction_rate:
        indices = eligible.nonzero().flatten()[:instruction_rows]
        extra_seqs, extra_masks = seqs[indices], masks[indices]
        stats = insert(extra_seqs, extra_masks, tok, eos, languages, seed, instruction_rate)
        seqs[indices], masks[indices] = extra_seqs, extra_masks
        if instruction_stats is not None:
            instruction_stats.update(stats)
        print(f"chat instructions: {stats}", flush=True)
    if padding:
        padding.fill(seqs[:total], masks[:total], eligible, eos, "chat", save, trace=trace)
    if total and (instruction_rate or dialogue_config or contrast_config or padding):
        held = seqs[:total] >= 0
        fill = float(held.float().mean())
        if n_skills and found is not None:
            found["token_share"] = round(float(held[at[:total]].sum() / held.sum()), 5)
        if n_questions and asked is not None:
            asked["token_share"] = round(float(held[places].sum() / held.sum()), 5)
    print(f"chat phase: up to {target:,} steps, loss on assistant turns only"
          + (f", {n_skills:,} skill rows ({share:.3f} of the rows)" if n_skills else "")
          + (f", {n_questions:,} book question rows" if n_questions else ""), flush=True)
    for b in range(0, min(len(seqs), total), batch_size):
        batch = seqs[b:b + batch_size].long()
        labels = batch.masked_fill(batch < 0, -100)
        labels.masked_fill_(masks[b:b + batch_size] == 0, -100)
        targets = labels[:, 1:]
        if dialogue_config:
            dialogue.count_batch(ledger, b, targets)
        if contrast_config:
            contrast.count(reserved, b, targets, contrast_stats)
        yield batch.masked_fill(batch < 0, eos), targets, fill
    if contrast_config and reserved:
        raise ValueError("unread contrast rows")
    if dialogue_config:
        dialogue.report(cells, ledger, dialogue_stats)
        print(f"dialogue: {dialogue_stats['records']:,} records, {dialogue_stats['targets']:,} targets "
              f"on {dialogue_stats['rows']:,}/{total:,} rows", flush=True)


def chat_questions(corpus, tok, eos: int, context: int, rows: int, chars: int, seed: int) -> list:
    """Enough book question records (`books.question_records`) to fill
    `rows` rows of the chat layout, counted from a first sample."""
    if rows <= 0:
        return []
    first = books.question_records(corpus.train, tok, 500, chars, str(seed))
    if not first:
        return []
    per_row = len(first) / len(data.packed(first, context, eos, seed, 0, tok, {"chat": 1.0})[0])
    need = math.ceil(rows * per_row * 1.05) + 50
    print(f"book questions for the chat phase: {need:,} records for {rows:,} rows", flush=True)
    return books.question_records(corpus.train, tok, need, chars, str(seed)) if need > len(first) else first


def chat_evaluation(model, sets: dict, tok, eos: int, context: int) -> dict:
    """`evaluate.evaluate` of the sets read in the chat layout: each answer
    an assistant turn that must end with `<|end|>` to count."""
    chat_sets, cats = evaluate.in_layout(sets, tok, "chat", context)
    results, _ = evaluate.evaluate(model, chat_sets, eos, cats, tok=tok, layout="chat")
    return results


def skills_report(found: dict, passed: dict[str, int]) -> str:
    """The final model's skills, as the end of a run prints them: how many
    pass, then each skill's share right and the step it first passed."""
    lines = [f"skills: {found['passed']} of {found['total']} pass {found['threshold']:.0%} "
             f"(mean {found['mean']:.3f}; " + ", ".join(f"{k} {v:.3f}" for k, v in found["by_lang"].items()) + ")"]
    for kind, v in sorted(found["kinds"].items(), key=lambda kv: (-(kv[1]["accuracy"] or 0), kv[0])):
        at = f"passed at step {passed[kind]:,}" if kind in passed else "not passed"
        lines.append(f"  {kind:24s} {v['accuracy'] or 0:6.3f}  {v['right']:4d}/{v['records']:<4d} "
                     f"{'fact ' if v['fact'] else ''}{at}")
    return "\n".join(lines)


def unfinished(root: Path, ckpt_root: Path, suffix: str) -> str | None:
    """The newest run ending in `suffix` that is still running and has a last.pt."""
    found = []
    for path in root.glob(f"*{suffix}/run.json"):
        info = common.read_json(path)
        if info.get("status") == "running" and (ckpt_root / path.parent.name / "last.pt").exists():
            found.append((info.get("started", ""), path.parent.name))
    return max(found)[1] if found else None


def keep_rows(metrics: Path, step: int) -> None:
    """Drop the rows a resumed run will write again: those after `step`."""
    if not metrics.exists():
        return
    rows = [line for line in metrics.read_text(encoding="utf-8").splitlines()
            if line and json.loads(line)["step"] <= step]
    metrics.write_text("".join(f"{line}\n" for line in rows), encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    legacy = ap.add_mutually_exclusive_group()
    legacy.add_argument("--legacy-qwen3", action="store_true", help="train the previous Qwen3 decoder for compatibility")
    legacy.add_argument("--legacy-vg2", action="store_true", help="retain the original vg2 training arithmetic and id")
    legacy.add_argument("--legacy-vg2.1", dest="legacy_vg21", action="store_true",
                        help="retain the original vg2.1 training arithmetic and id")
    legacy.add_argument("--legacy-vg3", dest="legacy_vg3", action="store_true",
                        help="retain vg3: its tokenizer, which splits some decisive words, and its id")
    legacy.add_argument("--legacy-vg3.1", dest="legacy_vg31", action="store_true",
                        help="retain the vg3.1 decoder, whole-word tokenizer and run id")
    legacy.add_argument("--legacy-vg8.1", dest="legacy_vg81", action="store_true",
                        help="train the vg8.1 decoder with one hard refinement and a final Binding read")
    legacy.add_argument("--legacy-vg8", action="store_true",
                        help="train vg8 with compiled short slices in partial mixed batches")
    legacy.add_argument("--legacy-vg7", action="store_true",
                        help="train the vg7 decoder without the Binding attention head")
    legacy.add_argument("--legacy-vg6.1", dest="legacy_vg61", action="store_true",
                        help="train the vg6.1 decoder without conditional FFN reuse")
    legacy.add_argument("--legacy-vg6", action="store_true", help="retain the original vg6 training arithmetic and id")
    legacy.add_argument("--legacy-vg5.1", dest="legacy_vg51", action="store_true",
                        help="retain the vg5.1 network, training arithmetic and id")
    legacy.add_argument("--legacy-vg5", action="store_true", help="retain the original vg5 training arithmetic and id")
    legacy.add_argument("--legacy-vg4.1", dest="legacy_vg41", action="store_true",
                        help="retain the vg4.1 network, text loss and id")
    legacy.add_argument("--legacy-vg4", action="store_true", help="retain the original vg4 training arithmetic and id")
    ap.add_argument("--backend", choices=common.BACKENDS, help="layout override for historical Qwen3 runs")
    ap.add_argument("--instruction-rate", type=float, help="share of eligible rows to fill in place (default 0.5, 0 disables)")
    ap.add_argument("--no-contrast", action="store_true", help="replay without the contrast family stream")
    ap.add_argument("--no-books", action="store_true", help="omit the external books and their evaluation")
    ap.add_argument("--book-schedule", choices=data.BOOK_SCHEDULES, help="override an enabled [books] schedule")
    ap.add_argument("--book-min-passes", type=int, help="full prose passes in the mixed schedule (default 1, smoke 0). "
                         "Use 0 for the sampled mix alone")
    ap.add_argument("--epochs", type=int, help="instead of the config's")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on a sliver of the data, into runs/_smoke/")
    ap.add_argument("--tag", help="a word that ends the run's name, for an id of its own: "
                                  "<date>_<name>-<tag>_d<version>_s<seed> (training/README.md#run-ids)")
    ap.add_argument("--force", action="store_true", help="replace a run of the same id")
    ap.add_argument("--resume", action="store_true",
                    help="continue the newest unfinished run of this config and seed, or start one")
    ap.add_argument("--save-minutes", type=float, default=0.0,
                    help="also save last.pt during an epoch this often (0: at the end of an epoch only)")
    ap.add_argument("--cpu", action="store_true", help="train on the CPU even where there is a GPU")
    ap.add_argument("--bench", action="store_true",
                    help="ask the final model the bench in the chat template before the run is done "
                         "(training.bench <run> --chat): for the cloud, where nothing asks it later")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic kernels, so a repeat gives the same weights "
                         "(also [train] deterministic = true; training/README.md#deterministic-runs)")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    cuda = device.type == "cuda"

    if (resolved := common.config_path(a.config)) != a.config:
        # an old name, or a name without its folder (training/configs/README.md#old-names)
        print(f"{a.config.as_posix()} is {resolved.as_posix()}", flush=True)
        a.config = resolved
    cfg = tomllib.loads(a.config.read_text(encoding="utf-8"))
    t, m, d = cfg["train"], cfg["model"], cfg["data"]
    if a.deterministic:
        t["deterministic"] = True       # kept in run.json's config, like the rest of [train]
    if t.get("deterministic"):
        deterministic()
    if a.legacy_qwen3:
        m["arch"] = "qwen3"
    try:                                 # the code's decoder version, named by the run (common.DECODERS)
        legacy_vg = dict(legacy_vg2=a.legacy_vg2, legacy_vg21=a.legacy_vg21, legacy_vg3=a.legacy_vg3,
                         legacy_vg31=a.legacy_vg31, legacy_vg4=a.legacy_vg4, legacy_vg41=a.legacy_vg41,
                         legacy_vg5=a.legacy_vg5, legacy_vg51=a.legacy_vg51, legacy_vg6=a.legacy_vg6,
                         legacy_vg61=a.legacy_vg61, legacy_vg7=a.legacy_vg7, legacy_vg8=a.legacy_vg8,
                         legacy_vg81=a.legacy_vg81)
        code_version = common.arch_version(m["arch"], **legacy_vg)
    except ValueError as e:
        ap.error(str(e))
    if m.setdefault("arch_version", code_version) != code_version:
        ap.error(f"the config asks for {m['arch']} v{m['arch_version']}; this code trains v{code_version}")
    if a.backend is not None:
        m["backend"] = a.backend
    scale = logit_scale(m)
    epochs = 1 if a.smoke else (a.epochs or t["epochs"])
    periodic = bool(t.get("periodic"))       # every ten epochs planned as a ten-epoch run: periodic_plan
    if a.book_schedule:
        cfg.setdefault("books", {})["schedule"] = a.book_schedule
    if a.book_min_passes is not None:
        cfg.setdefault("books", {})["min_passes"] = a.book_min_passes
    try:
        book_cfg = cfg["books"] = common.book_config(cfg, disable=a.no_books, smoke=a.smoke)
    except ValueError as e:
        ap.error(str(e))
    use_books = book_cfg["enabled"]
    if a.book_schedule and not use_books:
        ap.error("--book-schedule requires books.enabled")
    book_span = 1                             # rows a book passage's row spans: [books] context
    if use_books:
        try:
            book_span = books.book_context(book_cfg, m["context"]) // m["context"]
        except ValueError as e:
            ap.error(str(e))
    if book_span > 1 and t["batch"] % book_span:
        ap.error(f"books.context needs train.batch to be a whole number of its rows ({book_span})")
    if book_span > 1 and cfg.get("skills"):
        ap.error("books.context above the model's context does not take the skill stream yet")
    long_records = bool(use_books and book_cfg.get("records"))
    if long_records and book_span == 1:
        ap.error("books.records needs books.context above the model's context")
    # the longest record train keeps: one of a long row, where those rows take the corpus's records
    longest = book_span * m["context"] if long_records else m["context"]
    steps = None if (a.smoke or a.epochs) else (t["plateau"]["max_steps"] if t.get("plateau") else t.get("steps"))
    if use_books and steps and (not book_cfg["fixed_rows"] or book_cfg["schedule"] not in ("mixed", "none")):
        ap.error("a step budget needs the fixed-row mixed or none book schedule")
    chat_cfg = cfg.setdefault("chat", {})
    if a.bench and not (chat_cfg.get("enabled") or (d.get("layouts") or {}).get("chat")):
        ap.error("--bench asks in the chat template: the run needs a chat phase or the chat layout")
    if a.no_contrast:
        common.disable_contrast(cfg)
    use_padding = common.standard_contrast(cfg)
    if use_padding:
        d["contrast"] = True
    if "refinement" in chat_cfg:
        ap.error("remove [chat.refinement] to use scheduled rows, or use training.chat_phase for a continuation")
    if a.instruction_rate is not None:
        chat_cfg["instruction_rate"] = a.instruction_rate
    instruction_rate = chat_cfg["instruction_rate"] = common.instruction_rate(cfg)
    from training.dialogue import options
    dialogue_config = options(chat_cfg, d["languages"], a.smoke)
    dialogue_stats = {}
    from training import contrast
    contrast_config = contrast.options(chat_cfg, d["languages"], a.smoke)
    contrast_stats = {}
    if instruction_rate:
        chat_cfg["instruction_rows"] = common.INSTRUCTION_ROWS
    if a.tag is not None:
        cfg["tag"] = a.tag
    try:
        config = cfg["name"]
        unversioned = common.run_name(cfg, legacy_qwen3=a.legacy_qwen3, versioned=False)
        cfg["name"] = common.run_name(cfg, legacy_qwen3=a.legacy_qwen3, **legacy_vg)
    except ValueError as e:
        ap.error(str(e))
    langs = d["languages"]
    dataset = common.dataset(langs)
    version = dataset["version"]
    tok_name = tokenizer.for_config(cfg, version)
    tok = tokenizer.load(tok_name)
    eos = data.eos_id(tok)
    layouts = d.get("layouts")
    if layouts is not None:
        if not set(layouts) <= set(data.LAYOUTS) or sum(layouts.values()) <= 0:
            raise SystemExit(f"data.layouts names no layout: {layouts}")
        if "chat" in layouts and tok.token_to_id("<|user|>") is None:
            raise SystemExit(f"{tok_name} has no chat template tokens: train it again")

    run_id = common.run_id(cfg["name"], version, a.seed)
    root, ckpt_root = (SMOKE if a.smoke else RUNS), CHECKPOINTS / ("_smoke" if a.smoke else "")
    state = None                     # what last.pt holds, when resuming
    if a.resume:
        # A run begun before decoder versions has the name without them, and one begun
        # before its config was renamed has the old name (renamed.tsv); each keeps its own.
        names = [*common.run_names(cfg["name"], config), *common.run_names(unversioned, config)]
        found = next(filter(None, (unfinished(root, ckpt_root, f"_{name}_d{version}_s{a.seed}")
                                   for name in names)), None)
        if found:
            run_id = found
            before = common.read_json(root / run_id / "run.json")
            saved = before["config"]["model"]
            # The same recipe name was used by Qwen3 before the switch.
            # Its optimizer slots must stay paired with the original decoder.
            arch, saved_version = common.decoder(before)
            if a.legacy_qwen3 and arch != "qwen3":
                raise SystemExit("--legacy-qwen3 conflicts with the checkpoint architecture")
            if any(legacy_vg.values()) and arch != "value_gated":
                raise SystemExit("legacy Value + Gated flag conflicts with the checkpoint architecture")
            expected = common.arch_version(arch, **legacy_vg)
            if saved_version != expected:
                raise SystemExit(f"{run_id} trains {arch} v{saved_version}, and this code has "
                                 f"v{expected}: the version differs. "
                                 f"Resume it with the code it began with (git in its run.json); "
                                 f"see {common.RUN_IDS}")
            m["arch"], m["arch_version"] = arch, saved_version
            cfg["name"] = before["config"].get("name", cfg["name"])
            previous = common.backend(saved, historical=arch == "qwen3")
            if m.setdefault("backend", previous) != previous:
                raise SystemExit("model.backend changed since the checkpoint")
            if logit_scale(saved) != scale:
                raise SystemExit("model.logit_scale changed since the checkpoint")
            state = torch.load(ckpt_root / run_id / "last.pt", map_location="cpu", weights_only=False)
            state.setdefault("next_batch", 0)    # a last.pt saved at the end of an epoch
    # Record the effective layout even when no flag or TOML setting was given.
    m["backend"] = common.backend(m)
    if m["arch"] == "value_gated" and m["backend"] != "packed":
        ap.error("--backend native requires --legacy-qwen3 or an existing native Qwen3 run")
    folder = root / run_id
    ckpt = ckpt_root / run_id
    if state is not None:
        print(f"{run_id}: resuming after step {state['step']} (epoch {state['epoch']}, "
              f"next batch {state['next_batch']})", flush=True)
    elif taken := common.clash(folder, ckpt, index=None if a.smoke else RUNS / "index.jsonl"):
        # A new run never writes into another's folders: the id names the recipe, not the
        # decoder or the code, and the same name the same day is the same id (2026-12-28, F44).
        if not a.force:
            raise SystemExit(f"{run_id}: {taken}. --tag <word> gives this run an id of its own "
                             f"({common.run_id(cfg['name'] + '-<word>', version, a.seed)}), --force deletes "
                             f"that run; see {common.RUN_IDS}")
        print(f"{run_id}: --force replaces what is there: {taken}", flush=True)
        shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(ckpt, ignore_errors=True)
        if not a.smoke:
            common.drop_rows(RUNS / "index.jsonl", run_id)
    folder.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)

    print(f"{run_id}: {m['arch']} ({m['backend']}), reading the datasets {version} with {tok_name}", flush=True)
    pins = access_pool.pins(d)
    need_levels = use_books and book_cfg["schedule"] in ("ordered", "levels")
    levels = {lang: {} for lang in langs} if need_levels else {}
    if need_levels or pins:
        hashes = common.stats()["sha256"]
        for lang in langs:
            path = f"{lang}/records.yaml"
            if common.sha256(common.DATASETS / path) != hashes[path]:
                raise SystemExit(f"{path}: record metadata do not match datasets {version}")
    published_train = Counter()
    types = {lang: data.types(lang, levels=levels.get(lang), train_counts=published_train) for lang in langs}
    k_pool = int(d.get("pool") or 0)
    fresh_pool = bool(d.get("fresh"))
    if fresh_pool and not k_pool:
        ap.error("data.fresh draws a pool: set data.pool")
    pool_meta = None
    if k_pool:
        pool_meta = pool.ensure(langs, k_pool, levels=need_levels, fresh=fresh_pool)
        train_all = []
        for lang in langs:
            texts, kinds, reads = pool.records(version, k_pool, lang, fresh_pool)
            if need_levels:
                path = pool.folder(version, k_pool, fresh_pool) / lang / "layers.json"
                if common.sha256(path) != pool_meta["sha256"][f"{lang}/layers.json"]:
                    raise SystemExit(f"{path}: pool layers changed")
                extra = common.read_json(path)
                start = pool_meta["languages"][lang]["release_train"]
                levels[lang].update((s.strip("\n"), v) for s, v in zip(texts[start:], extra, strict=True))
            encoded = data.encode(tok, lang, "train", kinds, texts)
            for r in encoded:
                r.reads = reads[r.index]
            train_all += encoded
    else:
        train_all = [r for lang in langs for r in data.encode(tok, lang, "train", types[lang])]
    fit = data.fitting(train_all, longest)
    inventory = common.stats()["languages"]
    usage = Coverage([inventory[code] for code in langs], train_all, fit, (state or {}).get("coverage"),
                     partial=state is not None and "coverage" not in state, published_train=published_train)
    dropped = {"records": len(train_all) - len(fit),
               "tokens": sum(r.size for r in train_all) - sum(r.size for r in fit)}
    weights = {k: int(v) for k, v in (d.get("weights") or {}).items()}
    # a smoke run reads a 50th of the corpus for one epoch: a matching sliver of the skills' records
    stream = skill_stream(cfg, tok, eos, a.seed, (state or {}).get("skills"),
                          1 / (50 * t["epochs"]) if a.smoke else 1.0)
    if stream and stream.gens.replaces in {r.type for r in fit}:
        # the stream draws these anew; the release's fixed records would only repeat them,
        # and a few of their problems are held out (`data.is_test`)
        weights.setdefault(stream.gens.replaces, 0)
    fresh_structured = structured_stream_of(cfg, tok, a.seed, m["context"], langs)
    if fresh_structured and structured_stream.TYPE in {r.type for r in fit}:
        # drawn anew every epoch: the release's fixed records stay in valid and probe
        weights.setdefault(structured_stream.TYPE, 0)
    # A periodic pool run reads `k_pool` epochs of the access rotation in each of its epochs,
    # as many as a run on the release reads in as many steps, not one epoch's questions K times.
    spread = k_pool if periodic and k_pool and pins else 1
    if k_pool:
        repeated = pool.fixed(fresh_pool) & {r.type for r in fit}
        if spread > 1:
            repeated -= {"access"}
        weights = {**{kind: k_pool for kind in repeated}, **weights}
    first = {k: int(v) for k, v in (d.get("first") or {}).items()}
    if min([*weights.values(), *first.values()], default=0) < 0:
        raise SystemExit(f"data.weights and data.first count reads: {weights} {first}")
    unknown = (set(weights) | set(first)) - {r.type for r in fit}
    if unknown:
        raise SystemExit(f"data.weights or data.first names no record type of train: {sorted(unknown)}")
    if need_levels:
        for r in train_all:
            r.level = levels[r.lang][r.text.strip("\n")]
    rotations = {lang: access.Rotation(lang, pin, fit, tok, m["context"], a.seed, layouts, smoke=a.smoke)
                 for lang, pin in pins.items()}
    # The prefix and chat phases may replay access too. Neither may reintroduce
    # a held prompt that the rotation removed from the bounded pass.
    safe = [r for r in fit if r.type != "access" or r.lang not in rotations or r.text in rotations[r.lang].safe]
    safe = data.training_sources(safe, dialogue_config is not None)
    first_recs = data.first_passes(safe, first)
    if book_span > 1 and first:
        ap.error("books.context above the model's context does not take data.first yet")
    static = data.mixed([r for r in safe if r.type != "access" or r.lang not in rotations], weights)
    if a.smoke:
        static = static[::50]

    replacements = {}
    # Keep the structured record rotation introduced with vg6.1.
    fixed_structured = a.legacy_qwen3 or any(
        v for k, v in legacy_vg.items() if k not in ("legacy_vg61", "legacy_vg7", "legacy_vg8", "legacy_vg81"))
    if structured_stream.automatic(cfg, a.config, legacy=fixed_structured,
                                   previous=before if state is not None else None):
        static, replacements = structured_stream.replace(static, tok, a.seed, m["context"], layouts)
    static_tokens = sum(r.size for r in static)

    def epoch_records(e):
        recs = static
        if rotations:
            fresh = [r for rotation in rotations.values() for j in range(spread)
                     for r in rotation.epoch(e * spread + j)]
            recs = recs + data.mixed(fresh, weights)
        if fresh_structured:
            recs = recs + fresh_structured.epoch(e, static_tokens)
        if replacements:
            recs = recs + [r for rotation in replacements.values() for r in rotation.epoch(e)]
        return recs

    train_recs = epoch_records(0)
    sets = {(lang, split): data.fitting(data.encode(tok, lang, split, types[lang]), m["context"])
            for split in ("valid", "probe") for lang in langs}
    # every 20th record of train, read as valid is: the gap between them is what was memorized;
    # a fresh pool's train is K times larger, so its stride grows until it holds no more than valid
    for lang in langs:
        trained = [r for r in safe if r.lang == lang and weights.get(r.type, 1) and r.size + 1 <= m["context"]
                   and not (lang in replacements and r.type == structured_stream.TYPE)]
        sets[(lang, "train")] = trained[::max(20, len(trained) // max(1, len(sets[(lang, "valid")])))]
    if a.smoke:
        first_recs = [p[::50] for p in first_recs]
        sets = {k: v[::20] for k, v in sets.items()}
    corpus = schedule = None
    if use_books:
        vocabulary = {lang: set() for lang in langs}
        for r in train_all:
            vocabulary[r.lang].update(books.words(r.text))
        print("reading external books", flush=True)
        corpus = books.load(book_cfg, tok, m["context"], vocabulary)
        # A fixed-row mix preserves the original schedule. For a step cap,
        # plan exactly the epochs the unmodified corpus would need to reach it.
        if steps:
            if stream and stream.records_each:
                ap.error("skills.records needs a fixed epoch count")

            def rows_before_books(e):
                n = data.packed_count(epoch_records(e), m["context"], a.seed, e, tok, layouts)
                if e == 0:
                    n += sum(data.packed_count(p, m["context"], a.seed, -1 - k, tok, layouts)
                             for k, p in enumerate(first_recs))
                return n + (stream.rows_for(n, e) if stream else 0)

            epochs = len(step_counts(rows_before_books, t["batch"], epochs, steps))
        schedule = data.BookSchedule(train_recs, corpus.train, book_cfg, epochs, m["context"], a.seed, tok, layouts,
                                     epoch_records=epoch_records if rotations or fresh_structured or replacements else None,
                                     span=book_span, records=long_records, eos=eos)
        print(f"books: {schedule.meta}", flush=True)
    skill_tests = stream.tests(16 if a.smoke else int(cfg["skills"].get("eval_records", 512))) if stream else {}
    prompts = samples.prompts(langs, types, 2 if a.smoke else samples.PER_LANG)
    known = samples.known_words(langs)

    torch.backends.cuda.matmul.allow_tf32 = True
    model = build(cfg, tok.get_vocab_size(), eos, a.seed).to(device)
    model.train()
    opt = optimizer_of(model, t)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    text_counts: dict[int, int] = {}

    def text_rows(e: int) -> int:
        """Corpus sequences of epoch e (from 0): the first one's begin with the `first` passes."""
        if e not in text_counts:
            n = schedule.count(e) if schedule else data.packed_count(epoch_records(e), m["context"], a.seed,
                                                                    e, tok, layouts)
            if e == 0:
                n += sum(data.packed_count(p, m["context"], a.seed, -1 - k, tok, layouts)
                         for k, p in enumerate(first_recs))
            text_counts[e] = n
        return text_counts[e]

    def epoch_rows(e: int) -> int:
        """Sequences of epoch e (from 0): its corpus rows and the skill rows the stream adds."""
        n = text_rows(e)
        return n + (stream.rows_for(n, e) if stream else 0)

    sized_by_records = bool(stream and stream.records_each)
    if sized_by_records:
        if (t.get("steps") or t.get("plateau")) and not (a.smoke or a.epochs):
            raise SystemExit("skills.records sizes the run by its epochs and the skills' records: "
                             "leave train.steps and train.plateau out")
        try:
            plan = stream.plan_run([text_rows(e) for e in range(epochs)], layouts)
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"skills: {stream.records_each:,} records a skill, {stream.per_row:.2f} a row: "
              f"{plan.skills:,} skill rows, {plan.mean:.3f} of the rows, {stream.profile}", flush=True)

    skill_shares: dict[int, float] = {}     # epoch → the skill rows' share of its tokens
    skill_at: dict[int, torch.Tensor] = {}  # epoch → which of its rows are skill rows
    corpus_tokens: dict[int, int] = {}      # a lazy epoch's corpus tokens and the skill tokens drawn so far
    lazy_tokens: dict[int, int] = {}

    def epoch_seqs(e: int, trace: Rows):
        """Epoch e's sequences (from 0) and the share of their places that hold tokens."""
        pack = schedule.packed if schedule else data.packed
        parts = []
        if e == 0 and first_recs:
            for k, p in enumerate(first_recs):
                block = Rows()
                part = data.packed(p, m["context"], eos, a.seed, -1 - k, tok, layouts, trace=block)
                trace.extend(block, sum(len(s) for s, _ in parts))
                parts.append(part)
        block = Rows()
        main_part = pack(epoch_records(e), m["context"], eos, a.seed, e, tok, layouts, trace=block)
        trace.extend(block, sum(len(s) for s, _ in parts))
        parts.append(main_part)
        if len(parts) == 1:
            seqs, fill = parts[0]
        else:
            rows = sum(len(s) for s, _ in parts)
            seqs, fill = torch.cat([s for s, _ in parts]), sum(f * len(s) for s, f in parts) / rows
        if not stream:
            return seqs, fill
        seqs, at = stream.mixed(seqs, e, layouts)
        trace.remap((~at).nonzero().flatten().numpy())
        held = seqs >= 0
        skill_at.clear()
        skill_at[e] = at
        if stream.lazy:
            # its skill rows are drawn as training reaches them: their tokens are counted then
            corpus_tokens[e], lazy_tokens[e] = int(held[~at].sum()), 0
            return seqs, float(held[~at].float().mean())
        skill_shares[e] = float(held[at].sum() / held.sum())
        return seqs, float(held.float().mean())

    plateau = Plateau(t["plateau"], t["decay"], (state or {}).get("plateau")) if t.get("plateau") else None
    counts = step_counts(epoch_rows, t["batch"], epochs, steps)
    epochs = len(counts)
    prepare_text_schedule(t, m["arch"], epochs, before["config"]["train"] if state is not None else None)
    total_steps = sum(counts)
    if plateau and plateau.stop_at:
        total_steps = plateau.stop_at
    if periodic and (steps or plateau):
        ap.error("train.periodic plans by epochs: it takes no train.steps or train.plateau")
    try:
        check_micro_batch(t)
    except ValueError as e:
        ap.error(str(e))
    plan = periodic_plan(epochs, k_pool, counts) if periodic else {}
    remaining = total_steps - (state or {}).get("step", 0)
    # Resuming a pre-compilation run preserves its original arithmetic.
    decoder = (model.model if state is not None and before.get("text_backend") != "inductor"
               else text_decoder(model, remaining))
    text_backend = "eager" if decoder is model.model else "inductor"
    if book_span > 1 and text_backend == "inductor":
        # a batch with long rows reads its short and long rows apart: a few more fixed shapes
        import torch._dynamo as dynamo               # not `import torch...`: main() reads torch itself
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(dynamo.config, name):
                setattr(dynamo.config, name, max(getattr(dynamo.config, name), 32))
    prior_run = before if state is not None else None
    geglu_backend = training_geglu(model, m["arch_version"], text_backend, prior_run)
    ce_backend = text_ce_backend(m["arch_version"], model.config.vocab_size, geglu_backend, prior_run)
    canon_backend = training_canon(model, m["arch_version"], text_backend, geglu_backend, prior_run)
    delta_backend = training_delta(model, m["arch_version"], text_backend, geglu_backend, prior_run,
                                   context=m["context"])
    git = common.git()
    if git["dirty"] and state is None:
        (folder / "code.diff").write_text(git["diff"], encoding="utf-8", newline="\n")
    info = {
        "id": run_id, "status": "running", "smoke": a.smoke,
        "config": {**cfg, "train": {**t, "epochs": epochs}}, "config_file": a.config.as_posix(),
        "seed": a.seed, "parameters": sizes(model),
        "dataset": {**dataset, "languages": langs, "layouts": layouts or {"corpus": 1.0},
                    "train_records": len(train_recs), "train_tokens": sum(r.size for r in train_recs),
                    **({"access_rotation": {lang: r.report(epochs * spread) for lang, r in rotations.items()}}
                       if rotations else {}),
                    **({"books": {**corpus.meta, **schedule.meta}} if schedule else {}),
                    **({"weights": weights} if weights else {}),
                    **({"pool": {"k": k_pool, **({"fresh": True} if fresh_pool else {}), "sha256": pool_meta["sha256"],
                                 "languages": {lang: pool_meta["languages"][lang] for lang in langs}}}
                       if pool_meta else {}),
                    **({"first": first, "first_tokens": sum(r.size for p in first_recs for r in p)}
                       if first else {}),
                    "dropped": dropped,
                    **({"structured": {"share": fresh_structured.share, "languages": fresh_structured.langs,
                                       "records": {str(e): n for e, n in fresh_structured.drawn.items()}}}
                       if fresh_structured else {}),
                    **({"structured": {"mode": structured_stream.MODE,
                                       "languages": {lang: r.meta for lang, r in replacements.items()}}}
                       if replacements else {}),
                    "eval_records": {f"{s}/{lang}": len(v) for (lang, s), v in sets.items()},
                    **({"skills": {**cfg["skills"], "generators": stream.gens.name,
                                   "schedule": stream.schedule.name, "languages": stream.langs,
                                   "kinds": list(stream.kinds), "facts": sorted(stream.facts),
                                   "eval_records": {k: len(v) for k, v in skill_tests.items()},
                                   "notation": stream.notation, "scramble": stream.scramble,
                                   **({"left_out": stream.left_out} if stream.left_out else {}),
                                   **({"records": stream.records_each, "profile": stream.profile,
                                       "records_per_row": round(stream.per_row, 3),
                                       "rows": stream.plan.skills, "share": round(stream.plan.mean, 5),
                                       "text_rows": sum(text_counts.values())}
                                      if sized_by_records else {})}}
                       if stream else {})},
        "tokenizer": common.read_json(common.TOKENIZERS / tok_name / "meta.json"),
        "geglu_backend": geglu_backend, "text_ce_backend": ce_backend, "canon_backend": canon_backend,
        "delta_backend": delta_backend,
        "steps": total_steps, "text_backend": text_backend, "git": {k: v for k, v in git.items() if k != "diff"},
        **({"periodic": plan} if plan else {}),
        "environment": common.environment(),
        "started": dt.datetime.now().isoformat(timespec="seconds"),
    }
    if common.network(m["arch_version"]) in (3, 4, 5, 6, 7, 8, 9):
        c = model.config
        info["decoder_shape"] = dict(hidden_size=c.hidden_size, layers=c.block_count,
                                     heads=c.num_attention_heads, head_dim=c.head_dim, ffn_widths=c.ffn_widths)
        if c.delta_rank:
            info["decoder_shape"]["delta_rank"] = c.delta_rank
            if c.binding_rank:
                info["decoder_shape"]["binding_rank"] = c.binding_rank
            if c.refine_both:
                info["decoder_shape"]["refine_layers"] = list(c.refine_slots)
            elif c.refine:
                info["decoder_shape"]["refine_layer"] = c.refine_slots[0]
            if c.dual_delta:
                info["decoder_shape"]["delta_layers"] = list(c.delta_slots)
            else:
                info["decoder_shape"]["delta_layer"] = c.delta_slots[0]
    metrics = folder / "metrics.jsonl"
    if state is not None:
        # the run keeps what it began with; each resumption notes where and on what
        saved = before["config"]["model"]
        kept = {**before["config"], "model": {"arch": m["arch"], "backend": m["backend"],
                                              "arch_version": m["arch_version"], **saved}}
        if changed := common.config_changes(kept, info["config"]):
            raise SystemExit(f"{run_id}: the config changed since the checkpoint ({', '.join(changed)}): "
                             f"resume with the code it began with (git in its run.json), or train a new run "
                             f"with --tag; see {common.RUN_IDS}")
        if before["dataset"] != info["dataset"] or before["tokenizer"] != info["tokenizer"]:
            if before["dataset"].get("structured") != info["dataset"].get("structured"):
                raise SystemExit("structured stream changed since the checkpoint")
            if rotations or "access_rotation" in before["dataset"]:
                raise SystemExit("access rotation inputs changed since the checkpoint")
            if schedule:
                raise SystemExit("book run inputs changed since the checkpoint")
        info = {**before, "resumed": [*before.get("resumed", []), {
            "at": info["started"], "step": state["step"], "git": info["git"], "text_backend": text_backend,
            "geglu_backend": geglu_backend, "text_ce_backend": ce_backend, "canon_backend": canon_backend,
            "delta_backend": delta_backend,
            "environment": info["environment"]}]}
        keep_rows(metrics, state["step"])
    write_json(folder / "run.json", info)
    print(f"{info['parameters']['total']:,} parameters, {len(train_recs):,} records, "
          f"{info['dataset']['train_tokens']:,} tokens an epoch, {total_steps:,} steps", flush=True)

    def skills_trained(done: tuple[int, int] | None) -> dict | None:
        """The skill rows and records trained on once `done` = (epoch from 0,
        its rows trained) is reached."""
        if not stream:
            return None
        if done is None:
            return {"rows": 0, "records": {k: 0 for k in stream.kinds}}
        e, rows = done
        at = skill_at.get(e)
        return stream.trained(e, int(at[:rows].sum()) if at is not None else 0)

    def eval_row(step: int, epoch: int, tokens: int, done: tuple[int, int] | None = None):
        results, scored = evaluate.evaluate(model, sets, eos, tok=tok)
        row = {"kind": "eval", "step": step, "epoch": epoch, "tokens": tokens, **results}
        if t.get("eval_types"):
            row["types"] = evaluate.type_sums(sets, scored)
        if t.get("eval_numbers"):
            row["numbers"] = evaluate.number_sums(sets, scored)
        if stream:
            found = evaluate.skills(model, skill_tests, eos, stream.facts)
            trained = skills_trained(done)
            stream.seen(step, {k: v["accuracy"] for k, v in found["kinds"].items()}, trained)
            row["skills"] = skill_row(found, trained)
        append_jsonl(metrics, row)
        print(f"  eval epoch {epoch}: train bpc {results['train/mean']['bpc']:.4f}  "
              f"valid bpc {results['valid/mean']['bpc']:.4f} "
              f"answers {evaluate.answer_rates(results['valid/mean'])}  probe bpc {results['probe/mean']['bpc']:.4f} "
              f"answers {evaluate.answer_rates(results['probe/mean'])}"
              + (f"  skills {found['passed']}/{found['total']} at 90%" if stream else ""), flush=True)
        return results, scored

    instruction_stats = (state or {}).get("instruction_stats", {})
    # A plateau can stop inside a main epoch. Use the chat phase if present.
    padding = None
    if use_padding:
        windows = [] if plateau else list(counts)
        if chat_cfg.get("enabled"):
            windows.append(chat_target(chat_cfg, total_steps, plan.get("per_ten")))
        padding = contrast.Padding(tok, m["context"], langs, a.seed+7919, windows or [1], smoke=a.smoke,
                                   forms=contrast.dependency_forms(state),
                                   wording=contrast.wording_version(state),
                                   domains=contrast.padding_domains(state),
                                   completed=(state or {}).get("contrast_windows", []),
                                   scale=max(1.0, plan.get("cycles", 1.0)))
    step, tokens, best, best_epoch, done_epochs, next_batch = 0, 0, math.inf, 0, 0, 0
    elapsed = paused = 0.0           # paused: seconds spent evaluating, sampling and saving
    if state is None:
        eval_row(0, 0, 0)
    else:
        # a last.pt of before --resume has only the weights, the optimizer, the step and the epoch
        step, done_epochs, next_batch = state["step"], state["epoch"], state["next_batch"]
        tokens, best, best_epoch = state.get("tokens", 0), state.get("best", math.inf), state.get("best_epoch", 0)
        elapsed, paused = state.get("seconds", 0.0), state.get("paused", 0.0)
        del state
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter() - elapsed
    saved = time.perf_counter()

    def save(epoch_done: int, batch_next: int, tokens_now: int) -> None:
        """last.pt: everything a resumed run needs to go on as this one would."""
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                    "epoch": epoch_done, "next_batch": batch_next, "tokens": tokens_now,
                    "best": best, "best_epoch": best_epoch,
                    "instruction_stats": instruction_stats,
                    "coverage": usage.checkpoint(),
                    "dependency_forms": padding.recipe["dependency_forms"] if padding else (),
                    "contrast_wording": padding.recipe["wording"] if padding else None,
                    "contrast_domains": padding.recipe["domains"] if padding else (),
                    "contrast_windows": padding.history[:epoch_done] if padding else [],
                    "skills": stream.state() if stream else None,
                    "plateau": plateau.state() if plateau else None,
                    "seconds": time.perf_counter() - start, "paused": paused}, ckpt / "last.tmp")
        (ckpt / "last.tmp").replace(ckpt / "last.pt")     # never half a file, if the machine goes

    eval_every = t.get("eval_every", 1)
    eval_steps = t.get("eval_steps")
    if plateau and not eval_steps:
        raise SystemExit("train.plateau needs train.eval_steps: the evaluations it reads")

    def plateaued(results: dict) -> None:
        """Whether this evaluation makes the plateau: then the run decays and stops sooner."""
        nonlocal total_steps
        stop = plateau.seen(results["valid/mean"]["accuracy"], step) if plateau else None
        if stop:
            total_steps = stop
            append_jsonl(metrics, {"kind": "plateau", "step": step, "stop_at": stop, **plateau.state()})
            print(f"  plateau at step {step}: decaying to step {stop}", flush=True)
    final_results = final_scored = final_made = final_vocab = None
    # loss and token counts accumulate on the GPU and are read back only
    # when a row is logged; a read-back per step would drain the pipeline
    def new_window(at: float) -> dict:
        return {"loss": torch.zeros((), device=device, dtype=torch.float64),
                "n": torch.zeros((), device=device, dtype=torch.long), "time": at}

    window = new_window(time.perf_counter())
    epoch = done_epochs  # resuming between the last text epoch and the chat phase
    for epoch in range(done_epochs + 1, epochs + 1):
        trace = usage.begin(next_batch if epoch == done_epochs + 1 else 0)
        seqs_cpu, fill = epoch_seqs(epoch - 1, trace)
        end = min(len(seqs_cpu), counts[epoch - 1] * t["batch"])
        keep = None
        added = 0
        # A plateau may end before the last planned epoch. Use the first
        # one in that case. Resume rebuilds the same rows before skipping.
        if instruction_rate and not chat_cfg.get("enabled") and epoch == (1 if plateau else epochs):
            from training.instructions import main_window
            keep, instruction_stats = main_window(
                seqs_cpu, end, skill_at.get(epoch - 1), schedule, epoch - 1, tok, eos, langs,
                a.seed + 7919, instruction_rate, bool((layouts or {}).get("chat")))
            added = instruction_stats["tokens"]
            print(f"main instructions: {instruction_stats}", flush=True)
        if padding and (not plateau or (epoch == 1 and not chat_cfg.get("enabled"))):
            from training.instructions import corpus_rows
            # A custom plateau without chat can only guarantee its first evaluation interval.
            upto = min(end, eval_steps*t["batch"]) if plateau else end
            eligible = corpus_rows(seqs_cpu, skill_at.get(epoch - 1), schedule, epoch - 1)[:upto]
            mask = torch.ones_like(seqs_cpu[:end], dtype=torch.bool)
            if keep is not None:
                mask[:len(keep)] = keep
            added += padding.fill(seqs_cpu[:upto], mask, eligible, eos, f"epoch-{epoch}", trace=trace)
            keep = mask
        instruction_mask = keep
        if added:
            if stream and stream.lazy:
                corpus_tokens[epoch - 1] += added
                fill += added / max(1, int((~skill_at[epoch - 1]).sum()) * m["context"])
            else:
                if stream:
                    original = round(fill * seqs_cpu.numel())
                    skill_shares[epoch - 1] *= original / max(1, original + added)
                fill += added / seqs_cpu.numel()
        # The epoch stays in host memory and each step takes its rows to the GPU, so the GPU
        # holds the model and one batch whatever the epoch's length: a fresh pool's epoch is K
        # of the release's (training/README.md#fresh-pools).
        seqs = seqs_cpu
        long_at = None
        if book_span > 1 and schedule:
            long_at = torch.zeros(len(seqs_cpu), dtype=torch.bool)
            long_at[schedule.long_rows(epoch - 1)] = True
        del seqs_cpu
        epoch_evaluates = epoch == epochs or epoch == epochs - 1 or epoch % eval_every == 0
        for b in range(next_batch if epoch == done_epochs + 1 else 0, end, t["batch"]):
            if step >= total_steps:            # resumed after the plateau's last step
                break
            if stream and stream.lazy:          # the skill rows this batch reads, drawn by the latest weights
                for places, rows in stream.due(epoch - 1, b + t["batch"]):
                    seqs[places.cpu()] = rows.cpu().to(seqs.dtype)
                    lazy_tokens[epoch - 1] += int((rows >= 0).sum())
            batch = seqs[b:b + t["batch"]].to(device).long()
            keep_rows_mask = (instruction_mask[b:b + len(batch)].to(device)
                              if instruction_mask is not None and b < len(instruction_mask) else None)
            rate = text_lr_at(step, total_steps, t, counts, plan.get("boost"))
            for group in opt.param_groups:
                group["lr"] = rate
            loss, n = text_step(model, decoder, batch, t, eos, keep_rows_mask, ce_backend=ce_backend,
                                long_rows=long_at[b:b + len(batch)].to(device) if long_at is not None else None,
                                span=book_span, eager_short_tail=m["arch_version"] in ("8.1", 9))
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            usage.stop = b + len(batch)
            window["loss"] += loss.detach().to(torch.float64) * n.to(torch.float64)
            window["n"] += n
            if step % t["log_every"] == 0 or step == total_steps:
                now = time.perf_counter()
                n_window = int(window["n"])
                tokens += n_window
                row = {"kind": "train", "step": step, "epoch": round(epoch - 1 + (b + t["batch"]) / len(seqs), 4),
                       "tokens": tokens, "lr": opt.param_groups[0]["lr"],
                       "loss": float(window["loss"]) / n_window, "grad_norm": float(norm),
                       "tokens_per_second": round(n_window / (now - window["time"])),
                       "memory_gb": round(torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0, 2),
                       "seconds": round(now - start, 1), "fill": round(fill, 4)}
                append_jsonl(metrics, row)
                if step % (t["log_every"] * 10) == 0:
                    print(f"step {step}/{total_steps} epoch {row['epoch']:.2f} loss {row['loss']:.4f} "
                          f"lr {row['lr']:.2e} {row['tokens_per_second']:,} tok/s", flush=True)
                window = new_window(now)
            if eval_steps and step % eval_steps == 0 and not (epoch_evaluates and b + t["batch"] >= end) \
                    and step < total_steps:
                pause = time.perf_counter()
                inside, _ = eval_row(step, round(epoch - 1 + (b + t["batch"]) / len(seqs), 4),
                                     tokens + int(window["n"]), (epoch - 1, b + t["batch"]))
                plateaued(inside)
                took = time.perf_counter() - pause
                paused += took
                window["time"] += took          # tokens a second count training only
            if a.save_minutes and time.perf_counter() - saved > a.save_minutes * 60 \
                    and b + t["batch"] < end:
                pause = time.perf_counter()
                save(epoch - 1, b + t["batch"], tokens + int(window["n"]))
                saved = time.perf_counter()
                paused += saved - pause
            if step >= total_steps:            # a plateau ended the run inside this epoch
                break
        if epoch - 1 in lazy_tokens:
            drawn = lazy_tokens[epoch - 1]
            skill_shares[epoch - 1] = drawn / max(1, drawn + corpus_tokens[epoch - 1])
        pause = time.perf_counter()
        results = None
        stopped = step >= total_steps and epoch < epochs
        if epoch_evaluates and not stopped:
            results, scored_epoch = eval_row(step, epoch, tokens + int(window["n"]), (epoch - 1, end))
            plateaued(results)
            made = samples.continue_(model, tok, eos, prompts)
            vocab_epoch = samples.vocabulary(made, known)
            common.write_json(folder / "samples" / f"epoch{epoch:02d}.json",
                              {"epoch": epoch, "vocabulary": vocab_epoch, "samples": made})
            if epoch == epochs:
                final_results, final_scored = results, scored_epoch
                final_made, final_vocab = made, vocab_epoch
        if results is not None and results["valid/mean"]["bpc"] < best:
            best, best_epoch = results["valid/mean"]["bpc"], epoch
            export(model, ckpt / "best")
            has_chat = (layouts or {}).get("chat") or (padding and padding.report()["records"])
            hf_tokenizer(tok, chat=bool(has_chat)).save_pretrained(ckpt / "best")
        save(epoch, 0, tokens + int(window["n"]))
        saved = time.perf_counter()
        paused += time.perf_counter() - pause
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()     # the logged memory is training's, not evaluation's
        window["time"] = time.perf_counter()
        if step >= total_steps:
            break

    # The chat phase (§7 of the proposal): a short tail of training on the
    # chat layout only, with the loss on assistant turns alone, so the
    # final model ends its turns reliably. best/ stays the main phase's.
    chat_steps = 0
    chat_skills: dict = {}
    chat_asked: dict = {}
    if chat_cfg.get("enabled"):
        target = chat_target(chat_cfg, total_steps, plan.get("per_ten"))
        if dialogue_config:
            target = dialogue_config["steps"]
        chat_lr = float(chat_cfg.get("lr", t["lr"] * 0.1))
        # the skills come into the phase at the main phase's share of the rows (rule 17)
        chat_share = (stream.plan.mean if stream.plan is not None else stream.share) if stream else 0.0
        asked_share = float(book_cfg.get("chat_questions", 0)) if corpus else 0.0
        questions = chat_questions(corpus, tok, eos, m["context"], round(asked_share * target * t["batch"]),
                                   int(book_cfg.get("question_chars", 300)), a.seed) if asked_share else []
        chat_steps, tokens = chat_phase(model, opt, epoch_records(epoch - 1), tok, eos, m["context"], a.seed + 7919,
                                        target, t, lambda _: chat_lr, metrics, step, epochs, tokens,
                                        stream, chat_share, chat_skills, questions, asked_share, chat_asked,
                                        instruction_rate=instruction_rate, languages=langs,
                                        instruction_stats=instruction_stats, instruction_rows=common.INSTRUCTION_ROWS,
                                        dialogue_config=dialogue_config, dialogue_stats=dialogue_stats,
                                        contrast_config=contrast_config, contrast_stats=contrast_stats, padding=padding,
                                        ema=common.network(m["arch_version"]) in (3, 4, 5, 6, 7, 8, 9), usage=usage)
        if contrast_config:
            info["dataset"]["contrast"] = contrast_stats
        if dialogue_config:
            info["dataset"]["dialogue"] = dialogue_stats
        if chat_steps:                     # the final weights are the phase's: re-evaluate below
            final_scored = final_made = None

    if padding:
        info["dataset"]["contrast"] = padding.report()
    if instruction_stats:
        info["dataset"]["chat_instructions"] = dict(
            instruction_stats, phase="chat" if chat_cfg.get("enabled") else "main")
    seconds = time.perf_counter() - start
    chat_trained = bool((layouts or {}).get("chat") or info["dataset"].get("contrast", {}).get("records") or chat_steps)
    export(model, ckpt / "final")
    hf_tokenizer(tok, chat=chat_trained).save_pretrained(ckpt / "final")
    if final_scored is None:
        results, scored = evaluate.evaluate(model, sets, eos, tok=tok)
    else:
        results, scored = final_results, final_scored
    chat_results = chat_evaluation(model, sets, tok, eos, m["context"]) if chat_trained else None
    final_skills = evaluate.skills(model, skill_tests, eos, stream.facts) if stream else None
    skills_chat = evaluate.skills(model, evaluate.tests_in_layout(skill_tests, tok, "chat", m["context"]),
                                  eos, stream.facts) if stream and chat_trained else None
    rows = evaluate.answer_rows(tok, sets, scored, eos)
    out = folder / "eval" / f"d{version}"
    evaluate.write_rows(out / "answers.jsonl.gz", rows)
    (out / "token_losses.npz").write_bytes(evaluate.token_losses(sets, scored))
    if final_made is None:
        final_samples = samples.continue_(model, tok, eos, prompts)
        vocab = samples.vocabulary(final_samples, known)
    else:
        final_samples, vocab = final_made, final_vocab
    if plateau:                            # the epochs it read, not the most max_steps allowed
        epochs = round(step / counts[0], 2)
    write_json(folder / "samples" / "final.json", {"epoch": epochs, "vocabulary": vocab, "samples": final_samples})
    summary = {"model": "final", "dataset": version, "results": results,
               "by_type": evaluate.by_type(rows), "vocabulary": vocab}
    if corpus:
        summary["books"] = evaluate.books(model, corpus, eos, tok if chat_trained else None, m["context"])
        print(f"held-out book perplexity {summary['books']['held']['all']['perplexity']:.3f}", flush=True)
        if summary["books"]["questions"]:
            q = summary["books"]["questions"]["all"]
            print(f"held-out book questions {q['right']}/{q['questions']}", flush=True)
        for key in ("questions_short", "questions_chat"):
            if summary["books"].get(key):
                q = summary["books"][key]["all"]
                print(f"held-out book {key.replace('_', ' ')} {q['right']}/{q['questions']}", flush=True)
    if t.get("eval_numbers"):
        summary["numbers"] = evaluate.number_sums(sets, scored)
    from training import book_bench, transfer_bench
    info["chat_steps"] = chat_steps
    if chat_asked:
        info["dataset"]["books"]["chat_questions"] = chat_asked
    book_bench.add_to_summary(summary, model, tok, info, out, corpus=corpus, schedule=schedule,
                              questions=questions if chat_asked else None)
    transfer_bench.add_to_summary(summary, model, tok, info, out)
    if chat_results:
        summary["results_chat"] = chat_results
    if final_skills:
        summary["skills"] = {**final_skills, "passed_at": dict(sorted(stream.passed.items())),
                             "passed_records": dict(sorted(stream.passed_records.items()))}
    if skills_chat:
        summary["skills_chat"] = {k: skills_chat[k] for k in ("threshold", "passed", "total", "mean", "by_lang")} | {
            "accuracy": {k: v["accuracy"] for k, v in skills_chat["kinds"].items()}}
    write_json(out / "summary.json", summary)
    if plateau:                            # the steps it took, not the most it could
        info.update({"steps": step, "plateau": {**t["plateau"], **plateau.state()}})
    info.update({"status": "done",
                 "ended": dt.datetime.now().isoformat(timespec="seconds"),
                 "seconds": round(seconds), "tokens": tokens,
                 "train_seconds": round(seconds - paused),
                 "tokens_per_second": round(tokens / (seconds - paused)), "best_epoch": best_epoch,
                 "result": {"train": results["train/mean"], "valid": results["valid/mean"],
                            "probe": results["probe/mean"]}})
    if chat_results:
        info["result"]["chat"] = {"valid": chat_results["valid/mean"], "probe": chat_results["probe/mean"]}
    if corpus:
        info["result"]["books"] = summary["books"]
    if final_skills:
        info["result"]["skills"] = {k: final_skills[k] for k in ("threshold", "passed", "total", "mean")}
        shares = list(skill_shares.values())
        info["dataset"].setdefault("skills", {})["token_share"] = round(sum(shares) / len(shares), 5) \
            if shares else None
        last = next(e for e in range(len(counts)) if sum(counts[:e + 1]) >= step)    # a plateau may stop early
        trained = skills_trained((last, (step - sum(counts[:last])) * t["batch"]))
        info["dataset"]["skills"]["trained"] = {"rows": trained["rows"], "records": trained["records"]}
        if chat_skills:
            info["dataset"]["skills"]["chat_phase"] = chat_skills
        if skills_chat:
            info["result"]["skills_chat"] = {k: skills_chat[k] for k in ("threshold", "passed", "total", "mean")}
    info["result"][book_bench.BLOCK] = summary[book_bench.BLOCK]["all"]
    transfer_bench.add_to_result(info["result"], summary)
    if a.bench and chat_trained:
        # asked before the run is done, so a cloud machine's results come home with it
        from training import bench
        model.eval()
        with torch.no_grad():
            handed = bench.ask_chat(model, tok, eos, info, summary, out)
        write_json(out / "summary.json", summary)
        info["result"]["bench_chat"] = {**handed["all"], "ended": handed["ended"], "version": handed["version"]}
    info["coverage"] = usage.report()
    if info["coverage"]["unused"]:
        print(f"train types with zero supervised tokens: {info['coverage']['unused']}", flush=True)
    write_json(folder / "run.json", info)
    if not a.smoke:
        append_jsonl(RUNS / "index.jsonl", {
            "id": run_id, "config": cfg["name"], "arch": m["arch"], "arch_version": m["arch_version"],
            "geglu_backend": geglu_backend, "text_ce_backend": ce_backend, "canon_backend": canon_backend,
            "delta_backend": delta_backend,
            "seed": a.seed, "dataset": version,
            "tokenizer": tok_name, "parameters": info["parameters"]["total"], "epochs": epochs,
            "tokens": tokens, "seconds": round(seconds), "train": results["train/mean"],
            "valid": results["valid/mean"],
            "probe": results["probe/mean"],
            **({"skills": info["result"]["skills"]} if final_skills else {})})
    print(f"done in {seconds / 60:.1f} min: valid bpc {results['valid/mean']['bpc']:.4f}, "
          f"answers {evaluate.answer_rates(results['valid/mean'])}; best epoch {best_epoch}", flush=True)
    if final_skills:
        print(skills_report(final_skills, stream.passed), flush=True)
    if skills_chat:
        print(f"skills in the chat template: {skills_chat['passed']} of {skills_chat['total']} "
              f"(mean {skills_chat['mean']:.3f})", flush=True)


if __name__ == "__main__":
    main()
