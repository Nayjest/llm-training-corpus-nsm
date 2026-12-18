"""Unlock experiment: do mastered prerequisites make a composite skill
learnable, and when?

    python -m experiments.skill_unlock.run --arm trace --seed 0
    python -m experiments.skill_unlock.run --arm drills_trace --seed 0
    python -m experiments.skill_unlock.run --arm internalize --seed 0

Arms (each a list of phases; a phase trains a task mixture until its
gate passes on held-out records, or its step cap is hit):

    direct            target, answer only, from scratch
    drills_direct     drills (fact, mul1, add) to mastery, then direct
    mix_direct        drills and direct mixed from the first step
    trace             target with its trace, from scratch
    drills_trace      drills to mastery, then trace          (H2)
    scrambled_trace   scrambled drills for the same steps, then trace
    glue_trace        copy/pick to mastery, then trace
    internalize       drills, trace, then trace units removed one per
                      stage until the direct answer is left   (H3)

One optimizer and one learning-rate schedule (warmup, then constant)
for the whole run: phases do not restart the schedule. Accuracy is
teacher-forced exact match of the whole output, which for exact match
equals greedy decoding (every token argmax given a correct prefix).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.skill_unlock import tasks as T

CHARS = "0123456789+*=#;@"
PAD, BOS, EOS = 0, 1, 2
STOI = {c: i + 3 for i, c in enumerate(CHARS)}
HERE = Path(__file__).resolve().parent
SURFACE = json.loads((HERE / "surface.json").read_text(encoding="utf-8"))


def vocab_size(kind: str) -> int:
    return 3 + (256 if kind == "bytes" else len(CHARS))


def to_ids(text: str, kind: str) -> list[int]:
    if kind == "bytes":
        return [b + 3 for b in text.encode("utf-8")]
    return [STOI[c] for c in text]


def encode(prompt: str, output: str, kind: str = "chars") -> tuple[list[int], list[int]]:
    p = [BOS] + to_ids(prompt, kind)
    o = to_ids(output, kind) + [EOS]
    return p + o, [-100] * len(p) + o


def surface_prefix(rng: random.Random) -> str:
    """A header and an intent clause in one of four languages and six
    shapes, as the earlier experiment wrapped every record."""
    lang = rng.choice(sorted(SURFACE))
    words = SURFACE[lang]
    title, clause = rng.choice(words["titles"]), rng.choice(words["clauses"])
    shape = rng.choice(SURFACE_SHAPES)
    return shape.format(T=title, U=title.upper(), C=clause)


SURFACE_SHAPES = ("# {T}\n{C} ", "#{T} {C} ", "{T}\n{C} ", "{U}\n{C} ", "<user> {C} ", "{C} ")


def rope(x, base: float = 10000.0, offset: int = 0):
    """Rotary position embedding on (B, H, L, dh); `offset` starts the
    positions there instead of at 0."""
    L, dh = x.shape[2], x.shape[3]
    freqs = base ** (-torch.arange(0, dh, 2, device=x.device).float() / dh)
    ang = (torch.arange(L, device=x.device).float() + offset)[:, None] * freqs[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, use_rope: bool = False):
        super().__init__()
        self.heads, self.use_rope = heads, use_rope
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, offset: int = 0):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, D // self.heads).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.use_rope:
            q, k = rope(q, offset=offset), rope(k, offset=offset)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))


def digit_index(ids, offset: int = 0):
    """Each digit's place in its number, counted from 1 (with numbers written
    least significant first, its significance plus one); 0 for every other
    token. `offset` (training only) shifts every record's places by a random
    amount up to it, so that places longer numbers need get trained too
    (Abacus embeddings, McLeish et al. 2024; position coupling, Cho et al. 2024)."""
    d = (ids >= STOI["0"]) & (ids <= STOI["9"])
    c = d.long().cumsum(1)
    last = torch.cummax(torch.where(d, torch.zeros_like(c), c), dim=1).values
    idx = torch.where(d, c - last, torch.zeros_like(c))
    if offset:
        shift = torch.randint(0, offset + 1, (ids.shape[0], 1), device=ids.device)
        idx = torch.where(d, idx + shift, idx)
    return idx


class GPT(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, ctx: int = 256,
                 vocab: int = 3 + len(CHARS), pos: str = "abs", digit_pos: int = 0,
                 digit_offset: int = 0):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d) if pos == "abs" else None
        self.digit_pos = nn.Embedding(digit_pos, d) if digit_pos else None
        self.digit_offset = digit_offset
        self.rope_offset = 0   # training only: rotary positions start at a random place up to it
        self.blocks = nn.ModuleList(Block(d, heads, pos == "rope") for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids):
        x = self.tok(ids)
        if self.pos is not None:
            x = x + self.pos(torch.arange(ids.shape[1], device=ids.device))
        if self.digit_pos is not None:
            idx = digit_index(ids, self.digit_offset if self.training else 0)
            x = x + self.digit_pos(idx.clamp(max=self.digit_pos.num_embeddings - 1))
        offset = int(torch.randint(0, self.rope_offset + 1, ())) if self.training and self.rope_offset else 0
        for b in self.blocks:
            x = b(x, offset)
        return self.head(self.ln(x))


def collate(pairs, device):
    """Pad to the longest record; one tensor call per batch (the CPU, not
    the GPU, limits these small models)."""
    width = max(len(i) for i, _ in pairs)
    ids = torch.tensor([i + [PAD] * (width - len(i)) for i, _ in pairs], dtype=torch.long)
    lab = torch.tensor([l + [-100] * (width - len(l)) for _, l in pairs], dtype=torch.long)
    return ids.to(device, non_blocking=True), lab.to(device, non_blocking=True)


class Run:
    def __init__(self, args):
        self.a = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(args.seed)
        self.vocab = vocab_size(args.vocab)
        self.model = GPT(args.dim, args.layers, args.heads, ctx=args.ctx, vocab=self.vocab,
                         pos=args.pos, digit_pos=args.digit_pos,
                         digit_offset=args.digit_offset).to(self.device)
        decay = [p for p in self.model.parameters() if p.dim() == 2]
        rest = [p for p in self.model.parameters() if p.dim() < 2]
        self.opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.wd}, {"params": rest, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.98))
        self.step = 0
        self.data_rng = random.Random(args.seed * 1000 + 1)
        self.curve: list[dict] = []
        self.phases: list[dict] = []
        self.t0 = time.perf_counter()
        self.tests: dict[str, list] = {}
        self.pools: dict[str, list] = {}

    # --- data -----------------------------------------------------------
    def maker(self, name: str):
        n, m, order, style = self.a.n, self.a.m, self.a.order, self.a.style
        drop = {"trace": 0, "direct": 10 ** 6}.get(name)
        if name.startswith("drop"):
            drop = int(name[4:])
        if drop is not None:
            return lambda r, s: T.target(r, n, m, s, drop=drop, order=order, style=style)
        if name.startswith("scr_"):
            mk = T.scrambled(T.TASKS[name[4:]])
            return lambda r, s: mk(r, n, m, s)
        mk = T.TASKS[name]
        return lambda r, s: mk(r, n, m, s)

    def record(self, name: str, rng: random.Random, split: str):
        prompt, output = self.maker(name)(rng, split)
        if self.a.surface == "noise":
            prompt = surface_prefix(rng) + prompt
        return encode(prompt, output, self.a.vocab)

    def batch(self, mix: dict[str, float]):
        names, weights = zip(*mix.items())
        pairs = []
        for _ in range(self.a.batch):
            name = self.data_rng.choices(names, weights)[0]
            if self.a.pool:
                if name not in self.pools:
                    prng = random.Random(self.a.seed * 7 + zlib.crc32(name.encode()))
                    self.pools[name] = [self.record(name, prng, "train")
                                        for _ in range(self.a.pool)]
                pairs.append(self.data_rng.choice(self.pools[name]))
            else:
                pairs.append(self.record(name, self.data_rng, "train"))
        return collate(pairs, self.device)

    def test_set(self, name: str):
        if name not in self.tests:
            rng = random.Random(10_000 + zlib.crc32(name.encode()) % 997)
            split = "train" if name == "fact" else "test"
            self.tests[name] = [self.record(name, rng, split) for _ in range(self.a.test_n)]
        return self.tests[name]

    # --- train / eval -----------------------------------------------------
    def lr_at(self, step: int) -> float:
        return self.a.lr * min(1.0, (step + 1) / self.a.warmup)

    def train_step(self, mix):
        ids, lab = self.batch(mix)
        for g in self.opt.param_groups:
            g["lr"] = self.lr_at(self.step)
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            logits = self.model(ids)
        loss = F.cross_entropy(logits.float()[:, :-1].reshape(-1, self.vocab),
                               lab[:, 1:].reshape(-1), ignore_index=-100)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.step += 1
        return loss.item()

    @torch.no_grad()
    def accuracy(self, name: str) -> float:
        self.model.eval()
        data = self.test_set(name)
        hits = 0
        for i in range(0, len(data), 512):
            ids, lab = collate(data[i:i + 512], self.device)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                pred = self.model(ids)[:, :-1].argmax(-1)
            tgt = lab[:, 1:]
            ok = ((pred == tgt) | (tgt == -100)).all(dim=1)
            hits += int(ok.sum())
        self.model.train()
        return hits / len(data)

    def evaluate(self, watch: list[str], loss: float):
        row = {"step": self.step, "loss": round(loss, 4),
               "sec": round(time.perf_counter() - self.t0, 1)}
        for name in watch:
            row[name] = round(self.accuracy(name), 4)
        self.curve.append(row)
        if self.a.verbose:
            print(json.dumps(row), flush=True)
        return row

    def phase(self, label: str, mix: dict[str, float], gate: dict[str, float],
              cap: int, watch: list[str], fixed: int | None = None) -> dict:
        """Train `mix` until every gate task reaches its threshold (checked
        every eval interval), or `cap` steps; `fixed` trains exactly that
        many steps (matched controls)."""
        start, loss, passed = self.step, float("nan"), False
        limit = fixed if fixed is not None else cap
        while self.step - start < limit:
            loss = self.train_step(mix)
            if (self.step - start) % self.a.eval_every == 0:
                row = self.evaluate(watch, loss)
                if fixed is None and all((row[k] if k in row else self.accuracy(k)) >= v
                                          for k, v in gate.items()):
                    passed = True
                    break
        if not self.curve or self.curve[-1]["step"] != self.step:
            self.evaluate(watch, loss)
        info = {"phase": label, "start": start, "end": self.step, "steps": self.step - start,
                "gate": gate, "passed": passed or fixed is not None}
        self.phases.append(info)
        return info


DRILL_MIX = {"fact": 1.0, "mul1": 1.0, "add": 1.0}


def run_arm(args) -> dict:
    r = Run(args)
    thr, dthr, cap, budget = args.threshold, args.drill_threshold, args.cap, args.budget
    n_units = 2 * args.m - 1
    watch = ["direct", "trace", "fact", "mul1", "add"]
    drill_gate = {k: dthr for k in DRILL_MIX}

    def rest():
        return max(0, budget - r.step)

    def replay(mix_main: str, share: float):
        return {mix_main: 1.0 - share, **{k: share / len(DRILL_MIX) for k in DRILL_MIX}}

    arm = args.arm
    if arm == "direct":
        r.phase("direct", {"direct": 1.0}, {"direct": thr}, budget, watch)
    elif arm == "trace":
        r.phase("trace", {"trace": 1.0}, {"trace": thr}, budget, watch)
    elif arm == "mix_direct":
        r.phase("mix", {"direct": 1.0, **DRILL_MIX}, {"direct": thr}, budget, watch)
    elif arm == "mix_trace":
        r.phase("mix", {"trace": 1.0, **DRILL_MIX}, {"trace": thr}, budget, watch)
    elif arm in ("drills_direct", "drills_trace"):
        target = arm.split("_")[1]
        r.phase("drills", DRILL_MIX, drill_gate, cap, watch)
        r.phase(target, replay(target, args.replay), {target: thr}, rest(), watch)
    elif arm == "scrambled_trace":
        mix = {f"scr_{k}": 1.0 for k in DRILL_MIX}
        r.phase("scrambled", mix, {}, cap, watch + [f"scr_{k}" for k in DRILL_MIX],
                fixed=args.matched_steps)
        r.phase("trace", {"trace": 1.0}, {"trace": thr}, rest(), watch)
    elif arm == "glue_trace":
        r.phase("glue", {"copy": 1.0, "pick": 1.0}, {"copy": dthr, "pick": dthr}, cap,
                watch + ["copy", "pick"])
        r.phase("trace", {"trace": 1.0}, {"trace": thr}, rest(), watch)
    elif arm == "internalize":
        if args.with_drills:
            r.phase("drills", DRILL_MIX, drill_gate, cap, watch)
        r.phase("drop0", replay("trace", args.replay), {"trace": thr}, rest(), watch)
        for k in range(1, n_units + 1):
            name = "direct" if k == n_units else f"drop{k}"
            mix = {name: 1.0 - args.keep_prev, f"drop{k - 1}" if k > 1 else "trace": args.keep_prev}
            if rest() == 0:
                break
            last = k == n_units          # the direct stage gets all the budget left
            r.phase(name, mix, {name: thr}, rest() if last else min(args.stage_cap, rest()),
                    watch + ([name] if name not in watch else []))
    else:
        raise SystemExit(f"unknown arm {arm}")

    def first(task: str, level: float):
        for row in r.curve:
            if row.get(task, 0) >= level:
                return row["step"]
        return None

    final = r.curve[-1]
    out = {
        "arm": arm, "seed": args.seed, "n": args.n, "m": args.m,
        "params": sum(p.numel() for p in r.model.parameters()),
        "config": {k: v for k, v in vars(args).items() if k not in ("out", "verbose")},
        "seconds": round(time.perf_counter() - r.t0, 1),
        "steps": r.step, "phases": r.phases, "curve": r.curve, "final": final,
        "steps_to": {t: {str(lv): first(t, lv) for lv in (0.5, 0.9, 0.99)}
                     for t in ("direct", "trace")},
    }
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{arm} seed={args.seed} steps={r.step} sec={out['seconds']} "
          f"direct={final.get('direct')} trace={final.get('trace')} "
          f"phases={[(p['phase'], p['steps'], p['passed']) for p in r.phases]}", flush=True)
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", default="trace")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=256, help="longest record, in tokens")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--budget", type=int, default=8000, help="total steps for the arm")
    ap.add_argument("--cap", type=int, default=4000, help="step cap of a prerequisite phase")
    ap.add_argument("--stage-cap", type=int, default=2000, help="step cap of one internalisation stage")
    ap.add_argument("--matched-steps", type=int, default=1000)
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--drill-threshold", type=float, default=0.95)
    ap.add_argument("--replay", type=float, default=0.2, help="share of drills kept after the drill phase")
    ap.add_argument("--keep-prev", type=float, default=0.1, help="share of the previous stage format kept")
    ap.add_argument("--with-drills", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--test-n", type=int, default=512)
    ap.add_argument("--order", choices=("lsb", "msb"), default="lsb",
                    help="target numbers least- or most-significant digit first")
    ap.add_argument("--style", choices=("fine", "coarse"), default="fine",
                    help="trace granularity (see tasks.trace_units)")
    ap.add_argument("--pool", type=int, default=0,
                    help="fixed pool of unique train records per task (0: fresh stream)")
    ap.add_argument("--surface", choices=("none", "noise"), default="none",
                    help="noise: a random header and clause in 4 languages before the prompt")
    ap.add_argument("--pos", choices=("abs", "rope", "none"), default="abs",
                    help="token positions: learned absolute, rotary, or none (causal attention only)")
    ap.add_argument("--digit-pos", type=int, default=0,
                    help="if set, a learned embedding of each digit's place in its number, this many places")
    ap.add_argument("--digit-offset", type=int, default=0,
                    help="random shift of digit places in training, up to this many")
    ap.add_argument("--vocab", choices=("chars", "bytes"), default="chars")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verbose", action="store_true")
    return ap


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_arm(parser().parse_args())
