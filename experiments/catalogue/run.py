"""Catalogue C1: every skill of the symbolic-foundations pilot, trained
alone under the recipe the skill-unlock experiments found.

    python -m experiments.catalogue.run --skill add_100 --arm canonical --seed 0 --verbose
    python -m experiments.catalogue.run --tag c1 --shards 10 --shard 0 --jobs 4   # one shard of the grid
    python -m experiments.catalogue.run --tag c1 --list                           # the grid and its costs

The pilot (PR #289) trained its 81 skills on fixed pools of 160-192
records, measured them after a few hundred steps, and held out a fifth
of every fact table. Here each skill gets:

- fresh records every step, drawn by the pilot's own generators
  (`cases.py`, copied unchanged);
- a split by a hash of the problem's canonical key, with the operands of
  commutative expressions sorted (a+b and b+a share a key). A skill
  whose whole universe is small (at most `FACT_LIMIT` distinct problems)
  is a table of facts: it trains in full and is tested on recall;
- one fixed prompt per skill (`canonical`), the same with every number
  written least-significant digit first (`lsb`), or the pilot's surface
  (`surface`: four languages, six headers, every clause template);
- steps to 90% exact match on 512 held-out records, 3 seeds, a
  10,000-step budget, 1,000 more steps after the threshold, then the
  final accuracy and the accuracy on longer inputs (the pilot's
  `extrapolate` scale). `baseline` is the share of the test whose
  output is the most common one (a yes/no skill starts high).

Model: 4 layers, width 128, rotary positions, byte vocabulary (0.8M
parameters, the pilot's size). Everything else is skill-unlock's `run.py`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch

from experiments.catalogue import cases as P
from experiments.catalogue.traces import NOTES, TRACES, WIDE
from experiments.skill_unlock.run import BOS, EOS, GPT, Run, collate, encode, parser

P.held_out = lambda key, split: False  # the pilot's split; ours is `is_test`

HERE = Path(__file__).resolve().parent
SKILLS = tuple(P.CASES)
# The main model's tokenizer, for `--tok bpe` and `--tok bpe-digits` (the latter
# encodes every digit on its own and the text between digits with the same BPE)
BPE_FILE = HERE.parent.parent / "training" / "tokenizers" / "bpe8k-d0.13.0-chat" / "tokenizer.json"
TOKS = ("bytes", "bpe", "bpe-digits")
DIGIT_OR_REST = re.compile(r"\d|\D+")
ARMS = ("canonical", "lsb", "surface")
# Not in the C1 grid: `surface_fixed`, the surface with the format choice made
# decidable (F12); `trace`, written steps for the skills C1 could not teach (`traces.py`);
# `wide`, the same steps on wider generators where the pilot's universe is tiny
EXTRA_ARMS = ("surface_fixed", "trace", "wide")
SEEDS = (0, 1, 2)
BUDGET = 10_000
SETTLE = 1_000
FACT_LIMIT = 150
TEST_SHARE = 16
NUMBER = re.compile(r"(?<![A-Za-z0-9])[0-9A-F]+(?![A-Za-z0-9])")


def canonical_key(payload: dict) -> str:
    """The problem without its order where order does not matter: the
    operands of a sum, a product, a comparison or a gcd are sorted, so a
    test problem's mirror (b+a for a+b) is test-only too."""
    p = {k: v for k, v in payload.items() if k != "key"}
    expr = p.get("expr")
    if isinstance(expr, str):
        gcd = re.fullmatch(r"gcd\((\d+),(\d+)\)", expr)
        if gcd:
            p["expr"] = "gcd(" + ",".join(sorted(gcd.groups(), key=int)) + ")"
        for op in "+*?":
            parts = [x.strip() for x in expr.split(op)]
            if len(parts) > 1 and all(x.isdigit() for x in parts):
                p["expr"] = op.join(sorted(parts, key=int))
    return json.dumps(p, sort_keys=True, default=str, ensure_ascii=False)


def is_test(payload: dict) -> bool:
    return zlib.crc32(canonical_key(payload).encode("utf-8")) % TEST_SHARE == 0


@lru_cache(maxsize=None)
def universe(skill: str, draws: int = 3000) -> int:
    """Distinct problems in `draws` training draws: a lower bound on the
    size of the skill's universe at the training scales."""
    rng = random.Random(0)
    return len({canonical_key(P.build(skill, rng, "train", P.scales_for("train", rng))[0])
                for _ in range(draws)})


def is_fact(skill: str) -> bool:
    return universe(skill) <= FACT_LIMIT


def lsb(text: str) -> str:
    """Every number (decimal, or upper-case hexadecimal) written
    least-significant digit first; other text unchanged."""
    return NUMBER.sub(lambda m: m.group()[::-1], text)


def problem(skill: str, rng: random.Random, split: str, scale: str | None = None,
            tries: int = 10_000, wide: bool = False) -> tuple[dict, str | None, str]:
    """(payload, answer, scale) from the pilot's generator, or with `wide`
    from `traces.WIDE`, on this split."""
    fact = is_fact(skill) and not wide
    for _ in range(tries):
        sc = scale or P.scales_for("train", rng)
        payload, answer = WIDE[skill](rng) if wide else P.build(skill, rng, "train", sc)
        if fact or is_test(payload) == (split == "test"):
            return payload, answer, sc
    raise RuntimeError(f"{skill}: no {split} problem in {tries} draws")


def make(skill: str, arm: str, rng: random.Random, split: str,
         scale: str | None = None) -> tuple[P.Record, str, str]:
    """(the pilot's record, prompt, output). `canonical` and `lsb` use the
    first English frame and clause template and no header (the record
    keeps the pilot's `plain` header, which adds only the skill's title);
    `surface` draws the language, header, frame and clause as the pilot did.
    `surface_fixed` is the same, except that a record whose answer thinks in
    `<think>` says so in its system line: the pilot gave `chat` and
    `chat_think` one prompt for two output shapes (F12). `trace` is
    `canonical` with the written steps of `traces.py` as the output, and
    the prompt notes that make an answer decidable (`traces.NOTES`).
    `wide` is `trace` on the wider generators of `traces.WIDE`."""
    wide = arm == "wide" and skill in WIDE
    payload, answer, sc = problem(skill, rng, split, scale, wide=wide)
    surface = arm in ("surface", "surface_fixed")
    lang = rng.choice(P.LANGS) if surface else "en"
    header = rng.choice(P.HEADERS) if surface else "plain"
    if answer is None:  # yes/no in the record's language
        truth = payload.get("balanced", payload.get("prime"))
        answer = P.STRINGS[lang]["answers"]["yes" if truth else "no"]
    frames, clauses = P._templates(lang, skill)
    fields = P._clause_fields(skill, payload, lang)
    template = rng.choice(clauses) if surface else clauses[0]
    clause = template.format(**fields) if fields else template
    if skill == "ring_multiturn" and header != "chat":
        moves = " ".join(f"{m:+d}" for m in payload["moves"])
        clause = f"ring {P.fmt_seq(range(payload['size']))} start {payload['pos']} moves {moves}"
    prompt = (rng.choice(frames) if surface else frames[0]).format(data=clause)
    if skill == "ring_multiturn" and header == "chat":
        prompt = clause
    rec = P.Record(skill, lang, header, split, sc, payload, prompt, answer)
    if surface:
        prompt, output = P.prompt_of(rec), P.assistant_text(rec)
        if arm == "surface_fixed" and output.startswith("<think>"):
            strings = P.STRINGS[lang]
            prompt = prompt.replace(strings["chat_system"], strings["chat_think_system"], 1)
        return rec, prompt, output
    if arm in ("trace", "wide") and skill in NOTES:
        prompt += NOTES[skill](payload, answer)
    prompt, output = prompt + "\n< ", answer
    if arm in ("trace", "wide") and skill in TRACES:
        output = TRACES[skill](payload, answer)
    if arm == "lsb":
        prompt, output = lsb(prompt), lsb(output)
    return rec, prompt, output


def texts(skill: str, arm: str, rng: random.Random, split: str,
          scale: str | None = None) -> tuple[str, str]:
    """(prompt, output) of one record."""
    return make(skill, arm, rng, split, scale)[1:]


@lru_cache(maxsize=1)
def bpe():
    from tokenizers import Tokenizer   # only the BPE arms need it
    return Tokenizer.from_file(str(BPE_FILE))


def bpe_ids(text: str, digits: bool) -> list[int]:
    """Token ids of the main model's BPE, shifted past PAD, BOS and EOS;
    with `digits`, each digit is encoded on its own."""
    pieces = DIGIT_OR_REST.findall(text) if digits else [text]
    return [i + 3 for piece in pieces for i in bpe().encode(piece, add_special_tokens=False).ids]


def encode_tok(prompt: str, output: str, tok: str) -> tuple[list[int], list[int]]:
    if tok == "bytes":
        return encode(prompt, output, "bytes")
    p = [BOS] + bpe_ids(prompt, tok == "bpe-digits")
    o = bpe_ids(output, tok == "bpe-digits") + [EOS]
    return p + o, [-100] * len(p) + o


class CatalogueRun(Run):
    """One skill, one arm. Task names: `skill` (train, and the held-out
    test) and `longer` (held-out problems at the pilot's extrapolate scale)."""

    def __init__(self, args):
        super().__init__(args)
        self.model.rope_offset = getattr(args, "rope_offset", 0)
        if getattr(args, "tok", "bytes") != "bytes":   # the BPE vocabulary: a new embedding and head
            torch.manual_seed(args.seed)
            self.vocab = 3 + bpe().get_vocab_size()
            self.model = GPT(args.dim, args.layers, args.heads, ctx=args.ctx, vocab=self.vocab,
                             pos=args.pos).to(self.device)
            decay = [p for p in self.model.parameters() if p.dim() == 2]
            rest = [p for p in self.model.parameters() if p.dim() < 2]
            self.opt = torch.optim.AdamW(
                [{"params": decay, "weight_decay": args.wd}, {"params": rest, "weight_decay": 0.0}],
                lr=args.lr, betas=(0.9, 0.98))
            self.model.rope_offset = getattr(args, "rope_offset", 0)

    def decode(self, ids: list[int]) -> str:
        if getattr(self.a, "tok", "bytes") == "bytes":
            return text_of(ids)
        return bpe().decode([i - 3 for i in ids if i >= 3])

    def record(self, name: str, rng: random.Random, split: str):
        while True:
            scale = "extrapolate" if name == "longer" else getattr(self.a, "scale", None)
            prompt, output = texts(self.a.skill, self.a.arm, rng, split, scale)
            ids, lab = encode_tok(prompt, output, getattr(self.a, "tok", "bytes"))
            if len(ids) <= self.a.ctx:
                return ids, lab

    def test_set(self, name: str):
        if name not in self.tests:
            rng = random.Random(10_000 + zlib.crc32(f"{self.a.skill}:{name}".encode()) % 997)
            n = self.a.test_n if name == "skill" else self.a.test_n // 2
            self.tests[name] = [self.record(name, rng, "test") for _ in range(n)]
        return self.tests[name]


def examples(skill: str, arm: str, n: int = 3) -> list[dict]:
    rng = random.Random(7)
    return [dict(zip(("prompt", "output"), texts(skill, arm, rng, "train"))) for _ in range(n)]


def text_of(ids) -> str:
    return bytes(i - 3 for i in ids if i >= 3).decode("utf-8", errors="replace")


@torch.no_grad()
def mistakes(run: "CatalogueRun", name: str, n: int = 8) -> list[dict]:
    """Up to n held-out records the model gets wrong: the prompt, the
    answer, the model's own reading (each output byte given the right
    ones before it, which is the greedy output up to its first slip),
    and the first line (`" ; "`-separated) where they differ."""
    run.model.eval()
    found = []
    data = run.test_set(name)
    for i in range(0, len(data), 512):
        ids, lab = collate(data[i:i + 512], run.device)
        with torch.autocast(run.device, dtype=torch.bfloat16, enabled=run.device == "cuda"):
            pred = run.model(ids)[:, :-1].argmax(-1)
        tgt = lab[:, 1:]
        for j in range(ids.shape[0]):
            mask = tgt[j] != -100
            if bool((pred[j][mask] == tgt[j][mask]).all()):
                continue
            gold, got = run.decode(tgt[j][mask].tolist()), run.decode(pred[j][mask].tolist())
            prompt = run.decode([x for x, y in zip(ids[j].tolist(), lab[j].tolist()) if y == -100])
            lines = gold.split(" ; ")
            mine = got.split(" ; ")
            wrong = next((k for k, line in enumerate(lines) if k >= len(mine) or mine[k] != line), len(lines) - 1)
            found.append({"prompt": prompt, "answer": gold, "model": got, "first_wrong_line": wrong,
                          "lines": len(lines)})
            if len(found) >= n:
                run.model.train()
                return found
    run.model.train()
    return found


def run_one(a) -> dict:
    a.vocab = "bytes"
    run = CatalogueRun(a)
    level, intent, needs = P.CASES[a.skill]
    first = run.phase("skill", {"skill": 1.0}, {"skill": a.threshold}, a.budget, ["skill"])
    if first["passed"]:
        run.phase("settle", {"skill": 1.0}, {}, 0, ["skill"], fixed=SETTLE)
    final = run.curve[-1]["skill"]
    longer = run.accuracy("longer")
    outputs = Counter(tuple(x for x in lab if x != -100) for _, lab in run.test_set("skill"))
    baseline = outputs.most_common(1)[0][1] / len(run.test_set("skill"))
    reached = first["end"] if first["passed"] else None
    out = {
        "exp": "c1", "skill": a.skill, "arm": a.arm, "seed": a.seed,
        "level": level, "intent": intent, "needs": list(needs),
        "kind": "fact" if is_fact(a.skill) else "algorithm", "universe": universe(a.skill),
        "trace": a.skill in P.TRACE_CASES,
        "params": sum(p.numel() for p in run.model.parameters()),
        "config": {k: v for k, v in vars(a).items() if k != "out"},
        "seconds": round(time.perf_counter() - run.t0, 1), "steps": run.step,
        "steps_to": {"0.9": reached},
        "best": max(r["skill"] for r in run.curve), "final": final, "longer": longer,
        "baseline": baseline,
        "curve": run.curve, "phases": run.phases, "examples": examples(a.skill, a.arm),
        "mistakes": mistakes(run, "skill"),
    }
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("skill", "arm", "seed", "steps_to", "best",
                                          "final", "longer", "seconds")}), flush=True)
    return out


# --- the grid, shared out over machines --------------------------------------
LEVEL_STEPS = {"L0": 2500, "L1": 5000, "L2": 7000, "L3": 9000, "L4": 9000}


def grid(seeds=SEEDS, arms=ARMS, skills=SKILLS) -> list[dict]:
    return [{"skill": s, "arm": arm, "seed": seed, "key": f"c1_{s}_{arm}_s{seed}"}
            for seed in seeds for arm in arms for s in skills]


def cost(cell: dict) -> float:
    """A rough guess of a run's seconds, for sharing runs out."""
    level = P.CASES[cell["skill"]][0]
    return LEVEL_STEPS[level] * (0.05 if cell["arm"] == "surface" else 0.035) + 60


def shard(cells: list[dict], shards: int, index: int) -> list[dict]:
    loads = [0.0] * shards
    mine = []
    for cell in sorted(cells, key=lambda c: (-cost(c), c["key"])):
        k = min(range(shards), key=lambda i: (loads[i], i))
        loads[k] += cost(cell)
        if k == index:
            mine.append(cell)
    return mine


def launch(argv: list[str], log: Path, tries: int = 3) -> bool:
    """One run in its own process, its output in `log`; a run that exits
    with an error (a CUDA fault on a shared GPU) is tried again."""
    log.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(tries):
        with log.open("a", encoding="utf-8") as f:
            done = subprocess.run([sys.executable, "-m", "experiments.catalogue.run", *argv],
                                  stdout=f, stderr=subprocess.STDOUT)
        if done.returncode == 0:
            return True
    return False


def run_parser() -> argparse.ArgumentParser:
    ap = parser()
    ap.add_argument("--skill", choices=SKILLS, required=True)
    ap.add_argument("--tok", choices=TOKS, default="bytes", help="bytes, or the main model's BPE")
    ap.add_argument("--scale", choices=("small", "medium", "long", "extrapolate"), default=None,
                    help="train and test at this one input size (default: the pilot's mix)")
    ap.add_argument("--rope-offset", type=int, default=0,
                    help="training only: rotary positions start at a random place up to this")
    ap.set_defaults(arm="canonical", budget=BUDGET, ctx=1024, pos="rope")
    return ap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="c1")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--skills", default="", help="comma list, default all")
    ap.add_argument("--jobs", type=int, default=1, help="runs at once")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="print this shard's runs and stop")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = [x for x in a.rest if x != "--"]
    cells = grid([int(s) for s in a.seeds.split(",")], a.arms.split(","),
                 a.skills.split(",") if a.skills else SKILLS)
    mine = shard(cells, a.shards, a.shard)
    outdir = HERE / "results" / a.tag
    todo = [c for c in mine if not (outdir / f"{c['key']}.json").exists()]
    print(f"{a.tag}: shard {a.shard}/{a.shards}: {len(mine)} runs, {len(todo)} to do, "
          f"{a.jobs} at a time, about {sum(cost(c) for c in mine) / 3600 / max(1, a.jobs):.1f} h",
          flush=True)
    if a.list:
        for c in mine:
            print(f"  {c['key']:48s} cost {cost(c):7.0f}")
        return
    t0 = time.perf_counter()

    def one(cell: dict) -> bool:
        out = outdir / f"{cell['key']}.json"
        argv = ["--skill", cell["skill"], "--arm", cell["arm"], "--seed", str(cell["seed"]),
                "--out", str(out), *extra]
        ok = launch(argv, outdir / "logs" / f"{cell['key']}.log")
        print(f"{time.perf_counter() - t0:7.0f}s {cell['key']}: {'done' if ok else 'failed'}", flush=True)
        return ok

    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        done = list(pool.map(one, todo))
    missing = done.count(False)
    print(f"{a.tag}: shard {a.shard}/{a.shards} ended, {missing} run(s) failed", flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if "--skill" in sys.argv:
        run_one(run_parser().parse_args())
    else:
        main()
