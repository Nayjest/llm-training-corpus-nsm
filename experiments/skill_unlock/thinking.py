"""Thinking experiments: how detailed thinking must be, whether a model
learns to think only where it needs to, and whether thinking carries
over to longer numbers.

    python -m experiments.skill_unlock.thinking --jobs 4                  # the whole grid
    python -m experiments.skill_unlock.thinking --shards 6 --shard 0      # a sixth of it
    python -m experiments.skill_unlock.thinking --list                    # its runs, by expected cost

E1, detail. The n-by-n product (n = 3, 4, 5) from scratch with part of
its trace: `sums` (running sums only, each partial product worked out in
one pass) or `products` (the calls only, their sum worked out in one
pass). The full trace and the answer only are the boundary map's
`trace` and `direct` runs. Steps to 90% held-out exact, 20,000 at most.

E2, choice. One model on 13 shapes n-by-m (n, m = 2..5), 20,000 steps:
`always` thinks (full trace), `never` answers directly, `adaptive`
thinks only where n*m > 9, that is past 3x3, where the boundary map put
the one-pass limit. Three shapes are held out (2x4, 4x3, 5x2). At the
end every shape is decoded greedily: is the answer right, did the model
think, how long was its output.

E3, length. Thinking on n, m = 2..4 (9 shapes), 20,000 steps; tests on
4x4 (seen) and 5x5, 6x6, 3x6, 6x3 (longer than any seen). Positions:
learned absolute (`abs`), rotary (`rope`), none (`none`), and the last
two with each digit's place in its number (`+digit`, trained with
random shifts). Greedy decoding shows which line goes wrong first: a
call, a sum, how many lines, or the answer.

E4, shapes. E2 and E3 found thinking learned one shape at a time. E4
trains on many shapes at once, n, m = 1..5 (22 shapes, 20,000 steps),
holds three shapes in between out (4x3, 2x5, 5x3) and tests longer ones
(6x6, 7x7, 6x3, 3x6). Traces: `full`, `nocopy` (a call does not restate
the operand) and `sums` (no calls at all); positions: rotary, and
rotary or none with digit places. One model, L8d128.

    python -m experiments.skill_unlock.thinking --tag thinking_shapes --exps e4 --jobs 4

Every run is `thinking.py --exp ...` in its own process, like boundary.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from experiments.skill_unlock import tasks as T
from experiments.skill_unlock.boundary import MODELS, STEP_MS
from experiments.skill_unlock.run import EOS, PAD, STOI, Run, parser
from experiments.skill_unlock.sweep import launch

HERE = Path(__file__).resolve().parent
ITOS = {v: k for k, v in STOI.items()}
BUDGET = 20_000

E2_SHAPES = [(n, m) for n in range(2, 6) for m in range(2, 6)]
E2_HELD = [(2, 4), (4, 3), (5, 2)]
E3_TRAIN = [(n, m) for n in range(2, 5) for m in range(2, 5)]
E3_TEST = [(4, 4), (5, 5), (6, 6), (3, 6), (6, 3)]
E4_HELD = [(4, 3), (2, 5), (5, 3)]
E4_TRAIN = [(n, m) for n in range(1, 6) for m in range(1, 6) if (n, m) not in E4_HELD]
E4_SEEN = [(3, 3), (5, 5)]
E4_LONGER = [(6, 6), (7, 7), (6, 3), (3, 6)]
E4_TEST = E4_SEEN + E4_HELD + E4_LONGER


def shape(name: str) -> tuple[str, int, int]:
    kind, s = name.split("@")
    n, m = s.split("x")
    return kind, int(n), int(m)


def form(kind: str, n: int, m: int) -> str:
    """The thinking detail a record of this kind and shape is written with."""
    if kind == "always":
        return "full"
    if kind == "never":
        return "none"
    if kind == "adaptive":
        return "full" if n * m > 9 else "none"
    return kind


class ThinkRun(Run):
    def maker(self, name: str):
        kind, n, m = shape(name)
        detail = form(kind, n, m)
        return lambda r, s: T.thought(r, n, m, s, detail)


def text_of(ids: list[int]) -> str:
    out = []
    for t in ids:
        if t in (EOS, PAD):
            break
        out.append(ITOS.get(t, "?"))
    return "".join(out)


@torch.no_grad()
def generate(run: Run, data: list, chunk: int = 256) -> list[str]:
    """Greedy outputs for the prompts of `data` (records of one shape, so
    every prompt has the same length)."""
    model = run.model
    model.eval()
    outs = []
    for i in range(0, len(data), chunk):
        part = data[i:i + chunk]
        k = sum(1 for x in part[0][1] if x == -100)
        seq = torch.tensor([ids[:k] for ids, _ in part], device=run.device)
        done = torch.zeros(len(part), dtype=torch.bool, device=run.device)
        while seq.shape[1] < run.a.ctx and not bool(done.all()):
            with torch.autocast(run.device, dtype=torch.bfloat16, enabled=run.device == "cuda"):
                nxt = model(seq)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            seq = torch.cat([seq, nxt[:, None]], 1)
            done |= nxt == EOS
        outs += [text_of(row) for row in seq[:, k:].tolist()]
    model.train()
    return outs


UNIT = re.compile(r"[^;#]*;")


def first_wrong(out: str, want: str, m: int) -> str:
    """Where a greedy output first leaves the target trace: `right`, or the
    kind of the first wrong line (`call` i < m, then `sum`; m = 0 for a
    trace of sums only), `count` (the lines were right but too few or too
    many), or `answer`."""
    if out == want:
        return "right"
    got, ref = UNIT.findall(out.split("#")[0]), UNIT.findall(want)
    for i, r in enumerate(ref):
        if i >= len(got):
            return "count"
        if got[i] != r:
            return "call" if i < m else "sum"
    if len(got) != len(ref):
        return "count"
    return "answer"


def greedy_report(run: Run, name: str) -> dict:
    kind, n, m = shape(name)
    data = run.test_set(name)
    outs = generate(run, data)
    wants = [text_of(lab[sum(1 for x in lab if x == -100):]) for _, lab in data]
    right = sum(T.answer_of(o) == T.answer_of(w) and "#" in o for o, w in zip(outs, wants))
    report = {"answer": round(right / len(data), 4),
              "exact": round(sum(o == w for o, w in zip(outs, wants)) / len(data), 4),
              "thinks": round(sum(";" in o for o in outs) / len(data), 4),
              "length": round(sum(len(o) for o in outs) / len(data), 1),
              "example": outs[0]}
    detail = form(kind, n, m)
    if detail in ("full", "nocopy", "sums"):
        calls = 0 if detail == "sums" else m
        wrong = [first_wrong(o, w, calls) for o, w in zip(outs, wants)]
        report["first_wrong"] = {k: wrong.count(k) for k in ("right", "call", "sum", "count", "answer")}
    return report


def run_one(a) -> dict:
    r = ThinkRun(a)
    thr = a.threshold
    greedy = {}
    if a.exp == "e1":
        name = f"{a.detail}@{a.n}x{a.m}"
        watch = [name]
        r.phase(a.detail, {name: 1.0}, {name: thr}, a.budget, watch)
        tests = [name]
    elif a.exp == "e2":
        train = [s for s in E2_SHAPES if s not in E2_HELD]
        mix = {f"{a.policy}@{n}x{m}": 1.0 for n, m in train}
        watch = [f"{a.policy}@{n}x{m}" for n, m in E2_SHAPES]
        r.phase(a.policy, mix, {}, a.budget, watch, fixed=a.budget)
        tests = watch
    elif a.exp == "e3":
        mix = {f"full@{n}x{m}": 1.0 for n, m in E3_TRAIN}
        watch = [f"full@{n}x{m}" for n, m in E3_TEST]
        r.phase("full", mix, {}, a.budget, watch, fixed=a.budget)
        tests = watch
    elif a.exp == "e4":
        mix = {f"{a.detail}@{n}x{m}": 1.0 for n, m in E4_TRAIN}
        watch = [f"{a.detail}@{n}x{m}" for n, m in E4_TEST]
        r.phase(a.detail, mix, {}, a.budget, watch, fixed=a.budget)
        tests = watch
    else:
        raise SystemExit(f"unknown experiment {a.exp}")
    if a.exp != "e1":
        a.test_n = a.greedy_n
        r.tests = {}
        greedy = {t: greedy_report(r, t) for t in tests}

    def first(task: str, level: float):
        for row in r.curve:
            if row.get(task, 0) >= level:
                return row["step"]
        return None

    out = {"exp": a.exp, "arm": {"e1": a.detail, "e2": a.policy, "e3": a.label,
                                 "e4": f"{a.detail}-{a.label}"}[a.exp],
           "seed": a.seed, "n": a.n, "m": a.m,
           "params": sum(p.numel() for p in r.model.parameters()),
           "config": {k: v for k, v in vars(a).items() if k not in ("out", "verbose")},
           "seconds": round(time.perf_counter() - r.t0, 1), "steps": r.step,
           "phases": r.phases, "curve": r.curve, "final": r.curve[-1],
           "steps_to": {t: {str(lv): first(t, lv) for lv in (0.5, 0.9, 0.99)} for t in watch},
           "greedy": greedy}
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{a.exp} {out['arm']} seed={a.seed} steps={r.step} sec={out['seconds']} "
          f"final={ {k: v for k, v in out['final'].items() if '@' in k} }", flush=True)
    return out


# --- the grid -----------------------------------------------------------------

E1_MODELS = tuple(MODELS)
E1_SIZES = (3, 4, 5)
E1_DETAILS = ("sums", "products")
E2_MODELS = ("L4d64", "L4d128", "L8d128")
E2_POLICIES = ("always", "never", "adaptive")
E3_MODELS = ("L4d128", "L8d128")
E3_POSITIONS = ("abs", "rope", "none", "rope+digit", "none+digit")
E4_MODEL = "L8d128"
E4_DETAILS = ("full", "nocopy", "sums")
E4_POSITIONS = ("rope", "rope+digit", "none+digit")
E4_BUDGET = 20_000
SEEDS = (0, 1, 2)


def grid(exps=("e1", "e2", "e3"), seeds=SEEDS) -> list[dict]:
    cells = []
    for seed in seeds:
        if "e1" in exps:
            for model in E1_MODELS:
                for size in E1_SIZES:
                    for detail in E1_DETAILS:
                        cells.append({"exp": "e1", "model": model, "size": size, "arm": detail,
                                      "seed": seed, "key": f"e1_{model}_{size}x{size}_{detail}_s{seed}"})
        if "e2" in exps:
            for model in E2_MODELS:
                for policy in E2_POLICIES:
                    cells.append({"exp": "e2", "model": model, "arm": policy, "seed": seed,
                                  "key": f"e2_{model}_{policy}_s{seed}"})
        if "e3" in exps:
            for model in E3_MODELS:
                for pos in E3_POSITIONS:
                    cells.append({"exp": "e3", "model": model, "arm": pos, "seed": seed,
                                  "key": f"e3_{model}_{pos}_s{seed}"})
        if "e4" in exps:
            for detail in E4_DETAILS:
                for pos in E4_POSITIONS:
                    cells.append({"exp": "e4", "model": E4_MODEL, "arm": f"{detail}-{pos}", "seed": seed,
                                  "key": f"e4_{E4_MODEL}_{detail}-{pos}_s{seed}"})
    return cells


def cost(cell: dict) -> float:
    """A rough guess of a run's seconds, for sharing runs out."""
    _, trace_ms = STEP_MS[cell["model"]]
    if cell["exp"] == "e1":
        s = cell["size"]
        steps = ({3: 2000, 4: 4000, 5: 8000} if cell["arm"] == "sums" else {3: 8000, 4: BUDGET, 5: BUDGET})[s]
        return steps * 0.7 * trace_ms * (s / 5) ** 1.5 / 1000
    if cell["exp"] == "e4":
        return E4_BUDGET * 0.6 * trace_ms / 1000 + 900
    share = 0.5 if cell["exp"] == "e2" else 0.4
    return BUDGET * share * trace_ms / 1000 + 300


def shard(cells: list[dict], shards: int, index: int) -> list[dict]:
    loads = [0.0] * shards
    mine = []
    for cell in sorted(cells, key=lambda c: (-cost(c), c["key"])):
        k = min(range(shards), key=lambda i: (loads[i], i))
        loads[k] += cost(cell)
        if k == index:
            mine.append(cell)
    return mine


def argv_of(cell: dict, out: Path, extra: list[str]) -> list[str]:
    layers, width = MODELS[cell["model"]]
    argv = ["--exp", cell["exp"], "--seed", str(cell["seed"]), "--layers", str(layers),
            "--dim", str(width), "--heads", str(width // 32), "--budget", str(BUDGET), "--out", str(out)]
    if cell["exp"] == "e1":
        argv += ["--detail", cell["arm"], "--n", str(cell["size"]), "--m", str(cell["size"])]
    elif cell["exp"] == "e2":
        argv += ["--policy", cell["arm"], "--eval-every", "1000", "--test-n", "256"]
    elif cell["exp"] == "e3":
        pos, _, digit = cell["arm"].partition("+")
        argv += ["--label", cell["arm"], "--pos", pos, "--ctx", "384",
                 "--eval-every", "1000", "--test-n", "256"]
        if digit:
            argv += ["--digit-pos", "32", "--digit-offset", "16"]
    else:
        detail, _, label = cell["arm"].partition("-")
        pos, _, digit = label.partition("+")
        argv[argv.index("--budget") + 1] = str(E4_BUDGET)
        argv += ["--detail", detail, "--label", label, "--pos", pos, "--ctx", "512",
                 "--eval-every", "1000", "--test-n", "256"]
        if digit:
            argv += ["--digit-pos", "40", "--digit-offset", "16"]
    return argv + extra


def run_parser() -> argparse.ArgumentParser:
    ap = parser()
    ap.add_argument("--exp", choices=("e1", "e2", "e3", "e4"), required=True)
    ap.add_argument("--detail", choices=T.THOUGHTS, default="full")
    ap.add_argument("--policy", choices=E2_POLICIES, default="adaptive")
    ap.add_argument("--label", default="", help="the E3 position scheme, for the results")
    ap.add_argument("--greedy-n", type=int, default=512, help="records per shape decoded at the end")
    return ap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="thinking")
    ap.add_argument("--exps", default="e1,e2,e3")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--jobs", type=int, default=1, help="runs at once")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="print this shard's runs and stop")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = [x for x in a.rest if x != "--"]
    cells = grid(a.exps.split(","), [int(s) for s in a.seeds.split(",")])
    mine = shard(cells, a.shards, a.shard)
    outdir = HERE / "results" / a.tag
    todo = [c for c in mine if not (outdir / f"{c['key']}.json").exists()]
    print(f"{a.tag}: shard {a.shard}/{a.shards}: {len(mine)} runs, {len(todo)} to do, "
          f"{a.jobs} at a time, about {sum(cost(c) for c in mine) / 3600 / max(1, a.jobs):.1f} h",
          flush=True)
    if a.list:
        for c in mine:
            print(f"  {c['key']:40s} cost {cost(c):9.0f}")
        return
    t0 = time.perf_counter()

    def one(cell: dict) -> bool:
        out = outdir / f"{cell['key']}.json"
        ok = launch(argv_of(cell, out, extra), log=outdir / "logs" / f"{cell['key']}.log",
                    module="experiments.skill_unlock.thinking")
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
    if "--exp" in sys.argv:
        run_one(run_parser().parse_args())
    else:
        main()
