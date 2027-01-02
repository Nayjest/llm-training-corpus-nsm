"""Which size and how many tokens: a plan from the scaling law, before anything is trained.

    python -m training.plan <run> --minutes 60          # the best size for an hour of one GPU
    python -m training.plan <run> --target 80           # the cheapest size and budget to 80% valid
    python -m training.plan <run> --optimum             # each size at its own optimum of epochs
    python -m training.plan <run>                       # every size at the run's own epochs

<run> is a finished run (its id, or the start of it) of the recipe to plan: it gives the
recipe's level in the law (training/law.py) and the tokens an epoch of it reads. Every
recipe on a new release or decoder needs one such run first; S at 10 epochs is the cheap
one (about 25 minutes on an RTX 3090).

For each size of the ladder (the trained sizes and two larger ones that follow its pattern)
the plan prints the tokens the budget buys (its parameters counted as the recipe's decoder
counts them, from the recipe's runs), the chat bench the law predicts when the recipe's runs
asked it (its size steps are checked blind; its epochs rest on round 1 alone), the epochs that makes, the valid and probe
answers the law predicts, and the minutes. Time comes from training/timing (one GPU,
paired): a token costs t0 + F / P seconds, F the model's FLOPs a token, fitted to the
timed sizes, times what the recipe's own runs spent beyond the steps (evaluations, books,
packing), read from their tokens a second. A size or budget outside the evidence (larger
than any trained model, or fewer tokens a parameter than any trained run) is marked: the
law has not been checked there. docs/proposals/scaling.md describes the method.

--optimum gives each size its own budget: the tokens at which the next size of the ladder
could read FLOOR tokens a parameter in the same time. Below it the larger model cannot yet
be trained to the floor, so the size is the best use of the time; above it the law prefers
the larger model, a·ln(N) against b·ln(D). It comes to about 12-20 tokens a parameter. A
size kept for its compactness may read more; none should read less.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tomllib
from pathlib import Path

from training import common, law

TIMING = common.HERE / "timing" / "results" / "timing.json"
STATS = common.REPO / "datasets" / "stats.json"
VOCAB, CONTEXT, HEAD_DIM = 8192, 512, 64
FLOOR = 5       # tokens a parameter below which a run undershoots the law (3XL at 2.5: -1.2 points)

# hidden, layers, ffn: the trained ladder, then sizes on its pattern (hidden x1.25-1.5, more
# layers, ffn about 2.8x hidden), each about twice the last, not trained yet
LADDER = {"2xs": (128, 6, 384), "xs": (192, 6, 576), "s": (256, 8, 768), "m": (384, 8, 1024),
          "l": (512, 10, 1408), "xl": (640, 12, 1792), "2xl": (768, 14, 2048),
          "3xl": (1024, 16, 2816)}


def non_embedding(hidden: int, layers: int, ffn: int) -> int:
    """Parameters without the embedding: attention and SwiGLU, full multi-head (norms aside)."""
    return layers * (4 * hidden * hidden + 3 * hidden * ffn)


def flops(hidden: int, layers: int, ffn: int, context: int = CONTEXT, vocab: int = VOCAB) -> float:
    """Training FLOPs a token: the weights, the tied head and causal attention, forward and back."""
    return 6 * non_embedding(hidden, layers, ffn) + 6 * hidden * vocab + 6 * layers * context * hidden


def shape(model: dict) -> tuple[int, int, int]:
    return model["hidden_size"], model["layers"], model["ffn"]


def speed(path: Path = TIMING, batch: int = 32) -> dict:
    """1 / tokens a second = t0 + F / P, least squares over the timed sizes at one batch."""
    data = json.loads(path.read_text(encoding="utf-8"))
    xs, ys = [], []
    for row in data["rows"]:
        if row.get("batch") != batch or not row.get("tokens_per_second"):
            continue
        cfg = tomllib.loads(common.config_path(row["config"]).read_text(encoding="utf-8"))
        xs.append(flops(*shape(cfg["model"])))
        ys.append(1 / row["tokens_per_second"])
    if len(xs) < 2:
        raise ValueError(f"{path}: fewer than two sizes timed at batch {batch}")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return {"t0": my - slope * mx, "peak": 1 / slope, "gpu": data.get("gpu"), "sizes": len(xs)}


def seconds_per_token(timing: dict, f: float, overhead: float) -> float:
    return (timing["t0"] + f / timing["peak"]) * overhead


def recipe(run: str, pts: list[dict]) -> dict:
    """The recipe of a finished run: its points, the tokens an epoch reads, its runs' overhead."""
    found = [p for p in pts if p["id"] == run] or [p for p in pts if p["id"].startswith(run)]
    if not found:
        raise SystemExit(f"no finished run of training/runs/ is {run!r} or begins with it")
    key = found[0]["recipe"]
    mine = [p for p in pts if p["recipe"] == key]
    per_epoch = statistics.median(p["D"] / p["epochs"] for p in mine if p.get("epochs"))
    counted = []          # the decoder's own count against the ladder's (vg3's differs from vg2's)
    for p in mine:
        info = json.loads((common.RUNS / p["id"] / "run.json").read_text(encoding="utf-8"))
        counted.append(p["N"] / non_embedding(*shape(info["config"]["model"])))
    return {"key": key, "points": mine, "per_epoch": per_epoch, "release": found[0]["release"],
            "id": found[0]["id"], "epochs": found[0]["epochs"], "n_scale": statistics.median(counted)}


def overhead(rec: dict, timing: dict) -> float:
    """The recipe's runs' time a token against the steps alone (evaluations, books, packing)."""
    ratios = []
    for p in rec["points"]:
        info = json.loads((common.RUNS / p["id"] / "run.json").read_text(encoding="utf-8"))
        tps = info.get("tokens_per_second")
        if tps and (info.get("environment") or {}).get("gpu", "").endswith(timing.get("gpu") or "?"):
            ratios.append((1 / tps) / (timing["t0"] + flops(*shape(info["config"]["model"])) / timing["peak"]))
    return statistics.median(ratios) if ratios else 1.0


def level(fitted: dict, rec: dict, metric: str) -> float:
    cs = [c for c in law.cells(rec["points"], metric)]
    if not cs:
        raise SystemExit(f"{rec['id']}: no {metric} answers to take the level from")
    return statistics.fmean(law.level_of(fitted, c) for c in cs)


def supply(stats: dict) -> dict:
    """What more draws of the release's generators can give, per language: the share of
    records of exhaustive kinds (every text is in the release already, so more draws only
    repeat them) and the distinct stories there are to draw, from the release's own draw
    curve (u unique of n draws: about n * n / (2 * (n - u)) if draws were even, a floor)."""
    from nsm import release
    out = {}
    for code, lang in stats["languages"].items():
        kinds = lang["types"]
        total = sum(kinds.values())
        drawn = sum(v for k, v in kinds.items() if k not in release.NOT_STORIES)
        n, u = lang["curve"][-1]
        out[code] = {"records": total, "exhaustive": (total - drawn - kinds.get("talk", 0)) / total,
                     "stories": drawn, "distinct": n * n / (2 * (n - u)) if n > u else math.inf}
    return out


def optimum(timing: dict, n_scale: float = 1.0, floor: float = FLOOR) -> dict[str, float]:
    """Each size's optimum of tokens: floor * N' * s(N') / s(N), N' the next size and s the
    seconds a token. The recipe's overhead multiplies both times alike and drops out. The
    largest size has no next one, so no optimum here."""
    names = list(LADDER)
    spt = {k: seconds_per_token(timing, flops(*LADDER[k]), 1.0) for k in names}
    return {k: floor * non_embedding(*LADDER[up]) * n_scale * spt[up] / spt[k]
            for k, up in zip(names, names[1:])}


def table(rec: dict, laws: dict, timing: dict, over: float, evidence: dict, *, minutes=None, epochs=None,
          target=None, best=None) -> list[dict]:
    """best: the tokens of each size (from optimum()); a size not in it is left out."""
    rows = []
    for name, (h, layers, ffn) in LADDER.items():
        if best is not None and name not in best:
            continue
        n = non_embedding(h, layers, ffn) * rec.get("n_scale", 1.0)
        spt = seconds_per_token(timing, flops(h, layers, ffn), over)
        if minutes is not None:
            d = minutes * 60 / spt
        elif best is not None:
            d = best[name]
        elif target is not None:
            fitted, lv = laws["valid"]
            t = law.FORMS[fitted["form"]][0](target / 100)
            d = law.D0 * math.exp((t - lv - fitted["a"] * math.log(n / law.N0)) / fitted["b"])
        else:
            d = epochs * rec["per_epoch"]
        row = {"size": name, "N": n, "D": d, "epochs": d / rec["per_epoch"], "minutes": d * spt / 60}
        for metric, (fitted, lv) in laws.items():
            row[metric] = 100 * law.predict(fitted, lv, n, d)
        notes = []
        if n > 1.25 * evidence["N"]:
            notes.append("larger than any trained")
        if d / n < evidence["tokens_per_parameter"]:
            notes.append("fewer tokens a parameter than any run")
        if row["epochs"] < 1:
            notes.append("less than one pass")
        row["outside"] = ", ".join(notes)
        rows.append(row)
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="a finished run of the recipe (its id or the start of it)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--minutes", type=float, help="the training time of one GPU")
    g.add_argument("--target", type=float, help="valid answers to reach, in percent")
    g.add_argument("--epochs", type=float, help="every size at these epochs (default: the run's own)")
    g.add_argument("--optimum", action="store_true", help="each size at its own optimum of tokens")
    ap.add_argument("--floor", type=float, default=FLOOR, help="tokens a parameter the next size must reach (--optimum)")
    ap.add_argument("--timing", type=Path, default=TIMING, help="a training.timing result of the GPU to plan on")
    a = ap.parse_args()

    pts = law.points()
    rec = recipe(a.run, pts)
    laws, misses = {}, {}
    for metric in ("valid", "probe", "bench"):
        cs = law.cells(pts, metric)
        if metric == "bench" and not law.cells(rec["points"], metric):
            continue                    # the recipe's runs did not ask the bench: no level for it
        fitted, checks = law.best(cs)
        laws[metric] = (fitted, level(fitted, rec, metric))
        check = checks[fitted["form"]]
        misses[metric] = check["miss_sizes"] if metric == "bench" else check["miss"]
    timing = speed(a.timing)
    over = overhead(rec, timing)
    big = [p for p in pts if p["N"] >= law.CALIBRATE_FROM]
    evidence = {"N": max(p["N"] for p in pts), "tokens_per_parameter": min(p["D"] / p["N"] for p in big)}
    epochs = a.epochs or rec["epochs"]
    best = optimum(timing, rec.get("n_scale", 1.0), a.floor) if a.optimum else None
    rows = table(rec, laws, timing, over, evidence, minutes=a.minutes, target=a.target, best=best,
                 epochs=None if a.minutes or a.target or a.optimum else epochs)

    print(f"recipe of {rec['id']} ({len(rec['points'])} runs on {rec['release']}): "
          f"{rec['per_epoch'] / 1e6:.0f}M tokens an epoch")
    print(f"time on {timing['gpu']}: a token costs {timing['t0'] * 1e6:.2f} us + FLOPs / "
          f"{timing['peak'] / 1e12:.0f} TFLOP/s, x{over:.2f} for this recipe's evaluations and data")
    bench = (f", the bench {misses['bench']:.2f} on size steps (its epochs rest on round 1 alone)"
             if "bench" in laws else "")
    print(f"law: valid misses {misses['valid']:.2f} points blind, probe {misses['probe']:.2f}{bench}; "
          f"trained sizes reach {evidence['N'] / 1e6:.0f}M without the embedding, "
          f"{evidence['tokens_per_parameter']:.0f} tokens a parameter at the fewest\n")
    head = "budget" if a.minutes else "to reach" if a.target else "optimum" if a.optimum else "epochs"
    cols = [m for m in ("valid", "probe", "bench") if m in laws]
    print(f"{'size':5s} {'N':>7s} {'tokens':>8s} {'epochs':>6s} {'tok/N':>6s} {'minutes':>7s} "
          + " ".join(f"{m:>6s}" for m in cols) + f"  ({head})")
    inside = [r for r in rows if not r["outside"]]
    for r in rows:
        print(f"{r['size']:5s} {r['N'] / 1e6:6.1f}M {r['D'] / 1e6:7.0f}M {r['epochs']:6.1f} {r['D'] / r['N']:6.0f} "
              f"{r['minutes']:7.0f} " + " ".join(f"{r[m]:6.2f}" for m in cols) + f"  {r['outside']}")
    stats = json.loads(STATS.read_text(encoding="utf-8")) if STATS.exists() else None
    if stats and stats.get("version") == rec["release"]:
        have = supply(stats)
        share = statistics.fmean(v["exhaustive"] for v in have.values())
        least = min(have.values(), key=lambda v: v["distinct"] / v["stories"])
        print(f"\nsupply of {rec['release']}: {100 * share:.0f}% of the records are of exhaustive kinds (more "
              f"draws repeat them); stories can be drawn fresh at least {least['distinct'] / least['stories']:.0f} "
              f"times the release's ({least['distinct'] / 1e6:.1f}M distinct a language at the fewest)")
    if a.minutes and inside:
        top = max(inside, key=lambda r: r["valid"])
        compact = min((r for r in inside if r["valid"] >= top["valid"] - 0.5), key=lambda r: r["N"])
        print(f"\nbest inside the evidence: {top['size']} for {top['epochs']:.1f} epochs; "
              f"the smallest within half a point: {compact['size']} for {compact['epochs']:.1f}")
        if "bench" in laws:
            chat = max(inside, key=lambda r: r["bench"])
            print(f"best for the chat bench: {chat['size']} for {chat['epochs']:.1f} epochs")
    if a.target and inside:
        cheap = min(inside, key=lambda r: r["minutes"])
        print(f"\ncheapest inside the evidence: {cheap['size']} for {cheap['epochs']:.1f} epochs, "
              f"{cheap['minutes']:.0f} minutes")


if __name__ == "__main__":
    main()
