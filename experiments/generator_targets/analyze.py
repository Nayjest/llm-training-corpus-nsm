"""The pilot's tables (README.md), from results/s<seed>/: each arm against T0 on the
same seed, the decision rule applied, the time cost, and the determinism check.

    python -m experiments.generator_targets.analyze            # print
    python -m experiments.generator_targets.analyze --write    # and write RESULTS.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ARMS = ("t0", "d", "sd")
NAMES = {"t0": "T0", "d": "D", "sd": "SD"}
NAMED = ("grounding", "belief", "logic", "para_new")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def one(seed_dir: Path, arm: str, tag: str = "") -> dict | None:
    """What a run of an arm measured, or None where it is not in yet."""
    meta = seed_dir / f"{arm}{'-' + tag if tag else ''}.json"
    if not meta.exists():
        return None
    m = read(meta)
    run = seed_dir / m["run"]
    info = read(run / "run.json")
    version = info["dataset"]["version"]
    summary = read(run / "eval" / f"d{version}" / "summary.json")
    bench = summary["bench_chat"]
    res = info["result"]
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    return {
        "run": m["run"], "seed": m["seed"], "hash": m["final_weights_sha256"],
        "bench": bench["all"]["passed"], "total": bench["all"]["total"],
        "skills": {k: v["passed"] for k, v in bench["by_skill"].items()},
        "valid": res["chat"]["valid"]["accuracy"], "probe": res["chat"]["probe"]["accuracy"],
        "skills_passed": res["skills_chat"]["passed"],
        "bpc": res["valid"]["bpc_text"], "bpc_chat": res["chat"]["valid"]["bpc"],
        "seconds": m["train_seconds"], "main_seconds": info["train_seconds"],
        "tokens_per_second": info.get("tokens_per_second"), "steps": info["steps"],
        "gpu": m["environment"].get("gpu"),
        "targets": info["dataset"].get("targets", {}),
        "curve": curve(rows),
    }


def curve(rows: list[dict]) -> list[tuple[float, float, float]]:
    """(seconds, valid accuracy, probe accuracy) at each check of the main phase,
    the time read from the training row at or before its step."""
    times = sorted((r["step"], r["seconds"]) for r in rows if r.get("kind") == "train")
    out = []
    for r in rows:
        if r.get("kind") != "eval" or not r.get("step"):
            continue
        before = [s for step, s in times if step <= r["step"]]
        if before:
            out.append((before[-1], r["valid/mean"]["accuracy"], r["probe/mean"]["accuracy"]))
    return out


def at_time(c: list[tuple[float, float, float]], seconds: float) -> tuple[float, float] | None:
    """The curve's valid and probe accuracy at a wall time, by linear interpolation."""
    for (t0, v0, p0), (t1, v1, p1) in zip(c, c[1:]):
        if t0 <= seconds <= t1:
            f = (seconds - t0) / (t1 - t0) if t1 > t0 else 0
            return v0 + f * (v1 - v0), p0 + f * (p1 - p0)
    return None


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def report() -> str:
    seeds = sorted(p for p in RESULTS.glob("s*") if p.is_dir())
    got = {(s.name, arm): one(s, arm) for s in seeds for arm in ARMS}
    out = ["# The pilot's results", "",
           "Written by `python -m experiments.generator_targets.analyze --write` from `results/`.", ""]
    out += ["## Each run", "",
            "| arm | seed | 977 checks | grounding | belief | logic | para_new | valid | probe | skills | text bpc | minutes | GPU |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for (seed, arm), r in sorted(got.items(), key=lambda x: (ARMS.index(x[0][1]), x[0][0])):
        if r is None:
            out.append(f"| {NAMES[arm]} | {seed[1:]} | not in yet | | | | | | | | | | |")
            continue
        s = r["skills"]
        out.append(f"| {NAMES[arm]} | {r['seed']} | {r['bench']} | {s.get('grounding', 0)} | {s.get('belief', 0)} | "
                   f"{s.get('logic', 0)} | {s.get('para_new', 0)} | {r['valid']:.2%} | {r['probe']:.2%} | "
                   f"{r['skills_passed']} | {r['bpc']:.4f} | {r['seconds'] / 60:.1f} | {r['gpu']} |")
    out += ["", "## Each arm against T0, paired by seed", "",
            "Δ is the arm minus T0 on the same seed; the mean over the seeds, and in brackets each seed.", "",
            "| arm | Δ 977 checks | seeds up | Δ grounding | Δ belief | Δ logic | Δ para_new | Δ valid | Δ probe | Δ skills | Δ text bpc | time × T0 | rule |",
            "|---|---|---:|---|---|---|---|---|---|---|---|---|---|"]
    decided = {}
    for arm in ARMS[1:]:
        pairs = [(got[s.name, "t0"], got[s.name, arm]) for s in seeds
                 if got.get((s.name, "t0")) and got.get((s.name, arm))]
        if not pairs:
            continue

        def d(f):
            vals = [f(b) - f(a) for a, b in pairs]
            return mean(vals), vals

        bench, each = d(lambda r: r["bench"])
        up = sum(v > 0 for v in each)
        cols = [f"{bench:+.1f} ({', '.join(f'{v:+d}' for v in each)})", f"{up}/{len(each)}"]
        for k in NAMED:
            m, vals = d(lambda r, k=k: r["skills"].get(k, 0))
            cols.append(f"{m:+.1f} ({', '.join(f'{v:+d}' for v in vals)})")
        dv, _ = d(lambda r: r["valid"] * 100)
        dp, _ = d(lambda r: r["probe"] * 100)
        ds, sv = d(lambda r: r["skills_passed"])
        db, _ = d(lambda r: r["bpc"])
        ratio = mean(b["seconds"] / a["seconds"] for a, b in pairs)
        holds = (bench >= 5 and up >= 2 and dv >= -1 and dp >= -1 and ds >= -2 and ratio <= 1.05
                 and len(pairs) == 3)
        decided[arm] = holds
        cols += [f"{dv:+.2f}", f"{dp:+.2f}", f"{ds:+.1f} ({', '.join(f'{v:+d}' for v in sv)})",
                 f"{db:+.4f}", f"{ratio:.3f}", "holds" if holds else "fails"]
        out.append(f"| {NAMES[arm]} | " + " | ".join(cols) + " |")
    out += ["", "The rule (README.md): at least +5 of the 977 on the mean and up in two of three seeds; "
            "valid and probe each no more than a point lower; no more than two skills fewer; "
            "at most 1.05× T0's wall time.", ""]
    # equal time: each arm's checks at T0's wall time, where it took longer
    out += ["## Equal time", "",
            "The main phase's valid and probe answers (corpus layout, the checks every 1,000 steps), "
            "each arm read at T0's wall time on the same seed.", "",
            "| arm | seed | T0 minutes | arm minutes | T0 valid / probe at its end | arm valid / probe at T0's time |",
            "|---|---:|---:|---:|---|---|"]
    for arm in ARMS[1:]:
        for s in seeds:
            a, b = got.get((s.name, "t0")), got.get((s.name, arm))
            if not (a and b and a["curve"] and b["curve"]):
                continue
            end = a["curve"][-1]
            there = at_time(b["curve"], end[0])
            arm_at = f"{there[0]:.2%} / {there[1]:.2%}" if there else "—"
            out.append(f"| {NAMES[arm]} | {s.name[1:]} | {a['main_seconds'] / 60:.1f} | {b['main_seconds'] / 60:.1f} | "
                       f"{end[1]:.2%} / {end[2]:.2%} | {arm_at} |")
    repeat = one(RESULTS / "repeat", "t0", "repeat") if (RESULTS / "repeat").exists() else None
    first = got.get(("s0", "t0"))
    out += ["", "## Determinism", ""]
    if repeat and first:
        same = repeat["hash"] == first["hash"]
        out.append(f"T0 seed 0 trained twice, on {first['gpu']} and {repeat['gpu']}: final weights "
                   f"{'the same' if same else 'different'} (`{first['hash'][:16]}`, `{repeat['hash'][:16]}`); "
                   f"977 checks {first['bench']} and {repeat['bench']}.")
    else:
        out.append("The repeat of T0 seed 0 is not in yet.")
    out += ["", "## Targets placed", ""]
    for arm in ARMS[1:]:
        r = next((got[s.name, arm] for s in seeds if got.get((s.name, arm))), None)
        if r:
            out.append(f"- {NAMES[arm]}: {json.dumps(r['targets'], ensure_ascii=False)}")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    text = report()
    print(text)
    if a.write:
        (HERE / "RESULTS.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
