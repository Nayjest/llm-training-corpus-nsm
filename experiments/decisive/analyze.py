"""The decisive-words pilot's verdict, by the rule PREREG.md fixed before the runs.

    python -m experiments.decisive.analyze            # print it
    python -m experiments.decisive.analyze --write    # and write RESULTS.md

Per arm (TOK, MORE) against T0, paired by seed: the primary key, the composition
probe's rule share in the chat layout, by the exact one-sided sign-flip test, with
Holm over the two arms at a family alpha of 0.05; then the guards on the mean paired
differences. What decides nothing is reported after.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from experiments import prereg

HERE = Path(__file__).parent
RESULTS = HERE / "results"
ARMS = ("tok", "more")
NAMES = {"t0": "T0", "tok": "TOK", "more": "MORE"}
ALPHA = 0.05
GUARDS = {"valid": -1.0, "probe": -1.0, "para_new": -4.0}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def one(seed_dir: Path, arm: str) -> dict | None:
    """What a run of an arm measured, or None where it is not in yet."""
    meta = seed_dir / f"{arm}.json"
    if not meta.exists():
        return None
    m = read(meta)
    run = seed_dir / m["run"]
    info = read(run / "run.json")
    summary = read(run / "eval" / f"d{info['dataset']['version']}" / "summary.json")
    comp = summary.get("composition", {})
    res = info["result"]
    return {
        "rule": 100 * comp["chat"]["mean"]["rule"],
        "rule_corpus": 100 * comp["corpus"]["mean"]["rule"],
        "world": 100 * comp["chat"]["mean"]["world"], "seen": 100 * comp["chat"]["mean"]["seen"],
        "valid": 100 * res["chat"]["valid"]["accuracy"], "probe": 100 * res["chat"]["probe"]["accuracy"],
        "para_new": summary["bench_chat"]["by_skill"].get("para_new", {}).get("passed", 0),
        "grounding_belief": sum(summary["bench_chat"]["by_skill"].get(k, {}).get("passed", 0)
                                for k in ("grounding", "belief")),
        "bench": summary["bench_chat"]["all"]["passed"],
        "seconds": info["seconds"], "hash": m["final_weights_sha256"],
    }


def holm(ps: dict[str, float], alpha: float) -> dict[str, bool]:
    """Holm's step-down: which hypotheses are rejected at family level `alpha`."""
    order = sorted(ps, key=ps.get)
    out, going = {}, True
    for i, key in enumerate(order):
        going = going and ps[key] <= alpha / (len(order) - i)
        out[key] = going
    return out


def report() -> str:
    seeds = sorted(p for p in RESULTS.glob("s[0-9]*") if p.is_dir())
    got = {(s.name, arm): one(s, arm) for s in seeds for arm in ("t0", *ARMS)}
    lines = ["# The decisive-words pilot: the verdict", "",
             "Written by `python -m experiments.decisive.analyze --write` from `results/`, by the rule of "
             "[PREREG.md](PREREG.md).", ""]
    found, ps = {}, {}
    for arm in ARMS:
        pairs = [(got[s.name, "t0"], got[s.name, arm]) for s in seeds if got[s.name, "t0"] and got[s.name, arm]]
        if not pairs:
            continue
        diffs = {k: [b[k] - a[k] for a, b in pairs]
                 for k in ("rule", "rule_corpus", "world", "seen", "valid", "probe", "para_new",
                           "grounding_belief", "bench", "seconds")}
        diffs["seconds"] = [b["seconds"] / a["seconds"] for a, b in pairs]
        ps[arm] = prereg.flip_p(diffs["rule"])
        found[arm] = (pairs, diffs)
    rejected = holm(ps, ALPHA)
    lines += ["| arm | seeds | Δ rule share (chat) | p | Holm | Δ valid | Δ probe | Δ para_new | verdict |",
              "|---|---:|---:|---:|---|---:|---:|---:|---|"]
    for arm, (pairs, diffs) in found.items():
        guards = {k: statistics.mean(diffs[k]) for k in GUARDS}
        held = {k: v >= GUARDS[k] for k, v in guards.items()}
        complete = len(pairs) == 12
        verdict = ("PASS" if rejected[arm] and all(held.values()) else
                   "FAIL: " + ("the gain is not shown" if not rejected[arm] else
                               ", ".join(f"{k} guard" for k, ok in held.items() if not ok)))
        if not complete:
            verdict = f"not all seeds in ({len(pairs)} of 12)"
        lines.append(f"| {NAMES[arm]} | {len(pairs)} | {statistics.mean(diffs['rule']):+.2f} | {ps[arm]:.4f} | "
                     f"{'rejects' if rejected[arm] else 'holds'} | {guards['valid']:+.2f} | {guards['probe']:+.2f} | "
                     f"{guards['para_new']:+.1f} | {verdict} |")
    lines += ["", "Reported, deciding nothing (mean paired difference):", "",
              "| arm | rule share, corpus | world wins | a trained pair wins | grounding + belief | 977 checks | time × T0 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, (pairs, diffs) in found.items():
        m = {k: statistics.mean(v) for k, v in diffs.items()}
        lines.append(f"| {NAMES[arm]} | {m['rule_corpus']:+.2f} | {m['world']:+.2f} | {m['seen']:+.2f} | "
                     f"{m['grounding_belief']:+.2f} | {m['bench']:+.1f} | {m['seconds']:.3f} |")
    lines += ["", "| seed | T0 rule | TOK rule | MORE rule |", "|---:|---:|---:|---:|"]
    for s in seeds:
        cells = [f"{got[s.name, a]['rule']:.1f}" if got[s.name, a] else "—" for a in ("t0", *ARMS)]
        lines.append(f"| {s.name[1:]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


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
