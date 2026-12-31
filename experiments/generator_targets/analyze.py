"""The pilot's tables (README.md), from results/s<seed>/: each arm against T0 on the
same seed, the decision rule applied, the time cost, and the determinism check.

    python -m experiments.generator_targets.analyze            # print
    python -m experiments.generator_targets.analyze --write    # and write RESULTS.md
"""

from __future__ import annotations

import argparse
import gzip
import json
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ARMS = ("t0", "d", "sd", "d96", "sd96")             # the fix arms against the pilot's T0
NAMES = {"t0": "T0", "d": "D", "sd": "SD", "d96": "D96", "sd96": "SD96"}
# A fix arm trains on machines T0 did not, so its clock is not set against T0's. λ changes no
# computation, so it costs what its pilot arm cost against T0 on the same machine, and is read
# at equal time at the step T0's time buys it (README.md, the fix arm).
TIMED_BY = {"d96": "d", "sd96": "sd"}
NAMED = ("grounding", "belief", "logic", "para_new")
FACTS = ("known", "about", "geography", "pretend")   # the types that hold facts of the worlds
AT = (3000, 6000, 10000)                             # the checks the facts are read at, and the end


@cache
def unknown_wordings(code: str) -> tuple[frozenset[str], tuple[str, ...], frozenset[str]]:
    """A language's ways to say a thing is not known («Невідомо.», «Не знаю.»,
    «Мені невідомо, …»): whole answers, the starts of those that go on to say
    what, and their first words."""
    from nsm.core.realize import Language
    lang = Language.load(code)
    said = [lang.answers.get("unknown", "")]
    for wordings in (lang.unknown.get("answers") or {}).values():
        said += wordings
    said += (lang.known or {}).get("dont_know", [])
    said = [w for w in said if w]
    return (frozenset(w for w in said if "{what}" not in w),
            tuple(w.split("{what}")[0] for w in said if "{what}" in w),
            frozenset(first_word(w) for w in said))


def first_word(text: str) -> str:
    return text.strip().split(" ")[0].strip(".,:;!?").lower()


def unknown_rates(path: Path) -> dict:
    """From a run's valid and probe answers: how often it starts to say a thing
    is unknown where the answer is not, and starts to answer where it is. An
    answer is greedy at each token given the gold before it, so its first word
    is the model's own choice. Unanswerable: the gold is one of the language's
    wordings of «unknown»; answerable: the gold does not even start like one."""
    n = {"answerable": 0, "said_unknown": 0, "unanswerable": 0, "answered": 0}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            whole, starts, firsts = unknown_wordings(a["lang"])
            gold = a["gold"].strip()
            said_unknown = first_word(a["predicted"]) in firsts
            if gold in whole or any(gold.startswith(w) for w in starts):
                n["unanswerable"] += 1
                n["answered"] += not said_unknown
            elif first_word(gold) not in firsts:
                n["answerable"] += 1
                n["said_unknown"] += said_unknown
    return {"unknown_to_answerable": n["said_unknown"] / max(1, n["answerable"]),
            "answered_unanswerable": n["answered"] / max(1, n["unanswerable"]), **n}


def facts_at(rows: list[dict], step: int | None) -> float | None:
    """The valid answers right of the fact-holding types at a check (the last if None)."""
    evals = [r for r in rows if r.get("kind") == "eval" and r.get("types")]
    if step is not None:
        evals = [r for r in evals if r["step"] == step]
    if not evals:
        return None
    t = evals[-1]["types"]
    got = [t[f"valid/{k}"] for k in FACTS if f"valid/{k}" in t]
    answers, right = sum(g[4] for g in got), sum(g[5] for g in got)
    return right / answers if answers else None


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
        # the run's own clock: it goes on across resumptions, and the harness's first
        # machines kept the wall time of training.train instead (run.py)
        "seconds": info["seconds"], "main_seconds": info["train_seconds"],
        "tokens_per_second": info.get("tokens_per_second"), "steps": info["steps"],
        "gpu": m["environment"].get("gpu"),
        "targets": info["dataset"].get("targets", {}),
        "curve": curve(rows),
        "by_step": [(r["step"], r["valid/mean"]["accuracy"], r["probe/mean"]["accuracy"])
                    for r in rows if r.get("kind") == "eval" and r.get("step")],
        "gap": res["valid"]["bpc_text"] - res["train"]["bpc_text"],
        "unknown": unknown_rates(run / "eval" / f"d{version}" / "answers.jsonl.gz"),
        "facts": {**{s: facts_at(rows, s) for s in AT}, "end": facts_at(rows, None)},
        "shares": [r["decision_share"] for r in rows if "decision_share" in r],
    }


def curve(rows: list[dict]) -> list[tuple[float, float, float]]:
    """(seconds, valid accuracy, probe accuracy) at each check of the main phase,
    the time read from the training row at or before its step."""
    times = sorted((r["step"], r["seconds"]) for r in rows    # the chat phase's rows have no clock
                   if r.get("kind") == "train" and "seconds" in r)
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
    seeds = sorted(p for p in RESULTS.glob("s[0-9]*") if p.is_dir())     # not smoke/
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
            "| arm | Δ 977 checks | seeds up | Δ grounding | Δ belief | Δ logic | Δ para_new | Δ valid | Δ probe | Δ skills | Δ text bpc | time × T0 | at equal steps |",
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
        ratio = (decided[TIMED_BY[arm]]["ratio"] if arm in TIMED_BY
                 else mean(b["seconds"] / a["seconds"] for a, b in pairs))
        holds = bench >= 5 and up >= 2 and dv >= -1 and dp >= -1 and ds >= -2 and len(pairs) == 3
        # where time is no cost, equal time is equal steps: the same reading of valid and probe
        same = mean(min(b["valid"] - a["valid"], b["probe"] - a["probe"]) * 100 for a, b in pairs)
        decided[arm] = {"steps": holds, "ratio": ratio, "pairs": pairs, "same": same}
        cols += [f"{dv:+.2f}", f"{dp:+.2f}", f"{ds:+.1f} ({', '.join(f'{v:+d}' for v in sv)})",
                 f"{db:+.4f}", f"{ratio:.3f}", "holds" if holds else "fails"]
        out.append(f"| {NAMES[arm]} | " + " | ".join(cols) + " |")
    out += ["", "At equal steps (README.md): at least +5 of the 977 on the mean and up in two of three seeds; "
            "valid and probe each no more than a point lower; no more than two skills fewer.", ""]
    # equal time: each arm's checks at T0's wall time, where it took longer
    out += ["## Equal time", "",
            "Where an arm took more than 1.02× T0's wall time, its main phase's valid and probe answers "
            "(corpus layout, the checks every 1,000 steps) are read at T0's wall time on the same seed, "
            "against T0's at its end. It must be no more than 0.5 points below on the mean.", "",
            "| arm | seed | T0 minutes | arm minutes | T0 valid / probe at its end | arm valid / probe at T0's time |",
            "|---|---:|---:|---:|---|---|"]
    for arm in ARMS[1:]:
        lows = []
        for s in seeds:
            a, b = got.get((s.name, "t0")), got.get((s.name, arm))
            if not (a and b and a["curve"] and b["curve"]):
                continue
            end = a["curve"][-1]
            if arm in TIMED_BY and arm in decided:     # the step T0's time buys it
                step = a["by_step"][-1][0] / decided[arm]["ratio"]
                there = at_time(b["by_step"], step) or b["by_step"][-1][1:]
            else:
                there = at_time(b["curve"], end[0]) or b["curve"][-1][1:]
            lows.append(min(there[0] - end[1], there[1] - end[2]) * 100)
            out.append(f"| {NAMES[arm]} | {s.name[1:]} | {a['main_seconds'] / 60:.1f} | {b['main_seconds'] / 60:.1f} | "
                       f"{end[1]:.2%} / {end[2]:.2%} | {there[0]:.2%} / {there[1]:.2%} |")
        if arm in decided:
            r = decided[arm]["ratio"]
            equal = decided[arm]["same"] >= -0.5 if r <= 1.02 else (bool(lows) and mean(lows) >= -0.5)
            decided[arm]["time"] = equal
    out += ["", "| arm | time × T0 | at equal steps | at equal time | proposed |", "|---|---:|---|---|---|"]
    for arm, v in decided.items():
        both = v["steps"] and v.get("time", False)
        out.append(f"| {NAMES[arm]} | {v['ratio']:.3f} | {'holds' if v['steps'] else 'fails'} | "
                   f"{'holds' if v.get('time') else 'fails'}{' (equal steps)' if v['ratio'] <= 1.02 else ''} | "
                   f"{'yes' if both else 'no'} |")
    # what the soft targets and the weight should change besides
    out += ["", "## Memorisation, unknowns, facts over the run, the decision's share", "",
            "| arm | seed | valid − train text bpc | «unknown» to answerable | answered unanswerable | "
            f"facts at {', '.join(f'{x:,}' for x in AT)}, end | decision share, main phase mean |",
            "|---|---:|---:|---:|---:|---|---:|"]
    for (seed, arm), r in sorted(got.items(), key=lambda x: (ARMS.index(x[0][1]), x[0][0])):
        if r is None:
            continue
        f = r["facts"]
        facts = ", ".join("—" if f[k] is None else f"{f[k]:.1%}" for k in (*AT, "end"))
        share = f"{mean(r['shares']):.1%}" if r["shares"] else "—"
        u = r["unknown"]
        out.append(f"| {NAMES[arm]} | {r['seed']} | {r['gap']:+.4f} | {u['unknown_to_answerable']:.2%} | "
                   f"{u['answered_unanswerable']:.2%} | {facts} | {share} |")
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
