"""The curve of abilities against training time and size: one table, a line per run.

    python -m training.skills_over_text.curve

Each run asked in the chat template, as `release.py` reads it (`chat_eval`,
`bench --chat`, `held_facts.py`, final weights): its wall time and parameters,
valid and probe (every record type, `train.py`'s own `results_chat`), the bench,
the skills that pass of the kinds `chat_eval` asks, the probe's facts asked as the
probe asks them and with the digits first, and the bits per character of the
natural records' text in the template before the chat phase (the best epoch) and
after it. The fast configs (#426) on datasets 0.19.0 in six languages are the
curve; the long runs of #433 on datasets 0.17.0 in four languages are its far
point, compared only roughly: their valid and probe are another release's.
"""

from __future__ import annotations

import math

from training.common import RUNS, read_json

POINTS = [
    ("S, 20 min", "qwen3-s-c-fast", "0.19.0"),
    ("S, 1 h", "qwen3-s-c-fast-x3", "0.19.0"),
    ("M, S's 20-min data", "qwen3-m-c-fast", "0.19.0"),
    ("S, long recipe (#433)", "qwen3-s-c", "0.17.0"),
    ("M, long recipe (#433)", "qwen3-m-c", "0.17.0"),
]


def text_bpc(results: dict) -> float:
    """Bits per character of valid's text (not its answers), in the record format."""
    return results.get("valid/mean", {}).get("bpc_text", math.nan)


def last_check(run: str) -> dict:
    """The run's last evaluation of the main phase, before the chat phase: its results."""
    import json
    rows = [json.loads(line) for line in (RUNS / run / "metrics.jsonl").open(encoding="utf-8")
            if line.startswith('{"kind": "eval"')]
    return rows[-1] if rows else {}


def one(run: str) -> dict:
    info = read_json(RUNS / run / "run.json")
    s = read_json(RUNS / run / "eval" / f"d{info['dataset']['version']}" / "summary.json")
    rc, sk, held = s.get("results_chat", {}), s.get("skills_chat", {}), s.get("held_facts", {})
    share = lambda n, h: (lambda v: v[0] / v[2] if v and v[2] else math.nan)(held.get(n, {}).get(h))  # noqa: E731
    return {"minutes": info["seconds"] / 60, "params": info["parameters"]["total"] / 1e6,
            "steps": info["steps"] + info.get("chat_steps", 0),
            "valid": rc.get("valid/mean", {}).get("accuracy", math.nan),
            "probe": rc.get("probe/mean", {}).get("accuracy", math.nan),
            "bench": s.get("bench_chat", {}).get("all", {}).get("passed", math.nan),
            "skills": sk.get("passed", math.nan), "kinds": sk.get("total", math.nan),
            "digits": share("digits", "plain"), "digits_via": share("digits", "via"),
            "words": share("words", "plain"), "words_via": share("words", "via"),
            "bpc_before": text_bpc(last_check(run)), "bpc_after": text_bpc(s.get("results", {}))}


def runs_of(config: str, version: str) -> list[str]:
    return [p.parent.name for p in sorted(RUNS.glob(f"*_{config}_d{version}_s*/run.json"))
            if read_json(p).get("status") == "done" and read_json(p).get("dataset", {}).get("skills")]


def mean(xs) -> float:
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else math.nan


def main() -> None:
    head = ("| point | data | seeds | minutes | params | steps | valid / probe | bench of 495 | skills | "
            "facts in digits: asked / digits first | in words: asked / digits first | text bpc before / after the chat phase |")
    print(head)
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, config, version in POINTS:
        found = [one(r) for r in runs_of(config, version)]
        if not found:
            continue
        m = {k: mean([f[k] for f in found]) for k in found[0]}
        print(f"| {name} | {version} | {len(found)} | {m['minutes']:.0f} | {m['params']:.1f}M | {m['steps']:,.0f} | "
              f"{100 * m['valid']:.1f}% / {100 * m['probe']:.1f}% | {m['bench']:.0f} | {m['skills']:.0f} of {m['kinds']:.0f} | "
              f"{100 * m['digits']:.0f}% / {100 * m['digits_via']:.0f}% | {100 * m['words']:.0f}% / {100 * m['words_via']:.0f}% | "
              f"{m['bpc_before']:.3f} / {m['bpc_after']:.3f} |")


if __name__ == "__main__":
    main()
