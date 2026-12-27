"""The chat models with the skills recipe (#414) against the chat models before it (#411), in the chat template.

    python -m training.skills_over_text.chat_eval <run> ...                  # each run, its final model
    python -m training.skills_over_text.chat_eval <run> ... --weights best   # and its best epoch
    python -m training.bench <run> --chat                                    # the bench in chat, both weights
    python -m training.bench <run> --chat --weights best
    python -m training.skills_over_text.release                              # the tables, as markdown

Every number is of a model asked in the chat template, its answers
assistant turns that must end with `<|end|>`: the final model (after the
chat phase) and the best epoch (the main phase's lowest valid bpc, before
the phase).

- valid and probe: the natural records (every type but `symbolic`),
  pooled over the four languages (`chat_eval`'s `chat_types`); `train.py`'s
  own `results_chat`, every type, for the final model as #411 reported it;
- numbers: the natural answers whose line says a number, and the natural
  records by the numbers they hold, in digits, in words, or none
  (`chat_numbers`); bits per character of the records with no number show
  whether splitting digits cost the rest of the text (characters do not
  depend on the tokenizer);
- skills: `chat_eval`'s 512 held-out records of each of the 94 kinds,
  passing at 90%: of the 79 kinds in digits and the 15 in words, as the
  chat check counted them, and of the 76 and 14 the new stream keeps
  (`[skills] limits` leaves out `mul_large`, `binary_enc`, `div_mod` and
  `div_mod_words`);
- the bench: its 455 cases asked in chat, and how many turns ended;
- the probe's held-out facts (3 + 4, 2 + 6, 6 × 7; `held_facts.py`), asked
  in digits and in words, as the probe asks them and with the problem in
  digits first: the share right.

New runs are found by their config (`qwen3-s-c`, `qwen3-m-c`) with a
`[skills]` stream; S's seeds are shown each and as a mean.
"""

from __future__ import annotations

import json
import math

from training.common import RUNS, read_json
from training.skills_over_text.analyze import PASS, SYMBOLIC, pooled

OLD = {"S": "2026-12-21_qwen3-s-c_d0.17.0_s0", "M": "2026-12-21_qwen3-m-c_d0.17.0_s0"}
CONFIGS = {"qwen3-s-c": "S", "qwen3-m-c": "M"}
LEFT_OUT = {"mul_large", "binary_enc", "div_mod", "div_mod_words"}


def row(run: str) -> dict:
    """What a run's summary holds of its models asked in chat."""
    info = read_json(RUNS / run / "run.json")
    s = read_json(RUNS / run / "eval" / f"d{info['dataset']['version']}" / "summary.json")
    natural = lambda name: name != SYMBOLIC  # noqa: E731
    r = {"run": run, "seed": info["seed"], "steps": info["steps"] + info.get("chat_steps", 0),
         "hours": info.get("seconds", 0) / 3600, "tokenizer": info["tokenizer"]["name"]}
    rc = s.get("results_chat", {})
    if rc:
        r["final_valid_all"], r["final_probe_all"] = rc["valid/mean"]["accuracy"], rc["probe/mean"]["accuracy"]
    ev = [json.loads(line) for line in (RUNS / run / "metrics.jsonl").open(encoding="utf-8") if '"eval"' in line[:30]]
    if ev and ev[-1].get("results_chat"):
        r["best_valid_all"] = ev[-1]["results_chat"]["valid/mean"]["accuracy"]
    for end, w in (("", "final"), ("_best", "best")):
        types, numbers = s.get(f"chat_types{end}"), s.get(f"chat_numbers{end}")
        if types:
            r[f"{w}_valid"] = pooled(types, ("valid",), natural)["acc"]
            r[f"{w}_probe"] = pooled(types, ("probe",), natural)["acc"]
            r[f"{w}_valid_bpc"] = pooled(types, ("valid",), natural)["bpc"]
        if numbers:
            both = ("valid", "probe")
            r[f"{w}_numbers"] = pooled(numbers, both, lambda n: n == "number answers")["acc"]
            for group in ("digits", "words", "none"):
                p = pooled(numbers, both, lambda n, g=group: n == g)
                r[f"{w}_in_{group}"], r[f"{w}_in_{group}_bpc"] = p["acc"], p["bpc"]
        skills = s.get(f"skills_chat{end}")
        if skills:
            acc = skills["accuracy"]
            ok = {k for k, v in acc.items() if v is not None and v >= PASS}
            words = {k for k in acc if k.endswith("_words")}
            r[f"{w}_skills"] = len(ok - words)
            r[f"{w}_words_skills"] = len(ok & words)
            r[f"{w}_skills_kept"] = len((ok - words) - LEFT_OUT)
            r[f"{w}_words_kept"] = len((ok & words) - LEFT_OUT)
            r[f"{w}_accuracy"] = acc
        bench = s.get(f"bench_chat{end}")
        if bench:
            r[f"{w}_bench"], r[f"{w}_ended"] = bench["all"]["passed"], bench.get("ended")
        for notation, by in (s.get(f"held_facts{end}") or {}).items():
            for how, (right, _in_kind, n) in by.items():
                r[f"{w}_held_{notation}_{how}"] = right / n if n else math.nan
    return r


def new_runs() -> dict[str, list[str]]:
    """The finished runs of the new configs, each with its skill stream, by size."""
    found: dict[str, list[str]] = {"S": [], "M": []}
    for path in sorted(RUNS.glob("*/run.json")):
        info = read_json(path)
        size = CONFIGS.get(info.get("config", {}).get("name"))
        if size and info.get("status") == "done" and info.get("dataset", {}).get("skills"):
            found[size].append(path.parent.name)
    return found


def mean(xs: list) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else math.nan


COLUMNS = [("valid_all", "valid, every type", 100, 1), ("valid", "valid", 100, 1), ("probe", "probe", 100, 1), ("numbers", "number answers", 100, 1),
           ("in_digits", "in digits", 100, 1), ("in_words", "in words", 100, 1), ("in_none", "no number", 100, 1),
           ("in_none_bpc", "bpc, no number", 1, 4), ("skills", "skills of 79", 1, 1),
           ("words_skills", "words of 25", 1, 1), ("skills_kept", "of 76 trained", 1, 1),
           ("bench", "bench of 495", 1, 1), ("ended", "turns ended", 1, 0)]


def table(rows: dict[str, list[dict]], weights: str) -> list[str]:
    """One markdown table: a line per model, the mean over its seeds."""
    head = [c[1] for c in COLUMNS]
    md = ["| model | " + " | ".join(head) + " |", "|---|" + "---:|" * len(head)]
    for name, rs in rows.items():
        cells = []
        for key, _, scale, places in COLUMNS:
            v = mean([r.get(f"{weights}_{key}") for r in rs])
            cells.append("" if math.isnan(v) else f"{scale * v:.{places}f}")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    return md


HELD = [(f"held_{n}_{h}", f"{n}, {'as the probe asks' if h == 'plain' else 'digits first'}", 100, 1)
        for n in ("digits", "words") for h in ("plain", "via")]


def held_table(rows: dict[str, list[dict]], weights: str) -> list[str]:
    """The held-out facts, right in %, by the question's notation and how it was asked."""
    md = ["| model | " + " | ".join(c[1] for c in HELD) + " |", "|---|" + "---:|" * len(HELD)]
    for name, rs in rows.items():
        cells = [mean([r.get(f"{weights}_{key}") for r in rs]) for key, _, _, _ in HELD]
        md.append(f"| {name} | " + " | ".join("" if math.isnan(v) else f"{100 * v:.1f}" for v in cells) + " |")
    return md


def control_runs(config: str) -> list[str]:
    """The finished runs of another config on datasets 0.17.0: the old recipe with digits split
    (`qwen3-s-c-e10`, #425) and the 20-minute config (`qwen3-s-c-fast`, #426)."""
    return [p.parent.name for p in sorted(RUNS.glob(f"*_{config}_d0.17.0_s*/run.json"))
            if read_json(p).get("status") == "done"]


def label(name: str, runs: list[str]) -> str:
    return f"{name} ({len(runs)} seed{'s' if len(runs) > 1 else ''})"


def main() -> None:
    new = new_runs()
    rows: dict[str, list[dict]] = {}
    for size in ("S", "M"):
        rows[f"{size}, #411"] = [row(OLD[size])]
        e10 = control_runs(f"qwen3-{size.lower()}-c-e10")
        if e10:
            rows[label(f"{size}, #411 with digits split", e10)] = [row(r) for r in e10]
        if new[size]:
            rows[label(f"{size}, #414", new[size])] = [row(r) for r in new[size]]
        fast = control_runs(f"qwen3-{size.lower()}-c-fast")
        if fast:
            rows[label(f"{size} fast, #426", fast)] = [row(r) for r in fast]
    for weights, when in (("final", "the final model, after the chat phase"), ("best", "the best epoch, before it")):
        print(f"## Asked in chat: {when}\n")
        print("\n".join(table(rows, weights)))
        print()
        print(f"### The probe's held-out facts: {when}\n")
        print("\n".join(held_table(rows, weights)))
        print()


if __name__ == "__main__":
    main()
