"""Pair archived outputs by task and question, never by file position."""

from __future__ import annotations

import json
import re
import subprocess
from functools import cache, lru_cache

import yaml

from explorer import guide, releases

MODES = {"bench": "Bench", "bench_chat": "Chat", "bench_chat_best": "Best chat",
         "samples": "Sample continuations"}


@cache
def archives() -> dict:
    result = {mode: {} for mode in MODES}
    for run in guide.runs():
        root = guide.ROOT / "training/runs" / run["name"]
        if root.parent != guide.ROOT / "training/runs":
            continue
        for mode, files in result.items():
            path = (root / "samples/final.json" if mode == "samples"
                    else root / "eval" / ("d" + run["version"]) / (mode + ".jsonl"))
            if path.is_file():
                files[run["name"]] = path
    return {k: v for k, v in result.items() if v}


@lru_cache(maxsize=24)
def outputs(mode: str, run: str) -> dict:
    path = archives()[mode][run]
    if mode == "samples":
        rows = json.loads(path.read_bytes())["samples"]
        return {(r["lang"], r["type"], r["prompt"]): dict(answer=r["text"], skill=r["type"],
                                                          ended=r["ended"]) for r in rows}
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {(r["lang"], r["id"], r["question"]): r for r in rows}


@lru_cache(maxsize=32)
def prompts(commit: str, lang: str) -> dict:
    """Where available, verify the case text against the run's source tree."""
    if not re.fullmatch(r"[a-f0-9]{40}", commit) or not re.fullmatch("[a-z]+", lang):
        return {}
    try:
        raw = releases.read(commit, f"bench/cases/{lang}.yaml")
    except (OSError, subprocess.SubprocessError):
        return {}
    return {f"{lang}.{c['id']}": c["text"] for c in yaml.safe_load(raw)}


def compare(mode: str, a: str, b: str, lang: str, case: str, skill: str,
            outcome: str, page: int) -> dict:
    files = archives()
    if not files:
        return dict(files={})
    mode = mode or next(iter(files))
    if mode not in files:
        raise ValueError("No outputs for this evaluation")
    choices = list(files[mode])
    a = a or choices[0]
    b = b or next((key for key in choices if key != a), a)
    if a not in choices or b not in choices:
        raise ValueError("Unknown run for this evaluation")
    runs = {r["name"]: r for r in guide.runs()}
    left, right = outputs(mode, a), outputs(mode, b)
    languages = sorted({key[0] for key in left.keys() | right.keys()})
    if lang not in languages:
        raise ValueError("No outputs in this language")
    examples = mode == "samples"
    if outcome not in ("", "different", "flip") or (examples and outcome == "flip"):
        raise ValueError("Unknown answer filter")
    versions = []
    for outputs_for_run in (left, right):
        labels = {row.get("bench_version") for row in outputs_for_run.values()}
        if len(labels) > 1:
            raise ValueError("Mixed benchmark versions in one output file")
        versions.append(next(iter(labels), None))
    comparable = not examples and versions[0] == versions[1]
    if not comparable and outcome == "flip":
        outcome = ""
    texts = [{} if examples or version else prompts(runs[r]["commit"], lang)
             for r, version in zip((a, b), versions)]
    current = {f"{lang}.{c['id']}": c for c in guide.cases(lang)}
    skipped = unmatched = 0
    rows = []
    for key, x in left.items():
        code, name, question = key
        if code != lang or key not in right:
            continue
        y = right[key]
        old, new = (row.get("text", t.get(name)) for row, t in zip((x, y), texts))
        if old is not None and new is not None and old != new:
            skipped += 1
            continue
        task = current.get(name, {})
        verified = old is not None and new is not None
        if not examples and not verified:
            unmatched += 1
        rows.append(dict(name=name, question=question, x=x, y=y, skill=x["skill"],
                         prompt=old or new or task.get("text"), verified=verified,
                         current=task.get("id") if comparable and versions[0] == guide.benchmark.VERSION else None,
                         different=x["answer"] != y["answer"],
                         flip=comparable and x.get("passed") != y.get("passed")))
    skills = sorted({r["skill"] for r in rows})
    tasks = sorted({r["name"] for r in rows})
    selected = [r for r in rows if (not case or r["name"] == case)
                and (not skill or r["skill"] == skill) and (not outcome or r.get(outcome))]
    pages = max(1, -(-len(selected) // 15))
    page = min(max(1, page), pages)
    return dict(versions=versions, comparable=comparable, files=files, modes=MODES, mode=mode, a=a, b=b, runs=runs, choices=choices,
                lang=lang, languages=languages, case=case, tasks=tasks, skill=skill, skills=skills,
                outcome=outcome, examples=examples, skipped=skipped, unverified=unmatched,
                shared=len(rows), total=len(selected), pages=pages, page=page,
                different=sum(r["different"] for r in selected),
                passed=[sum(bool(r[side].get("passed")) for r in selected) for side in ("x", "y")],
                rows=selected[(page - 1) * 15:page * 15])
