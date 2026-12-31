"""Read-only views of the repository beyond the generated corpus."""

from __future__ import annotations

import json
from collections import Counter
from functools import cache
from pathlib import Path

from bench import run as benchmark
from explorer.reference import doc_url
from nsm.__main__ import UK_ONLY
from nsm.core import kinds

ROOT = Path(__file__).resolve().parents[1]
FEATURED = ("pretend", "conversation", "translate", "symbolic", "application",
            "words", "episode", "meaning", "calendar", "spelling")
SECTIONS = {
    "dictionary-records-ukrainian": ("newword", "define", "defrule", "compare", "name"),
    "chat-kinds-unknown-follow-ups-forms-hello": ("unknown", "followup", "form", "hello"),
    "questions-with-no-text": ("known",), "what-it-knows-of-a-thing": ("about",),
    "translation": ("translate",), "definitions": ("meaning",), "explanations": ("explain",),
    "proper-names": ("propername",), "predictions": ("predict",), "instructions": ("instruct",),
}


def record_types(languages: dict, scenarios: dict) -> list[str]:
    """Include new generator types before release and older types still in the data."""
    released = {k for info in languages.values() for k in info["types"]}
    return sorted(set(kinds.RECORDS) | UK_ONLY | (released - scenarios.keys()))


@cache
def type_doc(kind: str) -> str:
    if kind == "symbolic":
        return doc_url("docs/symbolic.md")
    for section, members in SECTIONS.items():
        if kind in members:
            break
    else:
        section = kind + "s" if kind in ("shape", "relation", "sequence", "mind", "episode",
                                         "figure", "game", "program", "application", "talk",
                                         "conversation") else kind
    return doc_url("docs/records.md#" + section)


@cache
def case_languages() -> list[str]:
    return sorted(p.stem for p in (ROOT / "bench/cases").glob("*.yaml"))


@cache
def cases(lang: str) -> list[dict]:
    return benchmark.load_cases(lang) if lang in case_languages() else []


@cache
def inventory() -> dict:
    rows = [case for code in case_languages() for case in cases(code)]
    prompts = [prompt for case in rows for _, prompt, _, _ in benchmark.checks(case)]
    return dict(version=benchmark.VERSION, cases=len(rows), checks=len(prompts),
                unique=len(set(prompts)), skills=len({r["skill"] for r in rows}))


def benchmarks(lang: str, skill: str, kind: str) -> dict:
    related = [r for r in cases(lang) if not kind or kind in r.get("related", [])]
    rows = [r for r in related if not skill or r["skill"] == skill]
    return dict(available=case_languages(), counts=Counter(r["skill"] for r in related),
                inventory=inventory(), rows=rows, checks=sum(len(benchmark.checks(r)) for r in rows))


@cache
def runs() -> list[dict]:
    result = []
    for path in sorted((ROOT / "training/runs").glob("*/run.json"), reverse=True):
        if path.parent.name.startswith("_"):
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("status") != "done" or run.get("smoke") or not run.get("result"):
            continue
        result.append(dict(name=run["id"], model=run["config"]["name"], seed=run["seed"],
                           commit=run.get("git", {}).get("commit", ""),
                           version=run["dataset"]["version"], parameters=run["parameters"]["total"],
                           steps=run["steps"], scores=run["result"], config=run["config"]))
    return result


def training(version: str, model: str) -> dict:
    versions = sorted({r["version"] for r in runs()},
                      key=lambda v: tuple(map(int, v.split("."))), reverse=True)
    return dict(versions=versions, models=sorted({r["model"] for r in runs()}),
                rows=[r for r in runs() if (not version or version == r["version"])
                      and (not model or model == r["model"])])
