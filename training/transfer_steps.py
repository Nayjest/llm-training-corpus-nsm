"""Diagnose composition on a fixed subset of the depot benchmark."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import tomllib

TASKS = ("rule", "role", "application")
MODES = ("exact", "calibrated")
CELLS = tuple(product(range(2), repeat=2))
GROUPS = {
    "items": [(key,) for key in CELLS],
    "law_pairs": [((0, event), (1, event)) for event in range(2)],
    "event_pairs": [((law, 0), (law, 1)) for law in range(2)],
    "quartets": [CELLS],
}


def cases(items, answers):
    """Keep the original complete story for all three independent questions."""
    texts = tomllib.loads(Path(__file__).with_name("transfer_cases.toml").read_text(encoding="utf-8"))
    for r in items:
        # Four sites in every sixteen preserve the two rule word orders and
        # two response mappings in both the full and four-site smoke runs.
        index = r["site"] - 100
        if r["condition"] != "source" or index % 16 >= 4:
            continue
        t = texts[r["lang"]]
        question = " " + t["ask"]
        if not r["prompt"].endswith(question):
            raise ValueError("unexpected application question")
        story = r["prompt"].removesuffix(question)
        flip = (index // 2) % 2
        role = t["role"].format(lighter=1+flip, heavier=2-flip)
        common = {k: r[k] for k in ("site", "lang", "law", "event")}
        yield dict(**common, task="rule", prompt=story+" "+t["rule"], answer=answers[r["law"]])
        yield dict(**common, task="role", prompt=story+" "+role, answer=answers[r["event"] ^ flip])
        yield dict(**common, task="application", prompt=r["prompt"], answer=r["answer"])


def calibrated(logp, reference, lengths, answers):
    """Subtract the empty-user score from each mean log probability, including the stop."""
    a, b = [(value-prior)/n for value, prior, n in zip(logp, reference, lengths, strict=True)]
    return None if a == b else answers[int(b > a)]


def scores(grids, mode):
    """A unit qualifies only if every rule and role answer in that unit passed."""
    parts = {name: dict(total=0, rule=0, role=0, application=0, both=0, joint=0) for name in GROUPS}
    for grid in grids:
        correct = {(cell, task): row[mode] == row["answer"] for (cell, task), row in grid.items()}
        for name, units in GROUPS.items():
            counts = parts[name]
            for unit in units:
                passed = {task: all(correct[cell, task] for cell in unit) for task in TASKS}
                counts["total"] += 1
                for task in TASKS:
                    counts[task] += passed[task]
                counts["both"] += passed["rule"] and passed["role"]
                counts["joint"] += all(passed.values())
    for counts in parts.values():
        counts["application_given_both"] = counts["joint"]/counts["both"] if counts["both"] else None
    return parts


def report(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grid = grouped[row["site"], row["lang"]]
        key = (row["law"], row["event"]), row["task"]
        if key in grid:
            raise ValueError("duplicate composition item")
        grid[key] = row
    sites = sorted({site for site, _ in grouped})
    langs = sorted({lang for _, lang in grouped})
    if not sites or len(grouped) != len(sites)*len(langs):
        raise ValueError("incomplete composition translation set")
    expected = set(product(CELLS, TASKS))
    if any(grid.keys() != expected for grid in grouped.values()):
        raise ValueError("incomplete composition grid")
    result = dict(sites=sites, translations=langs, rows=len(rows))
    for mode in MODES:
        by_lang = {lang: scores((grouped[site, lang] for site in sites), mode) for lang in langs}
        result[mode] = dict(all=scores(grouped.values(), mode), by_lang=by_lang)
    return result
