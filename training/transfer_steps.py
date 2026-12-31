"""Diagnose composition on every source story of the depot benchmark."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import re
import tomllib

TASKS = ("rule", "role", "application")
LETTERS = ("A.", "B.")
MODES = ("exact", "calibrated")
CELLS = tuple(product(range(2), repeat=2))
GROUPS = {
    "items": [(key,) for key in CELLS],
    "law_pairs": [((0, event), (1, event)) for event in range(2)],
    "event_pairs": [((law, 0), (law, 1)) for law in range(2)],
    "quartets": [CELLS],
}


class InvalidSuite(ValueError):
    """Malformed diagnostics must not discard an already scored benchmark."""


def cases(items, answers):
    """Keep the original complete story for all three independent questions."""
    texts = tomllib.loads(Path(__file__).with_name("transfer_cases.toml").read_text(encoding="utf-8"))
    for r in items:
        if r["condition"] != "source":
            continue
        t = texts[r["lang"]]
        question = " " + t["ask"]
        if not r["prompt"].endswith(question):
            raise InvalidSuite("unexpected application question")
        story = r["prompt"].removesuffix(question)
        # All six rules give the site, cutoff, bin, cutoff and other bin.
        # Recover the printed weight without changing the historical item schema or hash.
        numbers = re.findall(r"\d+", story.partition("\n")[0])
        if len(numbers) != 5 or numbers[1] != numbers[3] or numbers[0] != str(r["site"]):
            raise InvalidSuite("unexpected depot rule")
        cut = numbers[1]
        flip = ((r["site"] - 100) // 2) % 2
        role = t["role"].format(cut=cut, lighter=LETTERS[flip][0], heavier=LETTERS[1-flip][0])
        common = {k: r[k] for k in ("site", "lang", "law", "event")}
        yield dict(**common, task="rule", prompt=story+" "+t["rule"].format(cut=cut), answer=answers[r["law"]])
        yield dict(**common, task="role", prompt=story+" "+role, answer=LETTERS[r["event"] ^ flip])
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
            raise InvalidSuite("duplicate composition item")
        grid[key] = row
    sites = sorted({site for site, _ in grouped})
    langs = sorted({lang for _, lang in grouped})
    if not sites or len(grouped) != len(sites)*len(langs):
        raise InvalidSuite("incomplete composition translation set")
    expected = set(product(CELLS, TASKS))
    if any(grid.keys() != expected for grid in grouped.values()):
        raise InvalidSuite("incomplete composition grid")
    result = dict(sites=sites, translations=langs, rows=len(rows))
    for mode in MODES:
        by_lang = {lang: scores((grouped[site, lang] for site in sites), mode) for lang in langs}
        result[mode] = dict(all=scores(grouped.values(), mode), by_lang=by_lang)
    return result
