"""Equivalent readings of strict two-way choices. Keep one wording per family."""
from dataclasses import replace

VERSION = 2
RULES = ("first_wins", "first_loses", "last_wins", "last_loses")
OPPOSITE = {"left": "right", "right": "left", "first_out": "last_out",
            "last_out": "first_out", "earliest": "last_light"}
COMPARISONS = ("space", "visit", "circuit")


def reading(domain, index, version):
    if version not in (1, VERSION):
        raise ValueError(f"unknown contrast wording version {version}")
    if version == 1:
        return None
    if domain == "dependency":
        # Cross all four event forms with each position and each predicate.
        block = index // 4
        if block % 2:
            return RULES[(block // 2) % len(RULES)]
    if domain in COMPARISONS and index % 2:
        return "not"
    return None


def controls(batch):
    """Extra probe axes, kept out of the historical pair sampler."""
    if batch.family.split != "probe":
        return
    domain = batch.family.key[0]
    if domain == "dependency":
        from .dependency import rule_controls
        yield from rule_controls(batch)
        return
    if domain not in COMPARISONS:
        return
    from . import Pair
    from .read import validate
    singles = {c.queries[0].kind: c for c in batch.cases
               if len(c.turns) == 1 and c.member == batch.cases[0].member}
    exclusions = {}
    for kind, other in OPPOSITE.items():
        if kind not in singles:
            continue
        original = singles[kind]
        question = batch.surface.say("exclude_" + other)
        right = replace(original, turns=((question, original.turns[0][1]),))
        validate(original.code, right.messages)
        yield Pair("exclude", original, right)
        if other in exclusions:
            yield Pair("exclude", exclusions[other], right)
        exclusions[kind] = right
