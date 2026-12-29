"""Which operations make sense, independent of which records are sampled."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b

from nsm.core import geography
from .inventory import Fact

# Relation -> two questions. Reversing a multivalued edge always asks for
# an example, never for the only possible answer.
FRAMES = {
    "meaning": ("meaning", "recognize"), "example": ("example", "gap"), "scene": ("scene", "apply"),
    "is": ("is", "kind"), "part": ("part", "whole"), "for": ("for", "tool_of"),
    "opposite": ("opposite", "opposite"), "not": ("opposite", "opposite"),
    "same": ("synonym", "synonym"), "synonym": ("synonym", "synonym"),
    "trait": ("trait", "with_trait"), "color": ("possible_color", "color_of"),
    "from": ("from", "from_rev"), "how": ("how", "how_rev"), "like": ("like", "like"),
    "manner": ("manner", "manner_rev"), "very": ("very", "very_rev"),
    "make": ("make", "make_rev"), "become": ("make", "make_rev"),
    "act": ("activity", "activity_rev"), "event": ("activity", "activity_rev"),
    "quality": ("quality", "quality_rev"), "lives": ("lives", "lives_rev"),
    "does": ("does", "does_rev"), "has": ("has", "has_rev"), "in": ("in", "in_rev"),
    "of": ("of", "of_rev"), "where": ("does", "tool_of"),
    "purpose": ("for", "tool_of"), "step": ("step", "step_rev"), "tool": ("tool_of", "for"),
    "requires": ("requires", "requires_rev"), "when": ("when", "when_rev"),
    "job": ("job", "job_rev"), "capital": ("capital", "capital_rev"),
    "continent": ("continent", "continent_rev"), "flows": ("flows", "flows_rev"),
    "into": ("into", "into_rev"), "speaks": ("speaks", "speaks_rev"),
    "count": ("count", "count_rev"), "corners": ("corners", "corners_rev"),
    "next": ("next", "previous"), "season": ("season", "season_rev"),
    "year_of": ("year_of", "year_rev"), "science_is": ("science_is", "science_rev"),
    "science_made_of": ("from", "from_rev"), "science_does": ("behavior", "behavior_rev"),
    "science_not_does": ("cannot", "cannot_rev"),
}
OPS = {
    "meaning": ("define", "recognize"), "example": ("example", "apply"),
    "scene": ("example", "apply"), "is": ("class", "select"),
    "part": ("whole", "part"), "for": ("function", "reverse"),
    "purpose": ("function", "reverse"), "tool": ("apply", "function"),
    "same": ("synonym", "synonym_back"), "synonym": ("synonym", "synonym_back"),
    "opposite": ("opposite", "opposite_back"), "not": ("opposite", "opposite_back"),
    "count": ("quantity", "reverse"), "corners": ("quantity", "reverse"),
    "year_of": ("date", "reverse"), "next": ("next", "previous"),
}
CALENDAR = ("days", "months", "seasons")
CONTRAST = {"good": "bad", "big": "small", "much": "little", "above": "below", "near": "far",
            "before": "after", "long_time": "short_time", "want": "unwant", "live": "die",
            "i": "you", "one": "two", "some": "all", "where": "when", "see": "hear",
            "think": "know", "maybe": "true"}
COMPARE = {*geography.AXES, "long", "heavy", "earlier_event"}


def stable(*keys):
    return int.from_bytes(blake2b(repr(keys).encode(), digest_size=8).digest(), "big")


@dataclass(frozen=True, slots=True)
class Query:
    op: str
    prompt: str
    facts: tuple[Fact, ...]
    mode: str = "forward"
    args: tuple = ()

    @property
    def domain(self):
        return self.facts[0].domain

    @property
    def key(self):
        return self.op, tuple(f.key for f in self.facts), self.args


def applicable(f, db):
    r = f.relation
    if r in COMPARE:
        return ("compare", "verify") if r in geography.AXES else ("compare",)
    if r == "member":
        if f.source == "pos":
            return ("list", "part_of_speech")
        return ("list", "ordered") if f.value in CALENDAR else ("list",)
    if r == "usage":
        return ("example", "context")
    if r in ("size", "estimate"):
        return ("quantity",)
    if r == "evaluate":
        return ("apply", "example")
    if r not in FRAMES:
        raise ValueError(f"unclassified relation {r}")
    ops = OPS.get(r, ("infer" if f.source in ("chain", "geo_chain") else "property", "reverse"))
    if f.source == "chain":
        ops += ("infer",)
    if r == "count":
        ops += ("multiply", "compare")
    if r in ("count", "next", "year_of", "capital", "corners", "season", "science_is") or (
            r == "is" and f.value in exclusions()):
        ops += ("verify",)
    if r == "example" and (f.subject[6:] in CONTRAST or f.subject[6:] in CONTRAST.values()):
        ops += ("contrast",)
    if r == "is" and f.value in exclusions():
        ops += ("unknown",)
    if r == "meaning" and f.value.endswith(":0") and db.dependencies.get(f.value):
        ops += ("complete",)
    if len(db.filters.get((r, f.value), ())) > 1:
        ops += ("filtered_list",)
    return ops


def exclusions():
    from nsm.core.infer import domain
    return domain("access")["disjoint"]
