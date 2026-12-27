"""Choose a passage by meaning, or retrieve it verbatim.

Specific questions contrast two examples of each role with the other
roles in its family. The inverse of words.fit uses the same situations
as words.fit in training. Validation has independently written passages
which never occur in practice, even as distractors.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from pathlib import Path

from nsm.core import words, yamlio
from nsm.core.realize import Language


@dataclass(frozen=True)
class Case:
    role: str
    variant: int


@dataclass(frozen=True)
class Record:
    cases: tuple[Case, ...]
    ask: str
    uses: tuple[str, ...] = ()
    mentions: tuple[str, ...] = ()
    source: str = "scenes"
    copy: bool = False

    @property
    def held(self) -> bool:
        return self.source == "unseen"

    @property
    def match(self) -> bool:
        return self.source != "scenes"

    @property
    def frame(self) -> int:
        """Which wording asks for a passage. The third names an example."""
        return random.Random(self.draw).randrange(3)

    @property
    def tags(self) -> frozenset[str]:
        return frozenset({"book:validation" if self.held else "book:practice"})

    @property
    def draw(self) -> str:
        keys = ",".join(f"{c.role}/{c.variant}" for c in self.cases)
        return f"application:{self.source}:{self.ask}:{keys}"


@cache
def families() -> tuple[dict, ...]:
    path = Path(__file__).with_name("facts") / "application.yaml"
    return tuple(yamlio.loads(path.read_text(encoding="utf-8")))


def groups(source: str) -> list[tuple[str, ...]]:
    if source == "clues":
        return list(words.choices())
    if source == "practice":
        return [("case", "action", "object", "life"), ("law", "history", "variable", "eye"),
                ("form", "cause", "possible", "self")]
    if source == "unseen":
        return [tuple(f.get("unseen", f["roles"])) for f in families()]
    return [tuple(f["roles"]) for f in families()]


def matches(source: str) -> list[Record]:
    """Two, three or four options. Balance positions over each block."""
    records = []
    for i, group in enumerate(groups(source)):
        size = min(len(group), 2 + i % 3)
        for j, key in enumerate(group):
            rng = random.Random(f"{source}/{key}")
            others = rng.sample([k for k in group if k != key], size - 1)
            # Position and response format are independent. In particular,
            # a three-way copy prompt must not reveal the correct slot.
            others.insert((j + i) % size, key)
            cases = tuple(Case(k, 0) for k in others)
            records.append(Record(cases, key, source=source, copy=rng.randrange(3) == 0))
    return records


def made() -> list[Record]:
    records = []
    for family in families():
        roles = family["roles"]
        for (i, a), (j, b) in combinations(enumerate(roles), 2):
            for x, y in product(range(2), repeat=2):
                cases = (Case(a, x), Case(b, y))
                ask = a if x == y else b
                if (x + i + j) % 2:
                    cases = cases[::-1]
                terms = family.get("mentions", {})
                mentions = tuple(k for c in cases for k in terms.get(f"{c.role}_{c.variant}", ()))
                copy = random.Random(f"{a}/{x}/{b}/{y}").randrange(3) == 0
                records.append(Record(cases, ask, tuple(family["uses"]), mentions, copy=copy))
    for source in ("clues", "practice", "unseen"):
        records.extend(matches(source))
    return records


def render(lang: Language, r: Record, labels: dict[str, str] | None = None) -> str:
    if r.match:
        labels = labels or words.headwords(lang)
        frames = [lang.words["match"], *lang.words["match_also"]]
        question = frames[r.frame].format(labels[r.ask])
        passages = [lang.words[r.source][c.role] for c in r.cases]
    else:
        question = lang.application[r.ask]["ask"]
        passages = [lang.application[c.role]["scenes"][c.variant] for c in r.cases]
    lines = [f"{letter}. {text}" for letter, text in zip("ABCD", passages)]
    index, = [i for i, case in enumerate(r.cases) if case.role == r.ask]
    if r.copy:
        question += " " + lang.words["copy"]
    answer = passages[index] if r.copy else "ABCD"[index] + "."
    return "\n".join([*lines, f"> {question}", f"< {answer}"])


def records(lang: Language) -> list[tuple[Record, str]]:
    labels = words.headwords(lang)
    return [(r, render(lang, r, labels)) for r in made()]
