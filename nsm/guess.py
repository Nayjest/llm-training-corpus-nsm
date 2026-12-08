"""Question patterns a reader could answer without the text.

    python -m nsm.guess                   # every language of datasets/
    python -m nsm.guess --lang uk --all   # and every fixed pattern, of each kind

A pattern is a question line of a story or a talk with its people,
things, colours and numbers masked: «Чи правда, що P хоче пити?». A
person in the answer becomes the order in which the text first names
them: P1, P2… A guesser that knows only the pattern gives its most
common answer; the share it gets right is the question-only baseline.

A pattern is fixed when it has `LEAST` records or more and one answer in
`SHARE` of them. Fails on a fixed pattern of a kind the generator draws
the answer for, so that each lands near half and half:

- a yes-no question about the story — polarity and target are drawn;
  not a rule or a season asked as a rule: «Чи правда, що взимку тепло?»
  is «ні» by the world, not by the text;
- «who had it at first», «who said hello first» — an answer the order
  of names would give, where the text names two people or more.

Who did what, why and when the scenario fixes: «Хто сховав м'яч?» is
the hider, named first. Those are counted, and listed with `--all`.
Reads `datasets/<lang>/records.yaml`, the train split: run after
`python -m nsm.release`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from nsm.core import forms, yamlio
from nsm.core.realize import NOT_CASES, SLOT, Language
from nsm.core.story import LAWS, Library, Prop

REPO = Path(__file__).resolve().parent.parent
LEAST = 50          # records a pattern needs before it counts as fixed
SHARE = 0.9         # the share of one answer that makes it fixed
DRAWN = ("yesno", "first")    # kinds whose answer is drawn: a fixed one fails
TOKEN = re.compile(r"(\w+(?:['’]\w+)*)")


@dataclass(frozen=True)
class Masks:
    """What a pattern hides, as the language spells it."""

    people: dict[str, str]          # a form, lower case → the person's name
    things: frozenset[str]
    colours: frozenset[str]
    laws: frozenset[str]            # a rule asked as a rule, word for word, either way
    yesno: frozenset[str]           # the answers of a yes-no question: «Так.», «Ні.»
    first: tuple[re.Pattern, ...]   # «who had it at first», «who said hello first»
    frames: tuple[str, ...] = ()    # what follows a question asked before the text

    @classmethod
    def of(cls, lang: Language) -> Masks:
        people: dict[str, str] = {}
        for person in [*lang.names, *lang.held_names,
                       *(p for group in lang.roles.values() for p in group)]:
            for key, form in person.items():
                if key != "gender" and isinstance(form, str):
                    people[form.lower()] = people[form.split()[-1].lower()] = person["name"]
        things = {form.lower() for word in lang.objects.values() for key, form in word.items()
                  if key not in NOT_CASES and isinstance(form, str) and " " not in form}
        colours = {(word["stem"] + ending).lower() for word in lang.properties.values()
                   for table in lang.declension.get(word["type"], {}).values()
                   for ending in table.values()}
        laws = {text for pair in LAWS.values() for law in pair if law in lang.templates
                for text in lang.yesno_forms(Prop(law, {}, tense="pres"))}
        return cls(people, frozenset(things), frozenset(colours), frozenset(laws),
                   frozenset((lang.answers["yes"], lang.answers["no"])),
                   tuple(_matching(lang.questions[k]) for k in ("first", "greeted")),
                   tuple(forms.listed(lang.forms.get("asked_first", ()))))

    def mask(self, line: str, order: dict[str, int]) -> str:
        out = []
        for token in TOKEN.split(line):
            low = token.lower()
            if low in self.people:
                n = order.get(self.people[low])
                out.append(f"P{n}" if n else "P")
            elif low in self.things:
                out.append("X")
            elif low in self.colours:
                out.append("C")
            elif token.isdigit():
                out.append("N")
            else:
                out.append(token)
        return "".join(out)

    def kind(self, question: str, named: int, answer: str) -> str:
        """By the question's frame and answer: `law`, `yesno` (answered
        yes or no, framed or not), `first` (`one` where the text names
        only one person) or `other`."""
        if question in self.laws:
            return "law"
        if answer in self.yesno:
            return "yesno"
        if any(p.match(question) for p in self.first):
            return "first" if named > 1 else "one"
        return "other"


def _matching(template: str) -> re.Pattern:
    """A question frame as a pattern: its slots match anything."""
    parts, at = [], 0
    for slot in SLOT.finditer(template):
        parts += [re.escape(template[at:slot.start()]), ".+"]
        at = slot.end()
    return re.compile("".join(parts) + re.escape(template[at:]) + "$")


def patterns(records: list[dict], masks: Masks, kinds: set[str]) -> dict[tuple, Counter]:
    """(kind, pattern) → its answers, masked; train stories and talks."""
    found: dict[tuple, Counter] = defaultdict(Counter)
    for record in records:
        if record["split"] != "train" or (record["type"] not in kinds and record["type"] != "talk"):
            continue
        order: dict[str, int] = {}
        for token in TOKEN.findall(" ".join(forms.body(record["text"]))):
            name = masks.people.get(token.lower())
            if name and name not in order:
                order[name] = len(order) + 1
        talk = "talk: " if record["type"] == "talk" else ""
        for question, answer in forms.pairs(record["text"]):
            # a question asked before the text, without the frame after it
            question = next((question[:-len(f)].rstrip() for f in masks.frames
                             if question.endswith(" " + f)), question)
            kind = masks.kind(question, len(order), answer)
            said = masks.mask(answer, order)
            if kind in ("first", "one"):        # «У P1.» and «В P1.» are one answer
                said = " ".join(re.findall(r"P\d+", said)) or said
            found[(kind, talk + masks.mask(question, {}))][said] += 1
    return found


def fixed(found: dict[tuple, Counter], least: int = LEAST,
          share: float = SHARE) -> list[tuple[tuple, Counter]]:
    return sorted(((key, answers) for key, answers in found.items()
                   if (n := sum(answers.values())) >= least
                   and answers.most_common(1)[0][1] >= share * n),
                  key=lambda pair: -sum(pair[1].values()))


def report(code: str, records: list[dict], show_all: bool = False) -> tuple[list[str], int]:
    """The lines to print for a language, and how many fixed patterns fail."""
    lang = Language.load(code)
    found = patterns(records, Masks.of(lang), set(Library.load().scenarios))
    total = Counter()
    right = Counter()
    for (kind, _), answers in found.items():
        total[kind] += sum(answers.values())
        right[kind] += answers.most_common(1)[0][1]
    stuck = fixed(found)
    failing = [(key, answers) for key, answers in stuck if key[0] in DRAWN]
    every = sum(total.values())
    lines = [f"{code}: {every:,} answers, question-only baseline "
             f"{sum(right.values()) / max(every, 1):.1%}; fixed: {len(failing)} drawn, "
             f"{len(stuck) - len(failing)} by the scenario",
             "  by kind: " + ", ".join(f"{kind} {total[kind]:,} at {right[kind] / total[kind]:.0%}"
                                       for kind in sorted(total))]
    for (kind, pattern), answers in (stuck if show_all else failing):
        n = sum(answers.values())
        top, k = answers.most_common(1)[0]
        mark = "FIXED" if kind in DRAWN else "     "
        lines.append(f"  {mark} {kind:5} {n:6,} {k / n:6.1%}  {pattern}  →  {top}")
    return lines, len(failing)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="", help="comma-separated; all by default")
    ap.add_argument("--all", action="store_true",
                    help="list the patterns the scenario fixes as well")
    a = ap.parse_args()
    failed = 0
    for code in a.lang.split(",") if a.lang else Language.available():
        path = REPO / "datasets" / code / "records.yaml"
        lines, n = report(code, yamlio.loads(path.read_text(encoding="utf-8")), a.all)
        print("\n".join(lines), flush=True)
        failed += n
    if failed:
        raise SystemExit(f"{failed} question patterns with a drawn answer are fixed "
                         f"(≥{LEAST} records, one answer ≥{SHARE:.0%})")


if __name__ == "__main__":
    main()
