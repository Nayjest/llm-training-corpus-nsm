"""Question patterns a reader could answer without the text.

    python -m nsm.guess                   # every language of datasets/
    python -m nsm.guess --lang uk --all   # and every fixed pattern, of each kind

A pattern is a question line of a story or a talk with its people,
things, colours and numbers masked: «Чи правда, що P хоче пити?». A
person in the answer becomes the order in which the text first names
them: P1, P2… A guesser that knows only the pattern gives its most
common answer; the share it gets right is the question-only baseline.

An answer masks only what its question names: «Why did the cat meow? —
Because the X was hungry» pools with the dog's bark, while «Which cup
does Anna have? — The red one» keeps its colour, so a guesser right on
«The C one» every time is right only as often as the commonest colour.
A thing, colour or number the scenario always gives the answer stays
guessed: «Де м'яч? — Під ліжком» in every record.

A pattern is fixed when it has `LEAST` records or more and one answer in
`SHARE` of them. Fails on a fixed pattern of a kind the generator draws
the answer for, so that each lands near half and half:

- a yes-no question about the story — polarity and target are drawn;
- «who had it at first», «who said hello first» — an answer the order
  of names would give, where the text names two people or more.

Who did what, why and when the scenario fixes: «Хто сховав м'яч?» is
the hider, named first. Those are counted, and listed with `--all`.

A «when» of an action whose time of day people know (`known` in its
pack: one wakes in the morning, finds a Christmas present the next
morning) is the kind `known`: a reader who knows the world answers it
without the text, and should. Its answers are counted apart, outside
the baseline and the packs' shares. Its patterns are found by telling
`KNOWN_SCENES` scenes of every scenario with such an action.

The structured records (docs/proposals/formats.md §5) are read back by
their checker and held to three rules of their own, each over `LEAST`
answers or more: a yes-no — of a cell, or whether data is valid — is yes
in `YES` of them, no fewer and no more; the rows a filter finds hold the
table's first row no more than `FIRST_OVER` more often than chance would
put it there; a cell looked up in a column is not one value in more than
`SAME_CELL` of that column's lookups.

A pack holds no more than `FIXED` of its answers in patterns the
scenario fixes, or its own line in `FIXED_HELD` for the packs above it
when the cap came: past it, a pack teaches its scenarios' usual answers
more than reading.

A pack is measured as a whole: the share of its answers the guesser of
the whole corpus gets right, a talk being a pack of its own. Fails on a
pack above `CEILING`, or above its own line in `HELD` for the packs
that were above it when the ceiling came.

Reads `datasets/<lang>/records.yaml`, the train split: run after
`python -m nsm.release`.

    python -m nsm.guess --bench           # the bench's question-only score

With `--bench`, the same guesser answers the bench's questions
(bench/cases/<lang>.yaml) from the question alone, graded as a model's
reply is (bench/run.py): its pattern's most common answer, with P1, P2…
the people the case's text names in that order and X the thing its
question names. A question whose pattern train never asks is not
answered. A model's score on a skill is worth what it is above the
guesser's: «Who hid the ball? — P1» passes where the hider is named
first, and a model that only learned that passes too.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from nsm.core import forms, names, yamlio
from nsm.core.realize import NOT_CASES, SLOT, Language, casual
from nsm.core.story import Ask, Library, generate, seeded

REPO = Path(__file__).resolve().parent.parent
LEAST = 50          # records a pattern needs before it counts as fixed
SHARE = 0.9         # the share of one answer that makes it fixed
DRAWN = ("yesno", "first")    # kinds whose answer is drawn: a fixed one fails
CEILING = 0.9       # a pack's question-only baseline, at most
# packs above it, each held at its highest share in any language, rounded
# up: their scenarios fix who did what and why («Хто поставив чайник на
# плиту?» is the child, named first). Lower a line as the pack's
# scenarios get branches that change the answers (retrospective 2 E5):
# choice and day came under the ceiling so. `life` is two scenes with no
# branch, a seed that grows and a grandparent who dies. `holidays` came
# under it too, then back to 90.5% in en with its records the same: the
# guesser is fitted on the whole corpus, and the packs that G changed
# moved it
HELD = {"matter": 1.0, "life": 1.0, "physics": 1.0, "motion": 0.99, "work": 0.91,
        "holidays": 0.91}
KNOWN_SCENES = 40   # scenes told of a scenario to find its `known` patterns
FIXED = 0.2         # a pack's answers in patterns its scenarios fix, at most
# measured on 0.35.0, en the highest: `matter` asks why ice froze, melted,
# broke with one cause each; lower its line as the causes of #573 come in
FIXED_HELD = {"matter": 0.31}
TOKEN = re.compile(r"(\w+(?:['’]\w+)*)")
YES = (0.4, 0.6)    # the share of yes among the structured records' yes-no answers
FIRST_OVER = 0.1    # a filter's rows: the first row in them no more often than chance and this
SAME_CELL = 0.5     # a column's looked-up cells: one value in no more of them than this


@dataclass(frozen=True)
class Masks:
    """What a pattern hides, as the language spells it."""

    people: dict[str, str]          # a form, lower case → the person's name
    things: dict[str, str]          # a form, lower case → its word
    colours: dict[str, str]
    yesno: frozenset[str]           # the answers of a yes-no question: «Так.», «Ні.»
    first: tuple[re.Pattern, ...]   # «who had it at first», «who said hello first»
    frames: tuple[str, ...] = ()    # what follows a question asked before the text
    titles: frozenset[str] = frozenset()    # «пан», «Mrs.»: part of a person's name, no one's own

    @classmethod
    def of(cls, lang: Language) -> Masks:
        people: dict[str, str] = {}
        # a record's people are named from first_names.yaml and
        # surnames.yaml (core/names.py): «Іван Ткаченко», «пані Рак» is
        # one person, its words in a row (`runs`)
        drawn = [*lang.first_names.get("m", ()), *lang.first_names.get("f", ()),
                 *(f[g] for f in lang.surnames for g in ("m", "f"))]
        for person in [*lang.names, *lang.held_names, *drawn,
                       *(p for group in lang.roles.values() for p in group)]:
            for key, form in person.items():
                if key not in ("gender", "rare") and isinstance(form, str):
                    people[form.lower()] = people[form.split()[-1].lower()] = person["name"]
        # Use the same templates and ordered suffix rules as the renderer.
        if lang.naming.get("forms"):
            for person in drawn:
                for form in names.declined(lang, "{first}", {"first": person}).values():
                    if " " not in form:
                        people.setdefault(form.lower(), person["name"])
        things = {form.lower(): name for name, word in lang.objects.items()
                  for key, form in word.items()
                  if key not in NOT_CASES and isinstance(form, str) and " " not in form}
        colours = {(word["stem"] + ending).lower(): name
                   for name, word in lang.properties.items()
                   for table in lang.declension.get(word["type"], {}).values()
                   for ending in table.values()}
        titles = {form.lower().rstrip(".") for group in lang.naming.get("titles", {}).values()
                  for title in group for key, form in title.items() if key in names.CASES}
        # a question typed as people type it (core/typos.py) is the same question
        firsts = [lang.questions[k] for k in ("first", "greeted")]
        frames = forms.listed(lang.forms.get("asked_first", ()))
        return cls(people, things, colours,
                   frozenset((lang.answers["yes"], lang.answers["no"])),
                   tuple(_matching(t) for t in [*firsts, *map(casual, firsts)]),
                   tuple([*frames, *map(casual, frames)]), frozenset(titles))

    def runs(self, line: str) -> list[tuple[str, list[str]]]:
        """The line as its pieces: a person — the words in a row that name
        one, a title among them — as ("P", their people), anything else
        as (its text, [])."""
        out: list[tuple[str, list[str]]] = []
        last = ""                       # the last word, lower case
        for token in TOKEN.split(line):
            low = token.lower()
            if low in self.people or low in self.titles:
                who = [self.people[low]] if low in self.people else []
                glue = " " if last not in self.titles else (" ", ". ")
                if len(out) > 1 and out[-1][0] in glue and out[-2][0] == "P":
                    out.pop()
                    out[-1][1].extend(who)
                else:
                    out.append(("P", who))
            elif token:
                out.append((token, []))
            if TOKEN.fullmatch(token):
                last = low
        return out

    def mask(self, line: str, order: dict[str, int], seen: str | None = None) -> str:
        """The line masked; with `seen`, a question's text, only the
        things, colours and numbers it names."""
        known = None if seen is None else {
            word for t in TOKEN.findall(seen) for word in
            (t, self.things.get(t.lower()), self.colours.get(t.lower())) if word}
        out = []
        for piece, who in self.runs(line):
            if piece == "P":
                n = next((order[w] for w in who if w in order), None)
                out.append(f"P{n}" if n else "P")
                continue
            token, low = piece, piece.lower()
            if known is not None and (self.things.get(low) or self.colours.get(low)
                                      or token) not in known:
                out.append(token)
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
        """By the question's frame and answer: `yesno` (answered yes or
        no, framed or not), `first` (`one` where the text names only one
        person) or `other`."""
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


def known(lang: Language, library: Library, masks: Masks) -> frozenset[str]:
    """The patterns of a «when» asked of a `known` action, as `_asked`
    masks them: told from `KNOWN_SCENES` scenes of each scenario that has
    one, typed both as written and as people type (core/typos.py)."""
    actions = {a for a, action in library.actions.items() if action.known}
    out: set[str] = set()
    for name, scenario in library.scenarios.items():
        if (not any(step.get("action") in actions for step in scenario.steps)
                or not lang.supports(scenario, library.actions)):
            continue
        for i in range(KNOWN_SCENES):
            scene = generate(library, seeded("known", name, i), name)
            asked = [q for q in scene.questions]
            lines = lang.render(scene).split("\n")[-2 * len(asked):] if asked else []
            for q, line in zip(asked, lines[::2]):
                if q.kind == Ask.WHEN and q.about.action in actions:
                    question = line.removeprefix("> ")
                    out |= {masks.mask(question, {}), masks.mask(casual(question), {})}
    return frozenset(out)


def patterns(records: list[dict], masks: Masks, kinds: set[str],
             knowledge: frozenset[str] = frozenset()) -> dict[tuple, Counter]:
    """(kind, pattern) → its answers, masked; train stories and talks."""
    found: dict[tuple, Counter] = defaultdict(Counter)
    for _, key, said in _asked(records, masks, kinds, knowledge):
        found[key][said] += 1
    return found


def stuck_shares(records: list[dict], masks: Masks, pack_of: dict[str, str],
                 stuck: set[tuple], knowledge: frozenset[str] = frozenset()) -> dict[str, float]:
    """A pack → the share of its answers in a pattern of `stuck`; a
    `known` answer is not counted."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record, key, _ in _asked(records, masks, set(pack_of), knowledge):
        if key[0] == "known":
            continue
        row = out[pack_of.get(record["type"], "talk")]
        row[0] += 1
        row[1] += key in stuck
    return {pack: k / n for pack, (n, k) in out.items()}


def packs(records: list[dict], masks: Masks, pack_of: dict[str, str],
          found: dict[tuple, Counter],
          knowledge: frozenset[str] = frozenset()) -> dict[str, tuple[int, int]]:
    """A pack → its answers, and how many of them the guesser of the whole
    corpus (`found`) gets right; talks are the pack `talk`. A `known`
    answer is not counted."""
    best = {key: answers.most_common(1)[0][0] for key, answers in found.items()}
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record, key, said in _asked(records, masks, set(pack_of), knowledge):
        if key[0] == "known":
            continue
        row = out[pack_of.get(record["type"], "talk")]
        row[0] += 1
        row[1] += said == best[key]
    return {pack: (n, right) for pack, (n, right) in out.items()}


def _asked(records: list[dict], masks: Masks, kinds: set[str],
           knowledge: frozenset[str] = frozenset()):
    """(record, (kind, pattern), answer) of each question of the train
    stories and talks, masked; a pattern in `knowledge` is of the kind
    `known`."""
    for record in records:
        if record["split"] != "train" or (record["type"] not in kinds and record["type"] != "talk"):
            continue
        order: dict[str, int] = {}
        for piece, who in masks.runs(" ".join(forms.body(record["text"]))):
            if piece == "P" and who:
                n = next((order[w] for w in who if w in order), len(set(order.values())) + 1)
                order.update({w: n for w in who if w not in order})
        talk = "talk: " if record["type"] == "talk" else ""
        for question, answer in forms.pairs(record["text"]):
            # a question asked before the text, without the frame after it
            question = next((question[:-len(f)].rstrip() for f in masks.frames
                             if question.endswith(" " + f)), question)
            kind = masks.kind(question, len(order), answer)
            said = masks.mask(answer, order, question)
            if kind in ("first", "one"):        # «У P1.» and «В P1.» are one answer
                said = " ".join(re.findall(r"P\d+", said)) or said
            pattern = masks.mask(question, {})
            if kind == "other" and not talk and pattern in knowledge:
                kind = "known"
            yield record, (kind, talk + pattern), said


def fixed(found: dict[tuple, Counter], least: int = LEAST,
          share: float = SHARE) -> list[tuple[tuple, Counter]]:
    return sorted(((key, answers) for key, answers in found.items()
                   if (n := sum(answers.values())) >= least
                   and answers.most_common(1)[0][1] >= share * n),
                  key=lambda pair: -sum(pair[1].values()))


def report(code: str, records: list[dict], show_all: bool = False) -> tuple[list[str], int]:
    """The lines to print for a language, and how many fixed patterns and
    packs above their ceiling fail."""
    lang = Language.load(code)
    masks, library = Masks.of(lang), Library.load()
    knowledge = known(lang, library, masks)
    found = patterns(records, masks, set(library.scenarios), knowledge)
    total = Counter()
    right = Counter()
    for (kind, _), answers in found.items():
        total[kind] += sum(answers.values())
        right[kind] += answers.most_common(1)[0][1]
    stuck = [(key, answers) for key, answers in fixed(found) if key[0] != "known"]
    failing = [(key, answers) for key, answers in stuck if key[0] in DRAWN]
    every = sum(n for kind, n in total.items() if kind != "known")
    lines = [f"{code}: {every:,} answers, question-only baseline "
             f"{sum(n for kind, n in right.items() if kind != 'known') / max(every, 1):.1%}; "
             f"fixed: {len(failing)} drawn, {len(stuck) - len(failing)} by the scenario; "
             f"{total['known']:,} more known",
             "  by kind: " + ", ".join(f"{kind} {total[kind]:,} at {right[kind] / total[kind]:.0%}"
                                       for kind in sorted(total))]
    shares = {pack: right / n for pack, (n, right) in
              packs(records, masks, {name: s.pack for name, s in library.scenarios.items()},
                    found, knowledge).items()}
    highest = sorted(shares, key=lambda pack: -shares[pack])
    lines.append("  by pack, the highest: " + ", ".join(f"{pack} {shares[pack]:.0%}"
                                                        for pack in highest[:6]))
    over = [pack for pack in highest if shares[pack] > HELD.get(pack, CEILING)]
    for pack in over:
        lines.append(f"{code}: pack {pack} at {shares[pack]:.1%}, above its ceiling "
                     f"{HELD.get(pack, CEILING):.0%}")
    held = stuck_shares(records, masks, {name: s.pack for name, s in library.scenarios.items()},
                        {key for key, _ in stuck if key[0] not in DRAWN}, knowledge)
    most = sorted(held, key=lambda pack: -held[pack])
    lines.append("  fixed by the scenario, the most: " + ", ".join(
        f"{pack} {held[pack]:.0%}" for pack in most[:6]))
    above = [pack for pack in most if held[pack] > FIXED_HELD.get(pack, FIXED)]
    for pack in above:
        lines.append(f"{code}: pack {pack} has {held[pack]:.1%} of its answers fixed by its "
                     f"scenarios, above {FIXED_HELD.get(pack, FIXED):.0%}")
    over += above
    for (kind, pattern), answers in (stuck if show_all else failing):
        n = sum(answers.values())
        top, k = answers.most_common(1)[0]
        mark = "FIXED" if kind in DRAWN else "     "
        lines.append(f"  {mark} {kind:5} {n:6,} {k / n:6.1%}  {pattern}  →  {top}")
    return lines, len(failing) + len(over)


def structured(code: str, records: list[dict]) -> tuple[list[str], int]:
    """The lines to print of the structured records of train, and how many
    of the three rules fail."""
    from nsm import structured_check, structured_repair
    from nsm.core.structured import repair as structured_mistakes
    from nsm.core.structured.world import FORMATS
    train = [r["text"] for r in records if r["type"] == "structured" and r["split"] == "train"]
    if not train:
        return [], 0
    lang = Language.load(code)
    # «is it valid?» and the answers that say it is: «Так.» to a question,
    # «Усе правильно.» to a request to check it
    valid = {a.text: a.yes for fmt in FORMATS for a in structured_mistakes.asks(lang, fmt)}
    yes_word = lang.structured["read"]["answers"]["yes"]
    yes = no = 0
    filters = first = 0
    chance = 0.0
    cells: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for text in train:
        lines = text.split("\n")
        pairs = [(lines[i][2:], lines[i + 1][2:]) for i in range(len(lines) - 1)
                 if lines[i].startswith("> ") and lines[i + 1].startswith("< ")]
        if structured_repair.asks_repair(lang, pairs[0][0] if pairs else ""):
            for q, a in pairs:
                if q in valid:
                    yes += a in valid[q]
                    no += a not in valid[q]
            continue
        table: list = []
        if structured_check.problems(lang, text, table) or not table:
            continue
        rows = max((len(x.found) for _, x in table if x.op == "count_all"), default=0)
        for q, a in pairs:
            schema, x = next(((s, x) for s, x in table if (x.q, x.a) == (q, a)), (None, None))
            if x is None:
                continue
            if x.op in ("yes", "yesno"):
                yes += a == yes_word
                no += a != yes_word
            elif x.op in ("equal", "more", "less") and rows:
                filters += 1
                first += 0 in x.found
                chance += len(x.found) / rows
            elif x.op == "lookup":
                cells[schema, x.column][a] += 1
    lines, failed = [], 0
    if yes + no >= LEAST:
        share = yes / (yes + no)
        lines.append(f"  structured: {yes + no:,} yes-no answers, {share:.0%} yes")
        if not YES[0] <= share <= YES[1]:
            lines.append(f"{code}: structured yes-no answers are yes in {share:.1%}, "
                         f"not between {YES[0]:.0%} and {YES[1]:.0%}")
            failed += 1
    if filters >= LEAST:
        lines.append(f"  structured: {filters:,} filters, the first row in {first / filters:.0%}, "
                     f"chance {chance / filters:.0%}")
        if (first - chance) / filters > FIRST_OVER:
            lines.append(f"{code}: structured filters find the first row more often than chance")
            failed += 1
    for (schema, column), answers in sorted(cells.items()):
        n = sum(answers.values())
        top, k = answers.most_common(1)[0]
        if n >= LEAST and k / n > SAME_CELL:
            lines.append(f"{code}: structured lookups of {schema}.{column} are «{top}» in {k / n:.0%}")
            failed += 1
    return lines, failed


def bench(code: str, records: list[dict], cases: list[dict] | None = None) -> list[str]:
    """The guesser's score on the bench cases of a language (`cases`, or
    the bench's own), by skill, the skills it passes first."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("bench_run", REPO / "bench" / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    lang = Language.load(code)
    masks, library = Masks.of(lang), Library.load()
    found = patterns(records, masks, {*library.scenarios, "story"})
    best: dict[str, tuple[int, str]] = {}           # a pattern → (records, its usual answer)
    for (_, pattern), answers in found.items():
        n = sum(answers.values())
        if n > best.get(pattern, (0, ""))[0]:
            best[pattern] = (n, answers.most_common(1)[0][0])
    total, right, asked = Counter(), Counter(), Counter()
    for case in run.load_cases(code) if cases is None else cases:
        named: list[str] = []                       # the case's people, as first named
        for piece, who in masks.runs(case["text"]):
            if piece == "P" and who and who[0] not in named:
                named.append(who[0])
        for question, _, expect, reject in run.checks(case):
            total[case["skill"]] += 1
            pattern = masks.mask(question, {}) if question else ""
            if not question or isinstance(expect, dict) or pattern not in best:
                continue
            asked[case["skill"]] += 1
            things = [t for t in TOKEN.findall(question) if t.lower() in masks.things]
            guess = re.sub(r"P(\d+)", lambda m: named[int(m[1]) - 1]
                           if int(m[1]) <= len(named) else m[0], best[pattern][1])
            guess = re.sub(r"\bX\b", lambda m: things[0] if things else m[0], guess)
            right[case["skill"]] += run.passed(guess, expect, reject, question)
    n, k, a = sum(total.values()), sum(right.values()), sum(asked.values())
    lines = [f"{code}: the question alone passes {k} of {n} bench checks ({k / max(n, 1):.1%}); "
             f"{a} have a pattern train asks"]
    for skill in sorted(total, key=lambda s: (-right[s] / total[s], s)):
        if right[skill]:
            lines.append(f"  {skill:24} {right[skill]:4}/{total[skill]:<4} "
                         f"{right[skill] / total[skill]:6.1%}")
    return lines


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="", help="comma-separated; all by default")
    ap.add_argument("--all", action="store_true",
                    help="list the patterns the scenario fixes as well")
    ap.add_argument("--bench", action="store_true",
                    help="the bench's score of the guesser, by skill, and nothing else")
    a = ap.parse_args()
    failed = 0
    for code in a.lang.split(",") if a.lang else Language.available():
        path = REPO / "datasets" / code / "records.yaml"
        records = yamlio.loads(path.read_text(encoding="utf-8"))
        if a.bench:
            print("\n".join(bench(code, records)), flush=True)
            continue
        lines, n = report(code, records, a.all)
        more, m = structured(code, records)
        print("\n".join(lines + more), flush=True)
        failed += n + m
    if failed:
        raise SystemExit(f"{failed} question patterns with a drawn answer are fixed "
                         f"(≥{LEAST} records, one answer ≥{SHARE:.0%}), packs above "
                         f"their ceiling or their cap of fixed answers, or structured "
                         f"rules broken")


if __name__ == "__main__":
    main()
