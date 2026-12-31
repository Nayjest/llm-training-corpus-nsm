"""Concept cards: meanings beyond the primes, their levels, areas and use.

A card (`<area>.yaml`) explicates one concept in NSM English. The
molecules in braces are what it names; `frames` lists the cards of the
area `frames` it is built on without naming them. Its **level** is
computed from its size: the prime words of its explication and of
everything it names or is built on, down to the primes, each card
counted once. The size falls in a band (SIZE_BANDS), and a card is
never below what it needs: level = the larger of the band and the
highest level it needs. A card of `frames` that is no larger than
BASIC_SIZE and needs nothing above 0.5 is level 0.5, a basic operator.
A card without an explication yet gives a draft `needs` list.
`world.yaml` says which primes and concepts each id of the world
(predicate, object, trait, link, question) puts into a text, so the
scenes tell which concepts the corpus actually says, how often, and in
which packs: the coupling audit (docs/proposals/expansion.md §4).

    python -m nsm.concepts              # check the cards; levels and gaps
    python -m nsm.concepts --audit      # coupling: areas, packs, levels
    python -m nsm.concepts --draw       # rewrite the pictures and docs/concepts.md
"""

from __future__ import annotations

import importlib
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Iterable

from nsm.core import yamlio
from nsm.core.details import ids as detail_ids

ROOT = Path(__file__).resolve().parent
PRIMES = ROOT.parent / "lexicon" / "sources" / "primes.tsv"
NOT_CARDS = {"areas.yaml", "english.yaml", "world.yaml"}
MOLECULE = re.compile(r"\{([^{}]+)\}[a-z']*")
WORD = re.compile(r"[a-z]+(?:'s)?")
# read in full before the check: «can't» is «can not»
CONTRACTIONS = (("can't", "can not"), ("cannot", "can not"), ("won't", "will not"),
                ("n't", " not"))
SAMPLE = 40          # scenes drawn per scenario to see what the corpus says
# The upper size of levels 1–6; a larger card is level 7. They are the
# midpoints between the median sizes the levels had when they still were
# the length of the longest chain of molecules (docs/proposals/l0.5.md §10).
SIZE_BANDS = (33, 59, 88, 124, 188, 250)
BASIC_SIZE = 23      # a basic operator is no larger than the median level-1 card
BASIC = 0.5          # the level of a basic operator: above the primes, below level 1
FRAMES = "frames"    # the area of the operators


@dataclass(frozen=True, slots=True)
class Card:
    id: str
    area: str
    explication: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()       # molecules: from the braces, or a draft
    lexicon: tuple[str, ...] = ()     # Ukrainian lemmas of nsm/lexicon
    frames: tuple[str, ...] = ()      # operators it is built on, unnamed

    @property
    def draft(self) -> bool:
        return not self.explication


@dataclass(frozen=True, slots=True)
class Deeper:
    """A card said again with cards of higher levels, which say it better:
    «surprised» with {expect}, once a reader has «expect». The card's own
    explication stays the first one and gives its level."""
    card: str
    explication: tuple[str, ...]
    needs: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.card}+" + "+".join(self.needs)


@dataclass(frozen=True, slots=True)
class Area:
    id: str
    circle: int
    title: str


def molecules(line: str) -> list[str]:
    """Card ids in braces: «{eat}», «{trees:tree}»."""
    return [m.split(":")[-1].strip() for m in MOLECULE.findall(line)]


@dataclass
class Concepts:
    cards: dict[str, Card]
    areas: dict[str, Area]
    primes: list[str]                       # in the order of primes.tsv
    words: frozenset[str]                   # English exponents and function words
    phrases: tuple[str, ...]                # longest first
    world: dict[str, tuple[str, ...]]       # world id → primes and concepts it says
    levels: dict[str, float] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)     # prime words, all it builds on
    depth: dict[str, int] = field(default_factory=dict)     # longest chain below: order in a level
    errors: list[str] = field(default_factory=list)
    function_words: frozenset[str] = frozenset()
    deeper: dict[str, tuple[Deeper, ...]] = field(default_factory=dict)  # card → its deeper explications

    @classmethod
    def load(cls, root: Path = ROOT) -> Concepts:
        primes = [line.split("\t")[0] for line in
                  PRIMES.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
        words: set[str] = set()
        function: set[str] = set()
        phrases: set[str] = set()
        errors: list[str] = []
        for record in yamlio.loads((root / "english.yaml").read_text(encoding="utf-8")):
            if "function" in record:
                words.update(record["function"])
                function.update(record["function"])
                continue
            if record["prime"] not in primes:
                errors.append(f"english.yaml: {record['prime']} is not a prime")
            words.update(record.get("words", []))
            phrases.update(record.get("phrases", []))
        areas = {r["area"]: Area(r["area"], int(r["circle"]), r["title"])
                 for r in yamlio.loads((root / "areas.yaml").read_text(encoding="utf-8"))}
        cards: dict[str, Card] = {}
        deeper: dict[str, list[Deeper]] = {}
        for path in sorted(root.glob("*.yaml")):
            if path.name in NOT_CARDS:
                continue
            area = path.stem
            if area not in areas:
                errors.append(f"{path.name}: no such area in areas.yaml")
            for r in yamlio.loads(path.read_text(encoding="utf-8")):
                if "deeper" in r:
                    lines = tuple(r.get("explication") or ())
                    deeper.setdefault(str(r["deeper"]), []).append(Deeper(
                        str(r["deeper"]), lines,
                        tuple(dict.fromkeys(m for line in lines for m in molecules(line)))))
                    continue
                lines = tuple(r.get("explication") or ())
                if not all(isinstance(line, str) for line in lines):
                    errors.append(f"{r['id']}: a line read as a map — quote it")
                    lines = tuple(line for line in lines if isinstance(line, str))
                needs = (tuple(dict.fromkeys(m for line in lines for m in molecules(line)))
                         if lines else tuple(r.get("needs") or ()))
                if lines and "needs" in r:
                    errors.append(f"{r['id']}: both an explication and a draft `needs`")
                if r["id"] in cards:
                    errors.append(f"{r['id']}: two cards ({cards[r['id']].area}, {area})")
                cards[r["id"]] = Card(r["id"], area, lines, needs,
                                      tuple(r.get("lexicon") or ()),
                                      tuple(r.get("frames") or ()))
        if root == ROOT:
            # the book senses: a card each, generated from nsm/lexicon/senses.yaml
            from nsm.lexicon import senses
            drafts = frozenset(cid for cid, card in cards.items() if card.draft)
            for r in senses.cards({cid: card.area for cid, card in cards.items()}, drafts):
                if r["area"] not in areas:
                    errors.append(f"{r['id']}: no such area {r['area']}")
                lines = tuple(r["explication"])
                draft = cards.get(r["id"])
                cards[r["id"]] = Card(r["id"], draft.area if draft else r["area"], lines,
                                      tuple(dict.fromkeys(m for line in lines for m in molecules(line))),
                                      draft.lexicon if draft else ())
        world = {str(r["id"]): tuple(r["says"])
                 for r in yamlio.loads((root / "world.yaml").read_text(encoding="utf-8"))}
        found = cls(cards, areas, primes, frozenset(words),
                    tuple(sorted(phrases, key=len, reverse=True)), world, errors=errors,
                    function_words=frozenset(function),
                    deeper={k: tuple(v) for k, v in deeper.items()})
        found._check()
        return found

    # --- checks ---------------------------------------------------------

    def outside(self, line: str) -> list[str]:
        """Words of an explication line that are neither primes, function
        words nor molecules in braces."""
        text = MOLECULE.sub(" ", line.lower())
        for short, full in CONTRACTIONS:
            text = text.replace(short, full)
        for phrase in self.phrases:
            if phrase in text:
                text = re.sub(rf"\b{re.escape(phrase)}\b", " ", text)
        return [w for w in WORD.findall(text) if w not in self.words]

    def _check(self) -> None:
        for card in self.cards.values():
            for line in card.explication:
                if bad := self.outside(line):
                    self.errors.append(f"{card.id}: not primes: {', '.join(bad)} — «{line}»")
            for need in card.needs:
                if need not in self.cards:
                    self.errors.append(f"{card.id}: needs {need}, which has no card")
                if need == card.id:
                    self.errors.append(f"{card.id}: explains itself")
            for frame in card.frames:
                if frame not in self.cards or self.cards[frame].area != FRAMES:
                    self.errors.append(f"{card.id}: frames {frame}, which is no card of {FRAMES}")
                elif frame == card.id or frame in card.needs:
                    self.errors.append(f"{card.id}: frames {frame}, which it names or is")
        for wid, says in self.world.items():
            for item in says:
                if item not in self.cards and item not in self.primes:
                    self.errors.append(f"world.yaml: {wid} says {item}: neither a card nor a prime")
        self._levels()
        self._check_deeper()

    def _check_deeper(self) -> None:
        """A deeper explication says its card in primes and cards it names,
        at least one of them; it names neither the card nor a card built
        on it, and says something other than the card and its other
        deeper explications."""
        for cid, found in self.deeper.items():
            card = self.cards.get(cid)
            if card is None or card.draft:
                self.errors.append(f"deeper {cid}: no explicated card")
                continue
            seen = {card.explication}
            for d in found:
                for line in d.explication:
                    if bad := self.outside(line):
                        self.errors.append(f"deeper {cid}: not primes: {', '.join(bad)} — «{line}»")
                if not d.needs:
                    self.errors.append(f"deeper {cid}: names no card, so it is no deeper")
                for need in d.needs:
                    if need not in self.cards:
                        self.errors.append(f"deeper {cid}: needs {need}, which has no card")
                    elif need == cid or cid in self.closure(need):
                        self.errors.append(f"deeper {cid}: names {need}, which stands on {cid}")
                if d.explication in seen:
                    self.errors.append(f"deeper {cid}: says what is said already")
                seen.add(d.explication)

    def closure(self, cid: str) -> set[str]:
        """Every card a card stands on, all the way down."""
        found: set[str] = set()
        stack = self.below(cid)
        while stack:
            n = stack.pop()
            if n not in found:
                found.add(n)
                stack += self.below(n)
        return found

    def deeper_level(self, d: Deeper) -> float:
        """A deeper explication comes where the reader has its card and every
        card it names: the highest of their levels."""
        return max([self.levels.get(d.card, 0), *(self.levels.get(n, 0) for n in d.needs)])

    def deeper_depth(self, d: Deeper) -> int:
        """After its card and every card it names, within its level."""
        return 1 + max([self.depth.get(d.card, 0), *(self.depth.get(n, 0) for n in d.needs)])

    def below(self, cid: str) -> list[str]:
        """The cards a card names or is built on."""
        card = self.cards[cid]
        return [n for n in (*card.needs, *card.frames) if n in self.cards and n != cid]

    def own_size(self, card: Card) -> int:
        """Prime words in a card's lines: the exponents and the phrases,
        not the function words nor the molecules."""
        count = 0
        words = self.prime_words
        for line in card.explication:
            text = MOLECULE.sub(" ", line.lower())
            for short, full in CONTRACTIONS:
                text = text.replace(short, full)
            for phrase in self.phrases:
                if phrase in text:
                    text, hits = re.subn(rf"\b{re.escape(phrase)}\b", " ", text)
                    count += hits
            count += sum(1 for w in WORD.findall(text) if w in words)
        return count

    @property
    def prime_words(self) -> frozenset[str]:
        return self.words - self.function_words

    def _levels(self) -> None:
        """Level, size and depth of every card; a cycle is an error, its
        cards get none."""
        state: dict[str, int] = {}          # 1 — on the path, 2 — done
        below: dict[str, set[str]] = {}     # every card a card builds on
        own = {cid: self.own_size(card) for cid, card in self.cards.items()}

        def visit(cid: str, path: list[str]) -> float:
            if cid in self.levels:
                return self.levels[cid]
            if state.get(cid) == 1:
                cycle = path[path.index(cid):] + [cid]
                self.errors.append("cycle: " + " → ".join(cycle))
                return 0
            state[cid] = 1
            parts = self.below(cid)
            levels = [visit(n, path + [cid]) for n in parts]
            below[cid] = set(parts).union(*(below.get(n, set()) for n in parts))
            card = self.cards[cid]
            size = own[cid] + sum(own[n] for n in below[cid])
            if card.area == FRAMES and size <= BASIC_SIZE and all(lv <= BASIC for lv in levels):
                level: float = BASIC
            else:
                band = 1 + sum(1 for top in SIZE_BANDS if size > top)
                level = max([band, *levels])
            state[cid] = 2
            self.sizes[cid] = size
            self.depth[cid] = 1 + max((self.depth.get(n, 0) for n in parts), default=0)
            self.levels[cid] = level
            return level

        for cid in self.cards:
            visit(cid, [])

    def check_lexicon(self) -> list[str]:
        """Cards against the Ukrainian lexicon: the computed level is the
        lexicon's layer, and every lexicon molecule has its card."""
        from nsm.lexicon.model import Kind, Lexicon
        lex = Lexicon.load()
        errors = []
        claimed = set()
        for card in self.cards.values():
            for lemma in card.lexicon:
                claimed.add(lemma)
                if lemma not in lex:
                    errors.append(f"{card.id}: lexicon has no «{lemma}»")
                elif lex[lemma].layer != self.levels.get(card.id):
                    errors.append(f"{card.id}: level {self.levels.get(card.id)}, "
                                  f"but «{lemma}» is on layer {lex[lemma].layer}")
        for word in lex.of_kind(Kind.MOLECULE):
            if word.lemma not in claimed:
                errors.append(f"lexicon molecule «{word.lemma}» has no card")
        return errors

    # --- what the world says ---------------------------------------------

    def says(self, wid: str) -> tuple[str, ...] | None:
        """Primes and concepts a world id says; None if nothing accounts for it.
        `card:<id>` is the card itself, where a world id of the same name says
        something else: the action «leave», the dog's «bark»."""
        if wid.startswith("card:") and wid[5:] in self.cards:
            return (wid[5:],)
        if wid in self.world:
            return self.world[wid]
        return (wid,) if wid in self.cards else None

    def area_of(self, item: str) -> str:
        return self.cards[item].area if item in self.cards else ""

    def needed_by(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = defaultdict(list)
        for card in self.cards.values():
            for need in card.needs:
                found[need].append(card.id)
        return found


# talk layouts that put words after a question as an answer: «Anna
# answered, “Not good.”», «Anna answered that she felt bad»
ANSWERED_IN = frozenset({"prose", "quoted", "reported"})
ASKING = frozenset({"how_are_you", "what_happened", "why_good", "please_give"})


def world_ids(scene) -> set[str]:
    """Every id of the world a scene puts into its text and questions; a
    talk (`core/talk.py`) has both too, but not the `because` of what it
    tells: the cause of a cause is in the scene it comes from, which the
    talk does not tell. A talk whose layout answers a question says so
    (`talk:answered`)."""
    ids: set[str] = set()
    talk = hasattr(scene, "turns")

    def prop(p) -> None:
        ids.update(x for x in (p.pred, None if talk else p.because, p.link, p.rel, p.day) if x)
        if p.count:
            ids.add(str(p.count))
        for e in p.args.values():
            ids.update(x for x in (e.object, e.trait) if x)

    for p in scene.props:
        prop(p)
    for q in scene.questions:
        ids.add(f"ask:{q.kind.value}")
        for p in (q.about, q.cause, q.other):
            if p is not None:
                prop(p)
        if q.entity is not None:
            ids.update(x for x in (q.entity.object, q.entity.trait) if x)
    if talk and scene.layout in ANSWERED_IN and any(p.pred in ASKING for p in scene.props):
        ids.add("talk:answered")
        if scene.layout == "reported":
            ids.add("explain")
    # what a want may say it is for, and what may be said beside a thing
    # («…, яку так довго шукала»): counted whether the text says it or not
    ids |= detail_ids(scene.props, getattr(scene, "since", {}))
    return ids


@dataclass
class Usage:
    """What a sample of scenes says: per concept or prime, per scenario."""

    scenes: Counter = field(default_factory=Counter)        # item → scenes that say it
    packs: dict = field(default_factory=lambda: defaultdict(set))
    scenarios: dict = field(default_factory=lambda: defaultdict(set))
    by_scenario: dict = field(default_factory=lambda: defaultdict(set))   # scenario → items
    levels: Counter = field(default_factory=Counter)        # scene level → scenes
    unknown: dict = field(default_factory=lambda: defaultdict(set))       # world id → scenarios
    pack_of: dict = field(default_factory=dict)                           # scenario → pack
    total: int = 0


def sum_ids(s) -> set[str]:
    """Every id of the world an arithmetic record says: its operation,
    the thing it counts, if any, and "hundred" for a number past 99."""
    return {f"arithmetic:{s.op}", *([s.thing] if s.thing else []),
            *(["hundred"] if max(s.a, s.b, s.result) >= 100 else [])}


SEASON_CARDS = ("winter", "spring", "summer", "autumn")


def calendar_seasons(q) -> set[str]:
    """The seasons a calendar record names, in its question or its answer."""
    from nsm.core import calendar
    named = {q.a} if q.asks == "season" else set()
    if q.then >= 0 and calendar.NAMED[q.a] == "season":   # «Які це?» names them all
        named |= set(range(calendar.SEASONS))
    kind, which = q.answer
    if kind == "season":
        named.add(which)
    return {SEASON_CARDS[s] for s in named}


def clock_ids(q) -> set[str]:
    """A clock record says its operation only."""
    return {f"clock:{q.op}"}


def calendar_ids(q) -> set[str]:
    """A calendar record says its operation and the seasons it names."""
    return {f"calendar:{q.op}"} | calendar_seasons(q)


def explain_ids(e) -> set[str]:
    """An explanation says the times, states and effects of its rules,
    and what it asks."""
    return ({f"explain:{x}" for rule in e.rules for x in rule}
            | {f"ask:{q.kind}" for q in e.questions})


# the cards a vocabulary fact's sentence says besides its senses: "people
# use", "people make", "the opposite of", "means the same as"
FACT_CARDS = {"for": ("instrument",), "from": ("make",), "not": ("opposite",), "same": ("mean",)}


def vocabulary_ids(r) -> set[str]:
    """A vocabulary record says its sense and every sense or card its fact
    names, its genus and trait too, and the cards its sentence says
    (core/vocabulary.py); its cards as cards, though a world id has their
    name."""
    from nsm.lexicon import senses
    cards = loaded().cards
    s = senses.network().get(r.sense)
    named = set(r.ids) | ({s.genus, s.trait} - {""} if s else set())
    named |= {c for c in FACT_CARDS.get(r.fact, ()) if c in cards}
    return {f"card:{i}" for i in named if i in cards}       # a head or a prime is level 0


def context_ids(source: str, *keys: str) -> set[str]:
    """Additional layer bounds for the question and all visible passages."""
    world = loaded().world
    return {wid for key in keys if (wid := f"context:{source}:{key}") in world}


def application_ids(r) -> set[str]:
    """The question, the roles contrasted and the family's shared vocabulary."""
    if r.match:
        return ({"words:fit", *(f"book:{c.role}" for c in r.cases)}
                | ({"example"} if r.frame == 2 else set())
                | context_ids(r.source, *(c.role for c in r.cases)))
    return ({r.ask, *r.uses, *r.mentions, *(case.role for case in r.cases)}
            | context_ids("ask", r.ask)
            | context_ids("scenes", *(f"{c.role}_{c.variant}" for c in r.cases)))


def spelling_ids(r) -> set[str]:
    """A spelling record says its operation, that the word is a name
    where it is one (a surname where the question calls it «прізвище»),
    and the object or verb of a word of the lexicon."""
    named = {"first": {"spelling:name"}, "surname": {"spelling:surname"}}
    return ({f"spelling:{r.op}"} | named.get(r.what, set()) | ({r.key} if r.key else set()))


def symbolic_ids(r) -> set[str]:
    """A symbolic record says its kind: copying and editing sequences,
    working a calculation out in steps, converting numbers, tracking
    brackets — all of it written, in digits and symbols."""
    return {f"symbolic:{r.kind}"}


INSTRUCT_OPS = {"sort": "instruct:sort", "sort_down": "instruct:sort_numbers", "reverse": "instruct:reverse",
                "remove_at": "instruct:remove", "remove_last": "instruct:remove", "remove": "instruct:remove",
                "add_start": "instruct:add", "add_end": "instruct:add", "after": "instruct:add",
                "before": "instruct:add", "replace": "instruct:replace", "keep": "instruct:filter",
                "drop": "instruct:filter", "undo": "instruct:undo", "count": "instruct:count",
                "start": "instruct:recall", "first": "first", "last": "last", "has": "ask:yesno"}
# a rule given again after it was dropped says the rule; one dropped, `instruct:cancel`
INSTRUCT_TEXT = {"rename": "instruct:rename", "delete": "instruct:sentence", "swap": "instruct:sentence",
                 "keep": "instruct:sentence", "add_start": "instruct:add", "add_end": "instruct:add",
                 "upper": "instruct:capitals", "number": "instruct:numbered", "sentences": "instruct:count",
                 "words": "instruct:count"}
INSTRUCT_FORMS = {"if": "instruct:if", "steps": "instruct:steps", "count_only": "instruct:only",
                  "first_only": "instruct:only", "last_only": "instruct:only", "yes_no": "ask:yesno"}
INSTRUCT_MODES = {"upper": "instruct:capitals", "numbered": "instruct:numbered", "count": "instruct:count",
                  "one_word": "instruct:one_word", "semicolon": "instruct:rule"}


def instruct_ids(r) -> set[str]:
    """What an instruction record says: a list or a text edited, each
    edit and question it asks, a condition, steps in a row, only part of
    an answer, a rule kept and dropped, the even or odd numbers or the
    letter a filter keeps by; that an edit cannot be done, where one is
    refused (`things` holds `instruct:refuse` then)."""
    if r.kind == "text":
        return {"instruct:text", "instruct:sentence"} | {INSTRUCT_TEXT[op] for op in r.done} | set(r.things)
    ids = {"instruct:list"} | ({"number"} if r.what == "numbers" else set()) | set(r.things)
    if r.kind == "keep":
        ids |= {"instruct:rule", INSTRUCT_MODES[r.mode]}
    for t in r.turns:
        ids |= {INSTRUCT_FORMS[t.form]} if t.form in INSTRUCT_FORMS else set()
        if t.mode is not None:
            ids |= {"instruct:rule"} | ({INSTRUCT_MODES[t.mode]} if t.mode else {"instruct:cancel"})
        for s in t.steps:
            ids.add(INSTRUCT_OPS[s.op])
            if s.op in ("keep", "drop"):
                ids.add({"letter": "letter", "even": "even", "odd": "odd"}.get(s.a[0], "less"))
            if s.op == "sort" and r.what == "numbers":
                ids.add("instruct:sort_numbers")
    return ids


def word_ids(q, quoted: bool = True) -> set[str]:
    """A word record says its operation and the object or verb it asks
    about. A fit question names every option explicitly. With `quoted`,
    also count what else a record quotes: the second word of
    two, or all that a quoted sentence's scene says — more than the
    sentence, so a bound for the record's level, not a count of what it
    says."""
    if q.op == "fit":
        return {"words:fit", *q.ids} | (context_ids("clues", q.key) if quoted else set())
    return ({f"words:{q.op}"} | ({q.key} if q.key else set())
            | (set(q.ids) if quoted else set()))


@cache
def loaded() -> Concepts:
    """The cards, loaded once per process."""
    return Concepts.load()


def level_of(ids: Iterable[str], concepts: Concepts | None = None) -> float:
    """A record's level: the highest level of the concepts its world ids
    say. A prime is level 0, and so is an id nothing accounts for."""
    concepts = concepts or loaded()
    return max((concepts.levels.get(item, 0) for wid in ids
                for item in concepts.says(wid) or ()), default=0)


def usage(concepts: Concepts, library=None, per: int = SAMPLE) -> Usage:
    """Draw `per` scenes of every scenario, `per` talks and `per` records
    of every arithmetic, clock, calendar and word operation and every
    explanation, and count what they
    say. A talk counts as a scenario «talk» of a pack «talk»: what it
    says is the talk, not the scene its feeling comes from; an operation,
    as a scenario «arithmetic:add» of a pack «arithmetic», «clock:later»
    of a pack «clock», «calendar:season_of» of a pack «calendar» (with
    the seasons it names), an explanation as «explain» with the times,
    states and effects of its rules, a science record as «science» with
    its things, facts and rules, a measure record as «measure» with its
    things, comparisons and shapes, a geography record as «geography»
    with its facts and what it asks, a history record as «history» with
    its events, a birth and what it asks, a grid record as «grid» with how
    its points are shown and what it asks, a shape record as «shape» with
    what it draws and asks, a number record as «numbers» with its kind,
    its rule and what it asks, a logic record as «logic» with its
    statements, its predicates, its rule and what it asks, a relation record as «relation»
    with its facts, the relations it says and what it asks, a sequence record as
    «sequence» with its kind, its rule and what it asks, a mind record as «mind» with
    its kind, its telling and what it asks, a prediction record as «predict» with its
    kind and what it asks, a steps record as «steps» with its kind, its job
    and what it asks, an estimate record as «estimate» with its kind, its
    rule, what it works out, a trip's ride, a span's units and what it
    asks, a people record as «people» with its kind, the works it names,
    what a work does where it asks it, how places lie in each other and
    the rule where it says them, that something is not known if an
    answer is so, the groups it names, managing through others where it
    says so, and what it asks, a figure record as «figure» with its
    kind, its figure, the image, the thing and the place, the opposite its
    yes-no asks and what it asks, a game record as «game» with
    the game, its rules and what it asks (the city chains Ukrainian's), a program as «program» with its
    shape, its domain and what it asks, «words:kind» of a pack «words».
    Word records are per language: Ukrainian's stand for all."""
    from nsm.core import access, arithmetic, calendar, chain, clock, explain, game, pebbles, talk
    from nsm.core.kinds import ONE_PASS
    from nsm.core import words as word_records
    from nsm.core.realize import Language
    from nsm.core.story import Library, generate
    library = library or Library.load()
    found = Usage()

    def count(name: str, pack: str, ids: set[str]) -> None:
        items: set[str] = set()
        for wid in ids:
            says = concepts.says(wid)
            if says is None:
                found.unknown[wid].add(name)
            else:
                items.update(says)
        for item in items:
            found.scenes[item] += 1
            found.packs[item].add(pack)
            found.scenarios[item].add(name)
        found.by_scenario[name] |= items
        found.pack_of[name] = pack
        found.levels[level_of(ids, concepts)] += 1
        found.total += 1

    for name, scenario in library.scenarios.items():
        rng = random.Random(f"concepts:{name}")
        for _ in range(per):
            count(name, scenario.pack, world_ids(generate(library, rng, name)))
    # `per` talks of each kind, as `per` scenes of each scenario: a group's
    # five shapes in 40 draws of every kind were missed one sample in five.
    # Each talk with draws of its own, as in a release
    for kind in talk.KINDS:
        for i in range(per):
            said = talk.draw(library, random.Random(f"concepts:talk:{kind}:{i}"), kind=kind)
            count("talk", "talk", world_ids(said))
    rng = random.Random("concepts:arithmetic")
    sums = arithmetic.sums(library, rng)
    for op in arithmetic.OPERATIONS:
        of_op = [s for s in sums if s.op == op]
        for s in rng.sample(of_op, min(per, len(of_op))):
            count(f"arithmetic:{op}", "arithmetic", sum_ids(s))
    for op in clock.OPERATIONS:              # a question says its operation only
        of_op = [q for q in clock.questions() if q.op == op]
        for q in rng.sample(of_op, min(per, len(of_op))):
            count(f"clock:{op}", "clock", clock_ids(q))
    for op in calendar.OPERATIONS:           # its operation, and the seasons it names
        of_op = [q for q in calendar.questions() if q.op == op and q.then < 0]
        for q in rng.sample(of_op, min(per, len(of_op))):
            count(f"calendar:{op}", "calendar", calendar_ids(q))
    # «Скільки є пір року? — Чотири. — Які це?»: every one, outside the
    # draw, so they do not move the samples after it
    for q in calendar.questions():
        if q.then >= 0:
            count(f"calendar:{q.op}", "calendar", calendar_ids(q))
    made = explain.explanations()            # the rules it says, and what it asks
    for e in rng.sample(made, min(per, len(made))):
        count("explain", "explain", explain_ids(e))
    asked = word_records.questions(Language.load("uk"), library)
    for op in word_records.OPERATIONS:     # with the object or verb it asks about
        of_op = [q for q in asked if q.op == op]
        if op == "fit":
            for q in of_op:
                count(f"words:fit:{q.key}", "words", word_ids(q, quoted=False))
            continue
        for q in rng.sample(of_op, min(per, len(of_op))):
            count(f"words:{op}", "words", word_ids(q, quoted=False))
    for kind in ONE_PASS:                    # the rest, each with a seed of its own
        if kind in ("clock", "calendar", "explain"):
            continue
        rng = random.Random(f"concepts:{kind}")
        told = (game.made() + chain.made(Language.load("uk")) + pebbles.made() if kind == "game"
                else importlib.import_module(f"nsm.core.{kind}").made())
        if kind == "access":
            for q in rng.sample(told, min(per, len(told))):
                count(f"{kind}:{q.op}", kind, access.scene_ids(q))
            continue
        if kind == "translate":
            # A flat sample can lose an entire plot when the catalogue
            # grows. Count one full translation of each plot. A quoted
            # fragment ("say") need not contain the whole scene.
            seen = set()
            for r in told:
                if r.shape != "say" and r.scenario not in seen:
                    # Keep plots separate in the area matrix as well.
                    count(f"translate:{r.scenario}", kind, translate_ids(r))
                    seen.add(r.scenario)
            continue
        if kind == "symbolic":                 # every kind, as many records each: a sample of
            by_kind: dict[str, list] = defaultdict(list)    # all of them missed kinds as kinds grew
            for r in told:
                by_kind[r.kind].append(r)
            each = max(1, per // len(by_kind))
            told = [r for group in by_kind.values() for r in rng.sample(group, min(each, len(group)))]
            for r in told:
                count(kind, kind, IDS[kind](r))
            continue
        if kind == "application":
            # Each question is a distinct scenario with a small, finite
            # set of contrasts. Count the question and explicit mentions.
            # The other role and background vocabulary only bound the layer.
            by_role = defaultdict(list)
            for r in told:
                if r.match:
                    count(f"{kind}:match:{r.ask}", kind, {f"book:{r.ask}"})
                elif not r.held:
                    by_role[r.ask].append(r)
            for key, cases in by_role.items():
                for r in rng.sample(cases, min(per, len(cases))):
                    count(f"{kind}:{key}", kind, {key, *r.mentions})
            continue
        for r in rng.sample(told, min(per, len(told))):
            count(kind, kind, IDS[kind](r))
    return found


def geography_ids(r) -> set[str]:
    """What a geography record says: the kinds of its facts, the
    directions, and what it asks."""
    ids = {f"ask:{q.kind}" for q in r.questions}
    for f in r.facts:
        ids |= {f"geography:{f.kind}"} | ({f"geography:{f.word}"} if f.kind == "direction" else set())
    return ids


def history_ids(r) -> set[str]:
    """What a history record says: events, a birth, each event, and
    what it asks."""
    return ({f"history:{f.kind}" for f in r.facts}
            | {f"history:{f.what}" for f in r.facts if f.kind == "event"}
            | {f"ask:{q.kind}" for q in r.questions})


def grid_ids(r) -> set[str]:
    """What a grid record says: its points as numbers or drawn, what the
    numbers mean if it says so, and what it asks."""
    from nsm.core import grid
    spatial = set()
    if r.landmarks:
        spatial = {"grid:map", *(f"grid:{q.kind}" for q in r.questions if q.kind in grid.SIDES)}
        spatial.update(f"grid:{k}" if f"grid:{k}" in loaded().world else k for k in r.landmarks)
    elif r.rule:
        spatial.add("grid:rule")
    return ({"grid:picture" if r.picture else "grid:points"}
            | spatial
            | {f"ask:{q.kind}" for q in r.questions})


SHAPE_ASKS = {"figure": "which"}    # «what shape is it» asks which kind


def shape_ids(r) -> set[str]:
    """What a shape record says: the figure drawn or the angles, the
    point P if it is there, and what it asks."""
    return ({f"shape:{r.figure}"} | ({"shape:point"} if any(m.name == "P" for m in r.marks)
                                     else set())
            | {f"ask:{SHAPE_ASKS.get(q.kind, q.kind)}" for q in r.questions})


NUMBER_ASKS = {"value": "how_many", "square": "square_of", "cube": "cube_of",
               "zeros": "zeros", "more": "greater", "between": "between_whole",
               "to_decimal": "to_decimal", "to_fraction": "to_fraction", "reduce": "reduce",
               "at": "marks", "right": "greater_point", "nearer": "nearer_zero",
               "distance": "apart", "hypotenuse": "hypotenuse", "leg": "other_leg",
               "diagonal": "diagonal", "is_right": "is_right", "ratio": "ratio",
               "table": "table_value", "angle": "angle_of"}


def number_ids(r) -> set[str]:
    """What a number record says: its kind, its rule if it says it, and
    what it asks."""
    return ({f"numbers:{r.kind}"} | ({f"numbers:{r.kind}_rule"} if r.rule else set())
            | {f"ask:{NUMBER_ASKS[q.kind]}" for q in r.questions})


def logic_ids(r) -> set[str]:
    """What a logic record says: its statements, its predicates, its
    rule if it says it, that something is not known if an answer is
    so, and what it asks: of a person, of everyone."""
    from nsm.core import logic
    return ({f"logic:{s.form}" for s in r.premises} | {f"logic:{p}" for p in logic.predicates(r)}
            | ({"logic:rule"} if r.rule else set())
            | ({"logic:unknown"} if any(logic.answer(r, q) is None for q in r.questions)
               else set())
            | {"ask:yesno" if q.who >= 0 else "ask:true_of_all" for q in r.questions})


RELATION_ASKS = {"earlier": "ask:order", "first": "ask:first", "last": "ask:first",
                 "was_before": "ask:yesno", "kin_ask": "ask:related", "kin_yesno": "ask:yesno"}


def unknown_ids(r) -> set[str]:
    """What an unknown record says: its facts' predicates, or with no
    text the one it asks of, its system wording if it has one, what it
    asks, and that the answer is not known."""
    asks = {"yesno": "ask:yesno", "who": "ask:who"}.get(r.asking, "ask:where")
    return ({f"logic:{f.pred}" for f in r.facts} | ({f"logic:{r.pred}"} if r.pred else set())
            | {asks, "logic:unknown"} | ({"logic:rule"} if r.system[1] >= 0 else set()))


def followup_ids(r) -> set[str]:
    """What a follow-up record says: its facts' predicates, its system
    wording if it has one, that it asks who or yes-no, then refers back
    (a correction, «Вибач, я про Мар'ям», says sorry too), and that an
    answer is not known where the record says so."""
    from nsm.core import chatfacts
    same = r.shape in ("and", "correct")         # the same question of the other one
    unknown = same and chatfacts.said_of(r, r.other, r.pred) is None
    return ({f"logic:{f.pred}" for f in r.facts}
            | ({"ask:yesno"} if same else {"ask:who", "ask:yesno"})
            | ({"chat:sorry"} if r.shape == "correct" else set())
            | ({"logic:unknown"} if unknown else set())
            | ({"logic:rule"} if r.system[1] >= 0 else set()))


HELLO_CLOSERS = {"thanks": "thanks", "sorry": "chat:sorry", "ok": "chat:ok", "bye": "bye"}


def hello_ids(r) -> set[str]:
    """What a hello record says: a greeting and one back, how things are,
    who this is, what the corpus teaches (`chat:can`), that it has no
    name and is no person (`chat:self`), the closer, and
    the facts and question that may follow with the rule they are
    answered by."""
    return ({"hello", "hello_back"} if r.greeting >= 0 else set())\
        | ({"how_are_you"} if r.opener == "how" else set())\
        | ({"ask:who"} if r.opener in ("who", "what") or r.asking == "who" else set())\
        | ({"ask:yesno"} if r.asking == "yesno" else set())\
        | ({"chat:can"} if r.greeting >= 0 or r.opener else set())\
        | ({"chat:self"} if r.opener in ("name", "human") else set())\
        | ({HELLO_CLOSERS[r.closer]} if r.closer else set())\
        | ({f"logic:{f.pred}" for f in r.facts} | {"logic:rule"} if r.facts else set())


KNOWN_IDS = {"capital": {"geography:capital"}, "capital_of": {"geography:capital"},
             "continent": {"geography:continent", "ask:continent"},
             "language": {"geography:speaks", "ask:language"},
             "river": {"geography:river", "ask:which_river"},
             "elsewhere": {"geography:capital", "known:none"}, "now": {"known:now", "known:none"}}


def pretend_ids(r) -> set[str]:
    """What a fact turned around in a game says: the geography fact, or
    the thing and what the science world says of it, or a pet, where it
    is and the continent of the city it is named as; and that the text's
    world is not the real one. A game or a tale is told by a grandmother
    and the turn to the world may say «in real life», in any language's
    wordings, so every story says those too."""
    from nsm.core import pretend
    from nsm.core.science import MADE_OF
    if pretend.family(r) == pretend.NAMED:
        return {r.pet, "ask:where", pretend.PLACES[r.place % len(pretend.PLACES)], *KNOWN_IDS["continent"],
                "chat:pretend"}
    told = {"chat:pretend", "grandmother", "life"}
    if pretend.family(r) == "science":
        material = {f"science:{MADE_OF[r.key]}"} if r.key in MADE_OF and r.rel != "alive" else set()
        return {r.key, f"science:{r.rel}", f"science:{r.asked}", "ask:yesno", *told, *material}
    return KNOWN_IDS[r.rel] | told


def transfer_ids(r) -> set[str]:
    """What a transfer record says. A note: its word, the days and that
    the same words name another day; the halves of the Earth: the cities,
    the month and the seasons; an analogy: its relation's ids and the
    things or places it pairs; a transfer: the things, what decides what
    they do, the material or being alive, and the feature that decides
    nothing; a sample or a rule: the things, their colours, the basket
    and how few cases say of all."""
    from nsm.core import transfer as T
    from nsm.core.science import MADE_OF
    if isinstance(r, T.Day):
        word = {"tomorrow": {"tomorrow"}, "day_after": {"tomorrow", "transfer:two_days"},
                "yesterday": {"yesterday"}, "day_before": {"yesterday", "transfer:two_days"}}[r.word]
        event = {"master": "transfer:repairman", "came": "transfer:repairman", "parcel": "transfer:parcel",
                 "back": "come_back"}[r.event]
        # where the note is, as the frame tells it: on the door, on the table, in the mailbox
        where = ({"door"}, {"table"}, {"box", "letter"})[r.frame % 3]
        return {"transfer:note", "day", "ask:when", event, *word, *where}
    if isinstance(r, T.Season):
        return {"transfer:halves", "season", "winter", "spring", "summer", "autumn", "month", "town", "ask:why"}
    if isinstance(r, T.Analogy):
        ids = {"transfer:analogy"} | ({"ask:which"} if r.options else set())
        if r.rel in ("capital", "capital_of"):
            return ids | {"geography:capital", "country", "town"}
        things = {r.a, r.c, T.term(r.rel, r.a), T.term(r.rel, r.c), *r.options}
        if r.rel == "kind":
            return ids | {"kind_of", "general"} | things
        if r.rel == "part":
            return ids | {"transfer:part"} | things
        if r.rel == "lives":
            return ids | {"transfer:lives"} | things
        return ids | {"science:made_of"} | {f"science:{m}" if m in MADE_OF.values() else m for m in things}
    if isinstance(r, T.Transfer):
        ids = {"transfer:depends", "ask:yesno", r.a, r.same, r.like, f"science:{r.does}"}
        if r.family == "alive":
            return ids | {r.b, "science:alive", "science:not_alive"}
        asked = {f"science:{what}" for _, what in r.asked}
        feature = {"color", r.value} if r.feature == "color" else {r.value}
        return ids | asked | feature | {r.other, "science:made_of", f"science:{r.material}",
                                        f"science:{r.other_material}", "transfer:cannot"}
    ids = {r.thing, r.box, r.color, "color", "ask:color"}
    if isinstance(r, T.Sample):
        return ids | {"generalize", "count", "ask:yesno", "transfer:rest"} | ({r.other} if r.other else set())
    return ids | {"general", "transfer:cannot"} | ({"most"} if r.most else set())


def structured_ids(r) -> set[str]:
    """What a structured record says: a table of data, its rows and
    columns; a field, in JSON and YAML; a file, where a lead may name
    one; and what each question asks (core/structured)."""
    from nsm.core.structured.world import SCHEMAS
    ids = {"data_table", "row", "table_column", "data", "list"}
    # the cards its columns' names and its values say: «Магазин», «яблуко»,
    # «на столі»; a value that is no card («kyiv») is a name, not a word
    schema = SCHEMAS[r.table.schema]
    said = {s for cid in r.table.columns for s in (cid, schema.column(cid).says)}
    said |= {part for row in r.table.rows for v in row
             if isinstance(v, str) and not v.startswith(("org_", "name_"))     # a shop's or a pet's name
             for part in (v, v.rsplit("_", 1)[-1])}
    ids |= said & set(loaded().levels)
    if r.fmt in ("json", "yaml"):
        ids.add("data_field")
    if r.lead >= 0:
        ids.add("data_file")
    asked = {"count": {"count", "ask:how_many"}, "sum": {"add", "number"}, "extreme": {"most"},
             "filter": {"ask:which"}, "yesno": {"ask:yesno"}, "lookup": {"ask:which"}}
    asked |= {"sort_rows": {"ask:order"}, "sort_keys": {"ask:order"}, "add_total": {"add", "number"},
              "rename": {"name"}, "filter": {"ask:which"}, "valid": {"ask:yesno"}, "comma": {"mistake"},
              "quote": {"mistake"}, "trailing": {"mistake"}, "single": {"mistake"}, "bracket": {"mistake"},
              "indent": {"mistake"}, "colon": {"mistake"}, "short_row": {"mistake"},
              "rule_row": {"mistake"}, "unclosed": {"mistake"}}
    kinds = [a.kind for a in getattr(r, "asks", ())] + [o.op for o in getattr(r, "ops", ())]
    if hasattr(r, "mistake"):
        kinds.append(r.mistake or "valid")
    return ids.union(*(asked.get(k, set()) for k in kinds))


def known_ids(r) -> set[str]:
    """What a question with no text says: the geography fact it asks —
    offered for a yes or no, or followed up with another — or that it is
    not known: a country the world does not hold, or now."""
    if r.kind == "check":
        return KNOWN_IDS[r.rel] | {"ask:yesno"}
    if r.kind == "follow":
        return KNOWN_IDS[r.rel] | (KNOWN_IDS[r.then] if r.then else set())
    return KNOWN_IDS[r.kind]


def about_ids(r) -> set[str]:
    """What a record of what it knows says: the card it is about and what
    the worlds say of its thing; a country's continent, capital and
    language; the one fact it tells; or a «why» asked bare, answered as
    the explanations and the science records answer it, or not known."""
    from nsm.core import about
    from nsm.core.science import ALIVE, BEHAVES, MADE_OF, TRAITS
    if r.kind == "why_not":
        return {"ask:why", "known:none", *about.UNKNOWN_SAYS[int(r.key)]}
    if r.kind == "why":
        world, *rest = r.key.split(":")
        if world == "explain":
            return {"ask:why"} | {f"explain:{x}" for x in rest}
        thing, what = rest
        if what in TRAITS:
            return {"ask:why", thing, "science:alive", f"science:{what}"}
        m = MADE_OF[thing]
        return {"ask:why", thing, "science:made_of", f"science:{m}", "science:behaves", f"science:{what}"}
    kind, key = (r.kind, r.key) if r.kind != "fact" else r.key.split(":", 1)
    ids = {"chat:about"}
    if kind == "card":
        ids.add(key)
        world = about.world_ids(key)
        kind = world[0] if world else ""
    if kind == "made":
        m = MADE_OF[key]
        ids |= {key, "science:made_of", f"science:{m}", "science:behaves", f"science:{BEHAVES[m]}"}
    elif kind == "living":
        ids |= ({key, "science:alive" if key in ALIVE else "science:not_alive"}
                | {f"science:{t}" for t in TRAITS})
    elif kind == "country":
        ids |= {"geography:capital", "geography:continent", "geography:speaks"}
    elif kind in ("capital", "continent", "speaks", "river"):
        ids.add(f"geography:{kind}")
    elif kind == "rule":
        ids |= {f"explain:{x}" for x in key.split(":")}
    return ids


def translate_ids(t) -> set[str]:
    """What a translation says: its scene, and that the words of one
    language say the same as the other's; a word asked of with no scene,
    its card, though a world id has its name."""
    from nsm.core import translate
    cards = loaded().cards
    worded = t.shape in translate.WORDED
    return ({f"card:{i}" if worded and i in cards else i for i in t.ids}
            | ({"explain"} if t.shape == "means" else set()))


def conversation_ids(c) -> set[str]:
    """What a conversation says: what each record it tells says, and its
    greeting and closer."""
    ids: set[str] = set()
    for kind, r in c.said:
        ids |= ({r.id} if kind == "meaning" else sum_ids(r) if kind == "arithmetic"
                else world_ids(r.scene) if kind == "story" else IDS[kind](r))
    return ids | (hello_ids(c.opening) if c.opening else set()) | (
        hello_ids(c.closing) if c.closing else set()) | ({"geography:capital"} if c.capital else set())


def form_ids(r) -> set[str]:
    """What a form record says: its facts' predicates and its
    instruction's form, the instruction itself being a rule said."""
    asks = {"one_word": "ask:who", "full_sentence": "ask:yesno", "yes_no": "ask:yesno"}
    return {f"logic:{f.pred}" for f in r.facts} | {asks[r.form], "logic:rule"}


def relation_ids(r) -> set[str]:
    """What a relation record says: births, or each relation its facts,
    questions and answers name; its rule if it says it, that something is
    not known if an answer is so, and what it asks."""
    from nsm.core import relation
    answers = [relation.answer(r, q) for q in r.questions]
    said = ({f"kin:{f.what}" for f in r.facts if r.kind == "kin"}
            | {f"kin:{q.what}" for q in r.questions if q.kind == "kin_yesno"}
            | {f"kin:{a[0]}" for q, a in zip(r.questions, answers) if q.kind == "kin_ask" and a})
    return (said | ({"relation:born"} if r.kind == "born" else set())
            | ({"relation:rule"} if r.rule else set())
            | ({"relation:unknown"} if None in answers else set())
            | {RELATION_ASKS[q.kind] for q in r.questions})


SEQUENCE_ASKS = {"next": "ask:next", "at": "ask:place", "before": "ask:before_first",
                 "rule": "ask:rule", "odd": "ask:odd", "fixed": "ask:fixed"}


def sequence_ids(r) -> set[str]:
    """What a sequence record says: its kind, the family of its rule
    (of numbers), and what it asks."""
    from nsm.core import sequence
    rule = sequence.found(r)
    family = (rule[0] if r.kind == "numbers" else rule[0][0] if r.kind == "breaks" else "")
    return ({f"sequence:{r.kind}"} | ({f"sequence:{family}"} if family else set())
            | {SEQUENCE_ASKS[q.kind] for q in r.questions})


MIND_ASKS = {"where": "ask:where", "real": "ask:what", "look": "ask:look",
             "knows": "ask:knows", "thinks": "ask:thinks", "surprised": "ask:surprised",
             "was_surprised": "ask:surprised"}


def mind_ids(r) -> set[str]:
    """What a mind record says: its kind, the thing moved or the box's
    label, what it holds and what one tells is in it, its telling
    (sincere or a lie) if it has one, and what it asks."""
    from nsm.core import mind
    told = mind.telling(r)
    inside = {e.what for e in r.events if e.kind == "tell" and r.kind == "contents"}
    return ({f"mind:{r.kind}"} | {f"mind:{x}" for x in (r.thing, r.inside, *inside) if x}
            | {e.what for e in r.events if e.what in {"backpack", "suitcase"}}
            | ({"mind:told" if told == "sincere" else "mind:lie"} if told else set())
            | {MIND_ASKS[q.kind] for q in r.questions})


EPISODE_ASKS = {"why": "ask:why", "would": "ask:would", "would_done": "ask:would",
                "plan_if": "ask:plan_if", "how": "ask:how", "done": "ask:yesno",
                "easier": "ask:easier", "knew": "ask:knows", "gave_up": "ask:gave_up",
                "surprised": "ask:surprised", "first": "ask:order", "purpose": "ask:why"}


def episode_ids(r) -> set[str]:
    """What an episode says: its kind and errand, how it is told (the
    outcome first, the plan written to someone, the help told late), a
    goal given up, and what it asks."""
    told = {"first": r.first, "said": r.said, "late": r.late, "given_up": not r.reached}
    return ({f"episode:{r.kind}", f"episode:{r.errand}"}
            | {f"episode:{k}" for k, v in told.items() if v}
            | {EPISODE_ASKS[q.kind] for q in r.questions})


PREDICT_ASKS = {"fallen": "ask:how_many", "standing": "ask:how_many", "falls": "ask:yesno",
                "last": "ask:last", "way": "ask:way", "same": "ask:yesno", "turns": "ask:yesno",
                "days": "ask:how_many", "height": "ask:how_many", "within": "ask:yesno",
                "color": "ask:color", "shines": "ask:yesno", "until": "ask:how_many"}


def predict_ids(r) -> set[str]:
    """What a prediction record says: its kind, the way a domino is
    pushed, gears that jam, and what it asks."""
    from nsm.core import predict
    jam = r.kind == "gears" and predict.turning(r) is None
    way = ({"predict:right" if r.forward else "predict:left"} if r.kind == "dominoes"
           else set())
    return ({f"predict:{r.kind}"} | way | ({"predict:jam"} if jam else set())
            | {PREDICT_ASKS[q.kind] for q in r.questions})


STEPS_ASKS = {"start": "ask:first", "now": "ask:now", "before": "ask:order",
              "either": "ask:yesno", "which": "ask:tool", "purpose": "ask:why",
              "need": "ask:yesno", "end": "ask:minutes", "wait": "ask:wait", "first": "ask:who",
              "alone": "ask:alone", "left": "ask:undone", "did": "ask:yesno", "whose": "ask:who"}


def steps_ids(r) -> set[str]:
    """What a steps record says: its kind, its job, and what it asks."""
    return {f"steps:{r.kind}", f"steps:{r.task}"} | {STEPS_ASKS[q.kind] for q in r.questions}


ESTIMATE_ASKS = {"to": "round_to", "nearer": "nearer", "least": "edge", "most": "edge",
                 "estimate": "estimate", "about": "estimate", "check": "check", "exact": "exact",
                 "enough": "enough", "change": "change", "arrive": "arrive", "nearest": "nearest",
                 "product": "nearest", "units": "nearest"}


def estimate_ids(r) -> set[str]:
    """What an estimate record says: its kind, its rule if it says it,
    what a calculation works out, a trip's ride, the span whose units it
    asks, and what it asks."""
    return ({f"estimate:{r.kind}"} | ({"estimate:round_rule"} if r.rule else set())
            | ({f"estimate:{r.op}"} if r.kind == "calc" else set())
            | ({f"estimate:{r.ride}"} if r.ride else set())
            | {f"estimate:{q.fact}" for q in r.questions if q.fact}
            | {f"ask:{ESTIMATE_ASKS[q.kind]}" for q in r.questions})


PEOPLE_ASKS = {"oldest": "oldest", "youngest": "youngest", "older": "older",
               "born": "age_born", "later": "age_later", "ago": "age_ago", "does": "does",
               "job": "job", "talk": "talk", "who": "speaks", "help": "translate",
               "same": "same_place", "bigger": "more_people", "besides": "besides",
               "earlier": "began_first", "existed": "group_age", "start": "from_start",
               "boss": "boss", "manages": "manages", "above": "managers", "head": "top",
               "is_above": "manages_through", "same_boss": "same_boss",
               "age_wed": "age_wed", "age_child": "age_child", "span": "years_to_child",
               "between": "years_between", "first": "came_first",
               "trait": "trait", "act": "trait_act", "like": "trait_like", "is_trait": "yesno"}


def people_ids(r) -> set[str]:
    """What a people record says: its kind, the works it names, what a
    work does where it asks who does it; how places lie in each other
    and the rule where it says them, that something is not known if an
    answer is so; the groups besides the town; managing through others
    where it says so; the axis of the traits; and what it asks."""
    from nsm.core import people
    unknown = r.kind == "place" and any(people.answer(r, q) is None for q in r.questions)
    return ({f"people:{r.kind}"} | {f"people:{x.work}" for x in r.people if x.work}
            | {f"people:does_{q.what}" for q in r.questions if q.kind == "does"}
            | ({"people:nested", "relation:rule"} if r.rule and r.kind == "place" else set())
            | ({"people:chain"} if r.rule and r.kind == "boss" else set())
            | ({"relation:unknown"} if unknown else set())
            | {f"people:{x.what}" for x in r.groups if x.what != "town"}
            | {f"people:{people.axis(x.trait)}" for x in r.people if x.trait}
            | {f"ask:{PEOPLE_ASKS[q.kind]}" for q in r.questions})


PROPERNAME_ASKS = {"first": "ask:name", "surname": "ask:surname", "surname2": "ask:surname",
               "gender": "ask:gender", "swap": "ask:order", "son": "ask:surname",
               "daughter": "ask:surname"}


def propername_ids(r) -> set[str]:
    """What a proper-name record says: its kind, what was done in a case
    record, and what it asks: whom something was done to, a greeting, or
    a part of a name."""
    ids = {f"propername:{r.kind}"} | {f"propername:{f}" for f in r.frames}
    if r.kind == "case":
        return ids | {"ask:who"}
    if r.kind == "address":
        return ids | {"ask:greet"}
    return ids | {PROPERNAME_ASKS[q] for q in r.asked}


FIGURE_ASKS = {"meaning": "ask:what", "why": "ask:why", "yesno": "ask:yesno", "kind": "ask:which"}


def figure_ids(r) -> set[str]:
    """What a figure record says: its kind and figure, the image, the
    thing and the place, the opposite where its yes-no asks it, and what
    it asks, with the four kinds its kind question names."""
    from nsm.core import figure
    ids = ({"figure:kinds", f"figure:{r.kind}", f"figure:{r.figure}"}
           | set(FIGURE_ASKS.values()))
    ids |= {f"figure:{x}" for x in (r.image, r.place) if x}
    if r.kind == "like":
        ids.add(f"figure:{figure.LIKE[r.figure][0]}")
    if r.thing:
        ids.add(r.thing)
    if r.kind == "as" and not r.yes:
        ids.add(f"figure:{figure.OPPOSITE[r.figure]}")
    return ids


def game_ids(r) -> set[str]:
    """What a game record says: the game, its rules if it says them, how
    a square is named if an answer is one, and what it asks; a city
    chain, the cities named, the rules if it says them, what it asks; a
    pebble game the same."""
    from nsm.core import chain, pebbles
    from nsm.core.game import asks_square
    if isinstance(r, chain.Chain):
        return ({"game:cities"} | ({"game:chain_rules"} if r.rule else set())
                | {f"ask:{kind}" for kind in chain.asked(r)})
    if isinstance(r, pebbles.Record):
        return ({"game:pebbles"} | ({"game:pebble_rules"} if r.rule else set())
                | {f"ask:{kind}" for kind in pebbles.asked(r)})
    return ({"game:tictactoe"} | ({"game:rules"} if r.rule else set())
            | ({"game:cells"} if asks_square(r) else set())
            | {f"ask:{q.kind}" for q in r.questions})


def program_ids(p) -> set[str]:
    """What a program record says: its shape, its domain, what it asks."""
    from nsm.core.program import ASKS
    return ({f"program:{p.shape}", f"program:{p.domain}"}
            | {f"ask:{kind}" for kind in ASKS[p.shape]})


def measure_ids(r) -> set[str]:
    """What a measure record says: its things, the comparisons or the
    shapes, and what it asks."""
    asks = {"which": "ask:more", "most": "ask:most", "yesno": "ask:yesno",
            "corners": "ask:how_many", "shape": "ask:which", "has": "ask:yesno"}
    ids = {asks[q.kind] for q in r.questions}
    for f in r.facts:
        ids |= {f"measure:{f.a}"} if f.word == "shape" else {f.a, f.b, f"measure:{f.word}"}
    return ids


def science_ids(r) -> set[str]:
    """What a science record says: its things, what they are or are made
    of, the rules, and what it asks."""
    from nsm.core.science import BEHAVES
    ids = {f"ask:{q.kind}" for q in r.questions}
    for f in r.facts:
        if f.thing:
            ids |= {f.thing, f"science:{f.kind}"}
        if f.kind in ("made_of", "trait"):
            ids.add(f"science:{f.what}")
        if f.kind == "behaves":
            ids |= {f"science:{f.what}", f"science:{BEHAVES[f.what]}"}
    return ids


@dataclass
class Audit:
    """The coupling audit of docs/proposals/expansion.md §4."""

    said: list[str]                          # cards the scenes say
    one_pack: list[str]                      # said by scenarios of one pack only
    matrix: dict[tuple[str, str], int]       # (area, area) → scenarios outside the first's home
    entry: dict[str, int]                    # area → lowest level it is said at
    held: dict[str, list[str]]               # area → partners entering at ≤ its level
    gaps: dict[str, list[str]]               # unsaid card → said cards that need it
    home: dict[str, list[str]]               # area → the packs that say most of its cards


def audit(concepts: Concepts, use: Usage) -> Audit:
    said = [c for c in concepts.cards if use.scenes[c]]
    one_pack = sorted(c for c in said if len(use.packs[c]) < 2)
    # an area's home packs say the most of its cards («figure» for
    # figurative); a partner holds it only through a scenario of another
    # pack, or a record type written for the area holds it to every area
    # it names (retrospective 2 G)
    packs_of: dict[str, Counter] = defaultdict(Counter)
    for c in said:
        packs_of[concepts.cards[c].area].update(use.packs[c])
    home = {a: sorted(p for p, n in packs.items() if n == max(packs.values()))
            for a, packs in packs_of.items()}
    matrix: Counter = Counter()
    for name, items in use.by_scenario.items():
        areas = sorted({concepts.area_of(i) for i in items} - {""})
        for a in areas:
            if use.pack_of.get(name) in home.get(a, ()):
                continue
            for b in areas:
                if a != b:
                    matrix[a, b] += 1
    entry: dict[str, int] = {}
    for c in said:
        area = concepts.cards[c].area
        entry[area] = min(entry.get(area, 99), concepts.levels[c])
    held = {a: sorted(b for b in entry if b != a and matrix[a, b] and entry[b] <= entry[a])
            for a in entry}
    # what the said cards stand on that nothing says yet, all the way down
    gaps: dict[str, set[str]] = defaultdict(set)
    for c in said:
        stack, seen = list(concepts.cards[c].needs), set()
        while stack:
            need = stack.pop()
            if need in seen or need not in concepts.cards:
                continue
            seen.add(need)
            if not use.scenes[need]:
                gaps[need].add(c)
            stack += concepts.cards[need].needs
    return Audit(said, one_pack, dict(matrix), entry, held,
                 {k: sorted(v) for k, v in sorted(gaps.items())}, home)


K = 50          # a concept said fewer times is dropped (docs/proposals/expansion.md §3)
RELEASE = ROOT.parent.parent / "datasets"
SUFFIXES = ("", "s", "es", "d", "ed", "ing", "er", "ers", "'s")
PLURALS = {"child": "children", "man": "men", "woman": "women", "tooth": "teeth",
           "foot": "feet", "leaf": "leaves", "knife": "knives", "wife": "wives"}
AUXILIARIES = {"had", "has", "have", "was", "were", "is", "are", "been", "be", "will",
               "would", "did", "does", "do", "not", "to", "a", "an", "the", "one's"}


def forms(word: str, verbs: dict[str, set[str]] | None = None) -> set[str]:
    """The forms of an English word: the regular ones ("cows", "danced",
    "carried", "hugged", the "favor" the texts spell) and those of the
    language's verbs ("sat", "hid") and a few plurals ("children"). A
    count by them is a lower bound: a form nothing here gives is missed."""
    found = {w + s for w in {word, word.replace("our", "or")} for s in SUFFIXES}
    if word.endswith("e"):
        found |= {word[:-1] + s for s in ("ing", "ed", "er")}
    if word.endswith("y"):
        found |= {word[:-1] + s for s in ("ies", "ied", "ier")}
    if re.fullmatch(r"[a-z]*[^aeiou][aeiou][bdgmnpt]", word):
        found |= {word + word[-1] + s for s in ("ed", "ing", "er")}
    return found | (verbs or {}).get(word, set()) | ({PLURALS[word]} if word in PLURALS else set())


def release_counts(code: str = "en") -> Counter:
    """Train records of the release, definitions left out, that say each
    defined card: every word of its definition's `word` (an English verb
    without «to») or of one of its `also`, in a regular form. The k ≈ 50
    count of docs/proposals/expansion.md §3, read from what ships."""
    from nsm.core import meaning
    from nsm.core.realize import Language
    path = RELEASE / code / "records.yaml"
    if not path.exists():
        return Counter()
    # Index once. Each definition used to scan the entire training split.
    by_word: dict[str, set[int]] = defaultdict(set)
    total = 0
    for chunk in path.read_text(encoding="utf-8").split("\n- type: ")[1:]:
        kind, _, rest = chunk.partition("\n")
        if kind != "meaning" and "\n  split: train\n" in "\n" + rest:
            for word in set(re.findall(r"[a-z']+", rest.lower())):
                by_word[word].add(total)
            total += 1
    # a verb's other forms, past the words of its base: "sit" → "sat"
    # from «sat down», «had sat down»
    verbs: dict[str, set[str]] = defaultdict(set)
    for table in Language.load(code).verbs.values():
        base = re.findall(r"[a-z']+", str(table.get("inf") or table.get("base") or "").lower())
        said = " ".join(str(v) for f in table.values()
                        for v in (f.values() if isinstance(f, dict) else [f])).lower()
        if base:
            verbs[base[0]] |= set(re.findall(r"[a-z']+", said)) - set(base) - AUXILIARIES
    counts: Counter = Counter()
    for e in meaning.entries(code):
        # a phrase by all its words but the function words: "to say
        # goodbye" by "said" and "goodbye", "to return a favour" by
        # "returned" and "favor"
        matches: set[int] = set()
        for phrase in (e.word, *e.also):
            words = [p for p in re.findall(r"[a-z']+", phrase.lower()) if p not in AUXILIARIES]
            if not words:  # every record contains all zero required words
                counts[e.id] = total
                break
            hits = [set().union(*(by_word.get(f, ()) for f in forms(p, verbs))) for p in words]
            matches.update(set.intersection(*hits))
        else:
            counts[e.id] = len(matches)
    return counts


# what a record of each one-pass type says (`nsm.core.kinds.ONE_PASS`)
IDS = {"clock": clock_ids, "calendar": calendar_ids, "explain": explain_ids, "science": science_ids,
       "measure": measure_ids, "geography": geography_ids, "history": history_ids, "grid": grid_ids,
       "shape": shape_ids, "numbers": number_ids, "logic": logic_ids, "relation": relation_ids,
       "sequence": sequence_ids, "mind": mind_ids, "episode": episode_ids, "predict": predict_ids, "steps": steps_ids,
       "estimate": estimate_ids, "people": people_ids, "propername": propername_ids,
       "figure": figure_ids, "game": game_ids, "program": program_ids, "spelling": spelling_ids,
       "unknown": unknown_ids, "followup": followup_ids, "form": form_ids,
       "symbolic": symbolic_ids, "hello": hello_ids, "known": known_ids, "about": about_ids,
       "conversation": conversation_ids, "translate": translate_ids, "pretend": pretend_ids, "transfer": transfer_ids,
       "application": application_ids, "vocabulary": vocabulary_ids, "access": lambda r: set(r.ids),
        "instruct": instruct_ids, "structured": structured_ids}
