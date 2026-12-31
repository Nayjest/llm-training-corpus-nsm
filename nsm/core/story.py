"""Scenes as a sequence of propositions — not tied to any language.

A scenario is described in a pack (`core/packs/*.yaml`): who is in the
scene, what the world starts with, which actions happen. The actions
live there too — with preconditions, effects on the state and what
follows from them. A step whose precondition does not hold simply does
not happen. A scenario may give a goal instead of steps: then the
shortest way there through its actions is the plot (`goals.py`).

All this becomes text in a language in `realize.py`. Here — only content.

    from nsm.core.story import Library, generate
    scene = generate(Library.load(), rng, "hide_find")
"""

from __future__ import annotations

import hashlib
import random
import re
import zlib
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

from nsm.core import goals, yamlio
from nsm.core.plan import Action, World, laws, read_packs, scenario_needs

ROOT = Path(__file__).resolve().parent
OBJECTS = ROOT / "objects.yaml"
PEOPLE_IN_LANGUAGE = 50          # how many names each language has
# where one thing is relative to another: «у коробці», «на полиці», «під
# ліжком»; an object's classes say which of them it affords
RELATIONS = ("in", "on", "under")
SIZES = ("big", "small")        # any thing has one; colours depend on the thing
# parts of the day a step can be anchored to, in their order: «Вранці …»;
# after the evening comes the morning of the next day: «Наступного ранку …»
# parts of the day a step may be anchored to, in their order; midnight is
# the New Year's (pack «holidays»)
DAYS = ("morning", "afternoon", "evening", "midnight", "next_morning")
# a step told after the next one, though it happened first: «Перед тим …»
BEFORE = "before"
# how often a scene asks what its text does not say: below the share of
# such questions the text does answer, so «Невідомо» stays the rarer answer
UNKNOWN_COLOR = 0.03
# the share of stories whose need of the body was met that ask about it
# at the end: about as many as end with the need still there (`nsm.guess`)
SETTLED = 0.6
TOO = "_too"                    # «теж хотіла»: a line that echoes another, said after it
NEXT = 0.25                      # "what happened after that", where the text order would answer it too
# "how does X feel" after a happy ending: there are more of them than sad
# ones (7,585 to 4,390 in en), so asking each one would make «happy» the
# safe guess; asked this often, the two answers come about equally
HAPPY_ASKED = 0.6
# "does she know where it is" where she does: most stories end with the
# thing found or told (2,071 to 312), so «так» to «чи знає» would be the
# safe guess; asked this often, it is two to one
KNOWN_ASKED = 0.3
# questions a story asks at most: eleven frames after one story repeat
# more than they teach («why», «why», «is it true», «is it true»…)
ASKED = 4
# "how does X feel" whose feeling the text gives a cause for is followed
# by its "why": asked bare, «Чому?», as a chat asks it, this share of
# the time, else in full, «Чому Оля почувається погано?»
WHY_BARE = 0.5
# other follow-ups asked bare, each where its question can follow: the
# next event after "what happened next" («А потім?»), when of the event
# just told («А коли?»), where of a second thing after "where is it"
# («А книжка?»); each this share of the time, the full question else
FOLLOW_UP = 0.5
# who in a family a person may be, called by that word as by a name:
# «Мама дала Тарасові грушу», "Mom gave Tom a pear" (names.yaml, `role`)
FAMILY = ("mother", "father", "grandmother", "grandfather")
# what someone does for others, called by that word as well: «Лікар дав
# Тарасові таблетку». A doctor is a man or a woman: names.yaml may give a
# role two words, «лікар» and «лікарка», and the scene draws which one
WORK = ("doctor", "teacher", "cook", "driver", "seller", "boss")
# who lives next door, called by the word as well: «Сусідка дала Тарасові
# парасолю» — a grown-up who is neither family nor at work; a man's word
# and a woman's, like `WORK`
NEIGHBOUR = "neighbour"
# how often a scenario's `adult` role is one of the family, not a child
ADULT = 0.4


class Concept(str, Enum):
    """What kind of participant this is — the language picks the word."""

    PERSON = "person"
    THING = "thing"
    TOY = "toy"                   # a ball, a doll: a gift, a kind, a game — not one of plain things
    FOOD = "food"
    DRINK = "drink"
    CLOTHES = "clothes"
    HOME = "home"
    PEOPLE = "people"
    CONTAINER = "container"
    FURNITURE = "furniture"
    GAME = "game"                 # what children play: grammar `games` (core/group.py)
    DISH = "dish"                 # what a cook makes: soup
    MEDICINE = "medicine"         # what a doctor gives: a pill
    SKILL = "skill"               # what one learns to do: grammar `skills`, «читати»
    ANIMAL = "animal"             # a pet: told by its word, even once it has a name
    FEED = "feed"                 # what a pet eats: fish, meat
    SEED = "seed"                 # what one plants: a flower grows out of it
    MATTER = "matter"             # what shows how things behave: an icicle, a kettle, a glass, a pebble
    MONEY = "money"               # what one pays with in a shop: «гривня», "dollar"
    HOMEMADE = "homemade"         # what a neighbour gives for a favour: a jar of jam, a pie
    NAME = "name"                 # a pet's name, given in the story: grammar `pet_names`, «Вусик»
    ORG = "org"                   # an organization's name: grammar `org_names`, «Соняшник»


@dataclass(frozen=True, slots=True)
class Entity:
    """A scene participant: reference key + concept + which one.

    A person is told apart by `name_index`, a thing by `object` — an id
    from `objects.yaml` that every language names in its own word.
    """

    key: str
    concept: Concept
    name_index: int = 0
    object: str = ""
    trait: str = ""               # what tells it apart: red, big
    alike: bool = False           # another participant is the same kind of thing


@dataclass(frozen=True, slots=True)
class Prop:
    """One proposition: predicate, arguments by role, link to the previous."""

    pred: str
    args: dict[str, Entity] = field(default_factory=dict)
    link: str = ""
    tense: str = "past"
    action: str = ""              # action that produced it (empty: opening)
    because: str = ""             # cause predicate declared by the action
    obvious: bool = False         # follows from the action's meaning alone
    count: int = 0                # how many things it is about: «дала дві груші»
    rel: str = ""                 # in / on / under the `place`: «на полиці»
    moment: int = 0               # when it happened: a step, and the states it brings
    day: str = ""                 # the part of the day, once the text has said one
    state: bool = False           # how someone was, not what happened (`Action.state`)
    timed: bool = field(default=False, repr=False) # its words say when: «повечеряла» (`Action.timed`)

    def arg(self, role: str) -> Entity:
        return self.args[role]


class Ask(str, Enum):
    WHY = "why"
    WHERE = "where"
    WHO = "who"
    YESNO = "yesno"
    FEEL = "feel"
    HOW_MANY = "how_many"
    MORE = "more"
    WHICH = "which"
    COLOR = "color"
    BIGGER = "bigger"
    WHEN = "when"
    ORDER = "order"
    FIRST = "first"
    WHAT = "what"
    NEXT = "next"
    GREETED = "greeted"          # a talk: who said hello first (core/talk.py)
    NAME = "name"                # what the pet is called: «Як звати кота? — Вусик.»


@dataclass(frozen=True, slots=True)
class Question:
    """A question about the scene and the answer the scene itself knows."""

    kind: Ask
    about: Prop
    cause: Prop | None = None
    entity: Entity | None = None
    yes: bool = True
    good: bool = True
    chain: tuple = ()             # where: (rel, entity) outward — «у коробці на полиці»
    other: Prop | None = None     # order: the second event to tell apart in time;
                                  # where: the act that put a garment on its holder
    bare: bool = False            # why: asked bare, «Чому?», right after the
                                  # question it follows up: «Як почувається Оля?»
    alike: bool = False           # where, asked bare: the other of two things of
                                  # one kind, which it may call «друга»
    priority: bool = field(default=False, repr=False)  # keep through the question cap


@dataclass(slots=True)
class Scene:
    """A finished scene: a chain of propositions and questions about it."""

    pattern: str
    props: list[Prop] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)
    first: dict[str, str] | None = None     # thing → who had it before the first step
    # `repr(props)` while the questions are drawn: the props are final
    # then, and every draw of the scene's own (`_draw`) is seeded by them
    said: str = field(default="", repr=False, compare=False)
    # every fact of the world, said or not, and the first moment it held:
    # («wants», B, X) from the start. What the text may add of it beside
    # a thing — «…, яку так довго шукала» — is `core/details.py`
    since: dict[tuple[str, ...], int] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class Scenario:
    """A pack scenario: who, what the world starts with, which actions."""

    id: str
    pack: str
    people: list[str]
    things: dict[str, str]
    start: list[list[str]]
    opening: list[dict]
    steps: list[dict]
    vary: list[dict]             # branches: {on: fact(s), off: fact(s)}
    after: str = ""              # sequel: that scenario's end is our start
    numbers: dict = field(default_factory=dict)   # {N: [2, 10], M: [1, N-1]}
    relations: dict = field(default_factory=dict)  # {R1: P1}: one P1 affords
    traits: dict = field(default_factory=dict)     # {X1: color, X2: size}
    needs: list = field(default_factory=list)      # actions; a goal's plot uses only these
    goal: list = field(default_factory=list)       # facts the plot must reach: [[at, X, B]]
    one_of: list = field(default_factory=list)     # starts, one drawn: [[[high, X]], [[at, X, A]]]
    cast: dict = field(default_factory=dict)       # {G: [grandmother, grandfather]}: always
    adult: dict = field(default_factory=dict)      # {A: [mother, father]}: `ADULT` of scenes
    langs: list = field(default_factory=list)      # told only in these: one calendar's holiday
    genders: dict = field(default_factory=dict)    # {W: f}; {B: A}: the other gender than A's
    asks: str = ""                                 # a step one branch takes, asked in each
    # its people are children, with no parent among them to say so: no
    # adult way of naming them («monsieur Wassermann» put out his shoes)
    children: bool = False

    @classmethod
    def of(cls, r: dict) -> Scenario:
        return cls(r["scenario"], r.get("pack", ""), r["people"],
                   r.get("things") or {}, r.get("start", []),
                   r.get("opening", []), r.get("steps", []), r.get("vary", []),
                   r.get("after", ""), r.get("numbers") or {}, r.get("relations") or {},
                   r.get("traits") or {}, scenario_needs(r), r.get("goal") or [],
                   r.get("one_of") or [], r.get("cast") or {}, r.get("adult") or {},
                   r.get("langs") or [], r.get("genders") or {}, r.get("asks", ""),
                   bool(r.get("children")))


@dataclass(slots=True)
class Library:
    """Loaded packs: actions and available scenarios."""

    actions: dict
    scenarios: dict[str, Scenario]
    packs: list[str]
    objects: dict[str, list[str]] = field(default_factory=dict)   # class → object ids
    generic: frozenset[str] = frozenset()      # placeholders: «річ», "thing"
    kinds: dict[str, str] = field(default_factory=dict)   # object → its first class
    colors: dict[str, list[str]] = field(default_factory=dict)   # object → colours it has
    parent: dict[str, str] = field(default_factory=dict)  # object → what it is a kind of
    unavailable: dict[str, str] = field(default_factory=dict)  # scenario → dependency path

    @classmethod
    def load(cls, packs: list[str] | None = None) -> Library:
        unavailable = {}
        actions, records, chosen = read_packs(packs, unavailable=unavailable)
        objects: dict[str, list[str]] = {}
        records_of_objects = yamlio.loads(OBJECTS.read_text(encoding="utf-8"))
        for record in records_of_objects:
            for semantic_class in record["classes"]:
                objects.setdefault(semantic_class, []).append(record["object"])
        generic = frozenset(r["object"] for r in records_of_objects if r.get("generic"))
        kinds = {r["object"]: r["classes"][0] for r in records_of_objects}
        colors = {r["object"]: r["colors"] for r in records_of_objects if r.get("colors")}
        # two of a kind can differ in colour only if the kind has two colours
        objects["colored"] = [o for o, c in colors.items() if len(c) > 1]
        parent = {r["object"]: r["kind"] for r in records_of_objects if r.get("kind")}
        library = cls(actions, {r["scenario"]: Scenario.of(r) for r in records}, chosen,
                      objects, generic, kinds, colors, parent, unavailable)
        # a pear is of class `fruit` too, so a scenario can ask for a fruit
        for obj in parent:
            for kind in library.ancestors(obj):
                if obj not in generic and obj not in objects.setdefault(kind, []):
                    objects[kind].append(obj)
        return library

    def chain(self, name: str) -> list[Scenario]:
        """A scenario with all its predecessors, in the order they happen."""
        parts = [self.scenarios[name]]
        while parts[-1].after:
            parts.append(self.scenarios[parts[-1].after])
        parts.reverse()
        return parts

    def ancestors(self, obj: str) -> list[str]:
        """What a thing is a kind of, nearest first: pear → fruit → food."""
        chain: list[str] = []
        while (obj := self.parent.get(obj, "")) and obj not in chain:
            chain.append(obj)
        return chain

    def of_class(self, kind: str | list[str], rng: random.Random) -> list[str]:
        """Objects a scenario's class asks for: one class, a union picked
        evenly (`thing_or_food`: a thing half the time), or a list — all of
        its classes at once (`[food, countable]`: food that can be counted),
        a union first in it included."""
        classes = kind if isinstance(kind, list) else [kind]
        if classes[0] in _UNIONS:
            classes = [rng.choice(_UNIONS[classes[0]]), *classes[1:]]
        return [o for o in self.objects[classes[0]]
                if all(o in self.objects[c] for c in classes[1:])]

    def affords(self, obj: str) -> list[str]:
        """Relations a thing can have to this object: a box `in` and `on`."""
        return [r for r in RELATIONS if obj in self.objects.get(r, ())]

# a scenario's class that stands for "either of these"
_UNIONS = {"thing_or_food": ["thing", "food"],
           "container_or_furniture": ["container", "furniture"],
           "vegetable_or_toy": ["vegetable", "toy"]}


def _cast_entities(chain: list[Scenario], library: Library, rng: random.Random,
                   objects: frozenset[str] | None = None) -> dict[str, Entity]:
    """Participants for the whole chain: shared keys, same people in sequels.

    Two things of one class get different objects («м'яч» and «книжка»),
    as long as the class has any left; two crowds may both be «люди».
    A placeholder («річ») is left out; `objects` narrows the choice
    instead (a dictionary record keeps to the words its lexicon knows,
    placeholders included), unless nothing of the class is left.
    A thing named instead of a class (`X2: X1`) is the same kind of
    thing: two balls, told apart by their `traits`.
    """
    people: list[str] = []
    things: dict[str, str] = {}
    traits: dict[str, str] = {}
    genders: dict[str, str] = {}
    for scenario in chain:
        people += [k for k in scenario.people if k not in people]
        things |= scenario.things
        traits |= scenario.traits
        genders |= scenario.genders
    names = rng.sample(range(PEOPLE_IN_LANGUAGE), len(people))
    if genders:
        names = _gendered(people, names, genders, rng)
    cast = {key: Entity(key, Concept.PERSON, index)
            for key, index in zip(people, names)}
    used: set[str] = set()
    for key, kind in things.items():
        if isinstance(kind, str) and kind in cast:          # `X2: X1`
            chosen = cast[kind].object
        else:
            everything = library.of_class(kind, rng)
            pool = ([o for o in everything if o in objects] if objects else
                    [o for o in everything if o not in library.generic]) or everything
            fresh = [o for o in pool if o not in used] or pool
            chosen = rng.choice(fresh)
        cast[key] = Entity(key, Concept(library.kinds[chosen]), object=chosen)
        used.add(chosen)
    kinds = Counter(cast[key].object for key in things)
    for key, trait in _traits(traits, cast, library, rng).items():
        cast[key] = replace(cast[key], trait=trait, alike=kinds[cast[key].object] > 1)
    return _roles(chain, cast, rng)


def _gendered(people: list[str], names: list[int], genders: dict[str, str],
              rng: random.Random) -> list[int]:
    """Names of the genders a scenario asks for: `m`, `f`, or an earlier
    person's key for the other gender than theirs — a couple is a man and
    a woman, whichever of them asks. In every language a name of an even
    index is a man's and of an odd one a woman's (`audit` checks it)."""
    names = list(names)
    for i, key in enumerate(people):
        want = genders.get(key)
        if want is None:
            continue
        parity = {"m": 0, "f": 1}.get(want)
        if parity is None:
            parity = 1 - names[people.index(want)] % 2
        if names[i] % 2 != parity:
            names[i] = rng.choice([n for n in range(parity, PEOPLE_IN_LANGUAGE, 2)
                                   if n not in names])
    return names


def _roles(chain: list[Scenario], cast: dict[str, Entity],
           rng: random.Random) -> dict[str, Entity]:
    """One of the family, of `WORK` or a neighbour instead of a child: always for a
    `cast` role, for an `adult` one in `ADULT` of the scenes. Called by
    the word, as by a name: «мама», «дідусь», «лікарка»; two of them are
    two different people. Which of a role's words — a man or a woman —
    is `name_index`. A scenario with neither draws nothing here."""
    taken: set[str] = set()
    for scenario in chain:
        roles = [(key, kin, True) for key, kin in scenario.cast.items()]
        roles += [(key, kin, False) for key, kin in scenario.adult.items()]
        for key, kin, always in roles:
            if always or rng.random() < ADULT:
                who = rng.choice([k for k in kin if k not in taken] or kin)
                which = rng.randrange(2) if who in (*WORK, NEIGHBOUR) else 0
                cast[key] = Entity(key, Concept.PERSON, which, object=who)
                taken.add(who)
    return cast


def _traits(spec: dict[str, str], cast: dict[str, Entity], library: Library,
            rng: random.Random) -> dict[str, str]:
    """Draw a colour the thing comes in, or a size. Two of a kind get
    different ones — a red ball and a blue ball — so the adjective alone
    says which is meant. A thing with no colours (bread) gets none.
    `color_or_size` is one of the two for the whole scene, half and half:
    one scenario, where two told the same story by colour and by size."""
    drawn: dict[str, str] = {}
    either = ""
    for key, kind in spec.items():
        obj = cast[key].object
        if kind == "color_or_size":
            either = either or rng.choice(("color", "size"))
            kind = either
        values = SIZES if kind == "size" else library.colors.get(obj, [])
        taken = {value for k, value in drawn.items() if cast[k].object == obj}
        if free := [v for v in values if v not in taken]:
            drawn[key] = rng.choice(free)
    return drawn


def _numbers(spec: dict, rng: random.Random) -> dict[str, int]:
    """Draw a scenario's numbers in order; a bound may use earlier ones:
    `{N: [2, 10], M: [1, N-1]}` — M is less than N."""
    values: dict[str, int] = {}
    for name, (low, high) in spec.items():
        values[name] = rng.randint(_value(low, values), _value(high, values))
    return values


def _value(expr, values: dict[str, int]) -> int:
    """`3`, `N`, `N-1`, `10-N+M`: a number, a drawn name, sums of them."""
    total, sign = 0, 1
    for token in re.findall(r"[+-]|\w+", str(expr)):
        if token in "+-":
            sign = 1 if token == "+" else -1
            continue
        total += sign * (int(token) if token.isdigit() else values[token])
        sign = 1
    return total


def _relations(chain: list[Scenario], cast: dict[str, Entity], library: Library,
               rng: random.Random) -> dict[str, str]:
    """Draw each relation variable from what its object affords: `R1: P1`
    with P1 a shelf is `on`, with P1 a bed `on` or `under`."""
    return {name: rng.choice(library.affords(cast[key].object))
            for scenario in chain for name, key in scenario.relations.items()}


def _prop(pred: str, spec: dict, cast: dict[str, Entity], link: str = "",
          tense: str = "past", action: str = "", because: str = "",
          obvious: bool = False, count: int = 0, rel: str = "",
          moment: int = 0, day: str = "", state: bool = False, timed: bool = False) -> Prop:
    args = {role: cast[key] for role, key in spec.items() if key in cast}
    return Prop(pred, args, link, tense, action, because, obvious, count, rel, moment, day,
                state, timed)


def shown_traits(props) -> frozenset[str]:
    """What things a text shows with what traits: «book:green» — the
    release keeps such records out of train where they are held out."""
    return frozenset(f"{e.object}:{e.trait}" for p in props
                     for e in p.args.values() if e.trait)


def seeded(*where) -> random.Random:
    """The draws of one record: from the seed and the record's place, not
    from where the record before it stopped. A record that takes one draw
    more or less leaves the others as they were. A string seed is hashed
    by SHA-512, so PYTHONHASHSEED does not change it."""
    return random.Random("/".join(map(str, where)))


def pick(key: str, names: list[str]) -> str:
    """One of `names`: the one whose hash with `key` is the highest. Each
    is as likely; a name more takes about one key in k + 1, and every
    other key keeps its name."""
    return max(names, key=lambda name: hashlib.blake2b(f"{key}/{name}".encode(),
                                                       digest_size=8).digest())


def _draw_chain(library: Library, rng: random.Random, names: list[str]
                ) -> tuple[list[Scenario], random.Random]:
    """One token picks a scenario and seeds its private random stream."""
    token = rng.getrandbits(64)
    name = pick(str(token), names)
    return library.chain(name), seeded(token, name)


def scene_of(library: Library, rng: random.Random, names: list[str]) -> Scene:
    """Draw a story with its usual questions."""
    return run(library, *_draw_chain(library, rng, names))


def narrative_of(library: Library, rng: random.Random, names: list[str]) -> Scene:
    """Draw the same story for a caller that writes its own questions."""
    scene, _, _ = simulate(library, *_draw_chain(library, rng, names))
    return scene


def generate(library: Library, rng: random.Random, only: str = "") -> Scene:
    """Run a scenario together with what precedes it and build the scene.

    `after` gives composition: the end of one scenario becomes the start
    of another, so existing parts make longer stories with no new words.
    """
    return run(library, library.chain(only or rng.choice(list(library.scenarios))), rng)


def simulate(library: Library, chain: list[Scenario], rng: random.Random,
             objects: frozenset[str] | None = None) -> tuple[Scene, World, dict[str, Entity]]:
    """Play the whole narrative. Keep the final world and cast for question writers."""
    cast = _cast_entities(chain, library, rng, objects)
    relations = _relations(chain, cast, library, rng)
    world = World()
    scene = Scene(chain[-1].id)
    for part in chain:
        _play(part, library, world, cast, scene, rng, relations)
    return scene, world, cast


def run(library: Library, chain: list[Scenario], rng: random.Random,
        objects: frozenset[str] | None = None, unknown: bool = True,
        details: bool = True) -> Scene:
    """Execute a chain of scenarios — including ones assembled on the fly.

    Dictionary patterns build a throw-away scenario around a single action
    to show a word in use, so this must not be limited to scenarios that
    live in a pack. They pass `unknown=False`: a dictionary record keeps
    to the words of its lexicon, and «Невідомо» is not one of them. They
    pass `details=False` too: no fact goes unsaid beside a thing there
    («…, яку так довго шукала» is not a word of the lexicon), so the
    scene keeps no `since`.
    """
    scene, world, cast = simulate(library, chain, rng, objects)
    scene.said = repr(scene.props)
    candidates = question_candidates(library, chain[-1], scene, world, cast, rng, unknown)
    scene.questions = select_questions(scene, candidates)
    scene.said = ""                     # a caller may change the props (`examples`)
    if not details:
        scene.since = {}
    return scene


def question_candidates(library: Library, scenario: Scenario, scene: Scene, world: World,
                        cast: dict[str, Entity], rng: random.Random,
                        unknown: bool = True) -> list[Question]:
    """Write the questions a simulation supports, before selecting a short list."""
    spatial = _spatial(scene, world, cast, library)
    # «Хто залишив гроші собі?» beside «Чи залишила Оля гроші собі?» asks
    # the same step twice: the branch's question stays
    branch = _branch(scenario, library, scene, cast)
    asked = [q for q in _questions(scene, world, cast)
             if not (branch and q.kind is Ask.WHO and q.about.action == scenario.asks)] + branch
    # a true «чи правда, що слива під столом» says all a one-step «де
    # слива» or a «що під столом? — слива» would, and «чи правда, що
    # слива в Олі» all «де слива? — В Олі»: keep the yes-no
    told = {_fact(q) for q in asked + spatial if q.kind is Ask.YESNO and q.yes} - {None}
    asked = [q for q in asked if not (q.kind is Ask.WHERE and _fact(q) in told)]
    spatial = [q for q in spatial if not (q.kind is Ask.WHAT and _fact(q) in told)]
    found = _followed(asked + _in_all(world, cast, library) + _timeline(scene, world, cast, rng)
                      + _kinds(scene, library, cast, rng)
                      + spatial + (_unknown(scene, world, cast, library) if unknown else []))
    # a story with nothing else to ask, a routine of one person told with
    # one time word («Увечері Оля повечеряла…»), asks what happened next
    if found:
        return found
    following = _next(scene, [p for p in scene.props if p.action], None, every=True)
    # A single action has no successor. Keep the question about a met
    # need when dropping it would leave the story without an answer.
    return following or _body(scene, world, required=True)


def _branch(scenario: Scenario, library: Library, scene: Scene,
            cast: dict[str, Entity]) -> list[Question]:
    """Whether the story took the step one branch takes (`asks`): asked in
    every branch, so the answer is in the text. Each branch's own "why"
    names its step, and its question alone gives the answer: «Чому Оля
    віддала гаманець із грошима й попросила вибачення? — Бо її мучило
    сумління» (retrospective 2 E5); «Чи правда, що Оля залишила гроші
    собі?» is «так» in one branch and «ні» in the other."""
    if not scenario.asks:
        return []
    taken = next((p for p in scene.props if p.action == scenario.asks), None)
    if taken is None:
        step = next(s for s in scenario.steps if s["action"] == scenario.asks)
        action = library.actions[scenario.asks]
        taken = _prop(action.say, {role: key for role, key in step.items() if role != "action"},
                      cast, action=action.id)
        return [Question(Ask.YESNO, replace(taken, link=""), yes=False)]
    return [Question(Ask.YESNO, replace(taken, link=""), yes=True)]


def _play(scenario: Scenario, library: Library, world: World,
          cast: dict[str, Entity], scene: Scene, rng: random.Random,
          relations: dict[str, str]) -> None:
    """Play one scenario in an existing world, appending to the scene.
    A relation variable (`R1`) stands for the relation drawn for it
    wherever it appears: in start facts, opening lines and steps."""
    numbers = _numbers(scenario.numbers, rng)
    world.facts |= {tuple(relations.get(p, p) for p in f)
                    for f in scenario.start if f[0] != "count"}
    for _, thing, holder, amount in (f for f in scenario.start if f[0] == "count"):
        world.put(thing, holder, _value(amount, numbers))
    if scenario.one_of:
        world.facts |= _facts(rng.choice(scenario.one_of))
    # optional facts give branches: a step whose precondition does not
    # hold simply will not happen, and an opening line with `when` is
    # not said
    for branch in scenario.vary:
        if rng.random() >= 0.5:
            continue
        world.facts |= _facts(branch.get("on", []))
        world.facts -= _facts(branch.get("off", []))
    steps = scenario.steps
    if scenario.goal:
        steps = plot(scenario, library, world, rng, relations)
        # a goal's opening says only what the plot turns on: no «Оксана
        # була добра» when nobody ever asks her for anything
        needed = {tuple(relations.get(p, p) for p in Action._bind_one(f, step))
                  for step in steps for f in library.actions[step["action"]].requires}
    else:
        needed = None

    # The first line introduces the thing, and lines with a connector
    # («тому», «після цього») lean on the previous one — they must stay
    # put. The rest can be shuffled, which gives a text variant for free.
    # A line about no one — the season, the weather — stays with the
    # first: «Було літо. Надворі було спекотно.», and so does a line that
    # introduces a pet before it wants anything: «У Тараса був пес»
    linked = next((i for i, line in enumerate(scenario.opening) if line.get("link")),
                  len(scenario.opening))
    head = scenario.opening[:linked]
    # two people told alike open it in either order: «В Олі було три
    # груші, а в Петра — п'ять» or Петро first, so who comes first in the
    # text says nothing of who gives, has more or acts (`nsm.guess`). Only
    # two lines of one predicate alike, neither said on a condition, whose
    # common participant, if any, is in the same role in both («мала три
    # груші» and «мав п'ять груш»): «у коробці був м'яч» needs the box's
    # line first
    def who(line: dict) -> str:
        return next((k for k in line.get("args", {}).values() if k in scenario.people), "")
    if (not scenario.goal and len(head) > 1 and _parallel(head[0], head[1])
            and rng.random() < 0.5):
        head = [head[1], head[0], *head[2:]]
    elif not scenario.goal:
        head = _lead(head, who, rng, world.facts)
    # the line that names the first person, after a line about no one
    lead = None if scenario.goal else next(
        (l for l in head if l.get("args") and ("when" not in l or tuple(l["when"]) in world.facts)),
        None)
    intro = head[:1] + [l for l in head[1:]
                        if l is lead or l["pred"] in ("be_at", "be_free", "be_high", "have_pet")
                        or not l.get("args")]
    free = rng.sample([l for l in head if l not in intro], len(head) - len(intro))
    # lines about one person stand together, starting with whoever the
    # intro ended on, so the realizer can join them: «Іван мав яблуко й
    # не був добрим» instead of alternating people line by line
    order = list(dict.fromkeys([who(l) for l in intro[-1:]] + [who(l) for l in free]))
    # a goal's plot is not written down, so its opening cannot be either:
    # person by person in `people` order, the one the plot follows last,
    # so the first step leans on their own line — «хотіла сливу, але не
    # могла дістати її», never «Ганна була добра, але …»
    if scenario.goal:
        order = scenario.people
    free.sort(key=lambda l: order.index(who(l)))
    # «Ганна теж хотіла його» leans on the line it echoes: right after it,
    # or first of the free lines when the echoed one opens the story
    for line in [l for l in free if l["pred"].endswith(TOO)]:
        free.remove(line)
        echoed = next((i for i, l in enumerate(free) if l["pred"] == line["pred"][:-len(TOO)]), -1)
        free.insert(echoed + 1, line)
    opening = intro + free + scenario.opening[linked:]
    said = {(p.pred, tuple(sorted(e.key for e in p.args.values())))
            for p in scene.props}
    # the clock goes on from an earlier part: its last moment, its part of the day
    last = max(scene.props, key=lambda p: p.moment, default=Prop(""))
    now, day = last.moment, last.day
    _note(scene, world, now)
    for line in opening:
        if "when" in line and tuple(line["when"]) not in world.facts:
            continue
        if "when" in line and needed is not None and tuple(line["when"]) not in needed:
            continue
        # `maybe: true` — a line the story may go without, told half of
        # the time: «Петро жив по сусідству з Олею» before «Оля попросила
        # Петра…», so the one named first is not always the one who asks
        if line.get("maybe") and rng.random() < 0.5:
            continue
        spec = line.get("args", {})
        if (line["pred"], tuple(sorted(spec.values()))) in said:
            continue                    # already said in an earlier part
        # `either: true` — a line two people share alike, «Петро й Оля жили
        # разом», told of them in either order: who the text names first
        # then says nothing of who acts (`nsm.guess`)
        if line.get("either") and rng.random() < 0.5:
            a, b = [r for r, k in spec.items() if k in scenario.people]
            spec = {**spec, a: spec[b], b: spec[a]}
        # `count: [X, A]` — says how many X A has: «Оля мала три груші»
        count = world.count(*line["count"]) if "count" in line else 0
        rel = line.get("rel", "")
        scene.props.append(_prop(line["pred"], spec, cast,
                                 line.get("link", ""), line.get("tense", "past"),
                                 because=line.get("because", ""), count=count,
                                 rel=relations.get(rel, rel), moment=now, day=day))

    if scene.first is None:          # who had what before anything happened
        scene.first = {f[1]: f[2] for f in world.facts if f[0] == "at" and f[2] in cast
                       and cast[f[2]].concept is Concept.PERSON}
    # A step anchored to a part of the day sets it until the next anchor.
    # A step marked `before` is told after the step that follows it, as
    # what had happened first: «Ганна пішла. Перед тим вона поклала м'яч
    # під ліжко» — then the text order is not the order of events.
    held: list[Prop] = []
    for step in steps:
        if "when" in step and tuple(step["when"]) not in world.facts:
            continue                        # a branch not taken, like an opening line
        action = library.actions[step["action"]]
        binding = {role: relations.get(key, key) for role, key in step.items()
                   if role not in ("action", "link", "amount", "by_kind", "when", "because")}
        amount = _value(step.get("amount", 0), numbers)
        # a step may name its own cause: one gift is given on a birthday,
        # the same gift on a name day (pack «holidays»)
        because = step.get("because", action.because)
        if not world.can(action, binding, amount):
            continue                        # precondition failed: step skipped
        world.apply(action, binding, amount)
        link = step.get("link", action.link)
        if isinstance(link, list):
            # `link: [morning, afternoon]` — when it happened is the
            # story's own detail, drawn: of the parts of the day after the
            # one the story is in, so «вранці … увечері» keeps its order
            later = [d for d in link if day not in DAYS or DAYS.index(d) > DAYS.index(day)]
            link = rng.choice(later or link)
        now, day = now + 1, link if link in DAYS else day
        _note(scene, world, now)
        block = [_prop(action.say, binding, cast, link, action=action.id,
                       because=because, count=amount, rel=binding.get("rel", ""),
                       moment=now, day=day, state=action.state,
                       timed=action.timed)]
        for entail in action.entails:
            spec = {role: binding.get(key, key) for role, key in entail.args.items()}
            count = world.count(*(binding[r] for r in entail.count)) if entail.count else 0
            said = _prop(entail.pred, spec, cast, entail.link,
                         entail.tense, because=entail.because or because,
                         obvious=entail.obvious, count=count, moment=now, day=day)
            # no need to say the same proposition twice: «відчув щось
            # добре» belongs both to the gift and to having eaten
            if any(p.pred == said.pred and p.args == said.args and p.count == said.count
                   for p in scene.props + block):
                continue
            block.append(said)
        # `by_kind: [patient]` calls the thing by its kind: «поклала фрукт у
        # кошик» — the reader has to know that the pear is the fruit
        named = {binding[role] for role in step.get("by_kind", ())}
        block = [_by_kind(p, named, library) for p in block] if named else block
        if link == BEFORE:           # «тепер» would mean the later moment: unsaid
            held = [p for p in block if p.link != "now"]
            continue
        scene.props += block + held
        held = []
    scene.props += held


def _lead(head: list[dict], who, rng: random.Random, facts: set[tuple]) -> list[dict]:
    """The opening led by any of the people it names, drawn alike: «Петро
    був неподалік. В Олі був м'яч. Оля сховала його…» as often as Оля
    first, so who comes first in the text says nothing of who hides,
    gives or asks (`nsm.guess`). A line about no one — the season —
    stays in front; the person's first line comes right after it, the
    rest of the opening in its order. Only a line the story says counts:
    «Петро був далеко» is not said when he is near."""
    said = [line for line in head if "when" not in line or tuple(line["when"]) in facts]
    people = list(dict.fromkeys(w for line in said if (w := who(line))))
    if len(people) < 2:
        return head
    first = rng.choice(people)
    at = next(i for i, line in enumerate(head) if line in said and line.get("args"))
    if who(head[at]) == first:
        return head
    line = next(l for l in said if who(l) == first)
    rest = [l for l in head if l is not line]
    return rest[:at] + [line] + rest[at:]


def _parallel(one: dict, two: dict) -> bool:
    """Two opening lines told alike of different people: one predicate,
    no condition, a participant they share in the same role, and some
    role whose participant differs."""
    if one["pred"] != two["pred"] or "when" in one or "when" in two:
        return False
    a, b = one.get("args", {}), two.get("args", {})
    roles = {value: role for role, value in a.items()}
    return (any(a.get(role) != value for role, value in b.items())
            and all(roles[value] == role for role, value in b.items() if value in roles))


def _note(scene: Scene, world: World, now: int) -> None:
    """The moment each fact of the world first held: what the scene
    knows, said or not — «wants» from the start, «searching» from the
    search on."""
    for fact in world.facts:
        scene.since.setdefault(fact, now)


def plot(scenario: Scenario, library: Library, world: World, rng: random.Random,
         relations: dict[str, str]) -> list[dict]:
    """A goal scenario's steps: the shortest way from this world to its goal."""
    goal = [tuple(relations.get(p, p) for p in f) for f in scenario.goal]
    steps = goals.plan(world, goal, [library.actions[a] for a in scenario.needs],
                       scenario.people, list(scenario.things), list(scenario.relations), rng)
    if steps is None:
        raise ValueError(f"{scenario.id}: no plot reaches {goal} from {sorted(world.facts)}")
    return steps


def starts(scenario: Scenario) -> list[set[tuple]]:
    """Every set of facts the scenario can start from: each of `one_of`
    with each choice of `vary` branches. For checks: a goal must be
    reachable from all of them."""
    worlds = [{tuple(f) for f in scenario.start} | {tuple(f) for f in choice}
              for choice in scenario.one_of or [[]]]
    for branch in scenario.vary:
        worlds = [w for world in worlds for w in
                  (world, (world | _facts(branch.get("on", []))) - _facts(branch.get("off", [])))]
    return worlds


def _facts(spec: list) -> set[tuple]:
    """A branch turns one fact, `[wants, B, X]`, or several at once:
    `[[wants, B, Y], [wants, C, X]]` — who wants what swaps as a whole."""
    return {tuple(f) for f in spec} if spec and isinstance(spec[0], list) else         {tuple(spec)} if spec else set()


def _by_kind(prop: Prop, keys: set[str], library: Library) -> Prop:
    """The proposition with these things called by what they are a kind
    of. The key stays, so the story still follows the same pear."""
    args = {role: replace(e, object=library.parent[e.object], trait="", alike=False)
            if e.key in keys else e for role, e in prop.args.items()}
    return replace(prop, args=args)


def declared(props: list[Prop], prop: Prop) -> Prop | None:
    """The sentence a step names as its cause (`because`). Of several —
    «Софія була добра. Андрій був добрий.» — the one about who acts:
    Андрій gave because Андрій was kind, not Софія. A trait of someone
    else is no cause («Бо Софія була добра» for what Андрій did); an
    event about someone else is («Бо в Тараса був день народження»)."""
    found = [p for p in props if p.pred == prop.because]
    actor = prop.args.get("agent") or prop.args.get("experiencer")
    about = [p for p in found if actor is not None and actor.key in {e.key for e in p.args.values()}]
    if about:
        return about[0]
    return None if prop.because in laws().traits or not found else found[0]


def _body(scene: Scene, world: World, *, required: bool = False) -> list[Question]:
    """Ask about one need the text mentioned, as it stands at the end.

    The scene's own draw picks the same need and wording on a fallback.
    """
    needs = {(fact, *(e.key for e in p.args.values())): p
             for p in scene.props for fact in laws().said.get(p.pred, ())}
    if not needs:
        return []
    draw = _draw(scene, "body")
    held, prop = draw.choice(sorted(needs.items()))
    holds, fact = held in world.facts, held[0]
    pred = draw.choice(laws().body[fact])
    # Most stories end with the need met. Asking about every such ending
    # would make «ні» too good a guess for «Чи хоче Оля їсти?».
    if not holds and not required and draw.random() >= SETTLED:
        return []
    return [Question(Ask.YESNO, Prop(pred, prop.args, tense="pres"),
                     yes=holds == (pred == laws().body[fact][0]))]


def _questions(scene: Scene, world: World, cast: dict[str, Entity]) -> list[Question]:
    """Questions are derived from state and links, not written by hand."""
    asked: list[Question] = []

    # "where is the thing" — from the final world state; not for counted
    # things: «Де груші?» has no one answer when two people have some;
    # not for a hidden thing: found or not, «У Данила» is no place
    hidden = {p.args["patient"].key for p in scene.props if p.pred == "hide"}
    for fact in sorted(world.facts):
        if (fact[0] == "at" and fact[1] in cast and fact[2] in cast
                and fact[1] not in hidden and (fact[1], fact[2]) not in world.amounts):
            holder, theme = cast[fact[2]], cast[fact[1]]
            about = Prop("be_at", {"theme": theme, "holder": holder})
            # put on by the one who has it: "Jacob is wearing it"
            worn = next((p for p in scene.props if p.pred == "put_on"
                         and p.args["patient"].key == theme.key
                         and p.args["agent"].key == holder.key), None)
            asked.append(Question(Ask.WHERE, about, entity=holder, other=worn))
            break

    # "where is it" for what lies somewhere — the answer follows the spots
    # outward, so a thing in a moved box moved too: «У коробці під
    # ліжком». The deepest first, two at most.
    order = list(dict.fromkeys(e.key for p in scene.props for e in p.args.values()))
    placed = [key for key in order if _spot(world, key)]
    placed.sort(key=lambda key: -len(_chain(world, key)))
    for n, key in enumerate(placed[:2]):
        chain = tuple((rel, cast[place]) for rel, place in _chain(world, key))
        about = Prop("be_spot", {"theme": cast[key]}, tense="pres")
        # the second «where» as a chat asks it: «Де квітка? — … — А книжка?»,
        # and of the second of two things of one kind, also «А друга?»
        bare = n == 1 and _draw(scene, "where:bare").random() < FOLLOW_UP
        asked.append(Question(Ask.WHERE, about, chain=chain, bare=bare,
                              alike=bare and cast[placed[0]].object == cast[key].object != ""))

    # "why" — the cause is either declared by the action or the previous
    # sentence; a contrast («але не знайшла») only with a declared cause
    for i, prop in enumerate(scene.props):
        if not i or not (prop.link == "so" or prop.link == "but" and prop.because):
            continue
        # a declared cause the story never said cannot be the answer, and
        # the sentence before is then no cause either
        cause = declared(scene.props, prop) if prop.because else scene.props[i - 1]
        if cause is None:
            continue
        asked.append(Question(Ask.WHY, prop, cause=cause))
        break

    # "why" a named feeling: its cause is the action's own word for it —
    # «Чому Оля здивувалася? — Бо Оля думала, що слива на ліжку»; the
    # last such sentence before the feeling, or none if never said
    for i, prop in enumerate(scene.props):
        if prop.pred in laws().own_cause and prop.because:
            cause = next((p for p in reversed(scene.props[:i]) if p.pred == prop.because), None)
            if cause is not None:
                asked.append(Question(Ask.WHY, prop, cause=cause))
                break

    # "who did it" — the first action, not an opening sentence; only in a
    # story of two people or more: of one, the answer is the only name
    people = {e.key for p in scene.props for e in p.args.values() if e.concept is Concept.PERSON}
    for prop in scene.props if len(people) > 1 else ():
        if prop.action and "agent" in prop.args:
            asked.append(Question(Ask.WHO, prop, entity=prop.arg("agent")))
            break

    # "what is it called" — the name the story gave, from the final state:
    # «Як звати кота? — Вусик.»; or whether it is called so, or by the
    # other name the scene drew and never said: «Чи правда, що кота звуть
    # Рекс? — Ні.» One of the two, by the scene's own draw: both ask the
    # same name
    for fact in sorted(world.facts):
        if fact[0] == "named" and fact[1] in cast and fact[2] in cast:
            pet, name = cast[fact[1]], cast[fact[2]]
            about = Prop("be_named", {"animal": pet, "name": name}, tense="pres")
            other = next((e for e in cast.values()
                          if e.concept is Concept.NAME and e.key != name.key), None)
            draw = _draw(scene, "named")
            if other is None or draw.random() < 0.5:
                asked.append(Question(Ask.NAME, about, entity=name))
            else:
                yes = draw.random() < 0.5
                asked.append(Question(Ask.YESNO, replace(about, args={
                    "animal": pet, "name": name if yes else other}), yes=yes))
            break

    # "who is his sister" — a kinship the opening says: «Хто сестра
    # Тараса? — Оля.»
    for prop in scene.props:
        if prop.pred == "be_sibling":
            asked.append(Question(Ask.WHO, prop, entity=prop.arg("agent")))
            break

    # "does X know where the thing is" — knowledge is state too, and can
    # be asked about: as the text last put it, or — as often, by the
    # scene's own draw — the other way round, so that «так» is no better
    # a guess than «ні»: «Чи правда, що Петро не знає, де яблуко? — Ні.»
    for prop in reversed(scene.props):
        if prop.pred in ("know_where", "not_know_where"):
            knows = ("knows_where", prop.arg("experiencer").key,
                     prop.arg("theme").key) in world.facts
            if knows and _draw(scene, "known").random() >= KNOWN_ASKED:
                break
            pred = prop.pred
            if _draw(scene, "knows").random() < 0.5:
                pred = "not_know_where" if pred == "know_where" else "know_where"
            # asked about now, at the end of the story: «чи знає»; of a
            # negative claim the answer is the opposite of whether X knows
            now = Prop(pred, prop.args, tense="pres")
            asked.append(Question(Ask.YESNO, now,
                                  yes=knows if pred == "know_where" else not knows))
            break

    asked += _body(scene, world)

    # "is the thing really where he thinks" — the question a false-belief
    # scenario exists for: belief versus reality. Where it really is, too,
    # where that is somewhere else: «Чи правда, що ключ у сумці? — Ні. Чи
    # правда, що ключ на полиці? — Так.» — the two in the scene's own
    # order, so neither the place he thought of nor the place asked first
    # gives the answer away. Who has it, asked of the one who took it or,
    # by the scene's own draw, of the one who thinks it still lies there:
    # «Чи правда, що груша в Софії? — Ні.»
    for prop in scene.props:
        if prop.pred not in ("think_where", "think_spot"):
            continue
        theme, place = prop.arg("patient"), prop.arg("place")
        real_yes = True
        if prop.pred == "think_where":
            belief = ("believes", prop.arg("agent").key, theme.key, place.key)
            about = Prop("thing_in_place", {"theme": theme, "place": place}, tense="pres")
            true = ("at_place", theme.key, place.key) in world.facts
            holder = next((f[2] for f in world.facts if f[0] == "at" and f[1] == theme.key
                           and cast[f[2]].concept is Concept.PERSON), None)
            believer = prop.arg("agent")
            real_yes = believer.key == holder or _draw(scene, "holder").random() < 0.5
            real = (Prop("be_at", {"theme": theme,
                                   "holder": cast[holder] if real_yes else believer},
                         tense="pres")
                    if holder and not true else None)
        else:
            belief = ("believes_spot", prop.arg("agent").key, theme.key, prop.rel, place.key)
            about = Prop("thing_at_spot", {"theme": theme, "place": place}, tense="pres",
                         rel=prop.rel)
            true = ("spot", theme.key, prop.rel, place.key) in world.facts
            spot = _spot(world, theme.key)
            real = (Prop("thing_at_spot", {"theme": theme, "place": cast[spot[3]]},
                         tense="pres", rel=spot[2])
                    if spot and not true else None)
        # A search consumes the belief. If the owner still holds it, keep
        # the question about that exact place whichever answer is true.
        pair = [Question(Ask.YESNO, about, yes=true, priority=world.holds(belief))]
        if real:
            pair.append(Question(Ask.YESNO, real, yes=real_yes))
            if _draw(scene, "belief").random() < 0.5:
                pair.reverse()
        asked += pair
        break

    # "how does X feel" — the last feeling, since it describes the ending;
    # unless someone did something to that person after it: told where the
    # thing is after «засмутилася», she may not be sad any more. Angry is
    # a bad feeling too; surprised is neither, and is not asked so
    feelings = [i for i, p in enumerate(scene.props) if p.pred in laws().polarity]
    if feelings:
        prop = scene.props[feelings[-1]]
        who = prop.arg("experiencer").key
        later = scene.props[feelings[-1] + 1:]
        good = laws().polarity[prop.pred]
        if not any(p.action and who in {e.key for role, e in p.args.items() if role != "agent"}
                   for p in later) and (not good or _draw(scene, "feel").random() < HAPPY_ASKED):
            asked.append(Question(Ask.FEEL, prop, good=good))
            # and why, right after it, where the text says why as a talk
            # tells it (`talk.ending`: the act of the same step a person
            # would tell): «Як почувається Оля? — Погано. — Чому? — Бо
            # Петро не дав їй груші»; not where a "why" of that feeling,
            # or one with the same answer, is asked already
            from nsm.core.talk import ending
            told = ending(scene)
            cause = told[1][-1] if told and told[0] is prop else None
            if cause is not None and not any(q.kind is Ask.WHY and (q.about is prop or q.cause is cause)
                                             for q in asked):
                asked.append(Question(Ask.WHY, replace(prop, tense="pres"), cause=cause, good=good,
                                      bare=_draw(scene, "feel:why").random() < WHY_BARE))

    # "how many" — whose amount the story changed; when the text leaves the
    # result unsaid, the answer takes arithmetic: 5 − 2
    # of a second person of the same thing, as a chat asks it: «А в Остапа?»,
    # or the user correcting whom they asked of: «Ні, я про Остапа.»
    changed = world.changed[:2]
    for n, (thing, holder) in enumerate(changed):
        count = world.count(thing, holder)
        about = (Prop("in_n", {"theme": cast[thing], "place": cast[holder]}, tense="pres",
                      count=count, rel="in")
                 if cast[holder].concept is Concept.CONTAINER else    # «у коробці»
                 Prop("have_n", {"holder": cast[holder], "theme": cast[thing]},
                      tense="pres", count=count))
        bare = (n == 1 and changed[0][0] == thing and changed[0][1] != holder
                and all(cast[h].concept is Concept.PERSON for _, h in changed)
                and _draw(scene, "how_many:bare").random() < FOLLOW_UP)
        asked.append(Question(Ask.HOW_MANY, about, entity=cast[holder], bare=bare))

    # "who has more" — two holders of one thing, in the order the text
    # names them; equal amounts have an answer too
    held = sorted(((t, h) for (t, h), n in world.amounts.items()
                   if n > 0 and cast[h].concept is Concept.PERSON),
                  key=lambda pair: (order.index(pair[1]) if pair[1] in order else len(order),
                                    pair[0]))
    for thing in dict.fromkeys(t for t, _ in held):
        holders = [h for t, h in held if t == thing][:2]
        if len(holders) < 2:
            continue
        first, second = (world.count(thing, h) for h in holders)
        winner = (None if first == second else
                  cast[holders[0]] if first > second else cast[holders[1]])
        about = Prop("more", {"theme": cast[thing], "holder": cast[holders[0]],
                              "other": cast[holders[1]]}, tense="pres")
        asked.append(Question(Ask.MORE, about, entity=winner))
        break
    return asked + _told_apart(order, world, cast)


def _timeline(scene: Scene, world: World, cast: dict[str, Entity],
              rng: random.Random) -> list[Question]:
    """Questions time answers. "When" for an event the text anchored to a
    part of the day, where the text says two parts of the day: with one,
    the action fixes it («уранці прокинувся», «увечері повечеряв») and
    the question needs no reading. "What happened first" where the text says when, or
    tells an earlier event later — the options in either order, so only
    the time words decide; only of two steps of one action, «поклав
    яблуко» and «поклав їжу»: of two actions the plot fixes the order,
    one quarrels and then says sorry (retrospective 2 E10). "Who had it at first" for a thing that changed
    hands, its first holder said in the text, where the story has two
    people or more; with others to name, "is it true that she had it at
    first"."""
    # «when» of a step whose own words say it — «повечеряла», «поснідала»
    # — is answered by the verb, not by the text: the time it fixes
    # counts among the parts of the day the text says, but is not asked
    anchored = [p for p in scene.props if p.link in DAYS]
    days = len({p.link for p in anchored})
    timed = [p for p in anchored if not p.timed]
    asked = [Question(Ask.WHEN, p) for p in timed][:2] if days > 1 else []
    acts = [p for p in scene.props if p.action]
    pair = next(((acts[i - 1], p) for i, p in enumerate(acts) if i and p.link == BEFORE), None)
    last = {p.day: p for p in acts if p.day and stepping(p)   # the last event of each day part
            and not p.pred.startswith(("not_", "cannot_"))}
    if pair is None and len(last) > 1:
        pair = tuple(rng.sample([last[d] for d in DAYS if d in last][:2], 2))
    if pair and pair[0].action != pair[1].action:
        pair = None
    if pair:
        asked.append(Question(Ask.ORDER, pair[0], other=pair[1]))
    following = _next(scene, acts, pair)
    # «Що було потім? — Оля пішла до школи. — А коли? — Уранці»: when of
    # the event just told, where the text says two parts of the day and
    # that event has one; then not asked in full as well
    told = following[-1].other if following and not following[-1].bare else None
    if (told is not None and told in timed and days > 1
            and _draw(scene, "when:bare").random() < FOLLOW_UP):
        asked = [q for q in asked if not (q.kind is Ask.WHEN and q.about is told)]
        following.append(Question(Ask.WHEN, told, bare=True))
    asked += following
    keys = list(dict.fromkeys(e.key for p in scene.props for e in p.args.values()))
    people = [cast[k] for k in keys if cast[k].concept is Concept.PERSON]
    # "who had it at first" with one person in the story names the only
    # one there is: not asked
    for key in keys if len(people) > 1 else ():
        holder = (scene.first or {}).get(key)
        if not holder or key not in world.moved or (key, holder) in world.amounts:
            continue
        thing, person = cast[key], cast[holder]
        if any(not p.action and p.args.get("holder") == person
               and thing in (p.args.get("theme"), p.args.get("second")) for p in scene.props):
            # «no» of someone who had it later, else of anyone but a
            # doctor or a driver, who never has a thing first: «Is it
            # true that the driver had the pear at first?» would be «no»
            others = ([cast[h] for t, h in world.held if t == key and h != holder
                       and cast[h].concept is Concept.PERSON]
                      or [e for e in people if e.key != holder and e.object not in WORK])
            # a grandparent or a neighbour is asked about only beside
            # another one, a name beside a name: the giver is so often the
            # grandparent that «Чи правда, що спочатку в дідуся…» would be
            # «так» by the word alone, and a name «ні»
            alike = [e for e in others if bool(e.object) == bool(person.object)]
            if others and not alike:
                break
            others = alike
            if not others:
                about = Prop("first", {"theme": thing, "holder": person})
                asked.append(Question(Ask.FIRST, about, entity=person))
                break
            # the first holder is nearly always the one the text names
            # first, so «who had it at first» would be answered by that
            # alone: a yes-no instead, of the first holder or of someone
            # else, by the scene's own draw — «Чи правда, що спочатку
            # груша була в Оксани? — Ні.»
            draw = _draw(scene, "first")
            yes = draw.random() < 0.5
            about = Prop("had_first", {"theme": thing,
                                       "holder": person if yes else draw.choice(others)})
            asked.append(Question(Ask.YESNO, about, yes=yes))
            break
    return asked


def stepping(prop: Prop) -> bool:
    """An event «what happened after that» counts: an action, one that
    did not come off included («did not give», «could not reach»), but
    not a state said with a verb («could reach», «thought»: an action
    marked `state`). A list tells one a line (`Language.listed`)."""
    return bool(prop.action) and not prop.state


def _next(scene: Scene, acts: list[Prop], ordered: tuple | None,
          every: bool = False) -> list[Question]:
    """"What happened after that": the next event by when it happened. Always
    where the text tells that event somewhere else than right after —
    «Ганна довго шукала м'яч. Перед тим вона сховала його. Нарешті
    знайшла» — so the time words answer it and the order of sentences
    would not; now and then (`NEXT`) elsewhere, or `every` time, where
    the story has nothing else to ask. Never of the two events "what
    happened first" already asks about. The draw is the scene's own."""
    rng = _draw(scene, "next")
    events = sorted((p for p in acts if stepping(p)), key=lambda p: p.moment)
    asked = {id(p) for p in ordered or ()}
    # a step told after the one it came before («Before that she had got
    # dressed») is placed only against that one: unless it came first of
    # all, what was right before or after it the text does not say
    loose = {id(p) for p in acts if p.link == BEFORE and events and p is not events[0]}
    pairs = [(a, b) for a, b in zip(events, events[1:])
             if a.moment < b.moment and {id(a), id(b)} != asked
             and not {id(a), id(b)} & loose]
    # told next: the next event in the text, whatever state is said between
    told = [p for p in acts if stepping(p)]
    told_next = {id(a): b for a, b in zip(told, told[1:])}
    elsewhere = [(a, b) for a, b in pairs if told_next.get(id(a)) is not b]
    if elsewhere:
        a, b = rng.choice(elsewhere)
    elif pairs and (every or rng.random() < NEXT):
        a, b = rng.choice(pairs)
    else:
        return []
    # and then: «А потім?», the event after that one, where it is the next
    # by when it happened and the text places it so
    after = next((d for c, d in pairs if c is b and told_next.get(id(c)) is d), None)
    if after is not None and _draw(scene, "next:bare").random() < FOLLOW_UP:
        return [Question(Ask.NEXT, a, other=b), Question(Ask.NEXT, b, other=after, bare=True)]
    return [Question(Ask.NEXT, a, other=b)]


def _kinds(scene: Scene, library: Library, cast: dict[str, Entity],
           rng: random.Random) -> list[Question]:
    """Where the text called a thing by its kind, ask what is a kind of
    what: «Чи правда, що груша — це їжа?», «…що морквина — це фрукт?».
    The kinds are the ones the text used and what they belong to; a kind
    is asked only where it fits one thing of the scene and not another,
    and "yes" and "no" are equally likely — so neither the kind word nor
    the base rate gives the answer away, only the chain of kinds."""
    used = [e.object for p in scene.props for e in p.args.values()
            if e.object and e.object != cast[e.key].object]
    pool = list(dict.fromkeys(k for kind in used for k in (kind, *library.ancestors(kind))))
    keys = dict.fromkeys(e.key for p in scene.props for e in p.args.values())
    things = [cast[k] for k in keys if library.parent.get(cast[k].object)]
    asked: list[Question] = []
    for kind in rng.sample(pool, len(pool)):
        fits = [t for t in things if kind in library.ancestors(t.object)]
        rest = [t for t in things if t not in fits]
        if fits and rest and len(asked) < 2:
            yes = rng.random() < 0.5
            asked.append(_is_kind(rng.choice(fits if yes else rest), kind, library, yes))
    return asked


def _is_kind(thing: Entity, kind: str, library: Library, yes: bool) -> Question:
    return Question(Ask.YESNO, Prop("is_kind", {"theme": thing, "kind": _word(kind, library)},
                                    tense="pres"), yes=yes)


def _unknown(scene: Scene, world: World, cast: dict[str, Entity],
             library: Library) -> list[Question]:
    """Questions the text gives no answer to, answered «Невідомо»: "what
    colour" for a thing that comes in several colours but whose colour is
    never said — one thing, not a counted group («вісім слив»: "the plum"
    would be no one of them). A cucumber is green and an egg white whether
    the text says it or not, so of them it is not asked.
    Without them, every
    question has an answer in the text, and nothing teaches where the
    text ends. Asked now and then (`UNKNOWN_COLOR`), so that "what colour"
    is answered «Невідомо» less often than from the text. "When" is not
    asked so: in a story with no time word the scenario, not the text,
    fixed the answer, and «Невідомо» could be guessed from the question
    alone (retrospective 2 E1). The draw is the scene's own: asking does
    not change the next scene."""
    rng = _draw(scene, "")
    asked: list[Question] = []
    keys = dict.fromkeys(e.key for p in scene.props for e in p.args.values())
    kinds = Counter(cast[k].object for k in keys)
    counted = {thing for thing, _ in world.amounts}
    plain = [cast[k] for k in keys if len(library.colors.get(cast[k].object, ())) > 1
             and not cast[k].trait and kinds[cast[k].object] == 1 and k not in counted]
    if plain and rng.random() < UNKNOWN_COLOR:
        thing = rng.choice(plain)
        asked.append(Question(Ask.COLOR, Prop("color", {"theme": thing}, tense="pres"),
                              entity=thing))
    return asked


def _spatial(scene: Scene, world: World, cast: dict[str, Entity],
             library: Library) -> list[Question]:
    """Where-questions the other way round. "What is on the shelf" — from
    a place to the one thing right on, in or under it. "Is it true that
    the ball is under the bed" — of a thing's own spot, or of a spot it
    is not at: the same relation to another place of the scene («під
    стільцем», not «під ліжком»), never one the thing lies on through its
    box. «Ні» as often as «так», and as often for «у», «на» and «під»
    each: a thing is asked about only where its relation to another place
    can be claimed wrongly, as the relation would give the answer away —
    things are mostly put *in* the one box of a scene, and «Чи м'яч у
    коробці?» was «так» nine times in ten, «Чи м'яч на коробці?» «ні».
    Where no thing has such a spot (everything in one box), no yes-no.
    Of another thing than "what" named, where there is one.
    Not of counted things, and no yes-no where the story already asks one
    about a belief. The draw is the scene's own, as for `_unknown`."""
    rng = _draw(scene, "spatial")
    counted = {thing for thing, _ in world.amounts}
    order = list(dict.fromkeys(e.key for p in scene.props for e in p.args.values()))
    spots = sorted((f for f in world.facts if f[0] == "spot" and f[1] not in counted),
                   key=lambda f: order.index(f[1]) if f[1] in order else len(order))
    asked: list[Question] = []
    alone = [f for f in spots if sum(g[2:] == f[2:] for g in spots) == 1]
    if alone:
        _, thing, rel, place = rng.choice(alone)
        asked.append(Question(Ask.WHAT, Prop("thing_at_spot", {"theme": cast[thing],
                                                               "place": cast[place]},
                                             tense="pres", rel=rel), entity=cast[thing]))
    # a lie names a spot the thing is not at: «Чи правда, що ключ на
    # полиці? — Ні.»
    lie = next((p for p in scene.props if p.pred == "lie_where"), None)
    if lie is not None:
        asked.append(Question(Ask.YESNO, Prop("thing_at_spot", {"theme": lie.arg("theme"),
                                                                "place": lie.arg("place")},
                                              tense="pres", rel=lie.rel), yes=False))
    if not spots or any(p.pred == "think_spot" for p in scene.props):
        return asked
    def wrong(thing: str, rel: str, place: str) -> list[tuple[str, str]]:
        """The same relation to the scene's other places, as the text names
        them, but not one the thing lies in or on through its box."""
        through = {p for _, p in _chain(world, thing)}
        return [(rel, p) for p in order if p in cast and p not in through
                and p not in (thing, place) and rel in library.affords(cast[p].object)]

    claimable = [f for f in spots if wrong(*f[1:])]
    if not claimable:
        return asked
    # of another thing than "what" just named, where the scene has one
    picked = rng.choice([f for f in claimable if f[1] not in
                         {q.entity.key for q in asked}] or claimable)
    _, thing, rel, place = picked
    claim = (rel, place) if rng.random() < 0.5 else rng.choice(wrong(thing, rel, place))
    about = Prop("thing_at_spot", {"theme": cast[thing], "place": cast[claim[1]]},
                 tense="pres", rel=claim[0])
    asked.append(Question(Ask.YESNO, about, yes=claim == (rel, place)))
    return asked


def _fact(q: Question) -> tuple | None:
    """The one fact a place question asks or states: («spot», thing, rel,
    place) or («at», thing, holder); None for any other question."""
    theme = q.about.args.get("theme")
    if q.kind is Ask.WHAT:
        return ("spot", q.entity.key, q.about.rel, q.about.arg("place").key)
    if q.kind is Ask.WHERE:
        if len(q.chain) == 1:
            return ("spot", theme.key, q.chain[0][0], q.chain[0][1].key)
        return None if q.chain else ("at", theme.key, q.entity.key)
    if q.kind is Ask.YESNO and q.about.pred == "thing_at_spot":
        return ("spot", theme.key, q.about.rel, q.about.arg("place").key)
    if q.kind is Ask.YESNO and q.about.pred == "be_at":
        return ("at", theme.key, q.about.arg("holder").key)
    return None


def follows(before: Question | None, q: Question) -> bool:
    """Whether a bare follow-up comes right after the question it asks on
    from: why after how one feels, the next event after the one just
    told, when of it, where of another thing after where."""
    if before is None:
        return False
    if q.kind is Ask.WHY:
        return (before.kind is Ask.FEEL
                and before.about.arg("experiencer") == q.about.arg("experiencer"))
    if q.kind in (Ask.NEXT, Ask.WHEN):
        return before.kind is Ask.NEXT and before.other is q.about
    if q.kind is Ask.HOW_MANY:
        return (before.kind is Ask.HOW_MANY and before.entity is not q.entity
                and before.about.arg("theme") is q.about.arg("theme"))
    return q.kind is Ask.WHERE and before.kind is Ask.WHERE


def _followed(questions: list[Question]) -> list[Question]:
    """A bare follow-up whose question did not stay right before it (a
    yes-no said the same) is asked in full."""
    return [q if not q.bare or follows(before, q) else replace(q, bare=False)
            for before, q in zip([None, *questions], questions)]


def select_questions(scene: Scene, questions: list[Question]) -> list[Question]:
    """At most `ASKED` questions, in their order: kinds first — one
    question of each, which one drawn — then the rest drawn. A draw of
    the scene's own, so the scenes after it stay the same. A bare
    «Чому?» is no question of its own: it stays right after the one it
    follows, and goes with it."""
    follow = {i - 1: q for i, q in enumerate(questions) if q.bare}
    if follow:
        kept = select_questions(scene, [q for q in questions if not q.bare])
        return [x for q in kept for x in ([q, follow[questions.index(q)]]
                                          if questions.index(q) in follow else [q])]
    if len(questions) <= ASKED:
        return questions
    rng = _draw(scene, "fewer")
    kinds: dict[Ask, list[int]] = {}
    for i, q in enumerate(questions):
        kinds.setdefault(q.kind, []).append(i)
    one = [rng.choice([i for i in group if questions[i].priority] or group)
           for group in kinds.values()]
    rng.shuffle(one)
    one.sort(key=lambda i: not questions[i].priority)
    rest = [i for i in range(len(questions)) if i not in one]
    rng.shuffle(rest)
    keep = set((one + rest)[:ASKED])
    return [q for i, q in enumerate(questions) if i in keep]


def _draw(scene: Scene, what: str) -> random.Random:
    """A draw of the scene's own, for a question that may or may not be
    asked: asking does not move the shared stream, so the next scene is
    the same either way."""
    return random.Random(zlib.crc32((what + (scene.said or repr(scene.props))).encode("utf-8")))


def _word(kind: str, library: Library) -> Entity:
    """A kind as a participant of a question only: «фрукт», "fruit"."""
    return Entity(f"kind:{kind}", Concept(library.kinds[kind]), object=kind)


def _in_all(world: World, cast: dict[str, Entity], library: Library) -> list[Question]:
    """«Скільки фруктів у Тараса?» — someone holds two kinds of things
    that are one kind together: three pears and two apples are five
    fruits. The nearest such kind that can be counted; «їжа» cannot."""
    countable = set(library.objects.get("countable", ()))
    holders = dict.fromkeys(h for (_, h), n in world.amounts.items()
                            if n > 0 and cast[h].concept is Concept.PERSON)
    for holder in holders:
        things = [t for (t, h), n in world.amounts.items() if h == holder and n > 0]
        chains = [library.ancestors(cast[t].object) for t in things]
        kind = next((k for k in chains[0] if k in countable
                     and all(k in chain for chain in chains[1:])), None)
        if len(things) > 1 and kind:
            about = Prop("have_n", {"holder": cast[holder], "theme": _word(kind, library)},
                         tense="pres", count=sum(world.count(t, holder) for t in things))
            return [Question(Ask.HOW_MANY, about, entity=cast[holder])]
    return []


def _told_apart(order: list[str], world: World, cast: dict[str, Entity]) -> list[Question]:
    """Questions a trait answers: "which one does X have" for two of a
    kind, "what colour is it" for a thing alone of its kind, "who has the
    bigger one" for a big and a small one in two hands."""
    asked: list[Question] = []
    holder = {f[1]: f[2] for f in world.facts if f[0] == "at" and f[2] in cast
              and cast[f[2]].concept is Concept.PERSON}
    marked = [cast[k] for k in order if k in cast and cast[k].trait]
    for thing in [e for e in marked if e.alike and e.key in holder][:2]:
        owner = holder[thing.key]
        # with both balls in one hand, "which one" has no answer
        if any(holder.get(e.key) == owner for e in marked
               if e.alike and e.object == thing.object and e.key != thing.key):
            continue
        about = Prop("which", {"theme": thing, "holder": cast[owner]}, tense="pres")
        asked.append(Question(Ask.WHICH, about, entity=thing))
    for thing in [e for e in marked if not e.alike and e.trait not in SIZES][:2]:
        asked.append(Question(Ask.COLOR, Prop("color", {"theme": thing}, tense="pres"),
                              entity=thing))
    big = next((e for e in marked if e.alike and e.trait == "big"), None)
    small = big and next((e for e in marked if e.alike and e.trait == "small"
                          and e.object == big.object), None)
    if small and big.key in holder and small.key in holder \
            and holder[big.key] != holder[small.key]:
        first, second = sorted((holder[big.key], holder[small.key]), key=order.index)
        about = Prop("bigger", {"theme": big, "holder": cast[first], "other": cast[second]},
                     tense="pres")
        asked.append(Question(Ask.BIGGER, about, entity=cast[holder[big.key]]))
    return asked


def _spot(world: World, key: str) -> tuple[str, ...] | None:
    """Where this lies: ("spot", key, rel, place), if anywhere."""
    return next((f for f in world.facts if f[0] == "spot" and f[1] == key), None)


def _chain(world: World, key: str) -> list[tuple[str, str]]:
    """(rel, place) from the thing outward: in the box, the box on the shelf."""
    chain: list[tuple[str, str]] = []
    while (spot := _spot(world, key)) and len(chain) < 4:
        chain.append((spot[2], spot[3]))
        key = spot[3]
    return chain
