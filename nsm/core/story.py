"""Scenes as a sequence of propositions — not tied to any language.

A scenario is described in a pack (`core/packs/*.yaml`): who is in the
scene, what the world starts with, which actions happen. The actions
live there too — with preconditions, effects on the state and what
follows from them. A step whose precondition does not hold simply does
not happen.

All this becomes text in a language in `realize.py`. Here — only content.

    from nsm.core.story import Library, generate
    scene = generate(Library.load(), rng, "hide_find")
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from nsm.core import yamlio
from nsm.core.plan import World, read_packs

ROOT = Path(__file__).resolve().parent
OBJECTS = ROOT / "objects.yaml"
PEOPLE_IN_LANGUAGE = 12          # how many names each language has


class Concept(str, Enum):
    """What kind of participant this is — the language picks the word."""

    PERSON = "person"
    THING = "thing"
    FOOD = "food"
    HOME = "home"
    PEOPLE = "people"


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

    def arg(self, role: str) -> Entity:
        return self.args[role]


class Ask(str, Enum):
    WHY = "why"
    WHERE = "where"
    WHO = "who"
    YESNO = "yesno"
    FEEL = "feel"


@dataclass(frozen=True, slots=True)
class Question:
    """A question about the scene and the answer the scene itself knows."""

    kind: Ask
    about: Prop
    cause: Prop | None = None
    entity: Entity | None = None
    yes: bool = True
    good: bool = True


@dataclass(slots=True)
class Scene:
    """A finished scene: a chain of propositions and questions about it."""

    pattern: str
    props: list[Prop] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)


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
    vary: list[dict]             # branches: {on: fact, off: fact}
    after: str = ""              # sequel: that scenario's end is our start

    @classmethod
    def of(cls, r: dict) -> Scenario:
        return cls(r["scenario"], r.get("pack", ""), r["people"],
                   r.get("things") or {}, r.get("start", []),
                   r.get("opening", []), r.get("steps", []), r.get("vary", []),
                   r.get("after", ""))


@dataclass(slots=True)
class Library:
    """Loaded packs: actions and available scenarios."""

    actions: dict
    scenarios: dict[str, Scenario]
    packs: list[str]
    objects: dict[str, list[str]] = field(default_factory=dict)   # class → object ids
    generic: frozenset[str] = frozenset()      # placeholders: «річ», "thing"

    @classmethod
    def load(cls, packs: list[str] | None = None) -> Library:
        actions, records, chosen = read_packs(packs)
        objects: dict[str, list[str]] = {}
        records_of_objects = yamlio.loads(OBJECTS.read_text(encoding="utf-8"))
        for record in records_of_objects:
            for semantic_class in record["classes"]:
                objects.setdefault(semantic_class, []).append(record["object"])
        generic = frozenset(r["object"] for r in records_of_objects if r.get("generic"))
        return cls(actions, {r["scenario"]: Scenario.of(r) for r in records}, chosen,
                   objects, generic)

# semantic class in a scenario → language concept
_CONCEPTS = {"thing": [Concept.THING], "food": [Concept.FOOD],
             "thing_or_food": [Concept.THING, Concept.FOOD],
             "home": [Concept.HOME], "people": [Concept.PEOPLE]}


def _cast_entities(chain: list[Scenario], library: Library, rng: random.Random,
                   objects: frozenset[str] | None = None) -> dict[str, Entity]:
    """Participants for the whole chain: shared keys, same people in sequels.

    Two things of one class get different objects («м'яч» and «книжка»),
    as long as the class has any left; two crowds may both be «люди».
    A placeholder («річ») is left out; `objects` narrows the choice
    instead (a dictionary record keeps to the words its lexicon knows,
    placeholders included), unless nothing of the class is left.
    """
    people: list[str] = []
    things: dict[str, str] = {}
    for scenario in chain:
        people += [k for k in scenario.people if k not in people]
        things |= scenario.things
    names = rng.sample(range(PEOPLE_IN_LANGUAGE), len(people))
    cast = {key: Entity(key, Concept.PERSON, index)
            for key, index in zip(people, names)}
    used: set[str] = set()
    for key, kind in things.items():
        concept = rng.choice(_CONCEPTS[kind])
        everything = library.objects[concept.value]
        pool = ([o for o in everything if o in objects] if objects else
                [o for o in everything if o not in library.generic]) or everything
        fresh = [o for o in pool if o not in used] or pool
        cast[key] = Entity(key, concept, object=rng.choice(fresh))
        used.add(cast[key].object)
    return cast


def _prop(pred: str, spec: dict, cast: dict[str, Entity], link: str = "",
          tense: str = "past", action: str = "", because: str = "",
          obvious: bool = False) -> Prop:
    args = {role: cast[key] for role, key in spec.items() if key in cast}
    return Prop(pred, args, link, tense, action, because, obvious)


def generate(library: Library, rng: random.Random, only: str = "") -> Scene:
    """Run a scenario together with what precedes it and build the scene.

    `after` gives composition: the end of one scenario becomes the start
    of another, so existing parts make longer stories with no new words.
    """
    scenario = library.scenarios[only or rng.choice(list(library.scenarios))]
    chain = [scenario]
    while chain[0].after:
        chain.insert(0, library.scenarios[chain[0].after])
    return run(library, chain, rng)


def run(library: Library, chain: list[Scenario], rng: random.Random,
        objects: frozenset[str] | None = None) -> Scene:
    """Execute a chain of scenarios — including ones assembled on the fly.

    Dictionary patterns build a throw-away scenario around a single action
    to show a word in use, so this must not be limited to scenarios that
    live in a pack.
    """
    cast = _cast_entities(chain, library, rng, objects)
    world = World()
    scene = Scene(chain[-1].id)
    for part in chain:
        _play(part, library, world, cast, scene, rng)
    scene.questions = _questions(scene, world, cast)
    return scene


def _play(scenario: Scenario, library: Library, world: World,
          cast: dict[str, Entity], scene: Scene, rng: random.Random) -> None:
    """Play one scenario in an existing world, appending to the scene."""
    world.facts |= {tuple(f) for f in scenario.start}
    # optional facts give branches: a step whose precondition does not
    # hold simply will not happen, and an opening line with `when` is
    # not said
    for branch in scenario.vary:
        if rng.random() >= 0.5:
            continue
        world.facts.add(tuple(branch["on"]))
        world.facts.discard(tuple(branch.get("off", [])))

    # The first line introduces the thing, and lines with a connector
    # («тому», «після цього») lean on the previous one — they must stay
    # put. The rest can be shuffled, which gives a text variant for free.
    linked = next((i for i, line in enumerate(scenario.opening) if line.get("link")),
                  len(scenario.opening))
    head = scenario.opening[:linked]
    intro = head[:1] + [l for l in head[1:]
                        if l["pred"] in ("be_at", "be_free")]
    free = rng.sample([l for l in head if l not in intro], len(head) - len(intro))
    # lines about one person stand together, starting with whoever the
    # intro ended on, so the realizer can join them: «Іван мав яблуко й
    # не був добрим» instead of alternating people line by line
    def who(line: dict) -> str:
        return next((k for k in line.get("args", {}).values() if k in scenario.people), "")
    order = list(dict.fromkeys([who(l) for l in intro[-1:]] + [who(l) for l in free]))
    free.sort(key=lambda l: order.index(who(l)))
    opening = intro + free + scenario.opening[linked:]
    said = {(p.pred, tuple(sorted(e.key for e in p.args.values())))
            for p in scene.props}
    for line in opening:
        if "when" in line and tuple(line["when"]) not in world.facts:
            continue
        spec = line.get("args", {})
        if (line["pred"], tuple(sorted(spec.values()))) in said:
            continue                    # already said in an earlier part
        scene.props.append(_prop(line["pred"], line.get("args", {}), cast,
                                 line.get("link", ""), line.get("tense", "past"),
                                 because=line.get("because", "")))

    for step in scenario.steps:
        action = library.actions[step["action"]]
        binding = {role: key for role, key in step.items()
                   if role not in ("action", "link")}
        if not world.can(action, binding):
            continue                        # precondition failed: step skipped
        world.apply(action, binding)
        scene.props.append(_prop(action.say, binding, cast,
                                 step.get("link", action.link),
                                 action=action.id, because=action.because))
        for entail in action.entails:
            spec = {role: binding.get(key, key) for role, key in entail.args.items()}
            said = _prop(entail.pred, spec, cast, entail.link,
                         entail.tense, because=action.because,
                         obvious=entail.obvious)
            # no need to say the same proposition twice: «відчув щось
            # добре» belongs both to the gift and to having eaten
            if any(p.pred == said.pred and p.args == said.args for p in scene.props):
                continue
            scene.props.append(said)


def _questions(scene: Scene, world: World, cast: dict[str, Entity]) -> list[Question]:
    """Questions are derived from state and links, not written by hand."""
    asked: list[Question] = []

    # "where is the thing" — from the final world state
    for fact in sorted(world.facts):
        if fact[0] == "at" and fact[1] in cast and fact[2] in cast:
            holder, theme = cast[fact[2]], cast[fact[1]]
            about = Prop("be_at", {"theme": theme, "holder": holder})
            asked.append(Question(Ask.WHERE, about, entity=holder))
            break

    # "why" — the cause is either declared by the action or the previous
    # sentence; a contrast («але не знайшла») only with a declared cause
    for i, prop in enumerate(scene.props):
        if not i or not (prop.link == "so" or prop.link == "but" and prop.because):
            continue
        # a declared cause the story never said cannot be the answer, and
        # the sentence before is then no cause either
        cause = (next((p for p in scene.props if p.pred == prop.because), None)
                 if prop.because else scene.props[i - 1])
        if cause is None:
            continue
        asked.append(Question(Ask.WHY, prop, cause=cause))
        break

    # "who did it" — the first action, not an opening sentence
    for prop in scene.props:
        if prop.action and "agent" in prop.args:
            asked.append(Question(Ask.WHO, prop, entity=prop.arg("agent")))
            break

    # "does X know where the thing is" — knowledge is state too, and can
    # be asked about
    for prop in reversed(scene.props):
        if prop.pred in ("know_where", "not_know_where"):
            knows = ("knows_where", prop.arg("experiencer").key,
                     prop.arg("theme").key) in world.facts
            # a question about a negative sentence: «чи правда, що не знав»
            # — the answer is the opposite of whether X actually knows
            # asked about now, at the end of the story: «чи знає»
            now = Prop(prop.pred, prop.args, tense="pres")
            asked.append(Question(Ask.YESNO, now,
                                  yes=knows if prop.pred == "know_where" else not knows))
            break

    # "is the thing really where he thinks" — the question a false-belief
    # scenario exists for: belief versus reality
    for prop in scene.props:
        if prop.pred != "think_where":
            continue
        theme, place = prop.arg("patient"), prop.arg("place")
        about = Prop("thing_in_place", {"theme": theme, "place": place}, tense="pres")
        asked.append(Question(Ask.YESNO, about,
                              yes=("at_place", theme.key, place.key) in world.facts))
        break

    # "how does X feel" — the last feeling, since it describes the ending
    for prop in reversed(scene.props):
        if prop.pred in ("feel_good", "feel_bad"):
            asked.append(Question(Ask.FEEL, prop, good=prop.pred == "feel_good"))
            break
    return asked
