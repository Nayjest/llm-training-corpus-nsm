"""Сцени як послідовність пропозицій — без прив'язки до мови.

Сюжет описаний у наборі (`core/packs/*.yaml`): хто в сцені, з чого
починається світ, які дії відбуваються. Там же лежать самі дії — з
передумовами, наслідками для стану і тим, що з них випливає. Крок, чия
передумова не склалась, просто не відбувається.

Мовою це все стає текстом у `realize.py`. Тут — лише зміст.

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
PEOPLE_IN_LANGUAGE = 12          # скільки імен має кожна мова


class Concept(str, Enum):
    """Що це за учасник — слово для нього добирає мова."""

    PERSON = "person"
    THING = "thing"
    FOOD = "food"
    HOME = "home"
    PEOPLE = "people"


@dataclass(frozen=True, slots=True)
class Entity:
    """Учасник сцени: ключ для посилань + поняття + номер імені."""

    key: str
    concept: Concept
    name_index: int = 0


@dataclass(frozen=True, slots=True)
class Prop:
    """Одна пропозиція: предикат, аргументи за ролями, зв'язка з попереднім."""

    pred: str
    args: dict[str, Entity] = field(default_factory=dict)
    link: str = ""
    tense: str = "past"
    action: str = ""              # з якої дії постало речення (порожнє — зачин)
    because: str = ""             # предикат-причина, оголошений дією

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
    """Питання до сцени і відповідь, яку знає сама сцена."""

    kind: Ask
    about: Prop
    cause: Prop | None = None
    entity: Entity | None = None
    yes: bool = True
    good: bool = True


@dataclass(slots=True)
class Scene:
    """Готова сцена: ланцюг пропозицій і питання до нього."""

    pattern: str
    props: list[Prop] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Scenario:
    """Сюжет із набору: хто, з чого починається світ, які дії."""

    id: str
    pack: str
    people: list[str]
    things: dict[str, str]
    start: list[list[str]]
    opening: list[dict]
    steps: list[dict]
    vary: list[dict]             # гілки: {on: факт, off: факт}
    after: str = ""              # продовження: кінець того сюжету — наш початок

    @classmethod
    def of(cls, r: dict) -> Scenario:
        return cls(r["scenario"], r.get("pack", ""), r["people"],
                   r.get("things") or {}, r.get("start", []),
                   r.get("opening", []), r.get("steps", []), r.get("vary", []),
                   r.get("after", ""))


@dataclass(slots=True)
class Library:
    """Завантажені набори: дії та доступні сюжети."""

    actions: dict
    scenarios: dict[str, Scenario]
    packs: list[str]

    @classmethod
    def load(cls, packs: list[str] | None = None) -> Library:
        actions, records, chosen = read_packs(packs)
        return cls(actions, {r["scenario"]: Scenario.of(r) for r in records}, chosen)

# семантичний клас у сценарії → поняття мови
_CONCEPTS = {"thing": [Concept.THING], "food": [Concept.FOOD],
             "thing_or_food": [Concept.THING, Concept.FOOD],
             "home": [Concept.HOME], "people": [Concept.PEOPLE]}


def _cast_entities(chain: list[Scenario], rng: random.Random) -> dict[str, Entity]:
    """Учасники на весь ланцюг: ключі спільні, тож продовження бачить тих самих."""
    people: list[str] = []
    things: dict[str, str] = {}
    for scenario in chain:
        people += [k for k in scenario.people if k not in people]
        things |= scenario.things
    names = rng.sample(range(PEOPLE_IN_LANGUAGE), len(people))
    cast = {key: Entity(key, Concept.PERSON, index)
            for key, index in zip(people, names)}
    for key, kind in things.items():
        cast[key] = Entity(key, rng.choice(_CONCEPTS[kind]))
    return cast


def _prop(pred: str, spec: dict, cast: dict[str, Entity], link: str = "",
          tense: str = "past", action: str = "", because: str = "") -> Prop:
    args = {role: cast[key] for role, key in spec.items() if key in cast}
    return Prop(pred, args, link, tense, action, because)


def generate(library: Library, rng: random.Random, only: str = "") -> Scene:
    """Виконати сюжет разом із тим, що йому передує, і зібрати сцену.

    `after` дає композицію: кінець одного сюжету стає початком іншого,
    тож із наявних частин виходять довші історії без нових слів.
    """
    scenario = library.scenarios[only or rng.choice(list(library.scenarios))]
    chain = [scenario]
    while chain[0].after:
        chain.insert(0, library.scenarios[chain[0].after])
    return run(library, chain, rng)


def run(library: Library, chain: list[Scenario], rng: random.Random) -> Scene:
    """Execute a chain of scenarios — including ones assembled on the fly.

    Dictionary patterns build a throw-away scenario around a single action
    to show a word in use, so this must not be limited to scenarios that
    live in a pack.
    """
    cast = _cast_entities(chain, rng)
    world = World()
    scene = Scene(chain[-1].id)
    for part in chain:
        _play(part, library, world, cast, scene, rng)
    scene.questions = _questions(scene, world, cast)
    return scene


def _play(scenario: Scenario, library: Library, world: World,
          cast: dict[str, Entity], scene: Scene, rng: random.Random) -> None:
    """Програти один сюжет у вже наявному світі, дописавши речення в сцену."""
    world.facts |= {tuple(f) for f in scenario.start}
    # необов'язкові факти дають гілки: крок, чия передумова не склалась,
    # просто не відбудеться, а зачин із `when` не прозвучить
    for branch in scenario.vary:
        if rng.random() >= 0.5:
            continue
        world.facts.add(tuple(branch["on"]))
        world.facts.discard(tuple(branch.get("off", [])))

    # Перша фраза вводить річ, а рядки зі зв'язкою («тому», «після цього»)
    # спираються на попередній — їх чіпати не можна. Решту можна міняти
    # місцями, і це дає варіант тексту задарма.
    linked = next((i for i, line in enumerate(scenario.opening) if line.get("link")),
                  len(scenario.opening))
    head = scenario.opening[:linked]
    intro = head[:1] + [l for l in head[1:]
                        if l["pred"] in ("be_at", "be_free")]
    free = [l for l in head if l not in intro]
    opening = intro + rng.sample(free, len(free)) + scenario.opening[linked:]
    said = {(p.pred, tuple(sorted(e.key for e in p.args.values())))
            for p in scene.props}
    for line in opening:
        if "when" in line and tuple(line["when"]) not in world.facts:
            continue
        spec = line.get("args", {})
        if (line["pred"], tuple(sorted(spec.values()))) in said:
            continue                    # це вже сказано в попередній частині
        scene.props.append(_prop(line["pred"], line.get("args", {}), cast,
                                 line.get("link", ""), line.get("tense", "past"),
                                 because=line.get("because", "")))

    for step in scenario.steps:
        action = library.actions[step["action"]]
        binding = {role: key for role, key in step.items()
                   if role not in ("action", "link")}
        if not world.can(action, binding):
            continue                        # передумова не склалась — крок пропущено
        world.apply(action, binding)
        scene.props.append(_prop(action.say, binding, cast,
                                 step.get("link", action.link),
                                 action=action.id, because=action.because))
        for entail in action.entails:
            spec = {role: binding.get(key, key) for role, key in entail.args.items()}
            said = _prop(entail.pred, spec, cast, entail.link,
                         entail.tense, because=action.because)
            # ту саму пропозицію двічі казати не треба: «відчув щось добре»
            # належить і даруванню, і тому, що з'їв
            if any(p.pred == said.pred and p.args == said.args for p in scene.props):
                continue
            scene.props.append(said)


def _questions(scene: Scene, world: World, cast: dict[str, Entity]) -> list[Question]:
    """Питання виводяться зі стану й зі зв'язок, а не пишуться руками."""
    asked: list[Question] = []

    # «де річ» — з кінцевого стану світу
    for fact in sorted(world.facts):
        if fact[0] == "at" and fact[1] in cast and fact[2] in cast:
            holder, theme = cast[fact[2]], cast[fact[1]]
            about = Prop("be_at", {"theme": theme, "holder": holder})
            asked.append(Question(Ask.WHERE, about, entity=holder))
            break

    # «чому» — причина або оголошена дією, або це попереднє речення
    for i, prop in enumerate(scene.props):
        if not prop.link == "so" or not i:
            continue
        cause = next((p for p in scene.props if p.pred == prop.because),
                     scene.props[i - 1])
        asked.append(Question(Ask.WHY, prop, cause=cause))
        break

    # «хто це зробив» — перша дія, а не речення зачину
    for prop in scene.props:
        if prop.action and "agent" in prop.args:
            asked.append(Question(Ask.WHO, prop, entity=prop.arg("agent")))
            break

    # «чи знає, де річ» — знання теж стан, і його теж можна спитати
    for prop in reversed(scene.props):
        if prop.pred in ("know_where", "not_know_where"):
            knows = ("knows_where", prop.arg("experiencer").key,
                     prop.arg("theme").key) in world.facts
            # питання про заперечне речення: «чи правда, що не знав» —
            # відповідь протилежна тому, чи знає насправді
            asked.append(Question(Ask.YESNO, prop,
                                  yes=knows if prop.pred == "know_where" else not knows))
            break

    # «чи справді річ там, де він думає» — питання, задля якого сюжет із
    # хибним переконанням і потрібен: уявлення проти дійсності
    for prop in scene.props:
        if prop.pred != "think_where":
            continue
        theme, place = prop.arg("patient"), prop.arg("place")
        about = Prop("thing_in_place", {"theme": theme, "place": place})
        asked.append(Question(Ask.YESNO, about,
                              yes=("at_place", theme.key, place.key) in world.facts))
        break

    # «що відчуває» — останнє почуття, бо воно й описує кінець історії
    for prop in reversed(scene.props):
        if prop.pred in ("feel_good", "feel_bad"):
            asked.append(Question(Ask.FEEL, prop, good=prop.pred == "feel_good"))
            break
    return asked
