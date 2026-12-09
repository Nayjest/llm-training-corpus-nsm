"""Presentation forms: the same scene said in more ways.

A story record is its text, then its questions. A form lays the same
text out otherwise and adds no fact the scene does not hold:

- `titled`: a title line first, which names what the scene is about —
  its main thing («Телефон»), its main person and that thing («Ганна й
  телефон»), its two main people («Ганна й Назар»), or its one person;
- `asked_first`: one of the questions before the text, with a frame
  («Прочитай оповідання й дай відповідь.»); its answer comes right after
  the text, then the other questions;
- `listed`: what happened as a numbered list, one step a line — an
  event and what came of it — in the order it happened
  (`Language.listed`), after the opening told as prose;
- a table: where the opening says who has what («У Ганни був телефон»)
  or what lies where, two or more times, a table says it instead
  (`table`), and the text tells the rest.

Most records stay `plain`. The layout, the title and the question asked
first are the scene's own draws (`story._draw`): a form never moves the
draws of the scenes after it, and a scene drawn twice is laid out the
same way. Each language says the frames in the `forms` part of its
grammar.yaml.

    from nsm.core import forms
    print(forms.render(lang, scene, rng))
"""

from __future__ import annotations

import random
from collections import Counter

from nsm.core.realize import Language, capitalized, steps
from nsm.core.story import Concept, Entity, Prop, Scene, _draw, stepping

# how often each form is drawn, out of 100
LAYOUTS = {"plain": 60, "titled": 15, "asked_first": 15, "listed": 10}
# what a title may name: what a scene is about, not where it lies or who
# plays
TOPICS = frozenset({Concept.THING, Concept.TOY, Concept.FOOD, Concept.DRINK, Concept.CLOTHES,
                    Concept.ANIMAL, Concept.MATTER, Concept.SEED, Concept.MEDICINE,
                    Concept.DISH, Concept.FEED, Concept.HOMEMADE})
# a word too general to be what a story is about: «Їжа», "The food"
VAGUE = frozenset({"food"})
# how a told line ends; a title ends in none of these
ENDS = (".", "!", "?", "…", "»", "”", '"', ")", ":")
# a table of the opening: its kind, and the facts that make a row of it
TABLES = {"has": ("be_at", "have_n"), "where": ("be_spot",)}
# what an opening says of the same kind that no row says: «had a pear
# and a carrot», «a pencil near him» — then no table, as it would leave
# that out of who has what
UNTABLED = {"has": ("have_two", "have_pair", "have_pet"), "where": ("be_free", "all_in_n")}
# how often a scene whose opening a table can say is told with one, out
# of 100; it comes before the other forms
TABLE = 30


def render(lang: Language, scene: Scene, rng: random.Random | None = None) -> str:
    """The scene told, then laid out in its form."""
    if tabled(scene)[0] and _draw(scene, "form:table").randrange(100) < TABLE:
        return table(lang, scene, rng)
    form = layout(scene)
    if form == "listed" and listable(scene):
        return lang.render(scene, rng=rng, listed=True)
    return lay(lang, scene, lang.render(scene, rng=rng), form)


def ids(scene: Scene) -> set[str]:
    """What the form says besides the scene, for the record's level: a
    question first is framed «Read the text and answer the question»."""
    if tabled(scene)[0] and _draw(scene, "form:table").randrange(100) < TABLE:
        return set()
    return {"form:asked_first"} if layout(scene) == "asked_first" and scene.questions else set()


def listable(scene: Scene) -> bool:
    """Whether a list says the scene: two steps at least. A room told as
    where things are has none, and one step is no list."""
    return sum(1 for p in scene.props if stepping(p)) >= 2


def tabled(scene: Scene) -> tuple[str, list[Prop]]:
    """The table the scene's opening fills: its kind and the facts of its
    rows, in the order the opening says them; ("", []) where it fills
    none — fewer than two facts of a kind, or one no row says."""
    opening, _ = steps(scene.props)
    for kind, preds in TABLES.items():
        facts = [p for p in opening if p.pred in preds]
        if len(facts) >= 2 and not any(p.pred in UNTABLED[kind] for p in opening):
            return kind, facts
    return "", []


def row(lang: Language, fact: Prop) -> list[str]:
    """A fact as the cells of a row: who and what («Ганна», «Два
    телефони»), or what and where («Телефон», «Під ліжком»)."""
    if fact.pred == "be_spot":
        cells = [lang.noun(fact.args["theme"], "nom", bare=True),
                 lang.spot_phrase(fact.args["place"], "at", fact.rel)]
    else:
        theme = fact.args["theme"]
        cells = [lang.noun(fact.args["holder"], "nom"),
                 lang.counted_phrase(theme, "nom", fact.count) if fact.pred == "have_n"
                 else lang.noun(theme, "nom", bare=True)]
    return [lang._euphonic(capitalized(cell)) for cell in cells]


def table(lang: Language, scene: Scene, rng: random.Random | None = None) -> str:
    """The scene with its opening as a table: a line that says it is how
    things were at first, the table, then the rest told as text —

        На початку:
        | Хто | Що |
        |---|---|
        | Ганна | Телефон |
        | Назар | Чашка |
        Назар попросив у Ганни телефон. …
    """
    kind, facts = tabled(scene)
    frame = lang.forms["table"]
    rows = [frame[kind], *(row(lang, fact) for fact in facts)]
    lines = [f"| {' | '.join(cells)} |" for cells in rows]
    lines.insert(1, "|" + "---|" * len(rows[0]))
    text = lang.render(scene, rng=rng, tabled=frozenset(map(id, facts)))
    return "\n".join([frame["lead"], *lines, text.lstrip("\n")])


def layout(scene: Scene) -> str:
    """The scene's form, drawn by the scene with the weights of LAYOUTS."""
    names = list(LAYOUTS)
    return _draw(scene, "form").choices(names, weights=[LAYOUTS[n] for n in names])[0]


def lay(lang: Language, scene: Scene, text: str, form: str) -> str:
    """`text`, the scene told plainly with its questions after it, laid
    out in `form`; plain where the scene lacks what the form needs. A
    list is told otherwise from the start (`render`)."""
    if form == "titled" and (head := title(lang, scene)):
        return f"{head}\n{text}"
    story, *asked = text.split("\n")
    if form == "asked_first" and asked:
        i = 2 * _draw(scene, "form:asked").randrange(len(asked) // 2)
        frame = _draw(scene, "form:frame").choice(listed(lang.forms["asked_first"]))
        return "\n".join([f"{asked[i]} {frame}", story, asked[i + 1],
                          *asked[:i], *asked[i + 2:]])
    return text


def title(lang: Language, scene: Scene) -> str:
    """What the scene is about, as a title; "" where nobody is in it.

    The main people are those the scene says most about. The main thing
    is one its opening names and the story comes back to: one, not
    counted out, not one of a pair («Дві чашки» would need a numeral,
    «Біла чашка» would give away which one), never called by its kind."""
    people, things = _central(scene)
    options: list[list[Entity]] = []
    if things:
        options += [[things[0]]] + ([[people[0], things[0]]] if people else [])
    if len(people) > 1:
        options.append(sorted(people[:2], key=_first_said(scene)))
    if not options and people:
        options.append(people[:1])
    if not options:
        return ""
    chosen = _draw(scene, "form:title").choice(options)
    words = [lang.noun(e, "nom", known=True) for e in chosen]
    said = words[0] if len(words) == 1 else lang.forms["and"].format(a=words[0], b=words[1])
    return capitalized(lang._euphonic(said))


def pairs(text: str) -> list[tuple[str, str]]:
    """The questions of a record and their answers, in any form: a
    question asked before the text is answered after it."""
    found, asked = [], None
    for line in text.split("\n"):
        if line.startswith("> "):
            asked = line[2:]
        elif line.startswith("< ") and asked is not None:
            found.append((asked, line[2:]))
            asked = None
    return found


def body(text: str) -> list[str]:
    """The told lines of a record: no question, no answer, no title."""
    lines = [line for line in text.split("\n") if not line.startswith(("> ", "< "))]
    if len(lines) > 1 and not lines[0].endswith(ENDS):
        lines = lines[1:]
    return lines


def _central(scene: Scene) -> tuple[list[Entity], list[Entity]]:
    """The scene's people, the most said about first, and the things a
    title may name, the same way."""
    said: Counter[Entity] = Counter()
    opening, counted = set(), set()
    # a thing also called by its kind («поклав фрукт…»): which one it is,
    # the text keeps back
    words: dict[str, set[str]] = {}
    for prop in scene.props:
        for entity in prop.args.values():
            words.setdefault(entity.key, set()).add(entity.object)
    renamed = {key for key, objects in words.items() if len(objects) > 1}
    for prop in scene.props:
        for entity in prop.args.values():
            said[entity] += 1
            if not prop.action:
                opening.add(entity)
            if prop.count > 1:
                counted.add(entity)
    first = _first_said(scene)
    ranked = sorted(said, key=lambda e: (-said[e], first(e)))
    people = [e for e in ranked if e.concept is Concept.PERSON]
    things = [e for e in ranked if e.concept in TOPICS and e in opening and said[e] > 1
              and e not in counted and not e.alike and e.object not in VAGUE
              and e.key not in renamed]
    return people, things


def _first_said(scene: Scene):
    """An entity → where the scene first says it."""
    order: dict[Entity, int] = {}
    for prop in scene.props:
        for entity in prop.args.values():
            order.setdefault(entity, len(order))
    return lambda entity: order.get(entity, len(order))


def listed(found: str | list[str]) -> list[str]:
    """A grammar entry's variants: a list, or one string."""
    return [found] if isinstance(found, str) else list(found)
