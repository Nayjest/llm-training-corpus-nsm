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
  (`table`), and the text tells the rest;
- `summary`: the text as it is, and a question first that asks to retell
  it, answered in one sentence that keeps the main events: «Назар сховав
  книжку, а Дарина довго шукала її й нарешті знайшла» (`summary`);
- `dialogue`: the two people say what they did themselves, a few lines
  of direct speech in place of the text, and only the questions those
  lines answer (`dialogue`): «— Назаре, я довго шукала книжку!»
  «— Дарино, я сховав її.» «— А я нарешті знайшла її!»;
- `told`: the story as the answer to a request, as a chat asks for one:
  «Розкажи історію про кота.» — the scene's main thing or animal, the
  one a title would name, or nothing: «Розкажи історію.» Then the
  questions, as the user asks them (`told`).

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
import re
from collections import Counter
from dataclasses import replace
from itertools import groupby

from nsm.core import talk
from nsm.core.realize import (MARKS, WINDOW, Language, Mention, _repeats, _speech, _State, capitalized,
                              steps, stopped)
from nsm.core.story import (ASKED, BEFORE, Ask, Concept, Entity, Prop, Question, Scene, _draw,
                            stepping)

# how often each form is drawn, out of 100
LAYOUTS = {"plain": 60, "titled": 15, "asked_first": 15, "listed": 10}
# of the plain scenes its two people can say as a dialogue, how many are
# told so, out of 100; then of the plain ones a retelling can say, how many
# get one. Few scenes can (`turns`, `retold`), so each takes half of them;
# only plain scenes, so no scene laid out otherwise changes its layout
RETOLD = {"dialogue": 50, "summary": 50}
# of the plain scenes left, how many are told as the answer to a request
# for a story, out of 100; and of those with a main thing, how many ask
# for a story about it rather than any story
TOLD = 20
ABOUT = 75
# what a title may name: what a scene is about, not where it lies or who
# plays
TOPICS = frozenset({Concept.THING, Concept.TOY, Concept.FOOD, Concept.DRINK, Concept.CLOTHES,
                    Concept.ANIMAL, Concept.MATTER, Concept.SEED, Concept.MEDICINE,
                    Concept.DISH, Concept.FEED, Concept.HOMEMADE})
# a word too general to be what a story is about: «Їжа», "The food"
VAGUE = frozenset({"food"})
# how a told line ends; a title ends in none of these
ENDS = (".", "!", "?", "…", "»", "”", "“", '"', ")", ":")
# a table of the opening: its kind, and the facts that make a row of it
TABLES = {"has": ("be_at", "have_n"), "where": ("be_spot",)}
# what an opening says of the same kind that no row says: «had a pear
# and a carrot», «a pencil near him» — then no table, as it would leave
# that out of who has what
UNTABLED = {"has": ("have_two", "have_pair", "have_pet"), "where": ("be_free", "all_in_n")}
# how often a scene whose opening a table can say is told with one, out
# of 100; it comes before the other forms
TABLE = 30
# a retelling (`summary`): the steps a story has at least, so that a
# retelling leaves some out, and the words it says at most
RETOLD_STEPS = 3
RETELLING_WORDS = 24
WORD = re.compile(r"\w+(?:['’]\w+)*")
# a search a dialogue starts with, said to the one who hid, took or moved
# the thing: «Назаре, я довго шукала книжку!» (`turns`)
SOUGHT = frozenset({"search", "look_in", "look_spot"})


def render(lang: Language, scene: Scene, rng: random.Random | None = None) -> str:
    """The scene told, then laid out in its form."""
    if tabled(scene)[0] and _draw(scene, "form:table").randrange(100) < TABLE:
        return table(lang, scene, rng)
    form = retelling(lang, scene) or layout(scene)
    if form == "told":
        return told(lang, scene, lang.render(scene, rng=rng))
    if form == "listed" and listable(scene):
        return lang.render(scene, rng=rng, listed=True)
    if form == "dialogue":
        return dialogue(lang, scene)
    return lay(lang, scene, lang.render(scene, rng=rng), form)


def ids(lang: Language, scene: Scene) -> set[str]:
    """What the form says besides the scene, for the record's level: a
    question first is framed «Read the text and answer the question», a
    retelling is asked for, a dialogue says «I» and «you»."""
    if tabled(scene)[0] and _draw(scene, "form:table").randrange(100) < TABLE:
        return set()
    form = retelling(lang, scene) or layout(scene)
    if form == "asked_first" and scene.questions:
        return {"form:asked_first"}
    return {f"form:{form}"} if form in RETOLD or form == "told" else set()


def retelling(lang: Language, scene: Scene) -> str:
    """"dialogue" or "summary" for a plain scene drawn to be told so
    (`RETOLD`) that can be; "" otherwise. Each is the scene's own draw."""
    if layout(scene) != "plain":
        return ""
    if turns(lang, scene) and _draw(scene, "form:as_dialogue").randrange(100) < RETOLD["dialogue"]:
        return "dialogue"
    if summary(lang, scene) and _draw(scene, "form:as_summary").randrange(100) < RETOLD["summary"]:
        return "summary"
    if _draw(scene, "form:as_told").randrange(100) < TOLD:
        return "told"
    return ""


def asked_for(scene: Scene) -> Entity | None:
    """What a request for the story names: the scene's main thing, the
    one a title would, in `ABOUT` of the scenes that have one; else
    nothing, and any story is asked for."""
    things = _central(scene)[1]
    if things and _draw(scene, "form:told:about").randrange(100) < ABOUT:
        return things[0]
    return None


def request(lang: Language, scene: Scene) -> str:
    """«Розкажи історію про кота.», "Tell me a story about a cat.", or
    «Розкажи історію.»: the scene's own draw of the wordings."""
    g = lang.forms["told"]
    thing = asked_for(scene)
    wordings = listed(g["about"] if thing is not None else g["any"])
    said = _draw(scene, "form:told:ask").choice(wordings)
    if thing is not None:
        said = said.format(x=lang.noun(thing, g["case"], known=False))
    return capitalized(lang._euphonic(said))


def told(lang: Language, scene: Scene, text: str) -> str:
    """`text`, the scene told plainly with its questions after it, as the
    answer to a request for a story: the request, the story as the
    answer, then the questions."""
    story, *asked = text.split("\n")
    return "\n".join([f"> {request(lang, scene)}", f"< {story}", *asked])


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
    if form == "summary" and (retold := summary(lang, scene, story)):
        ask = _draw(scene, "form:retell").choice(listed(lang.forms["summary"]["ask"]))
        return "\n".join([story, f"> {ask}", f"< {retold}", *asked])
    if form == "asked_first" and asked:
        # never a bare follow-up («Чому?», «А потім?», «А книжка?»), nor
        # the question it follows: it would ask of nothing, or follow another
        fixed, where = lang.bare_lines()

        def bare(k: int) -> bool:
            return k < len(asked) // 2 and (asked[2 * k] in fixed or bool(where.fullmatch(asked[2 * k])))

        free = [k for k in range(len(asked) // 2) if not bare(k) and not bare(k + 1)]
        if not free:
            return text
        i = 2 * free[_draw(scene, "form:asked").randrange(len(free))]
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


def requested(lines: list[str]) -> bool:
    """Whether a story is told as the answer to a request (`told`): the
    request, then the story on an answer line, which no other form has."""
    return len(lines) > 1 and lines[0].startswith("> ") and lines[1].startswith("< ")


def pairs(text: str) -> list[tuple[str, str]]:
    """The questions of a record and their answers, in any form: a
    question asked before the text is answered after it; a request for
    the story is no question of it."""
    found, asked = [], None
    lines = text.split("\n")
    for line in lines[2:] if requested(lines) else lines:
        if line.startswith("> "):
            asked = line[2:]
        elif line.startswith("< ") and asked is not None:
            found.append((asked, line[2:]))
            asked = None
    return found


def body(text: str) -> list[str]:
    """The told lines of a record: no question, no answer, no title; a
    story told as the answer to a request, without the request."""
    if requested(told := text.split("\n")):
        return [told[1][2:]]
    lines = [line for line in told if not line.startswith(("> ", "< "))]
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


# ---- a retelling and a dialogue --------------------------------------------
def retold(lang: Language, scene: Scene) -> list[list[list[Prop]]]:
    """What a retelling keeps (`summary`, `dialogue`): the runs of the last
    two who act, each the steps one did in a row, two at most, a step its
    event and what failed of it — «шукав його там, але не знайшов». Where
    the story has a main thing (`_central`), only the steps about it:
    «Назар сховав книжку, а Дарина довго шукала її», not that she went to
    him first. A step said in direct speech stays out: a retelling says
    what was done. [] where fewer than two steps are left, or the story
    has too few (`RETOLD_STEPS`) to leave any out. A story of one who acts
    alone is no retelling: its last two steps, «одягнувся й поснідав»,
    are not what it is about. [] then, and where one of the two is left.
    Nor is a retelling one that keeps one of two alike steps: «Ярослав
    подарував йому чашку» says nothing of the gift before it."""
    _, lines = steps(scene.props)
    if len(lines) < RETOLD_STEPS:
        return []
    things = _central(scene)[1]
    kept = []
    for line in lines:
        step = [line[0], *(p for p in line[1:] if p.link == "but")]
        if _actor(step[0]) is None or any(_quotes(lang, p) for p in step):
            continue
        if things and not any(things[0] in p.args.values() for p in step):
            continue
        kept.append(step)
    runs = [list(run)[-2:] for _, run in groupby(kept, key=lambda s: _actor(s[0]).key)][-2:]
    said = {id(step[0]) for run in runs for step in run}
    if {line[0].pred for line in lines if id(line[0]) not in said} & {
            scene_step[0].pred for run in runs for scene_step in run}:
        return []
    return runs if len(runs) == 2 else []


def summary(lang: Language, scene: Scene, story: str = "") -> str:
    """The story retold in one sentence (`retold`): each one's run as the
    story tells it, in one sentence (`_State.brief`), and the runs joined
    by the language's `summary.join` — «Назар сховав книжку, а Дарина
    довго шукала її й нарешті знайшла». "" where a run takes more than one
    sentence, the second says a word of the first again, a thing is named
    twice (`twice`), or the retelling would be long. With the `story` it
    retells, each step in the words the story chose (`_State.echo`) where
    the retelling can be made so."""
    return (story and _summary(lang, scene, story)) or _summary(lang, scene, "")


def _summary(lang: Language, scene: Scene, story: str) -> str:
    runs = retold(lang, scene)
    if not runs:
        return ""
    props = props_said = _relinked(scene, [p for run in runs for step in run for p in step])
    state = _State(rng=_draw(scene, "form:summary"), brief=True, wondered=True,
                   mentions=_known(props), echo=story)
    names = _names(lang, scene)
    pronouns = frozenset(form for table in lang.pronouns.values() for form in table.values())
    clauses = []
    for run in runs:
        said = lang.narrate(props[:sum(map(len, run))], state)
        props = props[sum(map(len, run)):]
        if len(said) != 1 or not said[0].endswith("."):
            return ""
        # no word of the first run again, but a name: «…олівця, а дідусь
        # узяв його й дав Миколі олівець» says the pencil twice
        if clauses and _repeats(clauses[0], said[0], pronouns | {n.lower() for n in names}):
            return ""
        clauses.append(said[0][:-1])
    join = lang.forms["summary"]["join"]
    text = lang._euphonic(stopped(clauses[0] + "".join(
        join.format(s=_lowered(clause, names)) for clause in clauses[1:])))
    if len(text.split()) > RETELLING_WORDS or twice(lang, props_said, text):
        return ""
    return text


def twice(lang: Language, props: list[Prop], text: str) -> list[str]:
    """The things `text` names more than once: «…не міг дістати яйця, а
    Тарас узяв його й дав Олегові яйце». A retelling says a thing once,
    then a pronoun or nothing."""
    words = Counter(WORD.findall(text.lower()))
    things = {e for p in props for e in p.args.values() if e.concept is not Concept.PERSON}
    return sorted(lang.noun(e, "nom", bare=True) for e in things
                  if sum(words[w] for w in {form.lower() for key, form in lang.word(e).items()
                                            if isinstance(form, str)
                                            and key not in ("gender", "object", "first", "first_not")
                                            and " " not in form}) > 1)


def turns(lang: Language, scene: Scene) -> list[tuple[Entity, Entity, list[Prop]]]:
    """Who says what to whom in a dialogue (`dialogue`): the two people of
    a retelling (`retold`) where the second searched for a thing the
    first hid, took or moved. Each tells the other what the other did not
    see: the one who searched speaks first, the other owns up, and the
    first says how it ended — «Назаре, я довго шукала книжку!» «Дарино, я
    сховав її.» «А я нарешті знайшла її!». [] for any other story: two
    people who tell each other what both saw («Я дав тобі грушу.» «Я
    з'їв її.») are no dialogue."""
    runs = retold(lang, scene)
    if not runs:
        return []
    first, last = runs
    hider, seeker = _actor(first[0][0]), _actor(last[0][0])
    if (last[0][0].pred not in SOUGHT or any(step[0].pred in SOUGHT for step in first)
            or not all(e.concept is Concept.PERSON for e in (hider, seeker))
            or not all("agent" in step[0].args for run in runs for step in run)):
        return []
    def flat(run):
        return [p for step in run for p in step]
    said = [(seeker, hider, flat(last[:1])), (hider, seeker, flat(first)),
            (seeker, hider, flat(last[1:]))]
    return [turn for turn in said if turn[2]]


def dialogue(lang: Language, scene: Scene) -> str:
    """The story as its two people say it (`turns`), then the questions
    those lines answer. Each says what they did, in the first person, to
    the other as «ти»; the first line of each names the one it is said to,
    so the reader knows who speaks, and the third answers back: «А я…».
    The one who searched says it with feeling: «…шукала книжку!». The
    questions are the story's own that ask only what the lines say, and
    «who did it» of each step the lines tell where those are few. "" where
    the story is not one of a search (`turns`)."""
    said = turns(lang, scene)
    if not said:
        return ""
    frame = lang.forms["dialogue"]
    seeker = said[0][0]
    props = _relinked(scene, [p for _, _, told in said for p in told])
    state = _State(rng=_draw(scene, "form:dialogue"), brief=True, wondered=True,
                   mentions=_known(props))
    names = _names(lang, scene)
    lines, called = [], set()
    for who, to, told in said:
        state.persons = {who.key: "1", to.key: "2"}
        mine, props = props[:len(told)], props[len(told):]
        # a line starts anew, with no «але» to the line before; `item`
        # keeps its «нарешті»: «А я нарешті знайшла його!»
        if mine[0].link != "finally":
            mine[0] = replace(mine[0], link="")
        own = talk._own(lang, mine)
        sentences = [talk._spoken(lang, line) for line in lang.narrate(own, state, item=True)]
        for prop, original in zip(own, told):     # the questions ask the scene's props
            if prop is not original:
                state.told.pop(id(prop), None)
            if id(prop) in state.told:
                state.told[id(original)] = state.told.pop(id(prop))
            if id(prop) in state.fresh:
                state.fresh[id(original)] = state.fresh.pop(id(prop))
        me = lang.personal("1", who, "nom")
        first = _lowered(sentences[0], names | {me})
        if who.key in called:
            # the frame names the speaker: «А я {s}», so the line does not
            # again: «нарешті я знайшла» → «А я нарешті знайшла»
            if me and re.search(rf"(?<!\w){re.escape(me)}(?!\w)", frame["back"]):
                first = re.sub(rf"(?<!\w){re.escape(me)} ", "", first, count=1)
            sentences[0] = frame["back"].replace("{s}", first)
        else:
            call = lang._fill(frame["call"], Prop("call", {"addressee": to}), None)
            sentences[0] = capitalized(call).replace("{s}", first)
            called.add(who.key)
        # the last sentence, and only it: «Julia, busqué… ¡Pero no lo encontré!»
        if who is seeker and sentences[-1].endswith("."):
            sentences[-1] = frame["feeling"].replace("{s}", sentences[-1][:-1])
        lines.append(lang.talk["prose"]["open"].format(s=" ".join(sentences)))
    told = {id(p) for _, _, props in said for p in props}
    asked = [q for q in scene.questions
             if q.kind in (Ask.WHO, Ask.WHY, Ask.YESNO) and id(q.about) in told
             and (q.cause is None or id(q.cause) in told)]
    whom = {id(q.about) for q in asked if q.kind is Ask.WHO}
    for who, _, props in said:
        for p in props:
            if stepping(p) and id(p) not in whom and len(asked) < ASKED:
                asked.append(Question(Ask.WHO, p, entity=who))
                whom.add(id(p))
    pairs = [lang.question(q, state.told, repr(scene.props), state.fresh) for q in asked]
    return lang._euphonic("\n".join(lines)) + "".join(f"\n> {q}\n< {a}" for q, a in pairs)


def _actor(prop: Prop) -> Entity | None:
    """Who does what a step says: its agent, or who it happens to."""
    return prop.args.get("agent") or prop.args.get("experiencer")


def _quotes(lang: Language, prop: Prop) -> bool:
    """Whether the language tells `prop` in direct speech: «сказав: «Дай…»»."""
    keys = (prop.pred, f"{prop.pred}_{prop.rel}")
    return any(_speech(t) for key in keys for t in listed(lang.templates.get(key, [])))


def _relinked(scene: Scene, props: list[Prop]) -> list[Prop]:
    """`props` with the links a retelling keeps: «але» and «нарешті», and
    any other only where the step it links to is said right before it —
    not «тож» after a step left out. Nothing is told back («Перед тим…»):
    a retelling goes in the order things happened."""
    at = {id(p): i for i, p in enumerate(scene.props)}
    out = []
    for before, prop in zip([None, *props], props):
        near = before is not None and at[id(prop)] == at[id(before)] + 1
        if prop.link == BEFORE or not (prop.link in ("but", "finally") or near):
            prop = replace(prop, link="")
        out.append(prop)
    return out


def _known(props: list[Prop]) -> dict[str, Mention]:
    """The things of a story told again, as said long ago: «the pencil»,
    not «a pencil», and not a pronoun before it is named."""
    return {e.key: Mention(-WINDOW - 2, False, -WINDOW - 2)
            for p in props for e in p.args.values() if e.concept is not Concept.PERSON}


def _names(lang: Language, scene: Scene) -> set[str]:
    """What the scene's people are called in every case where it is
    written with a capital, as a clause may start with it: «Дарина»,
    «Федора», "Grandma", but not «дідусь», which is a word like any other."""
    return {form for p in scene.props for e in p.args.values()
            if e.concept is Concept.PERSON
            for key, form in lang.word(e).items()
            if isinstance(form, str) and key != "gender" and form[:1].isupper()}


def _lowered(clause: str, names: set[str]) -> str:
    """A sentence as the second part of another: «а Дарина…», «а дідусь…»,
    «Pedro, I…» — its first letter small unless it starts a name or a word
    always written so."""
    # the marks of verb-second order are no letters (core/realize.py)
    at = len(clause) - len(clause.lstrip(MARKS))
    first = clause[at:].split(" ", 1)[0].strip("," + MARKS)
    return clause if first in names else clause[:at] + clause[at:at + 1].lower() + clause[at + 1:]
