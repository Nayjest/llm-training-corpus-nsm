"""Talk: two people meet and talk.

A scene of a pack ends in a feeling: Тарас засмутився, because Петро did
not give him the pear. A friend who was not there meets him. They greet
each other, she asks how he is, and on «що сталося?» he tells the cause
in his own words, in the first person: «Петро не дав мені груші». The
scene itself is not told; the reader knows it from the talk alone, and
the questions ask it back in the third person: «Чому Тарас засмутився?
— Бо Петро не дав Тарасові груші».

Two more kinds of talk (`KINDS`) take the same scenes. In an apology the
one who did the wrong comes and says sorry, the wrong in the first
person and the other as «ти»: «Вибач мені, будь ласка. Я не дав тобі
груші» — and is forgiven or not. In a request one asks the other, with
«будь ласка», for what the other has, and gets it or hears «Ні. Я не
хочу». In a group talk (`core/group.py`) three or four children choose
a game, and each line moves the group.

One talk is written in one of the classic ways of writing a dialogue,
drawn per record (`LAYOUTS`): script lines, a play with a stage direction
for the inner state, prose with dashes (quotes in English), quotations
after «сказав:», reported speech, a chat log. Each language says how in
the `talk` part of its grammar.yaml; the code here is shared.

A talk about a scene's feeling is told instead, now and then (`CAUSE`),
as a short text of its own (`cause`): the cause and the feeling in one
sentence, joined by «бо» or «тому», and asked how one feels and why:

    Петро не дав Тарасові груші, тому Тарас засмутився.
    > Як почувається Тарас?
    < Сумує.
    > Чому?
    < Бо Петро не дав Тарасові груші.

    from nsm.core import talk
    t = talk.draw(library, rng)
    print(talk.render(lang, t, rng))
"""

from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass, field, replace
from itertools import groupby

from nsm.core import group
from nsm.core.details import candidates
from nsm.core.realize import (CLAUSE, FINAL, INVERT, MARKS, WINDOW, Language, Mention, _State,
                               capitalized, stopped)
from nsm.core.plan import laws
from nsm.core.story import (PEOPLE_IN_LANGUAGE, Ask, Concept, Entity,
                            Library, Prop, Question, narrative_of)

LAYOUTS = ("script", "play", "prose", "quoted", "reported", "chat")
# what a person can tell in their own words: the actions a feeling comes
# from. «Оля сказала мені: «Ні»» — a quote inside a quote — is not one
TOLD = frozenset({"give", "not_give", "eat", "cannot_take",
                  "search", "look_in", "look_spot", "not_find", "find",
                  "wait_in_vain", "plant_seed", "sprout",
                  "passed_test", "failed_test", "got_job", "no_job"})
# how often a scene that ends in this cause is kept, the rest always:
# two scenarios in three end in a gift or a refusal, and «(не) дав мені»
# would be most of what the talks tell (retrospective 2 E8); one scenario
# alone ends in «не змогла дістати», and it would come up as often as
# the refusals of five
KEPT = {"give": 0.4, "not_give": 0.4, "cannot_take": 0.5}
# a cause told with the step it comes from, said before it: «З насінини
# виросла квітка» alone says nothing of the teller; «Я посадила насінину в
# землю. Тож із неї виросла синя квітка» does
AFTER = {"sprout": "plant_seed"}
# news a grown-up brings, good or bad, and no scene tells: «Я склала
# іспит з водіння», «Мене не взяли на роботу»; each comes both ways, so
# a yes-no asks the other one for a «Ні»
NEWS = {"passed_test": True, "failed_test": False, "got_job": True, "no_job": False}
NEWS_SHARE = 0.5     # how often a talk about a feeling is news rather than a scene's end
# what a yes-no question claims instead of what was told, for a «Ні»:
# only news that comes both ways — no one tells «I could reach it», so
# «could she reach it» would always be «ні»
OPPOSITE = {"give": "not_give", "not_give": "give", "not_find": "find", "find": "not_find",
            "passed_test": "failed_test", "failed_test": "passed_test",
            "got_job": "no_job", "no_job": "got_job"}
# what people say rather than tell: each has its words in the grammar;
# `answer_angry` names whom: «Я сердита на Олю!»
ACTS = ("hello", "hello_back", "how_are_you", "answer_good", "answer_bad", "answer_angry",
        "what_happened", "why_good", "sorry", "glad_for", "search_together", "help_offer",
        "thanks", "bye", "apologize", "forgive", "not_forgive", "sorry_again",
        "please_give", "agree_give", "refuse_give", "pity", *group.ACTS)
# a talk about a feeling, an apology for a wrong, a request, children
# choosing a game: how often each
KINDS = {"feeling": 2, "apology": 1, "request": 1, "group": 1}
# a wrong one may come to say sorry for, told by the one who did it
WRONGS = frozenset({"not_give"})
# the stage direction of a play for a line with this act: «Тарас (сумно): Погано.»
MOODS = {"answer_good": "good", "answer_bad": "bad", "answer_angry": "angry",
         "apologize": "guilty", "pity": "bad", "go_home": "bad", "coming": "good"}
FORGIVEN = 0.5       # how often an apology is accepted
GIVEN = 0.5          # how often a request is granted
# a chat's first line by the part of the day the scene ended in; a talk
# lasts a few minutes, so it stays inside that part
HOURS = {"morning": (8, 10), "afternoon": (13, 16), "evening": (18, 20), "midnight": (0, 0), "next_morning": (8, 10),
         "": (12, 16)}
TIMED = 0.5          # how often a morning or an evening hello says so: «Доброго ранку»
BYE = 0.5            # how often a talk ends in goodbyes, where nobody goes to help
TAGGED = 0.3         # prose: how often a line past the first two says who spoke
ATTEMPTS = 1000      # scenes drawn at most to find one that ends in the feeling wanted:
                     # one scenario in about 23 ends sad, not in a search, so 200 in
                     # a row missed once in a release's few thousand sad talks
SEARCH = 0.2         # how often a talk about a feeling is about a search, found or not
SEARCHED = frozenset({"find", "not_find"})
FRIEND = "friend"    # the key of the one who comes; scenes use A, B, C, X…
# what asks for the cause: the answer to it explains, and in reported
# speech joins it — «Марта запитала чому, і він пояснив, що…»
ASKING = frozenset({"why_good", "what_happened"})
JOINED = 18          # words at most in a question and its answer told as one sentence
BARE = 0.5           # how often «чому» right after «як почувається» is asked bare: «Чому?»
CAUSE = 0.5          # how often a scene's feeling is told as a short text (`cause`), not talked of


@dataclass(slots=True)
class Talk:
    """A finished talk: who says what, in turns, and questions about it."""

    pattern: str                 # the scenario the feeling comes from
    speaker: Entity              # who felt
    friend: Entity               # who comes and asks
    turns: list[tuple[Entity, list[Prop]]]
    questions: list[Question]
    layout: str
    clock: tuple[int, int]       # a chat: the hour and minute of its first line
    kind: str = "feeling"        # one of KINDS
    known: frozenset[str] = frozenset()     # what both know: «груші», "the pear"
    people: tuple[Entity, ...] = ()        # a group: who came out to play together
    # what the scene knew of what is told, said or not, and since when
    # (`Scene.since`): «Я знайшла чашку, яку так довго шукала»
    since: dict[tuple[str, ...], int] = field(default_factory=dict)
    # `cause`: the cause and the feeling, and which is told first where
    # both orders join into one sentence (`so`: the cause first)
    story: tuple[Prop, ...] = ()
    so: bool = True

    @property
    def comer(self) -> Entity:
        """Who comes to whom: the friend to the one who felt; the one who
        says sorry or asks, to the other."""
        return self.friend if self.kind == "feeling" else self.speaker

    @property
    def other(self) -> Entity:
        return self.speaker if self.comer is self.friend else self.friend

    @property
    def props(self) -> list[Prop]:
        """Everything said, for what a talk puts into words (`nsm.concepts`)."""
        return [p for _, said in self.turns for p in said]


def ending(scene) -> tuple[Prop, list[Prop]] | None:
    """The feeling a scene ends in and what it comes from: the props of
    the same step, but the feelings and what the step makes obvious. None
    if the scene ends in no good or bad feeling, if someone did something
    to that person after it (told where the thing is, she may not be sad
    any more), or if what it comes from is not a thing one tells."""
    feelings = [i for i, p in enumerate(scene.props) if p.pred in laws().polarity]
    if not feelings:
        return None
    feeling = scene.props[feelings[-1]]
    who = feeling.arg("experiencer").key
    if any(p.action and who in {e.key for role, e in p.args.items() if role != "agent"}
           for p in scene.props[feelings[-1] + 1:]):
        return None
    cause = [p for p in scene.props[:feelings[-1]]
             if p.moment == feeling.moment and not p.obvious
             and p.pred not in laws().polarity and p.pred not in laws().own_cause]
    if not cause or any(p.pred not in TOLD for p in cause):
        return None
    if cause[0].pred in AFTER:
        cause = [p for p in scene.props[:feelings[-1]] if p.pred == AFTER[cause[0].pred]][-1:] + cause
    # «Увечері я шукав…» would say when; the talk happens later the same day
    return feeling, [replace(cause[0], link=""), *cause[1:]]


def draw(library: Library, rng: random.Random, layout: str = "", kind: str = "") -> Talk:
    """A talk of a kind drawn by `KINDS` weights, unless one is given."""
    kind = kind or rng.choices(list(KINDS), weights=list(KINDS.values()))[0]
    if kind == "group":
        return group.draw(rng, layout)
    return {"feeling": _feeling, "apology": _apology, "request": _request}[kind](
        library, rng, layout)


def _saying(library: Library, preds: set[str]) -> list[str]:
    """The scenarios with an action that says one of `preds`."""
    return [name for name, s in library.scenarios.items()
            if any(a in library.actions and library.actions[a].say in preds
                   for a in s.needs)]


def _searching(library: Library, good: bool) -> list[str]:
    """The scenarios with an action that ends a search in a feeling of
    that sign: «знайшов» and glad, «не знайшов» and sad."""
    said = "find" if good else "not_find"

    def ends(action) -> bool:
        preds = {action.say, *(e.pred for e in action.entails)}
        return said in preds and any(laws().polarity.get(p) == good for p in preds)
    return [name for name in _told_everywhere(library)
            if any(a in library.actions and ends(library.actions[a])
                   for a in library.scenarios[name].needs)]


def _told_everywhere(library: Library) -> list[str]:
    """The scenarios every language tells: a talk is drawn once for all of
    them, so its scene is never one only Ukrainian has, its carols."""
    return [name for name, s in library.scenarios.items() if not s.langs]


def _feeling(library: Library, rng: random.Random, layout: str) -> Talk:
    """A scene that ends in a good or a bad feeling, half and half, and
    the talk about it. Now and then (`SEARCH`) the talk is about a search,
    and only then: found or not, half and half too — a sad search is far
    more common among the scenes, and «Чи правда, що Петро знайшов ключ?»
    would nearly always be «ні»."""
    good = rng.random() < 0.5
    if rng.random() < NEWS_SHARE:
        return _news(rng, layout, good)
    search = rng.random() < SEARCH
    names = _searching(library, good) if search else _told_everywhere(library)
    for _ in range(ATTEMPTS):
        scene = narrative_of(library, rng, names)
        found = ending(scene)
        # a friend meets a child, not someone's grandpa: «Привіт, дідусю!»
        # is a grandchild's word
        # and a thing called by its kind is no gift one tells of: not «Kate
        # gave me a vegetable» (pack «kinds»)
        if found and laws().polarity[found[0].pred] == good and not (
                found[0].arg("experiencer").object) and (
                search == (found[1][-1].pred in SEARCHED)) and not any(
                e.object in library.generic for p in found[1] for e in p.args.values()) and (
                rng.random() < KEPT.get(found[1][-1].pred, 1)):
            break
    else:
        raise ValueError("no scenario ends in a feeling to talk about")
    feeling, cause = found
    if not layout and len(cause) == 1 and _short(scene.pattern, feeling, cause):
        return _cause_told(scene, feeling, cause, good, rng)
    speaker = feeling.arg("experiencer")
    used = {e.name_index for p in scene.props for e in p.args.values()
            if e.concept is Concept.PERSON}
    friend = Entity(FRIEND, Concept.PERSON,
                    rng.choice([i for i in range(PEOPLE_IN_LANGUAGE) if i not in used]))
    day = next((p.day for p in reversed(scene.props) if p.day), "")
    turns, first = _turns(speaker, friend, feeling, cause, day, rng)
    questions = [Question(Ask.GREETED, turns[0][1][0], entity=first),
                 # as the talk says it: «Добре.», «Чому Данило почувається
                 # добре?», not «Радий.», «Чому Данило зрадів?» — he only
                 # said he was well
                 Question(Ask.FEEL, replace(feeling, tense="pres"), good=good),
                 Question(Ask.WHY, replace(feeling, tense="pres"), cause=cause[-1], good=good,
                          bare=_bare(scene.pattern, feeling, cause))]
    last = cause[-1]
    if last.pred in OPPOSITE:          # «Чи правда, що Петро дав Тарасові грушу? — Ні.»
        yes = rng.random() < 0.5
        about = last if yes else replace(last, pred=OPPOSITE[last.pred])
        questions.append(Question(Ask.YESNO, about, yes=yes))
    low, high = HOURS[day]
    clock = rng.randint(low, high), rng.randrange(60)
    return Talk(scene.pattern, speaker, friend, turns, questions,
                layout or rng.choice(LAYOUTS), clock, since=_about(scene, cause))


def _short(*scene) -> bool:
    """Whether a scene's feeling is told as a short text (`CAUSE`): a draw
    of its own, so the talks after it stay the same."""
    return random.Random(zlib.crc32(repr(("cause", *scene)).encode("utf-8"))).random() < CAUSE


def _cause_told(scene, feeling: Prop, cause: list[Prop], good: bool, rng: random.Random) -> Talk:
    """The cause and the feeling in one sentence, half of the time the
    cause first, «…, тому Тарас засмутився», half the feeling first, «Тарас
    засмутився, бо…»; then how one feels, by the word the text said,
    why — bare half of the time — and a yes-no of the cause where it
    comes both ways. No one meets, so no one is greeted."""
    speaker = feeling.arg("experiencer")
    so = random.Random(zlib.crc32(repr(("so", scene.pattern, feeling)).encode("utf-8"))).random() < 0.5
    story = (*cause, feeling)
    questions = [Question(Ask.FEEL, feeling, good=good),
                 Question(Ask.WHY, feeling, cause=cause[-1], good=good,
                          bare=_bare(scene.pattern, feeling, cause))]
    last = cause[-1]
    if last.pred in OPPOSITE:
        yes = rng.random() < 0.5
        about = last if yes else replace(last, pred=OPPOSITE[last.pred])
        questions.append(Question(Ask.YESNO, about, yes=yes))
    return Talk(scene.pattern, speaker, speaker, [], questions, "cause", (0, 0),
                since=_about(scene, cause), story=story, so=so)


def _bare(*talk) -> bool:
    """Whether «чому» after «як почувається» is asked as a chat asks it,
    «Чому?», or in full, half and half: both ask the same, and a reader
    learns that. A draw of the talk's own, so the talks after it stay the
    same."""
    return random.Random(zlib.crc32(repr(talk).encode("utf-8"))).random() < BARE


def _about(scene, told: list[Prop]) -> dict[tuple[str, ...], int]:
    """What the scene knew of the people and things the talk tells of:
    the search before the find, though the talk tells only the find."""
    keys = {e.key for p in told for e in p.args.values()}
    return {fact: moment for fact, moment in scene.since.items() if set(fact[1:]) <= keys}


def _news(rng: random.Random, layout: str, good: bool) -> Talk:
    """A grown-up's news, good or bad, that no scene tells: «Я склала іспит
    з водіння» — «Чому Оля почувається добре? — Бо Оля склала іспит з
    водіння»; the yes-no asks it or the other way round, half and half."""
    pred = rng.choice(sorted(p for p, sign in NEWS.items() if sign == good))
    speaker, friend = (Entity(key, Concept.PERSON, index) for key, index in
                       zip(("A", FRIEND), rng.sample(range(PEOPLE_IN_LANGUAGE), 2)))
    feeling = Prop("feel_good" if good else "feel_bad", {"experiencer": speaker})
    news = Prop(pred, {"agent": speaker})
    turns, first = _turns(speaker, friend, feeling, [news], "", rng)
    yes = rng.random() < 0.5
    questions = [Question(Ask.GREETED, turns[0][1][0], entity=first),
                 Question(Ask.FEEL, replace(feeling, tense="pres"), good=good),
                 Question(Ask.WHY, replace(feeling, tense="pres"), cause=news, good=good,
                          bare=_bare(pred, speaker, friend)),
                 Question(Ask.YESNO, news if yes else replace(news, pred=OPPOSITE[pred]), yes=yes)]
    clock = rng.randint(*HOURS[""]), rng.randrange(60)
    return Talk(f"news:{pred}", speaker, friend, turns, questions,
                layout or rng.choice(LAYOUTS), clock)


def _apology(library: Library, rng: random.Random, layout: str) -> Talk:
    """Someone did another a wrong that a scene ends in; now they come
    and say sorry, the wrong in their own words: «Вибач мені, будь ласка.
    Я не дав тобі груші». The other forgives, or not yet."""
    forgiven = rng.random() < FORGIVEN
    names = _saying(library, WRONGS)
    for _ in range(ATTEMPTS):
        scene = narrative_of(library, rng, names)
        found = ending(scene)
        if found and found[1][-1].pred in WRONGS and (
                found[1][-1].arg("recipient").key == found[0].arg("experiencer").key):
            break
    else:
        raise ValueError("no scenario ends in a wrong to say sorry for")
    wrong = found[1][-1]
    culprit, victim = wrong.arg("agent"), wrong.arg("recipient")

    def act(pred: str, who: Entity) -> Prop:
        return Prop(pred, {"agent": who, "addressee": victim if who is culprit else culprit})

    sorry = [act("apologize", culprit), replace(wrong, link="")]
    first = culprit if rng.random() < 0.5 else victim
    if first is culprit:
        turns = [(culprit, [act("hello", culprit)]), (victim, [act("hello_back", victim)]),
                 (culprit, sorry)]
    else:
        turns = [(victim, [act("hello", victim)]), (culprit, [act("hello_back", culprit), *sorry])]
    turns += [(victim, [act("forgive" if forgiven else "not_forgive", victim)]),
              (culprit, [act("thanks" if forgiven else "sorry_again", culprit)])]
    apology = Prop("apologize", {"agent": culprit, "addressee": victim})
    questions = [Question(Ask.GREETED, turns[0][1][0], entity=first),
                 Question(Ask.WHO, apology, entity=culprit),
                 Question(Ask.WHY, apology, cause=sorry[-1]),
                 Question(Ask.YESNO, Prop("forgive", {"agent": victim, "addressee": culprit}),
                          yes=forgiven)]
    clock = rng.randint(*HOURS[""]), rng.randrange(60)
    return Talk(f"apology:{scene.pattern}", culprit, victim, turns, questions,
                layout or rng.choice(LAYOUTS), clock, kind="apology",
                known=frozenset({wrong.arg("patient").key}), since=_about(scene, [wrong]))


def _request(library: Library, rng: random.Random, layout: str) -> Talk:
    """One asks another for a thing the other has, as a scene does it
    (`ask_for`), but in their own words: «Дай мені, будь ласка, грушу».
    The other gives it — «Добре. Ось вона» — or says «Ні. Я не хочу»."""
    given = rng.random() < GIVEN
    names = _saying(library, {"ask_for"})
    for _ in range(ATTEMPTS):
        scene = narrative_of(library, rng, names)
        ask = next((p for p in scene.props if p.pred == "ask_for"), None)
        if ask is not None:
            asker, owner, thing = ask.arg("agent"), ask.arg("addressee"), ask.arg("patient")
            if asker.key != owner.key:
                break
    else:
        raise ValueError("no scenario asks for a thing")
    # a grandchild asks: grandpa does not say «Ні. Я не хочу»
    given = given or bool(owner.object)

    def act(pred: str, who: Entity, **more: Entity) -> Prop:
        return Prop(pred, {"agent": who, "addressee": owner if who is asker else asker, **more})

    please = act("please_give", asker, patient=thing)
    reply = act("agree_give" if given else "refuse_give", owner, patient=thing)
    first = asker if rng.random() < 0.5 else owner
    if first is asker:
        turns = [(asker, [act("hello", asker), please]),
                 (owner, [act("hello_back", owner), reply])]
    else:
        turns = [(owner, [act("hello", owner)]), (asker, [act("hello_back", asker), please]),
                 (owner, [reply])]
    turns.append((asker, [act("thanks" if given else "pity", asker)]))
    gave = Prop("give" if given else "not_give",
                {"agent": owner, "recipient": asker, "patient": thing})
    # «Чи правда, що Оля дала Тарасові грушу?» — what happened, or the opposite
    yes = rng.random() < 0.5
    claim = gave if yes else replace(gave, pred=OPPOSITE[gave.pred])
    why = (Question(Ask.WHY, Prop("thank", {"agent": asker, "addressee": owner}), cause=gave)
           if given else
           Question(Ask.WHY, gave, cause=Prop("not_want", {"experiencer": owner})))
    questions = [Question(Ask.GREETED, turns[0][1][0], entity=first),
                 Question(Ask.WHO, Prop("ask_please", {"agent": asker, "addressee": owner,
                                                       "patient": thing}), entity=asker),
                 why,
                 Question(Ask.YESNO, claim, yes=yes)]
    clock = rng.randint(*HOURS[""]), rng.randrange(60)
    return Talk(f"request:{scene.pattern}", asker, owner, turns, questions,
                layout or rng.choice(LAYOUTS), clock, kind="request")


def _turns(speaker: Entity, friend: Entity, feeling: Prop, cause: list[Prop], day: str,
           rng: random.Random) -> tuple[list[tuple[Entity, list[Prop]]], Entity]:
    """Who says what, in turns that alternate. Either of the two may say
    hello first; the friend asks, hears it out, and answers: glad for
    him, or sorry — and offers to help where the trouble allows. One who
    is angry says with whom: «Я сердита на Олю!»."""
    good = laws().polarity[feeling.pred]
    def act(pred: str, who: Entity, **more: Entity) -> Prop:
        other = friend if who is speaker else speaker
        return Prop(pred, {"agent": who, "addressee": other, **more},
                    day=day if pred == "hello" else "")

    if day and rng.random() >= TIMED:
        day = ""                       # «Привіт» fits any time
    first = friend if rng.random() < 0.5 else speaker
    answer = act("answer_good" if good else "answer_bad", speaker)
    if feeling.pred == "feel_angry":
        answer = act("answer_angry", speaker, other=feeling.arg("other"))
    if first is friend:                # «Привіт, Тарасе! Як справи?» — «Привіт. Погано.»
        turns = [(friend, [act("hello", friend), act("how_are_you", friend)]),
                 (speaker, [act("hello_back", speaker), answer])]
    else:
        turns = [(speaker, [act("hello", speaker)]),
                 (friend, [act("hello_back", friend), act("how_are_you", friend)]),
                 (speaker, [answer])]
    turns += [(friend, [act("what_happened" if not good else "why_good", friend)]),
              (speaker, cause)]
    thing = cause[-1].args.get("patient")
    offer = (None if good else
             "search_together" if cause[-1].pred == "not_find" else
             "help_offer" if cause[-1].pred == "cannot_take" else None)
    reply = [act("glad_for" if good else "sorry", friend)]
    if offer:                          # «Давай шукати його разом!» — «Дякую!»: they go
        reply.append(act(offer, friend, patient=thing))
        turns += [(friend, reply), (speaker, [act("thanks", speaker)])]
    elif rng.random() < BYE:
        turns += [(friend, reply), (speaker, [act("thanks", speaker), act("bye", speaker)]),
                  (friend, [act("bye", friend)])]
    else:
        turns += [(friend, reply), (speaker, [act("thanks", speaker)])]
    return turns, first


# ---- telling it ------------------------------------------------------------
def render(lang: Language, talk: Talk, rng: random.Random) -> str:
    """The talk in its layout, then the questions; a short text's are
    asked in the words it told them with."""
    told: dict[int, str] = {}
    fresh = _fresh(talk)
    lines = (_cause(lang, talk, rng, told, fresh) if talk.layout == "cause"
             else _LAYOUTS[talk.layout](lang, talk, rng))
    text = lang._euphonic("\n".join(lines))
    # As in a story, the events seed the wording. Neither the answer
    # nor the questions drawn for this talk enter the seed.
    salt = repr(talk.turns or talk.story)
    pairs = [lang.question(q, told, salt=salt, fresh=fresh) for q in talk.questions]
    return text + "\n" + "\n".join(f"> {q}\n< {a}" for q, a in pairs)


def _fresh(talk: Talk) -> dict[int, frozenset[str]]:
    """By a told proposition's id, what the talk names first in it: «Andrew
    did not give me a cucumber», so the answer says "a cucumber" too."""
    seen, fresh = set(talk.known), {}
    for _, said in talk.turns:
        for p in said:
            if p.pred not in ACTS:
                keys = {e.key for e in p.args.values()}
                fresh[id(p)] = frozenset(keys - seen)
                seen |= keys
    return fresh


def _pair(lang: Language, talk: Talk) -> Entity:
    """The two of them, for a word that agrees with both: «juntos» unless
    both are women, «juntas» then."""
    return next((e for e in (talk.speaker, talk.friend) if lang.gender(e) == "m"),
                talk.speaker)


def _fill(lang: Language, talk: Talk, template: str, prop: Prop) -> str:
    return lang._fill(template, replace(prop, args={**prop.args, "pair": _pair(lang, talk)}),
                      state=None)


def _formula(lang: Language, talk: Talk, prop: Prop, rng: random.Random) -> str:
    """What one says: «Привіт, Тарасе!», by the time of day if it says
    one: «Доброго ранку, Тарасе!»."""
    key = f"{prop.pred}_{prop.day}" if f"{prop.pred}_{prop.day}" in lang.talk else prop.pred
    return capitalized(_fill(lang, talk, _variant(lang.talk[key], rng), prop))


def _variant(found: str | list[str], rng: random.Random) -> str:
    return found if isinstance(found, str) else rng.choice(found)


def _own(lang: Language, told: list[Prop]) -> list[Prop]:
    """The cause in a teller's words: a language may say it otherwise
    when a person is «я» or «він» — «Pedro me dio la pera», not «Pedro
    se la dio a mí» (`told_<pred>` among its templates)."""
    return [replace(p, pred=f"told_{p.pred}") if f"told_{p.pred}" in lang.templates else p
            for p in told]


def _spoken(lang: Language, line: str) -> str:
    """A told sentence as people say it, where the language contracts
    (`talk.spoken`): "I didn't get the job", not "I did not get the job"."""
    for full, short in lang.talk.get("spoken", {}).items():
        line = re.sub(rf"\b{full}\b", short, line)
        line = re.sub(rf"\b{capitalized(full)}\b", capitalized(short), line)
    return line


def _said(lang: Language, talk: Talk, who: Entity, said: list[Prop],
          rng: random.Random) -> list[str]:
    """A turn as its speaker says it: what one says, and what one tells
    in sentences, oneself in the first person and the one spoken to in
    the second — «Я шукав м'яч під ліжком, але не знайшов його», «Я не
    дав тобі груші»."""
    other = talk.friend if who is talk.speaker else talk.speaker
    lines: list[str] = []
    for is_told, part in groupby(said, key=lambda p: p.pred not in ACTS):
        if is_told:
            told = _own(lang, list(part))
            state = _State(rng=rng, persons={who.key: "1", other.key: "2"}, composed=True,
                           mentions=_known(talk), details=candidates(told, talk.since))
            lines += [_spoken(lang, line) for line in lang.narrate(told, state)]
        else:
            lines += [_formula(lang, talk, p, rng) for p in part]
    return lines


def _known(talk: Talk) -> dict[str, Mention]:
    """What both know, as if said long ago: «груші», "the pear", never
    "a pear", and not a pronoun either."""
    return {key: Mention(-WINDOW - 2, False, -WINDOW - 2) for key in talk.known}


def _mood(lang: Language, talk: Talk, who: Entity, said: list[Prop]) -> str:
    """A stage direction for a line that says how one feels: «(сумно)»,
    «(сердито)», «(винувато)»."""
    for p in said:
        if p.pred in MOODS:
            mood = lang.talk["mood"][MOODS[p.pred]]
            return _fill(lang, talk, mood, Prop("mood", {"agent": who}))
    return ""


def _script(lang: Language, talk: Talk, rng: random.Random, play: bool = False) -> list[str]:
    """«Оля: Привіт, Тарасе! Як справи?»; in a play, «Тарас (сумно): Погано.»"""
    lines = []
    for who, said in talk.turns:
        name = capitalized(lang.noun(who, "nom"))          # «Дідусь:», not «дідусь:»
        mood = _mood(lang, talk, who, said) if play else ""
        head = f"{name} ({mood})" if mood else name
        lines.append(f"{head}: {' '.join(_said(lang, talk, who, said, rng))}")
    return lines


def _play(lang: Language, talk: Talk, rng: random.Random) -> list[str]:
    return _script(lang, talk, rng, play=True)


def _chat(lang: Language, talk: Talk, rng: random.Random) -> list[str]:
    """«[18:05] Оля: Привіт, Тарасе!» — a minute or two between lines."""
    hour, minute = talk.clock
    lines = []
    for i, (who, said) in enumerate(talk.turns):
        if i:
            minute += rng.randint(0, 2)
            hour, minute = hour + minute // 60, minute % 60
        text = " ".join(_said(lang, talk, who, said, rng))
        lines.append(f"[{hour:02d}:{minute:02d}] {capitalized(lang.noun(who, 'nom'))}: {text}")
    return lines


def _lead(lang: Language, talk: Talk) -> str:
    """Prose begins with one coming to the other: «Оля пішла до Тараса.»
    A group comes out to play: «Оля, Тарас і Марта вийшли погратися.»"""
    if talk.people:
        *rest, last = [lang.noun(k, "nom") for k in talk.people]
        names = ", ".join(rest) + lang.talk["group_and"] + last
        prop = Prop("lead", {f"group{i}": k for i, k in enumerate(talk.people)})
        template = lang.talk["group_lead"].replace("{names}", names)
        return stopped(capitalized(_fill(lang, talk, template, prop)))
    prop = Prop("lead", {"agent": talk.comer, "addressee": talk.other})
    return stopped(capitalized(_fill(lang, talk, lang.talk["lead"], prop)))


def _tag(lang: Language, talk: Talk, who: Entity, sentence: str, answers: bool = False) -> str:
    """Who spoke, after the words: «сказала Оля», «спитала Оля», and
    after a question «відповіла Оля»."""
    key = ("asked" if sentence.endswith("?") else
           "answered" if answers and "answered" in lang.talk else "said")
    return _fill(lang, talk, lang.talk[key], Prop("tag", {"agent": who}))


def _alternates(lang: Language, talk: Talk) -> bool:
    """Two of different genders: «він» and «вона» each say who, so the
    one who speaks need not be named every time. Three or four children
    are named."""
    return not talk.people and lang.gender(talk.speaker) != lang.gender(talk.friend)


def _subject(template: str, pronoun: bool, drop: bool = False) -> str:
    """«{agent:nom} відповів…» with the one who speaks as «він». Not left
    out even where a language may drop it: the subject changes from line
    to line, and «Le preguntó» after «Silvia respondió» reads as Silvia.
    `drop` — the frame leaves it out all the same, where the verb's own
    form says who: «Zapytała: „Co się stało?”»."""
    head = "{agent:nom} "
    if not (pronoun and template.startswith(head)):
        return template
    return template[len(head):] if drop else "{agent:nom:pron} " + template[len(head):]


def _prose(lang: Language, talk: Talk, rng: random.Random) -> list[str]:
    """Dialogue inside narration: «— Погано, — сказав Тарас. — Петро не дав
    мені груші.» The first two lines say who speaks, later ones now and
    then: the two take turns, so the reader can follow. In a group
    every line says it: three or four do not take turns."""
    frame = lang.talk["prose"]
    lines = [_lead(lang, talk)]
    last = ""
    for i, (who, said) in enumerate(talk.turns):
        first, *rest = _said(lang, talk, who, said, rng)
        answers, last = last.endswith("?"), (rest or [first])[-1]
        if i >= 2 and not talk.people and rng.random() >= TAGGED:
            lines.append(frame["open"].format(s=" ".join([first, *rest])))
            continue
        mark = first[-1] in "!?"
        key = ("more_" if rest else "") + ("mark" if mark else "stop")
        tag = _tag(lang, talk, who, first, answers)
        lines.append(frame[key].format(s=first if mark else first[:-1],
                                       tag=tag, rest=" ".join(rest)))
    return lines


def _quoted(lang: Language, talk: Talk, rng: random.Random) -> list[str]:
    """Words after the one who says them: «Тарас сказав: «Погано».» Where
    the language puts the full stop after the quote, it goes there. Words
    after a question answer it: «Оля відповіла: «Не дуже».» The lead
    names the one who comes; after a name the next line may say «він» or
    «вона», if that says who (`_alternates`): «Він запитав: «Що сталося?»»."""
    frame = lang.talk["quoted"]
    lines = [_lead(lang, talk)]
    named, last = True, ""
    for who, said in talk.turns:
        sentences = _said(lang, talk, who, said, rng)
        text = " ".join(sentences)
        key = ("asked" if text.endswith("?") else
               "answered" if last.endswith("?") and "answered" in frame else "said")
        pronoun = named and _alternates(lang, talk)
        template, named, last = (_subject(frame[key], pronoun, frame.get("drop", False)),
                                 not pronoun, text)
        if frame.get("outside") and text.endswith("."):
            text = text[:-1]
        line = capitalized(_fill(lang, talk, template, Prop("tag", {"agent": who}))
                           ).replace("{text}", text)
        lines.append(stopped(line) if frame.get("outside") else line)
    return lines


def _reported(lang: Language, talk: Talk, rng: random.Random) -> list[str]:
    """Indirect speech: «Оля привіталася з Тарасом і запитала, як у нього
    справи. Тарас відповів, що погано.» A turn is one sentence; the
    goodbyes of both are told once. After a sentence that names who
    speaks, the next may say «він» or «вона», if that says who
    (`_alternates`) or the same one goes on. What one tells joins the turn it is part of if both
    are short: «Петро попросив у неї вибачення й сказав, що не дав їй
    груші». A cause asked for is explained, in the same sentence as the
    question if both are short: «Оля запитала, що сталося, і він пояснив,
    що Петро не дав йому груші.»"""
    words = lang.talk["reported"]
    sentences, parted = [], False
    named, asked = False, False      # the last sentence named who spoke; only asked why
    for who, said in talk.turns:
        told = [p for p in said if p.pred not in ACTS]
        clauses = []
        for p in said:
            if p.pred not in ACTS:
                continue
            if p.pred == "bye" and parted:
                continue
            parted |= p.pred == "bye"
            template = _variant(words[p.pred], rng)
            if not clauses:
                pronoun = named and _alternates(lang, talk)
                named = template.startswith("{agent:nom} ") and not pronoun
                clauses.append(_fill(lang, talk, _subject(template, pronoun), p))
            elif template.startswith("{agent:nom} "):     # «… і запитала, як …»
                rest = template.removeprefix("{agent:nom} ")
                clauses.append(_and(lang, clauses).format(s=_fill(lang, talk, rest, p)))
            else:                                       # «…, і вони попрощалися»
                clauses.append(_and(lang, clauses, "and_clause").format(
                    s=_fill(lang, talk, template, p)))
        if clauses and told:        # «…попросив у неї вибачення й сказав, що…»
            first, rest = _reported_cause(lang, talk, who, told, rng, "none")
            joined = "".join(clauses) + _and(lang, clauses).format(s=first)
            # not «said sorry to her and said that…»: no word twice
            again = first.split()[0] in "".join(clauses).split()
            if not rest and not again and len(joined.split()) <= JOINED:
                clauses, told = [joined], []
        if clauses:
            sentences.append(stopped(capitalized("".join(clauses))))
        if told:          # «Петро попросив у неї вибачення. Він сказав, що …»
            explains = asked and not clauses and "told_asked" in words
            # «він» says who where the genders differ, and for the one who
            # goes on from a sentence that named him
            pronoun = named and (_alternates(lang, talk) or bool(clauses))
            first, rest = _reported_cause(lang, talk, who, told, rng,
                                          "pron" if pronoun else "name", explains)
            named = not pronoun
            joined = (sentences[-1][:-1]
                      + _and(lang, [sentences[-1][:-1]], "and_clause").format(s=first) + ".")
            if explains and not rest and len(joined.split()) <= JOINED:
                sentences[-1] = joined
            else:
                sentences += [stopped(capitalized(first)), *rest]
        asked = len(clauses) == 1 and said[-1].pred in ASKING
    return [" ".join(sentences)]


def _and(lang: Language, clauses: list[str], key: str = "and") -> str:
    """«і …»; after a clause inside, «, і …»: «сказала, що їй шкода, і …»,
    «zapytał, co się stało, i Kacper wyjaśnił»."""
    inside = "," in "".join(clauses) and "and_comma" in lang.talk
    return lang.talk["and_comma" if inside else key]


def _reported_cause(lang: Language, talk: Talk, who: Entity, told: list[Prop],
                    rng: random.Random, subject: str = "name",
                    explains: bool = False) -> tuple[str, list[str]]:
    """«Тарас сказав, що довго шукав м'яч, але не знайшов його.» The cause
    as the story would tell it, the one who speaks as a pronoun, and in
    the tense the language reports what had happened before: «Taras said
    that he had looked for the ball». Asked for, it is explained: «Тарас
    пояснив, що…» (`told_asked`). `subject` — `name`, `pron` («він
    сказав, що…») or `none`, for a clause joined to one that names him
    («сказав, що…»). The first sentence is given as a clause, not
    capitalized or stopped; the rest as sentences."""
    tense = lang.talk.get("reported_tense")
    props = [replace(p, tense=tense) for p in _own(lang, told)] if tense else _own(lang, told)
    # «había», "had": the tense's auxiliary, not a word said twice
    light = frozenset(form.split()[0] for forms in lang.verbs.values() if tense in forms
                      for form in _leaves(forms[tense]))
    # the one spoken to is «їй» as well, where that says who: «Ігор сказав,
    # що не дав їй води», not «…не дав Ярині води»
    other = talk.friend if who is talk.speaker else talk.speaker
    persons = {who.key: "3", **({other.key: "3"} if _alternates(lang, talk) else {})}
    lines = lang.narrate(props, _State(rng=rng, persons=persons, light=light, composed=True,
                                       mentions=_known(talk),
                                       details=candidates(props, talk.since)))
    names = {lang.noun(e, "nom") for p in told for e in p.args.values()
             if e.concept is Concept.PERSON}
    first = lines[0][:-1]
    # past the marks of verb-second order (core/realize.py)
    at = len(first) - len(first.lstrip(MARKS))
    if first[at:].split()[0].strip(MARKS) not in names:
        first = first[:at] + first[at:at + 1].lower() + first[at + 1:]
    template = lang.talk["reported"]["told_asked" if explains else "told"]
    if subject == "none":
        template = template.removeprefix("{agent:nom} ")
    if FINAL + "{told}" in template:
        # «…, dass er das Buch gesucht habe und es gefunden habe»: a clause
        # joined to the first goes last as well (core/realize.py)
        template = template.replace(FINAL + "{told}", "{told}")
        first = re.sub(f"(?<![{INVERT}{FINAL}]){CLAUSE[0]}", FINAL + CLAUSE[0], first)
    frame = _fill(lang, talk, _subject(template, subject == "pron"),
                  Prop("tag", {"agent": who}))
    return frame.replace("{told}", first), lines[1:]


def _cause(lang: Language, talk: Talk, rng: random.Random, told: dict[int, str],
           fresh: dict[int, frozenset[str]]) -> list[str]:
    """«Петро не дав Тарасові груші, тому Тарас засмутився.» or «Тарас
    засмутився, бо Петро не дав йому груші.»: the story told as briefly as
    the language joins it, in the order drawn where it joins into one
    sentence, else in the other: «Аліна розсердилася на Оксану, бо
    Оксана…» says a name twice, and is not joined; where neither does,
    the cause comes first. `told` gets the wording each question's
    proposition was told with, `fresh` what the text named first in it:
    «Because Rachel found an umbrella»."""
    cause, feeling = talk.story[:-1], talk.story[-1]
    orders = [(*cause, replace(feeling, link="so")),
              (feeling, replace(cause[0], link="because"), *cause[1:])]
    if not talk.so:
        orders.reverse()
    said = []
    for props in orders:
        state = _State(rng=random.Random(rng.random()), brief=True, composed=True)
        said.append((lang.narrate(list(props), state), props, state.told, state.fresh))
    # fewest sentences; where neither joins, the cause first: «… Тому
    # Аліна розсердилася», not a sentence of «Бо …» alone
    lines, props, wordings, named = min(said, key=lambda found: (len(found[0]), found[1][0] is feeling
                                                                  or found[1][0].pred == feeling.pred))
    # each question's propositions by the ones the text told
    for asked in {id(x): x for q in talk.questions for x in (q.about, q.cause) if x is not None}.values():
        same = next((p for p in props if p.pred == asked.pred and p.args == asked.args), None)
        if same is not None and id(same) in wordings:
            told[id(asked)] = wordings[id(same)]
        if same is not None and id(same) in named:
            fresh[id(asked)] = named[id(same)]
    return [" ".join(lines)]


def _leaves(forms: str | dict) -> list[str]:
    """A verb's forms of one tense: one, or one per gender."""
    return list(forms.values()) if isinstance(forms, dict) else [forms]


_LAYOUTS = {"script": _script, "play": _play, "prose": _prose, "quoted": _quoted,
            "reported": _reported, "chat": _chat}
