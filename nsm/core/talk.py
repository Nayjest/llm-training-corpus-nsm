"""Talk: two people meet and talk about how one of them feels.

A scene of a pack ends in a feeling: Тарас засмутився, because Петро did
not give him the pear. A friend who was not there meets him. They greet
each other, she asks how he is, and on «що сталося?» he tells the cause
in his own words, in the first person: «Петро не дав мені груші». The
scene itself is not told; the reader knows it from the talk alone, and
the questions ask it back in the third person: «Чому Тарас засмутився?
— Бо Петро не дав Тарасові груші».

One talk is written in one of the classic ways of writing a dialogue,
drawn per record (`LAYOUTS`): script lines, a play with a stage direction
for the inner state, prose with dashes (quotes in English), quotations
after «сказав:», reported speech, a chat log. Each language says how in
the `talk` part of its grammar.yaml; the code here is shared.

    from nsm.core import talk
    t = talk.draw(library, rng)
    print(talk.render(lang, t, rng))
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from nsm.core.realize import Language, _State, capitalized, stopped
from nsm.core.story import (NAMED, PEOPLE_IN_LANGUAGE, POLARITY, Ask, Concept, Entity,
                            Library, Prop, Question, generate)

LAYOUTS = ("script", "play", "prose", "quoted", "reported", "chat")
# what a person can tell in their own words: the actions a feeling comes
# from. «Оля сказала мені: «Ні»» — a quote inside a quote — is not one
TOLD = frozenset({"give", "not_give", "eat", "cannot_take",
                  "search", "look_in", "look_spot", "not_find"})
# what a yes-no question claims instead of what was told, for a «Ні»
OPPOSITE = {"give": "not_give", "not_give": "give", "not_find": "find",
            "cannot_take": "can_do"}
# what people say rather than tell: each has its words in the grammar;
# `answer_angry` names whom: «Я сердита на Олю!»
ACTS = ("hello", "hello_back", "how_are_you", "answer_good", "answer_bad", "answer_angry",
        "what_happened", "why_good", "sorry", "glad_for", "search_together", "help_offer",
        "thanks", "bye")
# a chat's first line by the part of the day the scene ended in; a talk
# lasts a few minutes, so it stays inside that part
HOURS = {"morning": (8, 10), "evening": (18, 20), "": (12, 16)}
TIMED = 0.5          # how often a morning or an evening hello says so: «Доброго ранку»
BYE = 0.5            # how often a talk ends in goodbyes, where nobody goes to help
TAGGED = 0.3         # prose: how often a line past the first two says who spoke
ATTEMPTS = 200       # scenes drawn at most to find one that ends in the feeling wanted
FRIEND = "friend"    # the key of the one who comes; scenes use A, B, C, X…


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
    feelings = [i for i, p in enumerate(scene.props) if p.pred in POLARITY]
    if not feelings:
        return None
    feeling = scene.props[feelings[-1]]
    who = feeling.arg("experiencer").key
    if any(p.action and who in {e.key for role, e in p.args.items() if role != "agent"}
           for p in scene.props[feelings[-1] + 1:]):
        return None
    cause = [p for p in scene.props[:feelings[-1]]
             if p.moment == feeling.moment and not p.obvious
             and p.pred not in POLARITY and p.pred not in NAMED]
    if not cause or any(p.pred not in TOLD for p in cause):
        return None
    # «Увечері я шукав…» would say when; the talk happens later the same day
    return feeling, [replace(cause[0], link=""), *cause[1:]]


def draw(library: Library, rng: random.Random, layout: str = "") -> Talk:
    """A scene that ends in a good or a bad feeling, half and half, and
    the talk about it."""
    good = rng.random() < 0.5
    names = list(library.scenarios)
    for _ in range(ATTEMPTS):
        scene = generate(library, rng, rng.choice(names))
        found = ending(scene)
        if found and POLARITY[found[0].pred] == good:
            break
    else:
        raise ValueError("no scenario ends in a feeling to talk about")
    feeling, cause = found
    speaker = feeling.arg("experiencer")
    used = {e.name_index for p in scene.props for e in p.args.values()
            if e.concept is Concept.PERSON}
    friend = Entity(FRIEND, Concept.PERSON,
                    rng.choice([i for i in range(PEOPLE_IN_LANGUAGE) if i not in used]))
    day = next((p.day for p in reversed(scene.props) if p.day), "")
    turns, first = _turns(speaker, friend, feeling, cause, day, rng)
    questions = [Question(Ask.GREETED, turns[0][1][0], entity=first),
                 Question(Ask.FEEL, feeling, good=good),
                 Question(Ask.WHY, feeling, cause=cause[-1])]
    last = cause[-1]
    if last.pred in OPPOSITE:          # «Чи правда, що Петро дав Тарасові грушу? — Ні.»
        yes = rng.random() < 0.5
        about = last if yes else replace(last, pred=OPPOSITE[last.pred])
        questions.append(Question(Ask.YESNO, about, yes=yes))
    low, high = HOURS[day]
    clock = rng.randint(low, high), rng.randrange(60)
    return Talk(scene.pattern, speaker, friend, turns, questions,
                layout or rng.choice(LAYOUTS), clock)


def _turns(speaker: Entity, friend: Entity, feeling: Prop, cause: list[Prop], day: str,
           rng: random.Random) -> tuple[list[tuple[Entity, list[Prop]]], Entity]:
    """Who says what, in turns that alternate. Either of the two may say
    hello first; the friend asks, hears it out, and answers: glad for
    him, or sorry — and offers to help where the trouble allows. One who
    is angry says with whom: «Я сердита на Олю!»."""
    good = POLARITY[feeling.pred]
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
    """The talk in its layout, then the questions."""
    lines = _LAYOUTS[talk.layout](lang, talk, rng)
    text = lang._euphonic("\n".join(lines))
    pairs = [map(lang._euphonic, lang._question(q)) for q in talk.questions]
    return text + "\n" + "\n".join(f"> {q}\n< {a}" for q, a in pairs)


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


def _said(lang: Language, talk: Talk, who: Entity, said: list[Prop],
          rng: random.Random) -> list[str]:
    """A turn as its speaker says it: sentences, the cause in the first
    person — «Я шукав м'яч під ліжком, але не знайшов його»."""
    told = [p for p in said if p.pred not in ACTS]
    if told:
        return lang.narrate(_own(lang, told), _State(rng=rng, persons={who.key: "1"}))
    return [_formula(lang, talk, p, rng) for p in said]


def _mood(lang: Language, talk: Talk, who: Entity, said: list[Prop]) -> str:
    """A stage direction for a line that says how one feels: «(сумно)»."""
    for p in said:
        if p.pred.startswith("answer_"):           # «(сумно)», «(сердито)»
            mood = lang.talk["mood"][p.pred.removeprefix("answer_")]
            return _fill(lang, talk, mood, Prop("mood", {"agent": who}))
    return ""


def _script(lang: Language, talk: Talk, rng: random.Random, play: bool = False) -> list[str]:
    """«Оля: Привіт, Тарасе! Як справи?»; in a play, «Тарас (сумно): Погано.»"""
    lines = []
    for who, said in talk.turns:
        name = lang.noun(who, "nom")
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
        lines.append(f"[{hour:02d}:{minute:02d}] {lang.noun(who, 'nom')}: {text}")
    return lines


def _lead(lang: Language, talk: Talk) -> str:
    """Prose begins with the friend coming: «Оля пішла до Тараса.»"""
    prop = Prop("lead", {"agent": talk.friend, "addressee": talk.speaker})
    return stopped(capitalized(_fill(lang, talk, lang.talk["lead"], prop)))


def _tag(lang: Language, talk: Talk, who: Entity, sentence: str) -> str:
    """Who spoke, after the words: «сказала Оля», «спитала Оля»."""
    key = "asked" if sentence.endswith("?") else "said"
    return _fill(lang, talk, lang.talk[key], Prop("tag", {"agent": who}))


def _prose(lang: Language, talk: Talk, rng: random.Random) -> list[str]:
    """Dialogue inside narration: «— Погано, — сказав Тарас. — Петро не дав
    мені груші.» The first two lines say who speaks, later ones now and
    then: the two take turns, so the reader can follow."""
    frame = lang.talk["prose"]
    lines = [_lead(lang, talk)]
    for i, (who, said) in enumerate(talk.turns):
        first, *rest = _said(lang, talk, who, said, rng)
        if i >= 2 and rng.random() >= TAGGED:
            lines.append(frame["open"].format(s=" ".join([first, *rest])))
            continue
        mark = first[-1] in "!?"
        key = ("more_" if rest else "") + ("mark" if mark else "stop")
        lines.append(frame[key].format(s=first if mark else first[:-1],
                                       tag=_tag(lang, talk, who, first), rest=" ".join(rest)))
    return lines


def _quoted(lang: Language, talk: Talk, rng: random.Random) -> list[str]:
    """Words after the one who says them: «Тарас сказав: «Погано».» Where
    the language puts the full stop after the quote, it goes there."""
    frame = lang.talk["quoted"]
    lines = [_lead(lang, talk)]
    for who, said in talk.turns:
        sentences = _said(lang, talk, who, said, rng)
        text = " ".join(sentences)
        template = frame["asked" if text.endswith("?") else "said"]
        if frame.get("outside") and text.endswith("."):
            text = text[:-1]
        line = _fill(lang, talk, template, Prop("tag", {"agent": who})).replace("{text}", text)
        lines.append(stopped(line) if frame.get("outside") else line)
    return lines


def _reported(lang: Language, talk: Talk, rng: random.Random) -> list[str]:
    """Indirect speech: «Оля привіталася з Тарасом і запитала, як у нього
    справи. Тарас сказав, що Петро не дав йому груші.» A turn is one
    sentence; the goodbyes of both are told once."""
    words = lang.talk["reported"]
    sentences, parted = [], False
    for who, said in talk.turns:
        told = [p for p in said if p.pred not in ACTS]
        if told:
            sentences += _reported_cause(lang, talk, who, told, rng)
            continue
        clauses = []
        for p in said:
            if p.pred == "bye" and parted:
                continue
            parted |= p.pred == "bye"
            template = _variant(words[p.pred], rng)
            if not clauses:
                clauses.append(_fill(lang, talk, template, p))
            elif template.startswith("{agent:nom} "):     # «… і запитала, як …»
                rest = template.removeprefix("{agent:nom} ")
                # a clause inside closes before «і»: «сказала, що їй шкода, і …»
                key = "and_comma" if "," in "".join(clauses) and "and_comma" in lang.talk \
                    else "and"
                clauses.append(lang.talk[key].format(s=_fill(lang, talk, rest, p)))
            else:                                       # «…, і вони попрощалися»
                clauses.append(lang.talk["and_clause"].format(s=_fill(lang, talk, template, p)))
        if clauses:
            sentences.append(stopped(capitalized("".join(clauses))))
    return [" ".join(sentences)]


def _reported_cause(lang: Language, talk: Talk, who: Entity, told: list[Prop],
                    rng: random.Random) -> list[str]:
    """«Тарас сказав, що довго шукав м'яч, але не знайшов його.» The cause
    as the story would tell it, the one who speaks as a pronoun, and in
    the tense the language reports what had happened before: «Taras said
    that he had looked for the ball»."""
    tense = lang.talk.get("reported_tense")
    props = [replace(p, tense=tense) for p in _own(lang, told)] if tense else _own(lang, told)
    # «había», "had": the tense's auxiliary, not a word said twice
    light = frozenset(form.split()[0] for forms in lang.verbs.values() if tense in forms
                      for form in _leaves(forms[tense]))
    lines = lang.narrate(props, _State(rng=rng, persons={who.key: "3"}, light=light))
    names = {lang.noun(e, "nom") for p in told for e in p.args.values()
             if e.concept is Concept.PERSON}
    first = lines[0][:-1]
    if first.split()[0] not in names:
        first = first[:1].lower() + first[1:]
    frame = _fill(lang, talk, lang.talk["reported"]["told"], Prop("tag", {"agent": who}))
    return [stopped(capitalized(frame.replace("{told}", first))), *lines[1:]]


def _leaves(forms: str | dict) -> list[str]:
    """A verb's forms of one tense: one, or one per gender."""
    return list(forms.values()) if isinstance(forms, dict) else [forms]


_LAYOUTS = {"script": _script, "play": _play, "prose": _prose, "quoted": _quoted,
            "reported": _reported, "chat": _chat}
