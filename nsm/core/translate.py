"""Translation records: a scene told in one language, then again in another.

    > Переклади англійською.
    У парку Герман знайшов гаманець: у ньому були гроші й картка з ім'ям Леонарда. …
    < In the park, Herman found a wallet with money in it and a card with Leonard's name on it. …

A scene is drawn once and each language tells it with its own packs and
grammar (`Language.render`), from the same draws, so the two texts have
the same events, things and questions in the same order, and the
people are the same in both: first names both languages list alike,
each in its own forms (`names.told_both`). Neither text is the other
word for word; each is how its language tells the scene.

A record is in the file of the language its request is in, and goes
either way: from that language into one of the others, or from one of
them into it, each of the six as often. It asks in one of three shapes:

- `ask`: the request, then the text on a line of its own, translated
  on the answer line;
- `after`: the text, then the request;
- `say`: one question or answer of the scene in quotes, translated and
  not answered: «Як перекласти «Хто знайшов гаманець?» англійською?» —
  "Who found the wallet?".

After a translated text, one record in two asks one of the scene's
questions in its own language, answered in it, whichever language the
text was in. A told text is one paragraph, so the translation is one
answer line. A sentence with quotes in it is not asked in quotes.

A story or a talk of another type is asked in two languages one time in
ten (`crossed`, `CROSSED`): its text in its file's language and its
questions and answers in another, or its text in another and its
questions and answers in its own, or its questions in its own with a
request to answer in another, the first of them: «Хто знайшов
гаманець? Відповідай англійською.» — "Herman.". Each answer is in the
language of the question, or of the one the request names.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from nsm.concepts import world_ids
from nsm.core import names
from nsm.core.forms import body, pairs
from nsm.core.realize import Language
from nsm.core.story import Library, Scene, pick, scene_of, shown_traits

RECORDS = 2400            # records a language: about 6% of its tokens
SHAPES = {"ask": 40, "after": 30, "say": 30}     # how often each shape is drawn, out of 100
FOLLOWED = 50             # translated texts asked one question after, out of 100
LONGEST = 1500            # characters a record has at most: both texts fit the context
QUOTES = "«»„“”\"'"       # a sentence with one of these is not asked in quotes
SHORTEST = 3              # words a question or answer has at least, to be asked in quotes
CROSSED = 10              # stories and talks asked in two languages, out of 100
WAYS = ("questions", "text", "answer")    # what of them is in the other language


@dataclass(frozen=True)
class Translation:
    source: str               # the language the text is in
    target: str               # the language it is translated into
    shape: str                # ask, after or say
    scenario: str
    seed: str                 # where its scene and tellings are drawn from
    ids: frozenset[str]       # what it says: its scene's world, and translating
    tags: frozenset[str]      # what the release may hold out
    draw: str                 # its place in a release


@cache
def _languages() -> dict[str, Language]:
    return {code: names.marked(Language.load(code)) for code in Language.available()}


@cache
def _library() -> Library:
    return Library.load()


@cache
def _scenarios(a: str, b: str) -> list[str]:
    """The scenarios both languages tell."""
    library = _library()
    la, lb = Language.load(a), Language.load(b)
    return sorted(name for name, s in library.scenarios.items()
                  if la.supports(s, library.actions) and lb.supports(s, library.actions))


def scene(t: Translation) -> Scene:
    return scene_of(_library(), random.Random(f"{t.seed}/scene"), [t.scenario])


def tellings(t: Translation, drawn: Scene | None = None) -> tuple[str, str]:
    """The scene told in the source language and in the target one, each
    with its questions, of the same people."""
    langs = _languages()
    a, b = langs[t.source], langs[t.target]
    told = drawn or scene(t)
    said_a = a.render(told, rng=random.Random(f"{t.seed}/told"))
    said_b = b.render(told, rng=random.Random(f"{t.seed}/told"))
    return names.told_both(a, said_a, b, said_b, random.Random(f"{t.seed}/names"))


def _quotable(sentence: str) -> bool:
    return not any(q in sentence for q in QUOTES)


def _said(request: str, s: str) -> str:
    """A request that quotes `s`: a question quoted at its end keeps its
    own mark, and the request takes none after the quote: «Як сказати
    англійською «Чому кіт прибіг?»», not «…прибіг?»?»."""
    for close in "»”":
        if s[-1:] in "?!" and request.endswith(f"{s}{close}?"):
            return request[:-1]
    return request


def made() -> list[Translation]:
    """The records of one language's file, for what they say: the
    scenes and the requests are the same in every file."""
    return [t for t, _ in records(_languages()[Language.available()[0]])]


def records(lang: Language) -> list[tuple[Translation, str]]:
    """RECORDS records of this language's file, in a fixed order."""
    others = [c for c in Language.available() if c != lang.code]
    spec = lang.translate
    out = []
    for i in range(RECORDS):
        rng = random.Random(f"translate/{lang.code}/{i}")
        other = others[i % len(others)]
        source, target = (lang.code, other) if (i // len(others)) % 2 == 0 else (other, lang.code)
        shape = rng.choices(list(SHAPES), weights=list(SHAPES.values()))[0]
        token = rng.getrandbits(64)
        scenario = pick(str(token), _scenarios(source, target))
        seed = f"translate/{lang.code}/{i}/{token}"
        t = Translation(source, target, shape, scenario, seed, frozenset(), frozenset(),
                        f"translate:{i}")
        drawn = scene(t)
        said_src, said_dst = tellings(t, drawn)
        text_src, text_dst = body(said_src), body(said_dst)
        asked_src, asked_dst = pairs(said_src), pairs(said_dst)
        if len(text_src) != 1 or len(text_dst) != 1 or len(asked_src) != len(asked_dst):
            raise ValueError(f"translate {lang.code} {i}: the tellings differ in shape")
        into = spec["languages"][target]
        slots = {"in": into["in"], "into": into.get("into", into["in"])}
        if shape == "say":
            said = [*((q, q2) for (q, _), (q2, _) in zip(asked_src, asked_dst)),
                    *((a, a2) for (_, a), (_, a2) in zip(asked_src, asked_dst))]
            said = [(x, y) for x, y in said
                    if len(x.split()) >= SHORTEST and _quotable(x) and _quotable(y)]
            if not said:
                shape = "ask"
            else:
                s, s_dst = said[rng.randrange(len(said))]
                text = f"> {_said(rng.choice(spec['say']).format(s=s, **slots), s)}\n< {s_dst}"
        if shape != "say":
            request = rng.choice(spec[shape]).format(**slots)
            text = (f"> {request}\n{text_src[0]}\n< {text_dst[0]}" if shape == "ask"
                    else f"{text_src[0]}\n> {request}\n< {text_dst[0]}")
            mine = asked_src if source == lang.code else asked_dst
            if mine and rng.randrange(100) < FOLLOWED:
                q, a = mine[rng.randrange(len(mine))]
                text += f"\n> {q}\n< {a}"
        if len(text) > LONGEST:
            continue
        t = Translation(source, target, shape, scenario, seed,
                        frozenset(world_ids(drawn)) | {"chat:translate"},
                        frozenset(shown_traits(drawn.props) | {f"scene:{drawn.pattern}"}),
                        f"translate:{i}")
        out.append((t, text))
    return out


def crossed(lang: Language, key: str, tell: Callable[[Language, random.Random], str],
            tells: Callable[[str], bool] = lambda code: True, always: bool = False) -> str | None:
    """A story's or a talk's record asked in two languages, one time in
    `CROSSED` (drawn by `key`; every time `always`), or None. `tell` tells it in a language,
    its questions after, from the draws it is given; `tells` says which
    languages can. Both tellings take the same draws and the same people
    (`names.told_both`), and the record is the text of one and the
    questions of the other, or this language's questions, the first
    asking to be answered in the other, with the other's answers. None
    where the two tellings ask a different number of questions."""
    rng = random.Random(f"crossed/{key}")
    if rng.randrange(100) >= CROSSED and not always:
        return None
    others = [c for c in Language.available() if c != lang.code and tells(c)]
    if not others:
        return None
    other = _languages()[rng.choice(others)]
    way = rng.choice(WAYS)
    mine, theirs = names.told_both(lang, tell(lang, random.Random(f"{key}/told")),
                                   other, tell(other, random.Random(f"{key}/told")),
                                   random.Random(f"{key}/names"))
    asked_mine, asked_theirs = pairs(mine), pairs(theirs)
    if not asked_mine or len(asked_mine) != len(asked_theirs):
        return None
    if way == "text":
        lines = body(theirs) + [f"> {q}\n< {a}" for q, a in asked_mine]
    elif way == "questions":
        lines = body(mine) + [f"> {q}\n< {a}" for q, a in asked_theirs]
    else:
        said = lang.translate["languages"][other.code]["in"]
        first = rng.choice(lang.translate["answer"]).format(q=asked_mine[0][0], **{"in": said})
        lines = body(mine) + [f"> {q if i else first}\n< {a}"
                              for i, ((q, _), (_, a)) in enumerate(zip(asked_mine, asked_theirs))]
    return "\n".join(lines)
