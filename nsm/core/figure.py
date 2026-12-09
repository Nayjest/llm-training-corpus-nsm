"""Figure records: a comparison, a metaphor, a personification or an
exaggeration said, then explained in plain words.

    Сумка Марти була важка як камінь.
    > Що в цьому тексті: порівняння, метафора, уособлення чи перебільшення?
    < Порівняння: «важка як камінь». У ньому є слово «як».
    > Що означає «важка як камінь»?
    < Дуже важка.
    > Чому сумку Марти порівнюють із каменем?
    < Бо камінь дуже важкий.
    > Чи була сумка Марти легка?
    < Ні.

    Петро знову прийшов пізно. Марта сказала: «Я тобі тисячу разів казала!»
    > Що в цьому тексті: порівняння, метафора, уособлення чи перебільшення?
    < Перебільшення: «тисячу разів». Марта сказала більше, ніж було насправді.
    > Що означає «тисячу разів»?
    < Дуже багато разів.
    > Чому Марта сказала «тисячу разів»?
    < Бо хотіла, щоб Петро знав, що вона казала йому це дуже багато разів.
    > Чи казала Марта це Петрові лише один раз?
    < Ні.

What is said and what is meant are two layers: the text says the
figure, the questions ask what kind of figure it is and which words
say it, what it means in plain words, and why the image fits. The kind
is asked first, without quoting the figure: the reader finds it in the
text. Five kinds:

    as          a thing as heavy as a stone, as black as night
    like        someone swam like a fish, ran like the wind
    metaphor    a mountain of books, a sea of flowers (an exaggeration too,
                and the kind answer says so)
    person      the kettle sang, the sun smiled, the house slept, the wind
                whispered, the flame danced
    exaggerate  "I have told you a thousand times!", "I'm so hungry I could
                eat a horse!"

The yes-no question asks what the figure means or its opposite, by the
record's own draw, so «так» is no better a guess than «ні»: «Чи була
сумка Марти легка?» is asked as often as «… важка?».

The kinds, images and things are language-neutral ids. The grammar's
`figure` section says them: `gendered` gives the words that agree with
a person (`{a:said}`, `{b:came}`) or a thing (`{t:was}`), `props` the
properties, `images`, `doers`, `heaps`, `scenes` and `sayings` the
figures, and each kind its templates: `said`, `quote`, `meaning`,
`why`, `because`, `yesno` and `kind`, the kind's name and its sign
apart at the first «: »; `meaning_ask`, `kind_ask`, `kind_answer` and
`because` are the frames.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from nsm.core.realize import Language, opened

# a thing as heavy as a stone: (property, image) → the things said so
AS = {("heavy", "stone"): ("bag", "box", "basket"),
      ("hard", "stone"): ("bread", "pear", "candy"),
      ("cold", "ice"): ("soup", "milk", "juice"),
      ("hot", "fire"): ("soup", "milk"),
      ("white", "snow"): ("cup", "hat", "sweater", "cat"),
      ("black", "night"): ("cat", "dog", "umbrella", "hat")}
OPPOSITE = {"heavy": "light", "hard": "soft", "cold": "hot", "hot": "cold",
            "white": "black", "black": "white"}
# someone swam like a fish: the action → who does it best, and how
LIKE = {"swim": ("fish", "well"), "sing": ("bird", "well"), "run": ("wind", "fast")}
MANNER = {"well": "badly", "fast": "slowly"}
# a mountain of books: the image → what there is very much of, and where
HEAPS = {"mountain": (("book", "table"), ("toy", "table"), ("apple", "table"),
                      ("cup", "table"), ("candy", "table")),
         "sea": (("flower", "field"), ("toy", "floor"))}
SCENES = ("kettle", "sun", "house", "whisper", "flame")   # a thing that does what people do
SAYINGS = ("thousand", "hundred", "hunger")     # "a thousand times", "could eat a horse"
KINDS = ("as", "like", "metaphor", "person", "exaggerate")
QUESTIONS = ("kind", "meaning", "why", "yesno")
PEOPLE = 50               # names a record draws from (names.yaml, by index)
VARIANTS = 4              # records per figure and thing: other people, yes and no


@dataclass(frozen=True, slots=True)
class Record:
    kind: str             # as, like, metaphor, person, exaggerate
    figure: str           # as: the property; like: the action; metaphor: the image;
                          # person: the scene; exaggerate: the saying
    image: str = ""       # as: what the thing is compared with
    thing: str = ""       # as: whose property it is; metaphor: what there is much of
    place: str = ""       # metaphor: where it is
    a: int = 0            # whose thing it is, who acts, sees or speaks
    b: int = 1            # exaggerate: who is spoken to
    yes: bool = True      # the yes-no asks what the figure means, or its opposite

    @property
    def comparison(self) -> str:
        """What the kind question answers: a comparison for both kinds of
        it."""
        return "comparison" if self.kind in ("as", "like") else self.kind


def gender(i: int) -> str:
    """Names alternate by gender in names.yaml: a man's, a woman's."""
    return "m" if i % 2 == 0 else "f"


def _people(rng: random.Random, n: int) -> list[tuple[int, int]]:
    """n pairs of different people: the second of the other gender, so
    «він» and «вона» tell them apart."""
    firsts = rng.sample(range(PEOPLE), n)
    return [(a, rng.randrange(1 - a % 2, PEOPLE, 2)) for a in firsts]


def made() -> list[Record]:
    """Every figure with every thing it is said of, each in VARIANTS
    draws of people, half of them asking yes and half no; no record
    twice."""
    out: list[Record] = []

    def drawn(key: str, n: int, **fields) -> None:
        rng = random.Random(f"figure:{key}")
        for v, (a, b) in enumerate(_people(rng, n)):
            out.append(Record(**fields, a=a, b=b, yes=v % 2 == 0))

    for (prop, image), things in AS.items():
        for thing in things:
            drawn(f"as:{prop}:{image}:{thing}", VARIANTS, kind="as", figure=prop,
                  image=image, thing=thing)
    for act in LIKE:
        drawn(f"like:{act}", 2 * VARIANTS, kind="like", figure=act)
    for heap, things in HEAPS.items():
        for thing, place in things:
            drawn(f"metaphor:{heap}:{thing}", VARIANTS, kind="metaphor", figure=heap,
                  thing=thing, place=place)
    for scene in SCENES:
        drawn(f"person:{scene}", 2 * VARIANTS, kind="person", figure=scene)
    for saying in SAYINGS:
        drawn(f"exaggerate:{saying}", 2 * VARIANTS, kind="exaggerate", figure=saying)
    return list(dict.fromkeys(out))


def every() -> list[Record]:
    """Every figure with every thing and every person who can say it or
    hear it: what a text is read back against."""
    out = [Record("as", prop, image, thing, a=a) for (prop, image), things in AS.items()
           for thing in things for a in range(PEOPLE)]
    out += [Record("like", act, a=a) for act in LIKE for a in range(PEOPLE)]
    out += [Record("metaphor", heap, thing=thing, place=place, a=a)
            for heap, things in HEAPS.items() for thing, place in things for a in range(PEOPLE)]
    out += [Record("person", scene, a=a) for scene in SCENES for a in range(PEOPLE)]
    out += [Record("exaggerate", saying, a=a, b=b) for saying in SAYINGS
            for a in range(PEOPLE) for b in range(1 - a % 2, PEOPLE, 2)]
    return out


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- the text ---------------------------------------------------------------

def _form(value, g: str) -> str:
    """A word, or its form for the gender where it has one."""
    return value if isinstance(value, str) else value[g]


def _person(lang: Language, i: int, key: str) -> dict[str, str]:
    """A name and its cases as slots: `a`, `a_gen`, `a_obj`, `a_dat`."""
    entry = lang.names[i % len(lang.names)]
    return {key: entry["name"], **{f"{key}_{case}": form for case, form in entry.items()
                                   if case not in ("name", "gender")}}


def _thing(lang: Language, key: str, prefix: str = "thing") -> dict[str, str]:
    """A thing and its forms as slots: `thing`, `thing_obj`, `things`
    (many), `things_gen` (many, after «багато»). A word's `many` form
    goes there where it differs from the counted one: «сім квіток», but
    «море квітів»."""
    word = lang.objects[key]
    slots = {prefix: word["nom"], f"{prefix}_obj": word.get("obj", word["nom"])}
    if "pl" in word:
        slots["things"] = word["pl"]
        slots["things_gen"] = word.get("many", word.get("genpl", word["pl"]))
    return slots


def _genders(r: Record, lang: Language) -> dict[str, str]:
    thing = lang.objects[r.thing]["gender"] if r.thing else "m"
    return {"a": gender(r.a), "b": gender(r.b), "t": thing}


def _say(lang: Language, r: Record, template: str, **slots) -> str:
    """A template with the record's people and thing: «{a:said}» is the
    word `said` of `gendered` in the form for the gender of a."""
    table = lang.figure["gendered"]
    genders = _genders(r, lang)
    text = re.sub(r"\{([abt]):(\w+)\}",
                  lambda m: _form(table[m.group(2)], genders[m.group(1)]), template)
    return text.format(**_person(lang, r.a, "a"), **_person(lang, r.b, "b"), **slots)


def _templates(lang: Language, r: Record) -> dict:
    """The kind's templates, with a scene's or a saying's own over them."""
    g = lang.figure
    own = (g["scenes"][r.figure] if r.kind == "person"
           else g["sayings"][r.figure] if r.kind == "exaggerate" else {})
    return {**g[r.kind], **own}


def _slots(lang: Language, r: Record, yes: bool = True) -> dict[str, str]:
    """What the templates fill: the figure's words and, for the yes-no
    question, what it asks — the meaning (yes) or its opposite (no)."""
    g = lang.figure
    t = _genders(r, lang)["t"]
    if r.kind == "as":
        asked = r.figure if yes else OPPOSITE[r.figure]
        be = g["be"]
        return {**_thing(lang, r.thing), **g["images"][r.image],
                "prop": _form(g["props"][r.figure], t), "asked": _form(g["props"][asked], t),
                "was": _form(be.get(r.figure, be["default"]), t),
                "was_asked": _form(be.get(asked, be["default"]), t),
                "fits": g["fits"][f"{r.image}_{r.figure}"]}
    if r.kind == "like":
        doer, manner = LIKE[r.figure]
        table = g["gendered"]
        return {**g["doers"][doer], "act": _form(table[r.figure], gender(r.a)),
                "act_ask": _form(table.get(f"{r.figure}_ask", table[r.figure]), gender(r.a)),
                "manner": g["manners"][manner],
                "asked": g["manners"][manner if yes else MANNER[manner]]}
    if r.kind == "metaphor":
        return {**_thing(lang, r.thing), **g["heaps"][r.figure], "place": g["places"][r.place],
                "asked": _form(g["amounts"]["many" if yes else "few"], t)}
    entry = _templates(lang, r)
    return {"who": entry.get("who", ""),
            "asked": _form(entry["answers"]["yes" if yes else "no"], gender(r.a))}


def _stopped(text: str) -> str:
    """A full stop, unless the sentence ends in what someone exclaims."""
    return text if re.search(r"[.!?][»”]?$", text) else text + "."


def said(lang: Language, r: Record) -> str:
    """The text: the scene the figure is said in, where there is one,
    and the figure."""
    t = _templates(lang, r)
    slots = _slots(lang, r)
    return " ".join(_stopped(lang.fill(opened(_say(lang, r, t[k], **slots))))
                    for k in ("set", "said") if k in t)


def quote(lang: Language, r: Record) -> str:
    """The figure as the questions quote it: «важка як камінь»."""
    return lang.fill(_say(lang, r, _templates(lang, r)["quote"], **_slots(lang, r)))


def question(lang: Language, r: Record, kind: str, yes: bool | None = None) -> str:
    """One of the four questions; the yes-no one asking the meaning
    (yes) or its opposite (no), by the record's draw unless `yes` says."""
    g = lang.figure
    if kind in ("meaning", "kind"):
        return opened(g[f"{kind}_ask"].format(quote=quote(lang, r)))
    slots = _slots(lang, r, r.yes if yes is None else yes)
    return lang.fill(opened(_say(lang, r, _templates(lang, r)[kind], **slots)))


def answer(lang: Language, r: Record, kind: str) -> str:
    """What the text gives: the kind of figure, its words and the sign of
    the kind; the meaning in plain words, why the image fits, yes or no."""
    g = lang.figure
    if kind == "yesno":
        return _stopped(lang.answers["yes" if r.yes else "no"])
    if kind == "kind":
        # «Порівняння: у ньому є слово «як»» → «Порівняння: «важка як
        # камінь». У ньому є слово «як».»
        name, sign = (lang.fill(_say(lang, r, part, **_slots(lang, r)))
                      for part in _templates(lang, r)["kind"].split(": ", 1))
        return _stopped(g["kind_answer"].format(kind=name, quote=quote(lang, r),
                                                sign=opened(sign)))
    text = _say(lang, r, _templates(lang, r)["because" if kind == "why" else kind],
                **_slots(lang, r))
    if kind == "why":
        text = g["because"].format(text=text)
    return _stopped(lang.fill(opened(text)))


def render(lang: Language, r: Record) -> str:
    lines = [said(lang, r)]
    for kind in QUESTIONS:
        lines.append(f"> {question(lang, r, kind)}")
        lines.append(f"< {answer(lang, r, kind)}")
    return "\n".join(lines)
