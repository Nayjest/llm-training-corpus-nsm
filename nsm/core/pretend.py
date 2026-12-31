"""Pretend records: a fact of the world turned around in a game or a
tale, asked of the text, then of the world.

    У грі, яку вигадали діти, столиця Польщі — Рим.
    > Яка столиця Польщі в цій грі?
    < Рим.
    > А насправді?
    < Варшава.

Lever L2 of docs/proposals/dialogue.md: the chat models answer a story's
question with a sentence of the world («Where is the cup?» — "Megan is a
country…"). A record here holds both sources at once: the text says a
fact of the geography records otherwise — a country's capital, a
city's continent, the language spoken in it — and the question about
the text is answered from the text; then «А насправді?» is answered
from the world, as `known` answers the bare question. The value the
text gives is another the world holds for the same fact, so it is
never the world's own.

Each fact of `RELS`, of every place the geography holds, is told `PER`
times, each in a frame and wordings of its own drawn by the fact. The
grammar's `pretend` section says the frames, the facts, the questions
and the turn to the world; a language with none has no such records.

Two more families take the same two sources beyond geography:

    У казці, яку розповіла бабуся, стіл тоне.
    > Чи плаває стіл у цій казці?
    < Ні.
    > А насправді?
    < Так, стіл плаває.

the science records' world (core/facts/science.yaml) turned around: a
thing that is not alive is alive in the text, or grows, or needs water;
a living one does not; a thing does what its material does not
(`science_facts`), each `PER_SCIENCE` times. A yes or no is asked of the
text, of the fact told or of its opposite (what floats does not sink),
and the turn to the world is answered with what the world says of it.
`SAME` of a fact's records tell it as the world does («ключ тоне»), so
the world's answer is not merely the text's turned over.

    Кота звуть Каїр. Зараз Каїр лежить на ліжку.
    > Де зараз Каїр?
    < На ліжку.
    > А де місто Каїр?
    < В Африці.

and a pet named as a capital is, so far as the text goes, where the
text puts it; the city is where the world does, as `known` answers it
(`PER_NAMED` records a capital). The grammar's `pretend.science` and
`pretend.named` say them. The bench's grounding probe names a pet and
people after Tokyo, Sofia, Kingston and Santiago, and makes a metal key
float or live in a story: those stay out (`HELD_NAMES`, `HELD_FACTS`),
so the probe asks what no record shows.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core import geography, known, science
from nsm.core.realize import Language

RELS = ("capital", "continent", "language")   # facts a text turns around
PER = 2                                       # records a fact of a place
PER_SCIENCE = 4                               # records a fact of a thing
SAME = 1                                      # of them, told as the world says it
PER_NAMED = 2                                 # records a capital that names a pet
PETS = ("cat", "dog")
PLACES = ("table", "chair", "bed", "door", "basket", "floor")   # where a pet is, as the grammar says each
NAMED = "named"                               # the rel of a pet named as a capital
# kept out, so the bench's grounding probe (bench/cases) stays unseen:
# the capitals it names people and pets after, and the metal key it makes
# float or live in a story
HELD_NAMES = ("tokyo", "sofia", "kingston", "santiago")
HELD_FACTS = (("key", "alive"), ("key", "floats"))
COMP_PER = 3          # the composition probe: false values a fact of a place, none of them `made`'s


@dataclass(frozen=True, slots=True)
class Pretend:
    rel: str          # which fact
    key: str          # of which place: a country for a capital, else a capital
    fake: str         # the value the text gives it, never the world's
    frame: int        # which story the text tells it in
    ask: int          # which wording asks of the text
    real: int         # which wording turns to the world
    draw: str         # its place in a release
    asked: str = ""   # science: which fact the question asks, the told one or its opposite
    pet: str = ""     # named: the pet the capital names
    does: int = 0     # named: what the pet is doing
    place: int = 0    # named: where the text puts it


def family(r: Pretend) -> str:
    """geography, science or named."""
    return "geography" if r.rel in RELS else NAMED if r.rel == NAMED else "science"


# the science world, all of it at once
WORLD_FACTS = (tuple(science.Fact("alive", t) for t in science.ALIVE)
               + tuple(science.Fact("not_alive", t) for t in science.NOT_ALIVE)
               + tuple(science.Fact("made_of", t, m) for t, m in science.MADE_OF.items())
               + tuple(science.Fact("trait", what=t) for t in science.TRAITS)
               + tuple(science.Fact("behaves", what=m) for m in set(science.MADE_OF.values())))


def world_holds(thing: str, what: str) -> bool | None:
    """What the world says of a thing: alive, a trait or a behaviour."""
    if what == "alive":
        return True if thing in science.ALIVE else False if thing in science.NOT_ALIVE else None
    return science.holds(WORLD_FACTS, thing, what)


def science_facts() -> list[tuple[str, str, bool]]:
    """Every (thing, fact, yes) a text tells against the world: a thing
    that is not alive alive, growing or needing water; a living one not
    growing or not needing water; a thing doing the opposite of what its
    material does, or not doing it where nothing is its opposite."""
    out = [(t, what, True) for t in science.NOT_ALIVE for what in ("alive", *science.TRAITS)]
    out += [(t, what, False) for t in science.ALIVE for what in science.TRAITS]
    for t, m in science.MADE_OF.items():
        does = science.BEHAVES[m]
        out.append((t, science.OPPOSITE[does], True) if does in science.OPPOSITE else (t, does, False))
    return [(t, what, yes) for t, what, yes in out if (t, what) not in HELD_FACTS]


def named_keys() -> list[str]:
    """The capitals a pet is named after: all but `HELD_NAMES`."""
    return [k for k in known.keys("continent") if k not in HELD_NAMES]


def made() -> list[Pretend]:
    """Every record, the same in every language."""
    out = []
    for rel in RELS:
        values = known.values(rel)
        for key in known.keys(rel):
            right = known.value(rel, key)
            for n in range(PER):
                rng = random.Random(f"pretend/{rel}/{key}/{n}")
                fake = rng.choice([v for v in values if v != right])
                out.append(Pretend(rel, key, fake, rng.randrange(12), rng.randrange(12),
                                   rng.randrange(12), f"pretend:{rel}:{key}:{n}"))
    for thing, what, yes in science_facts():
        for n in range(PER_SCIENCE):
            rng = random.Random(f"pretend/science/{thing}/{what}/{n}")
            asked = rng.choice([what, science.OPPOSITE[what]]) if what in science.OPPOSITE else what
            told = yes != (n < SAME)       # the first SAME of a fact tell what the world says
            out.append(Pretend(what, thing, "yes" if told else "no", rng.randrange(12), rng.randrange(12),
                               rng.randrange(12), f"pretend:{what}:{thing}:{n}", asked=asked))
    for key in named_keys():
        for n in range(PER_NAMED):
            rng = random.Random(f"pretend/named/{key}/{n}")
            out.append(Pretend(NAMED, key, "", rng.randrange(12), rng.randrange(12), rng.randrange(12),
                               f"pretend:named:{key}:{n}", pet=rng.choice(PETS),
                               does=rng.randrange(12), place=rng.randrange(12)))
    return out


def seen() -> dict[tuple[str, str], frozenset[str]]:
    """The false values `made` gives each geography fact of a place: the only
    (place, value) pairs that any record states against the world."""
    out: dict[tuple[str, str], set[str]] = {}
    for r in made():
        if family(r) == "geography":
            out.setdefault((r.rel, r.key), set()).add(r.fake)
    return {k: frozenset(v) for k, v in out.items()}


def composition() -> list[Pretend]:
    """The composition probe's records, the same in every language: each
    geography fact of a place told with up to `COMP_PER` false values that no
    record of `made` gives it, in frames and wordings drawn as `made` draws
    them. Every value stands in training, as another place's fact or as the
    world's; only its pair with this place is new, so a model that answers
    from the text applies the rule, and one that answers from pairs it learnt
    gives the world's value or the false one training told (training/README.md
    #the-composition-probe)."""
    told = seen()
    out = []
    for rel in RELS:
        values = known.values(rel)
        for key in known.keys(rel):
            right = known.value(rel, key)
            unseen = sorted({v for v in values if v != right} - told[(rel, key)])
            rng = random.Random(f"pretend/composition/{rel}/{key}")
            for n, fake in enumerate(rng.sample(unseen, min(COMP_PER, len(unseen)))):
                out.append(Pretend(rel, key, fake, rng.randrange(12), rng.randrange(12), rng.randrange(12),
                                   f"pretend:composition:{rel}:{key}:{n}"))
    return out


def composition_records(lang: Language) -> list[tuple[str, list[str]]]:
    """Each probe record's text, and the answers a lookup gives its first
    question instead of the text's: the world's value first, then the false
    values training tells of that place. None where the grammar has no
    `pretend`."""
    if not lang.pretend:
        return []
    told = seen()
    return [("\n".join(lines(lang, r)),
             [answered(lang, r.rel, known.value(r.rel, r.key)),
              *(answered(lang, r.rel, v) for v in sorted(told[(r.rel, r.key)]))])
            for r in composition()]


def more(per: int) -> list[Pretend]:
    """Geography records past `made`'s, for a run that reads more contrast records
    of one word (`[data] pretend_per`, training/README.md#more-contrast-records):
    each fact of a place told with false values up to `per` in all, none of them
    `made`'s or the composition probe's, so the probe stays unseen. A fact with
    fewer values left than that gives what it has (a continent: none past `made`'s)."""
    told = seen()
    probe = {(r.rel, r.key, r.fake) for r in composition()}
    out = []
    for rel in RELS:
        values = known.values(rel)
        for key in known.keys(rel):
            right = known.value(rel, key)
            free = sorted({v for v in values if v != right} - told[(rel, key)]
                          - {v for r_, k_, v in probe if (r_, k_) == (rel, key)})
            rng = random.Random(f"pretend/more/{rel}/{key}")
            for n, fake in enumerate(rng.sample(free, min(max(0, per - len(told[(rel, key)])), len(free)))):
                out.append(Pretend(rel, key, fake, rng.randrange(12), rng.randrange(12), rng.randrange(12),
                                   f"pretend:more:{rel}:{key}:{n}"))
    return out


def more_records(lang: Language, per: int) -> list[str]:
    """The texts of `more(per)`; none where the grammar has no `pretend`."""
    if not lang.pretend:
        return []
    return ["\n".join(lines(lang, r)) for r in more(per)]


def thing(lang: Language, key: str, where: str) -> dict[str, str]:
    """A thing as the text (`where` "text"), a question ("asked") or the
    world's answer ("real", else as the text) names it, with the words
    that agree with it, as the science records say them; the grammar's
    `pretend.science.article` may give each its own article by gender."""
    slots = science.thing(lang, key)
    articles = lang.pretend["science"].get("article", {})
    article = articles.get(where, articles.get("text"))
    if article is not None:
        word = lang.objects[key]
        slots["thing"] = f"{article[word['gender']]} {word['nom']}".strip()
    return slots


def science_answer(lang: Language, r: Pretend) -> str:
    """The question about the text answered from the text: the fact told,
    or the opposite of its opposite."""
    yes = (r.fake == "yes") == (r.asked == r.rel)
    return lang.pretend["science"]["answer"]["yes" if yes else "no"]


def science_real(lang: Language, r: Pretend) -> str:
    """The turn to the world answered from the world: yes or no, and what
    the world says of the thing — the fact asked, or its opposite, or that
    the thing does not."""
    g = lang.pretend["science"]
    yes = world_holds(r.key, r.asked)
    if yes:
        clause, form = r.asked, "is"
    elif r.asked in science.OPPOSITE:
        clause, form = science.OPPOSITE[r.asked], "is"
    else:
        clause, form = r.asked, "not"
    said = g["facts"][clause][form].format(**thing(lang, r.key, "real"))
    return geography.told(lang, g["real"]["yes" if yes else "no"].format(clause=said))


def stated(lang: Language, r: Pretend, value: str | None = None) -> str:
    """The text: the fact with `value` (the record's own by default), in
    the record's frame."""
    g, geo = lang.pretend, lang.geography
    if family(r) == NAMED:
        n = g["named"]
        name = geo["cities"][r.key]["nom"]
        text = known.variant(n["told"][r.pet], r.frame).format(
            name=name, does=known.variant(n["does"], r.does), place=known.variant(n["places"], r.place))
        return geography.told(lang, text)
    story = known.variant(g["stories"], r.frame)
    if family(r) == "science":
        forms = g["science"]["facts"][r.rel]       # the text may tell it in a tense of its own
        yes = (value or r.fake) == "yes"
        fact = forms.get("was" if yes else "was_not", forms["is" if yes else "not"])
        return geography.told(lang, known.variant(g["science"]["told"], r.frame).format(
            tell=story["tell"], clause=fact.format(**thing(lang, r.key, "text"))))
    value = r.fake if value is None else value
    template = known.variant(g["said"][r.rel], r.frame)
    if r.rel == "capital":
        text = geography.say(template, tell=story["tell"], country=geo["countries"][r.key],
                             city=geo["cities"][value])
    elif r.rel == "continent":
        text = geography.say(template, tell=story["tell"], city=geo["cities"][r.key],
                             continent=geo["continents"][value])
    else:
        text = geography.say(template, tell=story["tell"], city=geo["cities"][r.key],
                             language=geo["languages"][value])
    return geography.told(lang, text)


def asked(lang: Language, r: Pretend) -> str:
    """The question about the text, which says the text's story."""
    g, geo = lang.pretend, lang.geography
    if family(r) == NAMED:
        return known.variant(g["named"]["where"], r.ask).format(name=geo["cities"][r.key]["nom"])
    story = known.variant(g["stories"], r.frame)
    if family(r) == "science":
        return geography.told(lang, known.variant(g["science"]["facts"][r.asked]["ask"], r.ask).format(
            story=story["in"], **thing(lang, r.key, "asked")))
    template = known.variant(g["ask"][r.rel], r.ask)
    if r.rel == "capital":
        return geography.told(lang, geography.say(template, story=story["in"],
                                                  country=geo["countries"][r.key]))
    return geography.told(lang, geography.say(template, story=story["in"], city=geo["cities"][r.key]))


def answered(lang: Language, rel: str, value: str) -> str:
    """A value of a fact as an answer: «Рим.», «В Азії.», «Іспанською.»."""
    geo = lang.geography
    if rel == "capital":
        return geography.told(lang, geo["cities"][value]["nom"]) + "."
    return geography.said(lang, geography.Question(rel, ""), value)


def place(lang: Language, r: Pretend) -> str:
    """Where the text puts a named pet, as an answer: «На кріслі.»."""
    return geography.told(lang, known.variant(lang.pretend["named"]["places"], r.place) + ".")


def turned(lang: Language, r: Pretend) -> str:
    """The turn to the world: «А насправді?», or of a named pet the city."""
    if family(r) == NAMED:
        return known.variant(lang.pretend["named"]["city"], r.real).format(
            name=lang.geography["cities"][r.key]["nom"])
    return known.variant(lang.pretend["real"], r.real)


def lines(lang: Language, r: Pretend) -> list[str]:
    """The five lines of a record: the text, the question about it and
    its answer, the turn to the world and the world's answer."""
    if family(r) == NAMED:
        text_answer, real_answer = place(lang, r), known.said(lang, "continent", r.key)
    elif family(r) == "science":
        text_answer, real_answer = science_answer(lang, r), science_real(lang, r)
    else:
        text_answer, real_answer = answered(lang, r.rel, r.fake), known.said(lang, r.rel, r.key)
    return [stated(lang, r), f"> {asked(lang, r)}", f"< {text_answer}", f"> {turned(lang, r)}", f"< {real_answer}"]


def marks(lang: Language, r: Pretend, text: str) -> tuple:
    """What the record knows that its text does not say
    (corpus.Mark). The value a game gives a place is a free draw, any
    other the world holds for that fact, as likely each: the text told
    with each of them says where it stands and how each is written. So
    is where the text puts a named pet. Where the text and the world
    differ, each answer is what the other source gets wrong: the
    question about the text, which the world answers otherwise, and the
    turn to the world, which the text answers otherwise."""
    from dataclasses import replace

    from nsm.core.corpus import contrast
    fam = family(r)
    out = []
    if fam == "geography":
        right = known.value(r.rel, r.key)
        tellings = [stated(lang, r, v) for v in known.values(r.rel) if v != right]
        out += _drawn(lang, text, tellings, "pretend:value")
        out.append(contrast("pretend:text", 0, answered(lang, r.rel, right)))
        out.append(contrast("pretend:world", 1, answered(lang, r.rel, r.fake)))
    elif fam == NAMED:
        out += _drawn(lang, text, [stated(lang, replace(r, place=i)) for i in range(12)], "pretend:place")
        out.append(contrast("pretend:text", 0, known.said(lang, "continent", r.key)))
        out.append(contrast("pretend:world", 1, place(lang, r)))
    else:
        told = science_answer(lang, r)
        world = lang.pretend["science"]["answer"]["yes" if world_holds(r.key, r.asked) else "no"]
        if told != world:
            out.append(contrast("pretend:text", 0, world))
            out.append(contrast("pretend:world", 1, told))
    return tuple(out)


def _drawn(lang: Language, text: str, tellings: list[str], fam: str) -> list:
    """The free mark of the part of the first line that the tellings
    differ in, widened to whole words, with each telling's words there
    as an alternative, as likely each; none where the record's own
    telling is not among them."""
    from nsm.core.corpus import free
    own = text.split("\n")[0]
    if own not in tellings or len(set(tellings)) < 2:
        return []
    head = len(_common(tellings))
    tail = len(_common([t[::-1] for t in tellings]))
    head = min(head, *(len(t) - tail for t in tellings))
    while head and (own[head - 1].isalnum() or own[head - 1] in "'’-"):
        head -= 1
    tail = min(tail, *(len(t) - head for t in tellings))
    while tail and (own[-tail].isalnum() or own[-tail] in "'’-"):
        tail -= 1
    weights: dict[str, float] = {}
    for t in tellings:
        said = t[head:len(t) - tail]
        weights[said] = weights.get(said, 0.0) + 1.0 / len(tellings)
    said = own[head:len(own) - tail]
    if not said.strip():
        return []
    return [free(fam, 0, head, said, tuple(sorted(weights.items())))]


def _common(texts: list[str]) -> str:
    """The longest start all the texts share."""
    first, last = min(texts), max(texts)
    n = 0
    while n < min(len(first), len(last)) and first[n] == last[n]:
        n += 1
    return first[:n]


def records(lang: Language) -> list[tuple[Pretend, str]]:
    """Each record and its text; none where the grammar has no `pretend`.
    A family the grammar does not say is left out."""
    if not lang.pretend:
        return []
    said = {"geography", *(f for f in ("science", NAMED) if f in lang.pretend)}
    return [(r, "\n".join(lines(lang, r))) for r in made() if family(r) in said]
