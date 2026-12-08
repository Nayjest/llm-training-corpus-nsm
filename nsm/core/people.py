"""People records: who a person is, and what people can do together.

    Ярослав — водій, йому 34 роки. Леся — лікарка, їй 26 років. Наталка — учителька, їй 47 років.
    > Ким працює Леся?
    < Лікаркою.
    > Скільки років було Наталці 12 років тому?
    < 35 років.
    > Хто з них наймолодший?
    < Леся.
    > Хто старший: Ярослав чи Леся? На скільки років?
    < Ярослав, на 8 років.

    Тетяна говорить лише німецькою. Віктор говорить українською, іспанською й німецькою. Оля говорить українською й німецькою. Степан говорить лише іспанською.
    > Хто з них може допомогти Степанові поговорити з Тетяною?
    < Віктор.
    > Хто з них говорить іспанською?
    < Віктор і Степан.
    > Чи можуть Степан і Оля поговорити між собою?
    < Ні: у них немає спільної мови.

A person here is an adult with a name, an age, a work and the languages
they speak; what a record asks follows from what it says of them. The
kinds:

- `person`: three people, each with their work and age («Оля —
  лікарка, їй 34 роки»). Who of them is the oldest or the youngest
  (the answer at each place about as often); who of two is older and by
  how many years, or how old one was when another was born; how old one
  will be in some years or was some years ago; who of them does what a
  work does (treats the sick, sells things in a shop), or what one's
  work is.
- `speak`: four people and the languages each speaks, one to three of
  them. Whether two can talk to each other (yes as often as no, and in
  which language); who can help two who cannot (the only one who speaks
  a language of each); who of them speaks a language.

Ages are 22 to 64, no two closer than two years; a work and a language
are words of the grammar's `people` section, as are the questions, the
answers and `years` by the number's plural category («1 рік», «22
роки», «25 років»; Polish «22 lata», «25 lat»). A word that agrees with
someone (`by_gender`: «йому», «їй»; «miał», «miała») is taken by the
gender of the one it is about; a question about the group takes the
women's form only where all of them are women («Котра з них
найстарша?»).
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import dataclass

from nsm.core.history import plural
from nsm.core.mind import person as named
from nsm.core.realize import Language

KINDS = ("person", "speak")
RECORDS = 60              # records of each kind
PEOPLE = 50               # names a record draws from (names.yaml, by index)
WORKS = ("doctor", "teacher", "cook", "driver", "seller")
LANGUAGES = ("uk", "pl", "es", "en", "de", "fr")
AGES = (22, 64)
APART = 2                 # years at least between two ages
YEARS = (2, 15)           # how many years ahead or back a question asks of
ENDS = ("oldest", "youngest")
PAIRS = ("older", "born")
WHEN = ("later", "ago")
WORKED = ("does", "job")


@dataclass(frozen=True, slots=True)
class Person:
    name: int                         # by index in names.yaml: a man's even
    age: int = 0
    work: str = ""
    speaks: tuple[str, ...] = ()      # in LANGUAGES order

    @property
    def gender(self) -> str:
        return "m" if self.name % 2 == 0 else "f"


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # person: oldest, youngest, older, born, later, ago, does, job;
                          # speak: talk, who, help
    a: int = -1           # people by place in the record
    b: int = -1
    n: int = 0            # later, ago: years
    what: str = ""        # does: a work; who: a language


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    people: tuple[Person, ...]
    questions: tuple[Question, ...] = ()


# --- what follows ----------------------------------------------------------

def shared(a: Person, b: Person) -> tuple[str, ...]:
    """The languages two people both speak."""
    return tuple(x for x in LANGUAGES if x in a.speaks and x in b.speaks)


def helpers(r: Record, a: int, b: int) -> tuple[int, ...]:
    """Who else can talk to each of two people, and so help them talk."""
    p = r.people
    return tuple(c for c in range(len(p))
                 if c not in (a, b) and shared(p[c], p[a]) and shared(p[c], p[b]))


def answer(r: Record, q: Question):
    """A person by place; a person and years (older); years; a work; the
    languages two share (none: they cannot talk); the people by place."""
    p = r.people
    if q.kind in ENDS:
        ages = [x.age for x in p]
        return ages.index(max(ages) if q.kind == "oldest" else min(ages))
    if q.kind == "older":
        return (q.a if p[q.a].age > p[q.b].age else q.b), abs(p[q.a].age - p[q.b].age)
    if q.kind == "born":
        return p[q.a].age - p[q.b].age
    if q.kind == "later":
        return p[q.a].age + q.n
    if q.kind == "ago":
        return p[q.a].age - q.n
    if q.kind == "does":
        return next(i for i, x in enumerate(p) if x.work == q.what)
    if q.kind == "job":
        return p[q.a].work
    if q.kind == "talk":
        return shared(p[q.a], p[q.b])
    if q.kind == "who":
        return tuple(i for i, x in enumerate(p) if q.what in x.speaks)
    return helpers(r, q.a, q.b)


# --- the records -------------------------------------------------------------

def _least(rng: random.Random, values, given: Counter):
    """Of the answers a question can get, one given least so far."""
    return min(sorted(values, key=str), key=lambda v: (given[v], rng.random()))


def _named(rng: random.Random, genders: list[str]) -> list[int]:
    """Names for people of these genders, no two the same."""
    men, women = rng.sample(range(0, PEOPLE, 2), 5), rng.sample(range(1, PEOPLE, 2), 5)
    return [men.pop() if g == "m" else women.pop() for g in genders]


def _ages(rng: random.Random, n: int) -> list[int]:
    while True:
        ages = [rng.randint(*AGES) for _ in range(n)]
        if all(abs(x - y) >= APART for x, y in itertools.combinations(ages, 2)):
            return ages


def _person(rng: random.Random, i: int, given: dict[str, Counter], seen: set) -> Record:
    """Three people with their works and ages; four questions, a kind
    of each pair in turn (ENDS, PAIRS, WHEN, WORKED), each kind in half
    of the records and every mix of them in some."""
    end, pair, when, worked = (ENDS[i % 2], PAIRS[i // 2 % 2], WHEN[i // 3 % 2],
                               WORKED[i // 5 % 2])
    while True:
        # the work asked of (does), the one asked least so far, among the three
        what = _least(rng, WORKS, given["does"]) if worked == "does" else ""
        works = rng.sample([w for w in WORKS if w != what], 3 - bool(what)) + [what] * bool(what)
        rng.shuffle(works)
        people = [Person(n, a, w) for n, a, w in
                  zip(_named(rng, [rng.choice("mf") for _ in range(3)]), _ages(rng, 3), works)]
        # the oldest (or youngest) to the place it has been least
        place = _least(rng, range(3), given[end])
        j = answer(Record("person", tuple(people)), Question(end))
        people[j], people[place] = people[place], people[j]
        p = tuple(people)
        if pair == "older":
            a, b = rng.sample(range(3), 2)
            first = _least(rng, (True, False), given["older"])     # the older one named first
            if (p[a].age > p[b].age) != first:
                a, b = b, a
        else:
            a, b = sorted(rng.sample(range(3), 2), key=lambda k: -p[k].age)
        who = _least(rng, range(3), given[when])
        if worked == "does":
            last = Question("does", what=what)
        else:
            last = Question("job", _least(rng, range(3), given["job"]))
        asked = [Question(end), Question(pair, a, b), Question(when, who, n=rng.randint(*YEARS)),
                 last]
        key = (p, tuple(asked))
        if key in seen:
            continue
        seen.add(key)
        given[end][place] += 1
        if pair == "older":
            given["older"][first] += 1
        given[when][who] += 1
        given[worked][last.what or last.a] += 1
        rng.shuffle(asked)
        return Record("person", p, tuple(asked))


def _speak(rng: random.Random, i: int, given: dict[str, Counter], seen: set) -> Record:
    """Four people and the languages they speak; whether two can talk,
    who can help two who cannot, who speaks a language."""
    while True:
        pool = rng.sample(LANGUAGES, rng.choice((3, 4)))
        speaks = [set(rng.sample(pool, rng.choice((1, 1, 2, 2, 2, 3)))) for _ in range(4)]
        if set(pool) != set().union(*speaks):
            continue
        names = _named(rng, [rng.choice("mf") for _ in range(4)])
        p = tuple(Person(n, speaks=tuple(x for x in LANGUAGES if x in s))
                  for n, s in zip(names, speaks))
        r = Record("speak", p)
        pairs = [pq for pq in itertools.permutations(range(4), 2)]
        apart = [(a, b) for a, b in pairs if not shared(p[a], p[b]) and len(helpers(r, a, b)) == 1]
        if not apart:
            continue
        helped = rng.choice(apart)
        can = _least(rng, (True, False), given["talk"])
        talks = [(a, b) for a, b in pairs if bool(shared(p[a], p[b])) == can
                 and {a, b} != set(helped)]
        if not talks:
            continue
        language = _least(rng, sorted(pool), given["who"])
        asked = [Question("talk", *rng.choice(talks)), Question("help", *helped),
                 Question("who", what=language)]
        key = (p, tuple(asked))
        if key in seen:
            continue
        seen.add(key)
        given["talk"][can] += 1
        given["who"][language] += 1
        rng.shuffle(asked)
        return Record("speak", p, tuple(asked))


def made() -> list[Record]:
    """RECORDS of each kind; answers spread as evenly as the people let them."""
    out = []
    for kind, draw in (("person", _person), ("speak", _speak)):
        given: dict[str, Counter] = {k: Counter() for k in
                                     (*ENDS, *PAIRS, *WHEN, *WORKED, "talk", "who")}
        seen: set = set()
        out += [draw(random.Random(f"people:{kind}:{i}"), i, given, seen) for i in range(RECORDS)]
    return out


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- the text -------------------------------------------------------------

def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def gender(people) -> str:
    """The gender a group takes: `f` only where all of them are women."""
    return "f" if all(x.gender == "f" for x in people) else "m"


def agreeing(lang: Language, g: str) -> dict:
    """The words that agree with someone of a gender (`by_gender`)."""
    return {k: v[g] for k, v in lang.people.get("by_gender", {}).items()}


def listed(lang: Language, items: list[str]) -> str:
    """«a», «a і b», «a, b і c»."""
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} {lang.people['and']} {items[-1]}"


def years(lang: Language, n: int) -> str:
    """«34 роки», "1 year"."""
    return f"{n} {lang.people['years'][plural(lang.code, n)]}"


def _slots(lang: Language, r: Record, a: int = -1, b: int = -1) -> dict:
    """A person's forms (`a`, `b`) and the words agreeing with them (`ga`,
    `gb`), with the two together (`gp`) and the whole group (`gg`)."""
    p = r.people
    slots = {"gg": agreeing(lang, gender(p))}
    if a >= 0:
        slots |= {"a": named(lang, p[a].name), "ga": agreeing(lang, p[a].gender)}
    if b >= 0:
        slots |= {"b": named(lang, p[b].name), "gb": agreeing(lang, p[b].gender),
                  "gp": agreeing(lang, gender((p[a], p[b])))}
    return slots


def work(lang: Language, x: Person) -> dict:
    """A work's word for someone of a gender, in its forms."""
    return lang.people["works"][x.work][x.gender]


def tongues(lang: Language, speaks) -> str:
    return listed(lang, [lang.people["languages"][x] for x in speaks])


def names(lang: Language, r: Record, found) -> str:
    return listed(lang, [named(lang, r.people[i].name)["nom"] for i in found])


def opening(lang: Language, r: Record) -> list[str]:
    g = lang.people
    told = []
    for i, x in enumerate(r.people):
        if r.kind == "person":
            told.append(g["profile"].format(work=work(lang, x), age=years(lang, x.age),
                                            **_slots(lang, r, i)))
        else:
            frame = g["speaks_only" if len(x.speaks) == 1 else "speaks"]
            told.append(frame.format(list=tongues(lang, x.speaks), **_slots(lang, r, i)))
    return [lang.fill(" ".join(told))]


def ask(lang: Language, r: Record, q: Question) -> str:
    g = lang.people
    slots = _slots(lang, r, q.a, q.b)
    if q.kind in ("later", "ago"):
        slots["n"] = years(lang, q.n)
    if q.kind == "does":
        slots["does"] = g["doing"][q.what]
    if q.kind == "who":
        slots["language"] = g["languages"][q.what]
    return lang.fill(g[q.kind].format(**slots))


def said(lang: Language, r: Record, q: Question, value) -> str:
    g = lang.people
    if q.kind in (*ENDS, "does"):
        return f"{named(lang, r.people[value].name)['nom']}."
    if q.kind == "older":
        who, n = value
        return lang.fill(g["older_answer"].format(a=named(lang, r.people[who].name),
                                                  n=years(lang, n)))
    if q.kind in ("born", "later", "ago"):
        return lang.fill(g["age_answer"].format(n=years(lang, value)))
    if q.kind == "job":
        x = r.people[q.a]
        return lang.fill(capital(g["job_answer"].format(work=work(lang, x),
                                                        **_slots(lang, r, q.a))))
    if q.kind == "talk":
        if not value:
            return lang.fill(g["talk_no"].format(**_slots(lang, r, q.a, q.b)))
        return lang.fill(g["talk_yes"].format(list=tongues(lang, value)))
    return lang.fill(capital(names(lang, r, value)) + ".")


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, q, answer(r, q))}")
    return "\n".join(out)
