"""People records: who a person is, what people can do together, and
what someone is like.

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

    Кожен будинок стоїть на одній вулиці, кожна вулиця — в одному місті, кожне місто — в одній країні. Відповідай лише на підставі сказаного: якщо з нього відповідь не випливає, відповідь — «невідомо».
    Михайло й Назар живуть у різних країнах. Наталка й Михайло живуть у різних країнах. Дмитро й Михайло живуть в одній країні, але в різних містах.
    > Чи живуть Назар і Наталка в одній країні?
    < Невідомо.
    > Чи живуть Назар і Дмитро в одній країні?
    < Ні.
    > Чи живуть Дмитро й Наталка в одному місті?
    < Ні.

    Аліна вже 16 років грає в команді. Команді 16 років, у ній 9 людей. Вона вже 14 років живе в місті. Місту 691 рік, у ньому 73 000 людей. Вона вже 6 років співає в хорі. Хорові 40 років, у ньому 57 людей.
    > Що Аліна почала робити раніше: грати в команді чи жити в місті?
    < Грати в команді.
    > Скільки людей у команді, крім Аліни?
    < 8 людей.
    > Де більше людей: у команді чи в хорі?
    < У хорі.
    > Чи грає Аліна в команді від самого початку?
    < Так.

    Хто керує людиною, той через неї керує й тими, ким керує вона.
    Шестеро людей працюють на одній фірмі. Микола керує Златою. Вікторія керує Мартою. Марта керує Миколою, Юрієм і Галиною.
    > Хто керує Галиною — безпосередньо чи через інших?
    < Марта й Вікторія.
    > Чи керує Юрій Вікторією (прямо чи через когось)?
    < Ні.
    > Чи в Галини й Злати той самий безпосередній керівник?
    < Ні.
    > Ким безпосередньо керує Микола?
    < Златою.

    Тетяна й Василь познайомилися, коли їй було 27 років, а йому — 23. Через 2 роки після знайомства в них народилася донька. Через 3 роки після знайомства вони одружилися.
    > Хто старший: Тетяна чи Василь? На скільки років?
    < Тетяна, на 4 роки.
    > Що було раніше: весілля чи народження доньки?
    < Народження доньки.
    > Скільки років минуло між весіллям і народженням доньки?
    < 1 рік.
    > Скільки років було Тетяні, коли в них народилася донька?
    < 29 років.

    Максим часто бреше, навіть коли в цьому немає потреби. Ярослав часто каже неправду, тому люди йому не вірять. Оксана завжди каже правду, навіть коли це їй шкодить.
    > Хто з них може тобі збрехати?
    < Максим і Ярослав.
    > Чи нечесна Оксана?
    < Ні.
    > Хто з них чесний?
    < Оксана.
    > Який Максим: чесний чи нечесний?
    < Нечесний.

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
- `place`: four people and three facts of where two of them live: in
  one building, on one street but in different buildings, in one town
  but on different streets, in one country but in different towns, or
  in different countries. Whether two that no fact joins live in one
  building, on one street, in one town or in one country: yes, no, or
  unknown where the facts leave both open (each about as often, and
  each place with each answer about as often as it can be). Half of
  the records first say that each building stands on one street, each
  street is in one town and each town in one country, and that what
  the facts do not tell is unknown.
- `group`: one person, the town they live in and two of a company, a
  choir and a team; how many years they have been in each, how many
  people each has («73 000 людей», "73,000 people") and how old each
  is. Where there are more people, of the two that are not the town
  (each group the answer about as often, the first named as often as
  the second); how many there are besides the person; what they
  started first (the town as often as not); how old a group was when
  they joined it, or whether they have been in it from the start (yes
  as often as no). A Ukrainian or English sentence names the person
  again as «Вона», "She"; a Polish or Spanish one by its verb alone
  («Śpiewa w chórze od 6 lat»).
- `boss`: six people at one company, each but one managed directly by
  one of them, at most three by one, in chains of at most three; said
  one who manages at a time, in any order («Марта керує Миколою, Юрієм
  і Галиною»). Who manages someone directly, or whom someone does (in
  turn); who manages someone directly or through others, the nearest
  first, or who manages everyone (in turn); whether one manages another
  that way (yes as often as no, a yes always through someone between),
  and whether one person manages two directly (yes as often as no).
  Half of the records first say that whoever manages a person manages
  through them those that person manages. A name after the verb takes
  the form `managed` names: «Миколою», «Markiem», «a Andrés».
- `couple`: a man and a woman (either named first), the ages they met
  at, 19 to 38 and never the same, how many years after meeting they
  married and a son or a daughter was born. In every other record the
  birth is told from the wedding («Через 2 роки після весілля»), and
  the record asks how many years passed from meeting to the birth; in
  the rest both are told from the meeting, the birth said first as
  often as second and the child born before the wedding as often as
  after, and it asks how many years passed between the two and which
  came first. Who is older and by how many years; how old one was at
  the wedding or at the birth (the man as often as the woman).
- `character`: three people of one axis, every other record truth
  (honest, dishonest) or sharing (fair, greedy), two of one trait and
  one of the other, each told by one of two habits and never by the
  word («Леся завжди каже правду, навіть коли це їй шкодить»); two of
  one trait by different habits. Who of them is of a trait (each trait
  of the axis as often), who will do what the other trait does («Хто з
  них може тобі збрехати?»); what one of them is like, of the two
  (the answer named first as often as second), and whether another is
  of a trait (yes as often as no).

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

import functools
import itertools
import random
from collections import Counter
from dataclasses import dataclass, replace

from nsm.core.history import plural
from nsm.core.mind import person as named
from nsm.core.numbers import whole
from nsm.core.realize import Language

KINDS = ("person", "speak", "place", "group", "boss", "couple", "character")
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
PLACES = ("country", "town", "street", "building")    # each inside one of the place before
TIES = ("building", "street", "town", "country", "none")   # the smallest place two share
GROUPS = ("town", "company", "choir", "team")
SIZES = {"town": (5_000, 90_000), "company": (8, 200), "choir": (12, 60), "team": (8, 25)}
OLD = {"town": (150, 900), "company": (3, 40), "choir": (3, 45), "team": (2, 30)}
STAYED = (1, 40)          # years one has been in a group, less than its age but from the start
LAST = ("existed", "start")
STAFF = 6                 # people at the company of a boss record
UNDER = 3                 # people one manages directly at most
DEPTH = 3                 # steps from the one who manages everyone down at most
FIRST = ("boss", "manages")
CHAIN = ("above", "head")
MET = (19, 38)            # couple: the ages they met at
SOONER = (1, 5)           # couple: years from meeting to the first of a wedding and a birth
LATER = (1, 5)            # couple: years from that to the other
EVENTS = ("wed", "child")
AXES = {"truth": ("honest", "dishonest"), "share": ("fair", "greedy")}   # character: two traits each
TRAITS = tuple(t for pair in AXES.values() for t in pair)
HABITS = 2                # character: the habits each trait is told by


@dataclass(frozen=True, slots=True)
class Person:
    name: int                         # by index in names.yaml: a man's even
    age: int = 0
    work: str = ""
    speaks: tuple[str, ...] = ()      # in LANGUAGES order
    trait: str = ""                   # TRAITS
    habit: int = 0                    # the habit the trait is told by

    @property
    def gender(self) -> str:
        return "m" if self.name % 2 == 0 else "f"


@dataclass(frozen=True, slots=True)
class Tie:
    a: int                # people by place in the record
    b: int
    shared: str           # TIES: the smallest place both live in; none: not one country


@dataclass(frozen=True, slots=True)
class Group:
    what: str             # GROUPS
    size: int             # people in it, the one it is about too
    age: int              # years it has been there
    stayed: int           # years the one it is about has been in it


@dataclass(frozen=True, slots=True)
class Couple:
    wed: int              # years from their meeting to the wedding
    born: int             # years from their meeting to the child's birth
    child: str            # m: a son, f: a daughter
    chain: bool = False   # the birth told from the wedding
    child_said: bool = False    # the birth said before the wedding


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # person: oldest, youngest, older, born, later, ago, does, job;
                          # speak: talk, who, help; place: same;
                          # group: bigger, besides, earlier, existed, start;
                          # boss: boss, manages, above, head, is_above, same_boss;
                          # couple: older, age_wed, age_child, span, between, first;
                          # character: trait, act, like, is_trait
    a: int = -1           # people (groups in a group record) by place in the record
    b: int = -1
    n: int = 0            # later, ago: years
    what: str = ""        # does: a work; who: a language; same: a place; trait, act,
                          # is_trait: a trait; like: the trait named first


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    people: tuple[Person, ...]
    questions: tuple[Question, ...] = ()
    rule: bool = False                # place, boss: the rule said first
    ties: tuple[Tie, ...] = ()        # place
    groups: tuple[Group, ...] = ()    # group: the first person's
    bosses: tuple[int, ...] = ()      # boss: who manages each directly, -1: no one
    told: tuple[int, ...] = ()        # boss: who manages someone, in the order said
    couple: Couple | None = None      # couple: when they married and the child was born


# --- what follows ----------------------------------------------------------

def shared(a: Person, b: Person) -> tuple[str, ...]:
    """The languages two people both speak."""
    return tuple(x for x in LANGUAGES if x in a.speaks and x in b.speaks)


def helpers(r: Record, a: int, b: int) -> tuple[int, ...]:
    """Who else can talk to each of two people, and so help them talk."""
    p = r.people
    return tuple(c for c in range(len(p))
                 if c not in (a, b) and shared(p[c], p[a]) and shared(p[c], p[b]))


@functools.cache
def _worlds(n: int) -> tuple:
    """Every way n people can live: for each of PLACES, coarse to fine,
    who shares one (the same number), each inside one of the place before."""
    splits = [(0,)]
    for i in range(1, n):
        splits = [s + (k,) for s in splits for k in range(max(s) + 2)]
    worlds = [(s,) for s in splits]
    for _ in PLACES[1:]:
        worlds = [w + (s,) for w in worlds for s in splits
                  if all(w[-1][i] == w[-1][j] for i in range(n) for j in range(i) if s[i] == s[j])]
    return tuple(worlds)


def tie(world, a: int, b: int) -> str:
    """The smallest place two share in a world, or none."""
    shared = [place for k, place in enumerate(PLACES) if world[k][a] == world[k][b]]
    return shared[-1] if shared else "none"


@functools.cache
def _allowed(n: int, ties: tuple[Tie, ...]) -> tuple:
    return tuple(w for w in _worlds(n) if all(tie(w, t.a, t.b) == t.shared for t in ties))


def known(r: Record, a: int, b: int, place: str) -> bool | None:
    """Whether two live in one such place in every way the facts allow
    (True), in none (False), or the facts do not tell (None)."""
    k = PLACES.index(place)
    found = {w[k][a] == w[k][b] for w in _allowed(len(r.people), r.ties)}
    return found.pop() if len(found) == 1 else None


def above(r: Record, b: int) -> tuple[int, ...]:
    """Everyone who manages someone, directly or through others: the
    one who does it directly first, then up the chain."""
    up, k = [], r.bosses[b]
    while k >= 0:
        up.append(k)
        k = r.bosses[k]
    return tuple(up)


def axis(trait: str) -> str:
    return next(a for a, pair in AXES.items() if trait in pair)


def opposite(trait: str) -> str:
    """The other trait of the axis: dishonest for honest."""
    pair = AXES[axis(trait)]
    return pair[1 - pair.index(trait)]


def managed(r: Record, b: int) -> tuple[int, ...]:
    """Whom someone manages directly."""
    return tuple(k for k, x in enumerate(r.bosses) if x == b)


def answer(r: Record, q: Question):
    """A person by place; a person and years (older); years; a work; the
    languages two share (none: they cannot talk); the people by place;
    True, False or None (same); a group by place; a number of people; a
    trait (like)."""
    p, g = r.people, r.groups
    if q.kind in ("trait", "act"):
        return tuple(k for k, x in enumerate(p) if x.trait == q.what)
    if q.kind == "like":
        return p[q.a].trait
    if q.kind == "is_trait":
        return p[q.a].trait == q.what
    if q.kind == "boss":
        return r.bosses[q.a]
    if q.kind == "manages":
        return managed(r, q.a)
    if q.kind == "above":
        return above(r, q.a)
    if q.kind == "head":
        return r.bosses.index(-1)
    if q.kind == "is_above":
        return q.a in above(r, q.b)
    if q.kind == "same_boss":
        return r.bosses[q.a] == r.bosses[q.b]
    if q.kind == "same":
        return known(r, q.a, q.b, q.what)
    if q.kind == "bigger":
        return q.a if g[q.a].size > g[q.b].size else q.b
    if q.kind == "besides":
        return g[q.a].size - 1
    if q.kind == "earlier":
        return q.a if g[q.a].stayed > g[q.b].stayed else q.b
    if q.kind == "existed":
        return g[q.a].age - g[q.a].stayed
    if q.kind == "start":
        return g[q.a].stayed == g[q.a].age
    if q.kind in ("age_wed", "age_child"):
        return p[q.a].age + (r.couple.wed if q.kind == "age_wed" else r.couple.born)
    if q.kind == "span":
        return r.couple.born
    if q.kind == "between":
        return abs(r.couple.born - r.couple.wed)
    if q.kind == "first":
        return "wed" if r.couple.wed < r.couple.born else "child"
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


def _place(rng: random.Random, i: int, given: dict[str, Counter], seen: set) -> Record:
    """Four people joined by three facts of where two live (one of the
    kind said least so far, two of any kind); a question of each pair no fact
    joins: one of them gets the answer given least so far (yes, no or
    unknown), the others a place and an answer given together least of
    those they can get."""
    target = _least(rng, (True, False, None), given["same"])
    while True:
        tied = Counter(given["tie"])
        ties = []
        for b in range(1, 4):                       # each joined to one before: a tree
            shared = _least(rng, TIES, tied) if b == 1 else rng.choice(TIES)
            tied[shared] += 1
            ends = (rng.randrange(b), b)
            ties.append(Tie(*(ends if rng.random() < 0.5 else ends[::-1]), shared))
        rng.shuffle(ties)
        mentioned = list(dict.fromkeys(x for t in ties for x in (t.a, t.b)))
        ties = tuple(Tie(mentioned.index(t.a), mentioned.index(t.b), t.shared) for t in ties)
        p = tuple(Person(n) for n in _named(rng, [rng.choice("mf") for _ in range(4)]))
        r = Record("place", p, (), i % 2 == 0, ties)
        joined = {frozenset((t.a, t.b)) for t in ties}
        pairs = []
        for a, b in itertools.combinations(range(4), 2):
            if frozenset((a, b)) not in joined:
                by: dict = {}
                for place in PLACES:
                    by.setdefault(known(r, a, b, place), []).append(place)
                pairs.append(((b, a) if rng.random() < 0.5 else (a, b), by))
        hit = [k for k, (_, by) in enumerate(pairs) if target in by]
        if not hit:
            continue
        pairs.insert(0, pairs.pop(rng.choice(hit)))
        same, where = Counter(given["same"]), Counter(given["where"])
        asked = []
        for k, ((a, b), by) in enumerate(pairs):
            can = [(place, v) for v, places in by.items() for place in places
                   if k or v == target]
            place, value = _least(rng, can, where)
            same[value] += 1
            where[place, value] += 1
            asked.append(Question("same", a, b, what=place))
        key = (p, ties, tuple(asked))
        if key in seen:
            continue
        seen.add(key)
        given["tie"], given["same"], given["where"] = tied, same, where
        rng.shuffle(asked)
        return replace(r, questions=tuple(asked))


def _group(rng: random.Random, i: int, given: dict[str, Counter], seen: set) -> Record:
    """One person in a town and two other groups (each pair of them in
    turn); where there are more people (each group the answer about as
    often), how many besides the person, what they started first (the
    town about as often as the rest), and how old a group was when they
    joined it or whether they have been in it from the start (in turn)."""
    last = LAST[i % 2]
    two = list(itertools.combinations(GROUPS[1:], 2))[i // 2 % 3]
    wins = _least(rng, two, given["wins"])
    while True:
        whats = ["town", *two]
        rng.shuffle(whats)
        groups = []
        for what in whats:
            low, high = SIZES[what]
            size = rng.randint(low // 1000, high // 1000) * 1000 if what == "town" else rng.randint(low, high)
            age = rng.randint(*OLD[what])
            groups.append(Group(what, size, age, rng.randint(STAYED[0], min(age - 1, STAYED[1]))))
        x, y = [k for k, grp in enumerate(groups) if grp.what != "town"]
        if abs(groups[x].size - groups[y].size) < 2:
            continue
        if groups[x if groups[x].size > groups[y].size else y].what != wins:
            continue
        if last == "start":
            k = rng.choice((x, y))
            yes = _least(rng, (True, False), given["start"])
            if yes:
                groups[k] = replace(groups[k], stayed=groups[k].age)
            ending = Question("start", k)
        else:
            ending = Question("existed", _least(rng, range(3), Counter(
                {k: given["existed"][grp.what] for k, grp in enumerate(groups)})))
        first = _least(rng, (True, False), given["bigger"])         # the bigger named first
        bigger = Question("bigger", *((x, y) if (groups[x].size > groups[y].size) == first else (y, x)))
        apart = [(c, d) if groups[c].stayed > groups[d].stayed else (d, c)
                 for c, d in itertools.combinations(range(3), 2)
                 if groups[c].stayed != groups[d].stayed]
        if not apart:
            continue
        town = _least(rng, (True, False), given["town"])           # the town started first
        apart = [(c, d) for c, d in apart if (groups[c].what == "town") == town]
        if not apart:
            continue
        c, d = rng.choice(apart)
        sooner = _least(rng, (True, False), given["earlier"])      # started first, named first
        if not sooner:
            c, d = d, c
        asked = [bigger, Question("besides", rng.choice((x, y))), Question("earlier", c, d), ending]
        p = (Person(_named(rng, [rng.choice("mf")])[0]),)
        key = (p, tuple(groups), tuple(asked))
        if key in seen:
            continue
        seen.add(key)
        given["wins"][wins] += 1
        given["bigger"][first] += 1
        given["earlier"][sooner] += 1
        given["town"][town] += 1
        if last == "start":
            given["start"][yes] += 1
        else:
            given["existed"][groups[ending.a].what] += 1
        rng.shuffle(asked)
        return Record("group", p, tuple(asked), groups=tuple(groups))


def _boss(rng: random.Random, i: int, given: dict[str, Counter], seen: set) -> Record:
    """Six people at one company, each but one managed directly by one
    of them, said one who manages at a time: who manages someone
    directly or whom someone does (in turn); who manages someone directly
    or through others, or who manages everyone (in turn); whether one
    manages another that way, and whether one person manages two
    directly (each yes as often as no)."""
    first, second = FIRST[i % 2], CHAIN[i // 2 % 2]
    while True:
        up = [-1]
        for k in range(1, STAFF):
            up.append(rng.choice([b for b in range(k) if up.count(b) < UNDER
                                  and len(above(Record("boss", (), bosses=tuple(up)), b)) < DEPTH]))
        said = sorted(set(up) - {-1})
        rng.shuffle(said)
        place: dict[int, int] = {}                  # people by first mention
        for b in said:
            place.setdefault(b, len(place))
            new = [k for k in range(STAFF) if up[k] == b and k not in place]
            rng.shuffle(new)
            for k in new:
                place[k] = len(place)
        bosses = [0] * STAFF
        for k, b in enumerate(up):
            bosses[place[k]] = place[b] if b >= 0 else -1
        p = tuple(Person(n) for n in _named(rng, rng.sample("mmmmmfffff", STAFF)))
        r = Record("boss", p, (), i // 3 % 2 == 0, bosses=tuple(bosses),
                   told=tuple(place[b] for b in said))
        deep = [k for k in range(STAFF) if len(above(r, k)) >= 2]
        if second == "above" and not deep:
            continue
        asked = [Question(first, rng.choice([k for k in range(STAFF) if bosses[k] >= 0]
                                            if first == "boss" else list(r.told))),
                 Question("above", rng.choice(deep)) if second == "above" else Question("head")]
        yes = _least(rng, (True, False), given["is_above"])
        pairs = [(a, b) for a, b in itertools.permutations(range(STAFF), 2)
                 if (a in above(r, b)) == yes]
        if yes and any(bosses[b] != a for a, b in pairs):     # through others, where there is one
            pairs = [(a, b) for a, b in pairs if bosses[b] != a]
        asked.append(Question("is_above", *rng.choice(pairs)))
        alike = _least(rng, (True, False), given["same_boss"])
        pairs = [(a, b) for a, b in itertools.permutations(range(STAFF), 2)
                 if bosses[a] >= 0 and bosses[b] >= 0 and (bosses[a] == bosses[b]) == alike]
        asked.append(Question("same_boss", *rng.choice(pairs)))
        key = (p, r.bosses, r.told, tuple(asked))
        if key in seen:
            continue
        seen.add(key)
        given["is_above"][yes] += 1
        given["same_boss"][alike] += 1
        rng.shuffle(asked)
        return replace(r, questions=tuple(asked))


def _couple(rng: random.Random, i: int, given: dict[str, Counter], seen: set) -> Record:
    """A man and a woman, the ages they met at, a wedding and a child;
    every other record tells the birth from the wedding (`chain`) and
    asks the years from meeting to it, the rest tell both from the
    meeting and ask the years between them and which came first."""
    chain = i % 2 == 0
    while True:
        young = rng.randint(MET[0], MET[1] - 1)
        old = rng.randint(young + 1, min(young + 8, MET[1]))
        man_older = _least(rng, (True, False), given["man_older"])
        man, woman = _named(rng, ["m", "f"])
        pair = [Person(man, old if man_older else young), Person(woman, young if man_older else old)]
        man_first = _least(rng, (True, False), given["named"])
        if not man_first:
            pair.reverse()
        p = tuple(pair)
        sooner = rng.randint(*SOONER)
        later = sooner + rng.randint(*LATER)
        before = not chain and _least(rng, (True, False), given["first"])   # the child first
        child = _least(rng, ("m", "f"), given["child"])
        said = not chain and _least(rng, (True, False), given["said"])     # the birth said first
        c = Couple(later if before else sooner, sooner if before else later, child, chain, said)
        # who is older: the older named first as often as second
        first = _least(rng, (True, False), given["older"])
        a, b = (0, 1) if (p[0].age > p[1].age) == first else (1, 0)
        # how old one was then: the man as often as the woman, each event
        # as often (a chain record asks both, one of each of them)
        who = _least(rng, ("m", "f"), given["who"])
        x = next(k for k, y in enumerate(p) if y.gender == who)
        event = rng.choice(EVENTS) if chain else _least(rng, EVENTS, given["event"])
        asked = [Question("older", a, b), Question(f"age_{event}", x)]
        if chain:
            other = EVENTS[1 - EVENTS.index(event)]
            asked += [Question(f"age_{other}", 1 - x), Question("span")]
        else:
            asked += [Question("between"), Question("first")]
        key = (p, c, tuple(asked))
        if key in seen:
            continue
        seen.add(key)
        for name, value in (("man_older", man_older), ("named", man_first), ("child", child),
                            ("older", first), ("who", who)):
            given[name][value] += 1
        if not chain:
            given["first"][before] += 1
            given["said"][said] += 1
            given["event"][event] += 1
        rng.shuffle(asked)
        return Record("couple", p, tuple(asked), couple=c)


def _character(rng: random.Random, i: int, given: dict[str, Counter], seen: set) -> Record:
    """Three people of one axis, truth and sharing in turn: two of one
    trait, by different habits, and one of the other. Who is of a
    trait, who will do what the other does; what one is like, and
    whether another is of a trait."""
    pair = AXES[tuple(AXES)[i % 2]]
    while True:
        two = _least(rng, pair, given["two"])          # the trait two of them have
        traits = [two, two, opposite(two)]
        rng.shuffle(traits)
        habits = rng.sample(range(HABITS), 2)          # the two of one trait: not alike
        names = _named(rng, [rng.choice("mf") for _ in range(3)])
        p = tuple(Person(n, trait=t, habit=habits.pop() if t == two else rng.randrange(HABITS))
                  for n, t in zip(names, traits))
        trait = _least(rng, pair, given["trait"])
        a, b = rng.sample(range(3), 2)
        first = _least(rng, (True, False), given["like"])       # the answer named first
        yes = _least(rng, (True, False), given["is_trait"])
        asked = [Question("trait", what=trait), Question("act", what=opposite(trait)),
                 Question("like", a, what=p[a].trait if first else opposite(p[a].trait)),
                 Question("is_trait", b, what=p[b].trait if yes else opposite(p[b].trait))]
        key = (p, tuple(asked))
        if key in seen:
            continue
        seen.add(key)
        for name, value in (("two", two), ("trait", trait), ("like", first), ("is_trait", yes)):
            given[name][value] += 1
        rng.shuffle(asked)
        return Record("character", p, tuple(asked))


def made() -> list[Record]:
    """RECORDS of each kind; answers spread as evenly as the people let them."""
    out = []
    for kind, draw in (("person", _person), ("speak", _speak), ("place", _place),
                       ("group", _group), ("boss", _boss), ("couple", _couple),
                       ("character", _character)):
        given: dict[str, Counter] = {k: Counter() for k in
                                     (*ENDS, *PAIRS, *WHEN, *WORKED, "talk", "who", "tie", "same",
                                      "where", "wins", "bigger", "earlier", "town", "start",
                                      "existed", "is_above", "same_boss", "man_older",
                                      "named", "first", "child", "said", "who", "event",
                                      "two", "trait", "like", "is_trait")}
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


def since(lang: Language, n: int) -> str:
    """Years one has been somewhere: «12 років»; Polish «od 12 lat» takes
    them in the genitive (`years_since`)."""
    return f"{n} {lang.people.get('years_since', lang.people['years'])[plural(lang.code, n)]}"


def headcount(lang: Language, n: int) -> str:
    """«40 000 людей», «22 osoby», "1 person"."""
    return f"{whole(lang, n)} {lang.people['persons'][plural(lang.code, n)]}"


def group(lang: Language, grp: Group) -> dict:
    return lang.people["groups"][grp.what]


def work(lang: Language, x: Person) -> dict:
    """A work's word for someone of a gender, in its forms."""
    return lang.people["works"][x.work][x.gender]


def tongues(lang: Language, speaks) -> str:
    return listed(lang, [lang.people["languages"][x] for x in speaks])


def names(lang: Language, r: Record, found) -> str:
    return listed(lang, [named(lang, r.people[i].name)["nom"] for i in found])


def managing(lang: Language, r: Record, ks) -> str:
    """Whom someone manages, in the form the verb takes («Мартою й
    Іваном», «a Marta y a Juan»)."""
    form = lang.people["managed"]
    return listed(lang, [named(lang, r.people[k].name)[form] for k in ks])


def opening(lang: Language, r: Record) -> list[str]:
    g = lang.people
    told = []
    if r.kind == "couple":
        c, said = r.couple, g["couple"]
        slots = _slots(lang, r, 0, 1) | said["child"][c.child]
        def span(n: int) -> str:
            # «через рік», "a year after", not «через 1 рік»
            return said["one_year"] if n == 1 and "one_year" in said else years(lang, n)
        met = said["met"].format(x=years(lang, r.people[0].age), y=r.people[1].age, **slots)
        wed = said["wed"].format(n=span(c.wed), **slots)
        born = said["child_wed" if c.chain else "child_met"].format(
            n=span(c.born - c.wed if c.chain else c.born), **slots)
        told = [met, born, wed] if c.child_said else [met, wed, born]
        return [lang.fill(" ".join(capital(s) for s in told))]
    if r.kind == "boss":
        rule = [lang.fill(g["chain"])] if r.rule else []
        told = [g["staff"]] + [g["manage"].format(list=managing(lang, r, managed(r, b)),
                                                  **_slots(lang, r, b)) for b in r.told]
        return rule + [lang.fill(" ".join(told))]
    if r.kind == "place":
        rule = [lang.fill(f"{g['nested']} {lang.relation['rule']}")] if r.rule else []
        return rule + [lang.fill(" ".join(g["ties"][t.shared].format(**_slots(lang, r, t.a, t.b))
                                          for t in r.ties))]
    if r.kind == "group":
        slots = _slots(lang, r, 0)
        for k, grp in enumerate(r.groups):
            # after a group's own sentence the person is said again: by the
            # pronoun, or by the name where the language drops the pronoun
            # («Elena trabaja…», not «Trabaja…» after «La ciudad tiene…»)
            who = slots["ga"].get("he") if k else ""
            who = who or slots["a"]["nom"]
            told.append(capital(group(lang, grp)["member"].format(
                who=who, n=since(lang, grp.stayed)).lstrip()))
            told.append(group(lang, grp)["about"].format(e=years(lang, grp.age),
                                                         count=headcount(lang, grp.size)))
        return [lang.fill(" ".join(told))]
    if r.kind == "character":
        habits = g["character"]["habits"]
        return [lang.fill(" ".join(habits[x.trait][x.habit].format(**_slots(lang, r, k))
                                   for k, x in enumerate(r.people)))]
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
    if r.kind == "character":
        said, slots = g["character"], _slots(lang, r, q.a)
        words = said["traits"]
        if q.kind == "act":
            return lang.fill(said["acts"][q.what].format(**slots))
        if q.kind == "like":
            g1 = r.people[q.a].gender
            return lang.fill(said["like"].format(x=words[q.what][g1], y=words[opposite(q.what)][g1],
                                                 **slots))
        who = gender(r.people) if q.kind == "trait" else r.people[q.a].gender
        return lang.fill(said["who" if q.kind == "trait" else "is"].format(
            trait=words[q.what][who], **slots))
    if r.kind == "couple" and q.kind != "older":
        said = g["couple"]
        slots = _slots(lang, r, q.a) | said["child"][r.couple.child]
        return lang.fill(capital(said[q.kind].format(**slots)))
    if r.kind == "group":
        slots = _slots(lang, r, 0)
        one = group(lang, r.groups[q.a])
        if q.kind in ("existed", "start"):
            return lang.fill(one[q.kind].format(**slots))
        other = group(lang, r.groups[q.b]) if q.b >= 0 else {}
        slots |= {"where": one["where"], "x": one.get("where" if q.kind == "bigger" else "do"),
                  "y": other.get("where" if q.kind == "bigger" else "do")}
        return lang.fill(g[q.kind].format(**slots))
    slots = _slots(lang, r, q.a, q.b)
    if q.kind in ("later", "ago"):
        slots["n"] = years(lang, q.n)
    if q.kind == "does":
        slots["does"] = g["doing"][q.what]
    if q.kind == "who":
        slots["language"] = g["languages"][q.what]
    if q.kind == "same":
        slots["place"] = g["places"][q.what]
    return lang.fill(g[q.kind].format(**slots))


def said(lang: Language, r: Record, q: Question, value) -> str:
    g = lang.people
    if q.kind == "first":                  # «Весілля.», «Народження доньки.»
        told = g["couple"][f"{value}_first"]
        return lang.fill(capital(told.format(**g["couple"]["child"][r.couple.child])))
    if q.kind in ("span", "between"):      # «5 років.»
        return lang.fill(capital(years(lang, value)) + ".")
    if q.kind in ("age_wed", "age_child"):
        return lang.fill(g["age_answer"].format(n=years(lang, value)))
    if q.kind in (*ENDS, "does", "boss", "head"):
        return f"{named(lang, r.people[value].name)['nom']}."
    if q.kind == "manages":
        return lang.fill(capital(managing(lang, r, value)) + ".")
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
    if q.kind == "like":                   # «Чесна.»
        return lang.fill(capital(g["character"]["traits"][value][r.people[q.a].gender]) + ".")
    if q.kind in ("same", "start", "is_above", "same_boss", "is_trait"):
        return lang.answers["unknown" if value is None else "yes" if value else "no"]
    if q.kind in ("bigger", "earlier"):
        return lang.fill(capital(group(lang, r.groups[value])["where" if q.kind == "bigger" else "do"]) + ".")
    if q.kind == "besides":
        return lang.fill(headcount(lang, value) + ".")
    if q.kind == "existed":
        return lang.fill(g["age_answer"].format(n=years(lang, value)))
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
