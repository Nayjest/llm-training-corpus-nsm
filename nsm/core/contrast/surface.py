"""Choice of cast, mention order, paraphrases and chat turns, independent of the intervention."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
import random

from nsm.chat import corpus_of
from nsm.core import mind, predict, yamlio
from nsm.core.dialogue.words import CODES
from nsm.core.realize import LANGS, Language, listed
from . import equivalent, topics
from .world import Family, Frame


@cache
def words(code):
    if code not in CODES:
        raise ValueError(code)
    data, = yamlio.loads((LANGS/code/"contrast.yaml").read_text("utf-8"))
    return data


@cache
def people(code):
    return (*Language.load(code).names, *words(code).get("extra", ()))


def noun(lang, obj, n):
    form = lang.count_form({"one": 1, "few": 2}.get(lang.plural(n), 5))
    return lang.objects[obj][form or "nom"]


def subjects(key):
    """Roles governing verb agreement, independent of mention order."""
    return {"leave_pair": ("a", "b"), "previous_move": ("b",)}.get(key, ("a",))


@dataclass(frozen=True)
class Case:
    code: str
    family: str
    split: str
    domain: str
    member: str
    story: str
    key: tuple
    story_ids: frozenset[str]
    queries: tuple[Frame, ...]
    turns: tuple[tuple[str, str], ...]

    @property
    def messages(self):
        return [dict(role=role, content=(self.story + "\n" if not i and not j else "") + s)
                for i, pair in enumerate(self.turns)
                for j, (role, s) in enumerate(zip(("user", "assistant"), pair))]

    @property
    def text(self):
        return corpus_of(self.messages)

    @property
    def topics(self):
        return topics.classify(self.story_ids.union(topics.ASK[q.kind] for q in self.queries))

    def record(self):
        concepts, layer = self.topics
        return dict(code=self.code, family=self.family, split=self.split, domain=self.domain,
                    concepts=concepts, layer=layer,
                    key=self.key, member=self.member, queries=[q.kind for q in self.queries],
                    arguments=[q.args for q in self.queries], messages=self.messages)


class Surface:
    def __init__(self, code, seed, *, cast=None, obj=None, order=None, form="base", reading=None):
        self.code = code
        self.form = form
        self.reading = reading
        self.lang = Language.load(code)
        self.seed = seed
        self.cast = cast or self.rng("cast").sample(range(50), 3)
        self.obj = obj or self.rng("goods").choice(GOODS)
        self.thing = self.rng("thing").choice(mind.THINGS)
        self.order = order or self.rng("order").sample("ABC", 3)
        self.pair = [p for p in self.order if p != "C"]
        self.buttons = dict(zip("AB", self.rng("keys").sample(range(1, 10), 2)))

    def rng(self, axis):
        return random.Random(f"contrast:{self.seed}:{axis}")

    def person(self, p):
        return people(self.code)[self.cast["ABC".index(p)]]

    def say(self, key, a=None, b=None, **slots):
        templates = words(self.code)
        for role, p in (("a", a), ("b", b)):
            if p:
                who = self.person(p)
                slots.update({role: who["name"], role+"g": who["gen"], role+"d": who["dat"]})
        if key not in templates:
            roles = {"a": a, "b": b}
            key += "_f" if all(self.person(roles[s])["gender"] == "f" for s in subjects(key)) else "_m"
        template = self.rng(("phrase", key.removesuffix("_m").removesuffix("_f"))).choice(templates[key])
        return self.lang.fill(template.format(**slots, thing=self.lang.mind["things"][self.thing]))

    def story(self, trace):
        a, b = self.pair
        first = trace.facts[0]
        if first.kind == "round":
            from . import dependency
            return dependency.story(self, trace, variant=self.form)
        if first.kind == "rules":
            from . import deduction
            return deduction.story(self, trace)
        if first.kind == "domino":
            record = replace(first.args[0], person=self.cast[0])
            return "\n".join(predict.opening(self.lang, record))
        if first.kind in ("stock", "row"):
            x, y = first.args[::1 if a == "A" else -1]
            lines = [self.say(first.kind, a, b, x=x, y=y, unit=noun(self.lang, self.obj, x))]
            for e in trace.events:
                if e.kind == "jump":
                    p, d = e.args
                    lines.append(self.say("east" if d > 0 else "west", p, z=abs(d)))
                else:
                    p, q, n = e.args
                    lines.append(self.say(e.kind, p, q, z=n))
            return " ".join(lines)
        if first.kind == "visit":
            visits = {who: (start, duration) for who, start, duration in (s.args for s in trace.facts)}
            s, x = visits[a]
            t, y = visits[b]
            # Give the two arrival times together in half the families.
            # The duration sentence has its own mention order, fixed
            # across the short and long versions of the same visit.
            if self.rng("group arrivals").randrange(2):
                first_line = self.say("arrivals", a, b, s=s, t=t)
                if self.rng("duration order").randrange(2):
                    a, b, x, y = b, a, y, x
                return first_line + " " + self.say("stays", a, b, x=x, y=y)
            return self.say("visit", a, b, s=s, t=t, x=x, y=y)
        if first.kind == "wiring":
            lamps = dict(zip("AB", (first.args[:2], first.args[2:])))
            l, r = self.rng("rules").sample("AB", 2)
            line = self.say("wiring", i=self.buttons[l], j=self.buttons[r],
                            u=lamps[l][0], v=lamps[r][0], x=lamps[l][1], y=lamps[r][1])
            s, t = trace.facts[1].args[::1 if a == "A" else -1]
            return line + " " + self.say("press", a, b, i=self.buttons[a], j=self.buttons[b], s=s, t=t)
        g = self.lang.mind
        x, y, z = (self.person(p)["name"] for p in self.order)
        lines = [g["rule"], g["together"].format(list=f"{x}, {y} {g['and']} {z}")]
        rec = mind.Record("moved", tuple(self.cast), self.thing, ())
        events = trace.events

        def joint_exit(i):
            return i+1 < len(events) and events[i].kind == events[i+1].kind == "leave"

        i = 0
        while i < len(events):
            person = events[i].args[0]
            # Departures change only presence. With no intervening evidence
            # we can name both people together, even after a solo action.
            if joint_exit(i):
                other = events[i+1].args[0]
                lines.append(self.say("leave_pair", person, other))
                i += 2
                continue
            name = self.person(person)["name"]
            actions = []
            while i < len(events) and events[i].args[0] == person and not joint_exit(i):
                e = events[i]
                _, place, to = e.args
                sentence = mind.event(self.lang, rec, mind.Event(e.kind, "ABC".index(person), to, place))
                tail = sentence.removeprefix(name + " ").removesuffix(".")
                # Some languages express a move as "took it out and put it in".
                actions.extend(tail.split(f" {g['and']} ") if e.kind == "move" else [tail])
                i += 1
            lines.append(f"{name} {listed(actions, g['and'])}.")
        return self.lang.fill(" ".join(lines))

    def question(self, q):
        if self.reading == "not" and q.kind in equivalent.OPPOSITE:
            return self.say("not_" + equivalent.OPPOSITE[q.kind])
        if q.kind == "deduce":
            from . import deduction
            return deduction.question(self, *q.args)
        if q.kind == "falls":
            return self.say(q.kind, letter=q.args[0])
        if q.kind in ("cause", "light"):
            return self.say(q.kind, u=q.args[0])
        if q.kind == "present":
            return self.say(q.kind, q.args[0], t=q.args[1])
        return self.say(q.kind, *q.args)

    def answer(self, q, value):
        if value is None:
            return self.lang.answers["unknown"]
        if isinstance(value, bool):
            return self.lang.answers["yes" if value else "no"]
        if q.kind != "last" and value in ("A", "B", "C"):
            return self.person(value)["name"] + "."
        if value in mind.PLACES:
            return mind.said(self.lang, mind.Record("moved", (), "", ()), value)
        return str(value) + "."

    def cases(self, family: Family):
        # A query has one wording across an edge, including when its answer changes.
        questions = {}
        for member, trace in family.members.items():
            story = self.story(trace)
            ordered = list(trace.answers)
            self.rng(("order", member)).shuffle(ordered)
            turns = []
            for q in ordered:
                if q not in questions:
                    questions[q] = self.question(q)
                turns.append((questions[q], self.answer(q, trace.answers[q])))
            ids = frozenset(topics.story_ids(family.key[0], trace, self, variant=self.form))
            args = (self.code, family.id, family.split, family.key[0], member, story, family.key, ids)
            for q, turn in zip(ordered, turns):
                yield Case(*args, (q,), (turn,))
            count = self.rng(("depth", member)).randint(2, len(ordered))
            yield Case(*args, tuple(ordered[:count]), tuple(turns[:count]))


GOODS = ("apple", "pear", "plum", "pencil", "book", "cup", "egg", "carrot", "candy")
