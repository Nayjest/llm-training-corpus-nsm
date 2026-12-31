"""Fresh, atomic training families. Keep translations, paraphrases and query variants together."""
from dataclasses import dataclass, replace
from functools import cache
import random

from nsm.chat import messages_of, system_lines_for
from nsm.core import mind
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved
from . import equivalent, world
from .read import validate
from .surface import Case, Surface, people
from .world import Family

DOMAINS = ("transfer", "visit", "space", "circuit", "belief", "domino", "logic", "dependency")
SPLITS = ("train", "valid", "probe")
# Bare numbers of squares need the same plural form in all the resources.
STEPS = (*range(5, 21), *range(25, 31), *range(35, 41), *range(45, 51))


def draw(domain, rng):
    if domain == "dependency":
        from . import dependency
        return dependency.draw(rng)
    if domain == "logic":
        from . import deduction
        return deduction.draw(rng)
    if domain == "domino":
        from . import domino
        return domino.draw(rng)
    if domain == "transfer":
        x, y = rng.choices(range(2, 80), k=2)
        if rng.randrange(10) == 0:
            x = y
        z = rng.randint(2, min(x, y))
        return world.transfer(x, y, z, rng.randrange(1, z), rng.randrange(2))
    if domain == "space":
        small, big = sorted(rng.sample(STEPS, 2))
        if small+1 == big:
            return None
        x = rng.randint(55, 190)
        d = rng.choice(STEPS)*rng.choice([-1, 1])
        y = x + rng.choice([-1, 1])*rng.randrange(small+1, big) - d
        if x != y and y > 0:
            return world.space(x, y, big, d, small)
    if domain == "visit":
        x, y = rng.sample(range(8*60, 19*60), 2)
        if abs(x-y) > 85:
            return None
        early, fixed, late, check = rng.sample(range(max(x, y)+5, max(x, y)+105), 4)
        early, fixed, late = sorted((early, fixed, late))
        if early < check < late and early < fixed-1 and fixed+1 < late:
            return world.visit(x, y, early, late, fixed, check)
    if domain == "circuit":
        x, y = rng.sample(range(8*60, 19*60), 2)
        a, b = rng.sample(range(2, 100), 2)
        if x+a != y+b and abs(x-y) <= abs(a-b):
            return world.circuit(x, y, a, b, *rng.sample(range(10, 100), 2))
    if domain == "belief":
        n = rng.choice((4, 5, 6, 7))
        actors = [rng.randrange(3)]
        for _ in range(n-1):
            actors.append((actors[-1]+rng.randint(1, 2)) % 3)
        absences = []
        at = 1
        while at < n:
            if rng.randrange(3):
                end = min(n-1, at+rng.randrange(2))
                who = rng.choice([p for p in range(3) if p not in actors[at:end+1]])
                # Never bring a witness back just to send them out again.
                if end == n-1 and who != 2:
                    break
                if absences and absences[-1][1:] == (at-1, who):
                    at = absences.pop()[0]
                absences.append((at, end, who))
                at = end+1
            else:
                at += 1
        # A person can move the object back to an earlier location. Reserve
        # two unseen destinations for the final intervention.
        *places, x, y = rng.sample(mind.PLACES, min(n+2, len(mind.PLACES)))
        while len(places) < n:
            places.append(rng.choice([p for p in places if p != places[-1]]))
        # Keep the report half. In half the remaining histories both
        # witnesses go out and C moves the object while neither can see.
        mode = rng.randrange(4)
        return world.belief([*places, x, y], actors, n, report=mode >= 2,
                            absences=absences, return_order=mode == 1)
    return None


def families(domain, seed, split="train"):
    if domain not in DOMAINS or split not in SPLITS:
        raise ValueError((domain, split))
    rng = random.Random(f"contrast-v1:{domain}:{seed}")
    seen = set()
    while True:
        for _ in range(5000):
            family = draw(domain, rng)
            if family and family.split == split and family.key not in seen:
                seen.add(family.key)
                yield family
                break
        else:
            raise ValueError(f"{domain}/{split} exhausted after {len(seen)} families")


@dataclass(frozen=True)
class Pair:
    axis: str
    left: Case
    right: Case

    @property
    def changed(self):
        return self.left.turns[0][1] != self.right.turns[0][1]

    def record(self):
        return dict(axis=self.axis, changed=self.changed, left=self.left.record(), right=self.right.record())


QUERY_AXES = {
    ("giver", "recipient"): "role", ("earlier_runner", "later_runner"): "role",
    ("chair", "scribe"): "role",
    ("now", "initial"): "time", ("was_left", "left"): "time", ("was_right", "right"): "time",
    ("first_out", "last_out"): "time", ("begin", "finish"): "time",
    ("now", "imagined"): "hypothesis", ("effect", "without"): "hypothesis",
    ("left", "right"): "side", ("was_left", "was_right"): "side",
    ("fallen", "standing"): "state",
}


@dataclass(frozen=True)
class Batch:
    family: Family
    cases: tuple[Case, ...]
    surface: Surface | None = None

    def pairs(self):
        singles = {(c.member, c.queries[0]): c for c in self.cases if len(c.turns) == 1}
        for a, b, axis in self.family.edges:
            for q in self.family.members[a].answers:
                if (b, q) in singles:
                    left, right = singles[a, q], singles[b, q]
                    if left.story == right.story or left.turns[0][0] != right.turns[0][0]:
                        raise ValueError(f"unmatched intervention: {axis}")
                    yield Pair(axis, left, right)
        for (m, q), case in singles.items():
            for other in self.family.members[m].answers:
                if q.kind == other.kind and q.args < other.args:
                    diff = [i for i, (x, y) in enumerate(zip(q.args, other.args)) if x != y]
                    if len(diff) == 1:
                        axis = {("present", 1): "time", ("deduce", 1): "predicate",
                                ("shift", 1): "shift", ("row_rank", 1): "line"}.get(
                            (q.kind, diff[0]), "subject")
                        yield Pair(axis, case, singles[m, other])
                if q.args == other.args:
                    axis = QUERY_AXES.get((q.kind, other.kind))
                    if axis:
                        yield Pair(axis, case, singles[m, other])
                if (q.kind == "where" and other.kind == "look" or
                        q.kind == "look" and other.kind == "thinks" and q.args == other.args[1:]):
                    yield Pair("perspective", case, singles[m, other])

    def controls(self):
        """One matched paraphrase and one mention-only reversal per eligible family."""
        surface = self.surface
        if surface is None:
            return
        first = self.cases[0]
        code = first.code
        if first.domain == "dependency":
            from . import dependency
            yield from dependency.controls(self)
            return
        for case in self.cases:
            if len(case.turns) != 1:
                continue
            for attempt in range(12):
                alt = Surface(code, (self.family.id, "reword", attempt), cast=surface.cast)
                alt.thing = surface.thing
                q = alt.question(case.queries[0])
                if q != case.turns[0][0]:
                    right = replace(case, turns=((q, case.turns[0][1]),))
                    validate(code, right.messages)
                    yield Pair("wording", case, right)
                    break
            else:
                continue
            break
        if first.domain != "domino":
            trace = self.family.members[first.member]
            if first.domain == "logic":
                from . import deduction
                story = deduction.story(surface, trace, reverse=True)
            else:
                alt = Surface(code, surface.seed, cast=surface.cast, order=surface.order[::-1])
                story = alt.story(trace)
            right = replace(first, story=story)
            validate(code, right.messages)
            yield Pair("mention", first, right)


@cache
def eligible(code):
    return [i for i, p in enumerate(people(code)[:50])
            if not any(reserved(code).named(value) for value in p.values())]


def render(code, family, surface_seed=0, *, form="base", reading=None):
    """Retry only the surface. Keep semantic draws aligned in every language."""
    if form != "base":
        from . import dependency
        if family.key[0] != "dependency" or form not in dependency.schedule(family.split):
            raise ValueError(f"{family.split}: unsupported contrast form {form}")
    for attempt in range(32):
        seed = (surface_seed, family.id, attempt)
        cast = random.Random(repr(seed)).sample(eligible(code), 3)
        surface = Surface(code, seed, cast=cast, form=form, reading=reading)
        cases = tuple(surface.cases(family))
        # One pass over all distinct strings suffices, including first-turn answers.
        text = "\n".join(dict.fromkeys(s for c in cases for s in (c.story, *c.turns[0])))
        if reserved(code).shows(Item("instruction", text=text)):
            continue
        for c in cases:
            messages = messages_of(c.text, system_lines_for(code))
            if messages != c.messages:
                raise ValueError(f"lossy chat: {c.text}")
            validate(code, messages)
        return Batch(family, cases, surface)
    raise ValueError(f"{code}: release probe in every rendering of {family.key}")


def stream(code, domain, seed, split="train", *, forms=None, wording=equivalent.VERSION):
    if forms is None:
        from . import dependency
        forms = dependency.schedule(split) if domain == "dependency" else ("base",)
    if not forms:
        forms = ("base",)
    for i, family in enumerate(families(domain, seed, split)):
        # Keep the original questions and previous-round games for held-out scores.
        reading = equivalent.reading(domain, i, wording) if split == "train" else None
        yield render(code, family, seed, form=forms[i % len(forms)], reading=reading)
