"""Compose waiting lists by simulating actions, then find one meaningful intervention."""
from dataclasses import dataclass, replace
import random

from nsm.core.contrast.world import Family


@dataclass(frozen=True)
class Event:
    kind: str
    person: int
    count: int = 0


@dataclass(frozen=True)
class Plan:
    seats: int
    strict: bool
    events: tuple[Event, ...]

    def structure(self):
        """Abstract from seats, party sizes, names, wording and policy."""
        order = {}
        return tuple((e.kind, order.setdefault(e.person, len(order)) if e.person >= 0 else -1)
                     for e in self.events)


@dataclass(frozen=True)
class State:
    free: int
    wait: tuple = ()
    booked: tuple = ()
    retired: tuple = ()

    def advance(self, event, strict):
        seats = self.free
        waiting = dict(self.wait)
        booked = dict(self.booked)
        gone = list(self.retired)
        who, n = event.person, event.count
        if event.kind == "release":
            if who != -1 or not 1 <= n <= 3 or not waiting:
                raise ValueError("no waiting group")
            seats += n
        elif event.kind == "apply":
            if who < 0 or who in booked or who in waiting or who in gone or not 2 <= n <= 5:
                raise ValueError("invalid application")
            waiting[who] = n
        elif event.kind in ("withdraw", "reduce"):
            table = booked if who in booked else waiting
            valid = n == 0 if event.kind == "withdraw" else n >= 2
            if who not in table or n >= table[who] or not valid:
                raise ValueError("inconsistent amendment")
            if who in booked:
                seats += table[who] - n
            if n:
                table[who] = n
            else:
                del table[who]
                gone.append(who)
        else:
            raise ValueError("unknown event")
        for p, size in tuple(waiting.items()):
            if size <= seats:
                seats -= size
                booked[p] = waiting.pop(p)
            elif strict:
                break
        return State(seats, tuple(waiting.items()), tuple(booked.items()), tuple(gone))


def play(plan):
    state = State(plan.seats)
    path = [state]
    for e in plan.events:
        state = state.advance(e, plan.strict)
        path.append(state)
    return path


def _choices(state, events):
    active = state.booked + state.wait
    used = len(active) + len(state.retired)
    previous = events[-1].person if events else None
    if used < 5:
        for n in range(2, 6):
            yield Event("apply", used, n)
    if state.wait and all(e.kind != "release" for e in events):
        for n in (1, 2, 3):
            yield Event("release", -1, n)
    if len(active) > 1:
        for p, old in active:
            if p == previous or any(e.person == p and e.kind != "apply" for e in events):
                continue
            yield Event("withdraw", p)
            for n in range(2, old):
                yield Event("reduce", p, n)


def draw(rng):
    strict, seats = rng.choice((True, False)), rng.randint(5, 9)
    state = State(seats)
    events = []
    for _ in range(rng.randint(4, 7)):
        moves = list(_choices(state, events))
        if not moves:
            break
        # Choose the kind first so large parties have no extra chance to shrink.
        kind = rng.choice(sorted({e.kind for e in moves}))
        move = rng.choice([e for e in moves if e.kind == kind])
        events.append(move)
        state = state.advance(move, strict)
    return Plan(seats, strict, tuple(events))


def _edits(plan, axis):
    events = plan.events
    if axis == "policy":
        yield replace(plan, strict=not plan.strict)
    if axis == "order":
        for i, (a, b) in enumerate(zip(events, events[1:])):
            if a.kind == b.kind == "apply":
                yield replace(plan, events=events[:i]+(b, a)+events[i+2:])
    if axis == "decision":
        for i, e in enumerate(events):
            if e.kind == "reduce":
                yield replace(plan, events=events[:i]+(Event("withdraw", e.person),)+events[i+1:])
    if axis == "size":
        for i, e in enumerate(events):
            if e.kind == "apply":
                for n in (e.count-1, e.count+1):
                    if 2 <= n <= 5:
                        yield replace(plan, events=events[:i]+(replace(e, count=n),)+events[i+1:])


def _answers(path):
    final = path[-1]
    result = {("booked", p): p in dict(final.booked) for p, _ in final.booked + final.wait}
    result["free", -1] = final.free
    return result


def matches(plan, axis):
    path = play(plan)
    if not any(s.wait for s in path) or len(path[-1].wait + path[-1].booked) < 2:
        return
    if sum(e.kind == "apply" for e in plan.events) < 3 or len({e.kind for e in plan.events}) < 2:
        return
    left = _answers(path)
    for alt in _edits(plan, axis):
        try:
            other = play(alt)
        except ValueError:
            continue
        right = _answers(other)
        questions = sorted(left.keys() & right.keys())
        changed = [q for q in questions if q[0] == "booked" and left[q] != right[q]]
        stable = [q for q in questions if left[q] == right[q]]
        if not changed or not stable:
            continue
        for query in changed:
            if axis == "size" and any(a != b and a.person == query[1]
                                      for a, b in zip(plan.events, alt.events, strict=True)):
                continue
            yield alt, query, stable


AXES = ("policy", "order", "decision", "size")


def pairs(seed, count):
    """Deduplicate by role bindings and event order before choosing any wording."""
    rng = random.Random(f"bookings/{seed}")
    seen = set()
    for i in range(count):
        axis = AXES[i % len(AXES)]
        for _ in range(20000):
            plan = draw(rng)
            if plan.structure() in seen:
                continue
            candidates = [m for m in matches(plan, axis) if m[0].structure() not in seen]
            if not candidates:
                continue
            other, query, stable = rng.choice(candidates)
            seen.update((plan.structure(), other.structure()))
            if rng.randrange(2):
                plan, other = other, plan
            # Keep order swaps, changes in party size and either version of
            # a withdrawal together, including across seeds and languages.
            types = tuple("amend" if e.kind in ("reduce", "withdraw") else e.kind for e in plan.events)
            key = Family(("booking", *types), {}, ())
            yield key, axis, (plan, other), (query, rng.choice(stable))
            break
        else:
            raise ValueError(f"no unseen pair for {axis} after {i} pairs")
