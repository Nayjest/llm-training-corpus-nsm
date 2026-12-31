"""Language-free transitions. A trace can also be consumed without the chat renderer."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import hashlib
from pathlib import Path

from nsm.core import grid, mind, yamlio
from nsm.core.dialogue.split import held, transfer_key
from nsm.core.plan import World
from nsm.core.story import Library


@cache
def library():
    return Library.load()


@dataclass(frozen=True)
class Frame:
    kind: str
    args: tuple = ()


def f(kind, *args):
    return Frame(kind, args)


@dataclass(frozen=True)
class Trace:
    facts: tuple[Frame, ...]
    events: tuple[Frame, ...]
    states: tuple  # initial, then after each event
    answers: dict[Frame, object]


@dataclass(frozen=True)
class Family:
    key: tuple
    members: dict[str, Trace]
    edges: tuple[tuple[str, str, str], ...]  # left, right, changed factor

    @classmethod
    def from_record(cls, row):
        """Recover split ownership after JSON has converted nested tuples to lists."""
        def freeze(x):
            return tuple(map(freeze, x)) if isinstance(x, (list, tuple)) else x
        group = cls(freeze(row["key"]), {}, ())
        if (group.id, group.split, group.key[0]) != (row["family"], row["split"], row["domain"]):
            raise ValueError("invalid family identity")
        return group

    @property
    def id(self):
        return hashlib.sha256(repr(self.key).encode()).hexdigest()[:24]

    @property
    def split(self):
        if self.key[0].startswith("bind-"):
            from . import binding
            return binding.split(*self.key)
        if self.key[0].startswith("panel-"):
            from . import panels
            return panels.split(*self.key)
        # Share the existing dialogue holdout, even for cancelled gifts.
        if self.key[0] == "transfer":
            test = held(self.key)
        else:
            test = int(self.id[:4], 16) < 12288
        if not test:
            return "train"
        return "valid" if int(self.id[-2:], 16) % 2 else "probe"


def interventions(rows):
    settings = {r["id"]: r["factors"] for r in rows}
    if len(settings) != len(rows):
        raise ValueError("duplicate member")
    edges = []
    for r in rows:
        if parent := r.get("parent"):
            before, after = settings[parent], r["factors"]
            if before.keys() != after.keys():
                raise ValueError(r)
            axis, = [k for k in before if before[k] != after[k]]
            edges.append((parent, r["id"], axis))
    return settings, tuple(edges)


@cache
def gifts():
    return interventions(yamlio.loads(Path(__file__).with_name("transfer.yaml").read_text("utf-8")))


def transfer(x, y, z, back, giver=0):
    """The reversal, non-event and refund have the same initial conditions."""
    if not 0 < back < z <= min(x, y):
        raise ValueError("impossible transfer or refund")
    facts = (f("stock", x, y),)

    def simulate(direction, mode, refund=False):
        a, b = ("B", "A") if direction else ("A", "B")
        world = World()
        world.put("X", "A", x)
        world.put("X", "B", y)
        events = [f(mode, a, b, z)]
        if refund:
            events.append(f("refund", b, a, back))
        states = [world.amounts.copy()]
        for e in events:
            src, dst, n = e.args
            if e.kind in ("give", "fulfilled", "refund"):
                action = library().actions["give_more_n" if world.count("X", dst) else "give_n"]
                roles = dict(agent=src, recipient=dst, patient="X")
                if not world.can(action, roles, n):
                    raise ValueError(e)
                world.apply(action, roles, n)
            states.append(world.amounts.copy())
        answers = {f("now", p): world.count("X", p) for p in "AB"}
        answers[f("total")] = sum(world.amounts.values())
        answers.update({f("initial", p): states[0]["X", p] for p in "AB"})
        if mode in ("fulfilled", "plan"):
            answers[f("acted")] = states[0] != states[-1]
        if mode == "imagine":
            hypothetical = simulate(direction, "give")
            for p in "AB":
                answers[f("imagined", p)] = hypothetical.answers[f("now", p)]
        return Trace(facts, tuple(events), tuple(states), answers)

    settings, edges = gifts()
    members = {}
    for name, cfg in settings.items():
        mode = {(True, False, True): "give", (True, True, True): "fulfilled",
                (True, True, False): "plan", (False, False, True): "imagine"}[
                    cfg["reality"], cfg["intention"], cfg["execution"]]
        members[name] = simulate(giver ^ cfg["direction"], mode, cfg["return"])
    return Family(transfer_key(x, y, z), members, edges)


def space(x, y, step, other, short=1):
    """The same length of jump crosses the other player in just one direction."""
    if not 0 < short < abs(x-y-other) < step or x == y or not other:
        raise ValueError("degenerate jump")
    points = (grid.Point("A", x, 0), grid.Point("B", y, 0))

    def jump(dx):
        states = [points]
        for i, d in ((1, other), (0, dx)):
            a, b = states[-1]
            changed = grid.Point("AB"[i], states[-1][i].x + d, 0)
            states.append((changed, b) if i == 0 else (a, changed))
        answers = {}
        for direction in ("left", "right"):
            q = grid.Question(direction, "A", "B")
            answers[f(direction)] = grid.answer(states[-1], q)
            answers[f("was_"+direction)] = grid.answer(points, q)
        for p in states[-1]:
            answers[f("position", p.name)] = p.x
        return Trace((f("row", x, y),), (f("jump", "B", other), f("jump", "A", dx)),
                     tuple(states), answers)
    return Family(("space", *sorted((x, y)), other),
                  {"west": jump(-step), "east": jump(step), "near_west": jump(-short),
                   "near_east": jump(short)},
                  (("west", "east", "motion"), ("near_west", "near_east", "motion"),
                   ("west", "near_west", "distance"), ("east", "near_east", "distance")))


def time(n):
    return f"{n//60:02}:{n%60:02}"


def visit(x, y, early, late, fixed, check):
    """Move one departure across the other and a query time."""
    if not max(x, y) < early < fixed-1 < fixed+1 < late or not early < check < late or fixed == check or x == y:
        raise ValueError("degenerate visits")
    # Ask on both sides of the fixed departure. A matched pair on its own
    # balances the moving visitor but can skew coverage of the other one.
    checks = (check, (fixed + (early if check > fixed else late)) // 2)

    def stay(end):
        times = sorted([(x, "enter", "A"), (y, "enter", "B"),
                        (end, "exit", "A"), (fixed, "exit", "B")])
        states = [frozenset()]
        for _, act, who in times:
            states.append(states[-1] ^ {who})
        answers = {}
        for at in checks:
            there = states[sum(t < at for t, _, _ in times)]
            answers.update({f("present", p, time(at)): p in there for p in "AB"})
        answers.update({f("first_in"): times[0][2], f("first_out"): times[2][2],
                        f("last_out"): times[3][2]})
        for t, act, p in times:
            if act == "exit":
                answers[f("departure", p)] = time(t)
        return Trace((f("visit", "A", time(x), end-x), f("visit", "B", time(y), fixed-y)),
                     tuple(f(act, p, time(t)) for t, act, p in times), tuple(states), answers)
    # Even two different alternative durations or observation times stay together.
    return Family(("visit", *sorted((x, y))),
                  {"short": stay(early), "long": stay(late)}, (("short", "long", "duration"),))


def circuit(x, y, delay, wait, lamp, second):
    """One switch per lamp. Rewire the pair without changing either press."""
    if x == y or x + delay == y + wait or lamp == second or min(wait, delay) <= 0:
        raise ValueError("ambiguous circuit")

    def wired(a, b):
        rules = {"A": (a, delay), "B": (b, wait)}
        presses = sorted(((x, "A"), (y, "B")))
        states = [{}]
        for t, p in presses:
            target, delta = rules[p]
            states.append({**states[-1], target: (t + delta, p)})
        lit = states[-1]
        answers = {f("earliest"): min(lit, key=lit.get), f("first_press"): presses[0][1]}
        for n in lit:
            answers[f("cause", n)] = lit[n][1]
            answers[f("light", n)] = time(lit[n][0])
        for p in "AB":
            answers[f("effect", p)] = rules[p][0]
            answers[f("without", p)] = next(n for n, (_, who) in lit.items() if who != p)
        return Trace((f("wiring", a, delay, b, wait), f("press", time(x), time(y))),
                     tuple(f("push", p, time(t)) for t, p in presses), tuple(states), answers)
    return Family(("circuit", *sorted(((x, delay), (y, wait)))),
                  {"direct": wired(lamp, second), "cross": wired(second, lamp)},
                  (("direct", "cross", "wiring"),))


def belief(places, actors, gap, report=False, absences=(), *, return_order=False):
    """One observer misses the last move. Only C acts during the final absence."""
    if (not 1 <= gap < len(places)-1 or len(set(places[-2:])) != 2
            or set(places[:-2]).intersection(places[-2:])
            or any(a == b for a, b in zip(places, places[1:]))):
        raise ValueError("ambiguous move")
    prefix = [mind.Event("put" if i == 0 else "move", p, what=places[i])
              for i, p in enumerate(actors)]
    if len(prefix) != len(places)-2 or any(e.who != 2 for e in prefix[gap:]):
        raise ValueError("an absent person cannot move an object")
    if return_order and (report or gap < 2 or gap != len(prefix)):
        raise ValueError("staggered returns need two prior locations and no report or extra moves")

    history = []
    for i, event in enumerate(prefix[:gap]):
        for start, end, who in absences:
            if i == start:
                history.append(mind.Event("leave", who))
        history.append(event)
        for start, end, who in absences:
            if i == end:
                history.append(mind.Event("back", who))

    def away(person, last, told=None):
        if return_order:
            # C puts it back one step while both are out. This detour is
            # derived from the same history, so it shares its split.
            absent = (mind.Event("leave", 0), mind.Event("leave", 1),
                      mind.Event("move", 2, what=places[gap-2]), mind.Event("back", 1-person))
        else:
            absent = (mind.Event("leave", person), *prefix[gap:])
        events = (*history, *absent, mind.Event("move", 2, what=last), mind.Event("back", person))
        if told:
            events += (mind.Event("leave", 2), mind.Event("tell", 1-person, person, told))
        rec = mind.Record("moved", (0, 1, 2), "", events)
        states = tuple(mind.minds(mind.Record("moved", rec.people, "", events[:i]))
                       for i in range(len(events)+1))
        if None in states:
            raise ValueError("impossible witness history")
        actual, believes, nested = states[-1]
        answers = {f("where"): actual}
        for i, p in enumerate("AB"):
            answers[f("look", p)] = believes[i]
            if not told or person == i:
                answers[f("knows", p)] = believes[i] == actual
            observer = 1-i if absences else 2
            answers[f("thinks", "ABC"[observer], p)] = nested[observer, i]
        return Trace((f("together"),), tuple(f(e.kind, "ABC"[e.who], e.what, e.to) for e in events),
                     states, answers)
    # A and B exchange roles under the intervention. A relabelled cast must
    # not give the same visible history a second key.
    def roles(mirror):
        return tuple((e.kind, 1-e.who if mirror and e.who < 2 else e.who)
                     for e in history + prefix[gap:])
    key = ("belief", *places[:-2], min(roles(False), roles(True)))
    if report:
        return Family(key, {a+b: away(0, places[i], places[j])
                            for a, i in zip("xy", (-1, -2)) for b, j in zip("xy", (-1, -2))},
                      (("xx", "xy", "report"), ("yx", "yy", "report"),
                       ("xx", "yx", "destination"), ("xy", "yy", "destination")))
    axis = "return_order" if return_order else "witness"
    return Family(key,
                  {"away": away(0, places[-2]), "other": away(1, places[-2]),
                   "moved": away(0, places[-1]), "changed": away(1, places[-1])},
                  (("away", "other", axis), ("moved", "changed", axis),
                   ("away", "moved", "destination"), ("other", "changed", "destination")))
