"""State transitions. Each turn stores the role of the question, not its wording."""
from dataclasses import dataclass, field
import random

from nsm.core.realize import Language
from .split import held, transfer_key
from .words import CODES, labels, name_slots, surface, upper, words

# All counts that modify a noun take the same form in the six resources.
COUNTS = (*range(5, 21), *range(25, 31), *range(35, 41), *range(45, 51))


@dataclass
class Thread:
    code: str
    op: str
    rng: random.Random
    novel: bool
    scene: tuple = ()
    facts: str = ""
    turns: list = field(default_factory=list)
    focus: int = -1
    dest: str = ""

    def say(self, key, **values):
        return surface(self.code, key, self.rng, **values)

    def ask(self, key, answer, focus=False, **values):
        if focus:
            self.focus = len(self.turns)
        prompt = surface(self.code, key, self.rng, self.novel and focus, **values)
        if not self.turns:
            lines = [self.facts, prompt]
            # Keep elliptical questions after their antecedents. For holdings,
            # only front questions which explicitly name the counted object.
            standalone = (key.startswith(("duration", "stops", "first", "visit", "ends"))
                          or key in ("now", "then", "richer", "total") and values["goods"] in prompt)
            if self.rng.randrange(4) == 0 and standalone:
                lines.reverse()
            prompt = "\n".join(lines)
        self.turns.append((prompt, answer))

    def recall(self):
        which = self.rng.randrange(2)
        self.ask(f"recall{which + 1}", self.turns[which][1], True)


def transfer(t, mirror):
    rng, op = t.rng, t.op
    # About two thirds of switches are transfers. Match the frequencies
    # of answerable and ambiguous pronouns following a total.
    ambiguous = op == "clarify" and rng.random() < .36
    pronoun = ambiguous or op == "switch" and rng.random() < .54
    same = ambiguous or (not pronoun and op != "what_if" and rng.randrange(2))
    names = Language.load(t.code).names
    a = rng.choice(names)
    b = rng.choice([n for n in names if (a["gender"] == n["gender"]) == same
                    and n["name"] != a["name"]])
    if ambiguous:
        # Draw on both sides so that only the competitor changes.
        alternate = rng.choice([n for n in names if n["gender"] != a["gender"]])
        if mirror:
            b = alternate
    x, y = rng.choices(COUNTS, k=2)
    z = rng.randint(2, min(x, y) - 1)
    if abs(x - y) == 2 * z:
        return
    giver = rng.randrange(2)
    if mirror and not ambiguous:
        giver = 1-giver
        x, y = y, x
    target = rng.randrange(2)
    t.scene = transfer_key(x, y, z)
    if held(t.scene) != t.novel:
        return
    cast = a, b
    goods = rng.choice(words(t.code)["goods"])

    def slots(i):
        return dict(**name_slots(a, b, giver, cast[i]), goods=goods, z=z, x=x, y=y)

    def count(i, amount):
        return str((x, y)[i] + (-amount if i == giver else amount)) + "."

    gender = cast[giver]["gender"]
    t.facts = t.say("stock", **slots(target)) + " " + t.say("give_" + gender, **slots(target))
    if pronoun:
        if rng.randrange(2):
            t.ask("moved", f"{z}.", **slots(target))
        t.ask("total", f"{x + y}.", **slots(target))
        if ambiguous and not mirror:
            t.ask("other_" + a["gender"], t.say("which", **slots(target)), True)
            t.ask("resolve" if rng.randrange(4) else "now", count(target, z), **slots(target))
        else:
            index = 0 if ambiguous else target
            t.ask("other_" + cast[index]["gender"], count(index, z), True)
        return
    richer = max(range(2), key=lambda i: (x, y)[i] + (-z if i == giver else z))
    extra = dict(total=x + y, moved=z, donor=cast[giver]["name"],
                 recipient=cast[1 - giver]["name"], richer=cast[richer]["name"])
    for key in rng.sample(list(extra), rng.randint(2 if op == "recall" else 0, 4 if op == "recall" else 2)):
        t.ask(key, f"{extra[key]}.", **slots(target))
    previous = op in ("time", "what_if", "recall") and rng.randrange(2)
    if previous:
        t.ask("now", count(1-target, z), **slots(1-target))
    before = op != "what_if" and rng.randrange(2)
    amount = 0 if before else z
    if op in ("switch", "correct") and x == y and before:
        return
    key = "then" if before else "now"
    if previous and not before and rng.randrange(2):
        key = rng.choice(["other", "fix"] if same else ["other", "other_" + cast[target]["gender"], "fix"])
    t.ask(key, count(target, amount), **slots(target))
    if op == "recall":
        t.recall()
    elif op == "clarify":
        t.ask("vague", t.say("clarify"), True)
        if rng.randrange(2) and (not before or x != y):
            t.ask("resolve", count(1-target, amount), **slots(1-target))
        else:
            key = rng.choice(["after", "now"] if before else ["before", "then"])
            t.ask(key, count(target, z-amount), **slots(target))
    elif op == "time":
        t.ask("after" if before else "before", count(target, z-amount), True)
    elif op == "what_if":
        change = rng.choice(["zero_" + gender, "instead", "flip"])
        n = None
        if change == "instead":
            # The substituted amount must not recreate a problem on the other side.
            choices = [i for i in range(2, min(x, y)+1)
                       if i != z and held(transfer_key(x, y, i)) == t.novel]
            if choices:
                n = rng.choice(choices)
            else:
                change = "flip"
        delta = n if change == "instead" else -z if change == "flip" else 0
        t.ask(change, count(target, delta), True, **slots(target), n=n)
    else:
        if op == "correct" and rng.randrange(3) == 0:
            t.ask("vague", t.say("clarify"))
        other = 1-target
        key = "fix" if op == "correct" else "other"
        if op == "switch" and not same and rng.randrange(2):
            key = "other_" + cast[other]["gender"]
        t.ask(key, count(other, amount), True, **slots(other))


def trains(t, mirror):
    rng = t.rng
    times = rng.sample([n for n in range(45, 181) if n % 10 >= 5 or not n % 10], 2)
    stops = rng.sample(range(5, 14), 2)
    t.scene = ("trains", *sorted(zip(times, stops)))
    if mirror:
        times.reverse()
        stops.reverse()
    t.facts = t.say("trains", x=times[0], y=times[1], u=stops[0], v=stops[1])
    i = rng.randrange(2)
    key, values = rng.choice([("duration", times), ("stops", stops)])
    if rng.randrange(2):
        j = rng.randrange(2)
        t.ask(("stops" if key == "duration" else "duration") + str(j+1),
              f"{(stops if key == 'duration' else times)[j]}.")
    t.ask(key + str(i+1), f"{values[i]}.")
    t.ask(("train" if t.op == "switch" else "repair") + str(2-i), f"{values[1-i]}.", True)


def phrase(items):
    return upper(", ".join(map(str, items))) + "."


def route(t, mirror):
    rng = t.rng
    vocab = words(t.code)["places"]
    ids = rng.sample(range(len(vocab)), rng.randint(6, 10))
    t.scene = ("route", *sorted(ids))
    if mirror:
        ids = ids[1:] + ids[:1]
    t.facts = t.say("route", items=", ".join(vocab[i] for i in ids))
    depth = rng.randint(2, 4) if t.op == "more" else rng.randrange(3)
    at = 0
    for j in range(depth):
        n = rng.randint(1, min(3, len(ids)-at-depth+j+1))
        t.ask(("visit" if not j else "next") + str(n), phrase(vocab[i] for i in ids[at:at+n]),
              t.op == "more" and j == depth-1)
        at += n
    if t.op == "more":
        return
    first, last = ids[0], ids[-1]

    def endpoints(code):
        w = words(code)
        return w["endpoints"][0].format(start=w["places"][first], end=w["places"][last])

    t.ask("ends", endpoints(t.code))
    if t.op == "reverse" or rng.randrange(2):
        first, last = last, first
        t.ask("return", endpoints(t.code), t.op == "reverse")
    if t.op == "translate":
        t.dest = rng.choice([c for c in CODES if c != t.code])
        t.ask("translate", endpoints(t.dest), True, **labels(t.code, t.dest))


def listing(t, mirror):
    rng, op = t.rng, t.op
    vocab = words(t.code)["words"]
    # Pick a related group sometimes, otherwise mix several domains.
    start = rng.randrange(5)*8
    domain = range(start, start+8) if rng.random() < .4 else range(len(vocab))
    ids = rng.sample(domain, rng.randint(6, min(len(domain), 12)))
    t.scene = ("words", *sorted(ids))
    if mirror:
        ids = ids[1:] + ids[:1]
    t.facts = t.say("list", items=", ".join(vocab[i] for i in ids))
    depth = rng.randint(3 if op == "recall" else 2 if op == "more" else 1, 4)
    at = 0
    for j in range(depth):
        need = depth-j-1
        low = 2 if not need and op == "reverse" else 1
        room = len(ids) - at - need - int(need > 0 and op == "reverse")
        n = rng.randint(low, min(room, 3 if j else 4))
        part = ids[at:at+n]
        t.ask(("more" if j else "first") + str(n), phrase(vocab[i] for i in part),
              op == "more" and not need)
        at += n
    if op == "reverse":
        t.ask("reverse", phrase(vocab[i] for i in reversed(part)), True)
    elif op == "translate":
        if rng.randrange(4) == 0 and len(part) >= 2:
            part.reverse()
            t.ask("reverse", phrase(vocab[i] for i in part))
        t.dest = rng.choice([c for c in CODES if c != t.code])
        t.ask("translate", phrase(words(t.dest)["words"][i] for i in part), True, **labels(t.code, t.dest))
    elif op == "recall":
        t.recall()


def sequence(t, mirror):
    rng = t.rng
    mode = rng.choices(["series", "cycle", "week"], [57, 40, 3])[0]
    if mode == "series":
        x, step = rng.randrange(1, 301), rng.randrange(1, 16)
        given = [x + i*step for i in range(rng.randint(3, 5))]
        t.scene = ("series", *given)
        if rng.randrange(2) ^ mirror:
            given.reverse()
            step *= -1
        t.facts = t.say(mode, items=", ".join(map(str, given)))
        items = [given[-1] + step*i for i in range(1, 16)]
    elif mode == "cycle":
        ids = rng.sample(range(40), rng.randint(4, 8))
        t.scene = ("words", *sorted(ids))
        if mirror:
            ids = ids[1:] + ids[:1]
        pattern = [words(t.code)["words"][i] for i in ids]
        t.facts = t.say(mode, items=", ".join(pattern))
        items = pattern * 4
    else:
        days = words(t.code)["days"]
        i = rng.randrange(7)
        t.scene = (mode, i)
        t.facts = t.say(mode, day=days[i])
        items = (days * 4)[i+1:]
    depth = rng.randint(2, 5)
    for j in range(depth):
        n = 1 if mode == "week" and j == 0 else rng.randint(1, 3)
        key = "step" + str(n) if j else "tomorrow" if mode == "week" else "take" + str(n)
        t.ask(key, phrase(items[:n]), j == depth-1)
        items = items[n:]
