"""Induce a fixed first/last rule from a previous round and apply it to a new pair.

The same source owns both verdicts, both orders of the old moves, all
current players and all surface forms. No release split or book is needed.
"""

from dataclasses import replace
from itertools import product

from nsm.core import relation
from nsm.core.dialogue.words import spelling
from nsm.core.realize import Language
from .surface import Surface, words
from .world import Family, Trace, f, time

PLAYS = ("play_card", "play_coin", "play_bell")
ASKS = ("first_wins", "starter", "winner")
VERDICTS = ("beat", "lost")


def draw(rng):
    x, y = rng.sample(range(8*60, 18*60), 2)
    return contest(x, y, rng.choice(VERDICTS))


def contest(x, y, verdict):
    if not 0 <= x < 1440 or not 0 <= y < 1440 or x == y or verdict not in VERDICTS:
        raise ValueError("two different moves and a known outcome required")

    def branch(law, role, condition):
        s, t = (y, x) if law else (x, y)
        # Compare the time of the winning move with that of the losing one.
        won, lost = (s, t) if verdict == "beat" else (t, s)
        first_wins = won < lost
        a, b = (1, 0) if role else (0, 1)
        fact = relation.Fact(a, b, "after" if condition else "before")
        order = relation.Record("born", False, (0, 1), (fact,))
        first = "AB"[relation.ends(order)]
        winner = "AB"[relation.ends(order, last=not first_wins)]
        return Trace((f("round", time(s), time(t), verdict),), (f("move", fact),),
                     ((first_wins,), (first_wins, first, winner)),
                     {f("first_wins"): first_wins, f("starter"): first, f("winner"): winner})

    members, edges = {}, []
    for bits in product("01", repeat=3):
        key = "".join(bits)
        members[key] = branch(*(b == "1" for b in bits))
        for i, axis in enumerate(("source", "role", "condition")):
            if bits[i] == "0":
                edges.append((key, key[:i]+"1"+key[i+1:], axis))
    return Family(("dependency", *sorted((x, y))), members, tuple(edges))


def story(view, trace, *, variant="base"):
    if variant not in ("base", "mention", "object", "context", "words", "timed"):
        raise ValueError(variant)
    s, t, verdict = trace.facts[0].args
    source = view.say("contest") + " " + view.say(verdict, s=s, t=t)
    fact, = trace.events[0].args
    a, b = "AB"[fact.a], "AB"[fact.b]
    before = fact.what == "before"
    if (view.pair[0] == "B") != (variant == "mention"):
        a, b, before = b, a, not before
    if variant == "timed":
        # A held-out realization of the same event, without a comparative.
        times = sorted(view.rng("new times").sample(range(18*60, 22*60), 2), reverse=not before)
        event = view.say("play_times", a, b, s=time(times[0]), t=time(times[1]))
    else:
        play = view.rng("play").choice(PLAYS[:2])
        if variant == "object":
            play = PLAYS[1 - PLAYS.index(play)]
        elif variant == "context":
            play = PLAYS[2]
        order = words(view.code)["earlier" if before else "later"]
        event = view.say(play, a, b, when=order[int(variant == "words")])
    return source + "\n" + event


def recast(view):
    """Keep the first two roles, rotate their names with the unused third name."""
    return Surface(view.code, view.seed, cast=[*view.cast[1:], view.cast[0]], order=view.order)


def practice(code, seed):
    """Fresh, equal-budget practice in three forms. Keep each family together."""
    from nsm.chat import messages_of, system_lines_for
    from nsm.core.corpus import Item
    from nsm.core.dialogue import reserved
    from . import stream
    from .read import validate

    for i, batch in enumerate(stream(code, "dependency", seed, "train")):
        form = ("base", "words", "timed")[i % 3]
        stories = {key: story(batch.surface, trace, variant=form)
                   for key, trace in batch.family.members.items()}
        cases = tuple(replace(c, story=stories[c.member]) for c in batch.cases)
        if reserved(code).shows(Item("instruction", text="\n".join(stories.values()))):
            raise ValueError(f"probe text in {form} practice: {batch.family.key}")
        for case in cases:
            if messages_of(case.text, system_lines_for(code)) != case.messages:
                raise ValueError("lossy practice chat")
            validate(code, case.messages)
        yield form, cases


def controls(batch):
    """Match the application question across changes to its visible evidence."""
    from . import Pair
    from .read import validate
    case = next(c for c in batch.cases if c.queries == (f("winner"),))
    for variant in ("object", "context", "words", "mention", "timed"):
        trace = batch.family.members[case.member]
        right = replace(case, story=story(batch.surface, trace, variant=variant))
        validate(case.code, right.messages)
        yield Pair(variant, case, right)
    other = next(q for q in words(case.code)["winner"] if q != case.turns[0][0])
    right = replace(case, turns=((other, case.turns[0][1]),))
    validate(case.code, right.messages)
    yield Pair("wording", case, right)
    # A name answer changes on renaming. Use a proposition for literal equality.
    rule = next(c for c in batch.cases if c.queries == (f("first_wins"),))
    right = replace(rule, story=story(recast(batch.surface), batch.family.members[rule.member]))
    validate(rule.code, right.messages)
    yield Pair("names", rule, right)


def solve(code, story, question):
    """Replay only the two printed lines. No trace, role ids or native solver."""
    from .read import minute, parse
    source, event = story.split("\n")
    header = words(code)["contest"][0] + " "
    if not source.startswith(header):
        raise ValueError("missing rule")
    kind, old, _ = parse(code, VERDICTS, spelling(code, source[len(header):]), True)
    if old["s"] == old["t"]:
        raise ValueError("simultaneous moves")
    # Index the two moves in chronological order, then find the observed winner.
    rank = sorted((minute(old["s"]), minute(old["t"]))).index(
        minute(old["t" if kind == "lost" else "s"]))
    key, new, _ = parse(code, (*PLAYS, "play_times"), spelling(code, event), True)
    if new["a"] == new["b"]:
        raise ValueError("same player twice")
    if key == "play_times":
        if new["s"] == new["t"]:
            raise ValueError("ambiguous order")
        forward = minute(new["s"]) < minute(new["t"])
    else:
        forward, = [k == "earlier" for k in ("earlier", "later")
                    if new["when"] in [spelling(code, w) for w in words(code)[k]]]
    players = (new["a"], new["b"]) if forward else (new["b"], new["a"])
    q, _, _ = parse(code, ASKS, spelling(code, question), True)
    if q == "first_wins":
        return Language.load(code).answers["no" if rank else "yes"]
    return players[0 if q == "starter" else rank] + "."
