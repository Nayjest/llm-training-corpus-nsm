"""Induce a fixed first/last rule from a previous round and apply it to a new pair.

The same source owns both verdicts, both orders of the old moves, all
current players and all surface forms. No release split or book is needed.
"""

from dataclasses import replace
from itertools import product

from nsm.core import relation
from nsm.core.dialogue.words import spelling
from nsm.core.realize import Language
from .equivalent import RULES
from .surface import Surface, words
from .world import Family, Trace, f, time

PLAYS = ("play_card", "play_coin", "play_bell")
ASKS = ("first_wins", "starter", "winner")
VERDICTS = ("beat", "lost")
FORMS = ("base", "front", "split", "ordinal")
# Each pair describes A moving before B, then A moving after B.
EVENTS = {"front": ("after_move", "before_move"),
          "split": ("then_move", "previous_move"),
          "ordinal": ("first_move", "last_move"),
          "closing": ("close_round", "open_round")}


def schedule(split):
    return (*FORMS, "closing") if split == "probe" else FORMS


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


def play(view, variant):
    """Keep the rendered action and the concept cards in sync."""
    if variant in EVENTS:
        return None
    if variant == "timed":
        return "play_times"
    if variant == "context":
        return "play_bell"
    key = view.rng("play").choice(PLAYS[:2])
    return PLAYS[1 - PLAYS.index(key)] if variant == "object" else key


def explicit(view, trace, rule, *, probe=False):
    """The same two times identify the family. Their order never signals the winner."""
    if rule not in RULES or (probe and not rule.endswith("_wins")):
        raise ValueError(rule)
    s, t = sorted(trace.facts[0].args[:2])
    first_wins, = trace.states[0]
    named_wins = first_wins == rule.startswith("first_")
    positive = named_wins == rule.endswith("_wins")
    prefix = ("does_" if positive else "does_not_") if probe else ("always_" if positive else "never_")
    return " ".join((view.say("duel"), view.say("duel_clock", s=s, t=t), view.say(prefix + rule)))


def story(view, trace, *, variant="base"):
    if variant not in ("base", "mention", "object", "context", "words", "timed", *EVENTS):
        raise ValueError(variant)
    s, t, verdict = trace.facts[0].args
    source = (explicit(view, trace, view.reading) if view.reading
              else view.say("contest") + " " + view.say(verdict, s=s, t=t))
    fact, = trace.events[0].args
    a, b = "AB"[fact.a], "AB"[fact.b]
    before = fact.what == "before"
    if (view.pair[0] == "B") != (variant == "mention"):
        a, b, before = b, a, not before
    key = play(view, variant)
    if variant in EVENTS:
        event = view.say(EVENTS[variant][int(not before)], a, b)
        if elision := words(view.code).get("move_elision"):
            _, short, printed = elision
            event = event.replace(short, printed)
    elif key == "play_times":
        # A held-out realization of the same event, without a comparative.
        values = (s, t) if view.reading else view.rng("new times").sample(range(18*60, 22*60), 2)
        times = sorted(values, reverse=not before)
        x, y = times if view.reading else map(time, times)
        event = view.say(key, a, b, s=x, t=y)
    else:
        order = words(view.code)["earlier" if before else "later"]
        event = view.say(key, a, b, when=order[int(variant == "words")])
    return source + "\n" + event


def recast(view):
    """Keep the first two roles, rotate their names with the unused third name."""
    return Surface(view.code, view.seed, cast=[*view.cast[1:], view.cast[0]], order=view.order,
                   reading=view.reading)


def rendering(view, trace, variant):
    from .topics import story_ids
    return dict(story=story(view, trace, variant=variant),
                story_ids=frozenset(story_ids("dependency", trace, view, variant=variant)))


def practice(code, seed):
    """Fresh, equal-budget practice in three forms. Keep each family together."""
    from nsm.chat import messages_of, system_lines_for
    from nsm.core.corpus import Item
    from nsm.core.dialogue import reserved
    from . import stream
    from .read import validate

    for i, batch in enumerate(stream(code, "dependency", seed, "train", forms=("base",), wording=1)):
        form = ("base", "words", "timed")[i % 3]
        stories = {key: rendering(batch.surface, trace, form)
                   for key, trace in batch.family.members.items()}
        cases = tuple(replace(c, **stories[c.member]) for c in batch.cases)
        if reserved(code).shows(Item("instruction", text="\n".join(r["story"] for r in stories.values()))):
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
    trace = batch.family.members[case.member]
    # Keep the original coin/card as the common reference for each isolated edit.
    case = replace(case, **rendering(batch.surface, trace, "base"))
    for variant in ("object", "context", "words", "mention", "timed"):
        right = replace(case, **rendering(batch.surface, trace, variant))
        validate(case.code, right.messages)
        yield Pair(variant, case, right)
    other = next(q for q in words(case.code)["winner"] if q != case.turns[0][0])
    right = replace(case, turns=((other, case.turns[0][1]),))
    validate(case.code, right.messages)
    yield Pair("wording", case, right)
    view = recast(batch.surface)
    query, = case.queries
    answer = view.answer(query, trace.answers[query])
    right = replace(case, **rendering(view, trace, "base"), turns=((case.turns[0][0], answer),))
    validate(case.code, right.messages)
    yield Pair("names", case, right)
    if case.split in ("valid", "probe"):
        for variant in schedule(case.split)[1:]:
            right = replace(case, **rendering(batch.surface, trace, variant))
            validate(case.code, right.messages)
            yield Pair(variant, case, right)
            if variant == "closing":
                # Flip opens/closes while repeating the same player in the same position.
                other = next(p.right for p in batch.pairs() if p.axis == "condition"
                             and p.left.member == case.member and p.left.queries == case.queries)
                changed = replace(other, **rendering(batch.surface, batch.family.members[other.member], variant))
                validate(case.code, changed.messages)
                yield Pair(variant, right, changed)
    if case.split == "probe":
        yield from rule_controls(batch)


def rule_controls(batch):
    """Holding the event fixed, reverse polarity or also exchange the named position."""
    from . import Pair
    from .read import validate

    def probe(case, rule):
        source = explicit(batch.surface, batch.family.members[case.member], rule, probe=True)
        result = replace(case, story=source + "\n" + case.story.split("\n")[1])
        validate(case.code, result.messages)
        return result

    for pair in batch.pairs():
        task = pair.left.queries[0].kind
        if pair.axis == "source" and task in ("first_wins", "winner"):
            for rule, inverse in (("first_wins", "last_wins"), ("last_wins", "first_wins")):
                left = probe(pair.left, rule)
                yield Pair("polarity_"+task, left, probe(pair.right, rule))
                yield Pair("polarity_"+task, left, probe(pair.left, inverse))


def solve(code, story, question):
    """Replay only the two printed lines. No trace, role ids or native solver."""
    from .read import minute, parse
    source, event = story.split("\n")
    header = words(code)["contest"][0] + " "
    direct = not source.startswith(header)
    if not direct:
        kind, old, _ = parse(code, VERDICTS, spelling(code, source[len(header):]), True)
        # Index the two moves in chronological order, then find the observed winner.
        rank = sorted((minute(old["s"]), minute(old["t"]))).index(
            minute(old["t" if kind == "lost" else "s"]))
    else:
        _, _, rest = parse(code, ("duel",), spelling(code, source))
        _, old, rest = parse(code, ("duel_clock",), rest)
        # Exhaustive truth table, independent of how the renderer chose a polarity.
        first = ("always_first_wins", "always_last_loses", "never_first_loses", "never_last_wins",
                 "does_first_wins", "does_not_last_wins")
        last = ("always_last_wins", "always_first_loses", "never_last_loses", "never_first_wins",
                "does_last_wins", "does_not_first_wins")
        kind, _, _ = parse(code, first + last, rest, True)
        rank = int(kind in last)
    if old["s"] == old["t"]:
        raise ValueError("simultaneous moves")
    if elision := words(code).get("move_elision"):
        full, short, printed = elision
        event = event.replace(short, full).replace(printed, full)
    keys = (*PLAYS, "play_times", *(key for pair in EVENTS.values() for key in pair))
    key, new, _ = parse(code, keys, spelling(code, event), True)
    if new["a"] == new["b"]:
        raise ValueError("same player twice")
    if key == "play_times":
        if new["s"] == new["t"]:
            raise ValueError("ambiguous order")
        if direct and {old["s"], old["t"]} != {new["s"], new["t"]}:
            raise ValueError("contradictory move times")
        forward = minute(new["s"]) < minute(new["t"])
    elif key in PLAYS:
        forward, = [k == "earlier" for k in ("earlier", "later")
                    if new["when"] in [spelling(code, w) for w in words(code)[k]]]
    else:
        # A fronted "after A" puts A first. Finishing the round puts B last.
        forward = key in ("after_move", "then_move", "first_move", "close_round")
    players = (new["a"], new["b"]) if forward else (new["b"], new["a"])
    q, _, _ = parse(code, ASKS, spelling(code, question), True)
    if q == "first_wins":
        return Language.load(code).answers["no" if rank else "yes"]
    return players[0 if q == "starter" else rank] + "."
