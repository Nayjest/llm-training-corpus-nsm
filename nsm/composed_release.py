"""Continue a pickup scene by planning requests and transfers in its final state."""
from functools import lru_cache
import random

from nsm import branch_release
from nsm.core import story
from nsm.core.contrast.world import library
from nsm.core.realize import Language
from nsm.guided_release import answer, ask, read_turns, record


def _clause(lang, action, args):
    prop = story.Prop(action.say, args)
    return lang.fill(lang.template_for(action.say), prop) + "."


def continuations(lang, scene, seed):
    """Search the legal orders of two requests and zero, one or two accepted requests.

    The new scene starts with both people willing to give and wanting the
    other's object. A request alone never establishes that ownership changed.
    """
    holders = {q.about.arg("theme"): q.about.arg("holder") for q in scene.questions if q.yes}
    people = list(holders.values())
    start = set()
    actions = []
    for thing, who in holders.items():
        other = next(person for person in people if person != who)
        start.update({("at", thing.key, who.key), ("good", who.key),
                      ("wants", other.key, thing.key), ("near", other.key)})
        for name, args in [("ask_for", dict(agent=other, addressee=who, patient=thing)),
                           ("give", dict(agent=who, recipient=other, patient=thing))]:
            action = library().actions[name]
            actions.append((action, {k: v.key for k, v in args.items()}, _clause(lang, action, args)))

    def search(world, remaining, lines):
        if not any(actions[i][0].id == "ask_for" for i in remaining):
            owners = {thing: next(p for p in people if world.holds(("at", thing.key, p.key)))
                      for thing in holders}
            yield lines, owners
        for i in remaining:
            action, binding, line = actions[i]
            if world.can(action, binding):
                after = story.World(world.facts.copy())
                after.apply(action, binding)
                yield from search(after, tuple(j for j in remaining if i != j), [*lines, line])

    paths = list(search(story.World(start), tuple(range(len(actions))), []))
    random.Random(seed).shuffle(paths)
    seen = set()
    for lines, owners in paths:
        result = tuple(owners.values())
        if result not in seen:
            seen.add(result)
            yield lines, holders, owners
    if len(seen) != 4:
        raise ValueError("unreachable assignment")


@lru_cache(maxsize=512)
def _replay(code, text):
    """Read each continuation as a ledger. Only an explicit gift changes the holder."""
    lang = Language.load(code)
    lines = text.splitlines()
    plot, objects, moves, _ = branch_release._read(code, "\n".join(lines[:6]))
    if plot != "put_and_take":
        raise ValueError("expected pickups")
    initial = {thing: move[0] for thing, move in zip(objects, moves, strict=True)}
    clauses = {}
    for thing, owner in initial.items():
        other = next(p for p in initial.values() if p != owner)
        request = dict(agent=other, addressee=owner, patient=thing)
        gift = dict(agent=owner, recipient=other, patient=thing)
        clauses[_clause(lang, library().actions["ask_for"], request)] = (thing, None)
        clauses[_clause(lang, library().actions["give"], gift)] = (thing, other)
    if len(clauses) != 4:
        raise ValueError("ambiguous request or transfer")
    owners = initial.copy()
    asked = set()
    for i, line in enumerate(lines[6:], 6):
        clause = line.removeprefix(f"{i}. ")
        if clause == line or clause not in clauses:
            raise ValueError("unreadable transfer")
        thing, recipient = clauses.pop(clause)
        if recipient is None:
            asked.add(thing)
        elif thing not in asked:
            raise ValueError("transfer before request")
        else:
            owners[thing] = recipient
    if len(asked) != 2:
        raise ValueError("missing request")
    return {ask(lang, form, thing): answer(lang, who)
            for form, table in (("first", initial), ("holder", owners)) for thing, who in table.items()}


def validate_group(code, items):
    stories = {}
    for item in items:
        text, turns = read_turns(code, item)
        replies = _replay(code, text)
        if item.type != "composed" or len(turns) != 1 or replies.get(turns[0][0]) != turns[0][1]:
            raise ValueError("incorrect composed answer")
        stories.setdefault(text, {})[turns[0][0]] = turns[0][1]
    prefixes = {}
    for text, questions in stories.items():
        if len(questions) != 4:
            raise ValueError("incomplete set of questions")
        prefix = tuple(text.splitlines()[:6])
        prefixes.setdefault(prefix, set()).add(tuple(sorted(questions.items())))
    if (len(items) != 32 or len(prefixes) != 2 or any(len(v) != 4 for v in prefixes.values())
            or len({tuple(sorted(v)) for v in stories.values()}) != 1):
        raise ValueError("missing outcome or unmatched questions")


def groups(code, seed):
    lang = Language.load(code)
    for part, key, source, paired in branch_release.draws(code, seed):
        if paired[0][0].pattern != "put_and_take":
            continue
        items = []
        for scene, (prefix, _) in paired:
            for lines, initial, final in continuations(lang, scene, f"{key}/{seed}"):
                text = prefix + "".join(f"\n{i}. {line}" for i, line in enumerate(lines, 6))
                for form, table in (("holder", final), ("first", initial)):
                    for thing, person in table.items():
                        turn = ask(lang, form, thing), answer(lang, person)
                        items.append(record("composed", text, [turn], source[0], form))
        validate_group(code, items)
        yield part, key.replace("branch/", "composed/"), items
