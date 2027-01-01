"""Publish the paired object swaps in branches as complete eight-record groups."""
from collections import Counter
from functools import cache, lru_cache
import random

from nsm import branches, concepts
from nsm.chat import messages_of, system_lines_for
from nsm.core import story
from nsm.core.contrast.world import Family, library
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved
from nsm.core.realize import Language


QUOTAS = {"train": 64, "valid": 4, "probe": 4}
ATTEMPTS = 4096


def split(x, y):
    """Share the unordered pair across plots, placements, names, wordings and languages."""
    if x == y:
        raise ValueError("two different objects required")
    return Family(("branch", *sorted((x, y))), {}, ()).split


def _entity(word):
    return story.Entity(word, story.Concept(library().kinds[word]), object=word)


@cache
def _lexicon(code):
    lang = Language.load(code)
    people = [story.Entity("who", story.Concept.PERSON, i) for i in range(story.PEOPLE_IN_LANGUAGE)]
    actors = [(lang.noun(p, "nom") + " ", p) for p in people]
    objects = library().objects
    patients = [(lang.objects[o]["obj"], _entity(o)) for o in objects["food"] + objects["thing"]
                if o in branches.leaves()]
    spots = []
    for o in objects["container"] + objects["furniture"]:
        place = _entity(o)
        for rel in library().affords(o):
            phrase = lang.spot_phrase(place, "to", rel, known=False)
            template = lang.template_for("move_spot", rel=rel).replace("{place:to}", phrase)
            spots.append((template, place, rel))
    return actors, patients, spots


@lru_cache(maxsize=2048)
def _move(code, line):
    """Read the whole clause, including whether the thing went on or under a place."""
    lang = Language.load(code)
    actors, patients, spots = _lexicon(code)
    found = []
    for name, person in actors:
        if not line.startswith(name):
            continue
        for noun, thing in patients:
            if noun not in line:
                continue
            args = dict(agent=person, patient=thing)
            if lang.fill(lang.template_for("take"), story.Prop("take", args)) + "." == line:
                found.append((thing, person, person, ""))
            for template, place, rel in spots:
                move = story.Prop("move_spot", dict(args, place=place), rel=rel)
                if lang.fill(template, move) + "." == line:
                    found.append((thing, person, place, rel))
    if len(found) != 1:
        raise ValueError(f"ambiguous or unknown final action: {line}")
    return found[0]


@lru_cache(maxsize=512)
def _read(code, text):
    """Recover the two final assignments from the visible list, without its scene or seed."""
    lines = text.splitlines()
    if len(lines) != 6 or not all(t.startswith(f"{i}. ") for i, t in enumerate(lines[1:], 1)):
        raise ValueError("expected an opening and five numbered actions")
    moves = [_move(code, line[3:]) for line in lines[-2:]]
    (x, a, p, r), (y, b, q, s) = moves
    if x == y or p == q or bool(r) != bool(s) or (a == b) != bool(r):
        raise ValueError("expected two objects and two holders or two destinations")
    plot = "moved_while_away" if r else "put_and_take"
    forms = {}
    for i, (thing, *_) in enumerate(moves):
        for j, (_, _, target, rel) in enumerate(moves):
            prop = (story.Prop("thing_at_spot", dict(theme=thing, place=target), tense="pres", rel=rel)
                    if rel else story.Prop("be_at", dict(theme=thing, holder=target), tense="pres"))
            for question in Language.load(code).yesno_forms(prop):
                if forms.setdefault(question, (i, j)) != (i, j):
                    raise ValueError(f"ambiguous question: {question}")
    return plot, (x, y), ((a, p, r), (b, q, s)), forms


def solve(code, text, question):
    """The object and the holder or spot must come from the same final action."""
    forms = _read(code, text)[-1]
    if question not in forms:
        raise ValueError(f"unreadable object swap question: {question}")
    i, j = forms[question]
    return Language.load(code).answers["yes" if i == j else "no"]


def validate_group(code, items):
    """Check all four combinations on both sides, including the first-turn chat layout."""
    stories = {}
    for item in items:
        text, mark, turn = item.text.rpartition("\n> ")
        q, reply, answer = turn.partition("\n< ")
        if item.type != "branch" or not mark or not reply or answer != solve(code, text, q):
            raise ValueError(f"invalid object swap: {item.text}")
        expected = [dict(role="user", content=text + "\n" + q), dict(role="assistant", content=answer)]
        if messages_of(item.text, system_lines_for(code)) != expected:
            raise ValueError("lossy branch chat")
        questions = stories.setdefault(text, {})
        if q in questions or _read(code, text)[-1][q] in questions.values():
            raise ValueError("duplicate branch question")
        questions[q] = _read(code, text)[-1][q]
    if len(stories) != 2 or any(len(q) != 4 for q in stories.values()):
        raise ValueError("incomplete object swap")
    left, right = stories
    plot, objects, moves, _ = _read(code, left)
    other, swapped, targets, _ = _read(code, right)
    if (plot != other or objects != swapped[::-1] or moves != targets
            or left.splitlines()[:-2] != right.splitlines()[:-2]
            or Counter(left.split()) != Counter(right.split())
            or stories[left].keys() != stories[right].keys()):
        raise ValueError("unmatched object swap")


def draws(code, seed):
    """Yield every object pair at most once per plot. Reject unsafe groups in full."""
    lang = Language.load(code)
    held = reserved(code)
    for plot in branches.SCENARIOS:
        counts = Counter()
        seen = set()
        for i in range(ATTEMPTS):
            salt = f"branch/{seed}/{plot}/{i}"
            first = branches.draw(plot, "XY", salt)
            pair = tuple(sorted(first.props[0].arg(k).object for k in ("theme", "second")))
            owner = split(*pair)
            if pair in seen or counts[owner] >= QUOTAS[owner]:
                continue
            scenes = [first, branches.draw(plot, "YX", salt)]
            sides, reason = branches.render(lang, scenes, salt)
            if reason:
                continue
            tags = story.shown_traits(first.props) | {f"scene:{plot}"}
            layer = concepts.level_of(concepts.world_ids(first))
            key = f"branch/{plot}/{pair[0]}+{pair[1]}"
            paired = list(zip(scenes, sides, strict=True))
            rng = random.Random(f"order/{salt}")
            rng.shuffle(sides)
            indices = rng.sample(range(4), 4)
            items = []
            for text, turns in sides:
                for j in indices:
                    q, a = turns[j]
                    record = f"{text}\n> {q}\n< {a}"
                    items.append(Item("branch", layer=layer, text=record, plain=record, tags=tags,
                                      draw=f"{salt}/{len(items)}"))
            if any(held.shows(item) for item in items):
                continue
            validate_group(code, items)
            counts[owner] += 1
            seen.add(pair)
            yield owner, key, items, paired
            if counts == QUOTAS:
                break
        else:
            raise ValueError(f"branch group shortfall for {code}/{plot}: {counts}")


def groups(code, seed):
    for owner, key, items, _ in draws(code, seed):
        yield owner, key, items
