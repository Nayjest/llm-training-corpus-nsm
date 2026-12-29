"""Enumerate question bindings without generating any answer text."""

import re
from collections import defaultdict
from itertools import combinations
from random import Random

from nsm.core import geography, meaning, science
from .plan import CALENDAR, COMPARE, CONTRAST, FRAMES, OPS, Query, exclusions, stable


def frames(db, key, seed, **slots):
    choices = db.lang.access["ask"][key]
    i = stable(key, seed, tuple(slots.values())) % len(choices)
    return choices[i].format(**slots)


def mask(db, f, parts):
    """Only mask a form actually present after contractions and euphony."""
    for k in parts:
        for token in db.forms.get((f.value, k), ()):
            match = re.search(r"(?<!\w)" + re.escape(token) + r"(?!\w)", db.labels[f.value])
            if match:
                return match.start(), len(token)
    return None


def lookup(db, f, seed):
    r, a, b = f.relation, f.subject, f.value
    x, y = db.labels[a], db.labels[b]
    forward, backward = FRAMES[r]
    first, second = OPS.get(r, ("infer" if f.source == "geo_chain" else "property", "reverse"))
    if r == "count":
        forms = db.lang.access["parts"][a]
        slots = dict(x=forms[0], g=forms[-1])
        for question in db.lang.access["ask"]["count"]:
            yield Query(first, question.format(**slots), (f,), "number")
        query = db.lang.access["short_count"].format(**slots)
        yield Query(first, query, (f,), "cardinal" if int(y) > 1 else "number")
        yield Query(second, frames(db, backward, seed, n=y), (f,), "back")
        for i in range(2, 11):
            n = db.lang.access["special"]["genitive"][i - 2]
            for template in db.lang.access["ask"]["multiply"]:
                yield Query("multiply", template.format(n=n, **slots), (f,), "product", (i,))
        for n in (y, "1" if int(y) > 1 else "2"):
            yield Query("verify", frames(db, "count_check", seed, n=n, **slots), (f,), "equals", (n,))
        return
    if r == "example":
        yield Query(first, frames(db, forward, seed, x=x), (f,), "sentence")
        if a in ("prime:good", "prime:bad"):
            for template in db.lang.access["ask"]["meaning"]:
                yield Query(first, template.format(x=x), (f,), "sentence")
        start, end = y.index("["), y.index("]")
        gap = y[:start] + "___" + y[end + 1:]
        yield Query(second, frames(db, backward, seed, x=gap), (f,), "blank")
        return
    if r == "scene":
        others = [k for k in db.passages[a] if k != a and db.labels.get(k) and db.labels[k] != x]
        other = others[stable(b, seed) % len(others)]
        left, right = sorted((x, db.labels[other]))
        yield Query(first, frames(db, forward, seed, x=x), (f,))
        yield Query(second, frames(db, backward, seed, x=y, a=left, b=right), (f,), "back", (other,))
        return
    if f.source == "deeper":
        forward = "detail"
    question = frames(db, forward, seed, x=x)
    if (r in ("science_does", "science_not_does") and a in science.MADE_OF
            and b.removeprefix("sci_") not in science.TRAITS):
        fact = science.Fact("made_of", a, science.MADE_OF[a])
        question = meaning.upper_first(science.sentence(db.lang, fact)) + ". " + question
    yield Query(first, question, (f,))
    yield Query(second, frames(db, backward, seed, x=y), (f,), "back")
    if r == "next" and a.startswith("days:"):
        day = db.lang.calendar["days"][db.lang.access["special"]["case"][0]][int(a.split(":")[1])]
        for t in db.lang.access["ask"]["day_after"]:
            yield Query(first, t.format(x=day), (f,))
    if r == "meaning" and db.dependencies.get(b) and b.endswith(":0"):
        if span := mask(db, f, db.dependencies[b]):
            start, n = span
            text = y[:start] + "___" + y[start + n:]
            yield Query("complete", frames(db, "fill", seed, a=x, x=text), (f,), "mask", span)


def compare(db, f, seed):
    r = f.relation
    x = db.lang.access["compare"][r]
    left, right = db.labels[f.subject], db.labels[f.value]
    a, b = (right, left) if stable(seed, f.key) % 2 else (left, right)
    prompt = frames(db, "compare", seed, x=x, a=a, b=b, lower=x[:1].lower() + x[1:])
    prompt = prompt[0].upper() + prompt[1:]
    yield Query("compare", prompt, (f,), "back")
    if r in geography.AXES:
        for first, last in ((left, right), (right, left)):
            key = db.lang.access["direction"][r]
            prompt = frames(db, "check", seed, a=first, b=last, x=key)
            yield Query("verify", prompt, (f,), "direction", (first, last))


def verify(db, f, seed):
    r, a, b = f.relation, f.subject, f.value
    if r == "is" and b in exclusions():
        # One positive and one explicitly incompatible category.
        for target in (b, exclusions()[b]):
            q = frames(db, "check_class", seed, a=db.labels[a], b=db.labels[target])
            yield Query("verify", q, (f,), "category", (target,))
    if r in ("capital", "next", "year_of", "corners", "season", "science_is"):
        if r == "next":
            options = set(db.groups[a.split(":")[0]]) - {b, a}
        elif r == "capital":
            options = set(db.groups["countries"]) - {b}
        elif r in ("corners", "season", "science_is"):
            options = {t.value for t in db.facts if t.relation == r} - {b}
        else:
            options = set(db.years) - {b}
        fake = sorted(options)[stable(f.key, seed) % len(options)]
        for target in (b, fake):
            key = "year" if r == "year_of" else r
            prompt = frames(db, "check_" + key, seed, a=db.labels[a], b=db.labels[target])
            yield Query("verify", prompt, (f,), "equals", (target,))


def combined(db, valid, seed):
    examples = {f.subject[6:]: f for f in valid if f.relation == "example"}
    for a, b in CONTRAST.items():
        first, last = examples[a], examples[b]
        q = frames(db, "contrast", seed, a=db.labels[first.subject], b=db.labels[last.subject])
        yield Query("contrast", q, (first, last), "contrast")
        if a == "good":
            yield Query("contrast", db.lang.access["good_bad"], (first, last), "contrast")
    links = {(f.relation, f.subject, f.value): f for f in valid if f.relation in ("is", "part")}
    for f in valid:
        if f.source == "chain":
            for mid in sorted(db.paths[f.relation, f.subject] & db.inverse[f.relation, f.value]):
                if (f.relation, f.subject, mid) in links and (f.relation, mid, f.value) in links:
                    q = frames(db, "via_" + f.relation, seed, a=db.labels[f.subject], b=db.labels[mid])
                    yield Query("infer", q, (f,), "via", (mid,))
                    break
    counts = [f for f in valid if f.relation == "count"]
    for a, b in combinations(counts, 2):
        if a.value == b.value:
            continue
        if stable(a.key, b.key, seed) % 2:
            a, b = b, a
        x, y = (db.lang.access["parts"][f.subject][int(db.lang.access["special"]["case_count"][0])]
                for f in (a, b))
        yield Query("compare", frames(db, "same_count", seed, a=x, b=y), (a, b), "larger")


def hidden(db, valid, seed):
    """A partial observation. Answer only what holds in both possible worlds."""
    rng = Random(f"hidden:{seed}")
    groups = defaultdict(list)
    for f in valid:
        if f.relation == "is" and f.value in exclusions():
            groups[f.value].append(f)
    for k, members in groups.items():
        for i, member in enumerate(members):
            others = [x for x in members if db.labels[x.subject] != db.labels[member.subject]]
            if others:
                other = others[i % len(others)]
                for target in (k, exclusions()[k]):
                    q = frames(db, "hidden", seed, a=db.labels[member.subject], b=db.labels[other.subject],
                               q=db.labels[target])
                    yield Query("verify", q, (member, other), "possible", (target,))
            alt = rng.choice(groups[exclusions()[k]])
            pair = rng.sample([member, alt], 2)
            q = frames(db, "hidden", seed, a=db.labels[pair[0].subject], b=db.labels[pair[1].subject],
                       q=db.labels[k])
            yield Query("unknown", q, tuple(pair), "possible", (k,))


def queries(db, seed):
    from .lists import lists
    valid = [f for f in db.facts if f.key not in db.blocked]
    spec = db.lang.access["special"]
    for f in valid:
        r = f.relation
        if r in FRAMES:
            yield from lookup(db, f, seed)
            yield from verify(db, f, seed)
        elif r in COMPARE:
            yield from compare(db, f, seed)
        elif r == "size":
            yield Query("quantity", spec["size"][CALENDAR.index(f.subject)], (f,))
        elif r == "estimate":
            yield Query("quantity", db.labels[f.subject] + spec["punct"][0], (f,), "estimate")
        elif r == "evaluate":
            for prompt in spec["evaluative"]:
                yield Query("apply", db.labels[f.value] + " " + prompt, (f,), "back")
            index = ("prime:good", "prime:bad").index(f.subject)
            yield Query("example", db.lang.access["ask"]["evaluate"][index], (f,))
        elif r == "usage":
            # A mention attests a surface form, not a particular sense.
            span = mask(db, f, (f.subject,))
            start, n = span
            text = db.labels[f.value]
            gap = text[:start] + "___" + text[start + n:]
            head = db.labels[f.value.split(":")[1]]
            q = frames(db, "context", seed, x=gap, a=db.labels[f.subject], b=head)
            yield Query("context", q, (f,), "mask", span)
        elif f.source == "pos":
            yield Query("part_of_speech", frames(db, "pos", seed, x=db.labels[f.subject]), (f,))
    yield from combined(db, valid, seed)
    yield from hidden(db, valid, seed)
    yield from lists(db, valid, seed)
