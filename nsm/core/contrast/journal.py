"""Apply a reading boundary to real pack narratives, intervening on native branches too."""
from dataclasses import replace
import random
import re

from nsm.chat import messages_of, system_lines_for
from nsm.core import story
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved
from nsm.core.realize import Language
from . import Batch, eligible
from .read import validate
from .surface import Surface
from .world import Family, Trace, f, library


def chain(name):
    result = [library().scenarios[name]]
    while result[0].after:
        result.insert(0, library().scenarios[result[0].after])
    return result


def group(name):
    # All continuations, branch choices, readings, casts and translations share a split.
    return ("journal", chain(name)[0].id)


def scenes(name, seed):
    """Freeze the cast and all other draws. Flip one native vary switch when present."""
    parts = chain(name)
    native = next((i for i, s in enumerate(parts) if s.vary), None)
    if native is None:
        yield story.run(library(), parts, random.Random(seed))
        return
    s = parts[native]
    for switch in (False, True):
        start = list(s.start)
        if switch:
            branch = s.vary[0]
            removed = story._facts(branch.get("off", []))
            start = [fact for fact in start if tuple(fact) not in removed]
            start.extend(map(list, sorted(story._facts(branch.get("on", [])))))
        parts[native] = replace(s, start=start, vary=s.vary[1:])
        yield story.run(library(), parts, random.Random(seed))


def entries(lang, scene, seed):
    # Retain the whole narrative, including every opening and every consequence.
    text = lang.render(scene, False, random.Random(seed), listed=True)
    if "\n" not in text and not any(p.action for p in scene.props):
        # A description has no numbered actions. Its independently stated
        # facts can still be read by different people. Never split a quote.
        return tuple(re.split(r"(?<=\.) ", text))
    return tuple(re.sub(r"^\d+\. ", "", line) for line in text.splitlines())


class Journal(Surface):
    def story(self, trace):
        lines, cut, first = trace.facts[0].args
        a, b = self.pair
        heading = self.say("readers" if a == first else "reverse", a, b, x=cut)
        return "\n".join([*(f"{i}. {s}" for i, s in enumerate(lines, 1)), heading])

    def question(self, q):
        if q.kind == "seen":
            p, entry = q.args
            return self.say(q.kind, p, quote="{}").replace("{}", entry)
        return super().question(q)

    def answer(self, q, value):
        return super().answer(q, value) if isinstance(value, bool) else value


def reading(scene, lines, cut, first, focus):
    second = "B" if first == "A" else "A"
    pages = {first: lines[:cut], second: lines[cut:]}
    questions = {}
    for p, section in pages.items():
        questions[f("seen", p, lines[focus])] = lines[focus] in section
        questions[f("begin", p)] = section[0]
        questions[f("finish", p)] = section[-1]
    return Trace((f("journal", lines, cut, first),), tuple(scene.props), (scene, pages), questions)


def build(lang, name, seed):
    parts = chain(name)
    if not all(lang.supports(s, library().actions) for s in parts):
        return None
    originals = list(scenes(name, seed))
    variants = [entries(lang, scene, seed) for scene in originals]
    n = min(map(len, variants))
    if n < 2 or any(len(set(lines)) != len(lines) for lines in variants):
        return None
    rng = random.Random(f"cut:{seed}")
    cut = rng.randint(1, n-1)
    first, second = rng.sample("AB", 2)
    other = rng.choice([k for k in range(1, n) if k != cut]) if n > 2 else cut
    focus = rng.randrange(min(cut, other), max(cut, other)) if n > 2 else rng.randrange(n)
    members = {}
    edges = []
    for i, (scene, lines) in enumerate(zip(originals, variants)):
        if i and lines == variants[0]:
            continue
        a, b = f"start{i}", f"end{i}"
        members[a] = reading(scene, lines, cut, first, focus)
        members[b] = reading(scene, lines, other, first if n > 2 else second, focus)
        edges.append((a, b, "boundary" if n > 2 else "reader"))
        if i:
            edges.extend([("start0", a, "branch"), ("end0", b, "branch")])
    family = Family(group(name), members, tuple(edges))
    taken = {e.name_index for scene in originals for prop in scene.props for e in prop.args.values()
             if e.concept == story.Concept.PERSON}
    cast = rng.sample([i for i in eligible(lang.code) if i not in taken], 2)
    cases = tuple(Journal(lang.code, seed, cast=cast).cases(family))
    tags = {f"scene:{s.id}" for s in parts}
    tags.update(f"{e.object}:{e.trait}" for scene in originals for p in scene.props for e in p.args.values()
                if e.trait)
    text = "\n".join(dict.fromkeys(s for c in cases for s in (c.story, *c.turns[0])))
    if reserved(lang.code).shows(Item("instruction", text=text, tags=frozenset(tags))):
        return None
    for case in cases:
        messages = messages_of(case.text, system_lines_for(lang.code))
        if messages != case.messages:
            raise ValueError(f"lossy chat: {case.text}")
        validate(lang.code, messages)
    return Batch(family, cases)


def sample(code, name, seed, attempts=8):
    for i in range(attempts):
        batch = build(Language.load(code), name, f"journal:{name}:{seed}:{i}")
        if batch:
            return batch
    return None


def journals(code, seed, split="train"):
    names = list(library().scenarios)
    random.Random(f"journals:{seed}").shuffle(names)
    for name in names:
        if Family(group(name), {}, ()).split == split:
            batch = sample(code, name, seed)
            if batch:
                yield batch
