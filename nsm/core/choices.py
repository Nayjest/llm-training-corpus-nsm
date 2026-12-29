"""Fresh questions about names, numbers and answer labels for chat training."""

from collections.abc import Callable
import hashlib
import random

from nsm.chat import corpus_of
from nsm.core import grounded, passage
from nsm.core.realize import Language


def names_of(lang: Language) -> tuple[str, ...]:
    """Keep #471's slot order for the pair hash, including names a draw can reject."""
    return tuple(dict.fromkeys(n["name"] for n in lang.names))


def held_out(kind: str, a: int, b: int) -> bool:
    """Keep both orders, targets, output forms and translations together."""
    prefix = "letter-routing" if kind == "number" else "people-routing"
    key = f"{prefix}:{min(a, b)}:{max(a, b)}"
    return hashlib.sha256(key.encode()).digest()[0] < 32


def text_of(prompt: str, answer: str) -> str:
    return corpus_of([dict(role="user", content=prompt), dict(role="assistant", content=answer)])


def _families(lang, seed, testing, accept, seen):
    """Retry the whole family when any member repeats a prompt or shows a probe word."""
    rng = random.Random(f"grounded:{lang.code}:{seed}")
    while True:
        # Cross which text gets the second question with which part we
        # rephrase. Each variant targets both sides in a four-scene window.
        paired = ["fact_other", "fact_kept"]
        rng.shuffle(paired)
        omit = [(a, b) for a in paired for b in ("fact_reword", "fact_retold")]
        sides = rng.choice(((0, 1, 1, 0), (1, 0, 0, 1)))
        topics = grounded.topics(lang, rng, 4)
        # A four-language window takes six scenes per language. Keep
        # each half-cycle balanced by side and give it one interior gap.
        endings = [i for i, t in enumerate(topics) if grounded.gap_forms(lang, t[0], "last")]
        last = rng.choice(endings or range(4))
        first = rng.choice([i for i in range(4) if i // 2 != last // 2])
        positions = ["middle"] * 4
        positions[first], positions[last] = "first", "last"
        pairs = set()
        for topic, position, side, skip in zip(topics, positions, sides, omit):
            for _ in range(1000):
                a, b = rng.sample(range(len(lang.names)), 2)
                pair = min(a, b), max(a, b)
                if pair in pairs or held_out("name", a, b) != testing:
                    continue
                if position == "first" and len(lang.names[(a, b)[side]]["name"]) < passage.LETTERS:
                    continue
                draws = grounded.family(lang, (a, b), side, rng, topic=topic, position=position)
                group = [row for row in draws if row[0] not in skip]
                if any(p in seen or (not testing and not accept(lang.code, text_of(p, ans)))
                       for _, p, ans in group):
                    continue
                pairs.add(pair)
                seen.update(p for _, p, _ in group)
                rng.shuffle(group)
                yield from group
                break
            else:
                raise ValueError(f"exhausted unique {lang.code} fact families")


def cases(languages: list[Language], seed, *, testing: bool, accept: Callable[[str, str], bool]):
    """Six of sixteen slots per language draw from a shuffled family.
    Keep drawing the original stream independently so all other slots
    retain the exact prompts and positions of the same seed.
    """
    rng = random.Random(f"chat-instructions-v2:{seed}")
    if not languages:
        raise ValueError("at least one language is required")
    forms = {lang.code: lang.choices for lang in languages}
    names = {lang.code: names_of(lang) for lang in languages}
    # Match the output to the instruction. A majority of label targets teaches
    # a shortcut: always answer A/B whenever options appear, even for name requests.
    # Calibrated on the four-language L runs and the six-language book run (#471,
    # F40). The book run needed more label examples to retain name-to-letter accuracy.
    lookup = "find_letter" if len(names) == 6 else "find_name"
    tasks = ["repeat", "fact_letter", "find_number", lookup] + ["find_name"] * 2 + ["fact_name"] * 2
    order = [(lang, slot, side) for lang in sorted(names) for slot in range(len(tasks)) for side in (0, 1)]
    seen = set()
    groups = {lang.code: _families(lang, seed, testing, accept, seen) for lang in languages}
    cycle = 0
    while True:
        rng.shuffle(order)
        # Of the last four tasks take three find_name and three fact_name
        # draws. Alternate sides so the remaining choices stay balanced.
        cycle = 1 - cycle
        for lang, slot, side in order:
            task = tasks[slot]
            f = forms[lang]
            numeric = task in ("find_number", "repeat")
            kind = "number" if numeric else "name"
            for _ in range(1000):
                a, b = rng.sample(range(10, 10000) if numeric else range(len(names[lang])), 2)
                if held_out(kind, a, b) != testing:
                    continue
                values = (str(a), str(b)) if numeric else (names[lang][a], names[lang][b])
                label, target = "AB"[side], values[side]
                options = f"A. {values[0]}\nB. {values[1]}"
                if task == "repeat":
                    prompt = options + "\n" + rng.choice(f["repeat"]).format(x=label)
                    answer = label
                else:
                    if task.startswith("fact"):
                        actions = rng.sample(range(len(f["fact"])), 2)
                        facts = [f["fact"][i].format(x=x) for i, x in zip(actions, values)]
                        rng.shuffle(facts)
                        body = " ".join(facts + [f["ask"][actions[side]]])
                        by_letter = task == "fact_letter"
                    else:
                        body = rng.choice(f["find"]).format(x=target)
                        by_letter = task == "find_letter"
                    answer = label if by_letter else target
                    suffix = rng.choice(f["letter" if by_letter else kind])
                    pieces = [body]
                    if by_letter or task.startswith("find") or rng.choice((True, False)):
                        pieces.insert(rng.randrange(2), options)
                    prompt = "\n".join(pieces + [suffix])
                answer += "."
                if prompt in seen or (not testing and not accept(lang, text_of(prompt, answer))):
                    continue
                seen.add(prompt)
                if slot in (5, 7) or (slot in (4, 6) and side == cycle):
                    yield lang, *next(groups[lang])
                else:
                    yield lang, task, prompt, answer
                break
            else:
                raise ValueError(f"exhausted unique {lang}/{task} instructions")


def read_answer(lang: Language, prompt: str) -> str:
    """Reconstruct the answer from the user's words alone, including its requested form."""
    table = lang.choices
    names = names_of(lang)
    lines = prompt.splitlines()
    if len(lines) < 2:
        raise ValueError("missing question or instruction")
    request = lines.pop()
    if lines[0].endswith(".") and not any(s.startswith(("A. ", "B. ")) for s in lines):
        if len(lines) == 2 and request in table["name"]:
            request = lines.pop()
        text, = lines
        return grounded.read_answer(lang, text, request)
    options = {}
    if any(line.startswith(("A. ", "B. ")) for line in lines):
        at = next(i for i, line in enumerate(lines) if line.startswith(("A. ", "B. ")))
        a, b = lines[at:at+2]
        if not a.startswith("A. ") or not b.startswith("B. ") or a[3:] == b[3:]:
            raise ValueError("two different options required")
        options = {"A": a[3:], "B": b[3:]}
        if not (all(x.isdecimal() for x in options.values()) or
                all(x in names for x in options.values())):
            raise ValueError("expected two names or two numbers")
        del lines[at:at+2]
    if not lines:
        label, = (key for key in options if any(t.format(x=key) == request for t in table["repeat"]))
        return label + "."

    body, = lines
    found = [x for x in options.values() if any(t.format(x=x) == body for t in table["find"])]
    if not found:
        first, second, question = body.split(". ", 2)
        facts = {}
        for sentence in (first, second):
            predicate, = (i for i, t in enumerate(table["fact"]) if (sentence + ".").endswith(t[3:]))
            actor = (sentence + ".").removesuffix(table["fact"][predicate][3:])
            if predicate in facts or actor in facts.values() or actor not in names:
                raise ValueError("two people and two different actions required")
            facts[predicate] = actor
        if options and set(options.values()) != set(facts.values()):
            raise ValueError("the choices must be the two people in the text")
        found = [actor for i, actor in facts.items() if table["ask"][i] == question]
    target, = found
    if request in table["letter"]:
        label, = (key for key, value in options.items() if value == target)
        return label + "."
    if request not in table["number" if target.isdecimal() else "name"]:
        raise ValueError("unknown or mismatched answer format")
    return target + "."
