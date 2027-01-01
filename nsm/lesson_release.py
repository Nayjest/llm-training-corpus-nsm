"""Apply a shared constraint to one concrete decision per story.

Hold out whole settings. The training collection can teach the rule
without ever naming the ferry or broadcasting a weather forecast.
"""
from functools import cache
import random
import re
from string import Formatter

from nsm import concepts
from nsm.chat import corpus_of, messages_of, system_lines_for
from nsm.core import yamlio
from nsm.core.contrast.world import Family
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved
from nsm.core.realize import LANGS, Language


# Each pair of settings shares a split. The two principles use different stories.
DOMAINS = {"train": ("tour", "library", "cups", "parcel", "bus", "school", "clinic", "museum"),
           "valid": ("workshop", "cinema"), "probe": ("ferry", "weather")}
CAPACITY = {"tour", "library", "cups", "parcel", "workshop", "ferry"}
PER_DOMAIN = 8


@cache
def words(code):
    data, = yamlio.loads((LANGS / code / "lessons.yaml").read_text(encoding="utf-8"))
    return data


def _clock(t):
    return f"{t // 60:02}:{t % 60:02}"


def _minutes(text):
    h, m = map(int, text.split(":"))
    if h not in range(24) or m not in range(60):
        raise ValueError("invalid clock time")
    return 60*h + m


def _split(principle, *values):
    if principle == "capacity":
        # Hold out the entire limit across settings, languages and seeds.
        if values[0] in (13, 18, 26):
            return "valid"
        if values[0] in (14, 19, 25):
            return "probe"
        return "train"
    return Family(("lesson", principle, *values), {}, ()).split


def _candidates(domain):
    if domain in CAPACITY:
        # Keep the noun after the number in one plural form in all six languages.
        for limit in (*range(12, 21), *range(25, 30)):
            for want in range(5, 11):
                if 6 <= limit - want <= 19:
                    yield (limit, want)
    else:
        for old in range(9*60, 10*60+35, 5):
            for interval in range(15, 121, 5):
                if (domain == "weather") == (interval <= 35):
                    for delta in (5, 10, 15, 20, 25, 30):
                        yield (old, old + interval, delta)


def _scenes(domain, values, index, language):
    if domain in CAPACITY:
        limit, want = values
        # Include exact fits as well as requests below and above the limit.
        for used in (limit - want - index % 2, limit - want + 1):
            free = limit - used
            reply = language.answers["yes" if used + want <= limit else "no"]
            yield dict(max=limit, used=used, want=want), f"{free}.", reply
    else:
        old, later, delta = values
        for change in (-delta, delta):
            yield dict(old=_clock(old), new=_clock(old + change), next=_clock(later)), \
                f"{delta}.", _clock(later + change) + "."


@cache
def _grammar(code):
    result = []
    for domain, forms in words(code).items():
        patterns = []
        for form in forms:
            pattern = ""
            for literal, slot, *_ in Formatter().parse(form):
                pattern += re.escape(literal)
                if slot:
                    value = r"[0-9]+" if domain in CAPACITY else r"[0-9]{2}:[0-9]{2}"
                    pattern += f"(?P<{slot}>{value})"
            patterns.append(re.compile(pattern))
        result.append((domain, patterns))
    return result


def validate(code, item):
    """Solve from the displayed quantities or the unchanged time interval."""
    messages = messages_of(item.text, system_lines_for(code))
    if (item.type != "lesson" or not messages or len(messages) not in (2, 4)
            or corpus_of(messages) != item.text):
        raise ValueError("invalid lesson layout")
    setup, question = messages[0]["content"].rsplit("\n", 1)
    final = messages[-2]["content"].split("\n")[-1]
    matches = [(d, s, q, m) for d, (story, s, q) in _grammar(code) if (m := story.fullmatch(setup))]
    if len(matches) != 1:
        raise ValueError("unrecognized situation")
    domain, step, query, story = matches[0]
    ask = query.fullmatch(final)
    if not ask:
        raise ValueError("question belongs to a different situation")
    if domain in CAPACITY:
        maximum, used, want = int(story["max"]), int(story["used"]), int(ask["want"])
        remaining = maximum - used
        if remaining < 0 or want < 1:
            raise ValueError("invalid capacity")
        intermediate = f"{remaining}."
        result = Language.load(code).answers["yes" if remaining >= want else "no"]
        key, change = (domain, maximum, want), used
    else:
        old, new, later = (_minutes(story[k]) for k in ("old", "new", "next"))
        if old >= later or old == new or new + (later - old) >= 24*60:
            raise ValueError("invalid schedule")
        intermediate = f"{abs(new-old)}."
        result = _clock(new + (later-old)) + "."
        key, change = (domain, old, later, abs(new-old)), new - old
    steps = len(messages) == 4
    if steps and (not step.fullmatch(question) or intermediate != messages[1]["content"]):
        raise ValueError("incorrect intermediate answer")
    if messages[-1]["content"] != result:
        raise ValueError("incorrect final answer")
    return key, change, steps, result


def validate_group(code, items):
    rows = [validate(code, item) for item in items]
    if (len(rows) != 4 or len({key for key, *_ in rows}) != 1
            or len({(change, steps) for _, change, steps, _ in rows}) != 4
            or len({change for _, change, *_ in rows}) != 2 or len({a for *_, a in rows}) != 2):
        raise ValueError("expected two outcomes, each with and without a hint")


def groups(code, seed):
    language = Language.load(code)
    held = reserved(code)
    for part, domains in DOMAINS.items():
        for domain in domains:
            principle = "capacity" if domain in CAPACITY else "schedule"
            candidates = [v for v in _candidates(domain) if _split(principle, *v) == part]
            chosen = random.Random(f"lessons/{domain}/{seed}").sample(candidates, PER_DOMAIN)
            layer = concepts.level_of(["number", "rule", "ask:how_many"])
            for index, values in enumerate(chosen):
                key = f"lesson:{domain}:" + "-".join(map(str, values))
                tags = {f"domain:{domain}", f"principle:{principle}"}
                items = []
                for fields, intermediate, result in _scenes(domain, values, index, language):
                    story, step, final = (s.format(**fields) for s in words(code)[domain])
                    for hint in ("", f"\n> {step}\n< {intermediate}"):
                        text = f"{story}{hint}\n> {final}\n< {result}"
                        items.append(Item("lesson", text=text, layer=layer, tags=tags,
                                          draw=f"{key}:{len(items)}"))
                if part != "probe" and any(held.shows(item) for item in items):
                    raise ValueError(f"{code}: reserved surface in {key}")
                validate_group(code, items)
                yield part, key, items
