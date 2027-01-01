"""Short local policies and the same principles applied in a different setting.

Each group crosses explicit and inferred policies, direction, incoming value,
an irrelevant page number and direct versus two-turn questions. A second
section can keep or reverse the source policy without changing any numbers.
"""
from functools import cache
from itertools import product
import random
import re
from string import Formatter

from nsm import concepts
from nsm.chat import corpus_of, messages_of, system_lines_for
from nsm.core import yamlio
from nsm.core.dialogue import reserved
from nsm.core.dialogue.words import CODES
from nsm.core.realize import LANGS, Language
from nsm.core.corpus import Item

DOMAINS = {"train": ("exam", "parcel", "museum", "tank"), "valid": ("race",), "probe": ("river",)}
PRINCIPLES = ("shift", "mark")
# Counts used with a plural noun have one form across all six languages.
VALUES = tuple(n for n in range(15, 91) if n % 10 in (0, 5, 6, 7, 8, 9))


@cache
def words(code):
    if code not in CODES:
        raise ValueError(code)
    data, = yamlio.loads((LANGS/code/"lessons.yaml").read_text("utf-8"))
    return data


def _axes(cross):
    return product(range(2), range(2), range(2), range(2), range(2), range(1+cross))


@cache
def _owners(principle, amount):
    """Keep (principle, parameter, input) in one split across domains and seeds.

    Shuffle each block of six to keep examples available on both sides
    of every threshold, including for the two smaller evaluation pools.
    """
    rng = random.Random(f"lesson-number-v1:{principle}:{amount}")
    parts = ["train"]*4 + ["valid", "probe"]
    return {value: part for i in range(0, len(VALUES), 6)
            for value, part in zip(VALUES[i:i+6], rng.sample(parts, 6), strict=True)}


def _build(code, seed, principle, source, target, variant):
    table = words(code)
    cross = source != target
    mode = "cross" if cross else "local"
    key = f"lesson:{mode}:{principle}:{source}:{target}:{variant}"
    rng = random.Random(f"{key}:{seed}")
    # Separate the old reading, both new readings and the two noncausal page numbers.
    owner = next(part for part, domains in DOMAINS.items() if target in domains)
    amount = rng.randint(2, 9) if principle == "shift" else rng.randint(34, 69)
    numbers = [n for n, part in _owners(principle, amount).items() if part == owner]
    if principle == "shift":
        example = rng.choice([n for n in numbers if 25 <= n <= 80])
        facts = rng.sample([n for n in numbers if abs(n-example) > 2*amount], 2)
    else:
        low = [n for n in numbers if n < amount]
        high = [n for n in numbers if n > amount]
        facts = [rng.choice(low), rng.choice(high)]
        side = (variant+DOMAINS[owner].index(target)) % 2
        example = rng.choice([n for n in (low, high)[side] if n not in facts])
    omit = {example, amount, *facts}
    if principle == "shift":
        omit.update(n+sign*amount for n in (example, *facts) for sign in (-1, 1))
    pages = rng.sample([n for n in range(12, 98) if n not in omit], 2)
    # Keep the wording fixed across interventions in a group.
    style = {k: rng.randrange(2) for k in ("rule", "fact", "page", "link", "ask", "step")}
    page_first = rng.randrange(2)
    tags = frozenset({f"lesson:{mode}", f"domain:{target}", f"source:{source}", f"principle:{principle}"})
    layer = concepts.level_of(["number", "rule", "ask:how_many" if principle == "shift" else "ask:yesno"])
    answers = Language.load(code).answers
    result = []
    for up, shown, index, page, steps, reverse in _axes(cross):
        value = facts[index]
        # The source policy is unchanged when only the link changes.
        if principle == "shift":
            sample = example+amount if up else example-amount
            rule = "change" if shown else "add" if up else "subtract"
        else:
            marked = example > amount if up else example < amount
            sample = None
            rule = ("hit" if marked else "miss") if shown else "above" if up else "below"
        lines = [table["rule"][rule][style["rule"]].format(
            s=table["labels"][source], k=amount, e=example, r=sample)]
        if cross:
            link = principle if reverse else "same"
            lines.append(table["link"][link][style["link"]].format(t=table["labels"][target]))
        lines.append(table["fact"][target][style["fact"]].format(v=value))
        lines.insert(0 if page_first else len(lines), table["page"][style["page"]].format(p=pages[page]))
        positive = up != reverse
        if principle == "shift":
            action = "add" if positive else "subtract"
            answer = f"{value+amount if positive else value-amount}."
        else:
            action = "above" if positive else "below"
            flag = value > amount if positive else value < amount
            answer = answers["yes" if flag else "no"]
        if steps:
            lines += ["> "+table["step"][principle][style["step"]],
                      "< "+table["answer"][action].format(k=amount)]
        lines += ["> "+table["ask"][principle][style["ask"]], "< "+answer]
        result.append(Item("lesson", layer=layer, text="\n".join(lines), tags=tags,
                           draw=f"{key}:{len(result)}"))
    return key, result


@cache
def _grammar(code, section):
    # Compile templates once. The reader sees no rule id, group key or answer.
    data = words(code)
    forms = data[section] if section != "page" else {"page": data["page"]}
    labels = "|".join(re.escape(s) for s in data["labels"].values())
    result = []
    for name, patterns in forms.items():
        for text in patterns:
            pieces = []
            for literal, slot, *_ in Formatter().parse(text):
                pieces.append(re.escape(literal))
                if slot:
                    pattern = labels if slot in ("s", "t") else "[0-9]+"
                    pieces.append(f"(?P<{slot}>{pattern})")
            result.append((name, re.compile("".join(pieces))))
    return result


def _parse(code, section, line):
    for name, pattern in _grammar(code, section):
        match = pattern.fullmatch(line)
        if match:
            return name, {k: int(v) if v.isdigit() else v for k, v in match.groupdict().items()}
    raise ValueError(f"{code}: unknown lesson {section}: {line}")


def _infer(rule, d):
    """Solve the rule from its words or the observed change or classification."""
    if rule in ("change", "add", "subtract"):
        delta = d["r"]-d["e"] if rule == "change" else d["k"]*(1 if rule == "add" else -1)
        if not delta:
            raise ValueError("zero adjustment")
        return "shift", delta, rule == "change"
    if rule in ("above", "below"):
        higher = rule == "above"
    else:
        if d["e"] == d["k"]:
            raise ValueError("example on the boundary")
        higher = (d["e"] > d["k"]) == (rule == "hit")
    return "mark", d["k"] if higher else -d["k"], rule in ("hit", "miss")


def validate(code, item):
    """Reconstruct and check all answers using only the serialized lesson."""
    data = words(code)
    messages = messages_of(item.text, system_lines_for(code))
    if (item.type != "lesson" or not messages or len(messages) not in (2, 4)
            or any(m["role"] != ("user", "assistant")[i % 2] for i, m in enumerate(messages))
            or corpus_of(messages) != item.text or any("\n" in m["content"] for m in messages[1:])):
        raise ValueError("expected one or two lesson turns")
    lines = messages[0]["content"].split("\n")[:-1]
    if len(lines) not in (3, 4):
        raise ValueError("invalid lesson layout")
    try:
        _, page = _parse(code, "page", lines[0])
        lines.pop(0)
    except ValueError:
        _, page = _parse(code, "page", lines.pop())
    rule, evidence = _parse(code, "rule", lines[0])
    task, signed, inferred = _infer(rule, evidence)
    target, fact = _parse(code, "fact", lines[-1])
    cross = evidence["s"] != data["labels"][target]
    if cross != (len(lines) == 3):
        raise ValueError("unlinked or repeated lesson domain")
    reverse = False
    if cross:
        link, dest = _parse(code, "link", lines[1])
        if dest["t"] != data["labels"][target] or link not in ("same", task):
            raise ValueError("wrong lesson link")
        reverse = link == task
    k = abs(signed)
    effective = -signed if reverse else signed
    if task == "shift":
        action = "add" if effective > 0 else "subtract"
        final = str(fact["v"]+effective)+"."
    else:
        action = "above" if effective > 0 else "below"
        if fact["v"] == k:
            raise ValueError("value on the boundary")
        accepted = (fact["v"]-k)*effective > 0
        final = Language.load(code).answers["yes" if accepted else "no"]
    steps = len(messages) == 4
    if steps:
        q = messages[0]["content"].split("\n")[-1]
        if q not in data["step"][task] or messages[1]["content"] != data["answer"][action].format(k=k):
            raise ValueError("incorrect intermediate lesson answer")
    if messages[-2]["content"].split("\n")[-1] not in data["ask"][task] or messages[-1]["content"] != final:
        raise ValueError("incorrect final lesson answer")
    return (task, evidence["s"], target, k, cross), (signed > 0, inferred, fact["v"], page["p"], steps, reverse)


def validate_group(code, items):
    """The same source and destination must cover a full factorial grid."""
    readings = [validate(code, item) for item in items]
    if len({key for key, _ in readings}) != 1:
        raise ValueError("mixed or empty lessons")
    key = readings[0][0]
    facts = sorted({bits[2] for _, bits in readings})
    pages = sorted({bits[3] for _, bits in readings})
    if len(facts) != 2 or len(pages) != 2 or (key[0] == "mark" and not facts[0] < key[3] < facts[1]):
        raise ValueError("missing lesson intervention")
    observed = {(u, e, facts.index(v), pages.index(p), s, r) for _, (u, e, v, p, s, r) in readings}
    if len(readings) != len(observed) or observed != set(_axes(key[-1])):
        raise ValueError("incomplete lesson group")


def groups(code, seed):
    """Source sections for a cross-domain link always come from training."""
    held = reserved(code)
    for part, domains in DOMAINS.items():
        for target in domains:
            sources = [d for d in DOMAINS["train"] if d != target]
            if part != "train":
                sources = random.Random(f"lessons:{seed}:{target}").sample(sources, 2)
            for task in PRINCIPLES:
                for i, source in enumerate([target, target, *sources]):
                    key, items = _build(code, seed, task, source, target, i)
                    if any(held.shows(item) for item in items):
                        raise ValueError(f"{code}: reserved surface in {key}")
                    validate_group(code, items)
                    yield part, key, items
