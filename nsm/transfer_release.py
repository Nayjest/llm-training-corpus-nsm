"""A small static sample of the same families used by the online chat streams.

A release caller must keep or discard each group whole and honor its split.
Tags identify the generator cell. Neither keys nor tags enter the chat text.
"""
from collections import Counter, defaultdict
from itertools import islice

from nsm import concepts
from nsm.chat import messages_of, system_lines_for
from nsm.core import contrast, dialogue
from nsm.core.contrast import binding, dependency, journal, panels
from nsm.core.contrast.world import Family
from nsm.core.corpus import Item
from nsm.core.dialogue import replay
from nsm.core.dialogue.split import family, held, transfer_key

DIALOGUES = {"train": 128, "valid": 4, "probe": 4}
# About 150 chats per ordinary domain. Dependency needs a full 32-family
# cycle to cross each event form with every explicit rule and prior round.
FAMILIES = {"transfer": 4, "visit": 8, "space": 6, "circuit": 8, "belief": 6,
            "domino": 12, "logic": 6, "dependency": 32, "journal": 8}
DOMAINS = (*contrast.DOMAINS, "journal", *panels.PLANS, *binding.TASKS)
SCENES = {"series": ("number", "rule"), "words": ("say", "before", "after"),
          "week": ("week", "tomorrow"), "trains": ("train", "minute", "number"),
          "route": ("route", "move"), "transfer": ("give", "number", "ask:how_many")}
ACTIONS = {"translate": ("language", "translate"), "what_if": ("ask:would",),
           "recall": ("remember",), "time": ("before", "after")}


def validate(code, item):
    """Check a released text from its visible turns alone, without relying on tags."""
    messages = messages_of(item.text, system_lines_for(code))
    if not messages or len(messages) % 2:
        raise ValueError(f"{item.type}: incomplete chat")
    if item.type == "contrast":
        contrast.validate(code, messages)
    elif item.type == "dialogue":
        if len(messages) < 4 or any(m["role"] != ("user", "assistant")[i % 2]
                                     for i, m in enumerate(messages)):
            raise ValueError("expected a multi-turn dialogue")
        expected = replay.answers(code, [m["content"] for m in messages[::2]])
        if expected != [m["content"] for m in messages[1::2]]:
            raise ValueError("incorrect dialogue reply")
    else:
        raise ValueError(item.type)


def _group(code, kind, cell, identity, cases):
    tag = f"{kind}:{cell}"
    key = f"{tag}:{identity}"
    items = []
    for i, case in enumerate(cases):
        if kind == "dialogue":
            layer = concepts.level_of((*SCENES[case.scene[0]], *ACTIONS.get(cell, ())))
        else:
            layer = case.topics[1]
        item = Item(kind, layer=layer, text=case.text, tags=frozenset({tag}), draw=f"{key}:{i}")
        # Both core streams already solve the rendered questions on every draw.
        # Check that release serialization keeps all terms of the dialogue.
        if messages_of(item.text, system_lines_for(code)) != case.messages:
            raise ValueError(f"lossy chat: {item.draw}")
        items.append(item)
    return key, items


def _owner(scene):
    # The dialogue stream uses a different train/held hash from ordinary
    # contrast domains. A gift has the identical id and split in both streams.
    identity = Family(family(scene), {}, ()).id
    part = "train"
    if held(scene):
        part = "valid" if int(identity[-2:], 16) % 2 else "probe"
    return part, identity


def _dialogues(code, seed, op):
    # Group repeated series windows and weekdays by their structural key.
    # Ask the generator for an independent held-out stream, including its
    # held-out focus wording and its checks for translated answers.
    grouped = defaultdict(list)
    counts = Counter()
    seen = set()
    for testing in (False, True):
        targets = ("valid", "probe") if testing else ("train",)
        source = dialogue.stream(code, op, seed, testing=testing)
        for case in islice(source, 4096):
            part, identity = _owner(case.scene)
            if part not in targets:
                raise ValueError(f"dialogue stream changed owners: {op}/{part}")
            if counts[part] == DIALOGUES[part] or case.text in seen:
                continue
            if testing and op == "what_if":
                # The core generator keeps a substituted quantity on the held
                # side. Also keep it on this side of the valid/probe boundary.
                question = case.turns[case.focus][0]
                key, slots, _ = replay.parse(code, replay.requests(code, "stock"), question)
                if key == "instead":
                    alternate = transfer_key(*case.scene[1:3], int(slots["n"]))
                    if _owner(alternate)[0] != part:
                        continue
            grouped[part, identity].append(case)
            seen.add(case.text)
            counts[part] += 1
            if all(counts[p] == DIALOGUES[p] for p in targets):
                break
        else:
            raise ValueError(f"insufficient dialogue draws: {code}/{op}/{targets}")
    for (part, identity), cases in grouped.items():
        yield part, *_group(code, "dialogue", op, identity, cases)


def _count(domain, part):
    if domain == panels.HELD:
        return int(part == "probe")
    if part != "train":
        return len(dependency.schedule(part)) if domain == "dependency" else 1
    if domain in panels.TRAIN:
        return panels.quota(domain)//3
    if domain in binding.TASKS:
        return binding.quota(domain)
    return FAMILIES[domain]


def _batches(code, domain, seed, part):
    if domain in panels.PLANS:
        return panels.batches(code, domain, seed, part)
    if domain in binding.TASKS:
        return binding.batches(code, domain, seed, part)
    if domain == "journal":
        return journal.journals(code, seed, part)
    return contrast.stream(code, domain, seed, part)


def groups(code, seed):
    """Yield (split, group key, items) for the release, in deterministic order."""
    seed = f"transfer-release-v1:{seed}"
    for op in dialogue.OPS:
        yield from _dialogues(code, seed, op)
    for part in contrast.SPLITS:
        for domain in DOMAINS:
            target = _count(domain, part)
            if not target:
                continue
            seen = set()
            for batch in _batches(code, domain, seed, part):
                # Multiple journal continuations can share the same root.
                group = batch.family
                if group.id in seen:
                    continue
                if group.split != part or group.key[0] != domain:
                    raise ValueError(f"wrong family for {domain}/{part}: {group.key}")
                seen.add(group.id)
                yield part, *_group(code, "contrast", domain, group.id, batch.cases)
                if len(seen) == target:
                    break
            else:
                raise ValueError(f"insufficient families: {code}/{domain}/{part}")
