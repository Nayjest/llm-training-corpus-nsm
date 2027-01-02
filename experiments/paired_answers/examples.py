"""Fresh English waiting lists. A group has two prompts that change and two that agree."""
from __future__ import annotations

import random

from nsm import booking, booking_text
from nsm.core.realize import Language


def stream(seed):
    lang = Language.load("en")
    labels = [lang.answers[k] for k in ("no", "yes")]
    for pair in booking.pairs(seed, 320):
        family, axis, _, (_, control) = pair
        if control[0] == "free":
            continue
        rows = booking_text.render("en", pair, seed)
        booking_text.check("en", rows)
        # Each question becomes an independent record in the release.
        items = [(body + "\n> " + turns[j][0] + "\n<", labels.index(turns[j][1]))
                 for j in (0, 1) for body, turns in rows]
        yield family.split, family.id, axis, items


def examples(steps, batch, seed, held=512):
    """Reuse the same held sets across model seeds. Draw each training group once."""
    sets = {"train": [], "valid": [], "probe": []}
    sizes = dict(train=steps * batch, valid=held, probe=held)
    owners, prompts = {}, set()
    for parts, base in [(("valid", "probe"), 10000), (("train",), 20000 + 1000 * seed)]:
        for i in range(1000):
            for split, key, axis, items in stream(base + i):
                if split not in parts or len(sets[split]) == sizes[split]:
                    continue
                if owners.setdefault(key, split) != split:
                    raise ValueError("event pattern crosses splits")
                texts = {q for q, _ in items}
                if len(texts) != 4 or prompts.intersection(texts):
                    continue
                prompts.update(texts)
                sets[split].append((axis, items))
            if all(len(sets[s]) == sizes[s] for s in parts):
                break
        else:
            raise ValueError("insufficient unique examples")
    random.Random(seed).shuffle(sets["train"])
    return sets
