"""Rotate access questions in the main corpus, under each language's fixed token budget."""

from collections import Counter, defaultdict
import hashlib
import json
import random

from training import access_pool, common, data

CYCLE = 10


def prompt(text):
    return text.partition("\n< ")[0]


def inventory(code, pin, fixed, other):
    """Block a held prompt even when training would give a different correct answer."""
    excluded = {prompt(text) for part in ("valid", "probe") for text in common.records(code, part)}
    train = {}
    with access_pool.ensure(code, pin).open(encoding="utf-8") as file:
        for line in file:
            part, expand, level, op, _, _, text = json.loads(line)
            if part == "train":
                train[text] = expand, level, op
            else:
                excluded.add(prompt(text))
    if any(r.text not in train for r in fixed):
        raise ValueError(f"{code}: release access records missing from the training inventory")
    base = {r.text for r in fixed if prompt(r.text) not in excluded}
    extra = {text: level for text, (expand, level, _) in train.items()
             if expand and text not in base and text not in other and prompt(text) not in excluded}
    definitions = {text for text, (_, _, op) in train.items() if op in ("define", "recognize")}
    if definitions.difference(base, extra):
        raise ValueError(f"{code}: access rotation would lose definitions or recognition questions")
    return base, extra, definitions


def distribute(base, extra, seed, cycle):
    """Deal distinct answers to different epochs. Rotate overflow across cycles."""
    groups = defaultdict(list)
    for r in extra:
        groups[prompt(r.text)].append(r)
    anchors = {prompt(r.text): r for r in base}
    if len(anchors) != len(base):
        raise ValueError("access needs one fixed answer per prompt")
    keys = list(dict.fromkeys([*anchors, *groups]))
    random.Random(f"access:{seed}:{cycle}").shuffle(keys)
    plan = [[] for _ in range(CYCLE)]
    index = 0
    for key in keys:
        group = groups[key]
        room = CYCLE - int(key in anchors)
        if group:
            random.Random(f"answers:{seed}:{key}").shuffle(group)
            start = cycle * room % len(group)
            group = (group[start:] + group[:start])[:room]
        if key in anchors:
            group.insert(0, anchors[key])
        for r in group:
            plan[index].append(r)
            index = (index + 1) % CYCLE
    return plan


def costs(rows, tok, layouts, seed, epoch):
    if not layouts:
        return [r.size for r in rows]
    drawn = [data.layout_of(r, seed, epoch, layouts) for r in rows]
    data.encode_variants(rows, tok, drawn)
    return [len(data.variant(r, tok, layout)[0]) + 1 for r, layout in zip(rows, drawn)]


class Rotation:
    """Build a cycle once. Step planning, packing and resume can request epochs in any order."""

    def __init__(self, code, pin, fit, tok, context, seed, layouts, *, smoke=False):
        self.code, self.tok, self.context = code, tok, context
        self.seed, self.layouts = seed, layouts
        fixed = [r for r in fit if r.lang == code and r.type == "access"]
        other = {r.text for r in fit if r.lang == code and r.type != "access"}
        self.safe, extra, definitions = inventory(code, pin, fixed, other)
        stride = 50 if smoke else 1
        self.fixed = fixed[::stride]
        texts = [r.text for r in self.fixed if r.text in self.safe]
        rows = data.encode(tok, code, "access", texts=texts + list(extra)[::stride])
        for r in rows:
            r.type = "access"
            r.level = extra.get(r.text, 0)
        levels = {r.text: r.level for r in self.fixed}
        self.base = rows[:len(texts)]
        for r in self.base:
            r.level = levels[r.text]
        self.extra = data.fitting(rows[len(texts):], context)
        self.required = definitions if not smoke else set()
        self.meta = dict(pool=pin, fixed=len(self.fixed), safe=len(self.base), extra=len(self.extra),
                         definitions=len(self.required), epochs=[])
        self.epochs = []

    def cycle(self):
        start = len(self.epochs)
        plan = distribute(self.base, self.extra, self.seed, start // CYCLE)
        missing = self.required.difference(r.text for rows in plan for r in rows)
        if missing:
            raise ValueError(f"{self.code}: {len(missing)} access definitions or recognition tasks lost")
        count = Counter()
        for e, mandatory in enumerate(plan, start):
            def sizes(rows):
                return costs(rows, self.tok, self.layouts, self.seed, e)

            budget = sum(n for n in sizes(self.fixed) if n < self.context)
            taken = {prompt(r.text) for r in mandatory}
            fill = [r for r in self.base if prompt(r.text) not in taken]
            random.Random(f"replay:{self.seed}:{e}:{self.code}").shuffle(fill)
            fill.sort(key=lambda r: count[r.index])
            rows = []
            free = budget
            candidates = mandatory + fill
            for i, (r, size) in enumerate(zip(candidates, sizes(candidates), strict=True)):
                if size >= self.context or size > free or len(rows) >= len(self.fixed):
                    if i < len(mandatory):
                        raise ValueError(f"{self.code}: required access rows exceed context or epoch budget")
                    continue
                rows.append(r)
                free -= size
                if i >= len(mandatory):
                    count[r.index] += 1
            self.epochs.append(rows)
            digest = hashlib.sha256("\0".join(r.text for r in rows).encode()).hexdigest()
            self.meta["epochs"].append(dict(records=len(rows), mandatory=len(mandatory),
                                            tokens=budget - free, budget=budget, sha256=digest))

    def epoch(self, e):
        while len(self.epochs) <= e:
            self.cycle()
        return self.epochs[e]

    def report(self, epochs):
        return {**self.meta, "epochs": self.meta["epochs"][:epochs],
                "unique": len({r.index for rows in self.epochs[:epochs] for r in rows})}
