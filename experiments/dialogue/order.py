"""Cross the direction of a gift with both question orders on identical unseen holdings."""
import argparse
from itertools import islice
import json
from pathlib import Path
import random

from nsm.core.dialogue import CODES, Case, held, replay, safe
from nsm.core.dialogue.scenes import COUNTS
from nsm.core.dialogue.words import name_slots, surface, words
from nsm.core.realize import Language


def scenes(code, seed):
    names = Language.load(code).names
    rng = random.Random(f"dialogue-order:{code}:{seed}")
    seen = set()
    while True:
        for _ in range(5000):
            x, y = rng.choices(COUNTS, k=2)
            if rng.randrange(3) == 0:
                y = x
            z = rng.randint(2, min(x, y)-1)
            item = rng.randrange(8)
            key = ("transfer", item, min(x, y), max(x, y), z)
            if key in seen or not held(key) or abs(x-y) == 2*z:
                continue
            seen.add(key)
            a = rng.choice(names)
            b = rng.choice([n for n in names if n["gender"] != a["gender"]])
            fixed = dict(goods=words(code)["goods"][item], x=x, y=y, z=z)
            intro = surface(code, "stock", rng, **name_slots(a, b, 0, a), **fixed)
            who = surface(code, "richer", rng, **fixed)
            how_many = [surface(code, "now", rng, **name_slots(a, b, 0, p), **fixed) for p in (a, b)]
            group = []
            style = rng.getrandbits(64)
            for giver, person in enumerate((a, b)):
                change = surface(code, "give_"+person["gender"], random.Random(style),
                                 **name_slots(a, b, giver, a), **fixed)
                amounts = [x-z, y+z] if not giver else [x+z, y-z]
                richer = (a if amounts[0] > amounts[1] else b)["name"]
                first = (intro + " " + change + "\n" + who, richer + ".")
                both = [(q, f"{n}.") for q, n in zip(how_many, amounts)]
                for order in (both, both[::-1]):
                    turns = (first, *order)
                    replies, frames = replay.read(code, [q for q, _ in turns])
                    if replies != [r for _, r in turns]:
                        raise ValueError(turns)
                    group.append(Case(code, "order", key, turns, 2, frames, ""))
            if all(map(safe, group)):
                yield group
                break
        else:
            raise ValueError(f"exhausted {code} order scenes")


def pairs(group):
    # Within each pair, the question and its position stay fixed. Present each
    # query once first and once second, with gold history up to that query.
    for left, right in zip(group[:2], group[2:], strict=True):
        for i, op in enumerate(("order_first", "order_second"), 1):
            yield [dict(case.record(), focus=i, operation=op) for case in (left, right)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--each", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1733)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        for code in CODES:
            for group in islice(scenes(code, args.seed), args.each):
                for pair in pairs(group):
                    print(json.dumps(pair, ensure_ascii=False), file=out)
            print(code, args.each, "scenes", flush=True)


if __name__ == "__main__":
    main()
