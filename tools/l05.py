"""Check the L0.5 draft and measure what it would compress.

    python tools/l05.py            # word check and the ranking table
    python tools/l05.py --lines ID # the card lines an operator matches
    python tools/l05.py --tree ID  # an operator, its parts, down to the primes
    python tools/l05.py --hints    # operators an explication spells out but does not list in `uses`
    python tools/l05.py --levels   # cards and operators on one scale of size (proposal §10)

Reads docs/proposals/l0.5.yaml. Every explication line must pass the
word check of the concept cards (primes, function words, no braces).
`pattern` is searched in every explication line of nsm/concepts/; the
counts say how many cards, and on which levels, already spell the
operator out in primes. `uses` names the operators an explication is
built from, so an operator's sub-level is computed as a card's level
is: L0.1 when it uses none, else 0.1 more than the highest it uses.
Nothing in the corpus reads this file.

`--levels` puts cards and operators on one scale. The size of an item
is the count of prime words in its explication plus those of every
card or operator it names, each counted once, down to the primes. Each
current level has a median size; an item's band is the level whose
median is nearest. Its proposed level is the larger of its band and the
proposed level of anything it names: never below what it needs, but no
longer one level above each step of a chain. Operators that use none
stay L0.5.
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nsm.concepts import CONTRACTIONS, MOLECULE, WORD, Concepts, loaded  # noqa: E402
from nsm.core import yamlio  # noqa: E402

DRAFT = ROOT / "docs" / "proposals" / "l0.5.yaml"


def sublevels(ops: list[dict]) -> tuple[dict[str, int], list[str]]:
    """Depth of each operator: 1 with no `uses`, else 1 + the deepest used."""
    by = {op["id"]: op for op in ops}
    depth: dict[str, int] = {}
    errors: list[str] = []

    def visit(oid: str, path: list[str]) -> int:
        if oid in depth:
            return depth[oid]
        if oid in path:
            errors.append("a cycle: " + " → ".join(path + [oid]))
            return 0
        deepest = 0
        for used in by[oid].get("uses", []):
            if used not in by:
                errors.append(f"{oid} uses {used}, which is not an operator")
                continue
            deepest = max(deepest, visit(used, path + [oid]))
        depth[oid] = deepest + 1
        return depth[oid]

    for op in ops:
        visit(op["id"], [])
    return depth, errors


def tree(by: dict[str, dict], oid: str, depth: dict[str, int], indent: str = "") -> None:
    op = by[oid]
    print(f"{indent}{oid} (L0.{depth[oid]}): " + " / ".join(op["explication"]))
    for used in op.get("uses", []):
        tree(by, used, depth, indent + "    ")


def prime_words(concepts: Concepts, lines: list[str], function: set[str]) -> int:
    """Prime words (exponents and phrases, not function words) in lines."""
    count = 0
    for line in lines:
        text = MOLECULE.sub(" ", line.lower())
        for short, full in CONTRACTIONS:
            text = text.replace(short, full)
        for phrase in concepts.phrases:
            pattern = rf"\b{re.escape(phrase)}\b"
            count += len(re.findall(pattern, text))
            text = re.sub(pattern, " ", text)
        count += sum(1 for word in WORD.findall(text) if word not in function)
    return count


def levels(concepts: Concepts, ops: list[dict]) -> None:
    english = yamlio.loads((ROOT / "nsm" / "concepts" / "english.yaml").read_text("utf-8"))
    function = {w for record in english for w in record.get("function", [])}
    names: dict[str, tuple[str, ...]] = {}       # item → items it names
    own: dict[str, int] = {}
    for cid, card in concepts.cards.items():
        if not card.draft:
            names[cid] = tuple(m for m in card.needs if m in concepts.cards)
            own[cid] = prime_words(concepts, list(card.explication), function)
    for op in ops:
        key = "op:" + op["id"]
        names[key] = tuple("op:" + u for u in op.get("uses", []))
        own[key] = prime_words(concepts, op["explication"], function)

    def size(item: str) -> int:
        seen, stack = set(), [item]
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                stack.extend(names[x])
        return sum(own[x] for x in seen)

    sizes = {item: size(item) for item in names}
    by_level = defaultdict(list)
    for cid in names:
        if not cid.startswith("op:"):
            by_level[concepts.levels[cid]].append(sizes[cid])
    median = {k: statistics.median(v) for k, v in by_level.items() if len(v) >= 3}
    steps = sorted(median)

    def band(n: float) -> int:
        for low, high in zip(steps, steps[1:]):
            if n < (median[low] + median[high]) / 2:
                return low
        return steps[-1]

    new: dict[str, float] = {}

    def place(item: str) -> float:
        if item not in new:
            parts = [place(x) for x in names[item]]
            if (item.startswith("op:") and all(p == 0.5 for p in parts)
                    and sizes[item] <= median[steps[0]]):
                new[item] = 0.5
            else:
                new[item] = max([band(sizes[item]), *parts])
        return new[item]

    for item in names:
        place(item)
    print("median size per current level: " + ", ".join(f"L{k} {median[k]:g}" for k in steps))
    cards = [c for c in names if not c.startswith("op:")]
    old_count = Counter(concepts.levels[c] for c in cards)
    new_count = Counter(new[c] for c in cards)
    print("\ncards per level, now → proposed:")
    for k in sorted(set(old_count) | set(new_count)):
        print(f"  L{k}: {old_count[k]:3} → {new_count[k]:3}")
    moves = Counter((concepts.levels[c], new[c]) for c in cards)
    print(f"\ncards that keep their level: {sum(v for (a, b), v in moves.items() if a == b)} of {len(cards)}")
    print("moves (now → proposed: cards):")
    for (a, b), v in sorted(moves.items()):
        if a != b:
            shown = sorted((c for c in cards if concepts.levels[c] == a and new[c] == b),
                           key=lambda c: -sizes[c])
            print(f"  L{a} → L{b:g}: {v:3}  " + ", ".join(shown[:10]) + (" …" if v > 10 else ""))
    lemmas = sum(len(concepts.cards[c].lexicon) for c in cards if new[c] != concepts.levels[c])
    print(f"Ukrainian lemmas whose layer would change: {lemmas}")
    print("\noperators, proposed level (sub-level, size):")
    groups = defaultdict(list)
    for op in ops:
        key = "op:" + op["id"]
        groups[new[key]].append(f"{op['id']} ({sizes[key]})")
    for k in sorted(groups):
        print(f"  L{k:g}: " + ", ".join(groups[k]))


def main(argv: list[str]) -> int:
    concepts = loaded()
    ops = yamlio.loads(DRAFT.read_text("utf-8"))
    depth, errors = sublevels(ops)
    for error in errors:
        print(error)
    if errors:
        return 1
    if argv and argv[0] == "--hints":
        for op in ops:
            text = " / ".join(op["explication"])
            found = [o["id"] for o in ops if o["id"] != op["id"] and o["id"] not in op.get("uses", [])
                     and re.search(o["pattern"], text, re.I)]
            if found:
                print(f"{op['id']} (L0.{depth[op['id']]}): {', '.join(found)}")
        return 0
    if argv and argv[0] == "--levels":
        levels(concepts, ops)
        return 0
    if len(argv) > 1 and argv[0] == "--tree":
        tree({op["id"]: op for op in ops}, argv[1], depth)
        return 0
    lines = [(cid, line) for cid, card in concepts.cards.items() for line in card.explication]
    bad = 0
    rows = []
    for op in ops:
        for line in op["explication"]:
            if "{" in line:
                print(f"{op['id']}: a molecule in «{line}»"); bad += 1
            out = concepts.outside(line.replace("“…”", "").replace("…", ""))
            if out:
                print(f"{op['id']}: not a prime: {out} in «{line}»"); bad += 1
        rx = re.compile(op["pattern"], re.I)
        hits = [(cid, line) for cid, line in lines if rx.search(line)]
        cards = {cid for cid, _ in hits}
        per = Counter(concepts.levels[c] for c in cards)
        rows.append((op, len(hits), cards, per))
        if len(argv) > 1 and argv[0] == "--lines" and argv[1] == op["id"]:
            for cid, line in hits:
                print(f"  L{concepts.levels[cid]} {cid}: {line}")
    if bad:
        print(f"{bad} lines fail"); return 1
    if argv:
        return 0
    total = len(concepts.cards)
    print(f"{len(ops)} operators, {len(lines)} card lines, {total} cards\n")
    print("operators per sub-level:", ", ".join(
        f"L0.{k} {v}" for k, v in sorted(Counter(depth.values()).items())), "\n")
    print(f"{'id':16} {'lvl':5} {'grp':3} {'lines':>5} {'cards':>5} {'L1':>4} {'L2+':>4} pow  uses")
    for op, n, cards, per in sorted(rows, key=lambda r: (depth[r[0]["id"]], -len(r[2]))):
        print(f"{op['id']:16} L0.{depth[op['id']]:<2} {op['group']:3} {n:5} {len(cards):5} {per[1]:4} "
              f"{sum(v for k, v in per.items() if k > 1):4} {op['power']:3}  {', '.join(op.get('uses', []))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
