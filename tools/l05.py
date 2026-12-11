"""Check the L0.5 draft and measure what it would compress.

    python tools/l05.py            # word check and the ranking table
    python tools/l05.py --lines ID # the card lines an operator matches
    python tools/l05.py --tree ID  # an operator, its parts, down to the primes
    python tools/l05.py --hints    # operators an explication spells out but does not list in `uses`

Reads docs/proposals/l0.5.yaml. Every explication line must pass the
word check of the concept cards (primes, function words, no braces).
`pattern` is searched in every explication line of nsm/concepts/; the
counts say how many cards, and on which levels, already spell the
operator out in primes. `uses` names the operators an explication is
built from, so an operator's sub-level is computed as a card's level
is: L0.1 when it uses none, else 0.1 more than the highest it uses.
Nothing in the corpus reads this file.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nsm.concepts import loaded  # noqa: E402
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
