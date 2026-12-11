"""Check the L0.5 draft and measure what it would compress.

    python tools/l05.py            # word check and the ranking table
    python tools/l05.py --lines ID # the card lines an operator matches

Reads docs/proposals/l0.5.yaml. Every explication line must pass the
word check of the concept cards (primes, function words, no braces).
`pattern` is searched in every explication line of nsm/concepts/; the
counts say how many cards, and on which levels, already spell the
operator out in primes. Nothing in the corpus reads this file.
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


def main(argv: list[str]) -> int:
    concepts = loaded()
    ops = yamlio.loads(DRAFT.read_text("utf-8"))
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
    print(f"{'id':16} {'grp':3} {'lines':>5} {'cards':>5} {'L1':>4} {'L2+':>4} pow")
    for op, n, cards, per in sorted(rows, key=lambda r: -len(r[2])):
        print(f"{op['id']:16} {op['group']:3} {n:5} {len(cards):5} {per[1]:4} "
              f"{sum(v for k, v in per.items() if k > 1):4} {op['power']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
