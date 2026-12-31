"""Export mixed-form practice as ordinary NSM first turns and multi-turn chats."""

import argparse
from collections import Counter
import json
from itertools import islice
from pathlib import Path

from nsm.core.contrast.dependency import practice
from nsm.core.contrast.surface import CODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--each", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.each <= 0 or args.each % 3:
        parser.error("use complete triples of families for a balanced export")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as dest:
        for code in CODES:
            counts = Counter()
            for variant, cases in islice(practice(code, args.seed), args.each):
                for case in cases:
                    counts[variant] += 1
                    print(json.dumps({**case.record(), "form": variant}, ensure_ascii=False), file=dest)
            print(code, dict(counts))


if __name__ == "__main__":
    main()
