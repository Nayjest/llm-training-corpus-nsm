"""Export fresh dialogues or fixed paired probes without a training stack."""
import argparse
from itertools import islice
import json
from pathlib import Path

from . import CODES, OPS, stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--each", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--lang", choices=CODES, nargs="+", default=CODES)
    parser.add_argument("--op", choices=OPS, nargs="+", default=OPS)
    parser.add_argument("--probe", action="store_true", help="held scenes and wordings, in contrast pairs")
    args = parser.parse_args()
    if args.each < 1:
        parser.error("--each must be positive")
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        for code in args.lang:
            for op in args.op:
                cases = stream(code, op, args.seed, testing=args.probe, contrast=args.probe)
                for case in islice(cases, args.each):
                    obj = [c.record() for c in case] if args.probe else case.record()
                    print(json.dumps(obj, ensure_ascii=False), file=out)
                print(code, op, args.each, flush=True)


if __name__ == "__main__":
    main()
