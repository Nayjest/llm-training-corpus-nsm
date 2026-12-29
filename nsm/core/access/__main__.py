"""Write fresh checked datasets and the inventory behind every denominator."""

import argparse
from pathlib import Path

from nsm.core.realize import Language
from .audit import audit, combine, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--lang", choices=Language.available(), action="append")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full", action="store_true", help="audit all candidates outside the release mix")
    parser.add_argument("--budget", type=int, default=32768, help="train rows per language, 0 for all")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("negative sample size")
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for code in args.lang or Language.available():
        result = audit(Language.load(code), args.seed, args.out / code, args.budget, args.full)
        results.append(result)
        print(code, result["records"], result["coverage"], result["sample"], flush=True)
    combine(args.out, results)
    save(args.out / "summary.json", results)


if __name__ == "__main__":
    main()
