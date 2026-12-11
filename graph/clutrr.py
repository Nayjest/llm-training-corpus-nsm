"""Score the kernel on CLUTRR (Sinha et al., 2019): family relations along a chain of links.

    python clutrr.py DIR [--split test|train] [--limit N] [--fails K]

DIR is one of CLUTRR's data folders (data_089907f8, …) with *_train.csv and *_test.csv
files. Each row is a story about one family, a query (A, B) and a target: what B is to A.

The story's links are told as sentences, "Michael is Donald's father.", one per link
in the row's `story_edges` and `edge_types`: the graph version of CLUTRR, as systems
that reason over relations use it. The crowd-written story text is not read: its
test sentences are worded apart from the train ones (see REPORT.md).

The answers come from knowledge/kinship.kg; nothing here knows what a relation means.
A miss is 'both' when the links allow two relations, the target one of them: CLUTRR's
composition table then gives both, and the kernel says nothing rather than guess.
"""
from __future__ import annotations

import argparse
import ast
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg import KG  # noqa: E402

csv.field_size_limit(10 ** 8)


def rows(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def links(row) -> list[tuple[str, str, str]]:
    """(A, word, B): B is A's word. The names are the story's, in path order.

    `edge_types` names the links of the path from A to B. The noise tasks (2.x, 3.x,
    4.x) add links to the story text and to `story_edges`, with no type; zip leaves
    them out, so in this version those tasks are the path alone."""
    names = [p.split(":")[0] for p in row["genders"].split(",")]
    edges = ast.literal_eval(row["story_edges"])
    words = ast.literal_eval(row["edge_types"])
    return [(names[i], w, names[j]) for (i, j), w in zip(edges, words)]


def question(row) -> tuple[str, str]:
    a, b = ast.literal_eval(row["query"])
    return f"Who is {b} to {a}?", row["target"]


def relations(store, row) -> list[str]:
    """What the story makes B to A (more than one when it allows several)."""
    a, b = (x.lower() for x in ast.literal_eval(row["query"]))
    return sorted({args[2] for args, _ in store.query("kin", a, b, None)})


def score(kg: KG, path: Path, limit: int | None = None):
    """(right, asked, sentences not read, misses by kind, examples of misses)"""
    ok = n = unread = 0
    kinds, fails = defaultdict(int), []
    for i, row in enumerate(rows(path)):
        if limit is not None and i >= limit:
            break
        s = kg.story()
        told = [f"{b} is {a}'s {w}." for a, w, b in links(row)]
        for sentence in told:
            unread += kg.hear(s, sentence) is None
        q, target = question(row)
        got = kg.ask(q, s)
        n += 1
        if got == target:
            ok += 1
            continue
        rels = relations(s, row)
        kinds["both" if len(rels) > 1 else "none" if not rels else "wrong"] += 1
        fails.append((told, q, target, got, rels))
    return ok, n, unread, kinds, fails


def order(path: Path) -> float:
    """1.10_test.csv after 1.9_test.csv"""
    return float(path.name.split("_")[0].split(",")[-1].split(".")[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--split", default="test", choices=("test", "train"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fails", type=int, default=2)
    args = ap.parse_args()
    kg = KG()
    total = defaultdict(int)
    for path in sorted(args.dir.glob(f"*_{args.split}.csv"), key=order):
        t0 = time.time()
        ok, n, unread, kinds, fails = score(kg, path, args.limit)
        for k, v in (("ok", ok), ("n", n), *kinds.items()):
            total[k] += v
        print(f"{path.name:20} {ok:5}/{n:<5} = {100 * ok / max(n, 1):6.2f}%   "
              f"misses {dict(kinds) or '-'}   unread {unread}   {time.time() - t0:.1f}s")
        for told, q, target, got, rels in fails[:args.fails]:
            print("     ", " ".join(told))
            print(f"      {q}  want {target}, got {got}; the story allows {'/'.join(rels) or 'nothing'}")
    decided = total["n"] - total["both"]
    print(f"all {total['ok']}/{total['n']} = {100 * total['ok'] / max(total['n'], 1):.2f}%;   "
          f"of the {decided} the links decide: {total['ok']}/{decided} = {100 * total['ok'] / max(decided, 1):.2f}%;   "
          f"two relations allowed: {total['both']}")


if __name__ == "__main__":
    main()
