"""Score the kernel on ToMi (Le et al., 2019): who believes what, after who saw what.

    python tomi.py DIR [--split test] [--limit N] [--fails K]

DIR holds ToMi's files: <prefix>_<split>.txt and .trace (the repository's
tomi_balanced_story_types.zip has fb_all_train/val/test). The .txt files are in the
bAbI format (see babi.py). Each question has a line in the .trace file that names its
type (reality, memory, first_order_0_tom, second_order_1_no_tom, ...) and the type of
its story (true_belief, false_belief, second_order_false_belief); scores are given by
both. The answers come from knowledge/minds.kg and time.kg; nothing here knows what a
sentence means.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from babi import stories  # noqa: E402
from kg import KG  # noqa: E402


def kind(question_type: str) -> str:
    """first_order_1_tom -> first order, tom"""
    q = question_type
    if q.startswith(("first_order", "second_order")):
        order = q.split("_")[0]
        return f"{order} order, {'false belief' if q.endswith('_tom') and not q.endswith('no_tom') else 'true belief'}"
    return q


def score(kg: KG, txt: Path, trace: Path, limit: int | None = None):
    traces = [line.strip().split(",") for line in trace.read_text(encoding="utf-8").splitlines()]
    by = defaultdict(lambda: [0, 0])
    fails = defaultdict(list)
    unread = 0
    i = 0
    for n, story in enumerate(stories(txt.read_text(encoding="utf-8"))):
        if limit is not None and n >= limit:
            break
        s = kg.story()
        for line, answer in story:
            got = kg.hear(s, line)
            if answer is None:
                unread += got is None
                continue
            qtype, stype = traces[i][-2], traces[i][-1]
            i += 1
            ok = got is not None and got.lower() == answer.lower()
            for key in (("question", kind(qtype)), ("story", stype), ("all", "all")):
                by[key][0] += ok
                by[key][1] += 1
            if not ok:
                fails[kind(qtype)].append((story, line, answer, got, traces[i - 1]))
    return by, fails, unread


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, help="stories")
    ap.add_argument("--fails", type=int, default=0, help="failed questions to show per type")
    args = ap.parse_args()
    txt = next(args.dir.glob(f"*{args.split}.txt"))
    kg = KG()
    t0 = time.perf_counter()
    by, fails, unread = score(kg, txt, txt.with_suffix(".trace"), args.limit)
    print(f"{txt.name}: {time.perf_counter() - t0:.1f}s, unread sentences: {unread}")
    for group in ("question", "story", "all"):
        for (g, name), (right, total) in sorted(by.items()):
            if g == group:
                print(f"  {group:9} {name:32} {right:>5}/{total:<5} {100 * right / total:5.1f}%")
    for name, fs in fails.items():
        for story, line, answer, got, _ in fs[: args.fails]:
            print(f"\n--- {name}: {line}  want {answer!r}, got {got!r}")
            for sentence, a in story:
                print(f"      {sentence}{'   -> ' + a if a else ''}")
                if sentence == line:
                    break


if __name__ == "__main__":
    main()
