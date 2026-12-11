"""Score the kernel on stories in the bAbI format (Weston et al., 2015).

    python babi.py FILE_OR_DIR ...  [--limit N] [--fails K]

A bAbI file has numbered lines; numbering starts again at 1 for a new story:

    1 Mary moved to the bathroom.
    2 John went to the hallway.
    3 Where is Mary? 	bathroom	1

A question line has the question, the answer and the supporting line numbers, separated
by tabs. Each story is heard sentence by sentence (KG.hear) and each question is answered
as of the moment it is asked. The answers come from knowledge/time.kg, stories.kg and
english_stories.kg; nothing here knows what a sentence means.

The tasks are scored by file name (qa1_..., qa2_...). An answer is right when it equals
the given one, letter case aside.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg import KG  # noqa: E402


def stories(text: str):
    """Each story as a list of (sentence, None) and (question, answer)."""
    story: list = []
    for line in text.splitlines():
        if not line.strip():
            continue
        num, _, rest = line.strip().partition(" ")
        if num == "1" and story:
            yield story
            story = []
        if "\t" in rest:
            question, answer, *_ = rest.split("\t")
            story.append((question.strip(), answer.strip()))
        else:
            story.append((rest.strip(), None))
    if story:
        yield story


def run(kg: KG, text: str, limit: int | None = None):
    """(right, asked, unread sentences, fails) over the stories of a file."""
    right = asked = 0
    unread: dict = defaultdict(int)
    fails = []
    for n, story in enumerate(stories(text)):
        if limit is not None and n >= limit:
            break
        s = kg.story()
        for i, (line, answer) in enumerate(story):
            got = kg.hear(s, line)
            if answer is None:
                if got is None:
                    unread[line] += 1
                continue
            asked += 1
            if got is not None and got.lower() == answer.lower():
                right += 1
            else:
                fails.append((story[: i + 1], line, answer, got))
    return right, asked, unread, fails


def task_of(path: Path) -> str:
    m = re.match(r"qa(\d+)_", path.name)
    return f"{int(m.group(1)):>2}" if m else path.stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--limit", type=int, help="stories per file")
    ap.add_argument("--fails", type=int, default=1, help="failed questions to show per file")
    args = ap.parse_args()
    files = []
    for p in args.paths:
        files += sorted(p.glob("*.txt")) if p.is_dir() else [p]
    kg = KG()
    total = [0, 0]
    for f in sorted(files, key=lambda p: (task_of(p), p.name)):
        t0 = time.perf_counter()
        right, asked, unread, fails = run(kg, f.read_text(encoding="utf-8"), args.limit)
        total[0] += right
        total[1] += asked
        dt = time.perf_counter() - t0
        print(f"{task_of(f)} {f.name:45} {right:>5}/{asked:<5} {100 * right / max(asked, 1):5.1f}%"
              f"  {dt:6.1f}s  unread sentences: {sum(unread.values())}")
        for line, k in sorted(unread.items(), key=lambda x: -x[1])[:3]:
            print(f"      unread x{k}: {line}")
        for story, line, answer, got in fails[: args.fails]:
            print(f"      {line}  want {answer!r}, got {got!r}")
    print(f"all {total[0]}/{total[1]} {100 * total[0] / max(total[1], 1):.1f}%")


if __name__ == "__main__":
    main()
