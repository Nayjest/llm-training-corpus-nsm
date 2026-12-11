"""Score the knowledge on ProofWriter (Tafjord et al., 2021): theories of facts and rules
in English, and statements to judge True, False or (open world) Unknown.

Only the text is used: each sentence of a theory is read by the templates, the rules it
states become rules (KG.laws), and each question is asked as a statement. The dataset's
own structured representations are not read.

    python graph/proofwriter.py DIR/OWA/depth-5/meta-dev.jsonl [--limit N] [--fails K]
    python graph/proofwriter.py DIR/OWA/depth-5/meta-abduct-dev.jsonl     # which missing fact?
    python graph/proofwriter.py --open --theory "Red things are nice. Bob is red." \
        --ask "Bob is nice." --ask "What one fact would make it true that Anne is nice?"

Abduction ("meta-abduct" files): for a statement that does not follow, the set of single
facts any one of which would make it follow. Asked as "What one fact would make it true
that ...?"; scored as the exact set, and as precision and recall over the facts.

The world assumption is the dataset's: a path with OWA in it is open ("assume open"),
otherwise closed. The data is not in the repository; get it from the Allen Institute
(proofwriter-dataset-V2020.12.3.zip).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg as kgmod  # noqa: E402


def sentences(theory: str) -> list:
    return [s for s in re.split(r"(?<=\.)\s+", theory.strip()) if s]


def theories(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            qs = d["questions"]
            qs = qs.values() if isinstance(qs, dict) else qs
            yield d["id"], d["theory"], [(q["question"], str(q["answer"]), q.get("QDep"), q.get("strategy"))
                                         for q in qs]


def read_theory(kg, theory: str, open_world: bool):
    store = kg.story()
    if open_world:
        kg.tell(store, "fact assume open")
    unread = [s for s in sentences(theory) if kg.hear(store, s) is None]
    kg.settle(store)
    return store, unread


TOLD = {"stated-so", "stated-not-so", "trait-so", "member-so"}


def proved(kg):
    """The fact that settled the last question True (or False, by its opposite), if one did."""
    store, q = kg.last
    facts = []
    for (_, a, x, r, y), _ in store.query("asked", q, None, None, None, None):
        for p in ("so", "not-so"):
            if store.has(p, ("world", x, r, y)):
                facts.append((p, ("world", x, r, y)))
    return store, facts[0] if len(facts) == 1 else None


def proof(store, fact, indent=0) -> tuple[int, list]:
    """(depth, lines) of how a fact was concluded: the told facts, and each told rule used
    (said as its sentence: the kernel keeps each sentence's text by its moment)."""
    rule, used = store.why.get(fact, (None, ()))
    p, (_, *args) = fact
    text = ("" if p == "so" else "not: ") + " ".join(args)
    if rule in TOLD:
        return 0, ["  " * indent + f"{text}   (told)"]
    if not (rule or "").startswith("law:"):
        return 0, ["  " * indent + f"{text}   ({rule})"]
    law = rule[4:]
    lines = ["  " * indent + f"{text}   <- {store.said.get(law, law)}"]
    depth = 0
    for u in used:
        if u[0] in ("so", "not-so"):
            d, more = proof(store, u, indent + 1)
            depth = max(depth, d)
            lines += more
    return depth + 1, lines


def run(kg, path, limit=None, open_world=None, depths=None):
    """{(qdep, answer): [right, asked]}, fails, unread sentences, bad laws. With depths (a
    Counter), counts whether each proof found is as deep as the dataset says (QDep)."""
    if open_world is None:
        open_world = "OWA" in str(path)
    by = defaultdict(lambda: [0, 0])
    fails, unread, bad = [], Counter(), 0
    for n, (tid, theory, qs) in enumerate(theories(path)):
        if limit and n >= limit:
            break
        try:
            store, missed = read_theory(kg, theory, open_world)
        except ValueError as e:                    # e.g. a theory with no stratified reading
            for q, a, dep, strat in qs:
                by[(dep, a)][1] += 1
                fails.append((tid, theory, q, a, f"error: {e}"))
            continue
        unread.update(missed)
        bad += len(store.bad_laws)
        for q, a, dep, strat in qs:
            got = kg.ask(q, store)
            by[(dep, a)][1] += 1
            if got == a:
                by[(dep, a)][0] += 1
                if depths is not None and got in ("True", "False"):
                    st, fact = proved(kg)
                    if fact is not None:
                        d, _ = proof(st, fact)
                        depths["same" if d == dep else "deeper" if d > dep else "shallower"] += 1
            else:
                fails.append((tid, theory, q, a, got))
    return by, fails, unread, bad


ABDUCE = "What one fact would make it true that {}?"


def said_as(kg, sentence: str) -> str:
    """A gold fact, read by the same templates and said as an answer says it ("so fiona is red")."""
    store = kg.story()
    kg.tell(store, "fact assume open")
    if kg.hear(store, sentence) is None:
        return f"(unread) {sentence}"
    found = [" ".join((p, *args)) for p in ("so", "not-so") for (args, _) in store.query(p, None, None, None)]
    return found[0] if len(found) == 1 else f"(unclear) {sentence}"


def run_abduct(kg, path, limit=None):
    """Exact set match per question, and precision/recall over the facts, by the answers' size."""
    by = defaultdict(lambda: [0, 0])
    tp = fp = fn = 0
    fails = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if limit and n >= limit:
                break
            d = json.loads(line)
            theory = " ".join(x["text"] for x in list(d["triples"].values()) + list(d["rules"].values()))
            store, _ = read_theory(kg, theory, True)
            for key, ab in d["abductions"].items():
                gold = {said_as(kg, a["text"]) for a in ab["answers"]}
                got = kg.ask(ABDUCE.format(ab["question"].rstrip(".")), store)
                mine = set(got.split(", ")) if got else set()
                size = min(len(gold), 3)
                by[size][1] += 1
                if mine == gold:
                    by[size][0] += 1
                else:
                    fails.append((d["id"], theory, ab["question"], sorted(gold), sorted(mine)))
                tp += len(mine & gold)
                fp += len(mine - gold)
                fn += len(gold - mine)
    return by, tp, fp, fn, fails


def report_abduct(by, tp, fp, fn, fails, seconds, show=0):
    right = sum(v[0] for v in by.values())
    asked = sum(v[1] for v in by.values())
    print(f"exact sets {right}/{asked} = {100 * right / max(asked, 1):.2f}%   ({seconds:.0f} s)")
    for size in sorted(by):
        r, a = by[size]
        label = f"{size}+" if size == 3 else str(size)
        print(f"  {label} missing facts: {r}/{a} = {100 * r / max(a, 1):.2f}%")
    print(f"  facts: precision {100 * tp / max(tp + fp, 1):.2f}%, recall {100 * tp / max(tp + fn, 1):.2f}%")
    for tid, theory, q, gold, mine in fails[:show]:
        print(f"\n{tid}: {theory}\n  {q}\n  expected {gold}\n  got      {mine}")


def report(by, fails, unread, bad, seconds, show=0):
    right = sum(v[0] for v in by.values())
    asked = sum(v[1] for v in by.values())
    print(f"{right}/{asked} = {100 * right / max(asked, 1):.2f}%   ({seconds:.0f} s)")
    deps = sorted({d for d, _ in by}, key=lambda d: (d is None, d))
    for d in deps:
        r = sum(v[0] for (dd, _), v in by.items() if dd == d)
        a = sum(v[1] for (dd, _), v in by.items() if dd == d)
        parts = "  ".join(f"{ans} {by[(d, ans)][0]}/{by[(d, ans)][1]}"
                          for ans in ("True", "False", "Unknown") if (d, ans) in by)
        print(f"  depth {d}: {r}/{a} = {100 * r / max(a, 1):.2f}%   {parts}")
    if unread:
        print(f"  unread sentences: {sum(unread.values())} ({len(unread)} distinct); e.g.",
              "; ".join(s for s, _ in unread.most_common(3)))
    if bad:
        print(f"  rules read but not learnt: {bad}")
    for tid, theory, q, a, got in fails[:show]:
        print(f"\n{tid}: {theory}\n  {q} -> {got} (expected {a})")


def try_theory(kg, theory: str, questions, open_world: bool) -> None:
    """Print each question's answer, with its proof; "?" questions ask for the missing fact."""
    store, unread = read_theory(kg, theory, open_world)
    for s in unread:
        print(f"(not read) {s}")
    for q in questions:
        if q.endswith("?"):
            got = kg.ask(q, store)
            print(f"{q}  ->  {got or '(nothing)'}")
            continue
        print(f"{q}  ->  {kg.ask(q, store)}")
        st, fact = proved(kg)
        if fact is not None:
            for line in proof(st, fact)[1]:
                print("    " + line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="ProofWriter .jsonl files to score")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fails", type=int, default=0)
    ap.add_argument("--proofs", action="store_true", help="compare the depth of each proof with QDep")
    ap.add_argument("--theory", help="a theory of your own, to try instead of scoring files")
    ap.add_argument("--ask", action="append", default=[], help="a statement to judge, or a question")
    ap.add_argument("--open", action="store_true", help="open world: True, False or Unknown")
    args = ap.parse_args()
    kg = kgmod.KG()
    if args.theory:
        try_theory(kg, args.theory, args.ask, args.open)
    for path in args.paths:
        print(path)
        t = time.time()
        if "abduct" in Path(path).name:
            report_abduct(*run_abduct(kg, path, args.limit), time.time() - t, args.fails)
            continue
        depths = Counter() if args.proofs else None
        by, fails, unread, bad = run(kg, path, args.limit, depths=depths)
        report(by, fails, unread, bad, time.time() - t, args.fails)
        if depths:
            n = sum(depths.values())
            print(f"  proofs as deep as QDep: {depths['same']}/{n} = {100 * depths['same'] / n:.2f}%"
                  f" (deeper {depths['deeper']}, shallower {depths['shallower']})")


if __name__ == "__main__":
    main()
