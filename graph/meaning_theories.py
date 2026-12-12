"""Score the LLM reader on theories told in people's own words: ProofWriter's NatLang set.

    python graph/meaning_theories.py make PROOFWRITER_DIR      # writes graph/out/meaning_theories.jsonl
    python graph/meaning_theories.py --split dev --llm --price 0.10,0.01,0.50
    python graph/meaning_theories.py --split test --procs 3 --fails 3   # answers in 3 processes

ProofWriter (Tafjord et al., 2021; proofwriter-dataset-V2020.12.3 from the Allen
Institute) gives theories of facts and rules, and statements to judge. In its NatLang
set, crowd workers wrote each theory again in their own words ("Bob has been blue
because he's green with envy."); the statements to judge stay as generated ("Bob is
blue."). The sentence patterns of english_theories.kg read almost none of these theories
(REPORT.md, Part 3).

Here each theory is one message, read once by the LLM into a meaning graph of facts and
IF rules (meaning_prompt.md, THEORIES). Each statement to judge is asked as "Is it true
that <statement>?", read on its own, and answered against the theory by the bridges of
knowledge/meaning.kg and the rules of logic.kg: the same rules that judge the template
sentences, in the closed world (True or False) and in the open one (True, False or
Unknown). The template reader on the same theories (proofwriter.py) is the baseline.

The dataset's structured facts and rules are not used to answer. They are used to check
the readings: a theory is read exactly when its reading gives the same facts and rules.

Splits: dev, a sample of 40 NatLang dev theories (seed 269), was used to fix the
prompt; test, every NatLang test theory, was read once with the final prompt; holdout,
the other 200 dev theories, was kept for a change made after the test split was looked
at (hedged facts counted as facts). The
theories come from the dataset, so they and their readings stay in graph/out/ (not in
git); the readings are cached there, so a rerun is offline and free.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from kg import KG  # noqa: E402
from meaning import Reader, norm  # noqa: E402
from meaning_eval import cost, read_missing  # noqa: E402
from proofwriter import read_theory  # noqa: E402

OUT = HERE / "out"
EVAL = OUT / "meaning_theories.jsonl"
CACHE = OUT / "meaning_theories_cache.json"
ASK = "Is it true that {}?"
DEV = 40                                       # dev theories in the sample
OPEN = [("assume", ("open",))]
BE = "BE (SOMEONE/SOMETHING)"


# --- the data ----------------------------------------------------------------------------

ATOM = re.compile(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+-])"\)')


def atom(rep: str) -> tuple:
    """("Bob" "is" "blue" "+") -> ("Bob", "blue", "+"); "someone" is the rule's variable, "?"."""
    x, rel, y, sign = ATOM.findall(rep)[0]
    return ("?" if x in ("someone", "something") else x, y if rel == "is" else f"{rel} {y}", sign)


def gold(d: dict) -> dict:
    """The facts and rules the dataset says a theory states, to check a reading against."""
    rules = []
    for r in d["rules"].values():
        cond, concl = r["representation"].split("->")
        rules.append([sorted(atom(a) for a in re.findall(r"\([^()]+\)", cond)), atom(concl)])
    return {"facts": sorted(atom(t["representation"]) for t in d["triples"].values()), "rules": sorted(rules)}


def make(pw_dir: Path, seed: int = 269) -> list[dict]:
    """Every NatLang theory, with each statement's closed- and open-world answer and its
    proof depth (QDep): a sample of the dev file (dev), the rest of it (holdout), and the
    test file (test)."""
    rows = []
    for split in ("dev", "test"):
        theories = {}
        for world in ("CWA", "OWA"):
            for line in open(pw_dir / world / "NatLang" / f"meta-{split}.jsonl", encoding="utf-8"):
                d = json.loads(line)
                t = theories.setdefault(d["theory"], {"id": d["id"].replace(f"-{world}-", "-"), "split": split,
                                                      "theory": d["theory"], "gold": gold(d), "questions": {}})
                for q in d["questions"].values():
                    t["questions"].setdefault(q["question"], {"q": q["question"], "depth": q["QDep"]})[world] = \
                        str(q["answer"])
        found = sorted(theories.values(), key=lambda t: t["id"])
        if split == "dev":
            sample = {t["id"] for t in random.Random(seed).sample(found, DEV)}
            for t in found:
                if t["id"] not in sample:
                    t["split"] = "holdout"
            found = [t for t in found if t["id"] in sample] + [t for t in found if t["id"] not in sample]
        for t in found:
            t["questions"] = sorted(t["questions"].values(), key=lambda q: q["q"])
            rows.append(t)
    return rows


# --- a reading's facts and rules, said as the dataset says them -------------------------

def said(m: dict) -> dict:
    """The facts and rules of a theory's reading, in the form of gold(): a statement of a
    quality is (subject's name or "?", quality, sign), with or without a modality (the
    bridges count "may be round" as "is round"); a rule is its conclusion with the
    statements linked to it by IF."""
    ents = {e["id"]: e for e in m.get("entities") or []}

    def one(s):
        roles = s.get("roles") or {}
        x, y = ents.get(roles.get("subj"), {}), ents.get(roles.get("obj"), {})
        sign = "-" if (s.get("mods") or {}).get("polarity") == "neg" else "+"
        what = y.get("name") if s.get("pred") == BE else f"{s.get('pred')} {y.get('name')}"
        return (x.get("name") or "?", what or "(no name)", sign)

    stmts = {s["id"]: s for s in m.get("statements") or []}
    conds = defaultdict(list)
    for link in m.get("links") or []:
        if link.get("rel") == "IF":
            conds[link["from"]].append(link["to"])
    ruled = set(conds) | {a for cs in conds.values() for a in cs}
    return {"facts": sorted(one(s) for i, s in stmts.items() if i not in ruled),
            "rules": sorted([sorted(one(stmts[a]) for a in cs), one(stmts[c])] for c, cs in conds.items())}


def differences(want: dict, got: dict) -> list[str]:
    out = []
    for key in ("facts", "rules"):
        w = {json.dumps(x) for x in want[key]}
        g = {json.dumps(x) for x in got[key]}
        out += [f"{key[:-1]} missing: {x}" for x in sorted(w - g)]
        out += [f"{key[:-1]} extra:   {x}" for x in sorted(g - w)]
    return out


# --- scoring -------------------------------------------------------------------------------

def run(reader: Reader, rows: list[dict], templates: bool = True) -> list[dict]:
    """One result per statement and world: {"world", "depth", "want", "got", "right", "template",
    "exact" (the theory was read exactly), "hedged" (its reading has a statement with a
    modality, CAN or MAYBE: "he may be round"), "theory" (the theory's row)}."""
    kg = reader.kg
    out = []
    for t in rows:
        m, _, errs = reader.reading(t["theory"]) if norm(t["theory"]) in reader.cache else (None, "", ["not read"])
        exact = not errs and not differences(t["gold"], said(m))
        hedged = not errs and any((s.get("mods") or {}).get("modality") not in (None, "none")
                                  for s in m.get("statements") or [])
        t["read"], t["errors"] = not errs, errs
        t["diff"] = differences(t["gold"], said(m)) if not errs else []
        for world, facts in (("CWA", []), ("OWA", OPEN)):
            store = reader.told([m], facts) if not errs else None
            base = read_theory(kg, t["theory"], world == "OWA")[0] if templates else None
            for q in t["questions"]:
                if world not in q:
                    continue
                text = ASK.format(q["q"].rstrip("."))
                got = None
                if store is not None and norm(text) in reader.cache:
                    qm, _, qerrs = reader.reading(text)
                    if not qerrs:
                        a, _ = reader.answer(qm, store=store)
                        got = a.rstrip(".") if a else None
                out.append({"world": world, "depth": q["depth"], "want": q[world], "got": got,
                            "right": got == q[world], "exact": exact, "hedged": hedged, "q": q["q"], "theory": t,
                            "template": kg.ask(q["q"], base) if templates else None})
    return out


def _run_part(job):
    """run() in a process of its own (each builds its own kernel)."""
    rows, cache, templates = job
    return run(Reader(KG(), offline=True, cache=cache), rows, templates)


def run_all(rows: list[dict], cache: Path, templates: bool, procs: int) -> list[dict]:
    """run() on every theory, split among procs processes; the theories' rows come back
    marked (read, errors, diff) in the results."""
    if procs <= 1:
        return run(Reader(KG(), offline=True, cache=cache), rows, templates)
    from concurrent.futures import ProcessPoolExecutor
    parts = [rows[i::procs] for i in range(procs)]
    with ProcessPoolExecutor(procs) as pool:
        return [r for part in pool.map(_run_part, [(p, cache, templates) for p in parts]) for r in part]


def pct(a: int, n: int) -> str:
    return f"{100 * a / n:5.1f}%" if n else "    -"


def table(results: list[dict], key, order) -> list[str]:
    lines = [f"  {'':10} {'n':>6} {'right':>7} {'templates':>10}"]
    for k in list(order) + ["all"]:
        rs = [r for r in results if k == "all" or key(r) == k]
        if rs:
            lines.append(f"  {str(k):10} {len(rs):6} {pct(sum(r['right'] for r in rs), len(rs)):>7} "
                         f"{pct(sum(r['template'] == r['want'] for r in rs), len(rs)):>10}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("score", "make"), default="score")
    ap.add_argument("dir", nargs="?", type=Path, help="make: the proofwriter-dataset-V2020.12.3 directory")
    ap.add_argument("--split", choices=("dev", "holdout", "test", "all"), default="all")
    ap.add_argument("--llm", action="store_true", help="read with the LLM the theories and statements not in the cache")
    ap.add_argument("--stale", action="store_true", help="with --llm: also read again what an older prompt read")
    ap.add_argument("--jobs", type=int, default=8, help="LLM calls at once")
    ap.add_argument("--procs", type=int, default=1, help="processes that answer, each with its own kernel")
    ap.add_argument("--fails", type=int, default=0, help="show this many theories not read exactly")
    ap.add_argument("--no-templates", action="store_true", help="skip the template baseline (faster)")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--price", help="USD per million tokens: input,cached input,output (e.g. 0.10,0.01,0.50)")
    args = ap.parse_args()
    if args.cmd == "make":
        rows = make(args.dir)
        OUT.mkdir(exist_ok=True)
        EVAL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} theories, {sum(len(r['questions']) for r in rows)} statements -> {EVAL}")
        return
    rows = [json.loads(line) for line in EVAL.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if args.split == "all" or r["split"] == args.split]
    reader = Reader(KG(), offline=not args.llm, cache=args.cache)
    texts = [{"text": r["theory"]} for r in rows]
    asks = [{"text": ASK.format(q)} for q in sorted({q["q"].rstrip(".") for r in rows for q in r["questions"]})]
    if args.llm:
        read_missing(reader, asks + texts, args.stale, args.jobs)
    t0 = time.perf_counter()
    results = run_all(rows, args.cache, not args.no_templates, args.procs)
    marked = {r["theory"]["id"]: r["theory"] for r in results}
    rows = [marked.get(r["id"], {**r, "read": False, "errors": ["no statements"], "diff": []}) for r in rows]
    unread = sum(norm(x["text"]) not in reader.cache for x in texts + asks)
    print(f"{args.split}: {len(rows)} theories, {len(asks)} distinct statements"
          + (f"; {unread} messages not read yet (run with --llm)" if unread else "")
          + f"; answered in {time.perf_counter() - t0:.0f} s")
    exact = sum(not r["diff"] and r["read"] for r in rows)
    print(f"  theories read: {sum(r['read'] for r in rows)}, read exactly (the dataset's facts and rules): "
          f"{exact} = {pct(exact, len(rows)).strip()}")
    asked_ok = 0
    for x in asks:
        m, _, errs = reader.reading(x["text"]) if norm(x["text"]) in reader.cache else (None, "", ["-"])
        st = next((s for s in (m or {}).get("statements") or [] if s["id"] == (m or {}).get("asked")), None)
        want = re.match(r"Is it true that (\w+) is (not )?(\w+)\?", x["text"])
        if not errs and st and said({**m, "links": []})["facts"] == [(want[1], want[3], "-" if want[2] else "+")]:
            asked_ok += 1
    print(f"  statements to judge read as the dataset states them: {asked_ok} of {len(asks)}")
    for world in ("CWA", "OWA"):
        rs = [r for r in results if r["world"] == world]
        print(f"\n{world} ({'closed: True or False' if world == 'CWA' else 'open: True, False or Unknown'})")
        print("\n".join(table(rs, lambda r: r["depth"], range(6))))
        print("  by answer")
        print("\n".join(table(rs, lambda r: r["want"], ("True", "False", "Unknown"))[1:-1]))
        ok = [r for r in rs if r["exact"]]
        print(f"  on the theories read exactly: {pct(sum(r['right'] for r in ok), len(ok)).strip()} of {len(ok)}; "
              f"on the others: {pct(sum(r['right'] for r in rs if not r['exact']), len(rs) - len(ok)).strip()} "
              f"of {len(rs) - len(ok)}")
        hd = [r for r in rs if r["hedged"]]
        print(f"  on the theories whose reading has CAN or MAYBE: {pct(sum(r['right'] for r in hd), len(hd)).strip()} "
              f"of {len(hd)}; on the others: {pct(sum(r['right'] for r in rs if not r['hedged']), len(rs) - len(hd)).strip()} "
              f"of {len(rs) - len(hd)}")
    price = tuple(float(x) for x in args.price.split(",")) if args.price else None
    for name, xs in (("theories", texts), ("statements", asks)):
        lines = cost([{**x, "entry": reader.cache.get(norm(x["text"]))} for x in xs], price)
        if lines:
            print(f"\n{name}:\n" + "\n".join(lines))
    if args.fails:
        print("\ntheories not read exactly")
        for t in [r for r in rows if r["diff"] or not r["read"]][:args.fails]:
            print(f"\n  {t['id']}: {t['theory']}")
            for e in t["errors"][:3]:
                print(f"    not read: {e}")
            for d in t["diff"]:
                print(f"    {d}")


if __name__ == "__main__":
    main()
