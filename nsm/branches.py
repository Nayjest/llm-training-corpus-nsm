"""Audit one native story question across paired branches. Output is for inspection only.

    python -m nsm.branches --each 128 --out scratch/branches

Ordinary generation still draws its own questions. This pilot keeps one
question per story and one whole pair per JSON line, outside the release.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random

from nsm import validate
from nsm.core import story
from nsm.core.contrast import journal
from nsm.core.contrast.surface import CODES
from nsm.core.contrast.world import Family, library
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved
from nsm.core.realize import Language


SCENARIO = "false_belief"
TARGET = ("at_place", "X", "P")


def target(scene):
    """Match the grounded final-state question. A second match is ambiguous."""
    matches = [q for q in scene.questions if q.kind is story.Ask.YESNO
               and q.about.pred == "thing_in_place" and q.about.tense == "pres"
               and ("at_place", q.about.arg("theme").key, q.about.arg("place").key) == TARGET]
    return matches[0] if len(matches) == 1 else None


def draw(seed, index):
    # journal.scenes flips the first switch. Fail if an edit changes which one this is.
    part, = journal.chain(SCENARIO)
    if len(part.vary) != 1 or story._facts(part.vary[0].get("on", [])) != {("far", "B")}:
        raise ValueError(f"{SCENARIO} needs the single far(B) switch")
    return tuple(journal.scenes(SCENARIO, f"{seed}/{SCENARIO}/{index}", all_questions=True))


def select(scenes):
    """Measure normal retention on precisely these draws, then reserve the target."""
    left, right = ({e for p in s.props for e in p.args.values()} for s in scenes)
    if left != right:
        return None, "different_cast"
    questions = [target(s) for s in scenes]
    if None in questions:
        return None, "missing_or_ambiguous"
    a, b = questions
    if a.about != b.about:
        return None, "different_target"
    if a.yes == b.yes:
        return None, "same_truth"
    selected = []
    kept = []
    for scene, q in zip(scenes, questions):
        one = replace(scene, questions=[q])
        if validate.spaces(one, library().actions):
            return None, "failed_replay"
        selected.append(one)
        if q in story._fewer(scene, scene.questions):
            kept.append("yes" if q.yes else "no")
    return selected, "both" if len(kept) == 2 else kept[0] if kept else "neither"


def render(lang, scenes, salt):
    """Use one wording draw and the language's fixed names for both casts."""
    members = []
    for scene in scenes:
        q, = scene.questions
        text = lang.render(scene, False, random.Random(salt))
        question, answer = lang.question(q, salt=salt)
        members.append(dict(story=text, question=question, answer=answer, yes=q.yes))
    a, b = members
    if a["story"] == b["story"] or a["question"] != b["question"] or a["answer"] == b["answer"]:
        return None, "unmatched_text"
    return members, ""


def audit(lang, seed, each, max_chars=0, quota=None):
    family = Family(journal.group(SCENARIO), {}, ())
    baseline, rejected = Counter(), Counter()
    seen, rows = set(), []
    drawn = rendered = 0
    for i in range(each):
        drawn += 1
        selected, status = select(draw(seed, i))
        if not selected:
            rejected[status] += 1
            continue
        baseline[status] += 1
        members, reason = render(lang, selected, f"{seed}/{i}")
        if reason:
            rejected[reason] += 1
            continue
        rendered += 1
        texts = [f"{m['story']}\n> {m['question']}\n< {m['answer']}" for m in members]
        tags = frozenset({f"scene:{SCENARIO}"})
        if any(reserved(lang.code).shows(Item("instruction", text=t, tags=tags)) for t in texts):
            rejected["reserved"] += 1
        elif max_chars and any(len(t) > max_chars for t in texts):
            rejected["too_long"] += 1
        elif any(t in seen for t in texts):
            rejected["duplicate"] += 1
        else:
            seen.update(texts)
            # Do not let a fixed position give away the answer.
            random.Random(f"order/{seed}/{i}").shuffle(members)
            rows.append(dict(code=lang.code, scenario=SCENARIO, seed=seed, index=i,
                             domain=family.key[0], key=family.key, family=family.id, split=family.split,
                             target=TARGET, members=members))
            if len(rows) == quota:
                break
    return dict(drawn=drawn, ordinary=baseline, targeted=sum(baseline.values()),
                rendered=rendered, accepted=len(rows), rejected=rejected), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default=",".join(CODES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--each", type=int, default=128, help="draw budget per language")
    parser.add_argument("--pairs", type=int, help="require this many complete pairs per language")
    parser.add_argument("--max-chars", type=int, default=0, help="per member, 0 for no limit")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    codes = args.lang.split(",")
    if set(codes) - set(CODES) or args.each < 1 or args.max_chars < 0:
        parser.error("use known languages, positive --each and nonnegative --max-chars")
    if args.pairs is not None and args.pairs < 1:
        parser.error("use positive --pairs")
    reports = {}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for code in dict.fromkeys(codes):
        report, rows = audit(Language.load(code), args.seed, args.each, args.max_chars, args.pairs)
        reports[code] = report
        print(code, json.dumps(report, sort_keys=True), flush=True)
        if args.out:
            with (args.out / f"{code}.jsonl").open("x", encoding="utf-8", newline="\n") as out:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=out)
    if args.out:
        (args.out / "audit.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    want = args.pairs or 1
    short = [f"{c} {r['accepted']}/{want}" for c, r in reports.items() if r["accepted"] < want]
    if short:
        raise SystemExit("complete pair shortfall: " + ", ".join(short))


if __name__ == "__main__":
    main()
