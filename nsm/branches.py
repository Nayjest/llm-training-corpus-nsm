"""Inspect balanced object swaps. No training records or split assignments are written."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random

from nsm import validate
from nsm.core import story
from nsm.core.contrast import journal
from nsm.core.contrast.world import library
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved
from nsm.core.realize import Language


SCENARIOS = ("put_and_take", "moved_while_away")


def retention(seed, each):
    """How often the ordinary four-question selection keeps both original home questions."""
    counts = Counter()
    for i in range(each):
        pair = journal.scenes("false_belief", f"{seed}/false_belief/{i}")
        kept = [q.yes for side in pair for q in side.questions
                if q.kind is story.Ask.YESNO and q.about.pred == "thing_in_place"
                and q.about.arg("theme").key == "X" and q.about.arg("place").key == "P"]
        counts["both" if len(kept) == 2 else "neither" if not kept else "yes" if kept[0] else "no"] += 1
    return counts


def plan(name, order):
    """Give two objects to the owner. Swap only the patients of the last two actions."""
    base = library().scenarios[name]
    actions = {s["action"]: s for s in base.steps}
    people = base.people
    things = dict(base.things, Y=base.things["X"])
    relations = dict(base.relations)
    start = [s for s in base.start if s[0] != "wants"] + [["at", "Y", "A"]]
    if name == "put_and_take":
        people = [*people, "C"]
        start.append(["in", "C", "P"])
        put = actions["put"]
        moves = [dict(actions["take_from_place"], agent=a, patient=k)
                 for a, k in zip("BC", order, strict=True)]
    elif name == "moved_while_away":
        things["P3"] = things["P2"]
        relations["R3"] = "P3"
        put = actions["put_spot"]
        moves = [dict(actions["move_spot"], patient=k, place=f"P{i}", rel=f"R{i}")
                 for i, k in zip((2, 3), order, strict=True)]
    else:
        raise ValueError(name)
    steps = [put, dict(put, patient="Y"), actions["leave"], *moves]
    opening = [dict(pred="have_two", args=dict(theme="X", second="Y", holder="A"))]
    return replace(base, people=people, things=things, relations=relations, start=start,
                   opening=opening, steps=steps, needs=list(dict.fromkeys(s["action"] for s in steps)))


def leaves():
    """Only specific, non-overlapping objects can play the two roles."""
    # A category and one of its members ("food" and "an egg") overlap.
    lib = library()
    return frozenset(lib.kinds) - lib.generic - set(lib.parent.values())


def draw(name, order, seed):
    """Cross both objects with both holders or destinations. Read truth from the final world."""
    part = plan(name, order)
    lib = library()
    scene, world, cast = story.simulate(lib, [part], random.Random(seed), leaves())
    moves = [p for p in scene.props if p.action in ("take_from_place", "move_spot")]
    if len(moves) != 2:
        raise ValueError(f"{name}/{seed}: missing intervention")
    for move in moves:
        for key in "XY":
            if move.action == "take_from_place":
                who = move.arg("agent")
                prop = story.Prop("be_at", dict(theme=cast[key], holder=who), tense="pres")
                fact = ("at", key, who.key)
            else:
                where = move.arg("place")
                prop = story.Prop("thing_at_spot", dict(theme=cast[key], place=where),
                                  tense="pres", rel=move.rel)
                fact = ("spot", key, move.rel, where.key)
            scene.questions.append(story.Question(story.Ask.YESNO, prop, yes=world.holds(fact)))
    return scene


def check(scenes):
    """A broken simulation or answer key is a bug, never a reason to redraw."""
    first, second = scenes
    if first.props[:-2] != second.props[:-2]:
        raise ValueError("the setup changed across the swap")
    for a, b in zip(first.props[-2:], second.props[-2:], strict=True):
        if a.arg("patient") == b.arg("patient") or replace(a, args=dict(a.args, patient=b.arg("patient"))) != b:
            raise ValueError("only the patients may change across the swap")
    for scene in scenes:
        errors = validate.spaces(scene, library().actions)
        if errors or len(scene.questions) != 4 or sum(q.yes for q in scene.questions) != 2:
            raise ValueError(f"invalid {scene.pattern} answers: {errors}")
    for a, b in zip(first.questions, second.questions, strict=True):
        if a.about != b.about or a.yes == b.yes:
            raise ValueError("a question changed or its answer did not flip")


def render(lang, scenes, seed):
    """Keep the words, their counts and all four question strings fixed across the swap."""
    check(scenes)
    texts = [lang.render(s, False, random.Random(seed), listed=True) for s in scenes]
    if texts[0] == texts[1]:
        return None, "identical"
    if Counter(texts[0].split()) != Counter(texts[1].split()):
        return None, "different_words"
    turns = [[lang.question(q, salt=seed) for q in s.questions] for s in scenes]
    if len({q for q, _ in turns[0]}) != 4:
        return None, "ambiguous"
    if any(q != other or a == b for (q, a), (other, b) in zip(*turns, strict=True)):
        return None, "unmatched_text"
    return list(zip(texts, turns, strict=True)), ""


def audit(lang, name, seed, each, max_chars=0, quota=None):
    """Accept or reject all eight prompts together, including holdout and length checks."""
    rejected, seen, cards = Counter(), set(), []
    tags = frozenset({f"scene:{name}"})
    for i in range(each):
        salt = f"{seed}/{name}/{i}"
        scenes = [draw(name, order, salt) for order in ("XY", "YX")]
        sides, reason = render(lang, scenes, salt)
        if reason:
            rejected[reason] += 1
            continue
        prompts = [f"{text}\n> {q}\n< {a}" for text, turns in sides for q, a in turns]
        if any(reserved(lang.code).shows(Item("instruction", text=t, tags=tags)) for t in prompts):
            rejected["reserved"] += 1
        elif max_chars and any(len(t) > max_chars for t in prompts):
            rejected["too_long"] += 1
        elif any(text in seen for text, _ in sides):
            rejected["duplicate"] += 1
        else:
            seen.update(text for text, _ in sides)
            rng = random.Random(f"order/{salt}")
            rng.shuffle(sides)
            indices = rng.sample(range(4), 4)
            cards.append(card(name, i, sides, indices))
            if len(cards) == quota:
                break
    return dict(drawn=len(cards) + sum(rejected.values()), accepted=len(cards), matched_pairs=4 * len(cards),
                rejected=rejected), cards


def card(name, index, sides, indices):
    """A side-by-side answer key for inspection, outside the corpus and chat formats."""
    (a, left), (b, right) = sides
    rows = ["| Question | A | B |", "| --- | --- | --- |"]
    for i in indices:
        rows.append(f"| {left[i][0]} | {left[i][1]} | {right[i][1]} |")
    return "\n\n".join([f"## {name} · {index}", "### A", a, "### B", b, "\n".join(rows)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default=",".join(Language.available()))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--each", type=int, default=128, help="attempts per scenario and language")
    parser.add_argument("--sets", type=int, help="require this many complete sets per cell")
    parser.add_argument("--max-chars", type=int, default=0, help="per prompt including answer")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    codes = args.lang.split(",")
    if set(codes) - set(Language.available()) or args.each < 1 or args.max_chars < 0:
        parser.error("use known languages, positive --each and nonnegative --max-chars")
    if args.sets is not None and args.sets < 1:
        parser.error("use positive --sets")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    ordinary = retention(args.seed, args.each)
    print("false_belief retention", json.dumps(ordinary, sort_keys=True))
    reports = {}
    for code in dict.fromkeys(codes):
        cards = [f"# Object swaps · {code} · seed {args.seed}"]
        for name in SCENARIOS:
            cell = f"{code}/{name}"
            report, kept = audit(Language.load(code), name, args.seed, args.each,
                                 args.max_chars, args.sets)
            reports[cell] = report
            cards.extend(kept)
            print(cell, json.dumps(report, sort_keys=True), flush=True)
        if args.out:
            (args.out / f"{code}.md").write_text("\n\n".join(cards) + "\n", encoding="utf-8")
    if args.out:
        summary = dict(seed=args.seed, retention=ordinary, swaps=reports)
        (args.out / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    want = args.sets or 1
    short = [f"{c} {r['accepted']}/{want}" for c, r in reports.items() if r["accepted"] < want]
    if short:
        raise SystemExit("complete set shortfall: " + ", ".join(short))


if __name__ == "__main__":
    main()
