"""Score the kernel on PlanBench (Valmeekam et al., 2023), task 1: write a plan.

    python planbench.py DIR [--domain NAME] [--task plan|generalization] [--limit N] [--fails K]

DIR is PlanBench's `plan-bench` folder (from the LLMs-Planning repository): prompts in
prompts/<domain>/task_1_plan_generation.json, problems in instances/.

Each prompt says what actions there are, what holds and what should, in English. The
kernel is told the sentences and asked "What is my plan?"; the plan comes from
knowledge/planning.kg and english_planning.kg and the kernel's search (KG._plans).

- mystery_blocksworld: the actions are read from the prompt itself ("To perform Attack
  action, the following facts need to be true: ..."). Their names are meaningless words,
  so nothing about them can be known beforehand.
  mystery_blocksworld_3 is the same with three objects.
- blocksworld (and blocksworld_3, with three blocks): the prompt describes the actions in prose, which is not read. The same
  actions are told instead in the form above (scenarios/planbench_format/blocksworld_domain.txt, written
  from PlanBench's PDDL domain). What holds and the goal are read from the prompt.

Each plan is checked by running it on the problem's PDDL files, here, apart from the
kernel: every step must be possible and the goal must hold at the end. Its length is
compared with PlanBench's plan (from a planner).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kg import KG  # noqa: E402

DOMAINS = {
    "blocksworld": ("blocksworld/generated_basic", "blocksworld/generated_domain.pddl"),
    "mystery_blocksworld": ("blocksworld/mystery/generated_basic", "blocksworld/mystery/generated_domain.pddl"),
    "blocksworld_3": ("blocksworld/generated_basic_3", "blocksworld/generated_domain.pddl"),
    "mystery_blocksworld_3": ("blocksworld/mystery/generated_basic_3", "blocksworld/mystery/generated_domain.pddl"),
}
COLOURS = {"red": "a", "blue": "b", "orange": "c", "yellow": "d", "white": "e", "magenta": "f",
           "black": "g", "cyan": "h", "green": "i", "violet": "j", "silver": "k", "gold": "l"}


# --- PDDL, to check a plan apart from the kernel ---------------------------------------

def sexp(text: str):
    tokens = re.findall(r"[()]|[^\s()]+", re.sub(r";.*", "", text).lower())
    stack = [[]]
    for t in tokens:
        if t == "(":
            stack.append([])
        elif t == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(t)
    return stack[0][0]


def atoms(expr) -> tuple[list, list]:
    """(positive, negative) atoms of an (and ...) or a single atom."""
    items = expr[1:] if expr and expr[0] == "and" else [expr]
    pos = [tuple(a) for a in items if a and a[0] != "not"]
    neg = [tuple(a[1]) for a in items if a and a[0] == "not"]
    return pos, neg


def domain(path: Path) -> dict:
    acts = {}
    for part in sexp(path.read_text()):
        if isinstance(part, list) and part[0] == ":action":
            d = dict(zip(part[2::2], part[3::2]))
            pre, _ = atoms(d.get(":precondition", []))
            add, drop = atoms(d.get(":effect", []))
            acts[part[1]] = (d[":parameters"], pre, add, drop)
    return acts


def problem(path: Path) -> tuple[set, list]:
    parts = {p[0]: p for p in sexp(path.read_text()) if isinstance(p, list)}
    init = {tuple(a) for a in parts[":init"][1:]}
    goal, _ = atoms(parts[":goal"][1])
    return init, goal


def check(acts: dict, init: set, goal: list, plan: list) -> str | None:
    """None if the plan is right, else what is wrong with it."""
    state = set(init)
    for i, (name, args) in enumerate(plan, 1):
        if name not in acts:
            return f"step {i}: no action {name}"
        params, pre, add, drop = acts[name]
        if len(params) != len(args):
            return f"step {i}: {name} takes {len(params)}"
        b = dict(zip(params, args))

        def g(a):
            return tuple(b.get(x, x) for x in a)
        missing = [g(a) for a in pre if g(a) not in state]
        if missing:
            return f"step {i}: {name} {' '.join(args)} needs {missing}"
        state = (state - {g(a) for a in drop}) | {g(a) for a in add}
    missing = [a for a in goal if a not in state]
    return f"the goal is not reached: {missing}" if missing else None


# --- the prompts --------------------------------------------------------------------------

def told(query: str, name: str) -> list[str]:
    """The sentences told to the kernel: the actions, what holds, what should."""
    if name.startswith("blocksworld"):
        actions = (HERE / "scenarios" / "planbench_format" / "blocksworld_domain.txt").read_text(encoding="utf-8")
    else:
        actions = query[:query.index("[STATEMENT]")]
    instance = query[query.rindex("[STATEMENT]") + len("[STATEMENT]"):]
    instance = instance[:instance.index("My plan is as follows")]
    lines = [x.strip() for x in actions.splitlines() + instance.splitlines()]
    return [x for x in lines if x]


def steps(answer: str, name: str) -> list[tuple[str, tuple]]:
    out = []
    for step in answer.split(", "):
        act, *args = step.split()
        if name.startswith("blocksworld"):
            args = [COLOURS.get(a, a) for a in args]
        out.append((act, tuple(args)))
    return out


def gold(plan: str) -> list[str]:
    return [x for x in plan.strip().splitlines() if x.strip()]


TASKS = {"plan": "task_1_plan_generation.json", "generalization": "task_5_plan_generalization.json"}


def run(kg: KG, root: Path, name: str, limit: int | None = None, task: str = "plan"):
    prompts = json.loads((root / "prompts" / name / TASKS[task]).read_text())["instances"]
    folder, dfile = DOMAINS[name]
    if task == "generalization":                   # larger problems, in the folder `generated`
        folder = str(Path(folder).parent / "generated")
    acts = domain(root / "instances" / dfile)
    tally, fails, lengths, sizes = Counter(), [], Counter(), defaultdict(Counter)
    for k, inst in enumerate(prompts):
        if limit is not None and k >= limit:
            break
        s = kg.story()
        sentences = told(inst["query"], name)
        unread = [x for x in sentences if kg.hear(s, x) is None]
        answer = kg.ask("What is my plan?", s)
        init, goal = problem(root / "instances" / folder / f"instance-{inst['instance_id']}.pddl")
        size = sizes[len({x for a in init for x in a[1:]})]      # by how many objects
        tally["asked"] += 1
        size["asked"] += 1
        if answer is None or answer == "impossible":
            tally["no plan"] += 1
            fails.append((inst["instance_id"], answer, "no plan", unread))
            continue
        plan = steps(answer, name)
        wrong = check(acts, init, goal, plan)
        if wrong:
            tally["wrong"] += 1
            fails.append((inst["instance_id"], answer, wrong, unread))
            continue
        tally["right"] += 1
        size["right"] += 1
        n, m = len(plan), len(gold(inst["ground_truth_plan"]))
        lengths["shorter" if n < m else "as long" if n == m else "longer"] += 1
    return tally, lengths, fails, sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--domain", default="mystery_blocksworld", choices=sorted(DOMAINS))
    ap.add_argument("--task", default="plan", choices=sorted(TASKS),
                    help="plan: task 1; generalization: task 5, larger problems (blocksworld only)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fails", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    tally, lengths, fails, sizes = run(KG(), args.dir, args.domain, args.limit, args.task)
    n = tally["asked"]
    print(f"{args.domain}: {tally['right']}/{n} plans right = {100 * tally['right'] / max(n, 1):.1f}%   "
          f"wrong {tally['wrong']}   no plan {tally['no plan']}   {time.time() - t0:.0f}s")
    print(f"  length against PlanBench's plan: {dict(lengths)}")
    print("  by objects: " + "   ".join(f"{k}: {v['right']}/{v['asked']}" for k, v in sorted(sizes.items())))
    for iid, answer, why, unread in fails[:args.fails]:
        print(f"  instance {iid}: {answer!r}: {why}" + (f"; not read: {unread}" if unread else ""))


if __name__ == "__main__":
    main()
