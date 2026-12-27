"""Notation transfer: does a skill learned in digits answer in words?

The main model's skills help its text only in the notation they were
trained in (training/skills-over-text.md, F24): problems in digits help
the text's numbers in digits, problems in words its numbers in words.
This asks whether a bridge between the two notations carries a problem
seen only in digits over to words.

Every problem of four kinds (`add_small`, `sub_small`, `mul_table`,
`add_100`) is trained in digits. One problem in five (a hash of its
canonical key) is never shown in words, in any form. The test asks those
held-out problems in words. The arms differ only in the forms the other
problems are shown in words:

- `words`: asked in words, answered in words;
- `bridge`: half of them as now in the generator, asked in words and
  answered in digits («Пиши цифрами.») or asked in digits and answered
  in words;
- `via`: a third of them asked in words and answered with the problem in
  digits first: «Скільки буде шість помножити на сім? Порахуй спершу
  цифрами.» → «6*7=42, тобто сорок два.» The digit skill becomes a line
  of the words solution (paper §3.2: a prerequisite helps as a line of
  the solution).

A second test (`--arm drop`, results in `results/v2/`) asks whether the
`via` line can be dropped once learned, as written steps are (paper
§3.2, F3): the first half of the steps as `via`, a quarter with the
problem dropped from the answer («42, тобто сорок два.»), the last
quarter answered in words alone («Сорок два.»), the question unchanged.
Does a held-out product then come straight in words? It runs on
`add_small` and the products of 2 to 12 (`--table 12`, 66 problems, 10
held out), in Ukrainian and English, against `bridge` and `via`.

Tests, each 512 records of one skill: `held_words` (held out, asked and answered in
words), `seen_words` (shown in words), `held_via` (held out, asked in
the `via` form), `held_digits` (held out, in digits). Exact match of the
whole answer, teacher-forced, which equals greedy decoding.

    python -m experiments.notation.run --arm via --seed 0 --out experiments/notation/results/via_s0.json
"""

from __future__ import annotations

import dataclasses
import json
import random
import sys
import time
import zlib
from pathlib import Path

from nsm.core.realize import Language
from nsm.core.symbolic import KINDS, _built, canonical_key, is_fact, is_test, turns_of, words
from experiments.skill_unlock.run import Run, encode, parser as base_parser

SKILLS = ("add_small", "sub_small", "mul_table", "add_100")
HELD = 5                                   # one problem in five never said in words
VIA = {"uk": ("Порахуй спершу цифрами.", "тобто"),
       "en": ("Work it out in digits first.", "that is")}
MIXES = {
    "words": {"digits": 1.0, "words": 1.0},
    "bridge": {"digits": 1.0, "words": 0.5, "bridge": 0.5},
    "via": {"digits": 1.0, "words": 0.34, "bridge": 0.33, "via": 0.33},
    "drop": {"digits": 1.0, "words": 0.34, "bridge": 0.33, "via": 0.33},   # `via`, its line dropped by stages
}
DROP = (0.5, 0.25, 0.25)        # shares of the steps at each stage of `drop`
TASKS = ("held_words", "seen_words", "held_via", "held_digits")
TESTS = tuple(f"{t}@{s}" for t in TASKS for s in SKILLS)   # each test on one skill


def tests(skills) -> tuple[str, ...]:
    return tuple(f"{t}@{s}" for t in TASKS for s in skills)


def held(r) -> bool:
    return zlib.crc32(canonical_key(r).encode("utf-8")) % HELD == 0


def problem(skill: str, rng: random.Random, want_held: bool | None, table: int = 0):
    """A record of `skill` (its digit kind) on the train side of the
    corpus split, held out of words or not as asked (None: either);
    `table` widens `mul_table` to the products of 2 to `table`."""
    for _ in range(10_000):
        r = _built(skill, rng, rng.randrange(1 << 20))
        if table and skill == "mul_table":
            r = dataclasses.replace(r, expr=f"{rng.randint(2, table)}*{rng.randint(2, table)}")
        if not is_fact(skill) and is_test(r):
            continue
        if want_held is None or held(r) == want_held:
            return r
    raise RuntimeError(f"{skill}: no problem with held={want_held}")


def via(lang: Language, r, stage: int = 0) -> tuple[str, str]:
    """Asked in words with a request to work in digits; answered with the
    digit problem and its result, then the result in words. Stage 1
    drops the problem, stage 2 the digits too."""
    ask, so = VIA[lang.code]
    q = words.question(lang, dataclasses.replace(r, form="words")) + " " + ask
    digits = KINDS[KINDS[r.kind].sibling].answer(dataclasses.replace(r, kind=KINDS[r.kind].sibling))
    said = words.say(lang, words.answer(dataclasses.replace(r, form="words")))
    if stage == 2:
        return q, f"{said}."
    line = digits if stage == 1 else f"{r.expr}={digits}"
    return q, f"{line}, {so} {said[0].lower()}{said[1:]}."


def text(task: str, lang: Language, rng: random.Random, skills=SKILLS, table: int = 0,
         stage: int = 0) -> tuple[str, str]:
    """(question, answer) of one record of a task; a test names its
    skill after `@`, a training task draws one."""
    task, _, skill = task.partition("@")
    skill = skill or rng.choice(skills)
    in_words = f"{skill}_words"
    if task in ("digits", "held_digits"):
        r = problem(skill, rng, True if task == "held_digits" else None, table)
        return turns_of(lang, r)[0]
    r = problem(skill, rng, task.startswith("held"), table)
    r = dataclasses.replace(r, kind=in_words)
    if task in ("via", "held_via"):
        return via(lang, r, stage if task == "via" else 0)
    form = rng.choice(("to_digits", "from_digits")) if task == "bridge" else "words"
    return turns_of(lang, dataclasses.replace(r, form=form))[0]


class NotationRun(Run):
    def __init__(self, args):
        super().__init__(args)
        self.lang = Language.load(args.lang)
        self.skills = tuple(args.skills.split(","))
        self.stage = 0

    def record(self, name: str, rng: random.Random, split: str):
        q, a = text(name, self.lang, rng, self.skills, self.a.table, self.stage)
        return encode(f"> {q}\n< ", a, "bytes")

    def test_set(self, name: str):
        if name not in self.tests:
            rng = random.Random(10_000 + zlib.crc32(name.encode()) % 997)
            self.tests[name] = [self.record(name, rng, "test") for _ in range(self.a.test_n)]
        return self.tests[name]


def examples(lang: str, n: int = 2) -> dict:
    language, rng = Language.load(lang), random.Random(3)
    return {task: [text(task, language, rng) for _ in range(n)]
            for task in ("digits", "words", "bridge", "via", "held_words")}


def main(argv: list[str] | None = None) -> None:
    ap = base_parser()
    ap.set_defaults(vocab="bytes", pos="rope", budget=8000, eval_every=500)
    ap.add_argument("--lang", default="uk", choices=sorted(VIA))
    ap.add_argument("--skills", default=",".join(SKILLS), help="the skills, comma-separated")
    ap.add_argument("--table", type=int, default=0, help="mul_table as the products of 2 to this")
    ap.add_argument("--examples", action="store_true", help="print records of every task and stop")
    a = ap.parse_args(argv)
    if a.examples:
        print(json.dumps(examples(a.lang), ensure_ascii=False, indent=1))
        return
    if a.arm not in MIXES:
        sys.exit(f"--arm is one of {', '.join(MIXES)}")
    run = NotationRun(a)
    watch = list(tests(run.skills))
    if a.arm == "drop":
        for stage, share in enumerate(DROP):
            run.stage = stage
            run.phase(f"drop{stage}", MIXES[a.arm], {}, 0, watch, fixed=round(a.budget * share))
    else:
        run.phase(a.arm, MIXES[a.arm], {}, a.budget, watch, fixed=a.budget)
    out = {"exp": "notation", "arm": a.arm, "seed": a.seed, "lang": a.lang,
           "params": sum(p.numel() for p in run.model.parameters()),
           "config": {k: v for k, v in vars(a).items() if k != "out"},
           "seconds": round(time.perf_counter() - run.t0, 1), "steps": run.step,
           "final": {t: run.curve[-1][t] for t in watch}, "curve": run.curve}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("arm", "seed", "lang", "final", "seconds")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
