# Catalogue: the pilot's 81 skills under the recipe

Plan items 1–3 of [experiments/README.md](../README.md). The
symbolic-foundations pilot (PR #289) defined 81 skills on five levels.
They run from copying and counting through small arithmetic, brackets,
bases and division to composition and iteration. Its screen called 37
of them "not learnable at budget", and found that prerequisites barely
help. The skill-unlock experiments then found that the pilot's setup,
not the model, explained most of that ([F1–F5](../README.md#key-findings)).
This folder retrains all 81 skills with the fixes, so that the
conclusions rest on the whole catalogue and not on multiplication alone.

- **C1, each skill alone** ([`run.py`](run.py)): which skills a 0.8M
  model learns, how fast, and how much the notation and the surface
  cost.
- **C2, transfer edges** ([`transfer.py`](transfer.py)): do the
  pilot's prerequisites make a skill learn faster than from scratch,
  and than scrambled prerequisites?
- **C3, one model for all skills** ([`mix.py`](mix.py)): does the order
  of skills (uniform, mastery-gated, gated by the prerequisite graph,
  or by learning progress) let one model learn more skills sooner?

## Setup

**Skills.** The pilot's generators and texts, copied unchanged
([`cases.py`](cases.py), [`strings.yaml`](strings.yaml); 81 skills,
their levels and prerequisites). Its validator recomputes every
answer from the record's own text; [`test_run.py`](test_run.py) runs it
on every skill, arm and split.

**What changed from the pilot.**

| | pilot | here |
|---|---|---|
| records | a fixed pool of 160–192 per skill | fresh from the generator every step |
| test | 24 records | 512 held-out records, and 256 longer ones |
| split | a hash of the problem; a fifth of every fact table held out | a hash of the problem with commutative operands sorted (a+b and b+a share a key); a skill with at most 150 distinct problems is a fact table, trained in full and tested on recall (14 skills) |
| steps | up to 405 at batch 128 | up to 10,000 at batch 256, plus 1,000 after the threshold |
| measure | best content accuracy over 4 checkpoints | steps to 90% exact match of the whole answer, 3 seeds |
| positions | learned absolute | rotary |

**Arms (C1).** `canonical`: the first English frame and clause of the
skill, no header, so each skill has one fixed prompt. `lsb`: the same
with every number written least-significant digit first (prompt and
answer). `surface`: the pilot's own surface, a random language of four,
header of six and clause template.

```
canonical   Compute: Compute 33+16.\n< 49
lsb         Compute: Compute 33+61.\n< 94
surface     SUMY DO STU\nPolicz: Dodaj: 33+16.\n< 49
```

**Model.** 4 layers, width 128, 4 heads, rotary positions, byte
vocabulary: 0.8M parameters, the pilot's size. AdamW at 1e-3, as in
[skill_unlock](../skill_unlock/README.md#4-setup).

## Results

C1 (729 runs, $2.65 on vast.ai, plus $1.93 for a first launch that ran
out of credit), C2 (456 runs, $1.71) and the `trace` arm (39 runs,
$0.35), C3 (24 runs, $2.21) and C3b (12 runs, $0.64) are complete.
`python -m experiments.catalogue.analyze` writes every table to
`results/summary.md` and the map to `img/c1_map.svg`.

![C1 map](img/c1_map.svg)

**67 of the 81 skills are learned alone in one pass.** With one English
prompt, at least 2 of 3 seeds reach 90% held-out exact within 10,000
steps for 67 skills; the median skill needs 500 steps, and 56 need at
most 1,000. Numbers written least-significant digit first teach 70,
the pilot's four-language surface 58:

| level | skills | pilot: learnable / partial / not | one English prompt | numbers reversed | 4 languages, 6 headers |
|---|---:|---|---:|---:|---:|
| L0 | 27 | 12 / 7 / 8 | 26 | 26 | 23 |
| L1 | 19 | 7 / 3 / 9 | 19 | 19 | 19 |
| L2 | 20 | 4 / 5 / 11 | 15 | 16 | 11 |
| L3 | 11 | 2 / 3 / 6 | 5 | 7 | 3 |
| L4 | 4 | 1 / 0 / 3 | 2 | 2 | 2 |
| all | 81 | 26 / 18 / 37 | **67** | **70** | **58** |

**The pilot's "not learnable" was mostly its budget.** Of the 37 skills
its screen called not learnable, 26 are learned with one prompt and 22
even in its own surface: `powers_small` in 250 steps, `ring_multiturn`
750, `sort_seq` 1,000, `digit_prod` 1,500, `digit_sum` 2,250 (medians,
surface). Every skill it called learnable is learned.

**What one pass does not teach.** Fourteen skills stay below 90% with
one prompt. Thirteen compute through several steps, and twelve of them
write only the result: integer division and remainder (`div_floor`,
`div_mod`, and `div_steps`, whose pilot trace guesses the quotient in
its first line),
binary and octal encoding, multiplication of large numbers, expressions
with precedence or brackets, shifts in a byte, progressions,
`ring_direct` and `collatz_steps`. Writing numbers least-significant
digit first rescues three of them (`oct_enc`, `mul_large`,
`precedence_expr`). One, `continue_count`, cannot be learned as
written: the pilot continues the count by one number in two records of
three and by two in the third, and the prompt never says which. Every
seed stops at 0.666 with one prompt and with reversed numbers (0.721 in
the surface).

**Learned is not length-general.** On the pilot's longer inputs, 27 of
the 67 learned skills keep 90%: the arithmetic facts and bounded
answers (`add_100`, `mul_table`, `is_prime`, `gcd_small`,
`factorial_val`). Twenty-nine fall below 10%: every copy, insert,
delete, swap and count skill, whose answer grows with the input. The
same wall as F9: positions seen in training are the only ones used.

**The pilot's surface caps trace skills at 5/6.** Its `chat` and
`chat_think` headers give the same prompt, with the system line
"Answer with the result only.":

```
<|im_start|>system
Answer with the result only.<|im_end|>
<|im_start|>user
Compute: Show the steps of 88+86.<|im_end|>
<|im_start|>assistant
```

After `chat` it expects `88+86=80+80=160 ; 8+6=14 ; 88+86=174`; after
`chat_think`, `<think>18+43=10+40=50 ; 8+3=11</think>` and then `61`.
Nothing in the prompt says which, so on trace skills a third of the
records is a coin toss, which costs a sixth. `add_column`, `sub_column` and
`mul_large_scratch` reach at best 0.850–0.861 in all 9 surface runs; the
canonical prompt passes them in 500–1,750 steps.

**Saying when to think removes the cap.** In `surface_fixed` a record
whose answer thinks says so in its system line ("Think step by step
inside <think>, then give the result.", in its language). With nothing
else changed, the three skills pass 90% in 500 (`add_column`), 500
(`sub_column`) and 1,500 steps (`mul_large_scratch`), one seed each,
reaching 100%, 100% and 98%.

**C2: prerequisite drills first unlock nothing.** Each of the 76 skills
with prerequisites in the pilot's graph was trained after its
prerequisites reached 95% (or 5,000 steps), with 20% replay, against
the same number of steps of the prerequisites with scrambled answers
(456 runs, $1.71). Thirty-one targets take 1,000 steps or more alone,
so a gain can show:

| verdict | targets with room | all targets |
|---|---:|---:|
| learned only after the prerequisites by the median rule (`ring_direct`: 2/3 seeds, against 1/3 alone and 1/3 after scrambled drills) | 1 | 1 |
| target phase at most 0.8 of alone, and shorter than after scrambled drills | 6 | 9 |
| neutral | 6 | 41 |
| slower | 5 | 12 |
| learned neither way | 13 | 13 |

The thirteen learned neither way are the skills one pass cannot teach,
`continue_count` among them: mastered prerequisites do not unlock them.
Where drills help, the text shape does much of it: `paren_eval` takes
4,750 steps alone, 750 after scrambled drills and 250 after real
ones; in 9 of the 31, scrambled drills alone cut the target phase by
a fifth or more. Counting the drill steps, drills first beat learning
alone only for `find_symbol` (2,750 against 6,250) and `mixed_addsub`
(4,250 against 4,500). `ring_direct` reaches 90% in 2 of 3 seeds after
real prerequisites, 1 of 3 after scrambled ones and 1 of 3 alone: no
evidence that the prerequisites unlock it. The full table is in
`results/summary.md`.

**C3: one model for all 81 skills; curricula forget.** One model trained
on all skills for 40,000 steps, under four schedules, two sizes and 3
seeds (24 runs, $2.21):

![C3 curves](img/c3_curves.svg)

| model | schedule | mastered at some check | of those, failing at the end | passing at the end |
|---|---|---:|---:|---:|
| 0.8M | uniform mix | 54.7 | 4.7 | **50.0** (48–51) |
| 0.8M | gated, 20% kept for mastered skills | 63.7 | 22.0 | 42.0 (34–48) |
| 0.8M | prerequisite graph, 20% kept | 61.7 | 20.7 | 41.0 (40–42) |
| 0.8M | learning progress, 20% kept | 66.3 | 24.3 | 42.0 (39–45) |
| 3.2M | uniform mix | 59.0 | 6.3 | **52.7** (52–54) |
| 3.2M | gated | 70.3 | 23.7 | 46.7 (44–48) |
| 3.2M | prerequisite graph | 68.0 | 21.3 | 46.7 (43–49) |
| 3.2M | learning progress | 69.7 | 25.0 | 44.7 (43–47) |

The curricula reach more skills sooner (learning progress: 60 mastered
at 13,000–17,000 steps; the uniform mix at 0.8M never) but lose a third
of them once their share drops to 20%. The uniform mix's limit is data
per skill: each gets about 500 steps' worth in 40,000, every skill it
passes in all seeds needs at most 1,000 alone, and 13 of the 14 it never
passes need 1,000–9,750 alone.

**C3b: keeping more for mastered skills trades speed for retention.**
The gated and learning-progress schedules again, 0.8M, 3 seeds, with
50% of each batch kept for the mastered skills, or each mastered skill
its uniform share, 1/81 (`cloud-c3b.yml`; 12 runs, $0.64):

| schedule | kept for mastered skills | mastered at some check | of those, failing at the end | passing at the end |
|---|---|---:|---:|---:|
| uniform mix | all, evenly | 54.7 | 4.7 | 50.0 (48–51) |
| gated | 20% | 63.7 | 22.0 | 42.0 (34–48) |
| gated | 50% | 57.3 | 10.3 | 47.0 (46–48) |
| gated | each its 1/81 | 52.3 | 3.0 | 49.3 (48–51) |
| learning progress | 20% | 66.3 | 24.3 | 42.0 (39–45) |
| learning progress | 50% | 61.3 | 13.7 | 47.7 (45–51) |
| learning progress | each its 1/81 | 60.7 | 10.3 | 50.3 (50–51) |

The more a schedule keeps for what is mastered, the less it forgets
and the fewer new skills it masters; none ends above the uniform mix.
At this size and budget a schedule only moves data between skills.

**C3c: a stricter mastery gate removes most of the forgetting.** The
same schedules counting a skill as mastered at 97% in two checks in a
row instead of 90% in one (`--gate 0.97 --gate-checks 2`; 12 runs):

| schedule | kept for mastered skills | of the mastered, failing at the end | passing at the end |
|---|---|---:|---:|
| gated | 20% | 3.3 (22.0 with the 90% gate) | **51.7** (51–53) |
| gated | each its 1/81 | 3.0 | 47.3 (46–48) |
| learning progress | 20% | 6.0 (24.3) | 47.7 (44–53) |
| learning progress | each its 1/81 | 1.0 | 50.3 (48–53) |

A skill that has just crossed 90% is not yet held; one that has held 97%
twice survives the drop to 20% of the batch. The gated schedule then
ends a little above the uniform mix (50.0, 48–51).

**Written steps teach ten of the thirteen.** `traces.py` writes steps
for the multi-step skills one pass cannot teach, each line a fact the
model learns alone, and `traces.check` verifies every line. With them
(the `trace` arm: same model, prompt and budget; 39 runs, $0.35), ten
are learned in all 3 seeds:

| skill | written steps, median steps to 90% | one pass | longer inputs, with steps |
|---|---:|---|---:|
| `binary_enc` | 500 | best 41% | 23% |
| `binary_dec` | 500 | 2/3, 3,250 | 26% |
| `shift_byte` | 750 | best 79% | 99% |
| `div_mod` | 1,000 | 1/3 | 93% |
| `ring_direct` | 1,000 | 1/3 | 3% |
| `collatz_steps` | 1,000 | best 54% | 68% |
| `paren_expr` | 1,250 | best 61% | 96% |
| `mul_large` | 1,500 | best 71% | 12% |
| `precedence_expr` | 1,750 | best 89% | 98% |
| `div_floor` | 4,500 | best 83% | 88% |

Long division, for example: `248//8` → `24//8=3 r0 ; 8//8=1 r0 ;
248//8=31`.

**What the steps still missed, and why.** Each result now keeps the
model's mistakes and its first wrong line (rule 8). `div_steps` (best
76%) and the progressions failed on a fact line no training record
shows: with 563 and 198 problems, a held-out record's division or sum
is often in no training record, and the model writes `87//9=9 r8` for
`87//9=9 r6`. On wider generators (`traces.WIDE`) the lines recur:

| skill | change | median steps to 90% |
|---|---|---:|
| `continue_count` | the prompt says how many numbers to write | 250 |
| `oct_enc` | repeated division by 8 | 750 |
| `div_steps` | divisors 2–12, quotients 3–60 (the pilot: 2–9, 3–15) | 1,000 |
| `hex_enc` | repeated division by 16 (one pass: 9,750) | 2,000 |
| `progressions_nth` | first terms to 99, steps to 30 | 2,250 |

`progressions_next` stops at exactly 0.557 in every seed: its 40
geometric problems leave 2–3 held out, all failed. With 396 it reaches
75–87%; its remaining mistakes subtract three- and four-digit numbers
in one line, which a trace should split into column steps.

**80 of the 81 skills are learned**, 67 in one pass and 13 with written
steps, a prompt that says what to write, or a wider generator. Second
round and wide arm: 30 runs, $0.46.

**S2: what one pass computes, and lengths.** `limits.py`, one seed,
378 runs ($2–3): the answer alone by operand digits, every
size-dependent skill at each size, and two position schemes for unseen
lengths.

![What one pass computes](img/one_pass_ops.svg)

Sums and differences are learned in one pass to 6 × 6 digits; quotients
and remainders only when the quotient has one digit (F20). Trained at one
size, 41 of the 52 size-dependent skills are learned at every size, the
longest included; at twice the trained length, no position embedding and
randomly started rotary positions leave the 29 length-losing skills at
0–23%, as plain rotary positions do (F21). The full tables are in
`results/summary.md`.

## Reproduce

```bash
export PYTHONPATH=. PYTHONIOENCODING=utf-8
python -m unittest experiments.catalogue.test_run
python -m experiments.catalogue.run --skill add_100 --arm canonical --verbose   # one run
python -m experiments.catalogue.run --tag c1 --list                            # the C1 grid: 729 runs
python -m training.cloud up experiments/catalogue/cloud-c1.yml                 # C1 on 12 vast.ai machines
python -m training.cloud up experiments/catalogue/cloud-c3.yml                 # C3 on 6 machines
python -m experiments.catalogue.analyze                                        # results/summary.md, img/*.svg
```
