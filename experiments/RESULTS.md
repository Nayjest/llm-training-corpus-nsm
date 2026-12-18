# What the skill experiments found, in practice

Thirteen rules for building symbolic skill data and training small models
on it. Each rule has the number that supports it and the place where it
is already applied. The evidence is in [README.md](README.md) (findings F1–F21)
and the reports it links.

The setting: 81 elementary skills, from copying and counting through
arithmetic, number bases, brackets and expressions to progressions, a
ring and Collatz steps. Each skill is generated fresh, held out by a key
of its inputs, and trained on a small GPT (0.03–6.4M parameters).

## The rules

| # | rule | evidence | applied in |
|---|---|---|---|
| 1 | **Generate fresh records; never train a skill from a small fixed pool.** | 3×3 products: a pool of 192 records stays at 1% after 6,000 steps; fresh records reach 98% in 500 (F1) | the skill stream in `training/` generates records on the fly (#351) |
| 2 | **The prompt must decide the shape of the answer.** Check every format before training. | Two formats where the prompt left the shape open capped skills at exactly 5/6 and 2/3. Said in the prompt, the same skills learn in 500 and 250 steps (F12) | corpus rule 13; the symbolic kinds of datasets 0.14.0 |
| 3 | **Most elementary skills are cheap.** Budget about 500 steps × 256 records per skill. | 67 of 81 skills learned alone in one pass; median 500 steps, 56 within 1,000 (F13) | sizes the skill stream |
| 4 | **Multi-step skills need written steps, each line a fact the model already knows.** | 12 more skills learned that one pass never learns, e.g. `div_floor` 83% best → 90% at 4,500 steps (F16) | the symbolic kinds write these steps (0.14.0) |
| 5 | **Steps teach only if their fact lines recur in training.** Generators must be wide enough. | `div_steps` on 563 problems: half the held-out records need a step no training record shows, best 76%. On a wider generator: 0 such records, learned in 1,000 steps (F16) | div_steps and progressions widened in the corpus (#356) |
| 6 | **A prerequisite helps only as a line inside the solution.** Training it first, separately, unlocks nothing. | 76 skills trained after their prerequisites: none that one pass cannot teach became learnable. Where they sped up, drills with scrambled answers did much the same (F15, chart below) | no "levels first" curriculum; steps are built from simpler skills' lines |
| 7 | **Mix skills uniformly, or gate mastery strictly; size by data per skill.** | One model, 81 skills: uniform keeps 50 at the end. A gated curriculum that counts a skill as mastered at 90% once keeps 42 and forgets 22 of what it mastered; at 97% in two checks in a row it forgets 3 and keeps 51.7 (F17) | the skill stream's default schedule (uniform); a strict gate for any curriculum |
| 8 | **Depth before width.** Two layers is the minimum. Four layers × width 64 (0.23M parameters) learns every skill of the panel. | One layer never learns them all (19/26 at 0.92M); 2 × 128 (0.46M) and 4 × 64 (0.23M) learn 26/26; 2 × 32 (0.04M) learns 15 (F18, chart below) | model size for skill experiments |
| 9 | **Bigger models learn each skill in fewer steps.** Size buys speed, not reach, once depth is enough. | Median steps 1,500 at 4 × 64, 1,000 at 4 × 128, 750–875 at width 256 (F18) | the size–speed trade-off for the main model |
| 10 | **Split numbers into single digits in the tokenizer.** | On the main BPE, arithmetic skills fail at 4 × 128 (22/26: `add_100`, `mixed_addsub`, `mul_large_scratch`, `div_floor`). With digits split, 26/26 (F19) | `digits = true` in `training/` (#374); text without digits keeps the same tokens |
| 11 | **Train the lengths you need.** A skill is learned at any length it is trained on; it does not reach lengths it has not seen. | Trained at one size, 41 of 52 size-dependent skills are learned at every size, the longest included. At twice the trained length, 0 of 29 copy and edit skills pass, with rotary, no or randomised positions (F14, F21) | the corpus generators draw lengths up to what the model must handle |
| 12 | **Symbolic records in digits do not help natural text.** | At 0.87% of tokens they are neutral; at 5% they cost about twice their share (F10) | open: the same problems in words, and skills on top of text (in progress) |
| 13 | **Know what one pass computes; write steps for the rest.** | The answer alone is learned for sums and differences to 6 × 6 digits, quotients and remainders only when the quotient has one digit, products to about 3 × 3 (F20, F6) | the symbolic kinds with steps (0.14.0) |

## What is still open

- Numbers and operations in words, crossed with digits, and their effect on text (rule 12).
- How to add skills on top of text: which phase, what share over time, how to keep the benefit of order.
- `progressions_next` (75–87%): its steps subtract four-digit numbers in one line; split into columns.
- Length generalisation for the main model (rule 11).

## Charts

![Measured dependency graph](catalogue/img/dependency_graph.svg)

![Skills learned by depth and width](catalogue/img/sizes.svg)
