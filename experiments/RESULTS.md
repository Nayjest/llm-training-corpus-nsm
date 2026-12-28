# What the skill experiments found, in practice

Eighteen rules for building symbolic skill data and training small models
on it. Each rule has the number that supports it and the place where it
is already applied. The evidence is in [README.md](README.md) (findings F1–F37)
and the reports it links.

The setting: 81 elementary skills, from copying and counting through
arithmetic, number bases, brackets and expressions to progressions, a
ring and Collatz steps. Each skill is generated fresh, held out by a key
of its inputs, and trained on a small GPT (0.03–6.4M parameters). Rules
12 and 14–17 come from the main model (8.9M parameters), which learns
the skills on top of its four-language text.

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
| 10 | **Split numbers into single digits in the tokenizer.** | On the main BPE, arithmetic skills fail at 4 × 128 (22/26: `add_100`, `mixed_addsub`, `mul_large_scratch`, `div_floor`). With digits split, 26/26 (F19) | every tokenizer of `training/` splits digits, a config cannot glue them, `training.check_digits` checks it (#374, #414); text without digits keeps the same tokens |
| 11 | **Train the lengths you need.** A skill is learned at any length it is trained on; it does not reach lengths it has not seen. | Trained at one size, 41 of 52 size-dependent skills are learned at every size, the longest included. At twice the trained length, 0 of 29 copy and edit skills pass, with rotary, no or randomised positions (F14, F21) | the corpus generators draw lengths up to what the model must handle |
| 12 | **Write the problems in words as well as in digits.** In digits alone they do not help natural text. | Valid answers in the text that say a number, at 10 epochs of text: +4.4 points at 32,000 records a skill with the 15 kinds in words, +6.8 at 128,000; in digits alone −0.7 and −6.4. With 20–40 epochs text alone catches up (−0.6 to +0.6). The probe's larger gains were partly recall of facts the stream also drew (F24, F10, F31) | `[skills] notation = "both"` in `training/` |
| 13 | **Know what one pass computes; write steps for the rest.** | The answer alone is learned for sums and differences to 6 × 6 digits, quotients and remainders only when the quotient has one digit, products to about 3 × 3 (F20, F6) | the symbolic kinds with steps (0.14.0) |
| 14 | **Add the skills on top of the text, counted in records a skill, and train enough text that they cost nothing.** | At 8.9M a skill passes at a median of 3,700–8,400 records, 14 times fewer than at 0.8M alone. 32,000 a skill pass 58 of 79; with 10 epochs of text they cost +4.3 thousandths of a bit, with 20 epochs nothing. With 20 epochs, the gate and words, 128,000 a skill pass 71 of 79 for +2.2 thousandths and no answers lost; with 30 epochs they pass 69 and model the text 5.3 thousandths better than text alone, every answer kept. In the chat model they add about 40 of 455 bench cases in chat (F22, F26–F28) | `training/configs/qwen3-s.toml`: 30 epochs of text, 128,000 records a skill |
| 15 | **Spread the skills over the whole run under a strict mastery gate.** No final phase, no blocks. | Gated 61.0 skills, even 58.0, at the same cost to the text. A final phase passes 63.7 at ten times the cost; blocks pass 43.3 and forget 16.7 (F23) | `[skills] schedule = "gated"` |
| 16 | **Never let a wrong answer into the data.** | Records with wrong answers cost 3.1–3.3 points of the text's number answers (F25) | the validator answers every question again from the text |
| 17 | **Keep the skills in every phase of training.** A phase without them erases them. | The chat model's chat phase, 2% more steps on the corpus's records alone, takes the recipe from 71.0 to 40.7 skills in the chat template; answers of several steps fall from about 1.00 to 0.00. Turns already ended without it (F28) | `qwen3-s-c` and `qwen3-m-c`: skill rows in the chat phase at the main phase's share (#414); after it 83–86 of 104 kinds pass in the template (M 90) |
| 18 | **Let an answer in words write the digits first.** A fact seen only in digits reaches words through that line, not without it. | Products of the table trained in digits and never shown in words: 0% right in words with words alone, 6% with the old bridges, 66% when the answer writes the problem in digits first («10*4=40, тобто сорок»). Dropping the line once learned brings nothing straight into words, nor does a model eight times the size (F29, F30, F34) | the `via` form of 17 kinds in words, `nsm/core/symbolic/words.py` (#418) |

## What is still open

- A fact seen only in digits, answered straight in words: 9–20% at 0.8M with any form, including `via` with its line dropped (F29, F30), and 3–17% at 6.4M (F34, one seed). Whether the main model with the `via` form answers held-out facts in words is measurable cleanly from datasets 0.20.0, which keeps the probe's facts out of the release's steps (#432).
- The main model's budget: the recipe of rule 14 re-reads the release 30 times and takes 3.6–4.0 hours on one RTX 3090. One pass over a fresh pool takes 24 minutes for 198 of 495 bench cases and 40 skills, 68 minutes at three times the steps for 237 and 65, and the gains flatten near that hour (F35). M at an hour is not measured.
- More epochs repeat the same text: from 10 to 40 epochs text alone answers 5.1 points more and models the text 14 thousandths of a bit worse, and the skills only slow that (F27). Whether more distinct text gives the answers without the cost is untested.
- Eight skills the recipe does not pass at 128,000. Three are answers one pass cannot compute (`mul_large`, `binary_enc`, `div_mod`); their written-steps kinds pass, so the chat models leave the answer-only kinds out (`[skills] limits`, #414). Five need more records (`is_prime`, `ring_multiturn`, `digit_prod`, `hex_dec`, `gcd_small`). Five kinds in words do not pass either, `sub_small_words` and `div_mod_words` among them. The same eight stay at 30 and 40 epochs of text.
- The chat model's chat phase: with skill rows it keeps the skills (rule 17), but at 3,233 steps of loss on answers alone it raises the text's bits from 0.236 to 0.350 a character and gains no answers. A phase near its old length (about 700 steps) is untested.
- Length generalisation for the main model (rule 11).
- Text written by people. Every rule above is measured on the corpus's own records. On Belebele (four languages) and SVAMP (English) every chat model answers at the level of a guess, with the skills or without: 23–69 of SVAMP's 1,000 problems, below the 77 of a reply «2» every time, and 25.6–27.9% of Belebele's choices against 25% by chance (F37). The skills can help there only once the model reads such text; how much text written by people that takes, at what size, is not measured.

## Charts

![Measured dependency graph](catalogue/img/dependency_graph.svg)

![Skills learned by depth and width](catalogue/img/sizes.svg)

![What the skills cost the main model's text, and what they do to its number answers](../training/skills_over_text/figures/cost_and_transfer.svg)
