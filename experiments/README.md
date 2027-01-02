# Foundations research: goal, findings, rules, plan

Read this before you design, run or report a training experiment.
Each finding below has already cost runs to learn. Each rule exists
because an earlier experiment broke it and its result had to be thrown
away.

## Goal

Find a small, efficient base of symbolic skills (copying, counting,
arithmetic, bases, brackets, sequences) and a training pipeline that
teaches a small transformer harder skills faster than plain training.
The skill set to cover is the 81 exercises of the first pilot
(`experiments/symbolic_foundations/CATALOGUE.md` on the
`exp/symbolic-foundations` branch, PR #289, levels L0–L4). So far one
family, multiplication, has been studied in depth. That depth was
needed to find the recipe. The next step is to apply the recipe to the
whole catalogue ([Plan](#plan)).

Every new experiment says in its PR which item of the [Plan](#plan) it
advances. A detour that advances none of them needs the owner's
approval before it runs.

## Where things are

| PR | folder | what it asked | answer |
|---|---|---|---|
| #289 (closed) | `experiments/symbolic_foundations` on `exp/symbolic-foundations` | do 81 skills on levels L0–L4 help each other? | "barely", but the setup could not detect it (F1) |
| #295, #296 | `nsm/core/symbolic.py`, [docs/symbolic.md](../docs/symbolic.md) | 27 kinds of the pilot as corpus records | in datasets since 0.11.0 |
| #356 | `nsm/core/symbolic/`, [docs/symbolic.md](../docs/symbolic.md) | the whole catalogue as corpus records, and fresh records for training | 79 of 81 skills (two answer in several lines); step formats of `catalogue/traces.py` |
| #301 | [skill_unlock](skill_unlock/README.md) | when do prerequisites help? | through the interface (F2–F5) |
| #315, #323 | [training/foundations](../training/foundations/README.md) | do symbolic records make text learn faster? | no, at `qwen3-s` scale (F10) |
| #325 | [skill_unlock §5.5](skill_unlock/README.md#55-boundary-map-operand-length--model-size--route) | does model size move the one-pass boundary? | no; a trace removes it (F6) |
| #342 | skill_unlock §5.5–5.6 | a split leak; how much thinking, when, how far | leak fixed; thinking is per shape (F7–F9) |
| #345 | skill_unlock §5.6, E4 | does thinking carry to unseen shapes when trained on many? | yes, with digit-place positions; not to more lines (F9) |
| #349, #353 | [catalogue](catalogue/) (C1–C3) | which of the pilot's 81 skills does the recipe teach, at what cost, and how do they combine? | C1: 67 of 81 alone in one pass, median 500 steps; the pilot's verdicts were its budget; two of its formats are undecidable; learned is not length-general (F11–F14). C2: drills first unlock nothing (F15). Steps, decidable prompts and wider generators teach all but one of the fourteen left: 80 of 81 (F16). C3: uniform mixing keeps the most; curricula forget a third (F17) |
| #346, #347 | `training/cloud` | the cloud credit ran out under C1 and C3; a cut connection ended a watch | `up` refuses a budget above the balance; a cut call is tried again |
| #351 | [training: the skill stream](../training/README.md#the-skill-stream) | the recipe (F1, F7, F10, rule 3) in the main training | `[skills]`: fresh records, held-out keys, per-skill steps to 90%; not run yet |
| #418 | [notation](notation/README.md) | does a skill learned in digits answer in words? which form of a record carries it over? | only through a digit line written in the answer (F29); dropping the line once learned does not internalise it (F30), nor does a model eight times the size (F34) |
| #433, #443 | [training](../training/README.md#layouts-and-the-chat-phase) | do the skills survive the chat model's chat phase, and where do the abilities flatten against training time and size? | with skill rows in the phase they do and every column gains; the gains flatten near an hour of S (F35) |
| #417–#430 | [translation](../docs/proposals/translation.md), [training](../training/README.md) | does a corpus with records in two languages teach the chat models to translate, and what does it cost the rest? | they answer in the language asked for, but the words are mostly wrong; on three seeds the rest of the bench loses nothing, and one seed moves it by about 10 of 495 (F32) |
| #473, #485 | [training](../training/README.md#book-vocabulary-at-l) | does a vocabulary of the training books, defined through simpler words, help the chat models? | not on the bench: 0.26.0's two seeds fall within 0.25.0's spread on the bench and probes; the thread probe rises in both; on text written by people, Belebele +0.8 points at the edge of chance and SVAMP 36.7 → 27.5 (F44) |
| #488, #489 | [Value + Gated confirmation](confirm_sat/README.md) | do selective values and a higher rate help after ten epochs and chat? | selective values raise exact validation accuracy but lose 18.33 of 977 greedy checks. Compile long runs and keep the scalar decoder (F45) |
| #465, #466, #472 | [training](../training/README.md#each-fact-in-many-forms-at-l) | does saying each fact and question in several forms of sentence help the chat models read wordings no record uses? | yes: `para_new` 31.9% → 35.8% and the bench 229.3 → 243.7 at L, every new seed above every old one; `para_seen` stays at 44% (F42) |
| #487, #494, #496, #501 | [dialogue](../docs/proposals/dialogue.md), [training](../training/README.md#longer-conversations-at-l-second-round) | do the moves the first round of L4 did not teach come with a few hundred records that show them? | no: 7 of 60 before, 6 of 40 after; the thread probe +7.7 of 96 on moves already shown (F46) |
| #470, #478, #479, #483 | [dialogue](../docs/proposals/dialogue.md), [training](../training/README.md#longer-conversations-at-l) | do longer chats with corrections and turns that point back teach the chat models to keep a thread? | on the turns the records show: corrections 1 → 6 of 12, the first capital 0 → 5; the rest of the bench +9 of 495 (F43) |
| #457, #458, #468 | [dialogue](../docs/proposals/dialogue.md), [training](../training/README.md#pretend-beyond-geography-at-l) | do pretend records beyond geography teach the chat models to keep to the text where the probe's facts are not in them? | no: names and the physical world stay within the seeds' spread; the geography gain was on the probe's own facts (F39) |
| #450, #453, #454 | [dialogue](../docs/proposals/dialogue.md), [training](../training/README.md#wordings-and-pretend-at-l) | do more wordings of a question and pretend records help the chat models read new wordings and keep to the text? | pretend records: grounding in geography 1.7 → 5.7 of 17, nothing beyond it; wordings: no gain on new ones (F36) |
| #459 | [skills_over_text/human.md](../training/skills_over_text/human.md) | do the skills help the chat models on text written by people (Belebele in four languages, SVAMP in English)? | no model answers above a guess, with the skills or without; the pair that differs only in the skills ties (F37) |
| #442, #444 | [dialogue](../docs/proposals/dialogue.md), [training](../training/README.md#one-size-up) | does one size up help the chat models talk, and where do they fail? | the bench rises with size (S 215, M 231, L 254 of 495), the wording and grounding probes do not (F33) |
| #376 | [training/skills-over-text.md](../training/skills-over-text.md) | how to add the skills to the main model on top of its text: records a skill, text epochs, steps, when the skills come, and whether their notation helps the text | a design, 23 configs and one launch (plan item 7); not run yet |
| #571 | [scaling](scaling/README.md), [docs/proposals/scaling.md](../docs/proposals/scaling.md) | how big, how long and on what data to train the chat models, by a method that a release or decoder can reuse | one law predicts a recipe's answers at any size and budget from one S run of it, within 0.6 points blind; size pays up to about L on a 3090 (F57); above L the answers follow the law but the chat bench stops growing at 10 epochs, so the chat model stays at L (F58) |

The practical rules, one line each, are in [RESULTS.md](RESULTS.md). The draft paper is [PAPER.md](PAPER.md).

## Key findings

The numbers are from the linked reports. The model is a 4-layer,
128-wide GPT of 0.8M parameters unless another one is named. "Steps"
are optimiser steps at batch 256.

- **F1. The pilot's null result came from its setup, not the model.**
  It gave each skill a fixed pool of 160–192 records and measured it
  at the floor of the learning curve (about 900 steps shared by 56–81
  skills). Its prerequisite graph followed a school curriculum rather
  than the computation. With a pool of 192 records, 3×3 multiplication
  stays at 1% after 6,000 steps; fresh records reach 98% in 500.
  1,024 unique records generalise as well as an endless stream; 512
  plateau at 84–88%.
- **F2. With a trace, a "hard" skill is easy.** The same model learns
  3×3 multiplication with a written trace in 583 ± 144 steps. The pilot
  reported 0% with and without its scratchpad.
- **F3. Prerequisites transfer, and the interface decides how much.**
  To reach 90% on the direct 3×3 answer: from scratch 18,375 steps,
  drills mastered first 11,125 (1.65×), trace then internalisation
  8,417 (2.2×, and the only route where all 3 seeds succeed).
- **F4. A trace made of prerequisite records makes separate drills
  redundant.** The trace teaches its own sub-skills: drills first save
  nothing. Scrambled drills in the same text shape cost steps.
- **F5. Format costs multiply.** Against the reference recipe:
  most-significant digit first 2×, the pilot's coarse scratchpad with
  that order 3×, a header and clause in four languages 2× (1.2× with
  RoPE). All of the pilot's choices together never reach 90%.
- **F6. Model size is not the lever at this scale; a trace is.** From
  0.22M to 3.2M parameters, every model learns 2×2 to 5×5 products
  with a trace in 250–1,750 steps (medians 250–1,500). Without one, no model passes 7% on
  4×4 (0 of 18 runs). Internalisation moves the one-pass boundary by
  about one operand digit.
- **F7. Check for leaks before you claim generalisation.** The first
  split put the mirror image (b×a) of 95% of 2×2 test pairs in
  training (577 of the 608 test pairs among all operands 0–99).
  After the fix the main results held (the trace route 18/18 on 3×3),
  but the direct 3×3 route fell from 10 to 6 of 18 runs.
- **F8. Thinking can be a third shorter and chosen by the model.**
  Writing only the running sums is learned as fast as the whole trace
  (all 54 runs reach 90%, in 500–2,000 steps, medians 500–1,500) with
  output 34–40% shorter. A model
  trained to think only on large shapes follows that rule: it thinks on
  0–6% of small problems and on all large ones. Its direct answers on
  small shapes are then right 36–90% of the time, against 100% with
  thinking.
- **F9. Thinking carries to unseen shapes only with digit-place
  positions and many shapes, and never to more lines.** Trained on 13
  shapes with learned positions, a model gets 0% on an unseen shape
  between them (4×3). Trained on 22 shapes (n, m = 1…5) with no
  position embedding and each digit's place in its number, every seed
  writes all three unseen shapes 100% right and a first number one
  digit longer (6×3) 96–100%. Rotary positions on the same data give
  0–36%. No setting writes a sixth call when training had at most five
  (0% on 3×6, 6×6, 7×7). Dropping operand copies from the trace does
  not help.
- **F10. Symbolic records do not transfer to natural text at corpus
  scale.** At 0.87% of tokens they are neutral, at 5% they cost about
  twice their share, and read first until learned they are the worst
  arm. Any transfer will need shared notation (numbers and steps
  written in the records' own text).
- **F11. Most of the pilot's "not learnable" verdicts were its budget.**
  With fresh records and up to 10,000 steps, 26 of the 37 skills it
  screened as not learnable reach 90% in at least 2 of 3 seeds with one
  English prompt, and 22 even in its own four-language surface: among
  them `powers_small` in 250 steps, `ring_multiturn` 750, `sort_seq`
  1,000, `digit_prod` 1,500, `digit_sum` 2,250 (medians, surface).
  Every skill it called learnable is learned.
- **F12. Two of the pilot's formats cannot be learned as written,
  because the prompt does not decide the answer.** Its `chat` and `chat_think` headers give the same
  prompt, with the system line "Answer with the result only.". `chat`
  expects the whole trace; `chat_think` expects the trace inside
  `<think>` and then the result. Nothing in the prompt says which, so
  exact match stops near 1 − 1/6: `add_column`, `sub_column` and
  `mul_large_scratch` reach at best 0.850–0.861 in all 9 surface runs
  at 10,000 steps. When the system line of a thinking record asks for
  thinking (`surface_fixed`), the same three pass in 500, 500 and
  1,500 steps (one seed each). `continue_count` continues a count by one
  number in two records of three and by two in the third, and the
  prompt never says which: every seed stops at 0.666 with one prompt
  and with reversed numbers (0.721 in the surface).
- **F13. One pass teaches most of the catalogue; multi-step skills need
  their steps.** With one English prompt, 67 of the 81 skills reach 90%
  alone, the median in 500 steps and 56 within 1,000. Thirteen of the
  other fourteen compute through several steps: division and
  remainder, binary and octal encoding, large products, expressions
  with precedence or brackets, byte shifts, progressions, a ring
  position after a net move, Collatz steps. Twelve of them write only
  the result; `div_steps` writes the pilot's trace, which guesses the
  quotient in its first line.
  Numbers written least-significant digit first rescue three
  (`oct_enc`, `mul_large`, `precedence_expr`; 70 in all); the pilot's
  four-language surface teaches 58.
- **F14. Learned is not length-general.** On the pilot's longer
  inputs, 27 of the 67 learned skills keep 90%: arithmetic facts and
  bounded answers. Twenty-nine fall below 10%: every copy, insert,
  delete, swap and count skill, whose answer grows with its input. The
  wall of F9 again: only positions seen in training are used.
- **F15. Prerequisite drills first unlock nothing; where they help, the
  text shape does most of it.** For every skill with prerequisites in
  the pilot's graph (76), the prerequisites were trained first to 95%,
  then the target with 20% replay, against the same steps of drills
  with scrambled answers. None of the thirteen multi-step skills one
  pass cannot teach is learned this way: `ring_direct` reaches 90% in
  2 of 3 seeds after real prerequisites (8,750 and 9,750 steps), in 1
  of 3 after scrambled ones (8,000) and in 1 of 3 alone (6,250), which
  is no evidence of unlocking. Of the 31 targets slow enough to show a
  gain (1,000 steps alone or more), 6 learn faster in their own phase
  after real drills than both alone and after scrambled ones (`paren_eval` 250 steps against 4,750 alone
  and 750 after scrambled drills). In 9 of the 31, scrambled drills
  alone already cut the target phase by a fifth or more. Counting the
  drill steps, drills first beat learning alone only for `find_symbol`
  and `mixed_addsub`. With F4: a skill's prerequisites
  help when they are lines of its trace, not when they are trained
  beside it.
- **F16. Written steps teach what one pass cannot.** For the thirteen
  multi-step skills one pass does not teach, a trace whose every line
  is a fact the model learns alone (long division, a product one digit
  at a time, innermost brackets first, a shift as doublings or
  halvings) teaches ten, each in all 3 seeds, at medians of 500–1,750
  steps (`div_floor` 4,500) with the same model and budget. With them
  76 of the 81 skills are learned. Steps carry to longer inputs where
  each line stays the same size (expressions, shifts, division: 88–99%)
  and not where the lines grow with the input (binary, large products,
  the ring: 3–26%). A trace teaches only if its fact lines recur in
  training: in the pilot's small universes (`div_steps` 563 problems,
  `progressions_next` 198) a held-out record often needs a step no
  training record shows: 1,544 of 3,000 held-out `div_steps` records
  against 20,000 training records, counting the only line of a
  one-line problem and the lines before the answer otherwise (0 of
  3,000 on the wider generator), and every held-out `progressions_next`
  record's `t6=…` line. The model's first wrong line is that step
  (`87//9=9 r8` for `87//9=9 r6`). On wider generators `div_steps` is
  learned in 1,000 steps and `progressions_nth` in 2,250; told how many
  numbers to write, `continue_count` in 250; octal and hexadecimal by
  repeated division in 750 and 2,000. With all of these, 80 of the 81
  skills are learned. The last, `progressions_next`, reaches 76–86%
  at 0.8M even with every subtraction and addition of three digits or
  more written in columns. Its first wrong line is one wrong line of up
  to 35: a digit taken from the wrong place (`1-3` for `3-3`, `0*5` for
  `2*5`), a two-digit sum in one line (`88+66=148`), or a small number
  added to a round one (`16+2000=2116`). The 8.9M main model learns it
  (F22), but the catalogue's model at the same depth and width (8 layers
  × 256, 6.4M with bytes) does not: alone for 10,000 steps it reaches 88%
  at best and ends at 81% (one seed), its first wrong line still a digit
  from the wrong place (`5-3=8` after `10-2=8`). Depth and width alone
  do not explain the main model's pass.
- **F17. In one model, a schedule that takes data off mastered skills
  learns more of them and forgets a third.** One 0.8M model trained on
  all 81 skills for 40,000 steps passes 50 at the end with a uniform
  mix (48–51 over seeds; 52.7 at 3.2M). Gating mastered skills down to
  20% of each batch, following the prerequisite graph, or sampling by
  learning progress masters more at some check (62–66; 68–70 at 3.2M),
  and progress sampling reaches 60 mastered at 13,000–17,000 steps,
  where the uniform mix never gets there at 0.8M. But they lose 21–25
  of those by the end and pass only 41–42 (45–47 at 3.2M). The uniform
  mix's limit is data per skill: 40,000 steps over 81 skills give each
  about 500 steps' worth, and every skill it passes in all seeds needs
  at most 1,000 alone; 13 of the 14 it never passes need 1,000–9,750
  alone. Keeping more for mastered skills (C3b, 0.8M) trades
  speed for retention and never beats the uniform mix: gated loses
  22, 10 or 3 of its mastered skills and ends at 42.0, 47.0 or 49.3
  with 20%, 50% or each its uniform 1/81 kept; learning progress ends
  at 42.0, 47.7 or 50.3. At this size and budget a schedule moves data
  between skills; the total is set by the data each skill gets. A
  stricter mastery gate removes most of the forgetting (C3c): counting
  a skill as mastered at 97% in two checks in a row instead of 90% in
  one, the gated schedule with 20% kept loses 3.3 mastered skills
  instead of 22 and ends at 51.7 (51–53 over seeds), the most of any
  schedule; learning progress ends at 47.7 with 20% kept and 50.3 with
  each its uniform share.

- **F18. Depth before width; four layers of width 64 learn every skill
  tried.** A panel of 26 skills covering the catalogue's families (the
  multi-step ones with their written steps), each alone, at depths 1–8
  and widths 32–256 (S1, one seed): one layer never learns them all
  (19/26 at 0.92M parameters), two layers of width 128 (0.46M) and four
  of width 64 (0.23M) learn 26/26, two of width 32 (0.04M) learn 15.
  Past that, size buys speed: median steps 1,500 at 4 × 64, 1,000 at
  4 × 128, 750–875 at width 256.
- **F19. A BPE that glues digits costs the arithmetic skills.** At 4 × 128
  the main model's BPE tokenizer learns 22 of 26 (`add_100`,
  `mixed_addsub`, `mul_large_scratch` and `div_floor` fail on digits it
  cut into arbitrary pieces); the same BPE with each digit on its own
  learns 26/26, as bytes do. At 2 × 64: 19/26 against 22/26 (bytes
  24/26).

- **F20. One pass computes sums and differences, not quotients.** The
  answer alone, by operand digits (S2, 4 × 128, one seed): a+b and a−b
  are learned at every shape up to 6 × 6 digits (500–7,000 steps); a//b
  to six-digit dividends when the divisor has one digit (250–2,000),
  and with a longer divisor only when both numbers have the same
  number of digits, so the quotient has one (otherwise best 1–87%); a%b
  only for one-digit quotients (2 × 2 in 2,500 steps, 4 × 4 in 9,000;
  otherwise 0–88%). Products stop near 3 × 3 (F6). Anything else needs
  written steps.
- **F21. Trained at a length, a skill is learned at that length; the
  step to an unseen length is what fails.** Each of the 52
  size-dependent skills trained and tested at one size at a time (S2):
  41 are learned in one pass at every size up to the longest (copying
  32 symbols in 250 steps). Failures at the smallest size are small
  universes again (`binary_dec`, `is_prime`, `oct_enc`). Trained on the
  usual mix and tested at twice the longest trained length, the 29
  skills of F14 stay at 0–23% with no position embedding and with
  rotary positions started at a random place in training, as with
  plain rotary positions: train the lengths you need.
- **F22. On top of a general model's text, a skill needs thousands of
  records, and twice the text pays for them.** The 79 skills of
  `nsm.core.symbolic` added to the corpus of `qwen3-s` (8.9M), 10
  epochs of text, three seeds
  ([training/skills-over-text.md](../training/skills-over-text.md)):
  8,000 / 32,000 / 128,000 records a skill pass 41 / 58 / 68. A skill
  passes at a median of 3,700–8,400 records, about 14 times fewer than
  the 0.8M model needed alone. The text pays in proportion to the
  skills' share of the rows: natural valid bpc +1.5 / +4.3 / +19.5
  thousandths over text alone, natural answers within a point up to
  32,000. With 20 epochs of text, 32,000 a skill cost nothing (bpc
  −0.8, valid answers −0.3, probe +1.2) and pass 55.7; the 20 epochs
  alone add 3.3 points of answers. XS (4.5M) passes 31 / 53 / 61 at a
  higher cost (+3.3 / +7.2 / +25.6 thousandths). `progressions_next`, which the 0.8M model never
  learns, passes at 8.9M (94–96% at 128,000), though not alone at the
  same depth and width (88%, F16). Never passed at 128,000:
  `mul_large`, `binary_enc` and `div_mod` answered in one pass (their
  written-steps kinds pass), and seven that the catalogue learned
  alone from 64,000–830,000 records.
- **F23. A strict mastery gate adds skills for free; a final phase or
  blocks do not pay.** At 32,000 a skill: the even spread 58.0; C3c's
  gate (97% in two evaluations, a fifth of the skill rows to mastered
  skills) 61.0 (+5, 0, +4 by seed) at the same cost to the text; easier
  skills first 58.3; a rising share 59.0 at four times the cost; a final
  phase in the decay 63.7 at ten times the cost (+40.7 thousandths,
  −4.2 points of answers); blocks 43.3, forgetting 16.7 of the skills
  they had passed (1–2 in the other arms).
- **F24. Problems in words help the text's numbers; problems in digits
  do not.** Natural answers whose line says a number, about 7,600 in
  valid and probe: text alone 60.4% right. In digits: +0.1 points at
  32,000 and −5.2 at 128,000. With the 15 kinds in words beside their
  digit siblings: +6.9 at 32,000 (3.7, 8.9, 8.1 by seed) and +10.2 at
  128,000 (10.4, 10.4, 9.8). The gain is on records that say numbers in
  words (+3.0 and +5.6 points of their answers), not on records with no
  number (−0.1, −0.7). The words arms lose 0.7 digit skills at 32,000.
  F10 holds for digits; shared notation transfers.
- **F25. Wrong answers teach the text wrong numbers.** The scrambled
  controls, the same questions with every answer's numbers wrong, cost
  3.1–3.3 points of number answers against text alone, most on records
  with digits. Against them the digits arm gains 3.5 points; against
  text alone it gains 0.1. A claim of transfer to text needs text alone
  as a control, not only the scrambled one.
- **F26. The winners add up, and twice the text nearly pays for
  128,000 records a skill.** One arm with every stage's winner: 20
  epochs of text, the strict gate, the problems in digits and words;
  three seeds, $2.54.
  - At 32,000 a skill it passes 57.3 skills (55.7 in digits, spread
    evenly) and keeps the text: bpc −0.7, valid −0.1, probe +1.5,
    number answers +1.4.
  - At 128,000 it passes 71.0 in every seed, the most of any arm, and
    10 of the 15 kinds in words. The text pays +2.2 thousandths
    (+19.5 at 10 epochs) and no answers: valid −0.0, probe +2.8, number
    answers +3.2 (3.6, 1.9, 4.1 by seed).
  - Against text alone at 10 epochs it answers 3.2 points more of
    valid, 4.6 more of probe and 15.9 more of number answers.
  - Twice the text alone already lifts number answers from 60.4% to
    73.1%, so the words add +3.2 on top of it instead of +10.2.
  - Never passed: `ring_multiturn`, `mul_large`, `div_mod`,
    `binary_enc`, `is_prime`, `hex_dec`, `digit_prod`, `gcd_small`.
    `partition` and `insert_after_marked` now pass.
- **F27. With 30 epochs of text, 128,000 records a skill cost the text
  nothing.** The F26 recipe at 128,000 with 30 and 40 epochs of text,
  beside text alone at the same epochs; three seeds each, $7.19.
  - Text alone answers more with every epoch and models the text worse:
    from 10 to 40 epochs its bpc rises from 0.1919 to 0.2058 while valid
    answers gain 5.1 points and number answers 19.0.
  - The recipe slows that decline: bpc −5.3 thousandths at 30 epochs
    and −11.5 at 40 against text alone at the same epochs, most on
    records without numbers (−11.4, −17.2), least on records with
    numbers in digits (−0.9, −5.4). Answers are kept or better: valid
    +0.2 / +0.1, probe +2.3 / +2.1, number answers +2.3 / +2.7. Both
    pass the text test.
  - It passes 69.0 skills at both (71.0 at 20 epochs); skills passed at
    20 epochs fall below 90% in some seeds, `partition` most (0.98, then
    0.73 and 0.67). The same eight stay unpassed.
  - At 30 epochs it models the text as well as text alone at 20 (bpc
    0.1929 for both) and answers 1.3 / 3.3 / 6.5 points more of valid /
    probe / number answers. At 40 it answers the most of any arm: 86.7 /
    82.0 / 82.1. It takes 1.7–2.1 times the GPU time of text alone at
    the same epochs.
- **F28. In the chat model the skills help the chat, and its chat
  phase erases half of them.** The F27 recipe at 30 epochs with the
  chat model's layouts and chat phase, against the same without skills;
  three seeds each, $3.28. Both models asked in the chat template too
  (`training/skills_over_text/chat_eval.py`, `training.bench --chat`).
  - Before the chat phase it is F27 again: 70.0 skills, bpc −3.4
    thousandths, valid +0.1, probe +2.3, number answers +4.7. In the
    chat template it passes 71.0 skills, answers valid +2.1, probe +4.0
    and number answers +12.4, and the bench in chat passes 219.3 of 455
    cases against 175.7.
  - The chat phase (2% more steps, chat layout, the corpus's records
    only) leaves 40.7 skills: answers start right and go on as prose.
    Answers of several steps fall from about 1.00 to 0.00. Turns
    already end before the phase (452–455 of 455), and it lowers the
    bench of both arms by 4–8 cases.
  - After the phase the recipe still passes 39.7 more bench cases in
    chat (211.7 against 172.0; +47, +47, +25 by seed): 12.7 symbolic,
    13.7 chat, the rest natural. Valid +0.4, probe +3.1, number answers
    +6.0.
- **F29. A skill learned in digits reaches words only through a digit
  line.** [notation](notation/README.md), a 0.8M model, Ukrainian, two
  seeds. Every problem of four skills is trained in digits; one in five
  is never shown in words. Asked in words, the held-out problems are
  answered:
  - with words alone: 0% of the table's products, 36–43% of the small
    sums and differences, 80% of the sums to 100;
  - with the old bridges (asked in words and answered in digits, or the
    other way): 6% of the products, 82–91% of the rest;
  - with `via` (asked in words, the problem in digits first, then the
    answer in words): 16% of the products answered straight in words,
    and 66% (53, 79 by seed) when asked `via`; 88–99% of the rest.

  In digits the same problems stay at 90–100% in every arm, and the
  problems shown in words lose nothing. The bridges carry what can be
  computed; only a written digit line carries a fact. The generator
  draws `via` for 17 kinds in words since #418.
- **F30. Dropping the digit line once learned does not bring the fact
  straight into words.** The products of 2 to 12 (10 of 66 held out of
  words), Ukrainian and English, two seeds. The `drop` arm trains half
  its steps as `via`, a quarter with the problem dropped from the
  answer, and a quarter in words alone. Held-out products answered
  straight in words:
  - `drop`: 9% in Ukrainian and 9–30% in English;
  - the bridges: 9–15% and 4–30%;
  - `via`: 9% in both.

  Asked `via`, the `via` arm answers 43% and 48%. With 10 facts a fact
  is 10 points, so the arms do not differ. Unlike written steps (F3),
  the line is not internalised at this size: a fact seen only in digits
  comes out in words when the model writes the digits.
- **F31. The skill stream drew the probe's held-out facts, so the probe
  gains of every arm with skills are partly recall.** `data.Symbolic.draw`
  kept only nsm's own split. The facts the probe holds out of the text
  (3 + 4, 2 + 6, 6 × 7 and their inverses) came in digits and in words:
  in 4,000 draws, 189 `add_small`, 176 `add_small_words`, 94
  `mul_table`, 88 `mul_table_words` and 70 `sub_small`. On valid, which
  holds no such facts, the number answers change as follows:
  - problems in words: +4.4 and +6.8 points at 10 epochs;
  - problems in digits: −0.7 and −6.4;
  - the recipe at 20–40 epochs: −0.6 to +0.6.

  The probe's arithmetic rises 24.5 → 92.6% at 10 epochs and 54.0 →
  96.5% at 30, mostly on those facts. The number answers and probe
  answers of F24 and F26–F28 pool valid and probe. Their valid parts are
  in [results.md](../training/skills_over_text/results.md), "Number
  answers by split".

  The release's own text also shows the probe's facts inside the steps
  of about 70 records a language: a generator leak still to fix. The
  stream leaves the facts out from #426. The held facts that #426
  measures in chat are recall too, for any model trained with skills.
- **F32. Records in two languages teach the language of the answer, not
  the translation; they cost the rest nothing; one seed is not enough
  to tell.** The chat models `qwen3-s-c-e10` (8.9M) and `qwen3-m-c-e10`
  (17.3M), variant C at 10 epochs with no skills, digits split. They are
  trained on datasets 0.17.0, with no record in two languages, and on
  0.18.0, which adds about 4,240 `translate` records a language (about
  6% of the tokens) and asks one story, talk or chat in ten in two
  languages. Three seeds each; the bench has 495 questions, 40 of them
  `translate`
  ([training/README](../training/README.md#layouts-and-the-chat-phase)):

  | size, release | bench, template | bench, corpus | `translate` |
  |---|---:|---:|---:|
  | S, 0.17.0 | 214.3 ± 9.5 | 216.7 ± 18.0 | 4, 4, 4 |
  | S, 0.18.0 | 215.3 ± 7.5 | 226.3 ± 10.2 | 11, 7, 12 |
  | M, 0.17.0 | 222.3 ± 12.9 | 224.7 ± 11.9 | 4, 4, 4 |
  | M, 0.18.0 | 231.0 ± 11.4 | 238.0 ± 7.0 | 11, 11, 7 |

  - The new records teach the language of the answer: «Як сказати
    англійською «кіт»?» gets "Candy." from M, and S translates «Хто
    знайшов гаманець?» into Polish right. The words and the content are
    mostly wrong, though: a text to translate gets a story of the
    model's own in the target language.
  - The rest of the bench loses nothing: M +9 and S +1 in the template,
    +13 and +10 in the corpus layout. That is within the noise of three
    seeds. Only M's `why` answers are lower on every seed, by about 4 of
    20.
  - One seed moves a run by about 10 questions either way. Seed 0 alone
    showed M losing 19 questions on 0.18.0, and a baseline on 0.17.0
    with digits split put 11 of them on the tokenizer and 8 on the data.
    Seeds 1 and 2 turned both into noise: the baseline's seed 0 was one
    of its best, 0.18.0's one of its worst. Rule 3's three seeds hold for
    the main model's bench too.

- **F33. Size moves the chat models' bench, not the wordings they never
  saw nor the choice of the text over the world.** The `-e10` chat recipe
  at three sizes, three seeds each, on datasets 0.18.0
  ([training/README](../training/README.md#one-size-up)):
  - **The bench rises with size.** In the template it is 215.3 at S
    (8.9M), 231.0 at M (17.3M) and 254.0 at L (36.3M), of 495. The `chat`
    cases rise from 66.7 to 70.3 to 78.7 of 120.
  - **The wording probe of #442 stays flat.** A fact asked the way the
    records ask it is answered 40%, 43% and 41% of the time; the same
    fact asked three ways no record uses, 29%, 29% and 28%.
  - **The grounding probe stays flat.** The text's answer against a
    world sentence's comes out 27%, 26% and 28%.

  Room buys the skills the corpus shows. The gap of a new wording and
  the pull of the world are left to the data.

- **[4XS readout pilot](readout/README.md) (preliminary, item 7).**
  Multiplying the final normalized state by four improved exact answers
  and bench on both seeds after one epoch on a local corpus snapshot.
  The full schedule and the current release still need a paired comparison.
- **F34. Eight times the size does not internalise the digit line
  either.** F30's test in Ukrainian at 8 layers × 256 (6.4M parameters
  against 0.8M), the same data and steps, one seed
  ([notation](notation/README.md#third-test-eight-times-the-size)).
  Held-out products answered straight in words:
  - `drop`: 9%;
  - the bridges: 17%;
  - `via`: 3%.

  That is within the small model's 9–20%. Asked `via`, the `via` arm
  answers 13%, against 43% at 0.8M, while its held-out sums stay at 90%
  and every held-out problem in digits at 99–100%. With 10 facts a fact
  is 10 points, so one seed tells only the direction: room does not
  carry a fact from digits into words, and the bigger model leans on the
  digit line less, not more. The corpus shows every kind in words and
  draws `via` for 17 of them (#418), so nothing in it changes.
- **F35. With skill rows in the chat phase the chat models keep the
  skills and gain in every column; the gains flatten near an hour of
  training.** Two runs ([training/README](../training/README.md#the-chat-models-with-the-skills-recipe-414-on-datasets-0170)):
  - **The release recipe (#433).** 30 epochs of text, 128,000 records a
    skill under the strict gate, skill rows in the chat phase, datasets
    0.17.0 in four languages. S (8.9M, three seeds, 3.6–4.0 hours on an
    RTX 3090) passes 83–86 of 104 kinds in the chat template after the
    chat phase, against 3 for the model of #411, and 249–261 of the
    bench's 495 cases, against 205 (214.3 for the same 10-epoch recipe
    with digits split, three seeds). Valid rises 8 points and the answers
    that say a number 25. M (17.3M, one seed) passes 90 kinds and 265
    cases, against 8 and 237. Before the chat phase the text's records
    without numbers cost what they did without skills (0.232 bits a
    character). The chat phase, 3,233 steps with the loss on answers
    alone, raises the text's bits from 0.236 to 0.350 and gains no case
    (S 255 → 256, M 278 → 265).
  - **The curve (#443).** One pass over a fresh pool, datasets 0.19.0 in
    six languages, one seed each: S in 24 minutes passes 198 cases and 40
    kinds; M on S's data in 33 minutes, 212 and 53; S at three times the
    steps in 68 minutes, 237 and 65. From 24 to 68 minutes S gains about
    a case a minute; from there to the release recipe's 225 minutes
    (other data, so roughly) one case every eight minutes. The knee is
    near an hour of S. M at an hour is not measured.

- **F36. Pretend records teach the chat models to keep to the text over
  the world, in the domain they cover; more wordings of a question do
  not teach new ones.** L at three seeds on datasets 0.21.0 and 0.22.0,
  levers L1 and L2 of the dialogue proposal
  ([training/README](../training/README.md#wordings-and-pretend-at-l)):
  - **Grounding in geography triples.** Of 17 questions about places
    and languages, L answers 1.7 from the text before and 5.7 after,
    and every seed after beats every seed before. Names that are also
    places, and the physical world, do not move. The pretend records
    are about geography only.
  - **The wording probe stays flat.** 32% of the facts asked in
    wordings no record uses, before and after four to seven wordings a
    question. Variety within one kind of wording, a lead-in, does not
    carry to the probe's other kinds.
  - **The bench holds.** 229.7 and 233.3 of 495, within the seeds'
    spread. On the same questions L passed 254.0 on 0.18.0 (F33); the
    releases in between cost it, most of all in `count`.
- **F37. On text written by people the chat models answer at the level
  of a guess, with the skills or without them.** The chat models of F35
  and their controls, 18 models, were asked in the chat template about
  two sources that people wrote and translated, and that no record holds
  ([human.md](../training/skills_over_text/human.md)). Belebele (Bandarkar
  et al. 2024) has 885 questions on Wikipedia passages, the same in English,
  Ukrainian, Polish and Spanish. SVAMP (Patel et al. 2021) has 1,000
  one-step word problems in English:
  - **SVAMP.** The release recipe answers 35.0 at S (44/31/30) and 26 at
    M. Without the skills, the 10-epoch recipe answers 23.0 at S and 26.7
    at M, and the models of #411 answer 69 and 38. A reply of «2» every
    time would answer 77. The same replies shuffled across the problems
    answer 15–36, so most right answers are small numbers said often. On
    the 198 problems whose words the corpus has, every model answers
    3–15.
  - **The pair that differs only in the skills** (F28, 30 epochs,
    datasets 0.15.0, three seeds each) answers 29.7 with them and 29.7
    without.
  - **Belebele.** The option a model finds most likely is right in
    25.6–27.9% of the questions over the four languages; chance is
    25 ± 1.5. A written reply names the right option in 0–5 of 885, and
    the number in 0–1 of the 19 questions whose answer is a number.
    Ukrainian does no better: 25.6–29.4% of the choices, 0–1 numbers.

  The corpus has 81% of a SVAMP problem's words and 47–67% of a
  Belebele passage's. The replies say a number to 89–98% of the
  problems, but in Ukrainian they mix alphabets and words: asked in how
  many countries of the EU the virus was found (right: «У семи»), S
  without the skills says «Ученią на роботу.» and with them «Скільки разів
  у someади Тоді…». The 25 points of number answers in F35 are measured
  on the corpus's own records. At 8.9–17.3M nothing reaches text written
  by people: a model must first read such text before the skills can help
  it there.

  [Questions about book passages](../training/README.md#external-books)
  (#469, plan item 4) improved exact replies on the same held-out forms
  at S on 0.23.0 from 6 to 84 of 813 over three seeds. Only 10 of 453
  open questions passed, up from zero. Held-out perplexity rose from
  64.3 to 71.1. The comparison measures replacing half the book rows
  with questions. It does not show general reading transfer or predict
  the effect of the new default at other sizes.

  In the [chat-only arm](../training/README.md#external-books) on the same
  seeds, replacing half the chat rows raised Belebele choice accuracy
  from 26.24% (main questions) to 28.06%. Both arms passed exactly 29
  of 10,620 open replies. NSM chat validation dropped from 80.74% to
  78.55% and book perplexity rose from 71.0 to 118.5. Keep the main
  mix pending a smaller chat allocation tested against both controls.
  A quarter of the chat phase, on current main (value_gated S, 0.26.0)
  against the books as prose alone, kept the short questions (38-42 of
  206 against 0-1) and halved the costs (NSM chat valid -0.72 points,
  perplexity x1.31) but moved Belebele by 0.48 points only (z = 1.07):
  it failed the rule agreed before the runs, and the defaults stay.

  On those [six final checkpoints](../bench/books/RESULTS.md), book
  cognition v2 gave prose and 25% chat questions 770 and 774 correct
  choices out of 1,620, including 8 and 6 correct replies in words.
  Format compliance was 1,528 and 1,544. The same letter survived
  reversed options in 719 and 735 of 810 questions. Only 23 and 13
  passed both orders, and neither arm passed any of 288 pairs in both
  orders. This comparison cannot isolate the effect of reading books.

  [One full pass](book_pass/README.md) (#515, plan item 4) at VG1 S on
  0.30.0 raised coverage from 24.7% to 100% in three paired seeds while
  retaining the same NSM targets. Chat gained 61 of 2,931 answers and
  corpus validation fell 1.09 points. Book cognition stayed near 46%
  and neither arm passed any complete pair in both orders. The change
  guarantees coverage. The extra 8.49% of updates, including chat, make
  it impossible to attribute the chat gain to coverage alone.

- **F38. Packing Qwen3 reduces update time by 24.6%. Value improves
  final chat and benchmark scores together only at L.** On the
  [0.23.0 text control](fast_study/results.md), S, M and L each ran
  for ten epochs and a 5% chat phase on three seeds. Packed processed
  32.9% more text targets per second than native Qwen3. Their mean exact
  chat accuracies were 75.70% and 75.87%, with 352.0 and 352.6 passes
  out of 881. Packed was adopted after this study. Mixing first-layer
  values into later layers led Packed early at every size. At L it
  gained 0.88 percentage points and 25.0 checks by the end. At S and
  M it lost 0.45 and 1.62 points. Parallel lost chat accuracy in all
  nine comparisons. The study used no additional skills stream.

- **F39. Keeping to the text over the world is learned fact by fact,
  not as a skill.** L at three seeds on datasets 0.22.0 and 0.23.0
  ([training/README](../training/README.md#pretend-beyond-geography-at-l)):
  - **Pretend records in new domains do not move the probe.** 0.23.0
    adds things of the science world turned around and pets named as
    capitals, but not the probe's own names and metal key. Of the
    probe's questions about names that are places, L passes 1.7 of 8
    before and 2.3 after; about the physical world, 15.0 of 41 before
    and 12.3 after. Both are within the seeds' spread.
  - **The geography gain of F36 was on the probe's own facts.** The
    0.22.0 records turn around the capital of France and the language
    of Paris, which the probe's geography asks about in its own texts.
    Pretend records help a question about a fact they themselves turn
    around, and not about another.

- **F40. Giving a requested name and identifying an actor are separate
  checks.** [The L chat refinement](../training/README.md#fresh-instructions-within-the-planned-steps)
  (plan item 4, #471) used 384 fresh instructions in 96 additional
  steps. Against the same updates with ordinary replay alone, the
  selected mixes scored 404 vs 394, 387 vs 372 and 379 vs 379 on 925
  greedy chat checks (0.18 seed 2, 0.21 with books seed 0, 0.23 seed 2).
  These are development results, one checkpoint per recipe. The mixes
  were selected using the format checks. The number of languages, books
  and data version were not varied independently.
  - **Check both output formats.** Too many label targets cut requested
    names on 0.18 from 174 to 91 of 384. The selected mix gave 291.
    The six-language model needed more label examples to retain accuracy
    when asked for the letter beside a name.
  - **Change the question while keeping the facts fixed.** Without
    options, the three models answered both “Who is reading?” and
    “Who is sleeping?” correctly in just 1/96, 3/144 and 1/96 scenes.
    Train on paired questions about the same facts next and test both
    questions together on other actions.
  - **Keep the probe out of fresh draws.** The #471 generator included
    a reserved name in 86 of 1,536 draws (384 per seed and language set,
    seeds 7919 and 7921, four and six languages). Filtering the whole
    exchange reduced that count to zero. A retry preserves the
    task, language and target position but changes later draws at the
    same seed. The results above were measured before this change and
    only at L. They say nothing about the same refinement at other sizes
    or with Value + Gated Attention.
  - **Keep the existing training budget.** In [the paired check](refinement/results.md)
    (#475), nine S, M and L checkpoints answered 3,326 of 8,325 chat
    questions before a 96-step continuation. Matched replay and fresh
    instructions both scored 3,291. Requested names improved from
    964 to 2,574 of 3,456 with fresh instructions, yet paired questions
    without choices went from 15 to just 18 of 864 scenes. The shared
    default now inserts instructions within the scheduled steps. These
    older four-language results do not measure that default.
  - **Before adding records to a release**, compare paired questions
    against matched replay and the current generator on a small model
    and L, with three seeds each. Use the same steps and data in each
    comparison. Start with two label targets in eight, draw the people
    from the training cast and keep both questions in one split. Run
    the main benchmark and `training.check_instructions` with and without
    options. Check requested names, letters and both answers per scene
    separately. Require a gain without a material regression before
    giving these questions a separate record kind and validation score.

- **F41. First-layer values still lose exact chat accuracy at M after
  adding head gates, depth attention or a late multiplier.** Each of
  the [three variants](fast_study/value_trials.md) ran at S, M and L
  with three seeds on the 0.23.0 text control. At M each variant led
  Packed by epoch five, trailed it by epoch nine and lost chat accuracy
  on every seed at the end. Mean differences were −0.40, −1.67 and
  −0.94 percentage points respectively, despite gains of 5.3, 12.7 and
  1.3 passed checks out of 881. The gap opened before chat tuning.
  Gated had the best mean over sizes, gaining 0.66 points and 9.8
  checks at 5.7% lower throughput in the short timing windows. It
  won both metrics on every L seed (+1.16 points and +30.0 checks
  on average). At S the gates gained 1.22 points but lost six checks.
  Halving the multiplier late left an effective coefficient of 0.726
  at M, close to the original 0.766, because the learned scalars grew.
  The [tables](fast_study/value_results.md) separate exact answers,
  first-line checks and short timing comparisons. The
  [current trainer](../training/README.md#value--gated-attention)
  adopts Gated across sizes on the strength of the pooled results,
  despite missing the original criterion at S and M.

- **F42. Many forms of a fact, not more lead-ins, move the wordings
  the model never saw.** L at three seeds on datasets 0.23.0 and 0.24.0
  ([training/README](../training/README.md#each-fact-in-many-forms-at-l)).
  0.24.0 says each fact and question in 4 to 10 forms of sentence
  (another verb, another construction, both directions, a dialogue, a
  choice of two, a follow-up) and puts a story's sentences together
  from independent choices, for 0.5–0.8% more tokens:
  - **New wordings rise for the first time.** A fact asked three ways
    no record uses is answered 35.8% of the time instead of 31.9%; the
    seeds go from 31.7–32.1% to 34.6–37.1%. Asked as the records ask
    it, it stays at 44%, so the gap closes from 12 points to 8. Four to
    seven lead-ins a question (F36) did not move it.
  - **Most of it is on wordings the corpus still does not use.** In 12
    of the 240 probe questions, the first or last two words became
    common in train; they rise from 44% to 58%. The other 228 rise from
    31.3% to 34.6%, about four fifths of the gain.
  - **The bench rises with it.** 229.3 → 243.7 of 495 in the template
    (seeds 226–231 → 240–249), `chat` 70.7 → 74.7 of 120, two
    questions each in names, translation, time, plans and people.

- **F43. Longer chats teach the turns they show, and lift the rest
  with them.** L at three seeds on datasets 0.24.0 and 0.25.0, both with
  main's instruction rows
  ([training/README](../training/README.md#longer-conversations-at-l)).
  0.25.0 adds the user's corrections, a pronoun two turns back and
  longer chats (lever L4):
  - **The thread probe rises on what the records show.** It goes from
    10.7 to 15.0 of 44 (seeds 8–14 → 12–18). Corrections about where
    a thing is go 1 → 6 of 12, and which capital came first 0 → 5.
    Turns no record shows, such as a story asked again after two
    topics or «А друга?», do not move.
  - **The rest of the bench rises too.** It goes 228.3 → 237.3 of 495,
    and every seed after beats every seed before. New wordings go
    31% → 34% and the text over the world 28% → 35%, with only more
    chat to read: 800 more records a language.

- **F44. The book vocabulary moves neither the bench nor text written
  by people.** L with the
  Value + Gated Attention recipe on datasets 0.25.0 (three seeds) and
  0.26.0 (two)
  ([training/README](../training/README.md#book-vocabulary-at-l)).
  0.26.0 adds about 2,400 book senses a language, defined through
  simpler words, and the corpus grows 6–7% in words. The bench is 244.0
  before (243, 233, 256) and 236.0 after (233, 239); `para_new` 37.4%
  and 36.5%; every new seed lies within the old seeds' spread. The
  thread probe rises in both new seeds (45.5% and 47.7% against
  29.5–36.4%), too few to call. The bench asks in the corpus's own
  words, so the same models were also asked F37's Belebele and SVAMP,
  on the CPU in fp32
  ([human.md](../training/skills_over_text/human.md)):
  - **Belebele.** The train text now has 9–13 more points of a
    passage's words (Ukrainian 51.5% → 64.4%). The right option is
    picked in 26.5% of the 3,540 questions before (25.4, 27.0, 27.2)
    and 27.3% after (26.6, 28.0). That is +0.8 points, with a 95%
    interval over the items of −0.4 to +1.9 and a seeds' standard error
    of 0.9. Three seeds against two cannot tell it from nothing, but
    make a gain above about 3 points unlikely. Both versions sit at the
    edge of chance (25 ± 1.5), as F37's models did. Ukrainian rises
    most (27.5% → 29.2%), yet the items whose words the vocabulary added
    most gain no more than the rest. Written replies name the right
    option in 6–8 of 3,540 in both versions.
  - **SVAMP falls, 36.7 → 27.5 of 1,000**, though 549 problems have
    90% of their words known, against 306 before. The models say a
    number less often (91% against 96–98%).
  - **Ukrainian replies mix in more Latin letters**: 199 and 204 of 885
    replies, against 129–148.

  The words alone do not make a model of 36M read text written by
  people.

- **F45. Early exact answers can give the wrong ranking for chat.**
  The [600-step screen](https://github.com/Nayjest/llm-training-corpus-nsm/pull/488)
  favored selective first-layer values at 1.2× the AdamW learning rate.
  [After ten epochs and chat](confirm_sat/README.md), that combination
  gained 0.54 percentage points on exact validation answers but lost 21,
  4.67 and 29.33 of 977 greedy checks at S, M and L respectively. The
  biggest average losses were grounding and unseen question wordings.
  All three sizes used the same six-language 0.26.0 release and three
  matched seeds. The separate compiler comparison supports compiling
  the decoder for long training runs.

- **F46. A move of a conversation that a few hundred records show is
  not learned.** L at three seeds on 0.26.0 and two on 0.26.0 with
  the second round of lever L4 (#494), Value + Gated, six languages
  ([training/README](../training/README.md#longer-conversations-at-l-second-round)).
  The five moves it adds pass 7 of 60 before and 6 of 40 after; «А в
  Остапа?» stays at 0. They are in 47–172 of 83,222 Ukrainian train
  records, where the first round's corrections, which were learned
  (F43), were in about 800. The thread probe rises 25.3 → 33.0 of 96,
  on moves the first round already showed.

- **F47. Short QKV convolutions cost speed and lose ground on L.**
  In the [0.28.0 screen](confirm_sat/README.md#three-challengers-on-0280),
  convolutions gained 14 and 1 of 977 checks at S and M but lost 8 at L.
  Warm training throughput fell 9.6%. Per-head and token-dependent mixing
  both fell below the baseline on average. All three improved validation.
  Keep scalar Value + Gated across sizes.

- **F48. Use SDPA's causal flag for dense compiled text training.**
  In the [paired timing run](confirm_sat/README.md#compiled-attention-on-0280),
  this raised warm throughput on the existing scalar decoder by 14.1% on S,
  11.2% on M and 8.4% on L. Triton sped up the short convolution path
  by 5.2% on average, leaving it 6.6% behind the original scalar decoder.

- **F49. A higher initial learning rate helped all three sizes on one seed.**
  On [0.28.0](confirm_sat/README.md#early-learning-rate-on-0280), tapering
  the initial 20% boost back to the original rate by epoch six gained
  25, 8 and 11 of 977 checks on S, M and L after chat. New wordings
  accounted for 37 of the 44 net gains. Ukrainian checks improved by
  13 on S but fell by 14 and 16 on M and L. The ten-epoch C recipe
  uses the early boost with ordinary scalar Value mixing.
- **F50. Three decoder changes cost throughput without a reliable gain.**
  In the [one-epoch screen on 0.31.1](confirm_sat/README.md#decoder-screen-on-0311),
  differential attention, alternating linear attention and two residual
  streams each won three of nine pairings with vg1. After warm-up,
  training throughput fell by 18.2%, 4.3% and 21.0%, respectively.
  Keep a single vg1 decoder for S, M and L.
- **F51. GEGLU won seven of nine comparisons, with a loss on S.**
  In the [0.31.1 shape and FFN screen](confirm_sat/README.md#depth-width-and-ffn-choice-on-0311),
  GEGLU gained 4.33 of 977 checks per run but lost 8.67 on S. Increasing
  width raised training throughput by 3.7% overall and won all three M
  comparisons. It lost all three on L. Keep vg1 for all sizes.
- **F52. Halving the KV cache cost quality at every size.**
  In the [0.32.0 screen](confirm_sat/README.md#context-and-cache-on-0320),
  vg1 won 11 of 12 comparisons on seed 0. GQA and shared KV halved
  the cache but lost 26.33 and 24.67 of 977 checks per run. Partial
  RoPE raised training throughput by 4.7% and lost 8.67 checks.
  Bigram memory gained three on L but lost 35 on S and 25 on M.
- **F53. GEGLU improved chat at every tested size.** In the
  [ten-epoch comparison on 0.33.0](confirm_sat/README.md#geglu-on-0330),
  S, M and L gained 28, 11 and 9 of 977 checks on seed 0. The mean
  rose from 391.67 to 407.67. Concept recall was nearly flat on
  average, with a loss of 14 on L. This led to `vg2` at all sizes.
- **F54. The four follow-ups to GEGLU lost on average.** In the
  [0.33.0 comparison](confirm_sat/README.md#four-follow-ups-to-geglu-on-0330),
  50% RoPE gained four chat checks on M but lost one on S and 19 on L.
  Two-token prediction lost seven at each size. The separate 2.0.0
  benchmark also favored `vg2`. Keep full RoPE and exact GEGLU.

- **F55. One extra head and late weight averaging improved chat at every tested size.**
  In the [0.35.0 comparison](confirm_sat/README.md#decoder-and-chat-training-on-0350),
  vg3 gained 22, 7 and 37 correct replies out of 2,098 on S, M and L.
  Each comparison used one seed. Rule and event transfer stayed near chance.
- **F56. For the chat bench, size pays more than epochs; a doubling of
  epochs adds about 1% of the checks.** [Round 1 of the scaling
  study](scaling/README.md) trained `vg2` on 0.35.0 at S for 10, 20 and 40
  epochs and at M and L for 10 and 20. It used 2–3 seeds an arm, asked
  the 2,098 checks of bench v6.0.0 in the chat template, and cost $6.80.
  The rules were fixed before the runs
  ([docs/proposals/scaling.md](../docs/proposals/scaling.md) §5):
  - **Epochs.** S passes 855.7, 876.7 and 895.0 checks at 10, 20 and 40
    epochs. M passes 869.0 and 896.5, and L 932.0 and 965.0, at 10 and 20.
    A doubling adds 18–33 checks, 25 on average (1.2%). That is below the
    1.5% price set, and short of 2 SE with seeds 1% apart. Valid answers
    rise 3.1–4.8 points with each doubling: longer runs learn the
    corpus's own questions far more than the bench's.
  - **Size at equal time.** On one RTX 3090, L at 10 epochs (58 minutes,
    932) beats M at 20 (62 minutes, 896.5) and S at 40 (77 minutes,
    895.0). A doubling of size adds 38–44 checks for 1.6–1.75 times the
    time.
  - **Fresh stories do not pay at 40 epochs.** Ten epochs of a pool of
    four times the stories score 885.0 against 895.1 for the release
    read at the same steps. **Weight decay 0.3** scores 907.5 against
    895.0, within the noise. **A larger batch** buys 6–14% speed on a 3090.
  - **The decay at the end adds 8.6–10.6 points of valid answers** at
    every size and budget, as it did on earlier releases (6–9). The final
    score of a budget is its constant phase plus a nearly fixed gain.
  - **`periodic` plans** make a run of any length read its first epochs
    as the 10-epoch recipe does: the recipe and its periodic copy at
    10 epochs read the same data.

  The defaults stay 10 epochs, the release re-read and weight decay 0.1.
  To add ability, a size step beats longer training. These are `vg2`'s
  numbers; main trains `vg3` since F55, whose late weight averaging may
  change the decay's gain. S at 10 and 20 epochs on `vg3` checks it.
- **F57. One law predicts a recipe's answers at any size and budget from
  one of its runs.** Fitted on every finished run in `training/runs/`
  (213 runs; 15 recipes with several sizes or budgets, on releases 0.1.0
  to 0.36.0, with the Qwen3, `vg2` and `vg3` decoders):
  logit(valid answers) = level + 0.279·ln N + 0.296·ln D. N is the
  parameters without the embedding, D the tokens of the main phase, and
  the level is one number per recipe. Probe answers are linear in both
  logs, and a doubling of either N or D adds 2.5 points. The blind check
  fits the law without a recipe, takes the recipe's level from its
  cheapest run of S size or larger, and predicts its other cells:
  - **Misses.** 0.63 points of valid on average (1.04 of probe) over 33
    cells, against 4.45 (3.42) for staying at the calibration run. All
    of round 1 (F56, $6.80) follows from its S run at 10 epochs within
    0.6 points.
  - **A new decoder.** On the `vg3` models of 0.36.0 (#601), which the
    exponents had not seen, the law predicts M within 0.46 points and L
    within 0.50 from their S run.
  - **The chat bench.** Its law, logit = level + 0.131·ln N +
    0.084·ln D, predicts size steps blind within 1.74 points, on 8
    recipes. Its epoch exponent rests on round 1 alone. On the bench a
    doubling of size is worth 1.6 doublings of data, against 0.94 on
    valid, so a plan by valid alone overrates epochs for chat.
  - **Repeats.** No repetition penalty shows up to 40 epochs.
  - **Time on a 3090.** A token costs 0.93 µs plus its FLOPs at 46
    TFLOP/s. So a doubling of size costs 1.5–1.8 times the time a token,
    while a doubling of the epochs costs 2 times, and size pays up to
    about L. For the 148 minutes of the S recipe with skills, L at 11.5
    epochs is predicted to add 1.7 points of valid and 2.1 of probe.
  - **Supply.** 70% of the release's records are of exhaustive kinds;
    the stories could be drawn 40 to 75 times over, but fresh ones did
    not help (F56).

  Tools: `python -m training.law` and `python -m training.plan`. The
  method is in [docs/proposals/scaling.md](../docs/proposals/scaling.md)
  §1–5.
- **F58. Above L the law holds for answers, but the chat bench stops
  growing at 10 epochs.** XL (60.4M without the embedding) was trained
  at 10 epochs in the recipe of the 0.36.0 `vg3` models, two seeds,
  from their code. The prediction was written before the runs (§5 of
  the proposal):
  - **Valid answers.** 79.50 against a predicted 80.48: −0.98, within
    the rule of 1.5.
  - **Probe answers.** 63.33 against a predicted 63.74.
  - **Chat bench v7.0.0.** 42.46% against a predicted 44.5%: −2.04,
    outside the rule of 2. L on the same recipe passes 42.23%, so XL
    adds 6.5 checks where the law expected 60.

  XL reads 8 tokens a parameter, fewer than any model before it, and
  trained for 101–107 minutes. The cost was $0.87. The chat model stays
  at L, and more epochs at L are the surer gain for chat: L passed 932
  bench checks at 10 epochs and 965 at 20 in round 1. Whether XL needs
  more epochs or another learning rate to show its size on the bench is
  open.

- **F62. The law holds to 205M; at 506M tokens 2XL is the knee, and
  3XL needs more data.** 2XL (98.6M without the embedding) and 3XL
  (205.0M) were trained at 10 epochs on 0.36.0 and `vg3.1`, one seed
  each, with the bench. The predictions were written before the runs,
  from S of the same recipe (§5 of the
  [proposal](../docs/proposals/scaling.md)):

  | | valid answers | probe answers | chat bench v7.0.0 | hours on a 3090 |
  |---|---|---|---|---|
  | XL (F58, `vg3`) | 79.50 | 63.33 | 42.46% | 1.7 |
  | 2XL | 82.57 (predicted 82.1) | 64.76 (64.4) | 45.32% | 3.0 |
  | 3XL | 83.76 (predicted 84.9) | 66.22 (67.1) | 45.03% | 5.0 |

  - **The law.** Both valid predictions hold within the rule of 1.5:
    +0.4 and −1.2.
  - **The bench.** It grows again at 2XL, 2.9 points above XL, and
    stops at 3XL.
  - **The knee.** 3XL reads 2.5 tokens a parameter, fewer than any
    model before it. Doubling the model from 2XL adds 1.2 valid points
    where the law expected 2.4, and costs 1.65 times the time. At 3XL
    the law gives more for a doubling of the tokens (+2.6) than for a
    doubling of the size, so a model above 2XL pays only with more
    data.
  - **Micro-batches.** The batch-32 3XL fit on its RTX 3090 only just:
    PyTorch's allocator reached the 24 GB nine times in the run and got
    through each time by releasing its cache. 3XL trained a second
    time, from the same seed, with `micro_batch = 16`: two passes of 16
    rows a step. Its text loss agrees with the batch-32 run to the third
    decimal in every stretch of 10,000 steps. Its valid answers end at
    83.73 against 83.78, and its bench at 1,280 checks against 1,269.
    The two passes cost 5% of the throughput, 30.0k against 31.5k
    tokens a second.

  The four runs (S for the level, 2XL and two 3XLs) cost $1.54.

- **F59. A recurrent middle layer improved chat at a throughput cost.**
  In the [0.36.0 comparison](confirm_sat/README.md#four-decoder-candidates-on-0360),
  Gated DeltaNet-2 gained 26, 14 and 16 correct replies out of 2,818 on
  S, M and L at the same parameter counts. Matched text throughput fell
  10.5% on average. One seed, with ranked transfer still near chance.

- **F60. Fusing the text loss recovered some of the training speed.**
  [vg4.1](confirm_sat/README.md#vg41-text-training) kept the vg4 decoder.
  On one RTX 3090 the text step gained 3.7%, 8.1% and 4.8% targets/s
  on S, M and L and used about 1 GiB less peak memory at batch 32 × 512.
  Chat quality and inference speed were outside this test.

- **F61. Local mixing improved the hybrid's mean chat score.**
  [vg5](confirm_sat/README.md#canon-a-with-deltanet-2) adds Canon-A in
  every layer, including the recurrent layer. On the same 0.36.0 inputs,
  S lost 6 replies, M gained 41 and L gained 4. Mean accuracy rose 0.46
  percentage points on one seed. Ranked transfer stayed near chance.
  Mean training throughput rose 1.4% vs vg4 and fell 5.9% vs vg4.1.

- **F63. Fuse RMSNorm and local mixing in text training.**
  [vg5.1](confirm_sat/README.md#vg51-text-training) keeps the vg5 network.
  On one RTX 3090, warmed training throughput rose 4.91%, 4.15% and
  4.24% on S, M and L. Generation is unchanged. The kernel comparison
  measures training speed only.

- **F64. Two DeltaNet-2 updates improved mean chat at a speed cost.**
  [vg6](confirm_sat/README.md#two-recurrent-layers-on-0360) gained 6, 1
  and 43 correct replies on S, M and L over new vg5 controls (0.36.0,
  one seed). Average accuracy rose 0.59 percentage points. The compiled
  text step processed 10.62% fewer targets/s than vg5.1. Selective
  Canon-A, parallel attention and FFN, and repeating a block at
  generation time each reduced average accuracy.

- **F65. A block solve accelerated DeltaNet-2 training.**
  [vg6.1](confirm_sat/README.md#vg61-text-training) processed 9.41%
  more targets/s on average over S/M/L than vg6. 2XL gained 4.58%.
  The new kernel changes training arithmetic for supported shapes.
  It keeps the vg6 network, cached generation and parameter counts.
- **F66. More correct pairs can come with more jointly wrong answers.**
  In a [small object-swap pilot](paired_learning/RESULTS.md), role practice
  and paired batches gave 58 jointly correct and 53 jointly wrong pairs
  out of 1,536, against zero of either with shuffling. Neither solved
  a whole probe group. On release text the two arms answered 95 and
  96 of 192 probe questions correctly. Even the intermediate item role
  stayed near chance on train. These runs used a small standalone decoder.
- **F67. Keep vg6.1 after three decoder trials on 0.37.0.**
  In [twelve full runs](confirm_sat/README.md#vg61-quality-on-0370)
  vg6.1 averaged 1,181 correct answers out of 2,818 over S, M and L.
  A third DeltaNet-2 update gained 33 on M but lost 48 on L. Removing
  recurrent RoPE raised text throughput 2.14% but lost 23 answers on
  average. Adding a local filter before GEGLU lost 9.7 on average.

- **F68. Reuse the last recurrent layer's GEGLU on selected tokens.**
  In a [short 0.38.0 screen](confirm_sat/README.md#conditional-ffn-reuse-on-0380),
  vg7 gained 24, 13 and 37 correct replies on S, M and L over vg6.1.
  Mean text throughput fell 4.36%. One seed and a partial epoch leave
  the ten-epoch ranking open. Binding gained 12.7 replies on average.
  Bridge lost 29.3.

- **F69. Binding after Refine gives a small gain on 0.39.0.**
  In a [matched short comparison](confirm_sat/README.md#binding-and-the-second-geglu-pass-on-0390),
  vg8 changed correct replies by +6 on S, −5 on M and +6 on L.
  Mean dense text throughput fell 0.85%. Reusing the fused GEGLU
  kernel for Refine alone did not improve speed. The six runs used
  one seed and a partial epoch including 2,048-token book rows.

- **F70. Skip compilation of one-off short slices in mixed batches.**
  [vg8.1](confirm_sat/README.md#compiling-mixed-length-vg8-batches-on-0390)
  avoids three single-use graphs in the 0.39.0 ten-epoch C schedule.
  The three short passes saved 32–40 seconds per size on an RTX 3090.
  Variable row counts across all batches lowered steady throughput.
  Reusing fixed-shape caches on the same host cut startup by 72–74%
  on the separate one-epoch mixture.

- **F71. Reuse the same Refine scorer at both recurrent layers.**
  [vg9](confirm_sat/README.md#refine-and-binding-on-0390) gained
  10, 39 and 5 correct replies on S, M and L over vg8.1. On the
  0.39.0 short schedule, the mean rose by 18 of 2,818. Sharing the
  scorer keeps the same parameter count and adds a second conditional
  GEGLU pass. The result covers one seed. Rule transfer stayed near
  chance.

- **F72. Checking a stated status is easier than reconstructing it.**
  On [English waiting lists](paired_answers/README.md), neither paired
  ranking, an invariance term nor extra answer weight produced a stable
  gain across seeds. Giving the decoder the final status of the queried
  group solved the readout in all three trials. Supplying only the
  requested predicate left every changed pair unsolved. Predicting an
  intermediate status helped on some seeds but left most pairs unsolved.
  The oracle status comes from an independent reader. Supervising free
  places and queue length at the end of event lines also failed to
  improve the paired task. The [count study](paired_answers/RESULTS.md#free-places-after-an-edit)
  tests a separate omission in the training data. All 0.39.0 count
  questions ask for the same number on both sides of an edit.
  [The generator change](https://github.com/Nayjest/llm-training-corpus-nsm/pull/629)
  covers the missing cases. Both the added and repeat arms solved zero
  changing count pairs at the last step on each seed.
  [Isolating a cancellation](paired_answers/RESULTS.md#cancellations)
  let the model learn which withdrawals free places. Each seed solved
  512 of 512 pairs drawn from [the proposed generator](https://github.com/Nayjest/llm-training-corpus-nsm/pull/632)
  with unseen settings. Scrambling the answers left every pair unsolved.
  These are variations on 17 held person and size combinations. Adding
  the short pilot texts to training produced no consistent gain on long
  stories. With two groups, replacing names by order of mention at both
  training and evaluation improved complete quartets from zero to 397,
  365 and 361 out of 512 with the vocabulary held fixed. This is a
  diagnostic with supplied role assignments.
  [One answer-only chat pass on S](paired_answers/RESULTS.md#one-chat-pass-on-s)
  over the proposed 1,512 training records solved 576, 576 and 575 of
  576 multilingual short pairs. Shuffling the answers solved zero.
  The longer stories still scored 6, 4 and 3 pairs out of 576. The
  effect in the full training mixture remains open.

## Rules for every experiment

1. **Fresh records from a generator.** Do not train from a small fixed
   pool. Where a skill's universe is small (a table of facts), measure
   the smallest pool that generalises and record it (F1).
2. **Split by a hash of a canonical key.** For commutative or symmetric
   inputs, sort the key first (`min*max`), so that a test item's mirror
   is test-only too (F7). Train facts (times table, digit sums) in full
   and test them on recall. Test algorithms on held-out inputs, and on
   held-out shapes and lengths when generalisation is claimed.
3. **Report steps to a threshold, not a score at one step.** Skills
   are learned in a jump. Use 90% exact match on at least 512 held-out
   records per task, at least 3 seeds, with how many seeds reach the
   threshold and each seed's best.
4. **Count all compute.** A route with prerequisite phases counts their
   steps too. A claim of transfer needs a matched control: the same
   number of steps of scrambled drills in the same text shape (F4).
5. **One optimiser and one schedule per run.** Phases do not restart
   warm-up or anneal to zero.
6. **Canonical notation first.** Least-significant digit first and fixed
   width while a skill is learned. Languages, headers and chat shapes
   are a separate layer, measured on their own (F5).
7. **A prerequisite edge exists only if the text uses it.** A skill's
   prerequisites are the skills whose records appear as lines of its
   trace, checked by a test on generated text. Hand-drawn levels are
   hypotheses (F1, F4).
8. **Measure what is generated.** Report greedy decoding of whole
   outputs. Teacher-forced exact match equals greedy exact match; for
   thinking, also report where the first wrong line is.
9. **Before a bigger model, try a trace.** At these sizes a trace moves
   the boundary and size does not (F6).
10. **Thinking must cover the shapes it should handle.** Train it on
    many shapes with digit-place positions, show every number of lines
    it should write, and test it on a shape between trained ones and
    on a longer one (F9).
11. **Compute.** Local GPU: runs up to about 5 minutes, one at a time
    (it is shared). Longer runs: `training.cloud` on vast.ai, several
    machines in one launch. Write each launch's cost into the report.
    Never print or commit `training/.env`. Before a launch, run one
    shard's exact command locally on one skill and a tiny budget: the
    first C1 launch died on every machine from an import that only the
    shard runner used. Check that the balance covers the budgets of all
    launches at once (`up` refuses otherwise since #346): C1 and C3
    started on $1.97, and vast.ai stopped all 18 machines after 35
    minutes.
12. **Numbers come from the results.** Commit the result JSONs. Numbers
    in a report are generated by the experiment's `analyze.py` and
    checked against the JSONs before the PR opens.
13. **Every output must be decidable from its prompt.** Two records whose
    prompts do not differ in what they ask must not expect different
    output shapes. Test it on generated text before a run (F12).
14. **Every report updates this file.** A PR that finds something adds
    or changes a finding here, and moves the [Plan](#plan).
15. **Paired arms train deterministically.** When arms are compared seed
    by seed, or a control trained once serves later arms, train them with
    `[train] deterministic = true` or `--deterministic`
    ([training/README.md](../training/README.md#deterministic-runs)). A
    repeat of a config and seed then gives the same weights, so the
    difference between two arms is the arms' own. It costs about 1.1× the
    step time (1.12× measured). It is off by default. The weights repeat only
    on the same GPU model, image and packages, so rent one GPU model for all
    the arms. So far it is checked on GPUs only on the S fast recipe with the
    vg2 decoder; train one seed twice to check another before relying on it.

## Plan

In order. Costs are estimates for RTX 3090s at about $0.20 an hour.

1. **The catalogue under the fixed recipe (C1).** *Done (F11–F14, F16):
   80 of 81 learned, in one pass or with written steps; `progressions_next`
   at 76–86% at 0.8M and 88% alone at 8 layers × 256, learned in the
   8.9M main model (F22).* All 81 pilot skills,
   each trained alone with fresh records, a canonical prompt, and a
   trace where the skill is multi-step. 3 seeds. The result is a map:
   steps to 90% for each skill, or its plateau; which skills need
   thinking; the smallest pool for each finite skill. About $1–3.
2. **Transfer edges (C2).** *Done (F15).* For each skill with prerequisites:
   prerequisites mastered first, against scratch, against the scrambled
   control, measured as effective data transferred (Hernandez et al.
   2021). Two graphs are compared: the pilot's hand-drawn one and the
   one read from trace lines. About $3–5.
3. **One model, all skills (C3).** *Done (F17): the uniform mix keeps
   the most; no share kept for mastered skills beats it.* The pipeline claim. Uniform mixing,
   against a graph-gated curriculum with replay, against sampling by
   learning progress (Skill-it, Chen et al. 2023). Measured in steps
   until N skills pass their gates. About $2–4.
4. **Surface layer.** The same skills in four languages and the pilot's
   headers, after the canonical layer, with replay. Its price per skill.
   [Dialogue data audit](dialogue/README.md) measures the supply of
   contextual instructions after packing in six languages, with
   separate counts for all replies and the indexed reply. Learning
   and retention against matched replay remain open. The
   [waiting-list screen](paired_answers/RESULTS.md) separates reading a
   supplied state from inferring it. Training-only event supervision
   did not help. Next, locate the first failing update on short stories
   where exactly one group either gives up its confirmed places or leaves
   the waiting list. Check the original long pairs for transfer.
5. **Thinking across shapes.** E4 (#345) found the conditions: no
   position embedding, digit places, many shapes. Open: more lines than
   trained, both numbers longer, other families. Multi-step skills in
   C2–C3 use digit-place positions.
6. **Scale check.** One model of 12M parameters or more on the one-pass
   boundary, where Deng et al. 2024 say it must start to move.
7. **Skills over text in the main model.** *Done (F22–F28): the strict
   gate, in digits and words. At 32,000 records a skill and 20 epochs of
   text this keeps the text; at 128,000 it passes 71 of 79 for +2.2
   thousandths of a bit at 20 epochs, and 69 for nothing at 30. In the
   chat model it adds about 40 of 455 bench cases in chat, and the chat
   phase must not leave the skills out
   ([training/skills-over-text.md](../training/skills-over-text.md)).
   On text written by people no chat model answers above a guess, with
   the skills or without (F37).*
   The 79 skills of `nsm.core.symbolic` in `qwen3-s` and `qwen3-xs`, on
   top of the corpus's text, sized in records a skill, digits apart in
   every arm. Stage 1: 8,000, 32,000 and 128,000 records a skill against
   text alone, and twice the text. Stage 2: the skills spread evenly,
   rising, as a final phase, in blocks, easier skills first, and under
   C3c's strict gate. Stage
   3: the skills in digits and in words, against scrambled controls, on
   number text: does symbolic training help natural text when it shares
   its notation (F10's open question)? Measured in skills passing at the
   end with the text kept against its control. About 46 GPU-hours,
   $17 in the end, $2.54 for the recipe in one arm, $7.19 for it at
   30 and 40 epochs and $3.28 for the chat check.
   Follow-up for the text control: compare [fixed readout scales](readout/README.md)
   at 4XS across the full training schedule before trying them with skills.
   The [S/M/L decoder comparison](fast_study/README.md) is complete
   (F38). The [late mixing, gating and depth study](fast_study/value_trials.md)
   is complete (F41). [The ten-epoch confirmation](confirm_sat/README.md)
   is complete (F45). The [three-way follow-up](confirm_sat/README.md#three-challengers-on-0280)
   kept the same default (F47). The [fusion check](confirm_sat/README.md#compiled-attention-on-0280)
   supports faster causal attention on the scalar decoder (F48). Stop
   work on this convolution variant for now.
   The [early LR screen](confirm_sat/README.md#early-learning-rate-on-0280)
   is complete (F49). Prioritize replicating the early boost against the
   original schedule on additional seeds. Check Ukrainian separately,
   along with results outside the new-wording category.
   The [0.31.1 decoder screen](confirm_sat/README.md#decoder-screen-on-0311)
   is complete (F50). Retire these three implementations at context 512.
   Revisit linear attention only if a longer context changes its speed trade-off.
   The [depth, width and FFN comparison](confirm_sat/README.md#depth-width-and-ffn-choice-on-0311)
   is complete (F51), as is the
   [context and cache comparison](confirm_sat/README.md#context-and-cache-on-0320)
   (F52). The [ten-epoch GEGLU comparison](confirm_sat/README.md#geglu-on-0330)
   selected vg2 (F53). The [follow-ups](confirm_sat/README.md#four-follow-ups-to-geglu-on-0330)
   retained it (F54). [Fused GEGLU on 0.35.0](confirm_sat/README.md#fused-geglu-on-0350)
   shortened training steps at all three sizes. The
   [next comparison](confirm_sat/README.md#decoder-and-chat-training-on-0350)
   selected `vg3` for new runs (F55).
   The [0.36.0 comparison](confirm_sat/README.md#four-decoder-candidates-on-0360)
   selected `vg4` (F59). [vg4.1](confirm_sat/README.md#vg41-text-training)
   speeds up its text loss (F60). [vg5](confirm_sat/README.md#canon-a-with-deltanet-2)
   keeps this kernel and adds local mixing (F61).
   [vg5.1](confirm_sat/README.md#vg51-text-training) fuses its RMSNorm and
   local mixing in training (F63).
   [vg6](confirm_sat/README.md#two-recurrent-layers-on-0360) adds a second
   recurrent update (F64). [vg6.1](confirm_sat/README.md#vg61-text-training)
   accelerates both recurrent layers in text training (F65). The next
   three decoder trials left vg6.1 ahead on mean chat accuracy (F67).
   [vg7](confirm_sat/README.md#conditional-ffn-reuse-on-0380) reuses one
   feed-forward block conditionally (F68).
   [vg8](confirm_sat/README.md#binding-and-the-second-geglu-pass-on-0390)
   adds a final attention head across depths (F69). The vg8.1 update
   skips one-off compilations in partial mixed batches (F70).
   [vg9](confirm_sat/README.md#refine-and-binding-on-0390) shares
   one scorer across both recurrent layers (F71). Check the gain after
   full training with long book rows and time the extra pass on one GPU.
   Hold the decoder revision fixed for dataset comparisons. Track counting, uncertainty and
   paired book answers alongside general chat.
   Revisit KV sharing if cache size becomes a deployment constraint.
   On books, check both option orders to expose fixed-letter answers.
   The [paired book cognition check](../bench/books/README.md) now
   accompanies final evaluation at every size (F37).
   In the [dependency pilot](dependency/README.md), a reference reader
   with a programmed clock comparison and supervised intermediate answers
   solved 512 of 512 paired cases with familiar wording and zero of 512
   after a new phrasing of the same comparison. Check novel wording
   separately when testing whether chat training teaches this skill.
   The [paired learning pilot](paired_learning/README.md) is complete
   (F66). Establish reliable training fit on role questions before
   testing paired batches or pair losses at chat scale.
   The [full-pass comparison](book_pass/README.md) is complete at S. Use one
   full read for mixed training and pin zero to reproduce sampled controls.
   Retain the planned comparison of the Value + Gated default against
   `--legacy-qwen3` on the current release with the full skills
   recipe. Include paired yes and no questions on the same
   fact, along with exact chat and the full benchmark. Keep the same
   recipe and parameter budget across candidates at each size.
8. **How big and how long.** *Round 1 done (F56); the law done (F57):
   one law over every run predicts a recipe's answers at any size and
   budget from one S run of it, within 0.6 points blind (#571).* The
   method, with the calibration run for each release and decoder and the
   release check: [docs/proposals/scaling.md](../docs/proposals/scaling.md).
   The XL check (F58, $0.87): the law holds to 60M for answers, but at
   10 epochs XL passes no more of the chat bench than L, so the chat
   model stays at L. Open: whether XL gains on the bench with more
   epochs or another learning rate.
