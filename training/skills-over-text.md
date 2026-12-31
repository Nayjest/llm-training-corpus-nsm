# Skills over text: the symbolic skills in the main model's training

The main model should learn the 79 symbolic skills of the catalogue and
keep the text quality it has without them. This design adds the skills
on top of the text: the model reads the corpus for the same epochs as
before, and the skill records come in addition, so the run gets longer
as the skills need more data. Skill data is counted in records per
skill, never as a share of a fixed run. It also asks the paper's open
question: does symbolic training help natural text once the skills
share the text's notation, numbers in words as well as in digits?

Three stages, three seeds each, at size S (8.9M parameters) and, for
the first, also XS (4.5M). Every arm uses the tokenizer that gives each
digit a token of its own (`digits = true`, F19):

1. **How much** (Q1): 8,000, 32,000 and 128,000 records a skill against
   text alone, at two sizes, and twice the text at S.
2. **When** (Q2–Q4): 32,000 records a skill spread evenly, rising
   towards the end, as a final phase, in blocks, with easier skills
   first, and under catalogue C3c's strict mastery gate.
3. **Notation and transfer** (Q5): the skills in digits and in words at
   each dose, and the scrambled controls of both notations at 32,000.

All three ran in one launch on 2026-12-18: 60 runs, $17 on RTX 3090s
at vast.ai (more than the $9–12 estimated: the gated and ordered arms
evaluate more slowly, and machines that never answered were paid for).
The recipe, every stage's winner in one arm, ran on 2026-12-19: 6 runs,
$2.54. The recipe at 128,000 with 30 and 40 epochs of text, beside text
alone at the same epochs, ran on 2026-12-20: 12 runs, $7.19 (one run
moved midway from a machine that trained at half speed). The chat
check, the 30-epoch recipe in the chat model against the same without
skills, ran the same night: 6 runs, $3.28 (one run moved from a slow
machine).
The tables are in [skills_over_text/results.md](skills_over_text/results.md),
made by `python -m training.skills_over_text.analyze`; section 6 keeps
what I expected before the runs.

## Results

![What the skills cost the text, and what they do to answers that say a number](skills_over_text/figures/cost_and_transfer.svg)

**A correction (F31).** "Number answers" and "probe answers" below pool
the valid and probe splits. The skill stream drew the facts the probe
holds out of the text (3 + 4, 2 + 6, 6 × 7), so the probe part of every
arm with skills partly recalls trained facts. On valid alone, which
holds no such facts, problems in words add 4.4 and 6.8 points of number
answers at 10 epochs (32,000 and 128,000 records a skill), digits −0.7
and −6.4, and the recipe at 20–40 epochs −0.6 to +0.6. See "Number
answers by split" in [results.md](skills_over_text/results.md).

1. **How much.** At S, 10 epochs of text, 8,000 / 32,000 / 128,000
   records a skill pass 41 / 58 / 68 of the 79 skills. A skill passes
   at a median of 3,700–8,400 records, about 14 times fewer than the
   catalogue's 0.8M model needed alone. The text pays in proportion to
   the skills' share of the rows: natural valid bpc +1.5 / +4.3 / +19.5
   thousandths of a bit over text alone (0.192); natural answers within
   a point up to 32,000, −2.1 points at 128,000. XS passes 31 / 53 / 61
   at a higher cost (+3.3 / +7.2 / +25.6 thousandths).
2. **Twice the text.** 20 epochs of text alone add 3.3 points of
   natural valid answers and 12.7 of number answers over 10 epochs. At
   20 epochs, 32,000 records a skill cost the text nothing (bpc −0.8,
   valid answers −0.3, probe +1.2) and pass 55.7 skills. It is one of
   the two arms that pass the text test, with `r8k-words`.
3. **When.** At 32,000 a skill the strict mastery gate passes 61.0
   skills against 58.0 for the even spread (+5, 0, +4 by seed) at the
   same cost to the text. Easier skills first pass 58.3. A rising share
   passes 59.0 at four times the cost. A final phase passes 63.7 but
   costs ten times as much (+40.7 thousandths, −4.2 points of valid
   answers). Blocks pass 43.3 and forget 16.7 skills they had passed;
   the others forget 1–2.
4. **Notation.** Number answers are the natural answers whose line
   says a number. In digits the skills do nothing for them (+0.1 points
   at 32,000) or hurt them (−5.2 at 128,000). With the 15 kinds in words
   beside their digit siblings, number answers gain 6.9 points at 32,000
   (3.7, 8.9, 8.1 by seed) and 10.2 at 128,000. The gain is on records
   that say numbers in words, not on records without numbers. Natural
   answers gain as well (probe +2.2). At 32,000, 0.7 digit skills are
   lost.
5. **The scrambled control is not neutral.** The same questions with
   every answer's numbers wrong cost 3.1–3.3 points of number answers
   against text alone. Measured against that control, the digits arm
   seems to transfer (+3.5); against text alone it does not.
6. **The recipe.** Every stage's winner in one arm: 20 epochs of text,
   the strict gate, digits and words; three seeds, $2.54.
   - At 32,000 records a skill it passes 57.3 skills, against 55.7 for
     the even spread in digits. It keeps the text (bpc −0.7, valid
     answers −0.1, probe +1.5). Number answers gain +1.4.
   - At 128,000 it passes 71.0 in every seed, the most of any arm, and
     10 of the 15 kinds in words. The text pays +2.2 thousandths, where
     it paid +19.5 at 10 epochs, and no answers: valid −0.0, probe
     +2.8, number answers +3.2 (3.6, 1.9, 4.1 by seed).
   - Against text alone at 10 epochs, the 128,000 recipe answers 3.2
     points more of valid, 4.6 more of probe and 15.9 more of number
     answers.
   - Twice the text alone already answers 73.1% of number answers
     (60.4% at 10 epochs). So the words add less on top of it: +3.2
     instead of +10.2.
7. **More text: the 128,000 recipe at 30 and 40 epochs.** Three seeds
   each, beside text alone at the same epochs.
   - Text alone answers more with every epoch and models the text
     worse: at 10 / 20 / 30 / 40 epochs, bpc 0.1919 / 0.1929 / 0.1983 /
     0.2058; valid answers 81.6 / 84.8 / 85.9 / 86.6; probe 76.6 /
     78.4 / 79.4 / 79.9; number answers 60.4 / 73.1 / 77.2 / 79.4.
   - With the skills the text worsens less: bpc −5.3 thousandths at 30
     epochs and −11.5 at 40 against text alone at the same epochs: most
     on records without numbers (−11.4 and −17.2), least on records
     with numbers in digits (−0.9 and −5.4). Answers are kept or better:
     valid +0.2 / +0.1, probe +2.3 / +2.1, number answers +2.3 / +2.7.
     Both arms pass the text test.
   - Both pass 69.0 skills (71.0 at 20 epochs): skills passed at 20
     epochs fall below 90% in some seeds, `partition` most (0.98 at 20
     epochs, 0.73 and 0.67 at 30 and 40). Kinds in words: 9.7 and 9.3
     of 15.
   - The 30-epoch recipe models the text as well as text alone at 20
     epochs (bpc 0.1929 for both) and answers 1.3 / 3.3 / 6.5 points
     more of valid / probe / number answers, with 69 skills. The
     40-epoch recipe answers the most of any arm: 86.7 / 82.0 / 82.1.
   - The recipe takes 1.7–2.1 times the GPU time of text alone at the
     same epochs (136 against 66 minutes at 30 epochs).
8. **The chat model.** The 30-epoch recipe with the chat model's
   layouts (each record read in the chat, corpus or plain layout; a
   skill row in chat or corpus) and its chat phase (2% more steps on
   the chat layout alone, the loss on assistant turns), against the
   same without skills; three seeds each, $3.28. The run's evaluations
   end before the chat phase, so both models are also asked in the
   chat template, after the phase and before it
   ([chat_eval.py](skills_over_text/chat_eval.py), `training.bench
   --chat`).
   - Before the chat phase the recipe does what it does without
     layouts. It passes 70.0 skills and 9.3 of 15 kinds in words, and
     keeps the text: bpc −3.4 thousandths, valid answers +0.1, probe
     +2.3, number answers +4.7. Asked in the chat template it passes
     71.0 and answers more: valid +2.1, probe +4.0, number answers
     +12.4. The bench in chat passes 219.3 of 455 cases against 175.7
     (+47, +39, +45 by seed).
   - The chat phase erases half the skills: 71.0 → 40.7, and 9.0 →
     5.3 kinds in words. An answer starts right and goes on as prose:
     `77+50=70+50=120: I have the first, then los demás.` where the
     record says `77+50=70+50=120 ; 7+0=7 ; 77+50=127.` Answers of
     several parts fall from 0.98–1.00 to 0.00: steps (`add_column`,
     `binary_trace`, `mul_large_scratch`) and chains (`copy_arrow`,
     `9 -> 5 -> 5 -> 1.`). The phase reads the corpus's records only,
     never a skill row.
   - The chat phase buys little here. Before it, 452–455 of the 455
     bench turns already end with `<|end|>`. It lowers the bench of
     both arms by 4–8 cases and raises bpc in the chat template by
     40–55 thousandths (the loss is on assistant turns only). It adds
     2.3 points of valid answers to text alone and 0.6 to the recipe.
   - After the chat phase the recipe still answers more than text
     alone: the bench in chat 211.7 against 172.0 (+47, +47, +25 by
     seed), valid +0.4, probe +3.1, number answers +6.0. A third of
     the bench's gain is on its symbolic cases (12.7 of 39.7), a third
     on chat (13.7), and the rest is the net of the natural skills: 16
     gain (`belief` and `names` +2.3, `count` and `relation` +2.0, …),
     5 lose (`why` −2.3, `people` −1.0, …).

By section 4's rules: E\* = 20 epochs of text; `gated` replaces `even`;
the notation is digits and words. The recipe at 32,000 passes the text
test. At 128,000 it fails it on bpc alone (+2.2 against +1.0), with
every answer kept or better, at 20 epochs of text, and passes it at 30
and 40 (item 7). With 30 epochs of text, 128,000 records a skill cost
the text nothing. That is now the main model:
[configs/qwen3-s.toml](configs/s.toml). In the chat model the
same recipe passes about 40 more of the bench's 455 cases in chat,
and the chat phase as it stands erases half its skills (item 8). Stage 1b (512,000) is not triggered,
since 128,000 fails the text test at 10 epochs. Stage 3b (scrambled at
128,000) is triggered: `r128k-words` gains on number answers over
`r128k`. Given item 5, text alone is the control that matters, and 3b
adds little.

The recipe at 128,000 never passes eight skills, the same eight at 20,
30 and 40 epochs of text. `partition` and `insert_after_marked` now
pass. The other eight of the ten below remain.
It also never passes five kinds in words: `div_mod_words`,
`is_prime_words`, `sub_small_words`, `progressions_words` and
`div_rem_words`.

The ten skills S never passes at 128,000 at 10 epochs fall into two
groups:
- **Three that one pass cannot compute:** `mul_large`, `binary_enc`
  and `div_mod`. The corpus also has their written-steps kinds
  (`mul_large_scratch`, `binary_trace`, `div_steps`), which pass.
- **Seven that the catalogue learned alone in one pass:** `is_prime`,
  `ring_multiturn`, `digit_prod`, `partition`, `insert_after_marked`,
  `hex_dec` and `gcd_small`, after 64,000–830,000 records at 0.8M.

## 1. What this rests on

From [experiments/README.md](../experiments/README.md) and the
catalogue ([experiments/catalogue](../experiments/catalogue/README.md)):

- **Fresh records, decidable prompts, written steps** (F1, F12, F16).
  With them a 0.8M model learns 80 of the 81 skills alone. Alone, a
  median skill needs 500 steps of 256 records (128,000 records), 56
  skills need at most 1,000 steps (256,000), and the slowest up to
  9,750 (2.5M). Four languages and six headers cost up to 2× (F5).
- **In one model, the limit is data per skill** (F17). On all 81 skills
  for 40,000 steps, a uniform mix passes 50 (52.7 at 3.2M): each skill
  gets about 126,000 records, and every skill it passes in all seeds
  needs at most 256,000 alone. Schedules that take data off mastered
  skills forget a third of them. Only a stricter gate (97% in two
  checks in a row, C3c) keeps them, and ends a little above the uniform
  mix: 51.7 (51–53) against 50.0 (48–51).
- **At a fixed budget, skills cost text, and transfer nothing** (F10).
  In `qwen3-s` runs of 12,300 steps, symbolic records at 0.87% of the
  tokens cost nothing measurable, at 5% about twice their share, and
  read first until learned they were the worst arm and were forgotten
  within 15–200 steps of text. Part of that cost is text they pushed
  out of a fixed budget; here no text is pushed out. Their records
  shared no notation with the text: the one hint of transfer was in
  the record kinds written in digits.
- **Size buys speed; a BPE that glues digits costs arithmetic** (F18,
  F19). On a 26-skill panel, four layers of width 64 learn every skill
  alone, and larger models learn them in fewer steps (median 1,500 at
  4 × 64, 1,000 at 4 × 128, 750–875 at width 256). The main model's BPE
  loses four arithmetic skills that the same BPE with each digit apart
  learns.
- **S has room for more text.** On fresh stories and talks, S trained
  twice as long nearly matched M on the template bench
  (`qwen3-s-c-fresh`). Ten epochs of the release do not yet wear it
  out, so the text dose is a question too.

The owner's priorities: first the best abilities for a model of limited
size, with data and steps free to grow; then training speed.

## 2. The unit: records per skill, on top of the text

A config says how many records of each skill the run trains on
(`[skills] records`) and how many epochs of the corpus it reads
(`[train] epochs`). The run's steps follow:

    steps = (epochs × corpus rows an epoch + records × skills ÷ records a row) ÷ batch

On datasets 0.14.0 with the digits tokenizer (`bpe8k-d0.14.0-chat-digits`,
measured):

| | |
|---|---:|
| corpus rows an epoch (natural records; the release's `symbolic` left out) | 43,789 (1,369 steps of 32) |
| skills | 79 |
| skill records a 512-token row | 8.61 (11.43 with the plain BPE: digits take more tokens) |
| steps a 1,000 records per skill add | 287 |

The run measures records a row itself at its start
(`data.SkillStream.records_per_row`), so the same config trains the
same records per skill on any tokenizer or dataset, with as many more
steps as that takes. Digits apart make a skill record about 28% longer;
counted in tokens or rows, the arms would get a quarter fewer records.

| records a skill | skill steps added | at 10 epochs: steps, skill share of rows | at 20 epochs |
|---:|---:|---|---|
| 0 | 0 | 13,690 | 27,380 |
| 8,000 | 2,295 | 15,985, 14.4% | |
| 32,000 | 9,178 | 22,868, 40.1% | 36,558, 25.1% |
| 128,000 | 36,711 | 50,401, 72.8% | |
| 512,000 | 146,841 | 160,531, 91.5% | |

128,000 is what a median skill took alone at 0.8M; 8,000 and 32,000
are a sixteenth and a quarter of it, in case a model ten times larger
learns from fewer (F18).

Every run keeps what it trained: metrics.jsonl has, at each evaluation,
the skill rows and each skill's records trained so far; summary.json
has the records each skill had when it first passed 90%
(`passed_records`); run.json has the records each skill had in all.
So one run gives every skill's records-to-pass in the mix, the number
Q1 asks for, and no run needs a fixed budget.

### What the code adds

All of it in the skill stream (`training/data.py`, `training/train.py`)
and the evaluation (`training/evaluate.py`); a config without the new
keys trains as before.

- `[skills] records` instead of `share`: records per skill over the
  run. A `Plan` lays the skill rows out over the run's rows by a
  profile, and each epoch is its corpus rows plus the skill rows that
  fall between its first corpus row and the next epoch's.
- `[skills] profile`: where the skill rows come (`data.before`), each
  averaging the run's share. `even`; `rising` (`rise_from`, 0.25: from
  a quarter of the average share to 1.75 of it); `late` (`phase_share`,
  0.8: none, then a last phase at 80% skill rows, as long as the
  records need); `blocks` (`blocks`, 10: blocks of skill rows alone,
  one in the middle of each tenth of the run). A profile that would
  need all the rows (no text) is refused.
- `[skills] schedule = "ordered"` (`warmup` 0.3, `floor` 0.1): a skill
  comes in at full weight once the run is `warmup × depth ÷ deepest`
  of the way through, its depth the longest chain of prerequisites in
  the pilot's graph (`Kind.needs`); before that it has `floor` of it.
  Weights are normalised, so no skill ever falls below its uniform
  share once it is in (F17), and after the warm-up all are uniform.
- `[skills] schedule = "gated"` (`gate` 0.97, `gate_checks` 2, `kept`
  0.2): catalogue C3c's gate. A skill is mastered once its held-out
  records are 97% right in two evaluations in a row, and stays so; the
  mastered share a fifth of the skill rows, the others the rest. It
  follows the evaluations, so its run draws each part of an epoch's
  skill rows when training reaches it (`SkillStream.due`), by the
  weights of the latest evaluation; every other schedule draws an
  epoch's parts when it starts, as before.
- `[skills] notation`: `digits` (the default) draws the kinds in digits
  alone, as the stream does now; `both` adds the kinds in words, each
  beside its sibling in digits (`Kind.sibling`, one canonical key, so
  one split). A pair shares one skill's records, half each, so both
  notations train the same rows and steps. A kind in words has its
  sibling's prerequisites.
- `[skills] scramble = true`: every record takes the answers of another
  record of its kind and language whose answers have the same shape
  (as many, in digits or in words where its own are), and their numbers
  are made wrong in their own notation: every digit through catalogue
  C2's fixed permutation, every number word swapped for another. The
  same questions, notation and text shape; no answer, and no step of a
  written trace, holds (`62+29` gets `56+96=57+97=27 ; 6+6=34 ;
  56+96=44`). It is the control a claim of transfer needs (rule 4 of
  experiments/README.md).
- `[train] eval_numbers = true`: each evaluation, and summary.json,
  sums the natural held-out records by the numbers they hold
  (`evaluate.number_sums`, section 4).
- With a plan, each epoch draws its skill records in 8 parts (more
  where a part would pass 8,192 rows, to keep memory low), each by
  the schedule's weights where it comes in the run, in batches of 256
  seeded by the run, the part and the batch. A large part is drawn by
  worker processes (`NSM_SKILL_WORKERS`, up to 8): the same records
  as one process would draw, 7× faster. One process draws a record
  in about 0.17 ms, which at 128,000 records a skill would add half a
  run's time.
- `training/cloud`: a config row of a launch file may give a `weight`,
  the run's steps over its corpus epochs' steps, so the runs share out
  evenly over the machines.

## 3. Questions and arms

All arms: `qwen3-s` (or `qwen3-xs`) as trained so far, with digits
apart; the corpus's natural records (`[data] weights = { symbolic = 0 }`);
the skills of `nsm.core.symbolic` in the four languages, held out by
key, 512 held-out records a skill. One optimiser and one learning-rate
schedule a run (warm-up 200 steps, constant, linear decay over the last
fifth), evaluation every 250 steps, three seeds; a seed starts from the
same weights in every arm.

### Q1. Budget: how much text, how many skill records, how many steps

**Stage 1**, every skill arm `even`, `uniform`, in digits:

| size | text | 0 (control) | 8,000 a skill | 32,000 | 128,000 |
|---|---|---|---|---|---|
| S | 10 epochs | [qwen3-s-text](configs/archive/skills-over-text/s-text.toml) | [qwen3-s-r8k](configs/archive/skills-over-text/s-r8k.toml) | [qwen3-s-r32k](configs/archive/skills-over-text/s-r32k.toml) | [qwen3-s-r128k](configs/archive/skills-over-text/s-r128k.toml) |
| S | 20 epochs | [qwen3-s-text-e20](configs/archive/skills-over-text/s-text-e20.toml) | | [qwen3-s-r32k-e20](configs/archive/skills-over-text/s-r32k-e20.toml) | |
| XS | 10 epochs | [qwen3-xs-text](configs/archive/skills-over-text/xs-text.toml) | [qwen3-xs-r8k](configs/archive/skills-over-text/xs-r8k.toml) | [qwen3-xs-r32k](configs/archive/skills-over-text/xs-r32k.toml) | [qwen3-xs-r128k](configs/archive/skills-over-text/xs-r128k.toml) |

What it measures:

- skills passing at the end against records a skill, at two sizes: the
  dose-response curve, and how it moves with model size;
- each skill's records at its first pass (`passed_records`), from the
  128,000 runs: the records each skill needs in the mix at this size,
  to set beside C1's records alone at 0.8M;
- what the skills cost the text, against the control of the same size
  and text epochs, and whether 20 epochs of text change that cost or
  the text itself.

**Stage 1b**, only if stage 1 says so (section 4):
[qwen3-s-r512k](configs/archive/skills-over-text/s-r512k.toml), 512,000 records a skill,
for the slow skills that need 1,000–9,750 steps alone.

### Q2. Timing: spread, blocks, or a final phase

**Stage 2**, at S, 10 epochs of text, 32,000 records a skill (stage 2
uses stage 1's even arm). Each arm has the same records of each skill,
the same corpus rows and the same steps; only where the skill rows
come differs. The share of skill rows in each tenth of the run:

| arm | config | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th | 9th | 10th |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| even | [qwen3-s-r32k](configs/archive/skills-over-text/s-r32k.toml) | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 |
| rising (Q3) | [qwen3-s-r32k-rising](configs/archive/skills-over-text/s-r32k-rising.toml) | .13 | .19 | .25 | .31 | .37 | .43 | .49 | .55 | .61 | .67 |
| late | [qwen3-s-r32k-late](configs/archive/skills-over-text/s-r32k-late.toml) | 0 | 0 | 0 | 0 | .01 | .80 | .80 | .80 | .80 | .80 |
| blocks | [qwen3-s-r32k-blocks](configs/archive/skills-over-text/s-r32k-blocks.toml) | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 |
| ordered (Q4) | [qwen3-s-r32k-ordered](configs/archive/skills-over-text/s-r32k-ordered.toml) | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 |
| gated (Q4) | [qwen3-s-r32k-gated](configs/archive/skills-over-text/s-r32k-gated.toml) | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 | .40 |

- **late** is the final phase large models use for math and code: a
  share kept low (here none) through most of training and raised for
  the end, the learning rate's decay inside it. At 32,000 records a
  skill it starts at 49.8% of the run, so it takes in the decay (the
  last 20% of the steps), and keeps text at a fifth of its rows. It
  never cuts a mastered skill: nothing is mastered before it.
- **blocks** puts each tenth's skill rows in one unbroken block in the
  middle of the tenth: 918 steps of skills alone, 1,369 steps of text
  between blocks, 685 before the first and after the last, so the run
  ends on text. It is the one arm that cuts mastered skills to nothing
  between blocks, against F17: it tests whether F10's forgetting holds
  in the main model.
- "Skills first until learned" is left out: it was the worst arm of
  F10, and the corpus forgot it.

### Q3. Share over time: constant or rising

**rising** grows the share in a straight line from 0.10 to 0.70. No arm
lowers the share once it has risen, so no mastered skill is cut below
its uniform share (F17); `blocks` and `gated` (Q4) are the exceptions,
each on purpose. A rising share gives the text
more of the model early and the skills more of the decay. At higher
doses the slope must be gentler: with 128,000 records a skill (an
average share of 0.73) a rise from 0.25 would need more than all the
rows at the end, and the plan refuses it (`Plan` checks every
profile's peak).

### Q4. Variety and order

Every arm keeps the stream's variety: fresh records from the
generators, each skill drawn at random by its weight, in random
languages, packed in random order, held-out problems never trained.

**ordered** keeps the benefit of order without the cut that cost C3 a
third of its skills. The 79 skills have prerequisite depths 0 to 11.
At the start the 5 skills with none get 6.4 times their uniform share
and the deepest 0.64 of it. Each skill comes in at its depth's point
of the first 30% of the run and is never lowered below uniform after;
from 30% on all are uniform. Over the run, the skills without
prerequisites get 1.34 times the records of `even` and the deepest
0.76: order costs the hardest skills a quarter of their data, which
F17 says is what decides. The arm asks whether order is worth that.

**gated** is the one schedule that cuts mastered skills below their
uniform share, and the one C3c found to end above the uniform mix: with
mastery counted at 97% in two checks in a row instead of 90% in one, the
mastered skills, kept at 20% together, forgot 3.3 instead of 22, and the
schedule ended at 51.7 skills (51–53) against 50.0 (48–51). Here the
gate reads the stream's own evaluation, 512 held-out records a skill
every 250 steps, so two checks are 500 steps apart; each part of the
skill rows (about 290 steps of training at 32,000 a skill) is drawn by
the weights of the latest one. The arm asks whether moving data from
held skills to the ones still learning pays in the main model, where
each skill gets far more records than in C3.

### Q5. Notation: do the skills help natural text when they share its numbers?

F10 found no transfer from symbolic records to natural text, but its
records wrote every number in digits, while the text says most of its
numbers in words («три телефони», «двадцять дев'ять»). The kinds in
words (`nsm.core.symbolic.words`, from the number-words session) say
the problems of 15 digit kinds in words: asked in words and answered in
words, asked in words and answered in digits, or asked in digits and
answered in words, in the four languages, with the sibling's canonical
key. **Stage 3** crosses the notation with the dose, and gives each
notation its scrambled control at 32,000:

| notation | 8,000 a skill | 32,000 | 128,000 | 32,000, scrambled | 128,000, scrambled (3b) |
|---|---|---|---|---|---|
| digits | [qwen3-s-r8k](configs/archive/skills-over-text/s-r8k.toml) | [qwen3-s-r32k](configs/archive/skills-over-text/s-r32k.toml) | [qwen3-s-r128k](configs/archive/skills-over-text/s-r128k.toml) | [qwen3-s-r32k-scr](configs/archive/skills-over-text/s-r32k-scr.toml) | [qwen3-s-r128k-scr](configs/archive/skills-over-text/s-r128k-scr.toml) |
| digits and words | [qwen3-s-r8k-words](configs/archive/skills-over-text/s-r8k-words.toml) | [qwen3-s-r32k-words](configs/archive/skills-over-text/s-r32k-words.toml) | [qwen3-s-r128k-words](configs/archive/skills-over-text/s-r128k-words.toml) | [qwen3-s-r32k-words-scr](configs/archive/skills-over-text/s-r32k-words-scr.toml) | [qwen3-s-r128k-words-scr](configs/archive/skills-over-text/s-r128k-words-scr.toml) |

The digits row is stage 1's. Both notations train the same rows and
steps: in `both`, each of the 15 pairs shares one skill's records,
half in digits and half in words. A scrambled arm reads the same
questions in the same shape, each with another problem's answers and
every number in them wrong, so it sees the same notation and the same
number of skill tokens, and no computation that holds. The difference between an arm and
its scrambled control is what learning the skills did to the text; the
difference between the two notations' gaps is what sharing the
notation added. Stage 3b runs the scrambled controls at 128,000 only if
`qwen3-s-r128k-words` gains on number text over `qwen3-s-r128k`.

The full cross of notation with every arm of stages 1 and 2 would cost
about 18 GPU-hours more. Stage 3 crosses it with the dose at the even
spread instead. If stage 2's winner is not `even`, its `words` twin
joins the confirmatory runs (section 4).

## 4. What is measured, and the decision rules

**Text**, natural records only (every record type but `symbolic`),
pooled over the four languages, valid and probe, the final model:

- natural valid bits per character, and natural valid and probe
  answers right, from each evaluation's `types` sums, as
  `training/foundations/analyze.py` pools them;
- **number text** (`evaluate.number_sums`, from `numbers` in
  metrics.jsonl and summary.json): the held-out natural records in three
  groups, those with a digit (`digits`), those that say a number only in
  words (`words`), and the rest (`none`), each with its bits per
  character and answers right; and the **number answers**, the answers
  whose line says a number in digits or in words (`number answers`),
  right of them. A number word is any word of the language's numerals
  and of the numbers 1–99 said alone (`nsm.core.arithmetic.number`,
  and the hundreds and thousands of `nsm.core.number_words` once it is
  there). On the Ukrainian valid split of datasets 0.14.0: 552 natural
  records with digits, 432 with numbers in words only, 1,823 with none;
  949 of 7,539 answers say a number;
- the bench (`python -m training.bench <run>`): its natural cases (all
  but the 40 `symbolic_*`), and the 40 symbolic ones on their own;
- effective natural data along the run (Hernandez et al. 2021, as in
  foundations): the natural tokens the control needed to reach the
  arm's natural valid bpc, over the natural tokens the arm read, in the
  constant-rate part of the run. With text held fixed, 1 means the
  skills cost the text nothing.

**Skills**, each skill on its 512 held-out records, greedy and exact:

- skills passing 90% at the end (`summary.json` `skills.passed`): of
  the 79 digit kinds in every arm, and of the 15 kinds in words apart
  in the `words` arms;
- skills passing in all three seeds;
- mean share right (`skills.mean`) and by language (`skills.by_lang`);
- each skill's records at its first pass (`skills.passed_records`) and
  its step (`skills.passed_at`);
- forgetting: skills at 90% at some evaluation and below at the end
  (from metrics.jsonl `skills.accuracy`).

**Steps and time**: steps, and GPU seconds of training
(`run.json` `train_seconds`).

**Decision rule for the recipe** (Q1–Q4). Each arm is compared with the
text-only control of its size and text epochs, seed by seed (the same
seed starts from the same weights).

1. *Text kept*: the mean difference in natural valid bpc is at most
   +1.0 thousandths of a bit, and natural valid answers and natural
   probe answers each lose at most 0.5 points. (At 0.87% of a fixed
   budget, foundations measured +0.48 ± 0.95 thousandths and 0.2
   points: neutral; at 5%, +2.39 and 0.6: a cost.) The bench is
   reported, not gated: its 343 natural questions, many of them one
   story in four languages, are weaker evidence than about 24,000
   valid answers.
2. Among arms that keep the text, the most of the 79 skills passing at
   the end, mean over seeds.
3. Arms within 2 skills of the best are tied; of those, the fewest
   steps wins (priority 2), then the lower natural valid bpc.
4. A stage-2 arm replaces `even` only if it passes at least 2 skills
   more on average, and more in at least 2 of the 3 paired seeds.

How the stages use it:

- **Records a skill (R\*)**: the smallest dose of stage 1 that keeps the
  text and passes within 2 skills of the best dose, at each size.
- **Stage 1b** runs if 128,000 passes at least 5 skills more than
  32,000 at S, with the text kept: the curve has not flattened.
- **Text epochs (E\*)**: 20 if `qwen3-s-text-e20` beats `qwen3-s-text`
  by at least 0.5 points of natural valid answers; the skill cost is
  then read from `qwen3-s-r32k-e20` against `qwen3-s-text-e20`.
- **Timing**: stage 2 is run at 32,000 records a skill to fit in the
  same launch. If R\* differs, the stage-2 winner and `even` are run
  again at R\* (6 runs), with the winning notation, before the recipe
  is fixed.

**Decision rule for transfer** (Q5, the paper's question). Each arm
against its scrambled control, seed by seed, on the number answers of
valid and probe pooled (about 7,600 answers, so a point is about two
standard errors of one run):

1. *Transfer* when the arm beats its scrambled control on number
   answers by at least 1.0 point on average and in all 3 seeds, and
   its gain on the `digits` and `words` records' bits per character is
   larger than its gain on the `none` records (the effect sits on the
   numbers, not on text in general). An arm that only beats the
   text-only control may owe it to the extra steps; the scrambled
   control has the same steps.
2. *Shared notation helps* when `digits and words` passes rule 1 and
   its gap over its control exceeds the `digits` arm's gap over its
   control by at least 1.0 point on number answers, the most on the
   `words` group.
3. *No transfer* when every gap is within ±1.0 point and ±1.0
   thousandths of a bit: F10 holds even with shared notation, at this
   size.
4. Which notation goes into the recipe: `digits and words`, unless it
   loses the text test or 2 or more of the 79 digit skills against
   `digits` at the same dose (it gives the 15 paired kinds half their
   digit records).

The answer to Q1 is then a recipe for each size: E\* epochs of text, R\*
records a skill in the chosen notation, and the steps they take by the
formula in section 2.

## 5. Cost

Times measured on RTX 3090s: S trains a step in 0.075 s (a
foundations run: 919 s for 12,300 steps), XS in about 0.046 s (0.62 of
S in the local runs of datasets 0.1.0); an evaluation with the skills
takes about 9 s at S and 6 s at XS, every 250 steps; 2 minutes a run
for the rest. vast.ai's 3090s cost about $0.20 an hour, $0.23 with the
machines' setup in the foundations launch.

| stage | runs | steps a run | GPU-hours | dollars |
|---|---:|---|---:|---:|
| 1: S, 10 epochs | 12 | 13,690–50,401 | 9.9 | 2.0–2.5 |
| 1: S, 20 epochs | 6 | 27,380–36,558 | 6.1 | 1.2–1.5 |
| 1: XS, 10 epochs | 12 | 13,690–50,401 | 6.4 | 1.3–1.6 |
| 2: S, timing, order and the gate | 15 | 22,868 | 11.0 | 2.2–2.8 |
| 3: S, notation and scrambled controls | 15 | 15,985–50,401 | 12.9 | 2.6–3.2 |
| **one launch, stages 1–3** | **60** | | **46.4** | **9.3–11.6** |
| 1b: S, 512,000 a skill, if needed | 3 | 160,531 | 14.9 | 3.0–3.7 |
| 3b: S, scrambled at 128,000, if needed | 6 | 50,401 | 9.5 | 1.9–2.4 |

[cloud-skills-over-text.yml](cloud-skills-over-text.yml) has stages
1–3 on 20 machines, 2.1–2.6 GPU-hours each, about 3 hours from start to
end, budget $12.
[cloud-skills-over-text-r512k.yml](cloud-skills-over-text-r512k.yml)
(budget $5) and
[cloud-skills-over-text-r128k-scr.yml](cloud-skills-over-text-r128k-scr.yml)
(budget $3.50) have the follow-ups. Before the launch, the kinds in
words must be in `nsm.core.symbolic` (#377) and in a released dataset
(#379, datasets 0.15.0), so every arm and control reads that version,
and one config's smoke run locally (rule 11 of experiments/README.md):

```
python -m training.train training/configs/qwen3-s-r32k-words.toml --smoke --force --cpu
python -m training.cloud up training/cloud-skills-over-text.yml
```

## 6. What I expect, and why

These are guesses, to be checked against the runs.

- **Dose.** At S, 8,000 a skill passes the copying, counting and
  table skills that C1 learned in 250–500 steps alone; 32,000 most of
  the one-pass skills; 128,000 most of the 79 but the slowest dozen.
  With digits apart, the arithmetic skills the plain BPE lost on the
  26-skill panel should pass (F19). XS passes fewer at every dose, by a
  little at 8,000 and more at 128,000 (F18).
- **Text.** With no text pushed out, 8,000 a skill should cost nothing
  measurable. 32,000 (40% of the rows) may cost a little, and 128,000
  (nearly three quarters) probably fails the text test at S and surely
  at XS: the cost is capacity, which grows with the skills' share at a
  fixed size. Twice the text should help the text by more than the
  skills cost it.
- **Timing.** `even` wins. Each arm gives each skill the same records,
  and F17 found that this, not the order, decides what passes; the
  uniform mix forgot only 4.7 of 54.7 skills in C3, so moving data to
  the end has little to recover. `rising` should tie within 2 skills:
  it gives the decay more skills and the early text more room, and the
  two roughly cancel. `late` probably passes the most skills at the end
  (they are learned at a high share and never left), but its decay is
  four fifths skills and so probably fails the text test. `blocks`
  should pass the fewest: F10 saw skills read alone forgotten within
  15–200 steps of text, and the run ends on 685 steps of it. `ordered`
  should pass the easy skills earlier and end with fewer of the deep
  ones, which lose a quarter of their records. `gated` should tie with
  `even` or beat it by a little, as in C3c (1.7 skills, inside the
  rule's 2-skill tie): at 32,000 records a skill most skills are held
  long before the end, and the records it moves to the slow ones are
  what F17 says they lack. It is the arm most likely to win the most
  skills; the rule asks it for 2.
- **Notation and transfer.** If symbolic training helps natural text
  at all, it shows on the number answers of the `words` group: the
  word problems answer «Двадцять дев'ять» as the corpus's own halves
  and comparisons do. I expect a small gain there for `digits and
  words` over its scrambled control at 32,000 and more at 128,000, and
  none on the `none` records. The `digits` arm should show little over
  its control, as F10 found, except perhaps on the `digits` group.
  Whether the gain clears 1.0 point is the open question.

So the likely recipe is the even spread at the dose stage 1 finds, in
digits and words, the simplest stream there is. The runs earn their
cost if `rising` or `late` beats it by the rule, if the dose curve says
how far the records must go at each size, and if stage 3 answers the
paper's question either way.

## 7. The tokenizer

Every arm uses `digits = true`: the plain BPE's vocabulary and merges,
with each digit split off in front (#372, #374), so text without digits
keeps its ids. F19 found that the plain BPE loses arithmetic skills
that digits apart learn; with the skills in every arm there is no case
for the plain BPE here. Its skill records are about 28% longer, which
the records-a-skill sizing absorbs (section 2). A plain-BPE twin of an
arm differs only in `digits`, and trains the same records of each skill
in fewer steps.

## 8. Limits

- One dataset version and tokenizer: the numbers of section 2 move
  with either, and the runs measure their own. The kinds in words
  change the release (its text and its `symbolic` records), so every
  arm and control must read the same version. One kind in words draws
  a narrower range than its sibling (`digit_sum_words` at most 6
  digits): its held-out problems are a subset of `digit_sum`'s, so the
  pair still shares one split.
- The notation code was checked against #377 before it is merged (its
  `nsm`, this `training`): 94 kinds, 79 skills, the 15 pairs at half a
  skill each, `is_fact` the same within each pair, and scrambled answers
  in words that say wrong numbers in words.
- Number words are found by their forms in the grammar and the number
  generators: a case form the grammar does not give (a genitive
  «двох») leaves its record in `none`, which makes the number groups
  slightly smaller, never wrong.
- Two sizes. "Model size is key" needs at least a third point; M
  (17.3M) at the chosen recipe is the next one.
- The chat check (item 8) ran one chat phase, the chat model's: the
  corpus's records only. A phase with skill rows in it, or no phase at
  all, is not run. The model before the phase is its best epoch: the
  last for the recipe, 28–29 of 30 for text alone.
- Three seeds, Student's t with two degrees of freedom: thresholds of
  section 4 are set near the spread foundations measured, so a small
  real cost can pass as none.
- Stage 2 at one dose and one notation, stage 3 at one timing. The
  timing effects may change with the dose and the notation; the rerun
  at R\* checks the winner only.

## 9. Reproduce

```
python -m unittest training.test_skills training.test_mix training.cloud.test_cloud
NSM_TRAIN_SMOKE=1 python -m unittest training.test_skills.Smoke     # two tiny runs on the CPU
python -m training.cloud up training/cloud-skills-over-text.yml      # stages 1, 2 and 3
python -m training.cloud up training/cloud-skills-over-text-r512k.yml     # stage 1b, if needed
python -m training.cloud up training/cloud-skills-over-text-r128k-scr.yml # stage 3b, if needed
python -m training.cloud up training/cloud-skills-over-text-recipe.yml    # the recipe in one arm
python -m training.cloud up training/cloud-skills-over-text-epochs.yml    # the 128k recipe at 30 and 40 epochs
python -m training.cloud up training/cloud-skills-over-text-chat.yml      # the chat check
python -m training.skills_over_text.chat_eval <run>                  # a chat run asked in the chat template
python -m training.skills_over_text.chat_eval <run> --weights best   # the same before its chat phase
python -m training.bench <run> --chat                                # the bench in chat (and --weights best)
python -m training.bench <run>                                       # each final model's bench
```
