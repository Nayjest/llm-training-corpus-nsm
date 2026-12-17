# Foundations transfer: do symbolic records make the corpus learn faster?

At the corpus's own scale, symbolic records do not make the rest of the
corpus learn faster. Twelve `qwen3-s` runs (8.9M parameters, 12,300
steps each, three seeds per arm) show it four ways:

- **Mixed in as released (0.87% of the tokens), they bring nothing.**
  Effective natural data is 1.000 early in training (steps 250–2,000;
  95% interval 0.997–1.004). Later it is 0.977 (0.947–1.007). Both are
  below the break-even 1.009 a symbolic token worth one natural token
  would give. The final models match the control within the seeds'
  spread: natural valid answers 84.0% against 84.2%.
- **Read first, the same records help only at the start, and no more
  than natural text would.** Up to step 2,000 the model reads natural
  text as if it had read 10% more of it (1.104, 1.051–1.160). That is
  about 0.9 of what the same tokens of natural text would give
  (break-even 1.118). The head start then washes out: by step 3,000
  the control has caught up, and the final models equal the control's
  (natural valid bpc −0.01 ± 0.24 thousandths). The 100 steps of
  symbolic records fell inside the warm-up and were not learned:
  symbolic answers end at 1.5%.
- **Six times as many (5.0%) cost about twice their share.** In the
  middle of training effective natural data is 0.948 (0.906–0.991): the
  arm gave up 5% of its natural tokens and lost about 10%. The final
  models stay worse on natural text, +2.39 ± 0.80 thousandths of a bit
  per character, in every seed.
- **What they do teach is themselves.** Symbolic valid answers reach
  75.0% mixed in and 98.9% at six times, against 0.8% without them.
  Symbolic bench cases rise from 0.7 to 10.0 of 40.

The one hint of transfer sits where #301 says it should, in shared
notation. At 5.0%, the final models predict the kinds written in digits
(numbers, program, grid, estimate, sequence) slightly better in all
three seeds: −1.93 ± 2.15 thousandths of a bit, not significant.

**Recommendation.** Keep the symbolic records as their own skill at
today's small share: at 0.87% they cost the rest of the corpus nothing
measurable, and they teach their own tasks. Do not grow them, and do
not move them first, in the hope of faster learning of text: neither
helps here, and 5% hurts. Foundations data will earn a larger place
only if it shares the corpus's notation (numbers in words, steps
written into the records' own text, as #301 found), or if the effect
appears at a scale this test does not reach (see the limits). The new
`[data] weights = {symbolic = 0}` leaves the records out of a run.

## 1. Question

Datasets 0.11.0 added `symbolic` records ([docs/symbolic.md](../../docs/symbolic.md)):
27 kinds of copying, counting, column arithmetic, binary and bracket
tasks, 1,030 a language, 0.87% of the training tokens. Should such
foundations data be part of the corpus? It earns its place if it makes
the corpus's own records, the *natural* ones, learn faster, as
pre-pretraining on formal or procedural data is reported to do for
language at larger scale: about a third fewer tokens after
hierarchical formal languages (Hu et al. 2025, arXiv 2502.19249), and
the same quality from 55–86% of the data after 0.1–0.3% procedural
data first (Jiang et al. 2026, arXiv 2601.21725).

The symbolic-foundations pilot (PR #289) saw no transfer at 900 steps
on a 0.9M byte-level model. PR #301 (`experiments/skill_unlock/`) shows
that test could not have seen it, and that skills do transfer when
they share notation. This experiment asks the question again in the
main pipeline, at the scale the corpus is trained at.

## 2. Design

Four arms of `qwen3-s` (8.9M parameters, the corpus's BPE), datasets
0.11.0, three seeds each. The arms differ only in which records an
epoch reads (`[data] weights` and `[data] first`, see
[train.py](../train.py)):

| arm | config | symbolic records | share of tokens |
|---|---|---|---:|
| none | [qwen3-s-sym-none](../configs/qwen3-s-sym-none.toml) | left out: the control | 0% |
| mixed 0.87% | [qwen3-s-sym-mixed](../configs/qwen3-s-sym-mixed.toml) | mixed into every epoch, as released | 0.87% |
| first 0.87% | [qwen3-s-sym-first](../configs/qwen3-s-sym-first.toml) | the same records, all read first: 10 passes, about 100 steps, then epochs without them | 0.87% |
| mixed 5.0% | [qwen3-s-sym-x6](../configs/qwen3-s-sym-x6.toml) | mixed in, each read six times an epoch | 5.0% |

- **Equal compute.** Every arm trains 12,300 steps of 32 sequences of
  512 tokens, just short of 10 epochs of the corpus as released
  (`[train] steps`). The learning rate is the same at every step: a
  warm-up over 200 steps, 1e-3 until step 9,840, then a linear decay
  to 0. So the symbolic tokens of an arm take the place of natural
  ones: the control reads about 0.9% more natural tokens than the
  mixed arm, and 5% more than the 5.0% arm.
- **Paired seeds.** A seed starts from the same weights in every arm,
  so differences are taken seed by seed.
- **Dense curves.** Every 250 steps each run evaluates all of valid and
  probe and keeps bits and answers right per record type
  (`[train] eval_steps`, `[train] eval_types`), 49 points a run.

What is measured, on the natural records (every type but `symbolic`),
pooled over the four languages:

1. **The same step.** Natural valid bits per character of an arm minus
   the control's, seed by seed: below zero, the arm predicts natural
   text better for the same compute.
2. **Effective data** (Hernandez et al. 2021, arXiv 2102.01293). At each
   step of constant learning rate, the natural tokens the control
   needed to reach the arm's natural valid bpc, divided by the natural
   tokens the arm had read. 1 is no transfer; above 1 the symbolic
   tokens saved natural data. A symbolic token worth exactly one
   natural token gives the *break-even* ratio, all tokens read over the
   natural ones (1.009 for the mixed 0.87% arm, 1.053 for the 5.0% arm):
   above it, symbolic tokens are worth more than natural ones, the
   claim of the pre-pretraining papers.
3. **The final models**, after the decay: answers right on valid and
   probe, by group of record types, and the bench.

The groups separate where transfer is expected from where it is not.
*Digits*: estimate, grid, numbers, program, sequence, the kinds whose
records are written in digits and symbols as the symbolic ones are
(75–100% of their records have digits). *In words*: arithmetic,
calendar, clock, spelling, the same skills with numbers written as
words. *Other kinds* and *stories*: the rest.

How small an effect this can see: at this size the seed-to-seed spread
of valid bpc in the middle of training is 0.0002–0.0006 (the three
`qwen3-s` seeds on datasets 0.1.0), about a tenth of an epoch of
training. With three paired seeds an effective-data change of a few
percent is visible; the papers above report 14–45%.

## 3. Results

All numbers are in [results.md](results.md), drawn from the runs by
[analyze.py](analyze.py); the runs are listed there. The launch cost
$0.91 on vast.ai: 6 RTX 3090s, about 20 minutes a run.

### Natural text, step by step

![natural valid bpc minus the control's](figures/delta_natural.png)

Each panel is an arm minus the control, seed by seed (thin lines) and on
average (thick), in thousandths of a bit per character. The mixed arm
sits just above zero all the way. The first arm starts worse, since its
first 100 steps read no natural text, then closes the gap during the
decay. The 5.0% arm stays about 3 thousandths worse.

![effective natural data](figures/effective_data.png)

The same curves read as effective data: natural tokens the control
needed, over natural tokens the arm read. The dashed line is break-even,
a symbolic token worth one natural token. Only the first arm's early
points rise well above 1: they follow its break-even down to step
1,500, then fall away from it. Late in the constant learning rate the
control's curve flattens, so 0.001 bpc there is about 4.5% of the data
and the late points scatter.

| arm | effective data, steps 250–2,000 | steps 2,000–9,840 | break-even | final natural bpc − control (×1000) |
|---|---:|---:|---:|---:|
| mixed 0.87% | 1.000 (0.997–1.004) | 0.977 (0.947–1.007) | 1.009 | +0.48 ± 0.95 |
| first 0.87% | 1.104 (1.051–1.160) | 0.980 (0.908–1.059) | 1.118 early, 1.023 later | −0.01 ± 0.24 |
| mixed 5.0% | 1.013 (0.968–1.061) | 0.948 (0.906–0.991) | 1.053 | +2.39 ± 0.80 |

Means over three seeds with 95% intervals. Early, a symbolic token is
worth 0.03 of a natural token mixed in, 0.88 read first and 0.26 at
5.0%. In the middle window every arm is below zero: a symbolic token
is worth less than nothing there ([results.md](results.md) has the
column; with a 0.87% share its interval is wide). The probe split,
whose held-out names make its curve flatter, points the same way with
larger swings (0.79–0.91 for the two mixed arms in the middle window).

### By kind of record

![final answers right by group](figures/groups_final.png)

Final valid answers right, each arm minus the control (bars: mean;
dots: seeds). No group moves beyond the seeds' spread: the control's
three seeds alone span 4.4 points on the digits group (1,044 answers)
and 1.0 on the stories (15,768 answers).

| final model | natural valid bpc | natural valid right | natural probe right | symbolic valid right | bench, natural (of 287) |
|---|---:|---:|---:|---:|---:|
| none | 0.1816 | 84.2% | 80.8% | 0.8% | 144, 144, 145 |
| mixed 0.87% | 0.1820 | 84.0% | 80.7% | 75.0% | 139, 131, 129 |
| first 0.87% | 0.1815 | 84.0% | 80.4% | 1.5% | 142, 140, 149 |
| mixed 5.0% | 0.1839 | 83.6% | 80.5% | 98.9% | 134, 138, 134 |

The bench is the one place where the mixed arms trail clearly: by 11
(0.87%) and 9 (5.0%) of 287 natural questions on average, and in every
seed, mostly `plan` (−4 of 44) and `measure` (−3 of 12). The misses
are ordinary wrong answers (a yes for a no, the wrong person), not
symbolic notation leaking into replies.
The 287 questions come from 122 cases, mostly the same story in four
languages, so a few stories make most of the gap. It agrees in
direction with bpc, but it is weaker evidence than the 24,378 valid
answers, where the arms are 0.2–0.6 points apart.

The overall valid bpc in [training/README.md](../README.md#runs) is
0.218 for the arms without symbolic records and 0.184 for the others.
That is the symbolic records in valid, which those arms never learned,
not the natural text.

### What the symbolic records learn

![symbolic valid answers](figures/symbolic_learned.png)

Mixed in, symbolic answers climb all through training, and fastest
during the decay. Read first, in 100 steps at the warm-up's small
learning rate, they never get above what the control scores without
seeing them.

## 4. Limits

- **One size and one budget.** 8.9M parameters and 175M tokens (about
  10 epochs). The papers above measure transfer with far larger models
  and budgets, and on fresh data rather than repeated epochs. A model
  this size may have no spare capacity to share.
- **The first dose was small and not learned.** It tests 0.87% read
  first in the same schedule, close to Jiang et al.'s dose, not
  pre-pretraining until the tasks are mastered. A first
  phase long enough to learn them (about 30–60 passes, 3–5% of the
  tokens) is the untested arm, about $0.25 for three seeds.
- **Pooled metrics weight stories most.** 65% of natural answers are
  stories. The group table separates them, with wide intervals for
  the small groups.
- **Three seeds.** The intervals use Student's t with two degrees of
  freedom, wide by design. The early effective-data window is the
  sharpest measure; the late one scatters as the curve flattens.

## Reproduce

```
python -m training.cloud up training/cloud-foundations.yml     # the 12 runs, about $1 at vast.ai
python -m training.bench <run>                                  # each final model's bench
python -m training.foundations.analyze                          # figures/ and results.md
python -m unittest training.test_mix                            # the data-mix options
```
