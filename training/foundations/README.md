# Foundations transfer: do symbolic records make the corpus learn faster?

At the corpus's own scale, symbolic records do not make the rest of the
corpus learn faster. Fifteen `qwen3-s` runs (8.9M parameters, 12,300
steps each, three seeds per arm) show it five ways:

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
- **Read first until learned (5.0%), they cost the most.** 58 passes,
  as many symbolic tokens as the 5.0% arm mixes in, take the first 570
  steps and teach the symbolic tasks to 90% right. Natural text then
  starts from a model that learns it a little faster at first (1.115,
  1.027–1.211), but that is worth only 0.15 of what the same tokens of
  natural text would give (break-even 1.762). From step 3,500 on it
  gets less from its natural tokens than the control (effective data
  below 1), and its final models are the worst of all:
  +3.44 ± 2.11 thousandths of a bit, worse than the control in every
  seed. The skill itself is gone within 200 steps of the phase (1.5%
  right).
- **What they do teach is themselves.** Symbolic valid answers reach
  75.0% mixed in and 98.9% at six times, against 0.8% without them.
  Symbolic bench cases rise from 0.7 to 10.0 of 40.

The one hint of transfer sits where #301 says it should, in shared
notation. At 5.0%, the final models predict the kinds written in digits
(numbers, program, grid, estimate, sequence) slightly better in all
three seeds: −1.93 ± 2.15 thousandths of a bit, not significant. Read
first, the same tokens leave the digits group the worst off of all
(+5.10 ± 5.42 thousandths, 3.4 points fewer answers right).

**Recommendation.** Keep the symbolic records as their own skill at
today's small share: at 0.87% they cost the rest of the corpus nothing
measurable, and they teach their own tasks. Do not grow them, and do
not move them first, in the hope of faster learning of text: neither
helps here, and 5% hurts, most of all when it is read first.
Foundations data will earn a larger place only if it shares the
corpus's notation (numbers in words, steps written into the records'
own text, as #301 found), or if the effect appears at a scale this
test does not reach (see the limits). The new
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

Five arms of `qwen3-s` (8.9M parameters, the corpus's BPE), datasets
0.11.0, three seeds each. The arms differ only in which records an
epoch reads (`[data] weights` and `[data] first`, see
[train.py](../train.py)):

| arm | config | symbolic records | share of tokens |
|---|---|---|---:|
| none | [qwen3-s-sym-none](../configs/archive/foundations/s-sym-none.toml) | left out: the control | 0% |
| mixed 0.87% | [qwen3-s-sym-mixed](../configs/archive/foundations/s-sym-mixed.toml) | mixed into every epoch, as released | 0.87% |
| first 0.87% | [qwen3-s-sym-first](../configs/archive/foundations/s-sym-first.toml) | the same records, all read first: 10 passes, about 100 steps, then epochs without them | 0.87% |
| mixed 5.0% | [qwen3-s-sym-x6](../configs/archive/foundations/s-sym-x6.toml) | mixed in, each read six times an epoch | 5.0% |
| first 5.0% | [qwen3-s-sym-first-x6](../configs/archive/foundations/s-sym-first-x6.toml) | as many symbolic tokens as mixed 5.0%, all read first: 58 passes, about 570 steps, until learned | 5.0% |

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
   natural ones (1.009 for the mixed 0.87% arm, 1.053 for the mixed 5.0%
arm; for an arm that reads them first it starts high and falls):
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
[analyze.py](analyze.py); the runs are listed there. The runs cost
$1.14 on vast.ai: RTX 3090s, about 20 minutes a run ($0.91 for the
first four arms, $0.23 for the fifth).

### Natural text, step by step

![natural valid bpc minus the control's](figures/delta_natural.png)

Each panel is an arm minus the control, seed by seed (thin lines) and on
average (thick), in thousandths of a bit per character. The mixed arm
sits just above zero all the way. The first arm starts worse, since its
first 100 steps read no natural text, then closes the gap during the
decay. The mixed 5.0% arm stays about 3 thousandths worse. The first
5.0% arm reads no natural text for 570 steps, so its first points are
off the chart. It comes within 12 thousandths of the control by step
3,000, stays 5–8 above it through the middle of training, and ends 3.4
above it.

![effective natural data](figures/effective_data.png)

The same curves read as effective data: natural tokens the control
needed, over natural tokens the arm read. The dashed line is break-even,
a symbolic token worth one natural token. The first 0.87% arm's early
points rise well above 1: they follow its break-even down to step
1,500, then fall away from it. The first 5.0% arm's break-even starts
above 5 and runs off the top: its early ratios (up to 1.2) are far
below it, and from step 3,500 on they are below 1. Late in the
constant learning rate the control's curve flattens, so 0.001 bpc
there is about 4.5% of the data and the late points scatter.

| arm | effective data, steps 250–2,000 | steps 2,000–9,840 | break-even | final natural bpc − control (×1000) |
|---|---:|---:|---:|---:|
| mixed 0.87% | 1.000 (0.997–1.004) | 0.977 (0.947–1.007) | 1.009 | +0.48 ± 0.95 |
| first 0.87% | 1.104 (1.051–1.160) | 0.980 (0.908–1.059) | 1.118 early, 1.023 later | −0.01 ± 0.24 |
| mixed 5.0% | 1.013 (0.968–1.061) | 0.948 (0.906–0.991) | 1.053 | +2.39 ± 0.80 |
| first 5.0% | 1.115 (1.027–1.211) | 0.932 (0.818–1.063) | 1.762 early, 1.150 later | +3.44 ± 2.11 |

Means over three seeds with 95% intervals. Early, a symbolic token is
worth 0.03 of a natural token mixed in at 0.87%, 0.88 read first at
0.87%, 0.26 mixed in at 5.0% and 0.15 read first at 5.0%. The two
first arms' early gains are flattered: their natural text starts after
part or all of the warm-up, at a higher learning rate than the
control's first steps, so even a symbolic token worth nothing would
show some. In the middle window every arm is below zero: a symbolic
token is worth less than nothing there ([results.md](results.md) has the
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
| first 5.0% | 0.1850 | 83.4% | 80.3% | 0.3% | 139, 121, 122 |

The bench is the one place where the mixed arms trail clearly: by 11
(0.87%) and 9 (5.0%) of 287 natural questions on average, and in every
seed, mostly `plan` (−4 of 44) and `measure` (−3 of 12). Their misses
are ordinary wrong answers (a yes for a no, the wrong person), not
symbolic notation leaking into replies. The first 5.0% arm, which has
forgotten its symbolic records, trails by 17, also in every seed.
The 287 questions come from 122 cases, mostly the same story in four
languages, so a few stories make most of the gap. It agrees in
direction with bpc, but it is weaker evidence than the 24,378 valid
answers, where the arms are 0.2–0.8 points apart.

The overall valid bpc in [training/README.md](../README.md#runs) is
0.218–0.223 for the control and the two first arms, and 0.184–0.185
for the mixed ones. That is the symbolic records in valid, which the
former never learned or have forgotten, not the natural text.

### What the symbolic records learn

![symbolic valid answers](figures/symbolic_learned.png)

Mixed in, symbolic answers climb all through training, and fastest
during the decay. Read first, in 100 steps at the warm-up's small
learning rate, they never get above what the control scores without
seeing them. Read first for 58 passes, they reach 90% right by step
500 (68% at step 250), as the mixed 5.0% arm does only after about
10,000 steps, and are gone at the next evaluation: 1.5% at step 750,
after about 180 steps of natural text. A local pilot that evaluated
every 100 steps (60 passes) saw 89% at step 500 and 0.5% at step 600,
14 steps into natural text.

## 4. Limits

- **One size and one budget.** 8.9M parameters and 175M tokens (about
  10 epochs). The papers above measure transfer with far larger models
  and budgets, and on fresh data rather than repeated epochs. A model
  this size may have no spare capacity to share.
- **One schedule for the first phase.** The first phases share the
  run's schedule: the warm-up, then the full learning rate, with no
  new warm-up or optimizer reset when natural text starts, and the
  natural text is not mixed with any symbolic records afterwards.
  A separate pre-pretraining run followed by a fresh schedule, or a
  phase that keeps a little symbolic data in the mix afterwards, could
  forget less of what it learned; this test does not tell.
- **Pooled metrics weight stories most.** 65% of natural answers are
  stories. The group table separates them, with wide intervals for
  the small groups.
- **Three seeds.** The intervals use Student's t with two degrees of
  freedom, wide by design. The early effective-data window is the
  sharpest measure; the late one scatters as the curve flattens.

## Reproduce

```
python -m training.cloud up training/cloud-foundations.yml     # the first 12 runs, about $1 at vast.ai
python -m training.cloud up training/cloud-foundations-first-x6.yml   # the fifth arm, about $0.25
python -m training.bench <run>                                  # each final model's bench
python -m training.foundations.analyze                          # figures/ and results.md
python -m unittest training.test_mix                            # the data-mix options
```
