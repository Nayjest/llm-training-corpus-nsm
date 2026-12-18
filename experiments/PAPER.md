# Data, interface and thinking: what lets a small transformer learn composite symbolic skills

*Draft. Every section reports finished experiments: §4.1–4.6 the
multiplication studies and transfer to text, §4.7 the catalogue (C1
with both trace rounds, C2, C3 and C3b). Every number comes from the
linked reports and the result JSONs that their `analyze.py` reads.
Plan and rules: [README](README.md).*

## Abstract

A pilot trained a 0.8M-parameter transformer on 81 symbolic skills,
from copying to multiplication, and found that prerequisite skills
barely help dependent ones. We show that the null result came from the
setup. With a fixed pool of 192 records, 3×3 multiplication stays at
1–2% after 6,000 steps. With fresh records and a written trace, the
same model learns it in 583 ± 144 steps. Prerequisites do transfer,
and the interface between skills decides how much. Drills mastered in
the target's notation make the direct answer 1.65× faster to learn,
drill steps included. Training with a trace whose lines are
prerequisite records, then removing those lines stage by stage, is
2.2× faster and reaches 90% in every seed. Model size is not the lever
at this scale. From 0.22M to 3.2M parameters, no model learns the
direct 4×4 product from scratch (best 7%), internalisation brings one
run of 18 through, and every model learns 5×5 when it writes the
steps. Thinking can leave out what a model does in one pass: the
running sums alone, a third shorter than the full trace, are learned
as fast. A model can also learn when to think. With learned or rotary
positions it learns one trace per shape. With no position embedding,
digit-place positions and 22 shapes, it writes every unseen shape
right and carries the trace to a longer first number, but never writes
more lines than it was shown. At 8.9M parameters, symbolic records
mixed into a natural corpus do not make its text learn faster. We turn
these results into a recipe for foundations training and apply it to
the pilot's 81 skills. Trained alone with one fixed prompt, 67 of them
reach 90% (the median in 500 steps), against 26 the pilot called
learnable. Thirteen of the other fourteen must compute through several
serial steps without writing them, and one cannot be learned because
its prompt does not decide its answer. Mastering a skill's
prerequisites first unlocks only one of those fourteen, and where
drills speed a target up, scrambled drills of the same shape do much of
it: prerequisites help when they are lines of the target's trace, not
when they are trained beside it. Written steps whose every line is a
step the model learns alone teach ten of the thirteen; with a prompt
that decides the answer and wider generators where the pilot's are
tiny, 80 of the 81 skills are learned. A trace teaches only if its
lines recur in training. One model trained on all of them passes the
most, 50 of 81, with a uniform mix; curricula that take data off
mastered skills master more of them sooner but forget a third by the
end, and keeping more for mastered skills trades that speed back for
retention without passing the uniform mix. What one model learns is
set by the data each skill gets, not by the order of skills.

## 1. Introduction

Small models trained from scratch are a cheap place to study how
skills compose. If a model that knows the times table and column
addition learns long multiplication sooner, a curriculum of small
skills could make larger ones cheaper to teach. Such a base of
symbolic skills could also become part of a training corpus.

A first pilot tested this on 81 skills in five levels (copying and
counting, small arithmetic, bases and division, composition,
iteration). Its conclusions were negative: dropping a prerequisite
barely slows a dependent skill, staged training is no better than
shuffled, and large multiplication cannot be learned directly or with
a scratchpad.

This paper asks the question again in a harness that can see the
effect. It makes five contributions:

1. **A diagnosis.** Ten design problems explain the pilot's null
   result. A ladder that changes one factor at a time prices each of
   them on one task. Data per skill alone explains the result (§4.1).
2. **The interface hypothesis, tested.** Separate drills, a trace made
   of prerequisite records, and stepwise internalisation are compared
   in steps to mastery, with every phase's steps counted (§4.2–4.3).
3. **A boundary map.** What a model computes in one pass is measured
   against model size, operand length and route. A trace moves the
   boundary and size does not (§4.4).
4. **Thinking as a corpus format.** How much of a trace must be
   written, whether a model can learn when to think, and how far a
   trace carries to unseen shapes (§4.5).
5. **The recipe on a whole catalogue.** The pilot's 81 skills, each
   alone, as transfer edges, and in one model under four schedules
   (§4.7).

Section 4.6 tests transfer to natural text at corpus scale.

## 2. Related work

**Scratchpads and chain of thought.** Writing intermediate steps makes
multi-step computation learnable (Nye et al. 2021), and prompting
large models with worked steps improves arithmetic and symbolic
reasoning (Wei et al. 2022). For small models trained from scratch on
arithmetic, step-by-step data changes sample efficiency sharply (Lee
et al. 2023). Theory agrees on why: intermediate steps raise what a
fixed-depth transformer can compute (Merrill & Sabharwal 2023), and
targets of high globality are not learned efficiently unless a
scratchpad breaks the globality at each step (Abbe et al. 2024).
Direct-answer models match subgraphs of computations they have seen
instead of composing (Dziri et al. 2023), and arithmetic sub-skills
are often acquired out of order, which a scratchpad alone does not fix
(Zhao et al. 2026). Our trace is a scratchpad of this educated kind,
with one constraint added: each of its lines is a record of a
prerequisite skill in the same notation. That turns the question of
transfer into a question about the text.

**Implicit chain of thought and internalisation.** A model can be
taught to answer without writing its steps by distilling a teacher
that writes them (Deng et al. 2023), by removing the written steps a
few at a time while training (Deng et al. 2024), or by reasoning in
continuous hidden states (Hao et al. 2024). Stepwise internalisation
lets GPT-2 Small reach 99% on 9×9 multiplication, where standard
training fails beyond 4×4 (Deng et al. 2024). Reverse-engineering such
a model shows that multiplication needs long-range dependencies that
plain training does not find, and that an auxiliary loss on the running
sum fixes a small model (Bai et al. 2025). We use internalisation as a
measuring tool: the stage that stalls marks what a model computes in
one pass, and we compare it as a route against drills and against
training from scratch.

**Positions and length generalisation.** Position encoding and format
dominate arithmetic results (Shen et al. 2023). Relative positions
suffice for addition, and multiplication needs a few long examples
(Jelassi et al. 2023). Length generalisation can be reached with the
right format and position encoding, but it varies across seeds (Zhou
et al. 2024). Giving each digit an embedding of its place in its
number (Abacus embeddings, McLeish et al. 2024) or a position shared
by digits of equal significance (position coupling, Cho et al. 2024)
lets addition generalise far beyond the trained length. Causal
transformers learn positions without any position embedding (Haviv et
al. 2022), and such models generalise to longer inputs better than
rotary (Su et al. 2021) or ALiBi ones (Kazemnejad et al. 2023). We test
learned, rotary and no positions, with and without digit places, on a
multi-line trace: the question is not a longer operand of one
operation but a procedure carried to shapes and lengths not trained.

**Curricula, data mixing and learning progress.** A curriculum is
provably faster on hard parity targets (Abbe et al. 2023). Choosing
the next task by learning progress, the rate at which a task's score
rises, can halve training time (Graves et al. 2017) and matches
hand-made curricula on decimal addition (Matiisen et al. 2017).
Skills have a measurable prerequisite order, and sampling by that
graph beats random sampling (Skill-it, Chen et al. 2023). Domain
weights tuned on a small proxy model speed up pretraining of a large
one (DoReMi, Xie et al. 2023). Repeating a small set of examples can
beat single-use data on algorithmic tasks at a fixed budget (Charton &
Kempe 2024), so the pool size per skill is a quantity to measure.
Skills are often learned in a sudden jump after hidden progress (Barak
et al. 2022), so a score at one early step says little. C3 (§4.7)
compares uniform mixing, mastery gates, the prerequisite graph and
learning progress on one model and 81 skills.

**Formal and procedural pre-pretraining; transfer as effective data.**
Training on hierarchical formal languages before natural language
reaches the same loss with a third fewer tokens (Hu et al. 2025).
Front-loading as little as 0.1% procedural data reaches the same loss
with 55–86% of the natural, code or math data (Jiang et al. 2026). Both
measure transfer as the data saved, the effective data transferred of
Hernandez et al. (2021): the data a model trained from scratch needs
to reach the same loss. §4.6 uses that measure directly; §4.2–4.3 use
its counterpart for a skill learned to a threshold, steps to 90% with
every phase counted.

## 3. Setup

The code is [`skill_unlock/`](skill_unlock/) for §4.1–4.5,
[`training/foundations/`](../training/foundations/README.md) for §4.6
and [`catalogue/`](catalogue/) for §4.7, with the model, optimiser and
phases of [`skill_unlock/run.py`](skill_unlock/run.py) shared by
§4.1–4.5 and §4.7. Everything below is what that code does.

### 3.1 Notation and tasks

Numbers are written least-significant digit first and zero-padded to a
fixed width, so a digit's place is its position. A record is a prompt
and an output; the loss is on the output only. 3×3 multiplication of
137 by 582, reversed:

```
fact    6*7=24                                            one-digit facts, all 100 trained
mul1    731*2=4720                                        n digits × one digit
add     472000+069010=432110                              (n+m)-digit addition
direct  731*285=#437970                                   the answer only
trace   731*285=731*2=4720;731*8=6901;731*5=5860;472000+069010=432110;432110+005860=437970;#437970
```

An n×m trace has m calls `A*d=P`, one per digit of the second number,
then m − 1 running sums `S+P=S'`. Every line is a `mul1` or `add`
record in the same notation, and
[`test_tasks.py`](skill_unlock/test_tasks.py) parses generated traces
to confirm it. Two glue drills exist for one control: `copy` (a number
written again) and `pick` (the j-th digit of a number). The
vocabulary is the 16 symbols `0123456789+*=#;@` plus padding,
beginning and end tokens; the ladder and the catalogue use bytes
instead.

### 3.2 Models and training

Decoder-only GPTs with pre-norm blocks: causal self-attention without
biases, an MLP four times as wide with GELU, a final LayerNorm and an
output layer not tied to the input embedding. Weights start from
N(0, 0.02). Heads have 32 dimensions.

| model | layers | width | heads | parameters |
|---|---:|---:|---:|---:|
| L4d64 | 4 | 64 | 2 | 0.22M |
| L2d128 | 2 | 128 | 4 | 0.43M |
| **L4d128** | 4 | 128 | 4 | **0.83M** (the pilot's size; the reference) |
| L8d128 | 8 | 128 | 4 | 1.62M |
| L16d128 | 16 | 128 | 4 | 3.20M |
| L4d256 | 4 | 256 | 8 | 3.23M |

Positions are learned absolute embeddings unless stated. Three other
schemes appear: rotary (Su et al. 2021); none, where only the causal
mask tells positions apart; and digit places, a learned embedding of
each digit's place in its number (1 for the least significant, 0 for
any other token), added to rotary or to no positions. Digit places are
shifted by a random 0–16 per record in training, so that places longer
numbers need are trained too (as in McLeish et al. 2024).

AdamW with learning rate 1e-3, betas 0.9 and 0.98, weight decay 0.1 on
matrices and embeddings and none on biases and norms. The rate rises
linearly over 200 steps and then stays constant. Gradients are clipped
to norm 1. Batches are 256 records (64 in one ladder rung), in
bfloat16 autocast on GPU. Each batch element draws its task from the
phase's mixture. One optimiser and one schedule serve the whole run:
phases do not restart the warm-up and nothing anneals.

### 3.3 Data and split

Training draws fresh records from the generators at every step, except
in the ladder's pool rungs, which draw from a fixed pool of unique
records. A combination is test-only when the crc32 hash of its key is
0 modulo 16, one combination in 16. For commutative operations the key
is sorted (`min*max`, `min+max`), so that a test pair's mirror is
test-only too. The sorted key came in with the mirror check of §4.4:
the 3×3 arms, the long runs, the ladder and the first boundary map
used the unsorted key; the mirror rerun, the thinking experiments and
the catalogue use the sorted one. Facts are trained in full and tested
on recall. Each task's test set is 512 records drawn once by a fixed
generator seed, the same records for every seed and arm.

### 3.4 Routes

A route is a list of phases. A phase trains a mixture until every gate
task passes its threshold on held-out records, checked every 250 steps
of the phase, or until its step cap. Prerequisite gates are 95%,
target gates 90%. A drill phase is capped at 4,000 steps.

| route | phases |
|---|---|
| `direct` | the direct answer, from scratch |
| `mix_direct` | the direct answer and the three drills, a quarter each, from the first step |
| `drills_direct` | drills (`fact`, `mul1`, `add`) to 95%, then 80% direct answer and 20% drills |
| `trace` | the trace, from scratch |
| `drills_trace` | drills to 95%, then 80% trace and 20% drills |
| `scrambled_trace` | the drills with every answer digit passed through a fixed permutation, for exactly as many steps as the same seed's `drills_trace` drill phase; then the trace |
| `glue_trace` | `copy` and `pick` to 95%, then the trace |
| `internalize` | 80% trace and 20% drills to 90%; then stage k = 1 … 2m − 1 removes the first k trace lines, trained as 90% stage k and 10% stage k − 1 until stage k passes 90% or a stage cap (1,500 or 2,000 steps); the last stage is the direct answer and takes the rest of the budget |
| `internalize+drills` | drills to 95% first, then as `internalize` (3×3 at 8,000 steps only) |

For 3×3, stages 1–3 remove the calls one by one; after stage 3 the
output is the running sums alone, stage 4 removes the first sum, and
stage 5 is the direct answer.

### 3.5 Measures

The primary measure is steps to 90% exact match of the whole output on
the 512 held-out records, counted over every phase of the run (the
compute view) and, where a route has prerequisite phases, over the
target phase alone (the transfer view). Accuracy is measured every 250
steps, so steps come on a 250-step grid. Tables give how many seeds
reach 90%, and the best accuracy where they do not; "±" is the
standard deviation over the seeds that reached it.

Accuracy is teacher-forced: a record is right when, at every output
position, the most likely token given the true prefix is the true
token, up to and including the end token. For exact match this equals
greedy decoding. If every argmax given a true prefix is the true
token, greedy decoding writes the true output token by token, and if
greedy decoding writes the true output, each of its choices was an
argmax given a true prefix. Only floating-point ties could make the two
differ.

The thinking experiments E2–E4 train for a fixed budget and then
decode 512 held-out records per shape greedily, to the end token or
the context limit. E2 counts the answer after `#`; E3 and E4 count the
whole output, and also classify the first line where an output leaves
the target trace: a call, a sum, too few or too many lines, or the
answer.

### 3.6 Experiments

| experiment | § | models | budget in steps | seeds | runs | results |
|---|---|---|---|---:|---:|---|
| 3×3 arms | 4.2–4.3 | L4d128 | 8,000; stage cap 1,500 | 3 | 27 | `mul3x3` |
| direct answer, long | 4.2 | L4d128 | 20,000; stage cap 2,000 | 3 | 9 | `mul3x3_long` |
| ladder | 4.1 | L4d128, bytes | 6,000 | 2 | 22 | `ladder` |
| boundary map | 4.4 | all six | 40,000; stage cap 2,000 | 3 | 228 | `boundary` |
| mirror check | 4.4 | all six, 2×2 and 3×3 | 40,000 | 3 | 114 | `boundary_mirror` |
| E1, how much to write | 4.5 | all six | 20,000 | 3 | 108 | `thinking` |
| E2, when to think | 4.5 | L4d64, L4d128, L8d128 | 20,000 fixed | 3 | 27 | `thinking` |
| E3, longer numbers | 4.5 | L4d128, L8d128 | 20,000 fixed | 3 | 30 | `thinking` |
| E4, many shapes | 4.5 | L8d128 | 20,000 fixed | 3 | 27 | `thinking_shapes` |
| transfer to text | 4.6 | `qwen3-s`, 8.9M | 12,300 | 3 | 15 | [`training/foundations`](../training/foundations/results.md) |
| C1 | 4.7 | L4d128, rotary, bytes | 10,000 | 3 | 729 | `catalogue/results/c1` |
| C1, `surface_fixed` | 4.7 | the same | 10,000 | 1 | 3 | `catalogue/results/c1fix` |
| C1, `trace` | 4.7 | the same | 10,000 | 3 | 39 | `catalogue/results/c1trace` |
| C1, second round and `wide` | 4.7 | the same | 10,000 | 3 | 30 | `c1trace2`, `c1wide`, `c1wide2` |
| C2 | 4.7 | the same | 10,000 | 3 | 456 | `catalogue/results/c2` |
| C3 | 4.7 | L4d128, L4d256, rotary, bytes | 40,000 | 3 | 24 | `catalogue/results/c3` |
| C3b | 4.7 | L4d128, rotary, bytes | 40,000 | 3 | 12 | `catalogue/results/c3b` |

Results of §4.1–4.5 are in `skill_unlock/results/<tag>/`, one JSON per
run with its configuration, curve and phases. E2–E4 evaluate every
1,000 steps on 256 records during training; their tables come from
the greedy decoding at the end.

### 3.7 Compute

The 3×3 arms, the long runs and the ladder ran on a laptop RTX A2000,
20–45 s for a trace run. The grids ran on vast.ai RTX 3090s, four runs
per GPU, launched with [`training/cloud`](../training/cloud/README.md):
the boundary map took 46 GPU-hours on six machines for $2.65, the
mirror check $0.65, E1–E3 $2.14 and E4 $1.51. The transfer-to-text runs
cost $1.14. C1 cost $2.65, after a first launch that spent $1.93 before
the credit ran out; C2 cost $1.71, the trace arm $0.35, its second
round $0.46, C3 $2.21 and C3b $0.64. In all, about $18.00.

## 4. Results

### 4.1 Why the pilot saw nothing

The pilot trained each skill on a fixed pool of 160–192 records and
compared arms after about 900 steps shared by 56–81 skills, at the
floor of every learning curve. Its prerequisite graph followed a
school curriculum: `mul_large_scratch` listed `mul_as_add` (a product
written as repeated addition), which its computation never uses. Its
targets gave no place for a drill's result to appear. Times-table
facts were held out and tested like an algorithm. Answers were written
most-significant digit first, inside headers in four languages. The
full list of ten problems is in
[skill_unlock §2](skill_unlock/README.md#2-why-the-earlier-pilot-could-not-show-composition).

The ladder changes one factor of the working recipe at a time (L4d128,
2 seeds, 6,000 steps, byte vocabulary):

![The diagnosis ladder](skill_unlock/img/ladder.svg)

| change from the reference | steps to 90% | cost |
|---|---:|---:|
| none (fine trace, least-significant first, fresh records, bare prompt) | 625 ± 177 | 1× |
| fixed pool of 2,048 unique records | 500 | ≈1× |
| fixed pool of 1,024 | 625 ± 177 | 1× |
| fixed pool of 512 | plateau at 0.84–0.88 | ∞ |
| fixed pool of 192 (the pilot's size) | best 1–2% | ∞ |
| most-significant digit first | 1,250 | 2× |
| coarse scratchpad (one digit of *a* times all of *b*, one sum at the end) | 750 | 1.2× |
| coarse and most-significant first (the pilot's format) | 1,875 ± 177 | 3× |
| header and clause in 4 languages | 1,250 | 2× |
| the same, with rotary positions | 750 | 1.2× |
| all of the pilot's choices together (pool 192, coarse, most-significant first, headers, batch 64) | best 0% | ∞ |

Data per skill alone explains the null result: with 192 examples of an
algorithm the model memorises and never generalises, whatever the
format. 1,024 unique records generalise as well as an endless stream;
the smallest pool that generalises is a per-skill quantity, cheap to
measure. Format choices cost 1.2–3× each and multiply. Header noise
costs mostly through absolute positions: rotary ones take back most of
it.

### 4.2 Three routes to the direct answer

3×3 products, 20,000 steps, 3 seeds:

![Direct answer, three routes](skill_unlock/img/direct_long.svg)

| route | steps to 90% | seeds reaching 90% | best accuracy per seed |
|---|---:|---:|---|
| from scratch | 18,375 ± 1,591 | 2 / 3 | 0.91, 0.92, 0.64 |
| drills mastered first | 11,125 ± 177 | 2 / 3 | 0.93, 0.91, 0.76 |
| trace, then internalisation | **8,417 ± 2,428** | **3 / 3** | 0.93, 0.90, 0.90 |

Composition without an explicit interface exists: drills in the same
notation make the direct answer 1.65× faster, drill steps included. An
explicit interface plus internalisation is 2.2× faster and the only
route where every seed succeeds. At an 8,000-step budget, mixing
drills and target from the first step gives best accuracies of 0.05,
0.84 and 0.08: a seed lottery, not a schedule. The direct answer is
learned in a jump over 1,000–3,000 steps after a long flat stretch, so
a comparison at one early checkpoint says nothing.

### 4.3 The trace teaches its own prerequisites

3×3 products, 8,000 steps, 3 seeds:

![Trace routes](skill_unlock/img/trace_curves.svg)

| route | steps to 90% | of which prerequisite | target phase |
|---|---:|---:|---:|
| trace from scratch | 583 ± 144 | 0 | 583 ± 144 |
| drills, then trace | 2,167 ± 520 | 1,583 ± 382 | 583 ± 144 |
| copy and pick-a-digit, then trace | 1,000 ± 250 | 250 | 750 ± 250 |
| scrambled drills (matched steps), then trace | 2,500 | 1,583 ± 382 | 917 ± 382 |

Every 3×3 trace holds three `mul1` and two `add` records, so the target
trains its prerequisites as it goes. Mastering them first saves no
target steps. Drills with wrong answers in the same text shape cost
steps, so familiarity with the format explains none of the transfer.
This is also why the pilot saw dependents barely suffer when a
prerequisite was dropped.

### 4.4 The one-pass boundary does not move with size

Stages of internalisation show what a model computes in one pass.
Steps each stage needed for L4d128 on 3×3, in the six `internalize`
runs: three at an 8,000-step budget with a 1,500-step stage cap, three
at 20,000 with 2,000 (§4.2):

| stage | what the model must now do without writing it | steps |
|---|---|---|
| the trace | nothing | 500–1,000 |
| calls removed, one per stage | `A × d` for one more digit `d` | 250–1,000 each |
| the first sum removed | two partial products added in one pass | 1,500–1,750 at a 2,000-step cap; 0.81–0.87 at a 1,500-step cap |
| the direct answer | all of it | 2,500–6,000 |

n digits × one digit is comfortably one-pass, one extra sum is at the
edge, and the whole 3×3 product takes most of the compute.

Six models from 0.22M to 3.2M parameters, n×n products for n = 2…5,
40,000 steps, 3 seeds. Runs reaching 90%, all models pooled (18 per
cell; the per-model table is in
[`results/summary.md`](skill_unlock/results/summary.md)):

![The boundary map](skill_unlock/img/boundary_grid.svg)

| product | direct answer | trace, then internalised | with its trace |
|---|---|---|---|
| 2×2 | 18 of 18 | 18 of 18 | 18 of 18 |
| 3×3 | 10 of 18 | 16 of 18 | 18 of 18 |
| 4×4 | 0 of 18 (best 7%) | 1 of 18 (others ≤ 42%) | 18 of 18 |
| 5×5 | 0 of 18 (best 0%) | 0 of 18 (best 2%) | 18 of 18 |

With its trace, every model learns every size, in a median of
250–1,500 steps (every run within 1,750); the 0.22M model writes 5×5
products in 1,500. This holds token for token as well: a 5×5 trace
record is about ten times as long as a direct one, so L4d128's 750
trace steps cost the tokens of about 7,500 direct steps, and the
direct route has not started in 40,000. Without a trace, the boundary
sits between 3×3 and 4×4 for all six models: 15× the parameters, 8×
the layers or twice the width leave direct 4×4 at 1–7%. The larger
models are not even faster on direct 3×3 (L4d256 a median of 21,250
steps, L8d128 25,750–27,500 in 2 of 3 seeds, against 13,250 for
L4d128).

Internalisation moves the boundary about one operand digit. At 3×3 it
reaches 90% in 16 runs of 18 against 10, and it is the only way the
smallest model gets through (3 of 3 seeds against 0 of 3, best 78%).
At 4×4 one L8d128 seed reaches 91% at 19,250 steps; the mean best over
the 18 runs is 16.5% against 2.8% direct. At 5×5 no run passes 2%. A
hint at 3 seeds: at equal parameters the wide model wins the direct
3×3 answer (L4d256 3 of 3, L16d128 1 of 3) and the deep ones
internalise 4×4 further (L16d128 best 42%, L4d256 best 12%). Each
removed line is one more serial step inside a forward pass, and serial
steps need layers.

![Steps to 90% by route, L4d128](skill_unlock/img/boundary_routes.svg)

**A leak, closed.** The first split held out `a*b` but not `b*a`. Of
the 10,000 2×2 operand pairs (each operand 0–99, zero-padded, as the
generator draws them), 608 were test pairs, and for 577 of them (95%)
the mirror was a training pair.
Above 2×2 a model cannot store its training pairs (a 3×3 table is
about 19 Mbit, ten times what 0.83M parameters hold), but a 2×2 answer
could come from the mirror. The 2×2 and 3×3 cells ran again with both
held out (114 runs):

| product | route | test pair held out | its mirror held out too |
|---|---|---|---|
| 2×2 | direct answer | 18 of 18 | 17 of 18 |
| 3×3 | direct answer | 10 of 18 | 6 of 18 |
| 3×3 | trace, then internalised | 16 of 18 | 17 of 18 |
| 3×3 | with its trace | 18 of 18 | 18 of 18 |

The other 2×2 cells stay at 18 of 18. The leak flattered the direct
route only, and the gap between the routes widens. The rest of this
section quotes the first run.

### 4.5 Thinking: how much, when, how far

**How much must be written (E1).** Each n×n product learned from
scratch with part of its trace: the calls only (all partial products
then summed in one pass), or the running sums only (each partial
product worked out in one pass and first written as an operand of a
sum; this is internalisation stage m). 6 models, 3 seeds, 20,000
steps; the answer-only and every-step columns are the boundary map's
runs at 40,000 steps (3×3 from the mirror rerun):

![How much of the trace must be written](skill_unlock/img/thinking_detail.svg)

| product | answer only | the calls only | the sums only | every step |
|---|---|---|---|---|
| 3×3 | 6 of 18 | 18 of 18 | 18 of 18 | 18 of 18 |
| 4×4 | 0 of 18 | 14 of 18 | 18 of 18 | 18 of 18 |
| 5×5 | 0 of 18 | 0 of 18 (best 2%) | 18 of 18 | 18 of 18 |
| output, 5×5 | 11 characters | 86 | 143 | 218 |

The running sums alone are learned as fast as the whole trace, in a
median of 500–1,500 steps for every model and size (every run within
2,000), with 34–40% less output. Every model multiplies a 5-digit
number by a digit in one pass; what it cannot do in one pass is add
many numbers. Thinking can skip what the boundary map shows a model
does in one pass.

**When to think (E2).** One model trains on 13 shapes n×m (n, m =
2…5), with 2×4, 4×3 and 5×2 held out. `always` thinks on every shape,
`never` on none, and `adaptive` only past 3×3 (n·m > 9). Ranges over
L4d64, L4d128 and L8d128, 3 seeds each, the answer after `#` right:

![When to think](skill_unlock/img/thinking_choice.svg)

| policy | right, small shapes | right, large shapes | right, held-out shapes | thinks: small / large | characters per answer |
|---|---|---|---|---|---|
| always | 100% | 96–99% | 0% | 100% / 100% | 117–123 |
| never | 35–51% | 1–2% | 1–19% | 0% / 0% | 8 |
| adaptive | 36–90% | 97–99% | 0–1% | 0–6% / 100% | 98–102 |

Models follow the rule: they think on every large problem and on at
most 6% of small ones. It does not pay at these sizes: the small
shapes' direct answers are learned worse than their short traces.

**How far it carries (E3).** Trained on 3×4, 4×2 and 4×4, the `always`
model of E2 gets 0% on 4×3. Its first line goes wrong: four calls, as
for 4×4, or an operand copied at the wrong length. Trained on n, m =
2…4 and tested on 5×5, 6×6, 3×6 and 6×3, every one of five position
schemes (learned absolute, rotary, none, and rotary or none with digit
places) gets 0% for L4d128 and L8d128, except 6% (best seed 17%) on
6×3 for L8d128 with no positions and digit places. In 89–100% of
failures the first wrong line is a call, where the longer operand is
copied.

**Many shapes, positions from the numbers (E4).** One L8d128 trains on
22 shapes (n, m = 1…5, with 4×3, 2×5 and 5×3 held out) with three
traces (every step; the same without operand copies, `*6=8541` for
`342*6=8541`; the sums only) and three position schemes, 3 seeds,
20,000 steps. Whole outputs right, mean of 3 seeds (all nine cells in
[`results/summary.md`](skill_unlock/results/summary.md)):

![Thinking on many shapes](skill_unlock/img/thinking_shapes.svg)

| trace | positions | held out 4×3, 2×5, 5×3 | 6×3 | 6×6, 7×7, 3×6 |
|---|---|---|---:|---:|
| every step | rotary | 12%, 0%, 0% | 0% | 0% |
| every step | rotary + digit places | 3%, 0%, 0% | 0% | 0% |
| every step | no positions + digit places | **100%, 100%, 100%** | **98%** | 0% |
| no operand copies | no positions + digit places | 99%, 100%, 90% | 58% | 0% |
| the sums only | no positions + digit places | 96%, 100%, 50% | 16% | 0% |
| the sums only | rotary | 69%, 43%, 60% | 31% | 0% |

With no position embedding and each digit's place in its number, the
trace becomes a procedure: right on every unseen shape in every seed,
and 96–100% on a first number one digit longer than trained. With the
same full trace, rotary positions give 0–36% on the unseen shapes, so
many shapes alone are not enough. Removing operand copies, the change E3
suggested, does not help. No setting writes more lines than it was
shown: shapes that need a sixth call stay at 0%, and in every seed's
example of 3×6 the model writes five calls and goes on to the sums. A
corpus can teach thinking as a procedure across lengths, but must show
every number of steps it means to teach.

### 4.6 Transfer to natural text

The corpus this work feeds has 27 kinds of symbolic records at 0.87%
of its tokens. Fifteen runs of `qwen3-s` (8.9M parameters, the
corpus's BPE, 12,300 steps of 32 sequences of 512 tokens, 3 seeds per
arm, paired by seed) measure effective natural data: the natural
tokens the control needed to reach an arm's natural validation loss,
over the natural tokens the arm read. Break-even is the ratio a
symbolic token worth one natural token would give.

![Effective natural data](../training/foundations/figures/effective_data.svg)

| arm | effective natural data | final natural text, bits per character |
|---|---|---|
| mixed in at 0.87% | 1.000 early, 0.977 later (break-even 1.009) | equal to the control |
| read first (10 passes, about 100 steps) | 1.104 up to step 2,000 (break-even 1.118) | equal to the control |
| mixed in at 5.0% | 1.013 early, 0.948 later (break-even 1.053) | +2.39 ± 0.80 thousandths worse |
| read first until learned (5.0%, about 570 steps) | 1.115 early (break-even 1.762), below 1 from step 3,500 | +3.44 ± 2.11 thousandths worse, every seed |

The symbolic records teach themselves (symbolic answers 75.0% right
mixed in, 98.9% at 5%, against 0.8% without) and nothing else. The one
hint of transfer is in shared notation: at 5% the records written in
digits are predicted slightly better in all three seeds, not
significantly (−1.93 ± 2.15 thousandths of a bit).

### 4.7 The catalogue: 81 skills under the recipe

The pilot's 81 skills run from copying in eleven layouts, positions
and counts through small arithmetic, comparison, brackets, bases,
division, powers, primes, sorting and progressions to column
arithmetic, rings, factorials and Collatz (27 on level L0, 19 on L1,
20 on L2, 11 on L3, 4 on L4). Its screen trained each alone on 192
records for at most 405 steps and called 26 learnable, 18 partial and
37 not learnable. [`catalogue/`](catalogue/README.md) trains them under
the recipe of §5.

**Design.** The pilot's generators and texts are copied unchanged; its
validator recomputes every answer from the record's own text. A
problem is test-only when the crc32 of its canonical key is 0 modulo
16; the key sorts the operands of sums, products, comparisons and gcd.
A skill with at most 150 distinct problems in 3,000 draws is a fact
table (14 skills), trained in full and tested on recall. Six skills
write the pilot's trace. The model is L4d128 with rotary positions and
a byte vocabulary (0.86M parameters, a context of 1,024 tokens),
trained as in §3.2.

- **C1, a learnability map** ([`run.py`](catalogue/run.py)). Each skill
  alone, in three arms: `canonical` (the first English frame and
  clause, no header: one fixed prompt per skill), `lsb` (the same with
  every number least-significant digit first) and `surface` (the
  pilot's own: a random language of four, header of six and clause).
  Up to 10,000 steps, then 1,000 more after the 90% gate; 512 held-out
  records every 250 steps, and at the end 256 longer problems (the
  pilot's extrapolate scale) and the majority-answer baseline. 81 × 3
  arms × 3 seeds = 729 runs. A skill counts as learned in an arm when
  at least 2 of 3 seeds reach 90%. Two arms outside the grid follow
  up: `surface_fixed` is the surface with one change, a record whose
  answer thinks inside `<think>` says so in its system line; `trace`
  is the canonical prompt with written steps from
  [`traces.py`](catalogue/traces.py) as the output, for twelve of the
  multi-step skills C1 does not teach (all but `oct_enc`) and
  `binary_dec`. Each line of such a trace is a step the model learns
  alone: a one-digit product, a sum, a long-division step with a
  two-digit dividend, a halving, a subtraction of the ring's size.
  Long division, for example: `248//8` gives
  `24//8=3 r0 ; 8//8=1 r0 ; 248//8=31`. A check recomputes every line.
  A second round adds `oct_enc` and `hex_enc` by repeated division,
  and `continue_count` with a prompt that says how many numbers to
  write; `wide` is the trace arm on wider generators for `div_steps`
  and the two progressions.
- **C2, transfer edges** ([`transfer.py`](catalogue/transfer.py)). For
  every target with prerequisites in the pilot's graph (76 skills, 118
  edges): `prereq` mixes the prerequisites until each passes 95% (cap
  5,000 steps), then trains the target with 20% replay; `scrambled`
  trains the prerequisites with every answer digit passed through a
  fixed permutation (yes and no swapped) for exactly as many steps,
  then the target with 20% replay of the scrambled records. From
  scratch is C1's `canonical` arm. 10,000 steps in all, 3 seeds, 456
  runs. Steps to 90% are medians over seeds, a seed that never gets
  there counted at the budget, over all phases and over the target
  phase. A prerequisite *helps* when the target phase takes at most
  0.8 of the steps from scratch and fewer than after the scrambled
  control, and *hurts* at 1.25 of them or more. A target is learned
  *only with* its prerequisites when it is learned after them but not
  alone.
- **C3, one model for all skills** ([`mix.py`](catalogue/mix.py)). All
  81 skills in the canonical form, 40,000 steps, L4d128 and L4d256, 3
  seeds, four schedules: `uniform` (equal shares throughout); `gated`
  (unmastered skills share 80% of each batch, mastered ones 20% as
  replay); `graph` (as gated, but a skill enters only when its
  prerequisites have passed, or 3,000 steps after they all entered);
  `progress` (as gated, unmastered skills drawn in proportion to how
  much their accuracy rose over the last 2,000 steps, with a 5% floor,
  after Graves et al. 2017 and Chen et al. 2023). A gate is 90% on 256
  held-out records every 1,000 steps; at the end, 512 held-out and 256
  longer records per skill. The measures are the skills that pass at
  the end, the skills mastered at some check but failing at the end,
  and the steps until 20, 40 and 60 skills have been mastered. 24
  runs.

**C1: 67 of the 81 skills are learned alone in one pass.** With one
English prompt, at least 2 of 3 seeds reach 90% held-out exact within
10,000 steps for 67 skills. The median skill needs 500 steps, 56 need
at most 1,000, and the slowest, `hex_enc`, 9,750. Numbers written
least-significant digit first teach 70 skills; the pilot's
four-language surface teaches 58. The run cost $2.65 for 729 runs.

![C1: steps to 90% for each skill and arm](catalogue/img/c1_map.svg)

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
even in its own surface. Every skill it called learnable is learned.
Some of them, in the pilot's surface (median of 3 seeds):

| skill | pilot, answer tokens right | steps to 90% exact here |
|---|---:|---:|
| `powers_small` | 0.15 | 250 |
| `ring_multiturn` | 0.38 | 750 |
| `sort_seq` | 0.21 | 1,000 |
| `digit_prod` | 0.35 | 1,500 |
| `digit_sum` | 0.36 | 2,250 |

**What one pass does not teach.** Fourteen skills stay below 90% with
one prompt. Thirteen must compute through several serial steps: twelve
write only the result, and `div_steps` writes a pilot trace whose
first line guesses the quotient. They are division and remainder
(`div_floor`, `div_mod`, `div_steps`), binary and octal encoding, large
products, expressions with precedence or brackets, shifts in a byte,
the next and the n-th term of a progression, a ring position after a
net move, and Collatz steps: the kind of computation §4.4 puts past the
one-pass boundary. Numbers written least-significant digit first rescue
three of them (`oct_enc`, `mul_large`, `precedence_expr`). The
fourteenth, `continue_count`, cannot be learned as written: it
continues a count by one number in two records of three and by two in
the third, and the prompt never says which. Every seed stops at 0.666
with one prompt or reversed numbers, and at 0.721 in the surface.

**Learned is not length-general.** On the pilot's longer inputs, 27 of
the 67 learned skills keep 90%: arithmetic facts and bounded answers
such as `add_100`, `mul_table`, `is_prime`, `gcd_small` and
`factorial_val`. Twenty-nine fall below 10%: every copy, insert,
delete, swap and count skill, whose answer grows with its input. This
is the wall of §4.5 again: the model uses only positions it has
trained on.

**A format the model cannot choose.** The pilot's `chat` and
`chat_think` headers give the same prompt, with the system line
"Answer with the result only.". After `chat` the output is the whole
trace; after `chat_think` it is the trace in a `<think>` block and then
the result. Nothing in the prompt says which, so on a third of the
records the shape is a coin toss, and trace skills stop near 5/6:
`add_column`, `sub_column` and `mul_large_scratch` reach at best
0.850–0.861 in all 9 surface runs, while the canonical prompt passes
all 9 of its runs in 500–1,750 steps. When a thinking record's system
line asks for thinking (`surface_fixed`), the same three pass 90% in
500, 500 and 1,500 steps (one seed each), at best 1.00, 1.00 and 0.98.
With `continue_count`, these are the two formats in the catalogue
whose output the prompt does not decide.

**Written steps teach ten of the thirteen.** In the `trace` arm (39
runs, $0.35), the same model, prompt, data, budget and seeds learn ten
of the thirteen skills, each in all 3 seeds. Every line of these
traces is a step the model learns alone: long division from the
leading digits that hold the divisor, a product one digit of the first
number at a time with a running sum, innermost brackets first, a shift
as doublings minus 256 or as halvings, Horner's rule for binary to
decimal, repeated halving for decimal to binary, a numbered Collatz
sequence, the ring move and then the ring's size added or taken away.

| skill | with steps, median steps to 90% | one pass (C1) | longer inputs, with steps |
|---|---:|---|---:|
| `binary_enc` | 500 | best 41% | 23% |
| `binary_dec` | 500 | 2/3 seeds, 3,250 | 26% |
| `shift_byte` | 750 | best 79% | 99% |
| `div_mod` | 1,000 | 1/3 seeds | 93% |
| `ring_direct` | 1,000 | 1/3 seeds | 3% |
| `collatz_steps` | 1,000 | best 54% | 68% |
| `paren_expr` | 1,250 | best 61% | 96% |
| `mul_large` | 1,500 | best 71% | 12% |
| `precedence_expr` | 1,750 | best 89% | 98% |
| `div_floor` | 4,500 | best 83% | 88% |

Three are not learned in 10,000 steps: `div_steps` (best 67–76%, below
the 83% its one-pass run reached), `progressions_next` (40–80%) and
`progressions_nth` (79–89%). After this first round, with one prompt,
in one pass or with written steps, 76 of the 81 skills are learned;
counting reversed numbers (`oct_enc`) and the pilot's surface
(`progressions_next`, 2 of 3 seeds), 78. Steps carry to longer inputs where each line stays the
size it had in training (expressions, shifts, division: 88–99%), and
not where the lines grow with the input (binary, large products, the
ring: 3–26%): the wall of §4.5 again, now inside a line.

**What the steps still missed, and why.** Each run of a second round
keeps up to 8 held-out records the model gets wrong, with its output
and its first wrong line (30 runs, $0.46). `div_steps` and the
progressions failed on a fact line that no training record shows.
Their universes are small (563 and 198 problems), so a held-out
problem often needs a division or a sum that appears in no training
record. For `div_steps` it is often the whole problem: `87//9` is one
line, `87//9=9 r6`, which two seeds write as `87//9=9 r8`. For
`progressions_next` every held-out record has such a line. This is the
pilot's fact table held out again (§4.1), now inside a trace. Lines
built from earlier lines are written right even when unseen, such as
the products and sums of `precedence_expr`. Counting the steps a
held-out `div_steps` record needs (the only line of a one-line
problem, every line before the answer of a longer one), 1,544 of 3,000
test records need a step that none of 20,000 training records shows
on the pilot's generator, and none do on a wider one (divisors 2–12,
quotients 3–60). On wider generators, or with a prompt that decides
the answer, the rest are learned in all 3 seeds:

| skill | change | median steps to 90% |
|---|---|---:|
| `continue_count` | the prompt says how many numbers to write | 250 |
| `oct_enc` | written steps: repeated division by 8 | 750 |
| `div_steps` | divisors 2–12 and quotients 3–60 (the pilot: 2–9, 3–15) | 1,000 |
| `hex_enc` | written steps: repeated division by 16 (one pass: 9,750) | 2,000 |
| `progressions_nth` | first terms to 99, steps to 30 | 2,250 |

`progressions_next` is not learned. With the pilot's 40 geometric
problems it stops at 0.557 in every seed: every arithmetic test record
is right and every geometric one wrong, since the 2–3 held-out
geometric problems are never learned. With 396 it reaches 0.75–0.87;
its remaining mistakes subtract three- and four-digit numbers in one
line, which is not a fact the model learns alone.

**80 of the 81 skills are learned**: 67 in one pass, and 13 with
written steps, a prompt that decides the answer, or a wider generator.

**C2: prerequisite drills first unlock nothing.** Each of the 76
targets was trained after its prerequisites, against the same number
of steps of scrambled drills (456 runs, $1.71). Thirty-one targets take
1,000 steps or more alone, or are not learned alone, so a gain can
show:

| verdict | targets with room | all 76 targets |
|---|---:|---:|
| learned only after the prerequisites | 1 | 1 |
| helps: target phase at most 0.8 of alone, and shorter than after scrambled drills | 6 | 9 |
| neutral | 6 | 41 |
| hurts: target phase 1.25 of alone or more | 5 | 12 |
| learned neither way | 13 | 13 |

The thirteen learned neither way are the fourteen skills one pass does
not teach, less `ring_direct`: mastered prerequisites unlock none of
them. `ring_direct` reaches 90% after its prerequisites in 2 of 3
seeds, at 9,750 steps in all, and never after the scrambled control.
Among the targets with room, drills help six: `nth_indexed`,
`find_symbol`, `mixed_addsub`, `paren_eval`, `insert_after_marked` and
`gcd_small`. Even there the text shape does much of the gain.
`paren_eval` takes 4,750 steps alone, 750 in its own phase after
scrambled drills and 250 after real ones, after 5,000 steps of drills.
In 9 of the 31, scrambled drills alone cut the target phase to 0.8 of
alone or less. Counting the drill steps, drills first beat learning
alone only for `find_symbol` (2,750 steps against 6,250),
`mixed_addsub` (4,250 against 4,500) and `ring_direct`. Twelve targets
learn slower after their drills, among them `binary_dec` (3,250 steps
alone, not within 10,000 after `copy_digits` drills), `hex_enc`,
`partition`, `sort_seq` and `mul_large_scratch`. The full table is in
[`catalogue/results/summary.md`](catalogue/results/summary.md).

With §4.3, this says where transfer lives: a skill's prerequisites
help when they are lines of its trace, not when they are trained
beside it.

**C3: one model for all 81 skills; curricula forget.** One model
trained on all skills for 40,000 steps, under four schedules, two sizes
and 3 seeds (24 runs, $2.21). A skill counts as mastered when it
reaches 90% on 256 held-out records at a check, and as passing when it
has 90% on 512 records at the end. Mean over seeds (range of passing
skills in brackets):

![C3: skills mastered against steps](catalogue/img/c3_curves.svg)

| model | schedule | mastered at some check | of those, failing at the end | passing at the end | steps until 60 mastered |
|---|---|---:|---:|---:|---:|
| L4d128, 0.86M | uniform mix | 54.7 | 4.7 | **50.0** (48–51) | never |
| L4d128 | gated, 20% kept for mastered skills | 63.7 | 22.0 | 42.0 (34–48) | 32,000 |
| L4d128 | prerequisite graph, 20% kept | 61.7 | 20.7 | 41.0 (40–42) | 35,000 |
| L4d128 | learning progress, 20% kept | 66.3 | 24.3 | 42.0 (39–45) | 17,000 |
| L4d256, 3.29M | uniform mix | 59.0 | 6.3 | **52.7** (52–54) | 33,000 in 1 seed of 3 |
| L4d256 | gated | 70.3 | 23.7 | 46.7 (44–48) | 17,000 |
| L4d256 | prerequisite graph | 68.0 | 21.3 | 46.7 (43–49) | 23,000 |
| L4d256 | learning progress | 69.7 | 25.0 | 44.7 (43–47) | 13,000 |

Steps until 60 skills are mastered are medians over seeds. The
curricula reach more skills sooner: learning progress masters 60 by
13,000–17,000 steps, where the uniform mix of the smaller model never
does. But once a skill's share drops to the 20% kept for all mastered
skills, it is lost again: 21–25 of the skills each curriculum mastered
fail at the end, so the uniform mix passes the most, 50 of 81 at 0.86M
and 52.7 at 3.29M. Its own limit is data per skill: 40,000 steps over
81 skills give each about 500 steps' worth. Every skill the smaller
uniform mix passes in all seeds (46) needs at most 1,000 steps alone,
and of the 14 skills learned alone that it never passes, 13 need
1,000–9,750 steps alone (`count_symbol`, at 500, is the exception).
For scale: the 67 skills learned alone took 66,250 steps in all
(the sum of their medians), and one model passes 50 in 40,000.

**C3b: keeping more for mastered skills trades speed for retention.**
The gated and learning-progress schedules of the smaller model again,
with 50% of each batch kept for mastered skills, or each mastered skill
keeping its uniform 1/81 share while the unmastered share the rest
(`mix.py --keep`, 3 seeds, 12 runs, $0.64). L4d128, mean over seeds:

| schedule | kept for mastered skills | mastered at some check | of those, failing at the end | passing at the end | steps until 60 mastered |
|---|---|---:|---:|---:|---:|
| uniform mix | all, evenly | 54.7 | 4.7 | **50.0** (48–51) | never |
| gated | 20% | 63.7 | 22.0 | 42.0 (34–48) | 32,000 |
| gated | 50% | 57.3 | 10.3 | 47.0 (46–48) | never |
| gated | 1/81 each | 52.3 | 3.0 | 49.3 (48–51) | never |
| learning progress | 20% | 66.3 | 24.3 | 42.0 (39–45) | 17,000 |
| learning progress | 50% | 61.3 | 13.7 | 47.7 (45–51) | 29,500 in 2 seeds of 3 |
| learning progress | 1/81 each | 60.7 | 10.3 | **50.3** (50–51) | 38,000 in 2 seeds of 3 |

The more a schedule keeps for its mastered skills, the less it
forgets and the fewer new skills it masters. None ends above the
uniform mix; learning progress with each mastered skill at its 1/81
share ties it, 50.3 against 50.0, with a narrower range. At this size
and budget a schedule only moves data between skills; how many skills
one model learns is set by the data each skill gets.

## 5. A recipe for foundations training

1. **The skill graph is the computation graph, verified on text.** A
   composite skill's prerequisites are the skills whose records appear
   as lines of its trace. A test on generated text confirms each edge.
2. **Facts and algorithms are different kinds of skill.** Facts are
   trained in full and tested on recall; algorithms on held-out inputs
   and lengths, with the split by a sorted canonical key.
3. **A canonical layer first, the surface after.** One fixed notation
   while a skill is learned; languages and headers come after, as a
   separate measured layer with replay. Every output must be
   decidable from its prompt.
4. **Enough data per skill, and never less than its share.** In one
   model, every skill needs about the steps it needs alone. Gating
   mastered skills down to a small replay share (20% for all of them)
   masters skills sooner but loses a third of them (§4.7, C3); keeping
   more trades the speed back for retention (C3b). Use a uniform mix,
   or a schedule that never takes a mastered skill below its uniform
   share.
5. **Thinking first; internalisation as the measuring tool.** A trace
   makes every size learnable. The stage of internalisation a model
   passes is its one-pass boundary, and it decides which steps thinking
   may skip and which records need no thinking.
6. **Thinking over many shapes, with digit-place positions,** and over
   every number of steps the model should write (§4.5). A skill whose
   answer grows with its input needs the same care: learned with rotary
   positions, it does not carry to longer inputs (§4.7).
7. **Fresh records, large held-out tests, steps to a threshold,** with
   seeds and a matched scrambled control wherever transfer is claimed.

## 6. Limitations

- **Transfer through a trace is measured on one family.**
  Multiplication carries all of §4.2–4.5. C2 tests drills first on
  the whole catalogue, but only along the pilot's hand-drawn edges.
  The trace arm shows on ten skills of seven kinds (division, base
  conversion, large products, expressions, shifts, Collatz, the ring)
  that such traces make multi-step skills learnable, but not how many
  steps each line's prerequisite saves.
- **C2's verdicts are coarse.** Steps are medians of 3 seeds, a seed
  that never reaches 90% counted at the budget, and the thresholds
  (0.8 and 1.25 of alone) are a choice. A prerequisite phase that does
  not pass in 5,000 steps leaves the target only 5,000.
- **Few seeds.** Three seeds, two in the ladder. Near the boundary,
  outcomes are all or nothing per seed, and a mean over the seeds that
  reached 90% leaves out the slow ones; the tables give both.
- **One schedule for every size.** One learning rate, warm-up and
  constant rate for all six models, tuned for none. Part of the larger
  models' slowness on direct 3×3 may come from it.
- **Small models.** 0.2–3.2M parameters for the boundary map. Deng et
  al. (2024) internalise 9×9 at 117M, so the boundary moves somewhere
  above this range; where is open.
- **Steps, not tokens.** Compute is counted in optimiser steps at a
  fixed batch of records, and a trace record is longer than a direct
  one. At 5×5 the trace still wins token for token (§4.4), but at 3×3
  a per-token comparison is closer than the step counts suggest.
- **The split changed during the work.** The first experiments used
  an unsorted key (§3.3). The mirror rerun shows the leak changed the
  direct 3×3 route only, and that route's numbers in §4.2 come from the
  old split.
- **Shared test sets.** Each task's 512 test records are the same for
  every seed, so seeds vary the initialisation and data order, not the
  test.
- **Measurement grid.** Steps to 90% are read every 250 steps, so a
  difference below 250 steps is not resolved; E2–E4 report the end of
  training only.
- **Two vocabularies.** The ladder and the catalogue use bytes, the
  rest 19 symbols. The reference recipe takes 625 steps with bytes and
  583 with symbols; compare steps within an experiment.
- **Transfer to text at one scale.** 8.9M parameters, 12,300 steps,
  one dataset release, with records in digit notation while the corpus
  writes numbers in words. The read-first arms share the run's
  schedule rather than starting a new one.
- **Non-deterministic kernels.** A rerun of the same seed on a GPU can
  differ by a checkpoint or two.
- **The catalogue is one model at one budget.** C1 trains L4d128 for
  at most 10,000 steps, so a skill marked not learned may be learned
  later or by a larger model; `hex_enc` passes at 9,750. Its longer
  inputs are the pilot's extrapolate scale, one step longer, not a
  sweep of lengths. The fixes of the second round (a prompt note,
  wider generators) change a skill as well as its training, so 80 of
  81 counts skills learned in some form.
- **C3 at one budget.** 40,000 steps for 81 skills and two model
  sizes; the replay shares of C3b (50%, each skill's 1/81) only on the
  smaller model. A longer budget or a larger model could change which
  schedule wins. Mastery is checked
  every 1,000 steps on 256 records, so a skill can pass a check by a
  narrow margin and fail the final test on 512.

## 7. Reproducibility

Code, launch files and results are in the repository. Generation uses
only the Python standard library; training needs PyTorch and, for the
grids, a GPU. Every run writes one JSON with its full configuration,
curve and phases, and is skipped when its JSON exists, so a stopped
grid continues. [`skill_unlock/analyze.py`](skill_unlock/analyze.py)
writes [`results/summary.md`](skill_unlock/results/summary.md) and the
figures of §4.1–4.5 from those JSONs; run on the committed results it
reproduces them unchanged. Each report's last section lists its
commands; the main ones:

```bash
export PYTHONPATH=. PYTHONIOENCODING=utf-8
python -m unittest experiments.skill_unlock.test_tasks experiments.catalogue.test_run
python -m experiments.skill_unlock.tasks                       # example records
python -m experiments.skill_unlock.run --arm trace --verbose   # one run, about 30 s on a laptop GPU
python -m experiments.skill_unlock.sweep --tag mul3x3 --arms trace,direct,internalize,drills_direct,mix_direct,drills_trace,scrambled_trace,glue_trace,internalize+drills --seeds 0,1,2 -- --budget 8000 --stage-cap 1500
python -m experiments.skill_unlock.sweep --tag mul3x3_long --arms direct,drills_direct,internalize --seeds 0,1,2 -- --budget 20000 --stage-cap 2000
python -m experiments.skill_unlock.ladder --seeds 0,1
python -m experiments.skill_unlock.boundary --list             # the boundary map: 228 runs
python -m training.cloud up experiments/skill_unlock/cloud-boundary.yml
python -m training.cloud up experiments/skill_unlock/cloud-boundary-mirror.yml
python -m experiments.skill_unlock.thinking --list             # E1-E3: 165 runs
python -m training.cloud up experiments/skill_unlock/cloud-thinking.yml
python -m training.cloud up experiments/skill_unlock/cloud-thinking-shapes.yml   # E4: 27 runs
python -m experiments.skill_unlock.analyze                     # results/summary.md and img/*.svg
python -m training.cloud up training/cloud-foundations.yml     # transfer to text, the first 12 runs
python -m training.cloud up training/cloud-foundations-first-x6.yml
python -m training.foundations.analyze                         # figures/ and results.md
python -m experiments.catalogue.run --tag c1 --list            # C1: 729 runs
python -m training.cloud up experiments/catalogue/cloud-c1.yml
python -m experiments.catalogue.run --skill div_floor --arm trace --verbose   # one run of the trace arm
python -m training.cloud up experiments/catalogue/cloud-trace.yml   # the trace arm: 39 runs
python -m training.cloud up experiments/catalogue/cloud-trace2.yml  # its second round: 18 runs
python -m training.cloud up experiments/catalogue/cloud-wide.yml    # the wide arm (cloud-wide2.yml: 396 geometric problems)
python -m training.cloud up experiments/catalogue/cloud-c2.yml      # C2: 456 runs
python -m training.cloud up experiments/catalogue/cloud-c3.yml      # C3: 24 runs
python -m training.cloud up experiments/catalogue/cloud-c3b.yml     # C3b: 12 runs
python -m experiments.catalogue.analyze                        # results/summary.md, img/c1_map.svg, img/c3_curves.svg
```

The unit tests check that every trace line is a prerequisite record,
that a test pair's mirror is test-only, that records fit the context,
and that the catalogue's validator accepts every skill, arm and split.
After a launch, `python -m training.cloud instances` must list no
machine still rented.

## 8. Conclusions

The pilot's null result was a measurement failure: 192 records per
skill, scores read at the floor of the learning curve, and a
prerequisite graph that did not follow the computation. With fresh
records and steps to a threshold, prerequisites transfer, and the
interface decides how much. A trace whose lines are prerequisite
records makes a hard skill easy and separate drills redundant;
removing those lines stage by stage is the fastest and most reliable
route to the direct answer. Between 0.2M and 3.2M parameters, size
does not move what a model computes in one pass, a trace removes the
limit, and internalisation moves it by about one operand digit.
Thinking need only cover what a model cannot do in one pass, a model
can learn when to think, and with digit-place positions and many
shapes it carries the procedure to unseen shapes, but not to more
lines than it was shown. Symbolic records do not help natural text at
8.9M parameters unless, perhaps, they share its notation.

The pilot's catalogue confirms the diagnosis at scale. Trained alone
with fresh records and one fixed prompt, 67 of its 81 skills reach 90%,
most within 1,000 steps, and 26 of the 37 it called not learnable are
among them. What one pass does not teach is the kind of skill the
boundary map predicts: thirteen skills that must compute through
several serial steps without writing them. One more is not
learnable as written, because its prompt does not decide its answer.
Two rules follow for any corpus of such records: every output must be
decidable from its prompt, and a skill learned on short inputs is not
yet a skill on longer ones. Across the 76 skills with prerequisites,
mastering them first unlocks none of the skills one pass cannot teach
except `ring_direct`, and where it speeds a target up, scrambled
drills in the same shape do much of the same. Prerequisites transfer
through the text of the target, as lines of its trace; a curriculum
that only trains them beside it gains little. Written that way, the
steps teach ten of the thirteen multi-step skills with the same model
and budget. With a prompt that decides the answer and wider generators
where the pilot's universes are tiny, 80 of the 81 skills are learned.
A trace teaches only if each of its lines recurs in training, and it
carries to longer inputs only where each line keeps the size it had in
training. One model trained on all 81 skills passes the most with a
uniform mix, 50 at 0.86M parameters. Curricula that gate mastered
skills down to a small share master more skills sooner, learning
progress first, but forget a third of them, so order alone does not
make one model learn more; data per skill and enough replay do.
Keeping more for mastered skills buys retention back at the cost of
speed, and the best of those schedules only ties the uniform mix: at
this size and budget a schedule moves data between skills, and the
data each skill gets sets how many one model learns.

## References

Each was checked on arxiv.org; see also the literature table in
[skill_unlock §8](skill_unlock/README.md#8-literature).

- Abbe, Cornacchia & Lotfi 2023, *Provable Advantage of Curriculum Learning on Parity Targets with Mixed Inputs*, NeurIPS 2023, arXiv 2306.16921.
- Abbe, Bengio, Lotfi, Sandon & Saremi 2024, *How Far Can Transformers Reason? The Globality Barrier and Inductive Scratchpad*, NeurIPS 2024, arXiv 2406.06467.
- Bai et al. 2025, *Why Can't Transformers Learn Multiplication? Reverse-Engineering Reveals Long-Range Dependency Pitfalls*, arXiv 2510.00184.
- Barak, Edelman, Goel, Kakade, Malach & Zhang 2022, *Hidden Progress in Deep Learning: SGD Learns Parities Near the Computational Limit*, NeurIPS 2022, arXiv 2207.08799.
- Charton & Kempe 2024, *Emergent properties with repeated examples*, arXiv 2410.07041.
- Chen et al. 2023, *Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models*, NeurIPS 2023, arXiv 2307.14430.
- Cho et al. 2024, *Position Coupling: Improving Length Generalization of Arithmetic Transformers Using Task Structure*, NeurIPS 2024, arXiv 2405.20671.
- Deng, Prasad, Fernandez, Smolensky, Chaudhary & Shieber 2023, *Implicit Chain of Thought Reasoning via Knowledge Distillation*, arXiv 2311.01460.
- Deng, Choi & Shieber 2024, *From Explicit CoT to Implicit CoT: Learning to Internalize CoT Step by Step*, arXiv 2405.14838.
- Dziri et al. 2023, *Faith and Fate: Limits of Transformers on Compositionality*, NeurIPS 2023, arXiv 2305.18654.
- Graves, Bellemare, Menick, Munos & Kavukcuoglu 2017, *Automated Curriculum Learning for Neural Networks*, ICML 2017, arXiv 1704.03003.
- Hao et al. 2024, *Training Large Language Models to Reason in a Continuous Latent Space*, arXiv 2412.06769.
- Haviv, Ram, Press, Izsak & Levy 2022, *Transformer Language Models without Positional Encodings Still Learn Positional Information*, Findings of EMNLP 2022, arXiv 2203.16634.
- Hernandez, Kaplan, Henighan & McCandlish 2021, *Scaling Laws for Transfer*, arXiv 2102.01293.
- Hu, Petty, Shi, Merrill & Linzen 2025, *Between Circuits and Chomsky: Pre-pretraining on Formal Languages Imparts Linguistic Biases*, ACL 2025, arXiv 2502.19249.
- Jelassi et al. 2023, *Length Generalization in Arithmetic Transformers*, arXiv 2306.15400.
- Jiang, Shinnick, van den Hengel, Saratchandran & Teney 2026, *Procedural Pretraining: Warming Up Language Models with Abstract Data*, arXiv 2601.21725.
- Kazemnejad, Padhi, Natesan Ramamurthy, Das & Reddy 2023, *The Impact of Positional Encoding on Length Generalization in Transformers*, NeurIPS 2023, arXiv 2305.19466.
- Lee, Sreenivasan, Lee, Lee & Papailiopoulos 2023, *Teaching Arithmetic to Small Transformers*, ICLR 2024, arXiv 2307.03381.
- Matiisen, Oliver, Cohen & Schulman 2017, *Teacher-Student Curriculum Learning*, arXiv 1707.00183.
- McLeish et al. 2024, *Transformers Can Do Arithmetic with the Right Embeddings*, NeurIPS 2024, arXiv 2405.17399.
- Merrill & Sabharwal 2023, *The Expressive Power of Transformers with Chain of Thought*, ICLR 2024, arXiv 2310.07923.
- Nye et al. 2021, *Show Your Work: Scratchpads for Intermediate Computation with Language Models*, arXiv 2112.00114.
- Shen, Bubeck, Eldan, Lee, Li & Zhang 2023, *Positional Description Matters for Transformers Arithmetic*, arXiv 2311.14737.
- Su et al. 2021, *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv 2104.09864.
- Wei et al. 2022, *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, NeurIPS 2022, arXiv 2201.11903.
- Xie et al. 2023, *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining*, NeurIPS 2023, arXiv 2305.10429.
- Zhao, Sharma, Uppaal & Zhong 2026, *Shattered Compositionality: Counterintuitive Learning Dynamics of Transformers for Arithmetic*, arXiv 2601.22510.
- Zhou et al. 2024, *Transformers Can Achieve Length Generalization But Not Robustly*, arXiv 2402.09371.
