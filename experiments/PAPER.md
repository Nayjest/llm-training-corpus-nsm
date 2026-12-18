# Data, interface and thinking: what lets a small transformer learn composite symbolic skills

*Draft. Sections 1–4.6 report finished experiments; every number comes
from the linked reports and their result files. Section 4.7 reports the
catalogue experiments; it holds their design and will hold their
results. Plan and rules: [README](README.md).*

## Abstract

A pilot trained a 0.8M-parameter transformer on 81 symbolic skills,
from copying to multiplication, and found that prerequisite skills
barely help dependent ones. We show that the null result came from the
setup. With fixed pools of 192 records per skill, 3×3 multiplication
stays at 1% after 6,000 steps; with fresh records and a written trace,
the same model learns it in 583 ± 144 steps. Prerequisites do transfer,
and the interface between skills decides how much. Drills mastered in
the target's notation make the direct answer 1.65× faster to learn.
Training with a trace whose lines are prerequisite records, then
removing those lines stage by stage, is 2.2× faster and reliable in
every seed. Model size is not the lever at this scale: from 0.22M to
3.2M parameters no model learns 4×4 products without writing steps,
and every model learns 5×5 with them. Thinking can be half as long as
the full trace, and a model can learn when to think. With learned or
rotary positions it learns one trace per shape. With no position
embedding, digit-place positions and 22 shapes it writes every unseen
shape right, though never more lines than it was shown. Symbolic records do not make natural text
learn faster at 8.9M parameters. We turn these results into a recipe
for foundations training and test it on the pilot's 81 skills.

## 1. Introduction

Small models trained from scratch are a cheap place to study how
skills compose. If a model that knows the times table and column
addition learns long multiplication sooner, a curriculum of small
skills could make larger ones cheaper to teach. Such a base of
symbolic skills could also be a part of a training corpus.

A first pilot tested this on 81 skills in five levels (copying and
counting, small arithmetic, bases and division, composition,
iteration). Its conclusions were negative: dropping a prerequisite
barely slows a dependent skill, staged training is no better than
shuffled, and large multiplication cannot be learned directly or with
a scratchpad.

This paper re-asks the question in a harness that can see the effect.
It makes four contributions:

1. **A diagnosis.** Ten design problems explain the pilot's null
   result. A ladder that changes one factor at a time prices each of
   them on one task. Data per skill alone explains the result (§4.1).
2. **The interface hypothesis, tested.** Separate drills, a trace made
   of prerequisite records, and stepwise internalisation are compared
   in steps to mastery, with every phase's steps counted (§4.2–4.3).
3. **A boundary map.** One-pass capacity is measured against model
   size, operand length and route. A trace moves the boundary and size
   does not (§4.4).
4. **Thinking as a corpus format.** How much of a trace must be
   written, whether a model can learn when to think, and how far a
   trace carries to unseen shapes (§4.5).

Section 4.6 tests transfer to natural text at corpus scale, and §4.7
applies the recipe to the pilot's 81 skills.

## 2. Related work

**Scratchpads and the globality barrier.** Writing intermediate steps
makes multi-step computation learnable (Nye et al. 2021). Targets of
high globality are not learned efficiently without scratchpads that
carry the task's structure (Abbe et al. 2024). Direct-answer models
match subgraphs of seen computations instead of composing (Dziri et
al. 2023). Multiplication stalls without long-range dependencies that
implicit chain-of-thought builds (Bai et al. 2025).

**Internalisation.** Removing chain-of-thought tokens step by step
lets GPT-2 Small reach 99% on 9×9 multiplication (Deng et al. 2024).
We use the same procedure as a measuring tool: the stage that stalls
marks the one-pass boundary.

**Format and positions in arithmetic.** Reversed output and
step-by-step data change sample efficiency sharply in small models
(Lee et al. 2023). Position encoding and format dominate arithmetic
results (Shen et al. 2023). Per-digit position embeddings (McLeish et
al. 2024) and position coupling (Cho et al. 2024) give length
generalisation for addition. Multiplication needs a few long examples
(Jelassi et al. 2023).

**Curricula and skill graphs.** Skills have a measurable prerequisite
order, and sampling by that graph beats random sampling (Chen et al.
2023). A curriculum is provably faster on hard parity targets (Abbe et
al. 2023). Repeated examples can beat single-use data on algorithmic
tasks at a fixed budget (Charton & Kempe 2024).

**Formal and procedural pre-pretraining.** Hierarchical formal
languages before text reach the same loss with about a third fewer
tokens (Hu et al. 2025). Small shares of procedural data before text,
code or math save 14–45% of the data (Jiang et al. 2026). Effective
data transferred is the standard measure (Hernandez et al. 2021).

## 3. Setup

**Notation.** Numbers are written least-significant digit first and
zero-padded to a fixed width, so a digit's place is its position.
Records are prompt and output; the loss is on the output only. 3×3
multiplication of 137 by 582, reversed:

```
fact    6*7=24                                            one-digit facts, all 100 trained
mul1    731*2=4720                                        n digits × one digit
add     472000+069010=432110                              (n+m)-digit addition
direct  731*285=#437970                                   the answer only
trace   731*285=731*2=4720;731*8=6901;731*5=5860;472000+069010=432110;432110+005860=437970;#437970
```

Every trace line is a `mul1` or `add` record in the same notation. A
test parses generated traces to confirm it.

**Models.** GPT decoders from 0.22M to 3.2M parameters (L4d64, L2d128,
L4d128, L8d128, L16d128, L4d256; heads = width / 32). The reference is
L4d128, 0.83M parameters, the pilot's size. AdamW at 1e-3, betas
0.9/0.98, weight decay 0.1, 200 warm-up steps, then a constant rate.
Batch 256, bf16. One optimiser per run: phases do not restart the
schedule.

**Data and split.** Fresh records every step. A test item is chosen by
a crc32 hash of its canonical key, 1 in 16. For commutative inputs the
key is sorted, so a test pair's mirror is test-only too (§4.4 shows
what the unsorted key leaked). Facts are trained in full and tested on
recall.

**Routes.** `direct` (the answer from scratch); `drills_direct`
(prerequisite drills to mastery, then the answer); `trace`;
`drills_trace`; `scrambled_trace` (drills whose answers pass through a
fixed digit permutation, for as many steps as `drills_trace` needed);
`internalize` (the trace, then its lines removed one stage at a time,
each stage gated at 90% with 10% of the previous stage kept).
Prerequisite phases are gated at 95%; after one, 20% of each batch
stays drills.

**Metric.** Exact match of the whole output on 512 held-out records
per task, every 250 steps; teacher-forced exact match equals greedy
decoding for this. Primary: steps to 90%, counting every phase, over 3
seeds, with the number of seeds that reach it. Thinking experiments
also decode greedily and record the first wrong line.

**Compute.** Short runs on a laptop GPU (20–45 s each). Grids on
vast.ai RTX 3090s, four runs per GPU: the boundary map took 46
GPU-hours for $2.65, the leak check $0.65, the thinking grids $2.14
and $1.51.

## 4. Results

### 4.1 Why the pilot saw nothing

The pilot trained each skill on a fixed pool of 160–192 records and
compared arms after about 900 steps shared by 56–81 skills, at the
floor of every learning curve. Its prerequisite graph followed a
school curriculum: `mul_large_scratch` listed `mul_as_add` (a product
written as repeated addition), which its computation never uses. Its
targets gave no place for a drill's result to appear. Times-table
facts were held out and tested like an algorithm. Answers were written
most-significant digit first, inside headers in four languages.

The ladder changes one factor of the working recipe at a time
(L4d128, 2 seeds, 6,000 steps, byte-level vocabulary):

| change from the reference | steps to 90% | cost |
|---|---:|---:|
| none (fine trace, least-significant first, fresh records, bare prompt) | 625 ± 177 | 1× |
| fixed pool of 2,048 unique records | 500 | ≈1× |
| fixed pool of 1,024 | 625 ± 177 | 1× |
| fixed pool of 512 | plateau at 0.84–0.88 | ∞ |
| fixed pool of 192 (the pilot's size) | best 1–2% | ∞ |
| most-significant digit first | 1,250 | 2× |
| coarse scratchpad (one digit of *a* times all of *b*) | 750 | 1.2× |
| coarse and most-significant first (the pilot's format) | 1,875 ± 177 | 3× |
| header and clause in 4 languages | 1,250 | 2× |
| the same, with rotary positions | 750 | 1.2× |
| all of the pilot's choices together | best 0% | ∞ |

Data per skill alone explains the null result: with 192 examples of an
algorithm the model memorises and never generalises, whatever the
format. Format choices cost 1.2–3× each and multiply.

### 4.2 Three routes to the direct answer

3×3 products, 20,000 steps, 3 seeds:

| route | steps to 90% | seeds reaching 90% | best accuracy per seed |
|---|---:|---:|---|
| from scratch | 18,375 ± 1,591 | 2 / 3 | 0.91, 0.92, 0.64 |
| drills mastered first | 11,125 ± 177 | 2 / 3 | 0.93, 0.91, 0.76 |
| trace, then internalisation | **8,417 ± 2,428** | **3 / 3** | 0.93, 0.90, 0.90 |

Composition without an explicit interface exists: drills in the same
notation speed the direct answer 1.65×, drill steps included. An
explicit interface plus internalisation is faster and the only route
where every seed succeeds. Mixing drills and target from the first
step gives best accuracies of 0.05, 0.83 and 0.08 at 8,000 steps: a
seed lottery, not a schedule. The direct answer is learned in a jump
over 1,000–3,000 steps after a long flat stretch, which is why a
comparison at one early checkpoint says nothing.

### 4.3 The trace teaches its own prerequisites

| route | steps to 90% | of which prerequisite | target phase |
|---|---:|---:|---:|
| trace from scratch | 583 ± 144 | 0 | 583 ± 144 |
| drills, then trace | 2,167 ± 520 | 1,583 ± 382 | 583 ± 144 |
| copy and pick-a-digit, then trace | 1,000 ± 250 | 250 | 750 ± 250 |
| scrambled drills (matched steps), then trace | 2,500 | 1,583 ± 382 | 917 ± 382 |

Every trace holds three `mul1` and two `add` records, so the target
trains its prerequisites as it goes. Mastering them first saves no
target steps. Drills with wrong answers in the same text shape cost
steps, so familiarity with the format explains none of the transfer.
This is also why the pilot saw dependents barely suffer when a
prerequisite was dropped.

### 4.4 The one-pass boundary does not move with size

Stages of internalisation show what a model computes in one pass. For
L4d128, n digits × one digit is comfortably one-pass (250–1,000 steps
per stage), one extra sum is at the edge (1,500–1,750), and the whole
3×3 product takes 2,500–6,000 steps.

Six models from 0.22M to 3.2M parameters, n×n products for n = 2…5,
40,000 steps, 3 seeds. Runs reaching 90%, all models pooled (18 per
cell):

| product | direct answer | trace, then internalised | with its trace |
|---|---|---|---|
| 2×2 | 18 of 18 | 18 of 18 | 18 of 18 |
| 3×3 | 10 of 18 | 16 of 18 | 18 of 18 |
| 4×4 | 0 of 18 (best 7%) | 1 of 18 (others ≤ 42%) | 18 of 18 |
| 5×5 | 0 of 18 (best 0%) | 0 of 18 (best 2%) | 18 of 18 |

With its trace, every model learns every size in a median of 250–1,500
steps; the 0.22M model writes 5×5 products in 1,500. Without it, the
boundary sits between 3×3 and 4×4 for all six models: 15× the
parameters, 8× the layers or twice the width leave direct 4×4 at 1–7%.
Internalisation moves it about one operand digit. It is the only way
the smallest model gets through 3×3 (3 of 3 seeds against 0 of 3, best
78%), and one L8d128 seed reaches 91% on 4×4. A hint at 3 seeds: at
equal parameters the wide model wins the direct 3×3 answer and the
deep ones internalise 4×4 further.

**A leak, closed.** The first split held out `a*b` but not `b*a`: 84%
of 2×2 test pairs had their mirror in training. Re-run with both held
out (114 runs), the trace route stays at 18 of 18 on 3×3 and
internalisation at 17 of 18, while the direct 3×3 route falls from 10
to 6 of 18. The gap between the routes widens.

### 4.5 Thinking: how much, when, how far

**How much must be written.** Each n×n product learned with part of
its trace, 6 models, 3 seeds, 20,000 steps:

| product | answer only | the calls only | the sums only | every step |
|---|---|---|---|---|
| 3×3 | 6 of 18 | 18 of 18 | 18 of 18 | 18 of 18 |
| 4×4 | 0 of 18 | 14 of 18 | 18 of 18 | 18 of 18 |
| 5×5 | 0 of 18 | 0 of 18 (best 2%) | 18 of 18 | 18 of 18 |
| output, 5×5 | 11 characters | 86 | 143 | 218 |

The running sums alone are learned as fast as the whole trace
(500–1,500 steps) with 34–40% less output. Every model multiplies a
5-digit number by a digit in one pass; what it cannot do in one pass
is add many numbers. Thinking can skip what the boundary map shows a
model does in one pass.

**When to think.** One model trains on 13 shapes n×m (n, m = 2…5),
with 2×4, 4×3 and 5×2 held out. Ranges over three models:

| policy | right, small shapes | right, large shapes | right, held-out shapes | thinks: small / large | characters per answer |
|---|---|---|---|---|---|
| always | 100% | 96–99% | 0% | 100% / 100% | 117–123 |
| never | 35–51% | 1–2% | 1–19% | 0% / 0% | 8 |
| think past 3×3 | 36–90% | 97–99% | 0–1% | 0–6% / 100% | 98–102 |

Models learn the rule exactly. It does not pay at these sizes: the
small shapes' direct answers are learned worse than their short
traces.

**How far it carries.** Trained on 3×4, 4×2 and 4×4, the `always`
model gets 0% on 4×3. Its first line goes wrong: four calls, as for
4×4, or an operand copied at the wrong length. Trained on n, m = 2…4
and tested on 5×5, 6×6, 3×6 and 6×3, every one of five position
schemes (learned absolute, rotary, none, and rotary or none with each
digit's place in its number) gets 0%, except 6% on 6×3 with no
positions and digit places. In 89–100% of failures the first wrong
line is a call that copies the longer operand.

**Many shapes, positions from the numbers.** One L8d128 trains on 22
shapes (n, m = 1…5, with 4×3, 2×5 and 5×3 held out), three traces and
three position schemes, 3 seeds, 20,000 steps:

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
and on a first number one digit longer than trained. Rotary positions
on the same data do not carry it. Removing operand copies, the change
E3 suggested, does not help. No setting writes more lines than it was
shown: shapes that need a sixth call stay at 0%. A corpus can teach
thinking as a procedure across lengths, but must show every number of
steps it means to teach.

### 4.6 Transfer to natural text

The corpus this work feeds has 27 kinds of symbolic records at 0.87%
of its tokens. Fifteen 8.9M-parameter runs (`qwen3-s`, 12,300 steps,
3 seeds per arm) measure effective natural data:

| arm | effective natural data | final natural text |
|---|---|---|
| mixed in at 0.87% | 1.000 early, 0.977 later (break-even 1.009) | equal to the control |
| read first (100 steps) | 1.104 up to step 2,000 (break-even 1.118) | equal to the control |
| mixed in at 5.0% | 0.948 mid-training | +2.39 ± 0.80 thousandths of a bit worse |
| read first until learned (5.0%) | 1.115 early (break-even 1.762), below 1 later | +3.44 ± 2.11 thousandths worse, every seed |

The symbolic records teach themselves (symbolic answers 75% mixed in,
98.9% at 5%, against 0.8% without) and nothing else. The one hint of
transfer is in shared notation: at 5% the records written in digits
are predicted slightly better in all three seeds, not significantly.

### 4.7 The catalogue: 81 skills under the recipe

*Design fixed; results pending.* The pilot's 81 skills (copying in
eleven layouts, positions and counts, small arithmetic, comparison,
brackets, bases, division, powers, primes, sorting, progressions,
column arithmetic, rings, factorials, Collatz) are trained with the
recipe of §5.

- **C1, a learnability map.** Each skill alone: fresh records, one
  canonical prompt, 3 seeds, and a trace where the skill is multi-step.
  For each skill: steps to 90% or its plateau, whether it needs
  thinking, and for finite skills the smallest pool that generalises.
- **C2, transfer edges.** For each skill with prerequisites:
  prerequisites first, against scratch, against scrambled drills, as
  effective data transferred. The pilot's hand-drawn graph is compared
  with the graph read from trace lines.
- **C3, one model for all skills.** Uniform mixing, against a
  graph-gated curriculum with replay, against sampling by learning
  progress, in steps until a given number of skills pass their gates.

*First C1 results (74 of 729 runs; the rest are running).* The pilot
screened each skill on 192 records for 405 steps. Under the same
four-language surface, fresh records and up to 10,000 steps teach 6 of
the 15 skills it called not learnable:

| skill | pilot, answer tokens right | steps to 90% exact here | seeds |
|---|---|---|---|
| `powers_small` | 0.15 | 250 | 3/3 |
| `ring_multiturn` | 0.38 | 500–750 | 3/3 |
| `sort_seq` | 0.21 | 1,000 | 3/3 |
| `digit_prod` | 0.35 | 1,500–1,750 | 3/3 |
| `digit_sum` | 0.36 | 2,000–2,250 | 2/2 |
| `progressions_next` | 0.39 | 1,500, 4,750 | 2/3 |

The pilot's surface also holds a choice the model cannot make. Its
`chat` and `chat_think` headers give the same prompt. `chat` expects the
whole trace, and `chat_think` expects the trace in a `<think>` block
followed by the result. Trace skills therefore stop near 5/6 exact
match: `add_column`, `sub_column` and `mul_large_scratch` plateau at
0.82–0.86 in all 8 surface runs, while the canonical prompt passes them
in 500–1,750 steps.

## 5. A recipe for foundations training

1. **The skill graph is the computation graph, verified on text.** A
   composite skill's prerequisites are the skills whose records appear
   as lines of its trace. A test on generated text confirms each edge.
2. **Facts and algorithms are different kinds of skill.** Facts are
   trained in full and tested on recall; algorithms on held-out inputs
   and lengths.
3. **A canonical layer first, the surface after.** One fixed notation
   while a skill is learned; languages and headers come after, as a
   separate measured layer with replay.
4. **Mastery-gated progression with replay.** A skill enters the mix
   when its prerequisites pass their gates, and stays in a small
   replay share after it passes its own.
5. **Thinking first; internalisation as the measuring tool.** A trace
   makes every size learnable. The stage of internalisation a model
   passes is its one-pass boundary, and it decides which steps thinking
   may skip and which records need no thinking.
6. **Thinking over many shapes, with digit-place positions,** and over
   every number of steps the model should write (§4.5).
7. **Fresh records, large held-out tests, steps to a threshold,** with
   seeds and a matched scrambled control wherever transfer is claimed.

## 6. Limitations

- One family (multiplication) carries all results of §4.2–4.5. The
  catalogue (§4.7) is what makes the claims general.
- Three seeds. Near the boundary, outcomes are all or nothing per seed.
- One learning rate for all model sizes; part of the larger models'
  slowness on direct 3×3 may come from it.
- 0.2–3.2M parameters for the boundary map. Deng et al. internalise
  9×9 at 117M, so the boundary moves somewhere above this range.
- Transfer to text was measured at one scale (8.9M) with records in
  digit notation, while the corpus writes numbers in words.

## 7. Reproducibility

Code: [`skill_unlock/`](skill_unlock/) (tasks, runs, analysis, cloud
launch files), [`training/foundations/`](../training/foundations/).
Each report's last section lists its commands. Result JSONs are in
`skill_unlock/results/<tag>/`, and every table above is generated from
them by `skill_unlock/analyze.py` into `skill_unlock/results/summary.md`.

## References

All verified on arxiv.org; see the literature table in
[skill_unlock §8](skill_unlock/README.md#8-literature).

- Abbe et al. 2023, *Provable Advantage of Curriculum Learning on Parity Targets with Mixed Inputs*, arXiv 2306.16921.
- Abbe et al. 2024, *How Far Can Transformers Reason? The Globality Barrier and Inductive Scratchpad*, arXiv 2406.06467.
- Bai et al. 2025, *Why Can't Transformers Learn Multiplication?*, arXiv 2510.00184.
- Charton & Kempe 2024, *Emergent properties with repeated examples*, arXiv 2410.07041.
- Chen et al. 2023, *Skill-it!*, arXiv 2307.14430.
- Cho et al. 2024, *Position Coupling*, arXiv 2405.20671.
- Deng et al. 2024, *From Explicit CoT to Implicit CoT*, arXiv 2405.14838.
- Dziri et al. 2023, *Faith and Fate*, arXiv 2305.18654.
- Hernandez et al. 2021, *Scaling Laws for Transfer*, arXiv 2102.01293.
- Hu et al. 2025, *Between Circuits and Chomsky*, arXiv 2502.19249.
- Jelassi et al. 2023, *Length Generalization in Arithmetic Transformers*, arXiv 2306.15400.
- Jiang et al. 2026, *Procedural Pretraining*, arXiv 2601.21725.
- Lee et al. 2023, *Teaching Arithmetic to Small Transformers*, arXiv 2307.03381.
- McLeish et al. 2024, *Transformers Can Do Arithmetic with the Right Embeddings*, arXiv 2405.17399.
- Nye et al. 2021, *Show Your Work*, arXiv 2112.00114.
- Shen et al. 2023, *Positional Description Matters for Transformers Arithmetic*, arXiv 2311.14737.
