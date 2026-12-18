# Skill unlock: when do prerequisite skills help a small transformer?

The symbolic-foundations pilot (PR #289, `exp/symbolic-foundations`)
concluded that prerequisite skills barely speed up dependent ones, that
staged training is no better than shuffled, and that a tiny model cannot
learn large multiplication "directly or with a scratchpad". This folder
re-asks the question with a design that can actually see the effect.

In short:

- **The earlier pilot could not have detected composition.** Each case
  got 160–192 unique training records and a few hundred steps, so
  almost everything sat at the floor of its learning curve. The
  prerequisite graph followed a school curriculum rather than the
  computation the target needs. Times-table facts were held out of
  training and then tested as if they were an algorithm. Ten design
  problems are listed in [§2](#2-why-the-earlier-pilot-could-not-show-composition).
  A ladder prices them on one task. A fixed pool of 192 records alone
  keeps 3×3 multiplication at 1% after 6,000 steps, where fresh records
  reach 98% in 500.
- **The same 0.8M-parameter model learns 3×3 multiplication with a
  trace in 583 ± 144 steps** (held-out exact match ≥ 95%, 3 seeds,
  20–45 s on a laptop GPU). The earlier pilot reported 0.0 for large
  multiplication, with and without a scratchpad.
- **Prerequisites do transfer, and the interface decides how much.**
  Drills mastered first in the same notation make the *direct* answer
  1.65× faster to learn, drill steps included: 90% at 11,125 steps
  against 18,375 from scratch, 2 of 3 seeds each. A trace whose lines
  are prerequisite records makes the target easy, so drills before a
  trace add nothing: it teaches its own sub-skills. Scrambled drills
  slow it down.
- **The fastest route to the direct answer goes through the trace.**
  Train with the trace, then remove its lines one stage at a time
  (stepwise internalisation). It reaches 90% on the direct answer at
  8,417 ± 2,428 steps in 3 of 3 seeds: 2.2× faster than from scratch,
  and more reliable. The stage that stalls marks what the model can
  compute in one forward pass, a measured "without thinking" boundary
  ([§5.4](#54-the-one-pass-boundary-read-from-the-stages)).
- **A 15× larger model does not move that boundary; a trace removes
  it.** The boundary map ([§5.5](#55-boundary-map-operand-length--model-size--route))
  trains six models from 0.22M to 3.2M parameters on 2×2 to 5×5
  products, 3 seeds, 40,000 steps. With its trace, every model learns
  every size in a median of 250–1,500 steps. Without it, no model
  passes 7% on 4×4 (0 of 18 runs). Internalisation gets the smallest
  model through 3×3, where the direct route stops at 78–87%, and takes
  one 4×4 run to 90%; nothing learns 5×5 without writing the steps.
- **Thinking is the strong route, half of it can be dropped, and it
  carries to unseen shapes only under two conditions**
  ([§5.6](#56-thinking-how-much-when-and-how-far)). Writing only the
  running sums (each partial product worked out in one pass) is learned
  as fast as the whole trace, for every model and size up to 5×5, with
  a third less output. A model learns to think only past 3×3 and to
  answer below it. Trained on 13 shapes with learned positions, it gets
  0% on an unseen shape between them (4×3 when it trained 3×4, 4×2 and
  4×4): it learns one template per shape. Trained on 22 shapes with no
  position embedding and each digit's place in its number, every seed
  writes all three unseen shapes 100% right, and a first number longer
  than any trained (6×3) 96–100%. Rotary positions on the same 22
  shapes give 0–36%. It still writes no more steps than it trained:
  0% on 3×6, 6×6 and 7×7, which need a sixth line.

Read [§6](#6-a-pipeline-for-foundations-training) for the training
pipeline this suggests, and [§7](#7-toward-a-publication) for the
claims, the experiments still needed, and what they cost.

## 1. Question

Does mastering simpler skills make a composite skill learnable sooner?
When it does, what has to be true of the data? And how far can a small
model go without writing intermediate steps?

## 2. Why the earlier pilot could not show composition

Ranked by how much each problem alone limits what the pilot could
measure. The evidence is in `experiments/symbolic_foundations/` on
`exp/symbolic-foundations`. The ladder in [§5.3](#53-diagnosis-ladder-what-each-factor-costs)
prices several of these problems on one task.

| # | problem | evidence in the earlier pilot | consequence |
|---|---|---|---|
| 1 | **Starved, memorisable data per skill** | The learnability screen trained each case on a fixed pool of 192 records, up to 270 epochs (REPORT §13). The matrix used 160 records per case (`train_tiny.py --n-per-case`). | The model memorises 192 examples of 3×2-digit multiplication and is then tested on unseen operands. "Not learnable" mostly means "192 examples". The reported train–test gaps of ≥ 0.87 are the symptom. |
| 2 | **Measured at the floor of the learning curve** | 900 steps × batch 64 shared by 56–81 cases, about 700–1000 samples per case. Mean exact scores were 0.06–0.11 in every arm (REPORT §4). | Arithmetic skills learn in a phase transition. Before it, every arm scores about 0, so no comparison has power. The quantity to measure is *when* the transition happens. |
| 3 | **The prerequisite graph followed a curriculum, not the computation** | `mul_large_scratch` needs one-digit × two-digit products and a single sum of several 3–4-digit numbers. Its listed prerequisites are `mul_as_add` (writing a product as repeated addition, used nowhere) and `add_100` (sums up to 100). | Dropping a "prerequisite" cannot slow a target that never uses it. The ablations tested edges that do not exist in the computation. |
| 4 | **No interface between drill and target** | Direct-answer targets (`mul_large`, `add_100`, …) never contain the intermediate values the drills produce. | A drill can only help if the target's gradient reaches the drill's circuit. With answer-only targets the model has to discover the decomposition by itself. This is the long-range-dependency trap described by Bai et al. 2025 and Abbe et al. 2024. |
| 5 | **Facts were held out like algorithms** | `held_out()` removed about 20% of times-table pairs (and of `add_small`, `div_*`, `powers_small`) from training, and tested on them (REPORT §9). | A lookup table cannot be generalised to facts the model was never shown. The base skill of multiplication could never be mastered on the test as defined, so everything built on it was capped. |
| 6 | **Formats hostile to left-to-right generation** | Answers written most-significant digit first, variable-width numbers, packed digits in arithmetic but spaced digits in copy drills. | Each leading output digit depends on every carry below it. Lee et al. 2023 show that writing the answer reversed alone makes addition far more sample-efficient. |
| 7 | **Surface variety mixed into the skill** | 4 languages × 6 header shapes × several clauses per case, loss on the answer only, learned absolute positions. | The model must first learn to find the operands at a varying offset, and only then the skill. Two problems are measured as one. |
| 8 | **Optimiser restarts confound the comparison** | Every `train()` call creates a new AdamW and a new one-cycle schedule. Every stage and every mastery round warms up again and anneals to zero. The shuffled run is two one-cycle halves. | Staged and shuffled arms differ in the number of learning-rate restarts as well as in order. |
| 9 | **Too little evaluation to see an effect** | 12–24 test records per case, 1–3 seeds. Exact accuracy moves in steps of 1/12. | An effect of ±0.05 sits inside noise of ±0.1. Test records cost nothing, so 512 per task is affordable. |
| 10 | **The transfer-to-text test was too small to answer** | 300 of 900 steps on drills, a 0.9M model, numbers written as digits in drills but as words in the corpus (REPORT §5). | At equal steps, any off-surface data costs at this scale. Recent work measures transfer as tokens-to-equal-loss at 10⁴–10⁶ times this compute (Hu et al. 2025; Jiang et al. 2026). |

Two smaller corrections. Teacher-forced exact match was listed as a
limitation, but for exact match it *is* greedy decoding: every token is
the argmax given a correct prefix exactly when greedy decoding writes
that prefix. And "size barely matters" (0.9M → 2.4M) was measured at
the floor (problems 1–2), so it says nothing about capacity.

## 3. The interface hypothesis

The earlier pilot asked "does learning A first make B faster?". The
literature and the pilot's own §15 point to a sharper question: **does
B's text give A's result a place to appear?**

- **H1, no interface.** Drills of the sub-skills, mixed in or mastered
  first, do not make a direct-answer composite learnable. Gradient
  descent does not find the decomposition from end-to-end answers.
- **H2, explicit interface.** When the target's trace is made of lines
  that *are* prerequisite records, written the same way, the target
  becomes learnable. Mastering the prerequisites first then helps only
  when the trace does not already teach them.
- **H3, internalisation.** A model that has mastered the trace can be
  moved to the direct answer by removing trace lines one stage at a
  time (Deng et al. 2024). The first stage that stalls marks the
  model's one-pass boundary.

H1 is the earlier pilot's negative result, restated with a mechanism.
H2 and H3 are the constructive part.

Outcome ([§5](#5-results)): H1 is **refuted** in its strong form. Drills
in the same notation make the direct answer 1.65× faster to learn,
though not reliably in every seed. H2 holds: the trace makes the target
easy, and then separate drills are redundant. H3 holds: internalisation
is the fastest and the only fully reliable route to the direct answer.

## 4. Setup

**Tasks** ([`tasks.py`](tasks.py), standard library only). Numbers are
written least-significant digit first and zero-padded to a fixed width,
so a digit's place is its position. 3×3 multiplication, `a = 137`,
`b = 582`, shown reversed:

```
fact    6*7=24                                            one-digit facts, all 100 trained
mul1    731*2=4720                                        n digits × one digit
add     472000+069010=432110                              (n+m)-digit addition
direct  731*285=#437970                                   the answer only
trace   731*285=731*2=4720;731*8=6901;731*5=5860;472000+069010=432110;432110+005860=437970;#437970
```

Every line of the trace is a `mul1` or `add` record in the same
notation. [`test_tasks.py`](test_tasks.py) checks this on generated
text, so the graph edge is verified rather than assumed. Internalisation
stage *k* removes the first *k* lines. Stage 5 is the direct answer.

**Model** ([`run.py`](run.py)). A GPT with 4 layers, width 128, 4
heads, learned absolute positions and 0.8M parameters, the size of the
earlier pilot. AdamW (lr 1e-3, betas 0.9/0.98, weight decay 0.1), 200
warmup steps, then a constant rate. One optimiser for the whole run:
phases do not restart the schedule. Batch 256, fresh records every
step. Loss on the output only.

**Arms.** Each arm is a list of phases. A phase trains a mixture until
its gate passes on held-out records, or until its step cap.
Prerequisite phases are gated at 95%, targets at 90%. After a drill
phase, 20% of each batch stays drills (replay).

| arm | phases |
|---|---|
| `direct` | the direct answer, from scratch |
| `mix_direct` | drills and the direct answer mixed from the first step |
| `drills_direct` | drills to mastery, then the direct answer |
| `trace` | the trace, from scratch |
| `drills_trace` | drills to mastery, then the trace |
| `scrambled_trace` | drills with answers passed through a fixed digit permutation (same text shape, no arithmetic), for as many steps as `drills_trace` needed, then the trace |
| `glue_trace` | copy and pick-a-digit to mastery, then the trace |
| `internalize` | the trace, then lines removed one stage at a time (10% of the previous stage kept), the last stage taking the rest of the budget |
| `internalize+drills` | drills to mastery first, then as `internalize` |

Long runs (`mul3x3_long`) use a 20,000-step budget and a 2,000-step
stage cap. The diagnosis ladder ([`ladder.py`](ladder.py)) uses a
byte-level vocabulary (so that template text can be read), a
6,000-step budget and 2 seeds.

**Metrics.** Exact match of the whole output on 512 held-out records
per task (operand pairs split by hash; facts are tested on recall),
every 250 steps, 3 seeds. Primary: steps to 90%, counted over all
phases (the compute view) and over the target phase only (the transfer
view).

## 5. Results

All numbers are generated by [`analyze.py`](analyze.py) into
[`results/summary.md`](results/summary.md) from the run logs in
`results/<tag>/`. "Steps to 90%" counts every step of a run, prerequisite
phases included, at batch 256. "± " is the standard deviation over the
seeds that reached the threshold.

### 5.1 With a trace, the target is easy and teaches its own prerequisites

![trace curves](img/trace_curves.svg)

| arm | steps to 90% | of which prerequisite | target phase |
|---|---:|---:|---:|
| `trace` from scratch | 583 ± 144 | 0 | 583 ± 144 |
| `drills_trace` | 2,167 ± 520 | 1,583 ± 382 | 583 ± 144 |
| `glue_trace` (copy, pick a digit) | 1,000 ± 250 | 250 | 750 ± 250 |
| `scrambled_trace` (matched steps) | 2,500 | 1,583 ± 382 | 917 ± 382 |

Every trace holds three `mul1` records and two `add` records. The
target therefore trains its prerequisites as it goes, and mastering
them separately first saves nothing: the target phase is the same 583
steps. Drills with wrong answers in the same text shape *cost* steps
(917, up to 1,250 in one seed). Format familiarity does not explain
any transfer here. This is also why the earlier pilot saw "dependents
barely suffer when prerequisites are dropped": a target that contains
its prerequisites does not need them separately.

### 5.2 The direct answer: three routes, one budget

![direct curves, 20k steps](img/direct_long.svg)

20,000-step budget, 3 seeds:

| route | steps to 90% | seeds reaching 90% | best accuracy per seed |
|---|---:|---:|---|
| from scratch (`direct`) | 18,375 ± 1,591 | 2 / 3 | 0.91, 0.92, 0.64 |
| drills mastered first (`drills_direct`) | 11,125 ± 177 | 2 / 3 | 0.93, 0.91, 0.76 |
| trace, then internalisation (`internalize`) | **8,417 ± 2,428** | **3 / 3** | 0.93, 0.90, 0.90 |

At an 8,000-step budget (also 3 seeds), from scratch gives best
accuracies of 0.18, 0.08 and 0.16. Drills first give 0.13, 0.67 and
0.65. Internalisation gives 0.92, 0.32 and 0.92; two seeds reach 90% at
7,250 steps. Mixing drills and target from the first step
(`mix_direct`, a quarter of each batch is the target) gives 0.05, 0.84
and 0.08: a seed lottery, not a schedule.

Three findings:

1. **Composition without an explicit interface exists.** Drills
   mastered in the same notation (least-significant digit first, fixed
   width) speed up the direct answer 1.65×, drill steps included. The
   earlier pilot's "the graph is mostly not confirmed" reflects its
   setup ([§2](#2-why-the-earlier-pilot-could-not-show-composition)),
   not a limit of the model.
2. **An explicit interface plus internalisation is faster and
   reliable.** Every internalisation seed reached 90%. The other two
   routes each left one seed in the 60–70% range at 20,000 steps.
3. **The direct answer is a phase transition.** Curves sit near zero
   and then rise over 1,000–3,000 steps. A comparison at one early
   checkpoint, as in the earlier pilot, compares the timing of that
   jump. It says nothing about whether the skill can be learned at all.

### 5.3 Diagnosis ladder: what each factor costs

![ladder](img/ladder.svg)

One factor of the working recipe changed at a time, 2 seeds,
6,000-step budget, byte-level vocabulary for all rungs:

| change from `ref` | steps to 90% | cost |
|---|---:|---:|
| none (`ref`: fine trace, least-significant digit first, fresh records, bare prompt) | 625 ± 177 | 1× |
| fixed pool of 2,048 unique records | 500 | ≈1× |
| fixed pool of 1,024 | 625 ± 177 | 1× |
| fixed pool of 512 | not reached: plateau at 0.84–0.88 | ∞ |
| fixed pool of 192 (the earlier screen's size) | not reached: best 1–2% | ∞ |
| most-significant digit first | 1,250 | 2× |
| coarse scratchpad (one digit of *a* times all of *b*, one sum at the end) | 750 | 1.2× |
| coarse + most-significant first (the earlier pilot's format) | 1,875 ± 177 | 3× |
| header and clause in 4 languages before the prompt | 1,250 | 2× |
| the same, with RoPE instead of absolute positions | 750 | 1.2× |
| all the earlier choices together (pool 192, coarse, MSB, templates, batch 64) | not reached: best 0% | ∞ |

The pool rungs locate the data threshold for this skill and model. 1,024
unique records generalise as well as an endless stream: each is seen
about 150 times by step 600. 512 records plateau below 90%, and 192
records are memorised and never generalise. A per-skill minimum of
unique examples is cheap to measure this way. It belongs in the
skill's metadata, next to its mastery test.

Format choices cost 1.2–3× each and multiply. Template noise mostly
costs through absolute positions: RoPE takes back most of it. The
factor that alone explains the earlier null result is data per skill.
With 192 examples of an algorithm, the model memorises and never
generalises, whatever the format.

### 5.4 The one-pass boundary, read from the stages

Steps each internalisation stage needed to reach 90% (6 runs: 3 at a
1,500-step stage cap, 3 at 2,000):

| stage | what the model must now do without writing it | steps |
|---|---|---|
| trace | nothing: every step is written | 500–1,000 |
| drop 1–3 | `A × d` for each digit `d` of `B`, in the head, then write the sums | 250–1,000 each |
| drop 4 | the first running sum too: two partial products added in one pass | 1,500–1,750 (below 90% at the 1,500 cap: 0.81–0.87) |
| direct | all three partial products and both sums in one pass | 2,500–6,000 |

For this 4-layer, 128-wide model, "n digits × one digit" is
comfortably one-pass. One extra sum is at the edge. The whole 3×3
product is reachable but takes most of the compute. Which stage a model
of a given size passes cheaply is the measurement to collect per skill
and size (the boundary map, next). It decides which corpus records
should carry a trace.

### 5.5 Boundary map: operand length × model size × route

Does a bigger model move the one-pass boundary, and how far does
internalisation move it? [`boundary.py`](boundary.py) trains n×n
multiplication for n = 2…5 on six models:

| model | layers | width | parameters |
|---|---:|---:|---:|
| L4d64 | 4 | 64 | 0.22M |
| L2d128 | 2 | 128 | 0.43M |
| L4d128 | 4 | 128 | 0.83M (the model above) |
| L8d128 | 8 | 128 | 1.62M |
| L16d128 | 16 | 128 | 3.20M |
| L4d256 | 4 | 256 | 3.23M |

L16d128 and L4d256 have the same size, one deep and one wide. Every
model gets three routes: `direct`, `trace` and `internalize`. The
reference L4d128 also gets `drills_direct`. The budget is 40,000 steps
(five times §5.2's), with a 2,000-step stage cap and 3 seeds; the rest
is as in [§4](#4-setup), including one learning rate for all sizes.
That is 228 runs, 46 GPU-hours: six RTX 3090s on vast.ai with four
runs each, 2 h 40 min, $2.65.

![Boundary grid](img/boundary_grid.svg)

All six models pooled (18 runs per cell; the per-model table is in
[`results/summary.md`](results/summary.md)):

| product | direct answer | trace, then internalised | with its trace |
|---|---|---|---|
| 2×2 | 18 of 18 | 18 of 18 | 18 of 18 |
| 3×3 | 10 of 18 | 16 of 18 | 18 of 18 |
| 4×4 | 0 of 18 (best 7%) | 1 of 18 (the others reach at most 42%) | 18 of 18 |
| 5×5 | 0 of 18 (best 0%) | 0 of 18 (best 2%) | 18 of 18 |

**A leak, closed.** The split holds a test pair `a*b` out of training,
but at first not its mirror `b*a`: for 95% of the 2×2 test pairs (577
of 608) the mirror was a training pair. Above 2×2 a model cannot
store its training pairs (a 3×3 table is about 19 Mbit, ten times
what 0.83M parameters hold), but a 2×2 answer could come from the
mirror. The 2×2 and 3×3 cells
were run again with both held out (114 runs, $0.65):

| product | route | test pair held out | its mirror held out too |
|---|---|---|---|
| 2×2 | direct answer | 18 of 18 | 17 of 18 |
| 2×2 | trace, then internalised | 18 of 18 | 18 of 18 |
| 2×2 | with its trace | 18 of 18 | 18 of 18 |
| 3×3 | direct answer | 10 of 18 | 6 of 18 |
| 3×3 | trace, then internalised | 16 of 18 | 17 of 18 |
| 3×3 | with its trace | 18 of 18 | 18 of 18 |

The direct 2×2 answer was a little faster with the leak (L2d128: 2,000
steps, then 3,750). Nothing else changes, and the gap at 3×3 between
internalising and the direct route widens. The rest of this section
quotes the first run; the second is in [`results/summary.md`](results/summary.md).

**With its trace, every model learns every size.** Median steps to
90% are 250–1,500. The 0.22M model writes 5×5 products in 1,500. This
holds token for token as well: a 5×5 trace record is 230 characters
against 23 for the direct one, so L4d128's 750 trace steps cost the
tokens of about 7,500 direct steps, and the direct route has not
started in 40,000. What fails at 4×4 is not the skill, it is doing it
without writing the steps.

**Without a trace, size does not move the boundary.** It sits between
3×3 and 4×4 for all six models: 15× more parameters, 8× more layers or
twice the width leave direct 4×4 at 1–7%. The larger models are not
even faster on 3×3: L4d256 needs a median 21,250 steps and L8d128
25,750–27,500 (2 of 3 seeds), against 13,250 for L4d128 (2 of 3). One learning rate
for every size may account for part of this.

**Internalisation moves it partly.**

- At 3×3 it reaches 90% in 16 runs of 18 against 10, faster in every
  model. The smallest model gets through 3×3 only this way: directly 0
  of 3 seeds (best 78%; 87% with the mirror held out), internalised 3
  of 3 (11,750 to 30,750 steps; a median of 26,250 with the mirror held
  out). This is the clearest unlock in the data, but an unlock within
  40,000 steps: the direct route comes close without reaching 90%.
- At 4×4 one L8d128 seed reaches 91% at 19,250 steps, and L16d128 ends
  at 41% and 20%. The mean best accuracy over the 18 runs is 16.5%
  against 2.8% direct. The outcome is close to all-or-nothing per seed
  (L8d128: 91%, 3%, 2%).
- At 5×5 no run passes 2%.

**Depth for internalising, width for the direct answer (a hint, at 3
seeds).** At the same 3.2M parameters, direct 3×3 goes to the wide
model (L4d256: 3 of 3, median 21,250; L16d128: 1 of 3). Internalising 4×4
goes to the deep ones (L16d128 best 42%, an L8d128 seed through,
L4d256 best 12%). Each trace line removed is one more step the model
must take inside a forward pass, and serial steps need layers.

**Drills first** (L4d128 only) agree with §5.2 at 3×3: 3 of 3 seeds
at a median 8,500 steps against 2 of 3 at 13,250. At 2×2 they cost
time (3,750 against 2,000, drill steps counted), and at 4×4 they do not help (best
7%).

![Steps to 90% by route, L4d128](img/boundary_routes.svg)

For a corpus aimed at models of this size, this means a product longer
than 3×3 should carry its trace: a 15× larger model does not replace
it. Internalisation gets the direct answer about one size past the
direct route, not further. The map covers 0.2–3.2M parameters only.
Deng et al. 2024 internalise 9×9 with GPT-2 Small (117M), so the
boundary does move somewhere above this range.

### 5.6 Thinking: how much, when, and how far

The trace is thinking written out, and the boundary map shows it as
the strong route. Three questions decide how to use it in a corpus.
[`thinking.py`](thinking.py) answers them on the same harness: 165
runs, 3 seeds each, 20,000 steps, on six RTX 3090s for $2.14.

**E1, how much of the trace must be written.** Each n×n product is
learned from scratch with only part of its trace: the calls `A*d=P`
only (then all partial products are summed in one pass), or the
running sums only (each partial product is first written as an operand
of a sum, so it is worked out in one pass).

![Thinking detail](img/thinking_detail.svg)

| product | answer only | the calls only | the sums only | every step |
|---|---|---|---|---|
| 3×3 | 6 of 18 | 18 of 18 | 18 of 18 | 18 of 18 |
| 4×4 | 0 of 18 | 14 of 18 | 18 of 18 | 18 of 18 |
| 5×5 | 0 of 18 | 0 of 18 (best 2%) | 18 of 18 | 18 of 18 |
| output, 5×5 | 11 characters | 86 | 143 | 218 |

The sums alone are learned as fast as the whole trace, in a median of
500–1,500 steps to 90% for every model and size (every run within
2,000), with 34–40% less output. Every model here multiplies a
5-digit number by a digit in one pass. What it cannot do in one pass
is add many numbers: four partial products mostly, five
never. So thinking can skip what a model does in one pass, and the
stages of §5.4 measure what that is.

**E2, thinking only where it is needed.** One model trains on 13
shapes n×m (n, m = 2…5); 2×4, 4×3 and 5×2 are held out. `always`
thinks on every shape, `never` on none, and `adaptive` only past 3×3
(n·m > 9), where the boundary map puts the one-pass limit. At the end
every shape is decoded greedily.

![Thinking choice](img/thinking_choice.svg)

| policy | right, small shapes | right, large shapes | right, held-out shapes | thinks: small / large | characters per answer |
|---|---|---|---|---|---|
| always | 100% | 96–99% | 0% | 100% / 100% | 117–123 |
| never | 35–51% | 1–2% | 1–19% | 0% / 0% | 8 |
| adaptive | 36–90% | 97–99% | 0–1% | 0–6% / 100% | 98–102 |

(ranges over the three models L4d64, L4d128, L8d128). The models learn
the choice exactly: they think on the large shapes and not on the small
ones. It does not pay here, though. The direct answers of the small
shapes are learned less well within the mixture than their traces (36%
for the smallest model), and they save only about a sixth of the
output, since small shapes have short traces anyway.

The held-out shapes are the surprise. Trained on 3×4, 4×2 and 4×4, the
`always` model gets 0% on 4×3. It goes wrong on the first line: it
writes four calls, as for 4×4, or copies the 5-digit operand of 5×2 as
6 digits. It has learned a template per shape, not the procedure.

**E3, thinking on longer numbers.** Traces of n, m = 2…4, tested on
5×5, 6×6, 3×6 and 6×3, with five position schemes: learned absolute,
rotary, none, and rotary or none with each digit's place in its number
(an Abacus-style embedding, trained with random shifts so that larger
places are seen).

| model | seen 4×4 | 5×5, 6×6, 3×6 | 6×3 |
|---|---|---|---|
| L4d128, every scheme | 82–100% | 0% | 0% |
| L8d128, every scheme | 66–100% | 0% | 0%, but 6% (best seed 17%) with no positions and digit places |

In 89–100% of the failures the first wrong line is a call, where the
longer operand is copied.

**What this means for thinking in a corpus.** Thinking makes every
size learnable fast, and it need only cover the steps the model cannot
take in one pass. A model can also learn when to think. But at this
scale it learns thinking per shape: it does not carry a trace to a
shape between trained ones, nor to longer numbers, whatever the
position scheme. A corpus has to show thinking for every shape a model
should handle, or the trace has to stop depending on the shape. E4
tests the two changes that could make it stop.

**E4, many shapes at once.** One L8d128 trains on 22 shapes (n, m =
1…5 except 4×3, 2×5 and 5×3) for 20,000 steps. Three traces: every
step; the same without operand copies (`*6=8541` for `342*6=8541`);
the sums only. Three position schemes: rotary; rotary with digit
places; no position embedding with digit places. Greedy decoding on
two trained shapes, the three held out and four longer ones. 27 runs,
3 seeds, seven RTX 3090s, $1.51.

![Thinking on many shapes](img/thinking_shapes.svg)

Whole outputs right, mean of 3 seeds (the per-seed range is in
[`results/summary.md`](results/summary.md)):

| trace | positions | 3×3, 5×5 (trained) | 4×3, 2×5, 5×3 (held out) | 6×3 | 6×6, 7×7, 3×6 |
|---|---|---|---|---:|---:|
| every step | rotary | 100%, 94% | 12%, 0%, 0% | 0% | 0% |
| every step | rotary + digit places | 100%, 97% | 3%, 0%, 0% | 0% | 0% |
| every step | no positions + digit places | 100%, 100% | **100%, 100%, 100%** | **98%** | 0% |
| no operand copies | rotary | 100%, 100% | 7%, 0%, 0% | 0% | 0% |
| no operand copies | rotary + digit places | 99%, 75% | 5%, 1%, 7% | 0% | 0% |
| no operand copies | no positions + digit places | 100%, 98% | 99%, 100%, 90% | 58% | 0% |
| the sums only | rotary | 100%, 99% | 69%, 43%, 60% | 31% | 0% |
| the sums only | rotary + digit places | 100%, 98% | 33%, 5%, 4% | 5% | 0% |
| the sums only | no positions + digit places | 100%, 97% | 96%, 100%, 50% | 16% | 0% |

Four findings:

1. **Thinking becomes a procedure when positions come from the
   numbers.** With no position embedding and each digit's place in its
   number, the full trace is right on every unseen shape in every seed,
   and on a first number one digit longer than any trained (6×3) in
   96–100%. The same data with rotary positions gives 0–36% on the
   unseen shapes, with or without digit places, so many shapes alone
   are not enough. Whether digit places with few shapes would carry to
   a shape in between is untested: E3 used them on 9 shapes but tested
   only longer ones.
2. **Copying the operand was not the obstacle.** The trace without
   operand copies does no better (90–100% on the unseen shapes, 58% on
   6×3). E3's failures on call lines come from the shapes it tested:
   three of its four longer shapes need more calls than it trained
   (finding 3).
3. **A longer number, yes; more steps, no.** Every arm gets 0% on 3×6,
   6×6 and 7×7, which need a sixth call where training had at most
   five. In every seed's example of 3×6 the model writes five calls
   and goes on to the sums. On 6×6 and 7×7 the examples also copy the
   operand a digit short or stop the calls early. The model extends
   the length of a number it already handles, not the number of lines.
4. **The sums-only trace carries less far.** It is as fast to learn
   (E1), but on unseen shapes it is right 50–100% with no positions and
   at most 69% with rotary ones.

**What this means for thinking in a corpus.** Thinking can be learned
as a procedure that carries to unseen shapes, if numbers carry
digit-place positions instead of absolute or rotary ones and training
covers many shapes, from one digit up. A corpus should show thinking
for every number of steps it means to teach: here a model writes no
more lines than it was shown.

### 5.7 The earlier conclusions, revisited

| earlier conclusion | revisited |
|---|---|
| Staged ≈ shuffled | Not testable at the floor. Here, mixing drills and target from the first step is a seed lottery (0.05, 0.84, 0.08 at 8,000 steps). Drills first are steadier (0.13, 0.67, 0.65) but not decisively better at 3 seeds. The staged schedule that clearly wins is internalisation. |
| The dependency graph is mostly not confirmed | The tested edges did not exist in the computation. An edge in the same notation (drills → direct) exists: 1.65×. A trace makes the edge redundant because the target contains it. |
| Large multiplication is out of reach at minute scale, direct or scratchpad | With a trace, 583 steps (under a minute). Direct, 8,417 steps through internalisation (about 3 minutes on a free laptop GPU). |
| The scratchpad does not transfer to the direct answer | It does when the scratchpad is removed in stages instead of being swapped for the direct format in one go. |

## 6. A pipeline for foundations training

What the results suggest for a minimal, efficient curriculum. Each
point is tied to a finding above or in the cited work.

1. **The skill graph is the computation graph, verified on text.** A
   composite skill is defined by its trace. Its prerequisites are the
   skills whose records appear as lines of that trace. A test parses
   every trace line as a prerequisite record ([`test_tasks.py`](test_tasks.py)),
   so an edge exists only if the text uses it. This replaces the
   earlier hand-drawn levels.
2. **Facts and algorithms are different kinds of skill.** Facts (the
   times table, digit sums, a character's bytes) are trained in full
   and tested on recall. Algorithms are tested on held-out inputs and
   on longer inputs.
3. **A canonical layer first, the surface after.** A skill is learned
   in one fixed notation (here least-significant digit first,
   fixed width). Natural-language framing in four languages, headers
   and chat shapes come afterwards, as a separate measured layer with
   replay of the canonical form. Conversion to the usual
   most-significant-first writing is itself a small skill (reverse),
   so the earlier L0 drills get a real job.
4. **Mastery-gated progression with replay.** A skill enters the mix
   when its prerequisites pass their gates, and leaves the main mix
   when it passes its own. A small replay share keeps it from being
   forgotten (the earlier pilot saw pure sequential training collapse).
   Steps go where a test says a skill is missing, not by a fixed
   number of epochs.
5. **Thinking first; internalisation as the measuring tool.** A trace
   (thinking) makes every size learnable fast (§5.5). Internalisation
   removes trace lines stage by stage, each stage gated, and the last
   stage a model passes at a given size is its one-pass boundary. That
   boundary decides what thinking may skip (a model that multiplies by
   a digit in one pass needs only the sums, §5.6) and which records
   need no thinking at all.
6. **Thinking over many shapes, with digit-place positions.** With
   learned or rotary positions a model learns a trace per shape. With
   no position embedding and each digit's place in its number, and
   22 shapes from one digit up, it carries the trace to unseen shapes
   and to a longer first number (§5.6, E4). It does not write more
   lines than it was shown, so thinking records have to cover every
   number of steps a corpus means to teach.
7. **Fresh records, big held-out tests, steps-to-threshold.** Training
   draws from generators, not from small pools. Where a skill's universe
   is small, its minimum number of unique examples is measured (here
   between 512 and 1,024 for 3×3 multiplication) and kept as metadata. Each gate is a
   512-record held-out test. Every comparison is reported in steps to
   a threshold, with seeds, and with a matched scrambled control where
   transfer is claimed.

## 7. Toward a publication

**What is publishable now, honestly stated.** The pieces are known
separately: format effects (Lee et al. 2023), scratchpads (Nye et al.
2021), the globality barrier (Abbe et al. 2024), stepwise
internalisation (Deng et al. 2024), skill graphs for data selection
(Chen et al. 2023). What is new here is the controlled comparison in
one harness: separate drills against interface-aligned traces against
internalisation, measured in steps-to-mastery at the tiny scale where
a sweep takes minutes. On one family it already shows a clear order:
from scratch 1×, drills first 1.65×, trace then internalisation 2.2×
and reliable. Prerequisites become redundant once the target's text
contains them, and scrambled prerequisites slow learning. Add the
diagnosis ladder, which prices format, data and surface choices, and a
text-verified skill graph, and that is a workshop paper or a solid
arXiv report. The boundary map adds a measured result of its own: from
0.2M to 3.2M parameters, size does not move the one-pass boundary, a
trace removes it, and internalisation moves it by about one operand
digit. One family and 3 seeds are not enough for a main-track paper.

**What would make it a stronger paper:**

1. *Several families, not one.* Multiplication, long division, base
   conversion, comparison and sorting, bracket depth, each with a
   verified trace graph. The claim "the interface decides transfer"
   needs more than one family behind it.
2. *A wider boundary map.* Done for 0.2–3.2M parameters and 2×2 to
   5×5 ([§5.5](#55-boundary-map-operand-length--model-size--route)).
   Still open: models of 12M and more (where Deng et al.'s result says
   the boundary must start to move), 6×6, a learning rate tuned per
   size, and more seeds near the boundary, where outcomes are
   all-or-nothing per seed.
3. *Effective data transferred* (Hernandez et al. 2021). Express each
   prerequisite's value as the number of target examples it is worth.
   That is the standard transfer measure, and it makes the graph's edge
   weights a quantity rather than a yes/no.
4. *Transfer to text.* Done at `qwen3-s` scale in
   [`training/foundations`](../../training/foundations/README.md)
   (PRs #315 and #323): five arms, 3 seeds each, measured as effective
   natural data. The symbolic records bring no transfer to natural
   text. Mixed in at 0.87% they are neutral; at 5% they cost about
   twice their share; read first until learned they are the worst arm.
   What remains open is text in the corpus's own notation, so that
   the interface hypothesis can apply.
5. *Thinking that generalises across shapes.* Partly done (§5.6, E4):
   with no position embedding, digit places and 22 shapes, thinking
   carries to every unseen shape between trained ones and to a longer
   first number. Still open: more lines than trained (a sixth call),
   both numbers longer, and whether the same holds for other families
   (division, base conversion) and for the model sizes of §5.5.

**Compute.** The boundary map took 46 GPU-hours on RTX 3090s for
$2.65, launched with `training/cloud` command runs; the mirror check
$0.65, the thinking experiments E1–E3 $2.14 and E4 $1.51. Items 1 and 3 are
of the same order: a few dollars each.

## 8. Literature

Verified on arxiv.org. Findings are paraphrased from the abstracts.

| arXiv | paper | relevance |
|---|---|---|
| 2510.00184 | Bai et al. 2025, *Why Can't Transformers Learn Multiplication? Reverse-Engineering Reveals Long-Range Dependency Pitfalls* | Standard fine-tuning stalls without the long-range dependencies multiplication needs. Implicit CoT builds them. An auxiliary running-sum loss also fixes a small model (H1, H3). |
| 2406.06467 | Abbe et al. 2024, *How Far Can Transformers Reason? The Globality Barrier and Inductive Scratchpad* | High-globality targets are not learned efficiently. Only scratchpads that carry the task's structure remove the barrier (H1, H2). |
| 2305.18654 | Dziri et al. 2023, *Faith and Fate: Limits of Transformers on Compositionality* | Direct-answer models match subgraphs of seen computations instead of composing (H1). |
| 2601.22510 | Zhao et al. 2026, *Shattered Compositionality* | Arithmetic sub-skills are acquired out of order or in parallel. Scratchpad supervision alone does not fix it (qualifies H2). |
| 2610.09003 | Kasliwal 2026, *Algorithmic Scratchpads and Curriculum Staging for Arithmetic Reasoning in Tiny Transformers* | A staged curriculum with scratchpads helps division. Multiplication fails when one scratchpad step sums many terms: the earlier pilot's failure (single-author preprint). |
| 2311.12997 | Ramesh et al. 2023, *Compositional Capabilities of Autoregressive Transformers* | Composition emerges from modest data. Writing out intermediate results generalises better than answer-only (H2). |
| 2112.00114 | Nye et al. 2021, *Show Your Work: Scratchpads* | Intermediate steps make multi-step computation learnable (H2). |
| 2307.03381 | Lee et al. 2023, *Teaching Arithmetic to Small Transformers* | Format and step-by-step data change sample efficiency sharply in from-scratch small models. |
| 2405.14838 | Deng et al. 2024, *From Explicit CoT to Implicit CoT: Learning to Internalize CoT Step by Step* | Removing CoT tokens progressively lets GPT-2 Small reach 99% on 9×9 multiplication, where plain training fails beyond 4×4 (H3). |
| 2311.14737 | Shen et al. 2023, *Positional Description Matters for Transformers Arithmetic* | Position encoding and format dominate arithmetic results. |
| 2405.17399 | McLeish et al. 2024, *Transformers Can Do Arithmetic with the Right Embeddings* | Per-digit position embeddings: addition generalises from 20 to 100 digits. |
| 2405.20671 | Cho et al. 2024, *Position Coupling* | Digits of equal significance share a position: addition generalises from 30 to 200 digits. |
| 2306.15400 | Jelassi et al. 2023, *Length Generalization in Arithmetic Transformers* | Relative positions suffice for addition. Multiplication needs a few long examples (priming). |
| 2310.16028 | Zhou et al. 2023, *What Algorithms can Transformers Learn?* | Length generalisation is likely when a short RASP program solves the task. |
| 2307.14430 | Chen et al. 2023, *Skill-it!* | Skills have a measurable prerequisite order. Online sampling by that graph beats random sampling (H5). |
| 2306.16921 | Abbe et al. 2023, *Provable Advantage of Curriculum Learning on Parity Targets with Mixed Inputs* | A curriculum is provably faster for hard parity targets. |
| 2410.05464 | Panigrahi et al. 2024, *Progressive distillation induces an implicit curriculum* | Intermediate teacher checkpoints speed a student up through an implicit curriculum. |
| 2410.07041 | Charton & Kempe 2024, *Emergent properties with repeated examples* | At a fixed budget, repeating a small set can beat single-use data on algorithmic tasks: the pool size is a parameter to tune, not to minimise. |
| 2502.19249 | Hu et al. 2025, *Between Circuits and Chomsky* | Pre-pretraining on hierarchical formal languages reaches the same language loss with about a third fewer tokens. |
| 2601.21725 | Jiang et al. 2026, *Procedural Pretraining* | 0.1–0.3% procedural data before text, code or math reaches the same loss with 55–86% of the data. |
| 2102.01293 | Hernandez et al. 2021, *Scaling Laws for Transfer* | Defines effective data transferred. |
| 2502.01612 | Lee et al. 2025, *Self-Improving Transformers* | Self-generated, filtered harder examples extend addition from 10 to 100 digits. |

## 9. Reproduce

```bash
export PYTHONPATH=. PYTHONIOENCODING=utf-8
python -m unittest experiments.skill_unlock.test_tasks
python -m experiments.skill_unlock.tasks                       # example records
python -m experiments.skill_unlock.run --arm trace --verbose   # one arm, about 30 s on a laptop GPU
python -m experiments.skill_unlock.sweep --tag mul3x3 --arms trace,direct,internalize,drills_direct,mix_direct,drills_trace,scrambled_trace,glue_trace,internalize+drills --seeds 0,1,2 -- --budget 8000 --stage-cap 1500
python -m experiments.skill_unlock.sweep --tag mul3x3_long --arms direct,drills_direct,internalize --seeds 0,1,2 -- --budget 20000 --stage-cap 2000
python -m experiments.skill_unlock.ladder --seeds 0,1
python -m experiments.skill_unlock.boundary --list             # the boundary grid: 228 runs and their estimated seconds
python -m experiments.skill_unlock.boundary --jobs 4           # all of it on one GPU (about 11 h on a 3090)
python -m training.cloud up experiments/skill_unlock/cloud-boundary.yml   # or six vast.ai machines, 2 h 40 min
python -m training.cloud up experiments/skill_unlock/cloud-boundary-mirror.yml  # 2x2 and 3x3, the mirror held out too
python -m experiments.skill_unlock.thinking --list             # E1-E3: 165 runs
python -m training.cloud up experiments/skill_unlock/cloud-thinking.yml   # on six vast.ai machines, about 2 h
python -m training.cloud up experiments/skill_unlock/cloud-thinking-shapes.yml  # E4: 27 runs on seven machines, about 1 h 20 min
python -m experiments.skill_unlock.analyze                     # results/summary.md and img/*.svg
```

The boundary grid is split into shards by estimated time
(`--shards 6 --shard i`). [`cloud-probe.yml`](cloud-probe.yml) measured
the step times it plans with: one, four and eight runs at once on an
RTX 3090. Four at once gave 2–3 times the throughput of one, and eight
no more than four. Its logs are in `results/boundary/logs/`.

Runs write one JSON each to `results/<tag>/` and are skipped when the
file exists. Each run is its own process: twice a run died with a CUDA
"illegal memory access" while other jobs shared the laptop GPU, and
it was run again (`results/logs/`). Timings before §5.5 come from an
RTX A2000 laptop GPU, part of the time shared with other jobs; the
boundary map ran on RTX 3090s, four runs per GPU: compare steps, not
seconds. GPU kernels are not bit-deterministic, so a rerun of the
same seed can differ by a checkpoint or two.
