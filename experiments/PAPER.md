# Composite symbolic skills in small transformers: what makes them learnable, and a method to train them

*Draft, 2026-12-18. Every number comes from the result JSONs, through
each experiment's `analyze.py` or
[`paper_numbers.py`](paper_numbers.py) (§9). Plan, rules
and findings: [README](README.md). A Ukrainian version is
[PAPER.uk.md](PAPER.uk.md).*

## Abstract

We study how small decoder-only transformers (0.2–3.3M parameters),
trained from scratch, learn composite symbolic skills, and turn the
answers into a training method. The benchmark has 81 skills on five
levels, from copying and counting through arithmetic, bases, brackets
and progressions to rings and Collatz steps, with a prerequisite graph
of 118 edges, and a multiplication family whose operand length is a
dial. We ask what makes a skill learnable, how much data and which
format it needs, whether prerequisites transfer, how many skills can
share one model, what length and shape generalisation needs, and how
model size trades against written steps. Trained alone on fresh
generated records with one fixed prompt, a 0.86M-parameter model
learns 67 of the 81 skills to 90% held-out exact match, the median
skill in 500 steps. Thirteen of the other fourteen compute through
several serial steps; the fourteenth has an output its prompt does not
decide. Written steps whose every line is a fact the model learns
alone teach ten of the thirteen, but only where those lines recur in
training; with a decidable prompt and wider generators, 80 of the 81
skills are learned. Prerequisites help as lines of the target's written
steps, not as drills trained first: drills unlock none of the thirteen
multi-step skills, and where they speed a target up, drills with
scrambled answers in the same text shape do much of it. One model
trained on all 81 skills passes the most with a uniform mix (50 at
0.86M parameters, 52.7 at 3.29M); schedules that take data off
mastered skills master more of them sooner and then lose a third.
Between 0.22M and 3.2M parameters, size does not change what a model
multiplies without writing steps (the direct 4×4 product: 0 of 18
runs), while written steps make 5×5 products learnable at every size
within 1,750 steps. Written steps carry to unseen shapes only with no
position embedding, an embedding of each digit's place in its number,
and many trained shapes, and never to more steps than training showed.
Symbolic records do not make natural text learn faster at 8.9M
parameters. Most single findings confirm known work. What is new is a
controlled measurement of them together, on one benchmark and at this
scale, about 1,900 runs for about $18 of rented GPU time, and the
contrast between prerequisites as drills and as written steps, tested
against a scrambled control across the whole catalogue.

## 1. Introduction

A model of limited size should get as much ability as it can from its
parameters and its training steps. Symbolic skills are a cheap place
to study how. Their answers can be computed, their test sets can be
made of problems never trained on, and a run of a sub-million-parameter
model takes minutes. Many of them are composite: long multiplication
uses one-digit products and column sums, long division uses
subtraction and the times table, an expression with brackets uses all
of arithmetic. If a model that knows the parts learned the whole
sooner, a curriculum of small skills would make large ones cheap. If
it does not, the data must carry the composition in some other way.
Either way the answer decides how to build training data for small
models: how many records each skill needs, in which format, in which
order, and when the model must write its steps.

The 81 skills studied here, with their generators and prerequisite
graph, were written for an earlier internal exploration of the same
question; we reuse those task definitions unchanged, and none of its
training setup or measurements.

We ask six questions:

- **RQ1.** What makes a composite symbolic skill learnable by a small
  transformer? (§6.1)
- **RQ2.** How much data and what format does each skill need? (§6.2)
- **RQ3.** Do prerequisite skills transfer to the skills built on
  them, and how? (§6.3)
- **RQ4.** How should many skills share one model? (§6.4)
- **RQ5.** What does generalisation to longer inputs and unseen shapes
  need? (§6.5)
- **RQ6.** How do model size and written steps trade off? (§6.6)

A seventh, secondary question is whether symbolic records help a
model learn natural text (§6.7).

The answers rest on a training method of six parts (§4): fresh
generated records; a split by a sorted canonical key with a mirror
control; a check that every prompt decides the shape of its output;
written steps made of fact lines that recur in training; steps to 90%
held-out exact match as the measure; and a uniform mix of skills sized
by the data each skill needs. Each part is tested against a controlled
alternative.

### Contributions

We checked each claim against the literature (§2). There is no new
architecture, algorithm or theory here: the contribution is
empirical, and most single findings confirm known work.

**New, to our knowledge:**

1. **A learnability map of a composite-skill catalogue at a fixed
   small size.** Steps to 90% held-out exact match for 81 skills, in
   three surface forms and three seeds (729 runs, §6.1), with every
   failure traced to one of three causes: computation through several
   serial steps within one pass or one line, an output the prompt does not decide, or
   a written step that no training record shows. Benchmarks of
   algorithmic tasks such as Delétang et al. (2022) compare
   architectures on length generalisation; we know of none that
   reports steps to mastery for a catalogue of composite skills under
   1M parameters.
2. **Where prerequisites transfer, against a scrambled control.** The
   same sub-skill records as drills trained first, as drills mixed in,
   and as lines of the target's written steps, each against drills
   with scrambled answers for the same number of steps (§6.3). On
   multiplication, drills before a written trace save nothing, while
   drills before the direct answer make it 1.65× faster. Across 76
   catalogue targets, drills first unlock none of the 13 multi-step
   skills, and in 9 of the 31 targets with room to gain, scrambled
   drills alone cut the target's own steps by a fifth or more.
   Prerequisite-ordered sampling is reported to help in Skill-it (Chen
   et al. 2023), and a mix of easier versions of the same task in Wang
   et al. (2025); our result separates the sub-skill as text inside
   the target from the sub-skill trained beside it.

**Confirms known work:**

3. Written intermediate steps make serial computation learnable (Nye
   et al. 2021; Wies et al. 2022; Abbe et al. 2024; Ramesh et al.
   2023), and they help only where the steps are supported locally by
   the training data (Prystawski et al. 2023). Here: ten of thirteen
   multi-step skills learned with steps, and the failures of the rest
   traced to steps no training record shows (§6.1).
4. Notation sets sample efficiency: least-significant digit first and
   fine-grained steps (Lee et al. 2023; Shen et al. 2023). Here priced
   one factor at a time (§6.2).
5. A small fixed pool of an algorithm's examples is memorised rather
   than generalised (Power et al. 2022); repetition of a large enough
   pool costs nothing (Charton & Kempe 2024). Here: 192 unique records
   never generalise, 1,024 match fresh records (§6.2).
6. Stepwise internalisation reaches the direct answer sooner and more
   reliably than direct training, and direct multiplication stops near
   4×4 digits (Deng et al. 2024; Bai et al. 2025). Here: 2.2× faster on
   3×3, and the 4×4 limit holds from 0.22M to 3.2M parameters (§6.3,
   §6.6).
7. Curricula gain little over random order at a standard budget (Wu
   et al. 2020), and a task whose data is reduced is forgotten
   (McCloskey & Cohen 1989). Here: four schedules for 81 skills in one
   model (§6.4).
8. Position encoding decides length generalisation (Kazemnejad et al.
   2023; McLeish et al. 2024; Cho et al. 2024a), and fine-tuned
   scratchpads do not extend to more steps than trained (Anil et al.
   2022). Here: with no position embedding and digit places, written
   steps carry to unseen shapes; no setting writes more steps (§6.5).
   Cho et al. (2024b) do reach more operands with coupled positions and
   a task-specific scratchpad, which we did not test.
9. A model follows a taught rule for when to write its steps, as large
   models are trained to (Fang et al. 2025). At these sizes it does not
   pay (§6.6).
10. Steps to a threshold, with every phase counted, is
    time-to-accuracy (Coleman et al. 2017) in optimiser steps; a split
    that lets a test problem's mirror into training inflates results,
    as leakage does elsewhere (Kapoor & Narayanan 2022).

**New only in this setting:**

11. Between 0.22M and 3.2M parameters, 2 to 16 layers and widths 64
    to 256, size does not move what a model multiplies in one pass; a
    written trace removes the limit at every size, and internalisation
    moves it by about one operand digit (§6.6). The 4×4 limit of
    direct training is known at 117M (Deng et al. 2024); the map below
    4M parameters is ours.
12. In one model with 81 skills, a uniform mix passes the most; gating
    mastered skills down to a 20% replay share loses 21–25 of them; no
    share kept for mastered skills ends above the uniform mix (§6.4).
13. Two checks on generated data before a run, each with a measured
    failure it caught: that every line of the written steps recurs in
    training, and that every prompt decides its output's shape (§4).
    Their principles are known: steps must be locally supported
    (Prystawski et al. 2023), and an output the input does not
    determine sets an error floor no model can pass.
14. Symbolic records mixed into or read before a natural corpus do not
    make an 8.9M model learn the natural text faster (§6.7). Pretraining
    on formal or procedural data saves natural data at larger scale
    (Hu et al. 2025; Jiang et al. 2026).

## 2. Related work

**Written steps and why they help.** Writing intermediate steps makes
multi-step computation learnable (Nye et al. 2021), and prompting large
models with worked steps improves arithmetic and symbolic reasoning
(Wei et al. 2022). Theory explains why: intermediate steps raise what a
fixed-depth transformer can compute (Merrill & Sabharwal 2023); a task
that is not learnable from its end-to-end answers becomes learnable
when it is decomposed into simple sub-tasks that are supervised (Wies
et al. 2022); and targets of high globality are not learned efficiently
unless a scratchpad breaks the globality at each step (Abbe et al.
2024). Step-by-step reasoning helps when the training data is local,
so that each step's variables are seen together in training
(Prystawski et al. 2023). Autoregressive transformers compose learned
functions better when they write intermediate outputs (Ramesh et al.
2023). Without steps, models match subgraphs of computations they have
seen instead of composing (Dziri et al. 2023), and arithmetic
sub-skills are acquired in reverse order or in parallel, which a
scratchpad alone does not fix (Zhao et al. 2026). For small models
trained from scratch, data format and step-by-step data change sample
efficiency sharply (Lee et al. 2023). In a model of 10.6M
non-embedding parameters, a long-division scratchpad in a staged
curriculum helps division, while multiplication stays hard where one
step sums up to nine terms (Kasliwal 2026, a single-author preprint). Our
written steps follow this line with one constraint: each line is a
record of a skill the model learns alone, in the same notation. That
makes "does the target use its prerequisites?" a property of the text
that a test can check.

**Internalisation.** A model can learn to answer without writing its
steps by distilling a teacher that writes them (Deng et al. 2023), by
removing the written steps a few at a time while training (Deng et al.
2024), or by reasoning in continuous hidden states (Hao et al. 2024).
Stepwise internalisation lets GPT-2 Small (117M parameters) reach 99%
on 9×9 multiplication, where standard training fails beyond 4×4 (Deng
et al. 2024). Reverse-engineering such a model shows that
multiplication needs long-range dependencies that plain training does
not find, and an auxiliary loss that predicts the running sum lets a
model learn it (Bai et al. 2025). We use internalisation both as a
route to the direct answer and as a measuring tool: the stage that
stalls marks what a model computes in one forward pass.

**Positions and length generalisation.** Position encoding and format
dominate arithmetic results (Shen et al. 2023). Relative positions
suffice for addition, and multiplication needs a few long examples
(Jelassi et al. 2023). Length generalisation can be reached with the
right format and positions, but it varies across seeds (Zhou et al.
2024). An embedding of each digit's place in its number (Abacus,
McLeish et al. 2024) or a position shared by digits of equal
significance (position coupling, Cho et al. 2024a) lets addition
generalise far beyond the trained length; with a task-specific
scratchpad and multi-level position coupling, models also generalise
to more operands in addition and to longer operands in multiplication
(Cho et al. 2024b). Causal
transformers learn positions with no position embedding (Haviv et al.
2022) and then generalise to longer inputs better than with rotary
(Su et al. 2021) or ALiBi positions (Kazemnejad et al. 2023).
Fine-tuned scratchpads do not by themselves generalise to longer
problems (Anil et al. 2022). Benchmarks of algorithmic tasks, such as
the Chomsky-hierarchy suite (Delétang et al. 2022), test length
generalisation across architectures. We test learned, rotary and no
positions, with and without digit places, on a multi-line trace: the
question is a procedure carried to unseen shapes and lengths.

**Data, curricula and mixing.** A small fixed dataset of an algorithmic
task is first memorised, and the smaller the dataset, the longer the
optimisation before it generalises (Power et al. 2022); repeating a small set of
examples can still beat single-use data at a fixed budget (Charton &
Kempe 2024). Curricula order data from easy to hard (Bengio et al.
2009); on standard benchmarks they gain little over random order except
under a tight budget or noisy labels (Wu et al. 2020). A curriculum is
provably faster on hard parity targets (Abbe et al. 2023), and k-fold
composition is learned efficiently from a staged curriculum or a mix of
easier compositions, while a statistical-query bound shows that the
hardest compositions alone need exponentially many samples (Wang et
al. 2025). Choosing the next task by
learning progress, the rate at which its score rises, can halve
training time (Graves et al. 2017) and matches hand-made curricula
(Matiisen et al. 2017). Skills have a measurable prerequisite order,
and sampling along that graph beats random sampling (Skill-it, Chen et
al. 2023); domain weights tuned on a small proxy speed up pretraining
(DoReMi, Xie et al. 2023). Pairing a hard task with an easy one that
shares its computational primitives lowers the smallest model size at
which the hard task is learned (Both et al. 2025).
Data taken away from a learned task is forgotten (McCloskey & Cohen
1989), and replay of earlier data limits this (Rolnick et al. 2018).
Skills are often learned in a jump after hidden progress (Barak et al.
2022), so a score at one early step says little.

**Transfer from formal data to language.** Structured non-linguistic
data such as music or code transfers some structure to language models
(Papadimitriou & Jurafsky 2020). Pretraining on hierarchical formal
languages before natural language reaches the same loss with a third
fewer tokens (Hu et al. 2025), and 0.1–0.3% procedural data placed
first reaches the same loss with 55–86% of the natural, code or math
data (Jiang et al. 2026). Both measure transfer as data saved, the
effective data transferred of Hernandez et al. (2021).

**Evaluation hygiene.** Leakage between training and test data is a
common cause of inflated results in machine-learning-based science
(Kapoor & Narayanan 2022). Time to a target accuracy is an established
end-to-end measure of training efficiency (Coleman et al. 2017).

## 3. The benchmark

The benchmark has two parts: a catalogue of 81 skills for breadth, and
a multiplication family for depth, where operand length and the format
of the steps can be varied one at a time.

### 3.1 The catalogue: 81 skills on five levels

Every skill is a generator of problems, a text template and a validator
that recomputes the answer from the record's own text
([`cases.py`](catalogue/cases.py), [`strings.yaml`](catalogue/strings.yaml)).

| level | skills | what they do |
|---|---:|---|
| L0 | 27 | copy in eleven layouts, reverse, count, find and index symbols, insert, delete, replace, swap, a character's bytes |
| L1 | 19 | small sums and differences, comparison, the times table, bracket depth and balance, cyclic successors, inserting by a rule |
| L2 | 20 | division and remainder, binary, octal and hexadecimal, powers, primes, partitions, sorting, digit sums and products |
| L3 | 11 | column addition and subtraction, large products, expressions with precedence or brackets, bits and byte shifts, progressions, gcd |
| L4 | 4 | positions on a ring after one move or several, factorials, Collatz steps |

**Prerequisite graph.** Every skill except five basic copy skills lists
the skills it builds on: 76 skills, joined by 118 edges. The graph
was drawn by hand from what each skill seems to need; §6.3 tests
whether its edges carry transfer.

**Facts and algorithms.** A skill whose generator yields at most 150
distinct problems in 3,000 draws is a fact table (14 skills, such as
the times table and the first primes); its problems are trained in full
and tested on recall. The other 67 are algorithms, tested on problems
never trained on.

**Written steps.** Six skills write their steps as part of the answer
(column addition and subtraction, large products by partial products,
division steps, binary by repeated halving, powers). For fourteen
skills that write only the result, and for `div_steps`, whose original
first line guesses the quotient, we wrote step formats
([`traces.py`](catalogue/traces.py)) whose every line is a fact the
model learns alone: a one-digit product, a sum, a
long-division step with a two-digit dividend, a halving, a subtraction
of the ring's size. Long division of 248 by 8, for example:

```
248//8   →   24//8=3 r0 ; 8//8=1 r0 ; 248//8=31
```

A check recomputes every line of every generated trace.

**Three surface forms.** `canonical` uses one English frame and clause
per skill and no header, so each skill has one fixed prompt. `lsb` is
the same with every number written least-significant digit first, in
the prompt and the answer. `surface` draws one of four languages
(English, Spanish, Polish, Ukrainian), one of six headers (among them
chat templates) and one of several clauses:

```
canonical   Compute: Compute 33+16.\n< 49
lsb         Compute: Compute 33+61.\n< 94
surface     SUMY DO STU\nPolicz: Dodaj: 33+16.\n< 49
```

**Longer inputs.** Every generator has a longer scale, one size step
beyond training (longer sequences, more digits, deeper brackets). 256
records at that scale test whether a learned skill extends.

### 3.2 The multiplication family

Numbers are written least-significant digit first and zero-padded to a
fixed width, so a digit's place is its position. A record is a prompt
and an output; the loss is on the output only. For 3×3 multiplication
of 137 by 582, reversed:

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
to confirm it: here a prerequisite edge is a fact about the text, not
an assumption. Two further drills, `copy` (a number written again) and
`pick` (the j-th digit of a number), serve as a control for format
familiarity. The vocabulary is the 16 symbols `0123456789+*=#;@` plus
padding, beginning and end tokens. Operand length n×m runs from 1×1 to
5×5 in training and to 7×7 in tests.

## 4. Method: a training recipe for symbolic skills

Each part below is stated as a rule, with the evidence for it from §6
and the alternative it was tested against.

**M1. Fresh generated records.** Every batch is drawn from the skill's
generator, so the model almost never sees the same algorithm problem
twice. A skill whose universe is small is a fact table, trained in full
(§3.1).
*Evidence (§6.2):* on 3×3 multiplication with written steps, a fixed
pool of 192 unique records reaches at best 1–2% held-out accuracy in
6,000 steps, 512 records plateau at 84–88%, and 1,024 records reach 90%
as fast as fresh ones (625 steps). The smallest pool that generalises
is a per-skill quantity, cheap to measure this way.

**M2. A split by a hash of a sorted canonical key, with a mirror
control.** A problem is test-only when the crc32 of its canonical key is
0 modulo 16. The key sorts the operands of symmetric operations
(`min*max`, `min+max`, comparisons, gcd), so that a test problem's
mirror is test-only too. Each task's 512 test records are drawn once
with a fixed seed, the same for every seed and arm.
*Evidence (§6.6):* with an unsorted key, the mirror `b*a` of 577 of the
608 test pairs of 2×2 multiplication was a training pair. Run again
with the mirror held out, the direct 3×3 answer is reached in 6 runs of
18 instead of 10, while the routes with written steps hold (18 of 18)
or gain (16 to 17 of 18).

**M3. Every prompt decides its output.** Before a run, a check on
generated text confirms that no two records whose prompts ask the same
thing expect outputs of different shapes.
*Evidence (§6.1):* two formats of the catalogue failed it. Two of its
chat headers give the same prompt, with the system line "Answer with
the result only."; after one the answer writes its steps, after the
other it writes them inside `<think>` and then the result. Nothing in
the prompt says which, so a third of such records is a coin toss and
exact match stops near 5/6: `add_column`, `sub_column` and
`mul_large_scratch` reach at best 0.850–0.861 in all 9 surface runs.
With one change, a system line that asks for thinking where the answer
thinks, the same three pass 90% in 500, 500 and 1,500 steps. The skill
`continue_count` continues a count by one number in two records of
three and by two in the third, and its prompt never says which: every
seed stops at 0.666. Told how many numbers to write, it is learned in
250 steps.

**M4. Written steps made of fact lines that recur in training.** A skill
the model cannot compute in one pass writes its steps, each line a fact
the model learns alone, and its generator is wide enough that every
line a test record needs also occurs in training records.
*Evidence (§6.1):* written steps teach 10 of the 13 multi-step skills
one pass does not, each in all 3 seeds. Where they failed, a test
record needed a line no training record shows: on the catalogue's
original division generator, 1,544 of 3,000 held-out `div_steps`
records need a step that none of 20,000 training records contains,
and none do on a wider generator, which is then learned in 1,000
steps.

**M5. Steps to 90% held-out exact match, every phase counted, against
a scrambled control.** The measure is the optimiser steps until 90% of
512 held-out records are exactly right, read every 250 steps, over
every phase of a route (the compute view) and over the target's own
phase (the transfer view), with 3 seeds. A claim of transfer is tested
against the same number of steps of drills whose answer digits pass
through a fixed permutation: the same text shape, no arithmetic.
*Evidence (§6.3):* the direct answer is learned in a jump over
1,000–3,000 steps after a long flat stretch, so one checkpoint compares
the timing of the jump: at 8,000 steps, mixing drills into the direct
answer from the start gives 0.05, 0.84 and 0.08 in three seeds. The
scrambled control matters: on the catalogue it accounts for much of
what real drills gain (§6.3).

**M6. A uniform mix of skills, sized by the data each skill needs.**
One model trained on many skills gives each the same share of every
batch throughout, and the budget is sized from the steps each skill
needs alone.
*Evidence (§6.4):* against three schedules that take data off mastered
skills, the uniform mix passes the most skills at the end. What it
passes is set by the data each skill gets: every skill it passes in all
seeds needs at most 1,000 steps alone, and 13 of the 14 learnable
skills it never passes need 1,000–9,750.

## 5. Experimental setup

The code is [`skill_unlock/`](skill_unlock/) for the multiplication
family, [`catalogue/`](catalogue/) for the 81 skills and
[`training/foundations/`](../training/foundations/README.md) for
transfer to natural text. The model, optimiser and phases of
[`skill_unlock/run.py`](skill_unlock/run.py) serve the first two.

### 5.1 Models

Decoder-only GPTs with pre-norm blocks: causal self-attention without
biases, an MLP four times as wide with GELU, a final LayerNorm and an
output layer not tied to the input embedding. Weights start from
N(0, 0.02); heads have 32 dimensions.

| model | layers | width | heads | parameters | used in |
|---|---:|---:|---:|---:|---|
| L4d64 | 4 | 64 | 2 | 0.22M | multiplication |
| L2d128 | 2 | 128 | 4 | 0.43M | multiplication |
| **L4d128** | 4 | 128 | 4 | **0.83M**; 0.86M with bytes | everywhere (the reference) |
| L8d128 | 8 | 128 | 4 | 1.62M | multiplication |
| L16d128 | 16 | 128 | 4 | 3.20M | multiplication |
| L4d256 | 4 | 256 | 8 | 3.23M; 3.29M with bytes | multiplication; one model for all skills |

Positions are learned absolute embeddings in the multiplication family
and rotary (Su et al. 2021) in the catalogue, which uses a byte
vocabulary and a context of 1,024 tokens. Two other schemes appear in
§6.5: none, where only the causal mask tells positions apart; and
digit places, a learned embedding of each digit's place in its number
(1 for the least significant, 0 for any other token), added to rotary
or to no positions. Digit places are shifted by a random 0–16 per
record in training, so that places longer numbers need are trained too
(as in McLeish et al. 2024).

### 5.2 Training

AdamW with learning rate 1e-3, betas 0.9 and 0.98, weight decay 0.1 on
matrices and embeddings and none on biases and norms. The rate rises
linearly over 200 steps and then stays constant; gradients are clipped
to norm 1. Batches are 256 records (64 in one rung of §6.2), in
bfloat16 autocast on GPU. Each batch element draws its task from the
phase's mixture. One optimiser and one schedule serve the whole run:
phases do not restart the warm-up and nothing anneals. The same
settings serve every size, tuned for none.

### 5.3 Routes

A route is a list of phases. A phase trains a mixture until every gate
task passes its threshold on held-out records, checked every 250 steps,
or until its step cap. Prerequisite gates are 95%, target gates 90%; a
drill phase is capped at 4,000 steps on multiplication and 5,000 on the
catalogue.

| route | phases |
|---|---|
| `direct` | the direct answer, from scratch |
| `mix_direct` | the direct answer and the three drills, a quarter each, from the first step |
| `drills_direct` | drills (`fact`, `mul1`, `add`) to 95%, then 80% direct answer and 20% drills |
| `trace` | the written steps (the trace), from scratch |
| `drills_trace` | drills to 95%, then 80% trace and 20% drills |
| `scrambled_trace` | the drills with every answer digit passed through a fixed permutation, for exactly as many steps as the same seed's `drills_trace` drill phase; then the trace |
| `glue_trace` | `copy` and `pick` to 95%, then the trace |
| `internalize` | 80% trace and 20% drills to 90%; then stage k = 1 … 2m − 1 removes the first k trace lines, trained as 90% stage k and 10% stage k − 1 until stage k passes 90% or a stage cap (1,500 or 2,000 steps); the last stage is the direct answer and takes the rest of the budget |

For 3×3, stages 1–3 remove the calls one by one; after stage 3 the
output is the running sums alone, stage 4 removes the first sum, and
stage 5 is the direct answer. On the catalogue, `prereq` trains a
target's prerequisites to 95% (cap 5,000 steps) and then the target
with 20% replay; `scrambled` trains the prerequisites with every answer
digit permuted (yes and no swapped) for exactly as many steps, then the
target with 20% replay of the scrambled records.

### 5.4 Measures

The primary measure is M5: steps to 90% exact match of the whole
output on 512 held-out records. Tables give how many seeds reach 90%,
and each seed's best accuracy where they do not; "±" is the standard
deviation over the seeds that reached it. On the catalogue a skill
counts as learned when at least 2 of 3 seeds reach 90% within the
budget, and steps are the median over seeds.

Accuracy is teacher-forced: a record is right when, at every output
position, the most likely token given the true prefix is the true
token, up to and including the end token. For exact match this equals
greedy decoding. If every argmax given a true prefix is the true token,
greedy decoding writes the true output token by token; if greedy
decoding writes the true output, each of its choices was an argmax
given a true prefix. Only floating-point ties could make the two
differ.

The experiments on thinking (§6.5, §6.6) train for a fixed budget and
then decode 512 held-out records per shape greedily, to the end token
or the context limit. They count the answer after `#` or the whole
output, and classify the first line where an output leaves the target
trace: a call, a sum, too few or too many lines, or the answer.

### 5.5 Experiments

| experiment | § | models | budget in steps | seeds | runs | results |
|---|---|---|---|---:|---:|---|
| 3×3 routes | 6.3 | L4d128 | 8,000; stage cap 1,500 | 3 | 27 | `skill_unlock/results/mul3x3` |
| direct answer, long | 6.3 | L4d128 | 20,000; stage cap 2,000 | 3 | 9 | `mul3x3_long` |
| one-factor ladder | 6.2 | L4d128, bytes | 6,000 | 2 | 22 | `ladder` |
| boundary map | 6.6 | all six | 40,000; stage cap 2,000 | 3 | 228 | `boundary` |
| mirror check | 6.6 | all six, 2×2 and 3×3 | 40,000 | 3 | 114 | `boundary_mirror` |
| E1, how much to write | 6.2 | all six | 20,000 | 3 | 108 | `thinking` |
| E2, when to think | 6.6 | L4d64, L4d128, L8d128 | 20,000 fixed | 3 | 27 | `thinking` |
| E3, longer numbers | 6.5 | L4d128, L8d128 | 20,000 fixed | 3 | 30 | `thinking` |
| E4, many shapes | 6.5 | L8d128 | 20,000 fixed | 3 | 27 | `thinking_shapes` |
| C1, each skill alone | 6.1 | L4d128, rotary, bytes | 10,000 | 3 | 729 | `catalogue/results/c1` |
| C1, decidable surface | 6.1 | the same | 10,000 | 1 | 3 | `c1fix` |
| C1, written steps | 6.1 | the same | 10,000 | 3 | 39 | `c1trace` |
| C1, second round and wider generators | 6.1 | the same | 10,000 | 3 | 30 | `c1trace2`, `c1wide`, `c1wide2` |
| C2, prerequisites first | 6.3 | the same | 10,000 | 3 | 456 | `c2` |
| C3, one model for all skills | 6.4 | L4d128, L4d256, rotary, bytes | 40,000 | 3 | 24 | `c3` |
| C3b, replay shares | 6.4 | L4d128, rotary, bytes | 40,000 | 3 | 12 | `c3b` |
| transfer to text | 6.7 | `qwen3-s`, 8.9M | 12,300 | 3 | 15 | [`training/foundations`](../training/foundations/results.md) |

C1 trains a skill for up to 10,000 steps, then 1,000 more after the 90%
gate, and tests it every 250 steps on 512 held-out records; at the end
it also tests 256 longer records (§3.1). C3 checks mastery every 1,000
steps on 256 held-out records per skill and tests 512 held-out and 256
longer records per skill at the end. Each run writes one JSON with its
configuration, curve and phases.

### 5.6 Compute

The 3×3 routes, the long direct runs and the ladder ran on a laptop
RTX A2000, 20–45 s for a trace run. Everything else ran on vast.ai RTX
3090s, about four runs per GPU, launched with
[`training/cloud`](../training/cloud/README.md): the boundary map took
46 GPU-hours on six machines for $2.65, the mirror check $0.65, E1–E3
$2.14, E4 $1.51, transfer to text $1.14, C1 $2.65 (after a first launch
that spent $1.93 before the credit ran out), the written-steps arm
$0.35 and its second round $0.46, C2 $1.71, C3 $2.21 and C3b $0.64. In
all, about $18 for about 1,900 runs.

## 6. Results

### 6.1 RQ1: what makes a skill learnable?

**One pass teaches 67 of the 81 skills.** Each skill trained alone with
fresh records and one English prompt (C1): for 67 skills at least 2 of
3 seeds reach 90% held-out exact within 10,000 steps. Numbers written
least-significant digit first teach 70, the varied surface 58.

![C1: steps to 90% for each skill and surface form](catalogue/img/c1_map.svg)

| level | skills | one English prompt | numbers reversed | 4 languages, 6 headers |
|---|---:|---:|---:|---:|
| L0 | 27 | 26 | 26 | 23 |
| L1 | 19 | 19 | 19 | 19 |
| L2 | 20 | 15 | 16 | 11 |
| L3 | 11 | 5 | 7 | 3 |
| L4 | 4 | 2 | 2 | 2 |
| all | 81 | **67** | **70** | **58** |

Failures concentrate in L2–L4, but they follow a kind of computation
rather than a level: each is a serial multi-step computation or a
prompt that does not decide its output.

**What one pass does not teach.** Fourteen skills stay below 90% with
one prompt. Thirteen must compute through several serial steps: twelve
write only the result, and `div_steps` writes the catalogue's original
step format, whose first line guesses the quotient. They are integer
division and remainder (`div_floor`, `div_mod`, `div_steps`), binary
and octal encoding, large products, expressions with precedence or
brackets, shifts in a byte, the next and the n-th term of a
progression, a ring position after a net move, and Collatz steps:
computations that §6.6 places beyond what these models do in one
forward pass. The fourteenth, `continue_count`, is not learnable as
written, because its prompt does not decide its answer (M3): every
seed stops at 0.666.

**Written steps teach ten of the thirteen.** With the same model,
prompt, budget and seeds, written steps whose every line is a fact the
model learns alone (the `trace` arm, 39 runs) teach ten of the thirteen
multi-step skills, each in all 3 seeds:

| skill | written steps, median steps to 90% | one pass (C1) | longer inputs, with steps |
|---|---:|---|---:|
| `binary_enc` | 500 | best 41% | 23% |
| `binary_dec` | 500 | 2 of 3 seeds, 3,250 | 26% |
| `shift_byte` | 750 | best 79% | 99% |
| `div_mod` | 1,000 | 1 of 3 seeds | 93% |
| `ring_direct` | 1,000 | 1 of 3 seeds | 3% |
| `collatz_steps` | 1,000 | best 54% | 68% |
| `paren_expr` | 1,250 | best 61% | 96% |
| `mul_large` | 1,500 | best 71% | 12% |
| `precedence_expr` | 1,750 | best 89% | 98% |
| `div_floor` | 4,500 | best 83% | 88% |

(`binary_dec`, learned in one pass in 2 of 3 seeds, was included for
comparison; "longer inputs" is the mean over seeds at the generator's
longer scale.) The steps are long division from the leading digits
that hold the divisor, a product one digit of the first number at a
time with a running sum, innermost brackets first, a shift as
doublings minus 256 or as halvings, Horner's rule for binary to
decimal, repeated halving for decimal to binary, a numbered Collatz
sequence, and the ring move with the ring's size added or taken away.

**A written step teaches only if it recurs in training.** Three skills
were not learned with steps: `div_steps` (best 67–76%),
`progressions_next` (40–80%) and `progressions_nth` (79–89%). A second
round kept up to 8 held-out records each run got wrong, with the first
wrong line. The failures sit on a fact line that no training record
shows. `div_steps` and `progressions_next` have small universes (563
and 198 distinct problems), so a held-out problem often needs a division or a sum that
appears in no training record. For `div_steps` the whole problem can be
one such line: `87//9` is the single line `87//9=9 r6`, which two seeds
write as `87//9=9 r8`. Counting the steps a held-out `div_steps` record
needs (the only line of a one-line problem, every line before the
answer of a longer one), 1,544 of 3,000 test records need a step that
none of 20,000 training records shows, and none do on a generator with
divisors 2–12 and quotients 3–60 instead of 2–9 and 3–15. Lines built
from earlier lines are written right even when unseen, such as the
products and sums of `precedence_expr`. With wider generators, or a
prompt that decides the answer, the rest are learned in all 3 seeds:

| skill | change | median steps to 90% |
|---|---|---:|
| `continue_count` | the prompt says how many numbers to write | 250 |
| `oct_enc` | written steps: repeated division by 8 | 750 |
| `div_steps` | divisors 2–12, quotients 3–60 | 1,000 |
| `hex_enc` | written steps: repeated division by 16 (one pass: 9,750) | 2,000 |
| `progressions_nth` | first terms to 99, steps to 30 | 2,250 |

`progressions_next` is not learned. With 40 geometric problems in its
universe it stops at 0.557 in every seed: every arithmetic test record
is right and every geometric one wrong, since the 2–3 held-out
geometric problems are never learned. With 396 geometric problems it
reaches 0.75–0.87; its remaining errors subtract three- and four-digit
numbers in one line, which is not a fact the model learns alone.

**80 of the 81 skills are learned**: 67 in one pass, and 13 with
written steps, a prompt that decides the answer, or a wider generator.

**An undecidable format caps a skill below 90%.** In the varied
surface, two chat headers give the same prompt, with the system line
"Answer with the result only.":

```
<|im_start|>system
Answer with the result only.<|im_end|>
<|im_start|>user
Compute: Show the steps of 88+86.<|im_end|>
<|im_start|>assistant
```

After one the answer is `88+86=80+80=160 ; 8+6=14 ; 88+86=174`; after
the other, the steps inside `<think>…</think>` and then `174`. Five of
the ten skills the varied surface loses against one English prompt are
the five step-writing skills that one prompt teaches, each capped at a
best of 85–86%, as the coin toss predicts;
`add_column`, `sub_column` and `mul_large_scratch` reach at best
0.850–0.861 in all 9 of their runs. A system line that asks for
thinking where the answer thinks (`surface_fixed`, one seed each) lets
the three pass 90% in 500, 500 and 1,500 steps, at best 1.00, 1.00 and
0.98.

**Answer to RQ1.** With fresh records and a prompt that decides its
output, a 0.86M model learns every catalogue skill whose answer it can
compute in one forward pass. A skill that needs several serial steps
becomes learnable when its output writes them as lines the model
learns alone and that recur in training. One skill of 81 remains.

### 6.2 RQ2: how much data and what format does each skill need?

**Data: a few hundred records generalise, a few hundred steps teach.**
The one-factor ladder changes one choice of the working recipe at a
time (written 3×3 products, least-significant digit first, fresh
records, bare prompt; L4d128, byte vocabulary, 2 seeds, 6,000 steps):

![One factor at a time](skill_unlock/img/ladder.svg)

| change from the reference | steps to 90% | cost |
|---|---:|---:|
| none | 625 ± 177 | 1× |
| fixed pool of 2,048 unique records | 500 | ≈1× |
| fixed pool of 1,024 | 625 ± 177 | 1× |
| fixed pool of 512 | plateau at 0.84–0.88 | ∞ |
| fixed pool of 192 | best 1–2% | ∞ |
| most-significant digit first | 1,250 | 2× |
| coarse steps (one digit of *a* times all of *b*, one sum at the end) | 750 | 1.2× |
| coarse steps and most-significant first | 1,875 ± 177 | 3× |
| header and clause in 4 languages | 1,250 | 2× |
| the same, with rotary positions | 750 | 1.2× |
| all five: pool of 192, coarse, most-significant first, headers, batch 64 | best 0% | ∞ |

With 192 examples of an algorithm the model memorises and never
generalises, whatever the format; 1,024 unique records, each seen about
150 times by step 600, generalise as well as an endless stream.

Across the catalogue, the steps each skill needs alone (C1, one
English prompt) are few: of the 67 learned skills, 33 take 250 steps,
11 take 500, 12 take 750–1,000, 5 take up to 2,500 and 6 up to 10,000
(`hex_enc`, the slowest, 9,750). The 67 together take 66,250 steps, the
sum of their medians.

**Format: costs multiply.** Writing numbers most-significant digit
first doubles the steps to 90%, coarse steps cost 1.2×, and the two
together 3×. A header and clause in four languages cost 2×, mostly
through absolute positions: rotary positions take most of it back. On
the catalogue, numbers written least-significant digit first teach
three skills one prompt does not (`oct_enc`, `mul_large`,
`precedence_expr`; 70 in all) and lose none. The varied surface loses
ten skills and gains one (`progressions_next`, 2 of 3 seeds); five of
the ten are the undecidable format of §6.1. On the 57 skills learned
both ways, its median cost is 1×.

**How much of the steps to write (E1).** Each n×n product learned from
scratch with part of its trace: the calls only (all partial products
then summed in one pass), or the running sums only (each partial
product computed in one pass and written as an operand of a sum,
internalisation stage m). Six models, 3 seeds, 20,000 steps; the
answer-only and every-step columns are the boundary map's runs at
40,000 steps (3×3 with the mirror held out):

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
many numbers.

**Answer to RQ2.** A skill needs fresh records or a pool of at least a
few hundred to a thousand unique problems (on 3×3 multiplication,
between 512 and 1,024), and most skills reach 90% within 1,000 steps at
batch 256. Least-significant digit first and fine-grained steps are
the cheapest notation; varied surface text costs little where
positions are rotary and the format is decidable. Written steps need
cover only what the model cannot do in one pass.

### 6.3 RQ3: do prerequisites transfer, and how?

**On multiplication, drills transfer to the direct answer; written
steps transfer more.** Three routes to the direct 3×3 answer, 20,000
steps, 3 seeds:

![Direct answer, three routes](skill_unlock/img/direct_long.svg)

| route | steps to 90% | seeds reaching 90% | best accuracy per seed |
|---|---:|---:|---|
| from scratch | 18,375 ± 1,591 | 2 / 3 | 0.91, 0.92, 0.64 |
| drills mastered first | 11,125 ± 177 | 2 / 3 | 0.93, 0.91, 0.76 |
| trace, then internalisation | **8,417 ± 2,428** | **3 / 3** | 0.93, 0.90, 0.90 |

Drills in the target's notation make the direct answer 1.65× faster to
learn, drill steps included. The trace, then removed stage by stage,
is 2.2× faster and the only route where every seed succeeds. At an
8,000-step budget, mixing drills and target from the first step gives
best accuracies of 0.05, 0.84 and 0.08.

**Written steps teach their own prerequisites.** 3×3 products with the
trace, 8,000 steps, 3 seeds:

![Routes to the written trace](skill_unlock/img/trace_curves.svg)

| route | steps to 90% | of which prerequisite | target phase |
|---|---:|---:|---:|
| trace from scratch | 583 ± 144 | 0 | 583 ± 144 |
| drills, then trace | 2,167 ± 520 | 1,583 ± 382 | 583 ± 144 |
| copy and pick-a-digit, then trace | 1,000 ± 250 | 250 | 750 ± 250 |
| scrambled drills (matched steps), then trace | 2,500 | 1,583 ± 382 | 917 ± 382 |

Every 3×3 trace holds three `mul1` and two `add` records, so the target
trains its prerequisites as it goes. Mastering them first saves no
target steps, and drills with scrambled answers in the same text shape
cost steps, so familiarity with the format explains none of what the
trace teaches.

**Across the catalogue, drills first unlock nothing (C2).** Each of the
76 targets with prerequisites was trained after them, against the same
number of steps of scrambled drills (456 runs). Thirty-one targets take
1,000 steps or more alone, or are not learned alone, so a gain can
show. A prerequisite *helps* when the target phase takes at most 0.8 of
the steps alone and fewer than after the scrambled control, and
*hurts* at 1.25 of them or more:

| verdict | targets with room | all 76 targets |
|---|---:|---:|
| learned after the prerequisites, not alone (median over seeds) | 1 | 1 |
| helps | 6 | 9 |
| neutral | 6 | 41 |
| hurts | 5 | 12 |
| learned neither way | 13 | 13 |

The thirteen learned neither way are the fourteen skills one pass does
not teach (§6.1), less `ring_direct`. Mastered
prerequisites unlock none of them. The one skill learned after its
prerequisites and not alone, `ring_direct`, is weak evidence: 2 of 3
seeds reach 90% after real prerequisites (at 8,750 and 9,750 steps),
1 of 3 after scrambled ones and 1 of 3 alone. Among the targets with
room, drills help six (`nth_indexed`, `find_symbol`, `mixed_addsub`,
`paren_eval`, `insert_after_marked`, `gcd_small`), and even there the
text shape does much of it: `paren_eval` takes 4,750 steps alone, 750
in its own phase after scrambled drills and 250 after real ones, after
5,000 steps of drills. In 9 of the 31, scrambled drills alone cut the
target phase to 0.8 of alone or less. Counting the drill steps, drills
first beat learning alone only for `find_symbol` (2,750 steps against
6,250) and `mixed_addsub` (4,250 against 4,500). Twelve
targets learn slower after their drills, among them `binary_dec`
(3,250 steps alone, not within 10,000 after drills), `partition`,
`sort_seq` and `mul_large_scratch`. The full table is in
[`catalogue/results/summary.md`](catalogue/results/summary.md).

**Answer to RQ3.** Prerequisites transfer through the text of the
target. Written as lines of the target's steps, they make a hard
target easy and separate drills redundant; trained first beside a
target that writes only its answer, they speed up some targets, much
of it through the shape of the text, and unlock none of the skills
that need several serial steps. A prerequisite edge that the target's
text does not use is a hypothesis, and on this catalogue most such
edges carry nothing.

### 6.4 RQ4: how should many skills share one model?

**A uniform mix passes the most; curricula forget (C3).** One model
trained on all 81 skills in the canonical form for 40,000 steps, under
four schedules, two sizes and 3 seeds: `uniform` (equal shares
throughout); `gated` (unmastered skills share 80% of each batch,
mastered ones 20% as replay); `graph` (as gated, but a skill enters
only when its prerequisites have passed, or 3,000 steps after they all
entered); `progress` (as gated, unmastered skills drawn in proportion
to how much their accuracy rose over the last 2,000 steps, with a 5%
floor, after Graves et al. 2017 and Chen et al. 2023). A skill is
mastered when it reaches 90% on 256 held-out records at a check, and
passes when it has 90% on 512 records at the end. Mean over seeds,
range of passing skills in brackets; steps until 60 skills are
mastered are medians over the seeds that got there:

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

The curricula master more skills sooner: learning progress reaches 60
mastered at 13,000–17,000 steps, where the uniform mix of the smaller
model never does. But once a skill's share drops to the 20% kept for
all mastered skills, it is lost again: 21–25 of the skills each
curriculum masters fail at the end.

**Keeping more for mastered skills trades speed for retention (C3b).**
The gated and learning-progress schedules of the smaller model again,
with 50% of each batch kept for mastered skills, or each mastered skill
keeping its uniform 1/81 share while the unmastered share the rest
(12 runs). L4d128, mean over seeds:

| schedule | kept for mastered skills | mastered at some check | of those, failing at the end | passing at the end | steps until 60 mastered |
|---|---|---:|---:|---:|---:|
| uniform mix | all, evenly | 54.7 | 4.7 | **50.0** (48–51) | never |
| gated | 20% | 63.7 | 22.0 | 42.0 (34–48) | 32,000 |
| gated | 50% | 57.3 | 10.3 | 47.0 (46–48) | never |
| gated | 1/81 each | 52.3 | 3.0 | 49.3 (48–51) | never |
| learning progress | 20% | 66.3 | 24.3 | 42.0 (39–45) | 17,000 |
| learning progress | 50% | 61.3 | 13.7 | 47.7 (45–51) | 29,500 in 2 seeds of 3 |
| learning progress | 1/81 each | 60.7 | 10.3 | **50.3** (50–51) | 38,000 in 2 seeds of 3 |

The more a schedule keeps for its mastered skills, the less it forgets
and the fewer new skills it masters. None ends above the uniform mix;
learning progress with each mastered skill at its 1/81 share ties it,
50.3 against 50.0, with a narrower range.

**The limit is data per skill.** 40,000 steps over 81 skills give each
about 494 steps' worth of records. Every skill the smaller uniform mix
passes in all seeds (46) needs at most 1,000 steps alone, and of the 14
skills learned alone that it never passes, 13 need 1,000–9,750 steps
alone (`count_symbol`, at 500, is the exception). The 67 skills learned
alone take 66,250 steps in all; one model passes 50 of them in 40,000.
A 3.8 times larger model passes 2.7 more.

**Answer to RQ4.** At this size and budget, a schedule only moves data
between skills. A uniform mix, or a schedule that never takes a
mastered skill below its uniform share, keeps the most; how many skills
one model learns is set by the data each skill gets. The budget a
uniform mix needs is about the sum of the steps the skills need alone,
a rule the data here suggest but do not yet test.

### 6.5 RQ5: what does length or shape generalisation need?

**Learned is not length-general.** On each generator's longer scale,
27 of the 67 skills learned with one prompt keep 90% (mean over seeds):
arithmetic facts and bounded answers such as `add_100`, `mul_table`,
`is_prime`, `gcd_small` and `factorial_val`. Twenty-nine fall below
10%: every copy, insert, delete, swap and count skill, whose answer
grows with its input. With written steps (§6.1), longer inputs stay
right where each line keeps the size it had in training (expressions,
shifts, division: 88–99%) and fail where the lines grow with the input
(binary, large products, the ring: 3–26%).

**A trace learned on few shapes is a template per shape.** A model
trained with the full trace on 3×4, 4×2 and 4×4 among 13 shapes gets
0% on 4×3; its first line goes wrong, with four calls as for 4×4 or an
operand copied at the wrong length (E2). Trained on n, m = 2…4 and
tested on 5×5, 6×6, 3×6 and 6×3, every one of five position schemes
(learned absolute, rotary, none, and rotary or none with digit places)
gets 0% for L4d128 and L8d128, except 6% (best seed 17%) on 6×3 for
L8d128 with no positions and digit places (E3). In 89–100% of failures
the first wrong line is a call, where the longer operand is copied.

**Many shapes and positions from the numbers carry it (E4).** One
L8d128 trains on 22 shapes (n, m = 1…5, with 4×3, 2×5 and 5×3 held
out) with three traces (every step; the same without operand copies,
`*6=8541` for `342*6=8541`; the sums only) and three position schemes,
3 seeds, 20,000 steps. Whole outputs right, mean of 3 seeds (all nine
cells in [`skill_unlock/results/summary.md`](skill_unlock/results/summary.md)):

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
full trace becomes a procedure: right on every unseen shape in every
seed, and 96–100% on a first number one digit longer than trained.
With the same data and rotary positions, the unseen shapes get 0–36%,
so many shapes alone are not enough. Dropping operand copies does not
help. No setting writes more lines than training showed: shapes that
need a sixth call stay at 0%, and in every seed's example of 3×6 the
model writes five calls and goes on to the sums.

**Answer to RQ5.** Generalisation is not free at this size. To carry
written steps to unseen shapes, a model needs positions taken from the
numbers (no position embedding plus digit places) and training on many
shapes; it then extends the length of a number it already handles, but
not the number of lines. A skill whose answer or step lines grow with
the input stops where training stopped. Training data must cover every
number of steps a model is meant to write.

### 6.6 RQ6: how do model size and written steps trade off?

**The one-pass boundary, read from internalisation.** The stages of
internalisation show what a model computes in one pass. Steps each
stage needed for L4d128 on 3×3, in the six `internalize` runs (three at
an 8,000-step budget with a 1,500-step stage cap, three at 20,000 with
2,000):

| stage | what the model must now do without writing it | steps |
|---|---|---|
| the trace | nothing | 500–1,000 |
| calls removed, one per stage | `A × d` for one more digit `d` | 250–1,000 each |
| the first sum removed | two partial products added in one pass | 1,500–1,750 at a 2,000-step cap; 0.81–0.87 at a 1,500-step cap |
| the direct answer | all of it | 2,500–6,000 |

n digits times one digit is comfortably one-pass, one extra sum is at
the edge, and the whole 3×3 product takes most of the compute.

**Size does not move the boundary; written steps remove it.** Six
models from 0.22M to 3.2M parameters, n×n products for n = 2…5, 40,000
steps, 3 seeds. Runs reaching 90%, all models pooled (18 per cell; the
per-model table is in [`skill_unlock/results/summary.md`](skill_unlock/results/summary.md)):

![The boundary map](skill_unlock/img/boundary_grid.svg)

| product | direct answer | trace, then internalised | with its trace |
|---|---|---|---|
| 2×2 | 18 of 18 | 18 of 18 | 18 of 18 |
| 3×3 | 10 of 18 | 16 of 18 | 18 of 18 |
| 4×4 | 0 of 18 (best 7%) | 1 of 18 (others ≤ 42%) | 18 of 18 |
| 5×5 | 0 of 18 (best 0%) | 0 of 18 (best 2%) | 18 of 18 |

With its trace, every model learns every size, in a median of
250–1,500 steps, every run within 1,750; the 0.22M model writes 5×5
products in 1,500. This holds token for token: a 5×5 trace record is
about ten times as long as a direct one, so L4d128's 750 trace steps
cost the tokens of about 7,500 direct steps, and the direct route has
not started in 40,000. Without a trace the boundary sits between 3×3
and 4×4 for all six models: 15× the parameters, 8× the layers or twice
the width leave direct 4×4 at 1–7%. The larger models are not faster
on direct 3×3 either (L4d256 a median of 21,250 steps, L8d128
25,750–27,500 in 2 of 3 seeds, against 13,250 for L4d128), which the
one learning rate shared by every size may explain in part.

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

**The mirror check.** The split behind these runs first held out `a*b`
but not `b*a`; for 577 of the 608 2×2 test pairs (95%) the mirror was a
training pair. Above 2×2 a model cannot store its training pairs (a 3×3
table is about 19 Mbit, ten times what 0.83M parameters hold), but a
2×2 answer could come from the mirror. The 2×2 and 3×3 cells ran again
with both held out (114 runs):

| product | route | test pair held out | its mirror held out too |
|---|---|---|---|
| 2×2 | direct answer | 18 of 18 | 17 of 18 |
| 3×3 | direct answer | 10 of 18 | 6 of 18 |
| 3×3 | trace, then internalised | 16 of 18 | 17 of 18 |
| 3×3 | with its trace | 18 of 18 | 18 of 18 |

The other 2×2 cells stay at 18 of 18. The leak flattered the direct
route only, and the gap between the routes widens.

**When to write steps (E2).** One model trains on 13 shapes n×m (n, m
= 2…5), with 2×4, 4×3 and 5×2 held out. `always` writes the trace on
every shape, `never` on none, and `adaptive` only past 3×3 (n·m > 9).
Ranges over L4d64, L4d128 and L8d128, 3 seeds each, the answer after
`#` right:

![When to think](skill_unlock/img/thinking_choice.svg)

| policy | right, small shapes | right, large shapes | right, held-out shapes | thinks: small / large | characters per answer |
|---|---|---|---|---|---|
| always | 100% | 96–99% | 0% | 100% / 100% | 117–123 |
| never | 35–51% | 1–2% | 1–19% | 0% / 0% | 8 |
| adaptive | 36–90% | 97–99% | 0–1% | 0–6% / 100% | 98–102 |

Models follow the rule: they write steps on every large problem and on
at most 6% of small ones. It does not pay at these sizes: the small
shapes' direct answers are learned worse than their short traces.

**Size in one model for all skills.** In C3 (§6.4), the 3.29M model
passes 52.7 skills against 50.0 for the 0.86M model under the uniform
mix: 3.8 times the parameters for 2.7 more skills at the same budget.

**Answer to RQ6.** Below 4M parameters, written steps are worth far
more than size. A model of 0.22M parameters that writes its steps does
what no model up to 3.2M does without them, and in fewer tokens.
Internalisation turns written steps into a direct answer about one
operand digit past what direct training reaches. Which steps a model
must write is set by its one-pass boundary, which internalisation
measures; depth may help to internalise and width to answer directly,
a hint that three seeds cannot settle.

### 6.7 Secondary question: does symbolic training help natural text?

A natural-language corpus of synthetic records in four languages has
27 kinds of symbolic records at 0.87% of its tokens. Fifteen runs of
`qwen3-s` (8.9M parameters, the corpus's BPE, 12,300 steps of 32
sequences of 512 tokens, 3 seeds per arm, paired by seed) measure
effective natural data (Hernandez et al. 2021): the natural tokens the
control needed to reach an arm's natural validation loss, over the
natural tokens the arm read. Break-even is the ratio a symbolic token
worth one natural token would give.

![Effective natural data](../training/foundations/figures/effective_data.svg)

| arm | effective natural data | final natural text, against the control (thousandths of a bit per character) |
|---|---|---|
| mixed in at 0.87% | 1.000 early, 0.977 later (break-even 1.009) | +0.48 ± 0.95 |
| read first (10 passes, about 100 steps) | 1.104 up to step 2,000 (break-even 1.118) | −0.01 ± 0.24 |
| mixed in at 5.0% | 1.013 early, 0.948 later (break-even 1.053) | +2.39 ± 0.80, worse in every seed |
| read first until learned (5.0%, about 570 steps) | 1.115 early (break-even 1.762), below 1 from step 3,500 | +3.44 ± 2.11, worse in every seed |

The symbolic records teach themselves (symbolic answers 75.0% right
mixed in, 98.9% at 5%, against 0.8% without them) and nothing else. The
one hint of transfer is in shared notation: at 5% the natural records
written in digits are predicted slightly better in all three seeds,
not significantly (−1.93 ± 2.15 thousandths of a bit). At this scale
symbolic records belong in a corpus as skills of their own, at a small
share, not as a way to learn text faster.

## 7. Conclusions

Each item gives a finding, its evidence and its scope.

1. **Fresh records are the first condition of learning an algorithm.**
   Evidence: on 3×3 multiplication, a pool of 192 unique records never
   generalises (best 1–2%), 512 plateau at 84–88%, and 1,024 match
   fresh records (§6.2). Scope: one task and model; the smallest pool
   is a per-skill quantity.
2. **One pass teaches every skill a small model can compute in one
   forward pass.** Evidence: 67 of 81 catalogue skills reach 90% alone
   with one prompt, the median in 500 steps; 13 of the 14 that do not
   need several serial steps (§6.1). Scope: L4d128 with rotary
   positions, 10,000 steps.
3. **Written steps make multi-step skills learnable if every line is a
   fact that recurs in training.** Evidence: written steps teach 10 of
   13 multi-step skills in all seeds; the failures sit on lines no
   training record shows (1,544 of 3,000 `div_steps` test records), and
   wider generators fix them (§6.1). Scope: hand-written step formats
   for 15 skills; one skill (`progressions_next`) is not learned.
4. **Every prompt must decide its output.** Evidence: two undecidable
   formats cap exact match near 5/6 and at 0.666; one system line or
   one number in the prompt removes the cap (§6.1). Scope: two
   formats of one catalogue; the check is cheap and general.
5. **Notation costs multiply.** Evidence: most-significant digit first
   2×, coarse steps 1.2×, both 3×, headers in four languages 2× (1.2×
   with rotary positions) (§6.2). Scope: one task, 2 seeds.
6. **Prerequisites transfer as lines of the target's steps, not as
   drills trained beside it.** Evidence: on multiplication, drills
   before a trace save nothing and scrambled drills cost steps; across
   76 catalogue targets, drills first unlock none of the 13 multi-step
   skills, and scrambled drills alone cut 9 of 31 targets' steps by a
   fifth or more (§6.3). Scope: the hand-drawn graph's edges, 3 seeds,
   coarse verdict thresholds.
7. **Drills in the target's notation do speed up a direct answer, and
   internalising a trace speeds it up more.** Evidence: direct 3×3 at
   11,125 steps after drills and 8,417 through internalisation, against
   18,375 from scratch; only internalisation succeeds in every seed
   (§6.3). Scope: one product size, 3 seeds.
8. **One model on many skills learns the most from a uniform mix.**
   Evidence: 50.0 of 81 skills at 0.86M and 52.7 at 3.29M, against
   41–47 for schedules that keep 20% for mastered skills; no replay
   share ends above uniform (§6.4). Scope: 40,000 steps, two sizes, 3
   seeds.
9. **What one model learns is set by the data each skill gets.**
   Evidence: the uniform mix passes the skills that need at most 1,000
   steps alone, and 13 of the 14 learnable skills it never passes need
   more (§6.4). Scope: one budget; sizing the budget by the sum of
   steps alone is untested.
10. **Below 4M parameters, size does not move the one-pass boundary;
    written steps remove it.** Evidence: direct 4×4 multiplication at
    0 of 18 runs from 0.22M to 3.2M, every model learns 5×5 with its
    trace within 1,750 steps, and internalisation moves the boundary
    about one digit (§6.6). Scope: one family, one learning rate for all
    sizes.
11. **Written steps need cover only what a model cannot do in one
    pass.** Evidence: the running sums alone are learned as fast as
    the full trace with 34–40% less output (§6.2), and a model follows
    a taught rule of when to write steps (§6.6). Scope: multiplication.
12. **Written steps carry to unseen shapes only with positions from
    the numbers and many shapes, and never to more steps.** Evidence:
    100% on three unseen shapes and 96–100% on a longer first number
    with no position embedding and digit places over 22 shapes, 0–36%
    with rotary positions, 0% wherever a sixth line is needed (§6.5).
    Scope: one family, L8d128, our position schemes.
13. **A skill learned on short inputs is not yet a skill on longer
    ones.** Evidence: 29 of 67 one-pass skills fall below 10% on longer
    inputs; written steps carry only where lines keep their size
    (§6.5). Scope: one step beyond the training scale.
14. **Symbolic records do not make natural text learn faster at 8.9M
    parameters.** Evidence: effective natural data at or below
    break-even in every arm, and 5% costs about twice its share (§6.7).
    Scope: one model size, one corpus, records in digits while the
    corpus writes numbers in words.

## 8. Limitations

- **Small models and one schedule.** 0.2–3.3M parameters, one learning
  rate, warm-up and constant rate for all sizes, tuned for none. Part
  of the larger models' slowness on direct 3×3 may come from it.
  Deng et al. (2024) internalise 9×9 at 117M, so the boundary moves
  somewhere above this range; where is open, as is how small a model
  can be and still learn each skill.
- **Few seeds.** Three seeds, two in the ladder. Near the boundary,
  outcomes are all or nothing per seed, and a mean over the seeds that
  reached 90% leaves out the slow ones; the tables give both.
- **Transfer through written steps is measured on one family.**
  Multiplication carries the drills-against-trace comparison. The
  catalogue tests drills first only along a hand-drawn graph, and its
  written steps show that such steps make multi-step skills learnable,
  not how many steps each line's prerequisite saves.
- **Coarse transfer verdicts.** C2's steps are medians of 3 seeds, a
  seed that never reaches 90% counted at the budget, and the
  thresholds (0.8 and 1.25 of alone) are a choice. A prerequisite phase
  that does not pass in 5,000 steps leaves the target only 5,000.
- **Steps, not tokens.** Compute is counted in optimiser steps at a
  fixed batch of records, and a trace record is longer than a direct
  one. At 5×5 the trace still wins token for token (§6.6); at 3×3 a
  per-token comparison is closer than the step counts suggest.
- **The split changed during the work.** The first multiplication
  experiments used an unsorted key. The mirror rerun shows that the
  leak changed the direct route only; the direct 3×3 numbers of §6.3
  come from the old split, so they flatter the direct route.
- **Shared test sets.** Each task's 512 test records are the same for
  every seed, so seeds vary the initialisation and data order, not the
  test.
- **Measurement grid.** Steps to 90% are read every 250 steps (every
  1,000 in C3), so smaller differences are not resolved; E2–E4 report
  the end of training only.
- **Two vocabularies.** The ladder and the catalogue use bytes, the
  rest 19 symbols. The reference recipe takes 625 steps with bytes and
  583 with symbols; compare steps within an experiment.
- **The catalogue at one model and budget.** C1 trains L4d128 for at
  most 10,000 steps, so a skill marked not learned may be learned later
  or by a larger model; `hex_enc` passes at 9,750. Longer inputs are
  one step beyond the training scale, not a sweep of lengths. The fixes
  of §6.1 (a prompt note, wider generators) change a skill as well as
  its training, so 80 of 81 counts skills learned in some form.
- **C3 at one budget.** 40,000 steps for 81 skills and two sizes; the
  replay shares of C3b only on the smaller model. A longer budget or a
  larger model could change which schedule wins. Mastery is checked on
  256 records, so a skill can pass a check by a narrow margin and fail
  the final test on 512.
- **Digits only.** Every record writes numbers in digits; numbers and
  operations written as words are not tested.
- **Transfer to text at one scale.** 8.9M parameters, 12,300 steps,
  one dataset release. The read-first arms share the run's schedule
  rather than starting a new one.
- **Non-deterministic kernels.** A rerun of the same seed on a GPU can
  differ by a checkpoint or two.

## 9. Reproducibility

Code, launch files and results are in the repository. Generation uses
only the Python standard library; training needs PyTorch and, for the
grids, a GPU. Every run writes one JSON with its full configuration,
curve and phases, and is skipped when its JSON exists, so a stopped
grid continues. [`skill_unlock/analyze.py`](skill_unlock/analyze.py)
and [`catalogue/analyze.py`](catalogue/analyze.py) write
`results/summary.md` and the figures from those JSONs; run on the
committed results they reproduce them unchanged.
[`paper_numbers.py`](paper_numbers.py) recomputes from the same JSONs
the numbers quoted here that no `summary.md` prints: the runs with
written steps and wider generators, the distribution of steps alone,
the C2 counts with room to gain, and which skills the uniform mix of
C3 passes. The main commands:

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
python -m experiments.catalogue.run --tag c1 --list            # C1: 729 runs
python -m training.cloud up experiments/catalogue/cloud-c1.yml
python -m experiments.catalogue.run --skill div_floor --arm trace --verbose   # one run with written steps
python -m training.cloud up experiments/catalogue/cloud-trace.yml   # written steps: 39 runs
python -m training.cloud up experiments/catalogue/cloud-trace2.yml  # their second round: 18 runs
python -m training.cloud up experiments/catalogue/cloud-wide.yml    # wider generators (cloud-wide2.yml: 396 geometric problems)
python -m training.cloud up experiments/catalogue/cloud-c2.yml      # C2: 456 runs
python -m training.cloud up experiments/catalogue/cloud-c3.yml      # C3: 24 runs
python -m training.cloud up experiments/catalogue/cloud-c3b.yml     # C3b: 12 runs
python -m experiments.catalogue.analyze                        # results/summary.md, img/c1_map.svg, img/c3_curves.svg
python -m experiments.paper_numbers                            # the numbers of this paper that summary.md does not print
python -m training.cloud up training/cloud-foundations.yml     # transfer to text, the first 12 runs
python -m training.cloud up training/cloud-foundations-first-x6.yml
python -m training.foundations.analyze                         # figures/ and results.md
```

The unit tests check that every trace line is a prerequisite record,
that a test pair's mirror is test-only, that records fit the context,
and that the catalogue's validator accepts every skill, arm and split.
After a launch, `python -m training.cloud instances` must list no
machine still rented.

## References

Years are those of the first public version; venues where the work appeared. Every entry was checked against its arXiv record or its publisher's page.

- Abbe, Cornacchia & Lotfi 2023, *Provable Advantage of Curriculum Learning on Parity Targets with Mixed Inputs*, NeurIPS 2023, arXiv 2306.16921.
- Abbe, Bengio, Lotfi, Sandon & Saremi 2024, *How Far Can Transformers Reason? The Globality Barrier and Inductive Scratchpad*, NeurIPS 2024, arXiv 2406.06467.
- Anil et al. 2022, *Exploring Length Generalization in Large Language Models*, NeurIPS 2022, arXiv 2207.04901.
- Bai et al. 2025, *Why Can't Transformers Learn Multiplication? Reverse-Engineering Reveals Long-Range Dependency Pitfalls*, arXiv 2510.00184.
- Barak, Edelman, Goel, Kakade, Malach & Zhang 2022, *Hidden Progress in Deep Learning: SGD Learns Parities Near the Computational Limit*, NeurIPS 2022, arXiv 2207.08799.
- Bengio, Louradour, Collobert & Weston 2009, *Curriculum Learning*, ICML 2009.
- Both et al. 2025, *Small Models, Smarter Learning: The Power of Joint Task Training*, arXiv 2505.18369.
- Charton & Kempe 2024, *Emergent properties with repeated examples*, arXiv 2410.07041.
- Chen et al. 2023, *Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models*, NeurIPS 2023, arXiv 2307.14430.
- Cho et al. 2024a, *Position Coupling: Improving Length Generalization of Arithmetic Transformers Using Task Structure*, NeurIPS 2024, arXiv 2405.20671.
- Cho, Cha, Bhojanapalli & Yun 2024b, *Arithmetic Transformers Can Length-Generalize in Both Operand Length and Count*, ICLR 2025, arXiv 2410.15787.
- Coleman et al. 2017, *DAWNBench: An End-to-End Deep Learning Benchmark and Competition*, NIPS 2017 ML Systems Workshop.
- Delétang et al. 2022, *Neural Networks and the Chomsky Hierarchy*, ICLR 2023, arXiv 2207.02098.
- Deng, Prasad, Fernandez, Smolensky, Chaudhary & Shieber 2023, *Implicit Chain of Thought Reasoning via Knowledge Distillation*, arXiv 2311.01460.
- Deng, Choi & Shieber 2024, *From Explicit CoT to Implicit CoT: Learning to Internalize CoT Step by Step*, arXiv 2405.14838.
- Dziri et al. 2023, *Faith and Fate: Limits of Transformers on Compositionality*, NeurIPS 2023, arXiv 2305.18654.
- Fang, Ma & Wang 2025, *Thinkless: LLM Learns When to Think*, NeurIPS 2025, arXiv 2505.13379.
- Graves, Bellemare, Menick, Munos & Kavukcuoglu 2017, *Automated Curriculum Learning for Neural Networks*, ICML 2017, arXiv 1704.03003.
- Hao et al. 2024, *Training Large Language Models to Reason in a Continuous Latent Space*, COLM 2025, arXiv 2412.06769.
- Haviv, Ram, Press, Izsak & Levy 2022, *Transformer Language Models without Positional Encodings Still Learn Positional Information*, Findings of EMNLP 2022, arXiv 2203.16634.
- Hernandez, Kaplan, Henighan & McCandlish 2021, *Scaling Laws for Transfer*, arXiv 2102.01293.
- Hu, Petty, Shi, Merrill & Linzen 2025, *Between Circuits and Chomsky: Pre-pretraining on Formal Languages Imparts Linguistic Biases*, ACL 2025, arXiv 2502.19249.
- Jelassi et al. 2023, *Length Generalization in Arithmetic Transformers*, arXiv 2306.15400.
- Jiang, Shinnick, van den Hengel, Saratchandran & Teney 2026, *Procedural Pretraining: Warming Up Language Models with Abstract Data*, ICML 2026, arXiv 2601.21725.
- Kapoor & Narayanan 2022, *Leakage and the reproducibility crisis in machine-learning-based science*, Patterns 4(9), 2023; arXiv 2207.07048 as *Leakage and the Reproducibility Crisis in ML-based Science*.
- Kasliwal 2026, *Algorithmic Scratchpads and Curriculum Staging for Arithmetic Reasoning in Tiny Transformers*, arXiv 2610.09003.
- Kazemnejad, Padhi, Natesan Ramamurthy, Das & Reddy 2023, *The Impact of Positional Encoding on Length Generalization in Transformers*, NeurIPS 2023, arXiv 2305.19466.
- Lee, Sreenivasan, Lee, Lee & Papailiopoulos 2023, *Teaching Arithmetic to Small Transformers*, ICLR 2024, arXiv 2307.03381.
- Matiisen, Oliver, Cohen & Schulman 2017, *Teacher-Student Curriculum Learning*, arXiv 1707.00183.
- McCloskey & Cohen 1989, *Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem*, Psychology of Learning and Motivation 24, 109–165.
- McLeish et al. 2024, *Transformers Can Do Arithmetic with the Right Embeddings*, NeurIPS 2024, arXiv 2405.17399.
- Merrill & Sabharwal 2023, *The Expressive Power of Transformers with Chain of Thought*, ICLR 2024, arXiv 2310.07923.
- Nye et al. 2021, *Show Your Work: Scratchpads for Intermediate Computation with Language Models*, arXiv 2112.00114.
- Papadimitriou & Jurafsky 2020, *Learning Music Helps You Read: Using Transfer to Study Linguistic Structure in Language Models*, EMNLP 2020, arXiv 2004.14601.
- Power, Burda, Edwards, Babuschkin & Misra 2022, *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, arXiv 2201.02177.
- Prystawski, Li & Goodman 2023, *Why think step by step? Reasoning emerges from the locality of experience*, NeurIPS 2023, arXiv 2304.03843.
- Ramesh et al. 2023, *Compositional Capabilities of Autoregressive Transformers: A Study on Synthetic, Interpretable Tasks*, ICML 2024, arXiv 2311.12997.
- Rolnick, Ahuja, Schwarz, Lillicrap & Wayne 2018, *Experience Replay for Continual Learning*, NeurIPS 2019, arXiv 1811.11682.
- Shen, Bubeck, Eldan, Lee, Li & Zhang 2023, *Positional Description Matters for Transformers Arithmetic*, arXiv 2311.14737.
- Su et al. 2021, *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv 2104.09864.
- Wang, Nichani, Bietti, Damian, Hsu, Lee & Wu 2025, *Learning Compositional Functions with Transformers from Easy-to-Hard Data*, COLT 2025, arXiv 2505.23683.
- Wei et al. 2022, *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, NeurIPS 2022, arXiv 2201.11903.
- Wies, Levine & Shashua 2022, *Sub-Task Decomposition Enables Learning in Sequence to Sequence Tasks*, ICLR 2023, arXiv 2204.02892.
- Wu, Dyer & Neyshabur 2020, *When Do Curricula Work?*, ICLR 2021, arXiv 2012.03107.
- Xie et al. 2023, *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining*, NeurIPS 2023, arXiv 2305.10429.
- Zhao, Sharma, Uppaal & Zhong 2026, *Shattered Compositionality: Counterintuitive Learning Dynamics of Transformers for Arithmetic*, arXiv 2601.22510.
- Zhou et al. 2024, *Transformers Can Achieve Length Generalization But Not Robustly*, arXiv 2402.09371.
