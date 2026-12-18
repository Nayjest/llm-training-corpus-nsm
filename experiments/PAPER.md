# What a small transformer needs to learn 81 elementary symbolic skills: data, steps, order and size

*Draft. Every number comes from the result files of the experiments it
names; [RESULTS.md](RESULTS.md) has the same findings as twelve practical
rules, and [README.md](README.md) indexes them (F1–F19).*

## Abstract

We train small decoder-only transformers (0.03–6.4M parameters) on 81
elementary symbolic skills, from copying and counting through column
arithmetic, number bases, brackets and expressions to progressions, a
ring and Collatz steps, and ask six questions a builder of a training
corpus has to answer. What does each skill cost alone? Which skills help
learn which? Where does a single forward pass stop, and what do written
steps buy? Should skills be ordered by mastery or mixed uniformly? How
small can the model be? Does any of it help natural text? With freshly
generated records and a held-out split by a key of the inputs, 67 skills
are learned alone in one pass, at a median of 500 steps of 256 records.
One pass computes sums and differences to six digits but a quotient only
when it has one digit. Thirteen more skills are learned once the answer
is written as steps whose every line is a fact the model already learns; a step that no training record
shows is where the model fails, so generators must be wide enough for the
steps to recur. Prerequisites trained first, apart from the target, unlock
nothing; the same prerequisites help when they are lines of the target's
solution. A model of four layers and width 64 (0.23M parameters) learns
every skill of a 26-skill panel; one layer never does. In one model,
mixing all skills uniformly keeps 50 of 81 at a fixed budget; a curriculum
gated by a mastery test keeps more only when its gate is strict (97% in
two checks in a row), and forgets a third of what it masters with a 90%
gate. Three defects of synthetic data, each with a simple test, make skills
look unlearnable: an output shape the prompt does not decide, a step that
never recurs, and a small fixed pool. In digits, the skills do not help a
small language model's text.

## 1. Questions

A corpus for a small general-purpose model can carry symbolic skills next
to its text: copying, counting, arithmetic, brackets. Whether that is worth
it depends on what the skills cost and how they interact. We take 81 such
skills, generated without any language model, and ask:

1. **Cost.** How many training records does each skill need alone, and
   which ones does a single forward pass not learn at all?
2. **Dependencies.** Does knowing a simpler skill make a harder one faster
   to learn, and in what form?
3. **Limits of one pass.** Where does writing only the answer stop
   working, and what do written steps (a scratchpad, thinking) change?
4. **Order.** When one model learns many skills, should it move on by a
   mastery test, or see everything mixed?
5. **Size.** How small can the model be, in depth and width, and what does
   its tokenizer cost?
6. **Text.** Does learning the skills help the model's natural text?

## 2. Setup

**Skills.** 81 skills on five levels (L0–L4), each with a generator, a
validator that recomputes the answer from the text alone, and a
hand-drawn list of prerequisites (118 edges, depth up to 11). L0 copies,
counts and finds symbols; L1 adds, subtracts and compares; L2 encodes
numbers in bases, divides and sorts; L3 evaluates expressions and
progressions; L4 moves on a ring, multiplies factorials, runs Collatz.
The generators come from an earlier internal screen of the same skills.
Each record is a prompt and an answer, e.g. `Compute: Divide evenly and give
the quotient: 248//8 (integer division).` and `< 31`.

**Data.** Records are generated fresh at every step. A record is held out
when a hash of a canonical key of its inputs (commutative operands sorted)
falls in 1 of 16; skills with fewer than 150 distinct inputs are facts,
trained in full and tested on recall.

**Models.** A GPT with rotary positions, byte tokens unless said
otherwise, 4 layers × width 128 (0.86M parameters) unless said otherwise;
batch 256, AdamW, learning rate 10⁻³ with warm-up.

**Measure.** Steps until 90% exact match on 512 held-out records (checked
every 250 steps), with a budget of 10,000 steps; a skill counts as learned
when at least 2 of 3 seeds get there. Teacher-forced exact match equals
greedy exact match; each run also keeps the model's mistakes and its first
wrong line.

**Compute.** Rented RTX 3090s: about $14 for the catalogue experiments
(C1–C3, written steps, S1) and $7 for the multiplication ones.

## 3. Results

### 3.1 Cost: 67 of 81 skills in one pass, most within 1,000 steps

![Steps to 90% for every skill and format](catalogue/img/c1_map.svg)

Each skill alone with one English prompt: 67 of 81 reach 90%, the median at
500 steps and 56 within 1,000 (C1, 3 seeds, 243 runs). Writing numbers
least-significant digit first teaches 70; a surface of four languages and
six header styles teaches 58.

| level | skills | learned, one prompt | numbers reversed | four languages |
|---|---:|---:|---:|---:|
| L0 | 27 | 26 | 26 | 23 |
| L1 | 19 | 19 | 19 | 19 |
| L2 | 20 | 15 | 16 | 11 |
| L3 | 11 | 5 | 7 | 3 |
| L4 | 4 | 2 | 2 | 2 |
| all | 81 | **67** | **70** | **58** |

Fresh records are what makes this possible: on 3×3 multiplication written
with steps, a fixed pool of 192 records stays at 1% after 6,000 steps,
while fresh records reach 98% in 500; 1,024 distinct records generalise as
well as a stream, 512 stop at 84–88% (F1).

Thirteen of the fourteen skills not learned compute through several steps
and write only the result: integer division and remainder, binary and
octal encoding, products of large numbers, expressions with precedence or
brackets, byte shifts, progressions, a ring position after a net move,
Collatz steps (F13). The fourteenth is a format defect (section 4).

### 3.2 Dependencies: a prerequisite helps as a line of the solution, not as a lesson before it

![The prerequisite graph and what each edge did](catalogue/img/dependency_graph.svg)

For each of the 76 skills with prerequisites, we trained the
prerequisites first to 95% and then the target (with 20% of each batch
replaying the prerequisites), against the same number of steps on the
prerequisites with scrambled answers, and against the target alone (C2,
456 runs). The figure draws every hand-drawn edge by what it did.

- None of the multi-step skills one pass cannot teach became learnable
  after its prerequisites.
- Of 31 targets slow enough to show a gain (1,000 steps alone or more), 6
  learned faster in their own phase after real prerequisites than both
  alone and after scrambled ones; `paren_eval` takes 4,750 steps alone,
  750 after scrambled prerequisites and 250 after real ones.
- In 9 of the 31, scrambled prerequisites alone cut the target's phase by
  a fifth or more: much of the apparent help is the shape of the text,
  not its content.
- Counting the steps spent on prerequisites, learning them first beat
  learning the target alone only twice (`find_symbol`, `mixed_addsub`).

The same prerequisites help when they appear inside the target's
solution. On 3×3 multiplication, reaching 90% on the direct answer takes
18,375 steps from scratch, 11,125 after mastering the drills (one-digit
products and sums) in the target's notation, and 8,417 when the model
first learns the answer written as those drills' lines and then drops
the lines stage by stage, the only route on which all 3 seeds succeed
(F3). Trained with that written solution, separate drills save nothing:
the solution teaches its own sub-skills (F4). The measured graph is
therefore not the hand-drawn one: a skill depends on the skills whose
records are lines of its solution.

### 3.3 Limits of one pass: written steps teach what one pass cannot, if their steps recur

For the thirteen multi-step skills, we wrote the answer as steps whose
every line is a fact the model learns alone: long division from the
leading digits that hold the divisor (`248//8` → `24//8=3 r0 ; 8//8=1 r0 ;
248//8=31`), a product one digit at a time with a running sum, innermost
brackets first, a shift as doublings or halvings, repeated division for
a base. With the same model and budget, ten are learned in all 3 seeds:

| skill | with steps, median steps to 90% | one pass |
|---|---:|---|
| `binary_enc` | 500 | best 41% |
| `shift_byte` | 750 | best 79% |
| `collatz_steps` | 1,000 | best 54% |
| `paren_expr` | 1,250 | best 61% |
| `mul_large` | 1,500 | best 71% |
| `precedence_expr` | 1,750 | best 89% |
| `div_floor` | 4,500 | best 83% |

The other three failed at first, and each run's mistakes showed why: the
first wrong line was a step that no training record contains. With 563
distinct problems, 1,544 of 3,000 held-out `div_steps` records need such a
step (`87//9=9 r6`, which the model writes `87//9=9 r8`); on a generator
over a wider range none do, and the skill is learned in 1,000 steps. A
written solution generalises only from steps that recur (F16). With a
wider generator, a prompt that states how many numbers to write
(section 4), and repeated division for octal and hexadecimal, 80 of the 81
skills are learned.

**What one pass computes.** Trained to write the answer alone, by the
digits of each operand (S2), the 4 × 128 model learns sums and
differences at every shape up to 6 × 6 digits (500–7,000 steps), but a
quotient or remainder only when the quotient has one digit: a//b to six
digits when the divisor has one, and with a longer divisor only when both
numbers have as many digits (otherwise at best 1–87%); a%b likewise
(F20). Products stop near 3 × 3: models from 0.22M to 3.2M parameters all
learn 2×2 to 5×5 with steps (250–1,750 steps), and none passes 7% on 4×4
without them (0 of 18 runs) (F6). Where one pass stops, written steps
take over.

![What one pass computes, by operand digits](catalogue/img/one_pass_ops.svg)

**Longer inputs.** Learning a skill is not learning it at every length.
On inputs longer than in training, 27 of the 67 skills learned in one
pass keep 90%, and 29 fall below 10%: every copy, insert, delete, swap
and count skill, whose answer grows with its input (F14). Length itself
is not the obstacle: trained and tested at one size at a time, 41 of the
52 size-dependent skills are learned in one pass at every size up to the
longest, copying 32 symbols in 250 steps. What fails is the step to a
length never seen: at twice the trained length, the 29 skills stay at
0–23% with no position embedding and with rotary positions started at a
random place in training, as with plain rotary positions (F21). Written steps
carry to longer inputs where each line stays the same size (expressions,
shifts, division: 88–99%) and not where lines grow with the input
(binary, large products, the ring: 3–26%). With rotary positions, a
written multiplication does not carry to shapes between those trained;
with no position embedding and each digit's place in its number, trained
on 22 shapes, every seed writes three unseen shapes right and a first
number one digit longer at 96–100% (F9).

### 3.4 Order: mix uniformly, or gate mastery strictly

![Skills passing as one model trains on all 81](catalogue/img/c3_curves.svg)

One model trained on all 81 skills for 40,000 steps (C3–C3c, 0.86M and
3.3M parameters, 3 seeds):

| schedule | mastery gate | mastered at some check | of those, failing at the end | passing at the end |
|---|---|---:|---:|---:|
| uniform mix | — | 54.7 | 4.7 | 50.0 (48–51) |
| next skills by mastery, 20% kept for the mastered | 90% once | 63.7 | 22.0 | 42.0 (34–48) |
| learning progress, 20% kept | 90% once | 66.3 | 24.3 | 42.0 (39–45) |
| next skills by mastery, 20% kept | **97% twice** | 48.7 | 3.3 | **51.7** (51–53) |
| learning progress, 20% kept | 97% twice | 50.3 | 6.0 | 47.7 (44–53) |

A curriculum masters skills sooner (60 mastered at 13,000–17,000 steps by
learning progress, never by the uniform mix at this size), but a skill
that has just crossed 90% is not yet held: when its share of the batch
drops, a third of such skills fall back. Counting a skill as mastered only
after it holds 97% in two checks in a row removes most of the loss.
Keeping more data for the mastered skills does too, but trades away the
curriculum's speed (C3b). At a fixed budget the total is set by data per
skill: 40,000 steps over 81 skills give each about 500 steps' worth, every
skill the uniform mix passes needs at most 1,000 alone, and 13 of the 14 it
never passes need 1,000–9,750 (F17).

### 3.5 Size: depth before width; the tokenizer must not glue digits

![Skills learned by depth and width](catalogue/img/sizes.svg)

A panel of 26 skills covering every family (the multi-step ones with
their written steps), each alone, at depths 1–8 and widths 32–256 (S1,
one seed, 520 runs):

- one layer never learns them all (19 of 26 at 0.92M parameters);
- two layers of width 128 (0.46M) and four of width 64 (0.23M) learn all
  26; two layers of width 32 (0.04M) learn 15;
- past that, size buys speed, not reach: median steps 1,500 at 4 × 64,
  1,000 at 4 × 128, 750–875 at width 256 (F18).

On the tokenizer of a general model (byte-level BPE, 8,192 tokens) that
merges digits into pieces such as `2187` → `2 | 18 | 7`, the same 4 × 128
model learns 22 of 26: `add_100`, `mixed_addsub`, `mul_large_scratch` and
`div_floor` fail. With each digit encoded on its own, it learns 26 of 26,
as on bytes (F19).

### 3.6 Text: no help in digits

In a 9M-parameter chat model trained on a four-language corpus, symbolic
records written in digits do not make the text learn faster: at 0.87% of
tokens they are neutral, at 5% they cost about twice their share of the
text's loss, and learned first they are the worst order (F10). The
records and the text share no notation. Whether the same problems in
words help text that speaks of numbers is the open question of a
running experiment (section 7).

## 4. Three defects that make a skill look unlearnable

Three properties of the training data, each easy to test before training,
turned learnable skills into apparent failures.

1. **The prompt does not decide the output's shape.** Two formats of the
   same skill shared one prompt but expected different outputs: a whole
   written solution, or the solution in a `<think>` block and then the
   result. Exact match stops at exactly 1 − 1/6 (best 0.850–0.861 in 9
   runs); stating in the system line when to think, the same skills pass
   in 500, 500 and 1,500 steps. A counting skill continued by one number
   in two records of three and by two in the third, never saying which:
   every seed stops at 0.666; told how many, it is learned in 250 steps
   (F12). *Test:* group records by everything the prompt says; within a
   group, the output's shape must be the same.
2. **A step of the solution never recurs.** In a small problem space, a
   held-out problem's written solution contains a fact that no training
   record shows, and the model fails there (section 3.3). *Test:* count
   held-out records whose steps appear in no training record; widen the
   generator until there are none.
3. **A small fixed pool.** Generalisation needs about 1,000 distinct
   records of a skill; a pool of 192 reaches 1% where fresh records reach
   98% (F1). *Test:* generate fresh records, or measure the smallest pool
   that generalises.

## 5. Contributions and relation to prior work

What is new here, and what confirms known work:

- **A measured dependency graph over 81 elementary skills, with a
  scrambled-answer control** (section 3.2). Prior work shows that
  decomposition into sub-tasks makes learning possible (Wies et al. 2022)
  and that easy-to-hard data helps compositional functions (Wang et al.
  2025); here, across a whole catalogue, a prerequisite helps only as a
  line of the target's written solution, and the scrambled control shows
  that much of an apparent transfer is the shape of the text.
- **The recurrence condition for written steps**, with a diagnostic: a
  held-out problem is solved only if each of its steps recurs in training,
  and the model's first wrong line is the step that does not (section
  3.3). That written intermediate steps make multi-step functions
  learnable is known (Nye et al. 2021; Wei et al. 2022; Abbe et al. 2024).
- **Three data defects with tests** (section 4). The undecidable output
  shape caps accuracy at exactly one minus the ambiguous share, a failure
  that looks like a capacity limit.
- **Curricula forget unless the mastery gate is strict** (section 3.4).
  Mastery- and progress-driven schedules (Graves et al. 2017; Matiisen et
  al. 2017; Chen et al. 2023) master skills sooner; at a fixed budget in
  a small model they lose a third of them, which a stricter gate prevents
  (catastrophic interference: McCloskey & Cohen 1989).
- **Size**: two layers are needed and four of width 64 suffice for every
  skill tried; size beyond that buys speed (section 3.5). Small models
  learning arithmetic: Lee et al. 2023. Digit tokenisation and digit
  positions matter for arithmetic (McLeish et al. 2024; Cho et al. 2024);
  the BPE result here confirms it on a general model's tokenizer.
- Length generalisation needs position schemes beyond rotary positions
  (Kazemnejad et al. 2023; Zhou et al. 2024; McLeish et al. 2024): our F9
  and F14 confirm this, they do not extend it.

## 6. What to do: the rules

[RESULTS.md](RESULTS.md) gives each as one line with its evidence; in short:
generate fresh records; make every prompt decide its output's shape;
budget about 500 steps × 256 records per elementary skill; write
multi-step skills as steps of facts the model already knows, from
generators wide enough for the steps to recur; build solutions from
simpler skills' lines instead of teaching prerequisites first; mix skills
uniformly, or gate mastery at 97% twice; use at least two layers; split
numbers into digits in the tokenizer; train the lengths you need. These
rules already shape the corpus (`nsm/core/symbolic.py`, datasets 0.14.0
and 0.15.0) and its training stream (`training/`).

## 7. Limitations and what is running

- One model family (GPT with rotary positions, byte tokens) and one seed
  for the size panel; sizes and tokenizers were compared on 26 of the 81
  skills.
- The limits of one pass are measured by operand digits for the four
  operations and multiplication, and by the generators' four sizes for
  the other size-dependent skills; one seed, one model size
  ([catalogue/limits.py](catalogue/limits.py)).
- Two position schemes were tried for unseen lengths; schemes that tie
  positions to the task's structure (Cho et al. 2024; McLeish et al.
  2024) were not.
- The dependency graph tests the hand-drawn edges, not every pair of
  skills.
- `progressions_next` is not learned (75–87%), even with its long
  subtractions written column by column: its first wrong line takes the
  wrong digit of a long number in the prompt (`0*5` for the 2 of
  `20000`), the same limit of positions as above.
- The effect on text is measured in digits only. A running experiment
  adds the skills on top of a general model's text, in digits and in
  words, and measures text that speaks of numbers
  ([training/skills-over-text.md](../training/skills-over-text.md)).

## 8. Reproducibility

```bash
export PYTHONPATH=. PYTHONIOENCODING=utf-8
python -m unittest experiments.catalogue.test_run
python -m experiments.catalogue.run --skill div_floor --arm trace --seed 0     # one skill, with steps
python -m experiments.catalogue.analyze                                         # every table and figure
python -m training.cloud up experiments/catalogue/cloud-c1.yml                  # C1 on vast.ai
```

The other launches are `cloud-c2.yml`, `cloud-c3.yml` (and `-c3b`),
`cloud-trace.yml`, `cloud-s1.yml` and `cloud-s2.yml` in
`experiments/catalogue/`; the multiplication experiments are in
[skill_unlock](skill_unlock/README.md); every result file is committed.

## References

- Abbe, Bengio, Lotfi, Sandon & Saremi 2024, *How Far Can Transformers Reason? The Globality Barrier and Inductive Scratchpad*, NeurIPS 2024, arXiv 2406.06467.
- Chen et al. 2023, *Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models*, NeurIPS 2023, arXiv 2307.14430.
- Cho et al. 2024, *Position Coupling: Improving Length Generalization of Arithmetic Transformers Using Task Structure*, NeurIPS 2024, arXiv 2405.20671.
- Graves, Bellemare, Menick, Munos & Kavukcuoglu 2017, *Automated Curriculum Learning for Neural Networks*, ICML 2017, arXiv 1704.03003.
- Kazemnejad, Padhi, Natesan Ramamurthy, Das & Reddy 2023, *The Impact of Positional Encoding on Length Generalization in Transformers*, NeurIPS 2023, arXiv 2305.19466.
- Lee, Sreenivasan, Lee, Lee & Papailiopoulos 2023, *Teaching Arithmetic to Small Transformers*, ICLR 2024, arXiv 2307.03381.
- Matiisen, Oliver, Cohen & Schulman 2017, *Teacher-Student Curriculum Learning*, arXiv 1707.00183.
- McCloskey & Cohen 1989, *Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem*, Psychology of Learning and Motivation 24, 109–165.
- McLeish et al. 2024, *Transformers Can Do Arithmetic with the Right Embeddings*, NeurIPS 2024, arXiv 2405.17399.
- Nye et al. 2021, *Show Your Work: Scratchpads for Intermediate Computation with Language Models*, arXiv 2112.00114.
- Wang, Nichani, Bietti, Damian, Hsu, Lee & Wu 2025, *Learning Compositional Functions with Transformers from Easy-to-Hard Data*, COLT 2025, arXiv 2505.23683.
- Wei et al. 2022, *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, NeurIPS 2022, arXiv 2201.11903.
- Wies, Levine & Shashua 2022, *Sub-Task Decomposition Enables Learning in Sequence to Sequence Tasks*, ICLR 2023, arXiv 2204.02892.
- Zhou et al. 2024, *Transformers Can Achieve Length Generalization But Not Robustly*, arXiv 2402.09371.
