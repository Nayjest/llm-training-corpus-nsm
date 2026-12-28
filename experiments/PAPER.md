# What a small transformer needs to learn 81 elementary symbolic skills: data, steps, order and size

*Draft. Every number comes from the result files of the experiments it
names; [RESULTS.md](RESULTS.md) has the same findings as eighteen practical
rules, and [README.md](README.md) indexes them (F1–F37).*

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
never recurs, and a small fixed pool. Added on top of a general 8.9M
model's four-language text, a skill passes after a median of a few
thousand records, about 14 times fewer than at 0.8M alone. With twice
the text the skills cost it nothing. Problems written in words as well
as digits raise the text's valid answers that say a number by 4–7 points
at 10 epochs of text, and by nothing at 20–40 epochs, where text alone
catches up; problems in digits alone do not. (Larger gains on the probe
were partly recall: the skill stream also drew the facts the probe holds
out of the text.) Together, twice the text, a strict
mastery gate and problems in words pass 71 of 79 skills at 128,000
records a skill, for about 1% of the text's bits per character and no
answers lost. With three times the text they cost nothing: 69 skills
pass, the text is modelled better than by text alone at the same epochs,
and every answer is kept or better. In a chat model the same skills pass
about 40 more of 455 benchmark cases asked in chat. A final phase of
chat records without them erases half of them; with skill rows in that
phase they stay (83–86 of 104 kinds), and the chat model answers 249–261
of 495 cases against 205 without skills. Their gains flatten near an
hour of training on one GPU. A fact seen only in digits reaches words
only through a digit line written in the answer, at 0.8M and at 6.4M.
All of this is measured on the corpus's own records: on text written by
people (a reading test in four languages and word problems in English)
the chat models answer at the level of a guess, with the skills or
without them.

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

**The main model.** For the question of text, the 79 skills of the
corpus generator (`nsm.core.symbolic`, the catalogue's skills with their
written steps) are added on top of the text of a general chat model:
Qwen3 architecture, 8.9M parameters (S) or 4.5M (XS), a byte-level BPE
of 8,192 tokens with each digit a token of its own, and a corpus of
about 206,000 synthetic records in English, Spanish, Polish and
Ukrainian (stories, dialogues, definitions; datasets 0.15.0). The text
is read for a fixed number of epochs, and the skills come in addition,
counted in records a skill. Each arm has 3 seeds, and a seed starts from
the same weights in every arm. Text is measured on held-out natural
records (bits per character and answers right). Skills are measured as
above, at 90% on 512 held-out records each.

**Compute.** Rented RTX 3090s: about $14 for the catalogue experiments
(C1–C3, written steps, S1), $7 for the multiplication ones, $3 for the
limits of one pass (S2), and $30 for the main model (84 runs).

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

The main model (section 2) repeats this with text around the skills. Each
arm has 32,000 records a skill and the same steps; only where the skill
rows fall in the run differs (F23):

| where the skill rows come | skills of 79 at the end | forgotten | text bpc, thousandths |
|---|---:|---:|---:|
| evenly | 58.0 | 2.0 | +4.3 |
| evenly, mastered at 97% twice get a fifth of the rows | **61.0** | 1.3 | +4.3 |
| evenly, easier skills first | 58.3 | 1.3 | +4.5 |
| a share rising from 0.13 to 0.67 | 59.0 | 1.7 | +16.5 |
| none, then 80% of the rows in the last half | 63.7 | 1.0 | +40.7 |
| ten blocks of skills alone, text between | 43.3 | 16.7 | +6.4 |

The strict gate is again the best schedule that keeps the text. A final
phase passes the most skills, because nothing is left after it, but it
costs the text ten times as much. Blocks forget, as in the small model.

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

In the main model, the larger size learns more of the same 79 skills
from the same records: S (8.9M) passes 41 / 58 / 68 at 8,000 / 32,000 /
128,000 records a skill, and XS (4.5M) 31 / 53 / 61. `progressions_next`,
which the 0.86M model never learns alone, passes at 8.9M (94–96% at
128,000 records). Trained alone at the same depth and width (8 layers ×
256, 10,000 steps, one seed), it reaches only 88%, so depth and width
alone do not explain the pass.

### 3.6 Text: problems in words help it, problems in digits do not

![What the skills cost the main model's text, and what they do to its number answers](../training/skills_over_text/figures/cost_and_transfer.svg)

An earlier run mixed symbolic records in digits into the same corpus at a
fixed budget. At 0.87% of tokens they were neutral for the text; at 5%
they cost about twice their share of its loss (F10). Here the skills
come on top of the text, and the problems of 15 kinds are also written
in words, as the text says its numbers («три телефони»). Results at S,
three seeds, against text alone at the same epochs (F22, F24–F28):

| skill records a skill | text epochs | skills of 79 | text bpc, thousandths | text answers, points | answers that say a number, points |
|---|---:|---:|---:|---:|---:|
| 8,000, digits | 10 | 41.3 | +1.5 | −0.7 | −0.7 |
| 32,000, digits | 10 | 58.0 | +4.3 | −0.1 | +0.1 |
| 128,000, digits | 10 | 67.7 | +19.5 | −2.1 | −5.2 |
| 8,000, digits and words | 10 | 42.7 | +1.0 | +0.0 | +0.5 |
| 32,000, digits and words | 10 | 57.3 | +3.9 | +0.6 | **+6.9** |
| 128,000, digits and words | 10 | 65.3 | +18.7 | +0.5 | **+10.2** |
| 32,000, digits, every answer wrong | 10 | 0 | +4.1 | −0.7 | −3.3 |
| 32,000, digits | 20 | 55.7 | **−0.8** | −0.3 | −0.9 |
| 32,000, digits and words, gated | 20 | 57.3 | **−0.7** | −0.1 | +1.4 |
| 128,000, digits and words, gated | 20 | **71.0** | +2.2 | −0.0 | +3.2 |
| 128,000, digits and words, gated | 30 | 69.0 | **−5.3** | +0.2 | +2.3 |
| 128,000, digits and words, gated | 40 | 69.0 | **−11.5** | +0.1 | +2.7 |

**A correction to the last column.** It pools the valid and probe splits.
The skill stream drew the facts the probe holds out of the text (3 + 4,
2 + 6, 6 × 7 and their inverses) in digits and in words: it kept only
the corpus's split of its own problems (F31). An arm's probe answers
therefore partly recall facts it was trained on. On valid alone, which
holds no such facts, problems in words add 4.4 and 6.8 points at 32,000
and 128,000 records a skill at 10 epochs, problems in digits −0.7 and
−6.4. At 20–40 epochs the recipe's rows add −0.6 to +0.6. The probe's
arithmetic rises from 24.5% to 92.6% at 10 epochs and from 54.0% to
96.5% at 30, mostly on those facts. The stream now leaves the probe's
facts out. The points below read the pooled numbers; their valid parts
are in `training/skills_over_text/results.md` ("Number answers by
split").

What follows:
- **The skills are cheap in records.** A skill passes at a median of
  3,700–8,400 records, about 14 times fewer than the 0.8M model needed
  alone.
- **Their cost to the text is the share of rows they take.** At 10
  epochs of text, 32,000 records a skill cost 4.3 thousandths of a bit
  (2% of 0.192). At 20 epochs they cost nothing, and the 20 epochs alone
  add 3.3 points of answers.
- **Problems in words transfer to the text's numbers, at 10 epochs.**
  On valid alone they add 4.4 and 6.8 points of the answers that say a
  number at 32,000 and 128,000 records a skill. Problems in digits do not
  transfer. With 20 epochs of text or more, text alone answers as well,
  and the gain on valid is gone.
- **Wrong answers transfer too.** The control with every answer wrong
  costs 3.3 points of number answers. Measured against it alone, the
  digits arm would seem to transfer by 3.5 points.
- **The best settings add up.** The two gated rows at 20 epochs put 20
  epochs of text, the strict gate and problems in words in one arm (F26). At
  128,000 records a skill it passes 71.0 skills in every seed, the most
  of any arm. It costs the text 2.2 thousandths of a bit, against 19.5
  at 10 epochs, and loses no answers. Against text alone at 10 epochs
  it gets 3.2 points more of the text's answers right, and 15.9 more of
  the answers that say a number, pooled with the probe (on valid, against
  text alone at 20 epochs, +0.6). Twice the text alone already lifts those from 60.4% to
  73.1%, so the words add less on top of it (+3.2).
- **With more text the skills cost nothing.** Text alone answers more
  with every epoch but models the text worse: from 10 to 40 epochs its
  bits per character rise from 0.192 to 0.206 while it gets 5.1 points
  more of the text's answers and 19.0 more of the answers that say a
  number. With the skills at 128,000 records a skill the text declines
  less: 5.3 thousandths of a bit better than text alone at 30 epochs
  and 11.5 at 40, most on records without numbers, with every answer
  kept or better (F27). At 30 epochs the text is modelled as well as by
  text alone at 20 (0.1929), with 1.3 / 3.3 / 6.5 points more of valid,
  probe and number answers, and 69 skills pass: two fewer than at 20
  epochs, most often `partition`.
- **In a chat model the skills help the chat, unless a last phase
  leaves them out.** The 30-epoch recipe in the chat model (each record
  read as chat turns, as a record, or as plain text, then a chat phase
  of 2% more steps on chat turns alone) against the same without skills
  (F28). Before the chat phase, asked in the chat template, it passes
  71 skills, answers 4.0 points more of probe and 12.4 more of the
  answers that say a number, and passes 219 of the benchmark's 455
  cases asked in chat against 176. The chat phase reads the corpus's
  records only and leaves 41 skills: an answer of several steps starts
  right and goes on as prose. After it the recipe still passes 212
  cases against 172, a third of the gain on symbolic cases, a third on
  chat, the rest on natural ones. Turns already ended before the phase.
- **With skill rows in the chat phase the skills stay, and every column
  gains.** The release recipe (#433): 30 epochs of text, 128,000 records
  a skill, skill rows in the chat phase, datasets 0.17.0. After the
  phase S passes 83–86 of 104 kinds in the chat template (three seeds,
  3.6–4.0 hours on an RTX 3090) and 249–261 of the benchmark's 495
  cases, against 3 kinds and 205 cases for the chat model without
  skills; valid rises 8 points and the answers that say a number 25. M
  (17.3M) passes 90 kinds and 265 cases, against 8 and 237. The phase
  itself, 3,233 steps of loss on answers alone, gains no case and raises
  the text's bits from 0.236 to 0.350 a character (F35).
- **The gains flatten near an hour.** One pass over a fresh pool, six
  languages, one seed each: S passes 198 cases and 40 kinds in 24
  minutes, M on the same data 212 and 53 in 33, S at three times the
  steps 237 and 65 in 68. From 24 to 68 minutes S gains about a case a
  minute; from there to the release recipe's 225 minutes, on other data,
  one every eight minutes (F35).
- **A skill learned in digits reaches words only through a digit line.**
  The transfer above comes from the problems written in words. A
  separate test (F29, F30; 0.8M, two seeds) asks what carries a problem
  seen only in digits into words. Every problem of four skills is
  trained in digits, and one in five is never shown in words. Of the
  table's products held out that way, the model answers in words:
  - 0% when the other problems are shown in words alone;
  - 6% when they are also asked in words and answered in digits, or the
    other way;
  - 16% when some answers write the problem in digits first and then
    in words («10*4=40, тобто сорок»), and 66% when the question asks
    for that form.

  Sums and differences, which can be worked out, rise to 82–99% with any
  bridge. Dropping the digit line once learned, as written steps are
  dropped in §3.2, leaves the held-out products at 9–30% in words. A
  model eight times the size (6.4M, one seed) answers them straight in
  words 3–17% of the time, and asked for the digit line first 13%,
  against 43% at 0.8M (F34). Only a written line carries a fact across
  notations, and size does not replace it. The corpus now draws that
  form for its kinds in words.
- **On text written by people nothing transfers at this size.** Every
  gain above is measured on the corpus's held-out records, written in its
  own words. Two sources that people wrote and translated were asked in
  the chat template: the 885 questions of Belebele (Bandarkar et al.
  2024) that fit the models' 512 tokens, the same in English, Ukrainian,
  Polish and Spanish, and the 1,000 one-step word problems of SVAMP
  (Patel et al. 2021), in English. 18 chat models answer them at the
  level of a guess (F37):
  - On SVAMP the release recipe answers 35.0 problems at S and 26 at M.
    The models without the skills answer 23.0–69, and a reply of «2»
    every time 77. The pair of F28 that differs only in the skills
    answers 29.7 with them and 29.7 without.
  - On Belebele the option a model finds most likely is right in
    25.6–27.9% of the questions, against a chance of 25 ± 1.5. A written
    reply names the right option in at most 5 of 885.

  The corpus has 81% of a SVAMP problem's words and 47–67% of a
  Belebele passage's, and in Ukrainian the replies mix alphabets and
  words. The skills help the text the model reads; a model has to read
  text written by people before they can help it there.

The smaller model (XS, 4.5M) passes 31 / 53 / 61 skills at the three
doses, at a higher cost to the text: +3.3 / +7.2 / +25.6 thousandths
of a bit.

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
- **Transfer to text through shared notation** (section 3.6). Symbolic
  data in digits leaves a small model's natural text as it is (F10). The
  same problems also written in words raise its valid answers that say a
  number by 4–7 points at 10 epochs of text, and by nothing once the text
  is read 20 times or more. The probe's larger gains were partly recall
  of facts the skill stream also drew (F31). A scrambled-answer control is not neutral for text: wrong
  answers lower those answers by 3 points. Transfer from synthetic
  arithmetic to language is usually sought in larger models with
  pre-training on real text (Razeghi et al. 2022 relate arithmetic to term
  frequency in the pre-training data); here it shows at 8.9M parameters
  and is controlled by the notation alone. Across notations a problem
  seen only in digits reaches words through a digit line written in the
  answer (66% of held-out products, against 0–6% without one), and not
  when that line is dropped or the model is eight times larger (F29,
  F30, F34).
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
numbers into digits in the tokenizer; train the lengths you need. For a
general model: add the skills on top of the text in records a skill,
with enough text epochs that they cost it nothing (30 at 8.9M and
128,000 records a skill); spread them over the
whole run under a strict gate; write the problems in words as well as
in digits; never let a wrong answer into the data; and keep the skills
in every phase, a chat phase included; and let an answer in words
write the problem in digits first. These
rules already shape the corpus (`nsm/core/symbolic.py`, datasets 0.14.0
and 0.15.0) and its training stream (`training/`), and the main model's
config trains with them (`training/configs/qwen3-s.toml`).

## 7. Limitations and what is next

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
- `progressions_next` is not learned at 0.86M (76–86%), even with its
  sums and differences of three digits or more written in columns: one
  of up to 35 lines goes wrong, most often a digit taken from the wrong
  place. It is learned in the 8.9M main model, but not alone at the
  same depth and width (88% at best after 10,000 steps, one seed).
- The main model's results come from one corpus version, two sizes and
  three seeds an arm. More epochs repeat the same text: whether more
  distinct text, rather than 30 epochs of the same, makes 128,000
  records a skill free as well is not measured
  ([training/skills-over-text.md](../training/skills-over-text.md)).
- A fact seen only in digits is answered straight in words in 9–30% of
  cases at 0.8M, whatever the form of the records (F30), and 3–17% at
  6.4M with one seed (F34). The release model with the `via` form is
  measured cleanly only from datasets 0.20.0, which keeps the probe's
  facts out of the release's steps.
- The chat phase was run at two lengths: 2% more steps without skill
  rows (it erases half the skills, F28) and 3,233 steps with them (it
  keeps them but costs the text, F35). A phase of about 700 steps with
  skill rows is not measured. The curve of F35 has one seed a point, and
  M at an hour is not measured.
- The transfer to text is measured on the corpus's own held-out
  records, synthetic like the training data. On text written by people
  (Belebele in four languages, SVAMP in English) the chat models answer
  at the level of a guess, with the skills or without them (F37). Whether
  the skills help a model that reads such text, one trained on some of
  it or a larger one, is not measured; `training.skills_over_text.human`
  asks the same questions of any run.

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
The main model's runs are `python -m training.cloud up
training/cloud-skills-over-text.yml` (and
`-recipe.yml`, `-epochs.yml`, `-chat.yml`), and their tables and figure
`python -m training.skills_over_text.analyze` (the chat runs asked in
the chat template by `training.skills_over_text.chat_eval` and
`training.bench --chat` first); each run's metrics, config
and final summary are committed in `training/runs/` (the per-token losses
and answers are not, for size).

## References

- Abbe, Bengio, Lotfi, Sandon & Saremi 2024, *How Far Can Transformers Reason? The Globality Barrier and Inductive Scratchpad*, NeurIPS 2024, arXiv 2406.06467.
- Bandarkar et al. 2024, *The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants*, ACL 2024, arXiv 2308.16884.
- Chen et al. 2023, *Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models*, NeurIPS 2023, arXiv 2307.14430.
- Cho et al. 2024, *Position Coupling: Improving Length Generalization of Arithmetic Transformers Using Task Structure*, NeurIPS 2024, arXiv 2405.20671.
- Graves, Bellemare, Menick, Munos & Kavukcuoglu 2017, *Automated Curriculum Learning for Neural Networks*, ICML 2017, arXiv 1704.03003.
- Kazemnejad, Padhi, Natesan Ramamurthy, Das & Reddy 2023, *The Impact of Positional Encoding on Length Generalization in Transformers*, NeurIPS 2023, arXiv 2305.19466.
- Lee, Sreenivasan, Lee, Lee & Papailiopoulos 2023, *Teaching Arithmetic to Small Transformers*, ICLR 2024, arXiv 2307.03381.
- Matiisen, Oliver, Cohen & Schulman 2017, *Teacher-Student Curriculum Learning*, arXiv 1707.00183.
- McCloskey & Cohen 1989, *Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem*, Psychology of Learning and Motivation 24, 109–165.
- McLeish et al. 2024, *Transformers Can Do Arithmetic with the Right Embeddings*, NeurIPS 2024, arXiv 2405.17399.
- Nye et al. 2021, *Show Your Work: Scratchpads for Intermediate Computation with Language Models*, arXiv 2112.00114.
- Patel, Bhattamishra & Goyal 2021, *Are NLP Models really able to Solve Simple Math Word Problems?*, NAACL 2021, arXiv 2103.07191.
- Razeghi, Logan IV, Gardner & Singh 2022, *Impact of Pretraining Term Frequencies on Few-Shot Numerical Reasoning*, Findings of EMNLP 2022, arXiv 2202.07206.
- Wang, Nichani, Bietti, Damian, Hsu, Lee & Wu 2025, *Learning Compositional Functions with Transformers from Easy-to-Hard Data*, COLT 2025, arXiv 2505.23683.
- Wei et al. 2022, *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, NeurIPS 2022, arXiv 2201.11903.
- Wies, Levine & Shashua 2022, *Sub-Task Decomposition Enables Learning in Sequence to Sequence Tasks*, ICLR 2023, arXiv 2204.02892.
- Zhou et al. 2024, *Transformers Can Achieve Length Generalization But Not Robustly*, arXiv 2402.09371.
