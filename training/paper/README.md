# Small language models on the NSM corpus: a first training run

*A sub-paper of the corpus paper. Sections 1–4 were written and
committed before any model was trained (pre-registration, 2026-12-10);
section 5 reports what came out, and changes nothing above it. A change
made to the plan after a run started is listed in section 5 with its
reason.*

## 1. Question

Can a model of a few million parameters, trained only on this corpus,
learn its language and answer its questions: keep track of who has
what, where a thing is, and what someone believes, from the text alone?
And how much does doubling the model help?

This is the baseline for every later comparison: other architectures
(a Qwen4-style hybrid next), other dataset versions and other sizes are
measured against it, on the same evaluation.

## 2. Hypotheses and success criteria

Fixed before training. "Final" is the model after the last epoch; the
best epoch by valid loss is reported too, but is not what is judged.

**Criteria.** A model works if it meets 1–3. Criterion 4 is the test of
what the corpus is meant to teach, and may fail.

1. **It learns the corpus.** In every language, its bits per character
   on `valid` are at most half of what `gzip -9` gets on the same file
   (en 1.557, es 1.518, pl 1.573, uk 1.927), and at most 10% above its
   bits per character on a sample of `train` (every 20th record): it
   learned, not memorized.
2. **It writes valid text.** Of the words in its greedy continuations of
   ten fixed story openings per language, at most 1% are words `train`
   never shows; and at least 9 of 10 continuations per language read as
   grammatical, in the corpus's style, to the author.
3. **It answers what it read.** At least 80% of the answers of `valid`,
   averaged over the languages, are given exactly; and in every language
   more than the majority baseline gives (the most common answer to
   questions that begin with the same two words, counted on `train`).
4. **It carries over.** On `bench/` (texts no dataset holds), it passes
   more questions than the majority baseline in every language; and its
   answer accuracy on `probe` (combinations, words and names `train`
   never shows) is within 10 points of `valid`.

**Hypotheses.**

- H1. Both sizes meet criteria 1–3.
- H2. M gives more answers of `valid` right than S (paired, exact
  McNemar test on the answers, p < 0.05, seed 0).
- H3 (exploratory). Accuracy on `probe` is lower than on `valid`, and
  the gap is largest for the held-out names and words.

## 3. Setup

**Data.** Datasets version 0.1.0 (git tag `datasets-v0.1.0`, the sha256
of every file in `datasets/stats.json`): English, Spanish, Polish and
Ukrainian together, every record of `train`. A record longer than the
512-token context with its separators is dropped: 223 records, the
`figure` dot pictures of about 10,000 tokens each, 10% of all tokens.
The same filter applies to `valid` and `probe`.

**Tokenizer.** Byte-level BPE with 8,192 tokens, trained on `train` of
the four languages only (`training/tokenizers/bpe8k-d0.1.0/`), so the
words held out for `probe` stay unseen yet encodable. `<|endoftext|>`
stands between records.

**Models.** A Qwen3-style decoder (transformers' `Qwen3ForCausalLM`,
randomly initialised): pre-norm RMSNorm, QK-norm, rotary positions,
SwiGLU, no biases, tied embeddings, full multi-head attention, context
512.

| | width | layers | heads | FFN | parameters | of them embedding |
|---|---:|---:|---:|---:|---:|---:|
| S | 256 | 8 | 4 | 768 | 8.9M | 2.1M |
| M | 384 | 8 | 6 | 1024 | 17.3M | 3.1M |

**Training.** Each sequence starts with `<|endoftext|>` and holds whole
records in a shuffled order, a new order each epoch; the rest is padding
outside the loss. AdamW (β 0.9, 0.95; weight decay 0.1 on matrices),
learning rate 1e-3, 200 steps of warm-up, constant, then a linear decay
to 0 over the last 20% of steps; 32 sequences of 512 tokens a step,
gradient clipping at 1, bf16 autocast, 10 epochs. Seed 0 for both sizes
first; then seeds 1 and 2.

**Compute.** One laptop GPU (NVIDIA RTX A2000, 8 GB), Windows, PyTorch
2.13, transformers 5.14. Every run's `run.json` records the exact
versions, the commit and the time taken.

## 4. Evaluation

On `valid`, `probe` and every 20th record of `train`, in each language:

- **Bits per character**, in all and split into the text and the
  answers. An answer is a line "< …" after its "<", with the line break
  or the record's end that closes it. Characters are counted the same
  way as the bits, so the parts add up.
- **Answers given exactly.** An answer is right when, at each of its
  tokens and its close, the most likely next token is the true one:
  exactly the line greedy decoding writes after "<", given the record
  up to there.
- **Per record type**, the answers right, summed over languages.
- **Samples**: the greedy continuation of the first sentence of ten
  stories of `valid` per language, one per scenario, after each epoch;
  the words `train` never shows are counted.
- **bench**: each case of `bench/cases/` asked as `bench/run.py` asks it
  (the text, "> question", "<"; greedy; the first line), scored by the
  bench's own rules: an answer to a question is its first sentence, and
  a reason given after it must be right too.
- **Baselines**: `gzip -9` of each file, and the majority answer by the
  first two words of the question (from `train`) for `valid`, `probe`
  and `bench`.

Every answer of the final model is kept with its result and bits
(`eval/d0.1.0/answers.jsonl.gz`), and the loss of every token
(`token_losses.npz`), so models can be compared item by item later, by
McNemar's test on answers and paired differences on bits. Seeds give
the spread; a difference smaller than the spread over seeds is not
claimed.

## 5. Results

Six runs: S and M, seeds 0, 1 and 2, ten epochs each on datasets 0.1.0.
The numbers are those of the final models, mean ± standard deviation
over the three seeds. Every table is written by `python -m
training.report` into [`tables/`](tables/), from the files under
`runs/`. Valid loss was lowest after the last epoch in every run, so
the best and the final model are the same. A seventh run, with a
tokenizer that makes no name a token, is in section 5.6; S on datasets
0.2.0, with thousands of names, in section 5.8.

| | S (8.9M) | M (17.3M) | baseline |
|---|---:|---:|---:|
| valid, bits per character | 0.107 ± 0.000 | 0.105 ± 0.000 | gzip -9: 1.644 |
| train sample, bits per character | 0.095 ± 0.000 | 0.090 ± 0.000 | — |
| valid, answers given exactly | 86.2 ± 0.8% | 88.2 ± 0.8% | majority: 19.7% |
| probe, answers given exactly | 62.2 ± 1.6% | 65.1 ± 1.5% | majority: 20.5% |
| probe, without what train never shows (5.5) | 79.2 ± 2.0% | 82.8 ± 1.9% | majority: 26.1% |
| bench, questions passed (220) | 48.2 ± 3.9% | 49.1 ± 1.2% | majority: 15.0% |
| training, minutes | 42 | 62 (seeds 1 and 2) | — |

![Learning curves: bits per character on valid, answers given exactly on valid and probe, by tokens seen](figures/learning_curves.svg)

More: [all results](tables/results.md), [per language](tables/languages.md),
[per record family](tables/families.md), [paired tests](tables/paired.md),
[probe by what is held out](tables/probe.md), [held-out names swapped
for seen ones](tables/swap_names.md), [by model size](tables/sizes.md),
[samples](samples.md).

### 5.1 Criteria, as registered

Judged per run in [tables/criteria.md](tables/criteria.md). Two of the
criteria turned out to measure something other than what the study
asks; section 5.5 reads them again.

1. **Fails in every run, on its second half.** On valid, bits per
   character are at most 7% of what gzip gets, in every language: far
   under the half allowed. But in the worst language, Polish, they are
   1.16–1.17 times those of the train sample for S and 1.20–1.22 times
   for M, over the 1.1 allowed. S keeps within 1.1 in English and
   Spanish (but for seed 2's English, at 1.101); M goes over it in
   every language. The gap opens at the end. At seed 0 the
   worst ratio stays at or under 1.08 (S) and 1.09 (M) through epoch 8,
   and passes 1.1 in the learning-rate decay of epochs 9 and 10. Valid
   bits per character fall after every epoch of every run: the models
   do not get worse on valid, they get better on train faster. The
   larger model has the wider gap.
2. **Words: passes. Reading: open.** Every word of every continuation,
   in every run and language, is one `train` shows. The reading for
   grammar and style is the author's and is not yet done
   ([samples.md](samples.md)). A first reading of the 40 continuations
   of M seed 0 finds no ungrammatical sentence and none off the
   corpus's style. Nine of the 40 have a mistake of content:
   - a second person gets the first one's name ("Rachel gave the big
     phone to Rachel");
   - a person's languages contradict the opening sentence;
   - an answer contradicts the model's own text ("Is it true that the
     cat is called Fluffy?" answered "No.");
   - a Ukrainian syllogism is answered «Невідомо» where the text gives
     «Ні».
3. **Passes in every run.** Valid answers are 85.7–88.9%. In every
   language they are far above the majority answer; the lowest is S in
   Ukrainian, 84.6% against 21.2%.
4. **Fails in every run, on probe.** The bench part passes: every run
   beats the majority answer in every language, the closest being
   M seed 0 in Polish at 19 of 47 against 10. But probe is 23–24 points below valid
   (S 62.2% against 86.2%, M 65.1% against 88.2%), over the 10 allowed.

### 5.2 Hypotheses, as registered

**H1 is not supported by the letter.** No run meets criterion 1, and
only because of its second half. Criterion 2 on word counts and
criterion 3 hold for both sizes. Section 5.5 explains why that second
half does not measure what it was meant to.

**H2 is supported as registered, but seed 0 overstates it.**
- At seed 0, 1,063 valid answers are right only for M and 394 only
  for S (exact McNemar p = 4e-71).
- Seed 2 agrees (1,004 against 411). Seed 1 does not: 732 against 718,
  p = 0.73.
- Two seeds of the same size differ by about as much, with p as low as
  2e-22 ([paired tests](tables/paired.md)). The test compares two
  particular models, and the seed alone moves their answers about as
  much as doubling the size does.
- Over the three seeds, M is 1.9 points ahead on valid (88.2 ± 0.8%
  against 86.2 ± 0.8%) and 2.9 points on probe. Both gaps are more than
  the spread over seeds, so by the rule of section 4 the gain is
  claimed.
- On the bench the two sizes are level: 49.1% against 48.2%.

**H3 is supported by the letter, but not for the reason it implies.**
Answers given exactly on probe, by what it holds out:

| held out | answers | majority | S | M |
|---|---:|---:|---:|---:|
| scene | 428 | 13.8% | 90.7 ± 3.5% | 94.9 ± 4.2% |
| colour | 1854 | 25.1% | 74.9 ± 3.0% | 79.1 ± 2.2% |
| name: other answers | 1936 | 31.4% | 84.2 ± 0.5% | 86.2 ± 0.8% |
| name: the answer is the name | 1164 | 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| arithmetic | 128 | 1.6% | 29.7 ± 6.2% | 47.7 ± 12.2% |
| word: other answers | 8 | 37.5% | 58.3 ± 7.2% | 54.2 ± 7.2% |
| word: its meaning | 24 | 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| **all but the name written out and the word's meaning** | 4354 | 26.1% | 79.2 ± 2.0% | 82.8 ± 1.9% |

![Probe answers given exactly, by what is held out](figures/probe.svg)

- **Names: the models know who it is, but cannot write a name they
  never saw.** No run gives a held-out name as an answer: 0 of 1,164,
  in all six runs. Where a held-out name is in the record but the
  answer is something else, the models are about as good as on valid
  (84–86%). The next part says why.
- **Words: no evidence either way.** Of the 32 answers, 24 ask for the
  meaning of a held-out word ("What is the meaning of “to invent”?"), or
  for that word given its meaning. The record holds nothing but the
  question, and `train` never shows the word, so no model of this
  corpus can give these answers. The other 8 are about the words of a
  sentence (how many there are, whether it is a question).
- **Sums.** The held-out sums show the largest gain from size: 30 ± 6%
  for S against 48 ± 12% for M.
- **Scenes and colours.** Held-out scenes and colour pairs carry over:
  91–95% and 75–79%.

**Why no held-out name.**
- What the models write instead is a name `train` shows, such as
  "Samuel." where the answer is "Emma.".
- They do follow who did what. Swap the held-out name for one `train`
  shows and ask the same questions (`python -m training.swap_names`;
  English and Spanish, where names do not decline): the answers that
  are the name go from 0% to 96%, in every run
  ([tables/swap_names.md](tables/swap_names.md)).

  | answers | n | S: held | S: swapped | M: held | M: swapped |
  |---|---:|---:|---:|---:|---:|
  | the answer is the name | 580 | 0.0 ± 0.0% | 96.2 ± 0.2% | 0.0 ± 0.0% | 96.6 ± 0.3% |
  | other answers | 971 | 83.9 ± 0.1% | 88.4 ± 2.3% | 86.6 ± 0.7% | 91.0 ± 2.1% |

- What they cannot do is copy a name they have never written. Each
  language of the corpus uses only 50 names, and each appears
  3,300–5,500 times in `train`.
- The tokenizer, trained on that text, has made every one of the 200
  names a single token. A held-out name is two to four pieces that
  `train` never shows together.
- A direct test ([tables/names.md](tables/names.md),
  `python -m training.names`) asks who gave a book, in a two-sentence
  story in each language. The giver is a name of four kinds:

| the giver is | tests | S | M |
|---|---:|---:|---:|
| a name of this language | 40 | 100% | 100% |
| a name of another language | 36 | 92% | 84% |
| a held-out name | 32 | 0% | 0% |
| an invented name | 12 | 0% | 0% |

- So the models do copy a name from the text, even from another
  language or alphabet, but only a name they know as one of the 200
  name tokens.
- Any other word in that place is not a person to them. They answer
  with the woman who got the book, the only name they know in the
  story: at seed 0, S does so 34 times and M all 44 times out of 44.
- Two changes could teach a model to copy:
  - a tokenizer that makes no name a token of its own (section 5.6);
  - many more names, each of them rare: a change to the corpus.

### 5.3 Languages, families and the bench

![Answers given exactly per language](figures/languages.svg)

**Languages.** The four languages are close. Valid answers are
84.6–87.2% for S and 86.2–89.0% for M, with Ukrainian the lowest. The
Ukrainian gap comes from 175 answers of the `define` and `newword`
records, which ask for an example sentence. The text does not fix the
names and things of that example, so no model gives it exactly: 0 of
175 in every run. Without them Ukrainian is level with the others (M
seed 0: 89.6% instead of 87.0%). Exact match cannot score such answers;
a later evaluation should check the example's form instead.

![Answers given exactly on valid, by record family](figures/families.svg)

**Families.** Story packs are learned well. Of 38 packs, 23 (S) and 27
(M) are at or above 90%, and none is below 77%. The weakest families
need a count, a calculation or a lookup across the text:

| family | S | M |
|---|---:|---:|
| calendar | 3% | 3% |
| clock | 8% | 4% |
| relation | 31% | 30% |
| grid | 33% | 35% |
| people | 34% | 38% |
| arithmetic | 38% | 47% |

Size helps most on estimate and program (12 points each), and on kinds
and arithmetic (9 points each).

![bench: questions passed, by skill](figures/bench.svg)

**Bench.** The best skills are talk, space, holiday, why and rules, at
75–100%. Of the four skills with one or two questions each (clock,
program, sequence, words), only sequence is passed, once.

### 5.4 Deviations from the plan

- **M seed 0's time.** Bench and query tests shared the GPU with it.
  It ran at 21.8k tokens a second for 106 minutes, against 37k and 62
  minutes for seeds 1 and 2. Its results are not affected, but its time
  is not comparable.
- **M seed 1 ran twice.**
  - The first run stopped at step 3,480 of 9,487 (epoch 3.7), with no
    error in its log, most likely when the computer went to sleep.
  - It was started again from scratch, with the same seed and the
    computer kept awake.
  - Only the second run is reported.
- **S seed 0 started twice.**
  - The first start evaluated in batches that overflowed the GPU's
    memory, and trained about five times slower.
  - It was stopped, evaluation was limited to 8,192 tokens a batch, and
    the run started again from scratch.
- **A line-break fault in the data.**
  - In datasets 0.1.0, 342 Ukrainian `defrule` records (316 in train,
    26 in valid) end with a line break. The files therefore hold three
    line breaks where two separate records, and the next record starts
    with an empty line.
  - Training used the files as they are; only the lookup of a record's
    type strips the break.
  - The fix is in review for the next datasets version.
- **The no-names run's time.** For about its first 3,900 of 11,510 steps the
  computer's GPU was slowed by its heat and power limits, to 5.7k
  tokens a second; after that it ran at about 52k. The run took 188
  minutes. Its results are not affected, but its time is not
  comparable.
- **Criterion 2's reading** is still to be done by the author.
- **2XS seeds 1 and 2** were not in the registered procedure of 5.7.
  They were added after seed 0, because 2XS lay so close to the lines.
  They do not change the answer.
- **The bench was graded again.** After the runs, its rules became
  stricter: an answer to a question is its first sentence, and a
  reason after it must be right too. Every saved answer was graded
  again by the new rules, and the totals here are the new ones. Each
  run loses 0 to 6 of 220, and the majority baseline loses one. The
  bench part of criterion 4 passes under both rules.

### 5.5 The criteria, read again

*Written after the results. Sections 2–4 stay as registered; this says
where they measure something other than the study's question, which is
whether a model generalizes: answers questions about texts it never
saw.*

- **Criterion 1, second half: a limit on memorization, which the study
  never set out to avoid.**
  - The gap is small: 0.012 bits per character for S and 0.015 for M,
    at most 0.019 in Polish. A ratio of two numbers this close to zero
    makes it look large.
  - Valid improves after every epoch of every run, decay included, so
    what the models remember of `train` costs them nothing on new
    texts.
  - The first half, which tests that the models learn the corpus,
    passes by far in every run. Read this way, criterion 1 holds, and
    so does H1: both sizes meet criteria 1–3.
- **Criterion 4, probe: about a fifth of probe needs what `train`
  never shows.**
  - 1,164 of its 5,542 answers are a held-out name written out, which
    the models cannot do (5.2).
  - 24 are the meaning of a held-out word, or that word for its
    meaning, which no record holds.
  - Without these 1,188 answers, probe is 79.2 ± 2.0% for S and
    82.8 ± 1.9% for M: 4.5–8.0 points below valid, within the 10
    allowed, in every run. The bench part passes as registered, so read
    this way criterion 4 holds too.
- **What the models generalize to.**
  - New texts: 86–88% on valid.
  - New combinations of names, colours, things and scenes: 79–83% on
    probe without the answers above, and 96% where a held-out name is
    swapped for a seen one.
  - What they do not do is write out a name or word they never saw.
    That is copying, not understanding, and `train` never asks for it.

### 5.6 A tokenizer with no name as a token

One more run tests the first change of section 5.2.

- **Tokenizer.** `bpe8k-nonames-d0.1.0` is trained like `bpe8k-d0.1.0`,
  with 8,192 tokens on the same `train` text. Before training, every
  person's name is taken out of that text: every form of every name, the
  held-out ones too, in all four languages (`python -m training.tokenizer
  --no-names`). No name is then a token of its own. A name of the corpus
  takes 2–7 tokens, 3.3–3.7 on average by language. Held-out names take
  about as many tokens as before ([tables/names.md](tables/names.md)).
- **Run.** S, seed 0, otherwise as before
  ([configs/qwen3-s-nonames.toml](../configs/archive/s-nonames.toml)).
  The same text takes 18% more tokens. Ten epochs are therefore 11,510
  steps instead of 9,486, so this model also trains 21% longer.

| | S seed 0 | S, three seeds | S, no name tokens |
|---|---:|---:|---:|
| valid, bits per character | 0.107 | 0.107 ± 0.000 | 0.106 |
| valid, answers given exactly | 85.9% | 86.2 ± 0.8% | 86.1% |
| probe, bits per character | 0.679 | 0.711 ± 0.028 | 0.541 |
| probe, answers given exactly | 61.2% | 62.2 ± 1.6% | 63.2% |
| probe, without what train never shows (5.5) | 77.9% | 79.2 ± 2.0% | 80.5% |
| bench, questions passed (220) | 97 | 106 ± 8.5 | 127 |

- **Valid is unchanged.** The two seed-0 models differ on 652 and 689
  answers (p = 0.33).
- **Probe costs fewer bits.** Its answers show where. At seed 0, an
  answer that is a held-out name costs 47.5 bits on average, against
  62.6. The other groups of probe change by half a bit or less.
- **Probe answers.** They are 2 points above seed 0 (289 against 178
  answers that only one model gets right, p = 3e-7). That is still
  within the spread of the three S seeds (61.2–64.0%).
- **Bench.** The model passes 127 of 220, 13 more than the best S seed
  and 17 more than the best M. With one seed and 21% more steps, this
  is a hint, not a result.

The names test of section 5.2, with one more measure: whether the answer
at least starts with the name's first token.

| the giver is | tests | S | M | S, no name tokens |
|---|---:|---:|---:|---:|
| a held-out name: the answer is the name | 32 | 0% | 0% | 0% |
| a held-out name: the answer starts with its first token | 32 | 0% | 0% | 88% |
| an invented name: the answer is the name | 12 | 0% | 0% | 0% |
| an invented name: the answer starts with its first token | 12 | 0% | 0% | 100% |

- **The model now copies the name's first token.** Then it ends the name
  as a name it knows that starts the same way: Robert → Ryan,
  Emma → Emily, Carmen → Charlotte, Tremon → Thomas, Kalvia → Kacper,
  Зоряна → Злата.
  - Of the answers for held-out names, 27 of 32 are names `train`
    shows; for invented names, 10 of 12.
  - On probe, still no answer is a held-out name: 0 of 1,164. With the
    name swapped for a seen one, 558 of 580 are right (96%), as for the
    other models.
- **The tokenizer was one cause.** With a token for each of the 200
  names, every name in training is one of those tokens. A model learns
  to pick one of them where a name goes, never to copy part of a name.
  At seed 0, S gives the first token of a held-out name a probability
  near 0. Without name tokens, every name is several tokens, and the
  model learns to copy the first one from the text: for a held-out
  name, with a probability of 0.87 on average.
- **The corpus is the other, most likely.** Each language has 50 names,
  each seen thousands of times. After the first token, finishing the
  name from memory pays better in training than copying on. Many
  names, each of them rare, would make copying pay.
- **Two confounds.** There is one seed, and 21% more steps. They may
  explain the bench, but not the first token. In the names test, no
  run of either size or seed with the first tokenizer starts a single
  answer for a held-out name correctly.

### 5.7 How small a model can be

*Registered on 11 December 2026, before the runs.*

How small can a model be and still answer about as well as S?

- **Sizes.** S is made smaller in four steps, each about half the one
  before. Everything else is as for S: the tokenizer, the data, ten
  epochs, a learning rate of 1e-3.

  | config | width | layers | heads × size | FFN | parameters | of them, the embedding |
  |---|---:|---:|---:|---:|---:|---:|
  | S | 256 | 8 | 4 × 64 | 768 | 8.92M | 2.10M |
  | XS | 192 | 6 | 3 × 64 | 576 | 4.45M | 1.57M |
  | 2XS | 128 | 6 | 2 × 64 | 384 | 2.33M | 1.05M |
  | 3XS | 96 | 4 | 3 × 32 | 288 | 1.27M | 0.79M |
  | 4XS | 64 | 4 | 2 × 32 | 192 | 0.74M | 0.52M |

- **No large loss** means both of these, against the mean of S's three
  seeds:
  - valid answers given exactly are at most 5 points lower: at least
    81.2%;
  - probe answers without what `train` never shows (5.5) are at most 5
    points lower: at least 74.2%.

  Five points is six times the spread of S's seeds on valid (± 0.8)
  and more than twice that on probe (± 2.0), so a fall that large is
  not chance.
- **Procedure.** Every size trains with seed 0. The smallest size that
  passes then trains with seeds 1 and 2; it is the answer if the mean
  of its three seeds passes. If it does not, the next size up is
  checked the same way.
- Bits per character, the bench and each language are reported, but
  not judged.
- **Limit.** The learning rate is S's. Smaller models often train best
  with a higher one, so a smaller size might pass with its own
  learning rate.

**Results.** The smallest size with no large loss is **XS, 4.45M
parameters**, half of S.

![Answers given exactly on valid and on probe without what train never shows, and bits per character on valid, by model size](figures/sizes.svg)

| config | parameters | seeds | training, minutes | valid answers | probe, without what `train` never shows | passes |
|---|---:|---:|---:|---:|---:|---|
| 4XS | 0.74M | 1 | 10 | 66.5% | 61.2% | no |
| 3XS | 1.27M | 1 | 12 | 76.5% | 69.3% | no |
| 2XS | 2.33M | 3 | 19 | 81.1 ± 0.1% | 74.3 ± 0.5% | no: valid by 0.2 points |
| XS | 4.45M | 3 | 26 | 84.0 ± 0.8% | 78.2 ± 1.7% | yes |
| S | 8.92M | 3 | 42 | 86.2 ± 0.8% | 79.2 ± 2.0% | (the reference) |
| *pass line* | | | | *81.2%* | *74.2%* | |

Training minutes are the mean over seeds, for ten epochs (138M
tokens) on the one laptop GPU of section 3; evaluation adds 1–3
minutes. Time falls more slowly than size: XS has half of S's
parameters and trains in 61% of its time, 4XS a twelfth of them in a
quarter of it.

More: [the whole table, with the bench and per record
family](tables/sizes.md).

- **The procedure, as registered.** At seed 0 XS was the smallest size
  that passed. 2XS missed both lines, by 0.2 and 0.5 points. XS seeds 1
  and 2 then passed too: the mean of its three seeds is 2.7 points
  above the valid line and 4.0 above the probe line.
- **Beyond the plan, 2XS also trained with seeds 1 and 2**, because at
  seed 0 it lay within one S spread of both lines. Its three seeds pass
  the probe line by 0.1 points, but all three miss the valid line, so
  its mean misses by 0.2. The seeds of 2XS agree closely (± 0.1), so
  the miss is not chance, but it is small: 2XS is on the line rather
  than clearly below it.
- **What a smaller model loses is counting and calculation.** Most
  story packs, and dialogue (`talk`), lose 0–3 points from S down to 2XS,
  and about 5 at 3XS. The families that fall far are those
  that need counting, numbers or calculation. From S to 2XS:
  - number sequences fall from 54% to 17%;
  - numbers, from 80% to 46%;
  - estimates, from 56% to 21%;
  - arithmetic, from 38% to 19%;
  - quantifiers in stories, from 79% to 53%;
  - counting in stories, from 89% to 72%.

  So for plain story texts 2.3M parameters are enough, and 1.3M lose
  about 5 points. The total score sets the line higher only because of
  these families.
- **All four languages lose about the same.** From S to XS valid falls
  by 1.9–2.5 points per language, and to 2XS by 4.9–5.6. Ukrainian is
  the lowest at every size, as it is for S and M.
- **The embedding.** With 8,192 tokens it is 24% of S's parameters,
  35% of XS's and 71% of 4XS's. At the smallest sizes most parameters
  hold the vocabulary, and little is left for the layers.
- **The bench** falls with size too, but its spread between seeds is
  as large as the steps: 45.6 ± 3.0% for XS, 48.2 ± 3.9% for S.

### 5.8 Many names, each of them rare

The test that 5.6 proposed. Datasets 0.2.0 name the people of each
record anew, from thousands of real first names and surnames of each
language, declined as its grammar declines them. A person is called by
a first name alone, by a full name and then the first name, or by a
title and a surname. Everything else is drawn as in 0.1.0.

- **Data.** A first name is in 11–41 records of `train` on average, by
  language, not about 1,000; a surname in 3–4. One name and one surname
  in 20 are held out: no record of `train` or `valid` holds them, and
  `probe` gains about 160 stories of people named from them.
- **Tokenizer.** `bpe8k-d0.2.0`, learnt like `bpe8k-d0.1.0` on the new
  `train`. A name of the 50 now takes 1–4 tokens, about 2 on average;
  a held-out one 2–4 ([tables/names.md](tables/names.md)).
- **Run.** S, seed 0, otherwise as before. Names take more tokens, so
  ten epochs are 11,415 steps instead of 9,486, and the run trains 20%
  longer (56 minutes).

| | S seed 0, datasets 0.1.0 | S seed 0, datasets 0.2.0 |
|---|---:|---:|
| valid, bits per character | 0.107 | 0.176 |
| valid, answers given exactly | 85.9% | 85.2% |
| probe, answers given exactly | 61.2% | 84.3% |
| probe, answers that are a held-out name | 0.0% of 1,164 | 87.1% of 2,466 |
| probe, without what train never shows (5.5) | 77.9% | 83.2% |
| bench, questions passed (220) | 97 | 116 |

- **The columns are scored on different texts.** The stories are the
  same, their people are not. A name that train never shows cannot be
  guessed, so valid costs more bits. Valid answers stay within a point.
- **On probe, the model gives back held-out names.** 87.1% of the
  answers that are such a name are right. No run on 0.1.0 got any.

The names test of 5.2 and 5.6, with one more group: three names of each
gender from each language's list that the split holds out.

| the giver is | tests | S on 0.1.0, three seeds | S on 0.2.0 |
|---|---:|---:|---:|
| a held-out name of the 50: the answer is the name | 32 | 0% | 69% |
| a held-out name of the lists: the answer is the name | 24 | 0% | 83% |
| an invented name: the answer is the name | 12 | 0% | 92% |

- **The model writes out a name it never saw.** It copies the whole
  name, with the usual tokenizer, not only its first token (5.6).
- **The misses end the name as a longer one it knows, or cut it short:**
  Robert → Rober (4 of 4), Богдан → Богуслав or Богусан (4 of 4),
  Зоряна → Зореслава (2 of 4), Ahmed → Ahum, Eldridge → Elden,
  Ileen → Irleen, Zorbin → Zulbin.
- **The corpus was the main cause.** With 50 names, each seen about a
  thousand times, finishing a name from memory paid better than copying
  it. With thousands of rare names, copying pays.
- **Two confounds.** There is one seed, and 20% more steps. Neither
  explains a change from 0% in all seven earlier runs to 69–92%.

### 5.9 What it suggests

- These models generalize, in all four languages, to new texts and to
  new combinations of what they have seen. The one thing they cannot
  do is write out a name they never saw.
  - Part of the reason is the tokenizer: without name tokens a model
    copies the first token of a new name, then ends it as a name it
    knows (5.6).
  - The rest was the corpus's few, frequent names. On datasets 0.2.0,
    with thousands of names, each seen only a few times, S writes out
    69–92% of the names it never saw (5.8).
- Exact match is a poor judge where the answer is free:
  - an example sentence (5.3);
  - the meaning of a word the model was never given.

  These answers should be scored another way, or left out of the
  rates.
- The gap to train opens in the learning-rate decay, while valid still
  improves. A longer run would show whether valid keeps falling.
- Half of S, 4.45M parameters, answers almost as well (5.7). Below that
  the stories still hold, and what is lost is counting and
  calculation. A test of a small model on this corpus therefore says
  most about those families.
- The seed changes the answers about as much as doubling the size, so
  comparisons between models need several seeds, not a paired test on
  one.

## 6. Reproducing

```
python -m training.tokenizer
python -m training.train training/configs/qwen3-s-plain.toml --seed 0   # and --seed 1, --seed 2
python -m training.train training/configs/qwen3-m.toml --seed 0   # and --seed 1, --seed 2
python -m training.tokenizer --no-names                            # section 5.6
python -m training.train training/configs/qwen3-s-nonames.toml --seed 0
python -m training.train training/configs/qwen3-xs.toml --seed 0    # section 5.7; and --seed 1, --seed 2
python -m training.train training/configs/qwen3-2xs.toml --seed 0   # and --seed 1, --seed 2
python -m training.train training/configs/qwen3-3xs.toml --seed 0
python -m training.train training/configs/qwen3-4xs.toml --seed 0
python -m training.baselines
python -m training.bench <run>
python -m training.swap_names    # held-out names swapped for seen ones
python -m training.report
python -m training.ask <run>    # ask a trained model
python -m training.names         # the names test (sections 5.2, 5.6 and 5.8)
git checkout datasets-v0.2.0     # section 5.8: datasets 0.2.0
python -m training.tokenizer
python -m training.train training/configs/qwen3-s.toml --seed 0
```

The weights of every run are on the Hugging Face Hub (private for now):
`Nayjest/nsm-lm`, one folder per run; the dataset version is
`Nayjest/nsm-corpus` at revision `v0.1.0`.
