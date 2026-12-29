# Thinking on text questions: does model S answer chains better when it writes the steps?

In short: **no, not at this size and budget.** Model S answers questions
of two steps or more right at once 29% of the time. Trained 800 more
steps with the intermediate facts written in a thinking block, it is
right 28.0% (always thinking) and 30.0% (thinking only past one step),
against 29.5% for the same steps without thinking, on questions worded
as no record words them. The decision rule asked for +10 points; neither
arm comes close. Always thinking also costs 8 bench checks of 977. The
model rarely writes the right steps (12–18% of its thinking matches the
facts it needs); when it does, the answer is right 74–84% of the time.
So the corpus keeps answering text questions at once, and nothing goes
into the corpus or the training from this experiment.

Symbolic records already write their steps where one pass is not
enough (`written=` in `nsm/core/symbolic/base.py`), and the
skill_unlock experiments E1–E4 measured thinking on multiplication.
Text records (facts, word problems, episodes, mind) answer at once.
This folder asks whether the main model S answers multi-step text
questions better when it first writes the intermediate facts.

## Records with chains

`hops.py` counts the steps of a question from the record's world state.
No record type stores this number.

| family | record type and kinds | steps |
|---|---|---|
| relation | `relation` born, kin (and their short kinds) | path between the two people in the graph of told facts: 2–4 |
| logic | `logic` all, none, chain, some; questions of a person | premises applied: 1–2 |
| people | `people` boss, place, couple, person | bosses up the chain (1–3), ties along the path (2–3), additions (1–2) |
| mind | `mind` moved | where it is (1), where one will look (1 or 2), whether one knows (look + 1), where one thinks another will look (3) |

Questions with no chain («we don't know», questions of everyone,
surprise) are not counted.

`data.py` draws fresh records the way each module's `made()` does, from
other seeds, and drops any record whose text the release holds.

## Step 1: direct answers of model S, by steps

The model: `2026-12-28_qwen3-s-books-chatq-mixed-chatq0.25-inplace0.5_d0.26.0`
(S, 8.9M parameters, value-gated decoder, ten epochs of datasets 0.26.0
with the book reading, three seeds). This is the newest S trained
locally. `measure.py` asks each question as the corpus does, after the
text and the right answers to the questions before it, and counts
exact answers. The records are fresh (salt `measure`, 20 of each kind),
in English, Spanish, Polish and Ukrainian.

Right answers in percent, mean ± standard deviation over the three
seeds (questions per seed in brackets; `mind` only for the moved-thing
records, the box records are left out):

| family | 1 step | 2 steps | 3+ steps |
|---|---:|---:|---:|
| relation | – | 29.9 ± 0.4 (592) | 18.9 ± 6.7 (60) |
| logic | 39.3 ± 4.9 (380) | 39.2 ± 12.3 (40) | – |
| people | 13.7 ± 1.1 (560) | 27.9 ± 1.0 (220) | 34.3 ± 0.8 (72) |
| mind | 63.3 ± 2.2 (120) | 16.7 ± 2.6 (80) | 53.1 ± 4.7 (120) |
| all | 28.5 ± 1.8 (1060) | 28.7 ± 0.9 (932) | 39.6 ± 1.6 (252) |

The model is weak on these records at every step count. The count of
steps does not order the difficulty. One-step `people` questions are
additions in words (13.7%). Three-step `mind` questions are mostly
right by answering where the thing was first put (53%), while two-step
false beliefs are 16.7%. Relation chains fall from 30% at two steps to
19% at three.

## Step 2: the experiment

### Design (fixed before the run)

Each of the three seeds of model S trains for 800 more steps (batch 32
× 512 tokens, AdamW, peak lr 2e-4, 20 warm-up steps, cosine to zero).
Half of every batch is the release's own train records in all six
languages, as the model read them. The other half is 20,800 fresh
records of the four families in English, Spanish, Polish and Ukrainian
(salt `train`, 400 of each kind). The three arms read the same records
in the same order. Only the answer lines of chain questions differ:

- `direct`: the answer as the corpus writes it;
- `think`: `< <think>…</think> Answer.` for every chain question, one
  step or more;
- `adaptive`: thinking only where the question needs two steps or more.

Thinking (`thinking.py`) writes the facts the answer is built from, in
the record's own grammar, and what follows from them on the way:

```
Ірина народилася раніше, ніж Віктор. Михайло народився раніше, ніж Ірина. Остап молодший за Ірину.
> Чи старший Михайло за Остапа?
< <think>Михайло народився раніше, ніж Ірина. Ірина народилася раніше, ніж Остап.</think> Так.
```

```
Grace and Jacob met when she was 24 years old and he was 30. They married 4 years after they met. Their daughter was born a year after the wedding.
> How old was Grace when their daughter was born?
< <think>24 + 4 = 28; 28 + 1 = 29</think> 29 years old.
```

```
… Rachel put the ball in the bag. Rachel left the room. Edward left the room. Natalie moved the ball into the backpack. …
> Where will Edward look for the ball?
< <think>Rachel put the ball in the bag. Edward left the room.</think> In the bag.
```

**Test.** 1,560 fresh records (salt `test`, none of them in the training
pool). Each chain question is asked right after the text, in two ways:

- `novel`: in a wording no record uses (`thinking.NOVEL`, English and
  Ukrainian): «Did Charlotte come into the world before Michael?»,
  «Хто з цих двох має більше років: Віктор чи Михайло?», «Ким Євген є
  Софії по родині?», «Чи правда, що Оксана читає щодня?», «Скільки
  років виповнилося Степанові на час народження дитини?», «Де, як
  гадає Павло, Злата шукатиме м'яч?». The answer is the record's own.
  758 questions of two steps or more per model, 450 of one step.
- `seen`: in the corpus's own wording, in all four languages.

An answer is right when what follows `</think>` (or the whole line,
without thinking) is the record's answer, character for character.
Bench: the 977 checks of `bench/`, asked as `training.bench` asks them
in the corpus format, thinking cut from the answer. Time: the training
steps' wall time on the local RTX A2000 laptop GPU, and the tokens each
arm's family records take.

**Decision rule.** Let *P* be the share of right answers on `novel`
questions of two steps or more, mean of the three seeds. Thinking wins
when an arm (`think` or `adaptive`) has *P* at least 10 points above
`direct`, at the same 800 steps, **and** its mean bench is not below
`direct`'s mean bench by more than 5 of 977 checks (about the spread of
seeds in F32). If both arms pass, the one with the higher *P* is
taken; if *P* is within 3 points, the one that writes less. Otherwise
thinking does not go into the corpus. The rule is applied once to the
one run.

### Results

Right answers in percent, mean ± standard deviation over the three
seeds. `thinks` is the share of answers that begin with thinking. Bench
counts checks passed of 977.

| arm | novel, 2+ steps (*P*) | novel, 1 step | seen, 2+ steps | seen, 1 step | thinks, novel 2+ / 1 | bench of 977 |
|---|---:|---:|---:|---:|---:|---:|
| S as it was | 25.3 ± 1.0 | 46.2 ± 4.1 | 29.9 ± 0.5 | 29.2 ± 2.4 | 0 / 0 | 395.7 ± 5.5 |
| `direct` | 29.5 ± 1.8 | 58.6 ± 4.0 | 40.5 ± 0.7 | 34.5 ± 0.4 | 0 / 0 | 384.7 ± 8.1 |
| `think` | 28.0 ± 2.1 | 37.3 ± 9.6 | 38.3 ± 2.4 | 50.6 ± 1.7 | 0.71 / 0.30 | 376.7 ± 10.6 |
| `adaptive` | 30.0 ± 1.0 | 59.6 ± 3.5 | 41.0 ± 1.4 | 33.3 ± 0.3 | 0.62 / 0.01 | 384.7 ± 12.7 |

Novel wordings, two steps or more, by family and language:

| arm | relation | logic | people | mind | en | uk |
|---|---:|---:|---:|---:|---:|---:|
| S as it was | 14.0 ± 0.4 | 61.1 ± 5.6 | 34.5 ± 1.6 | 35.6 ± 2.8 | 21.5 ± 0.9 | 29.2 ± 1.8 |
| `direct` | 17.9 ± 2.7 | 74.1 ± 14.0 | 42.9 ± 2.8 | 33.1 ± 3.9 | 24.2 ± 2.0 | 34.8 ± 1.6 |
| `think` | 18.6 ± 0.5 | 33.3 ± 5.6 | 42.7 ± 6.0 | 28.9 ± 3.2 | 23.5 ± 3.2 | 32.5 ± 1.2 |
| `adaptive` | 19.3 ± 0.6 | 74.1 ± 11.6 | 43.2 ± 3.6 | 31.8 ± 1.4 | 26.1 ± 2.8 | 33.9 ± 2.3 |

**The rule.** *P*: `think` 28.0 and `adaptive` 30.0 against `direct`
29.5, so −1.5 and +0.5 points where +10 was asked. Thinking does not
win. The bench rule would have passed `adaptive` (384.7, the same as
`direct`) and failed nothing else: `think` is 8 checks lower, within its
own spread of 10.6.

**Why it does not help: the steps are written wrong.** Of the thinking
that comes before an answer of two steps or more, the share that is the
right facts, character for character, and how often the answer is right
with right and with wrong thinking (all three seeds):

| arm | questions | thinking right | answer right, thinking right | answer right, thinking wrong |
|---|---|---:|---:|---:|
| `think` | novel, 1,621 | 12.8% | 76.4% | 24.2% |
| `think` | seen, 4,828 | 17.2% | 83.8% | 32.3% |
| `adaptive` | novel, 1,406 | 11.7% | 74.4% | 34.8% |
| `adaptive` | seen, 4,589 | 17.9% | 81.2% | 38.0% |

The format works: right steps give right answers three times as often
as wrong ones. But after 800 steps model S picks the right facts from
the text only one time in six. It copies the shape («X is Y's father. Y
is Z's mother.») with the wrong people, or names one person twice
(«Anna is Anna's mother.»). Picking which told facts join the two
people is the hard part, and the direct answer has to do it as well. An
error made in the steps then decides the answer, so thinking moves the
right answers around more than it adds to them. Two effects of the
format:

- Always thinking writes thinking on one-step questions too. On a novel
  wording it reads them as needing steps, and the answer gets worse
  (58.6% → 37.3%). The worst case is logic's «Is it true that …?»
  (74 → 33). On the seen wordings, one-step thinking helps (34.5% →
  50.6%): one copied fact is easy, and then the answer follows.
- `adaptive` learns when to think, as E2 found for multiplication:
  62% of novel two-step questions and 1% of one-step ones. It is the
  best arm, but by half a point.

This matches skill_unlock's E1–E4 (thinking helps only once its steps
can be learned, and is learned per form) and adds one thing: on text,
the step a small model cannot take is choosing the facts, and writing
the chain does not teach it in 800 steps.

**Time.** At the same number of steps every arm reads the same number
of tokens and takes the same time: on an RTX 3090, 44–53 s for 800
steps (189–288 s on the local RTX A2000 laptop GPU). The cost of
thinking is in records. Its answer lines make the family records 48%
longer (`think`, 3.90M tokens for the pool against 2.63M) or 30% longer
(`adaptive`, 3.42M), so each step reads that many fewer records. At
inference, an answer to a question of two steps or more is 73–75
characters long with thinking and 8 without.

**How it was run.** Seed 0, `direct` of seed 1 and S as it was on
seeds 0 and 1 ran on the local RTX A2000. Then the machine ran out of
memory: other sessions held 70 GB, and `think` of seed 1 stalled in
swap. It was stopped, the training rows were stored as int32 arrays
(the same rows), and the rest ran on two RTX 3090s at vast.ai
(`cloud.yml`, about $0.10 with the failed starts). `think` of seed 1
was trained from its start on vast.ai, measured there, and nothing of
the stopped run was kept.

### What would change the answer

- A larger model or more steps on the steps themselves. The thinking is
  right 12–18% of the time after 800 steps of fine-tuning. Whether a
  model trained on such thinking from the start (S's full recipe, or M)
  writes the right facts is not measured. That needs full training runs
  of S with and without thinking records: about 20 minutes each on a
  3090 at `qwen3-s-c-fast`, three seeds and two arms for about $0.60.
- Thinking that is easier to write. Here a step is a whole sentence of
  the record's grammar, and the model has to choose the right one. A
  step that names the person between («через Ірину») would be shorter,
  but it leaves the same choice.

## Reproduce

```bash
python -m experiments.text_thinking.measure <S final folder> --out experiments/text_thinking/results/base_s0.json --count 20
python -m experiments.text_thinking.run pool
python -m experiments.text_thinking.run train <S final folder> --arm think --seed 0
python -m experiments.text_thinking.run eval <S final folder> --arm think --seed 0
python -m experiments.text_thinking.run bench <S final folder> --arm think --seed 0
python -m experiments.text_thinking.report
```
