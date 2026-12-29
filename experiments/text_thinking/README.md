# Thinking on text questions: does model S answer chains better when it writes the steps?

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

RESULTS_STEP1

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

RESULTS_STEP2

## Reproduce

```bash
python -m experiments.text_thinking.measure <S final folder> --out experiments/text_thinking/results/base_s0.json --count 20
python -m experiments.text_thinking.run pool
python -m experiments.text_thinking.run train <S final folder> --arm think --seed 0
python -m experiments.text_thinking.run eval <S final folder> --arm think --seed 0
python -m experiments.text_thinking.run bench <S final folder> --arm think --seed 0
python -m experiments.text_thinking.report
```
