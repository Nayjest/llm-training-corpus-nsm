# Notation transfer: does a skill learned in digits answer in words?

The main model's skills help its text only in the notation they were
trained in ([training/skills-over-text.md](../../training/skills-over-text.md),
F24): problems in digits lift the text's numbers in digits by 8 points
on the probe and its numbers in words by nothing, problems in words its
numbers in words. A problem seen only in digits stays unknown in words.
This test asks which form of a record carries it over.

## Setup

[`run.py`](run.py). Four skills of `nsm.core.symbolic`: `add_small`
and `mul_table` (tables of facts: 103 and 45 problems), `sub_small` and
`add_100` (thousands). Every problem is trained in digits. One problem
in five (a hash of its canonical key) is never shown in words, in any
form: 29 sums and 8 products of the tables among them. The arms differ
only in how the other problems are shown in words:

| arm | words share of the rows | forms in words |
|---|---|---|
| `words` | half | asked in words, answered in words |
| `bridge` | half | half as `words`, half asked in words and answered in digits or asked in digits and answered in words (the generator's forms before this test) |
| `via` | half | a third each: `words`, the two bridges, and `via`: asked in words, answered with the problem in digits and then in words |

```text
words   > Скільки буде вісім помножити на п'ять?
        < Сорок.
bridge  > Запиши словами суму 88+4.
        < Дев'яносто два.
via     > Скільки буде сімдесят мінус тринадцять? Порахуй спершу цифрами.
        < 70-13=57, тобто п'ятдесят сім.
```

Ukrainian, a 0.8M model (4 layers × 128, rotary positions, bytes), 8,000
steps at batch 256, one optimiser; exact match of the whole answer,
512 records a test and skill. About 15 minutes a run on one laptop GPU.

## Results

[results.md](results.md), written by [`analyze.py`](analyze.py). Held
out of words, asked in words, the mean of two seeds:

| arm | `add_small` | `sub_small` | `mul_table` | `add_100` |
|---|---:|---:|---:|---:|
| `words` | 43 | 36 | **0** | 80 |
| `bridge` | 82 | 91 | 6 | 84 |
| `via`, answered in words | 96 | 88 | 16 | 91 |
| `via`, asked `via` | **99** | **94** | **66** (53, 79) | **94** |

In digits the same held-out problems are right 90–100% in every arm, and
the problems shown in words lose nothing in any arm.

- **No bridge, no transfer.** A product of the table the model answers in
  digits every time, it never answers in words: 0%. The sums it partly
  works out from the words it knows.
- **The bridges carry what can be computed, not facts.** Sums and
  differences rise to 82–91%; the eight held-out products to 6%.
- **Writing the digits first carries the facts too.** Asked to work in
  digits first, the model reads the words as digits, recalls the product
  and says it in words: 66% of the held-out products, 94–99% of the
  rest. The digit skill is a line of the words answer, as a prerequisite
  is a line of its target's solution (paper §3.2). Answered straight in
  words, the products stay at 16%: the [second test](#second-test-dropping-the-digit-line)
  asks whether the digit line can be dropped once learned.

So the generator draws the `via` form for every kind in words whose
problem is an expression and whose result is one number
([docs/symbolic.md](../../docs/symbolic.md#numbers-in-words)).

    python -m experiments.notation.run --arm via --seed 0 --out experiments/notation/results/via_uk_s0.json
    python -m experiments.notation.analyze

## Second test: dropping the digit line

Written steps can be dropped once learned, line by line, and the model
then answers straight (paper §3.2, F3). Does the `via` line drop the
same way, leaving the fact answered straight in words? `--arm drop`
trains in three stages:
- half the steps as `via`;
- a quarter with the problem dropped from the answer («42, тобто сорок
  два.»);
- a quarter in words alone («Сорок два.»).

The question keeps the `via` sentence throughout.

The test runs on `add_small` and the products of 2 to 12 (`--table 12`:
66 problems, 10 held out of words), in Ukrainian and English, two seeds,
against `bridge` and `via`. Held-out problems asked in words:

| arm | uk `add_small` | uk products | en `add_small` | en products |
|---|---:|---:|---:|---:|
| `bridge` | 89 | 12 (9–15) | 96 | 17 (4–30) |
| `via`, answered in words | 87 | 9 | 90 | 9 |
| `via`, asked `via` | 96 | **43** (37–49) | 97 | **48** (43–53) |
| `drop` | 88 | 9 | 92 | 20 (9–30) |

With 10 held-out facts a fact is 10 points, so the arms answered
straight in words do not differ: 9–20%. The line is not internalised:
once it is dropped, the fact no longer comes out, even in the `via`
question (0%). At this size a fact seen only in digits comes out in
words when the model writes the digits first, and only then.

    python -m experiments.notation.run --arm drop --seed 0 --lang en --skills add_small,mul_table --table 12 --out experiments/notation/results/v2/drop_en_s0.json

## Third test: eight times the size

Does a bigger model internalise the line? The second test again, in
Ukrainian, at 8 layers × 256 (`--dim 256 --layers 8 --heads 8`, 6.4M
parameters against 0.8M), the same data and 8,000 steps, one seed.
Held-out problems asked in words:

| arm | `add_small` | products | products, asked `via` |
|---|---:|---:|---:|
| `bridge` | 98 | 17 | — |
| `via`, answered in words | 90 | 3 | **13** |
| `drop` | 94 | 9 | — |

In digits the held-out problems stay at 99–100%, and the problems shown
in words at 100%. Answered straight in words, the products are within
the small model's 9–20%: size does not internalise the line. Asked
`via`, the bigger model answers fewer of them, 13% against 43%, while its
sums stay at 90%. A likely reading: with room to spare it recalls each
words question it saw whole instead of reading it as digits, and a
held-out question has nothing to recall. One seed and 10 facts, so a
fact or two either way. A fact the text should say in words has to be
shown in words, or written in digits first in the answer; a bigger model
does not fill that gap by itself.

    python -m experiments.notation.run --arm drop --seed 0 --lang uk --skills add_small,mul_table --table 12 --dim 256 --layers 8 --heads 8 --out experiments/notation/results/v3/drop_uk_s0.json

About 40–90 minutes a run on the shared laptop GPU.
