# How many different questions fit the access budget?

Local pilot for plan item 4, using the merged generators at `801853b8` with
the 0.32.0 sources. No release or training default changes here.

**For the next mixed training trial, keep the full checked inventory available
and rotate a filtered selection under an explicit token budget.** Keep the
4,096-record default as a baseline for comparison. Replaying a fixed slice
ten times severely limits which facts can be asked about. Reading the entire
inventory favors questions about geography.

## Data exposure over ten epochs

These are counts from the training split only, summed over six languages.
One pair is a source-specific fact, an operation and a language. Each arm
receives credit for every supporting fact behind the exact same text. This
puts all arms on the same basis. The original [audit](../../docs/access.md)
credits only the selected proof for a bounded prompt and counts all splits
in its 26,186 / 269,147 headline. On train alone the original figure is
25,345. Restoring alternative proofs yields 25,606. The train denominator
is 251,403. A list can cover many members.

| Schedule | Unique texts | Pairs | Rare cards both ways | Geography by draws | Chat tokens |
|---|---:|---:|---:|---:|---:|
| Fixed | 23,694 | 25,606 | 747 | 7.5% | 8,687,370 |
| Full rotation | 213,145 | 251,403 | 14,498 | 30.2% | 9,968,554 |
| Balanced rotation | 110,794 | 110,317 | 14,498 | 7.0% | 9,872,757 |
| Guarded rotation | 110,312 | 109,489 | 14,498 | 7.0% | 8,686,957 |

Rare means at most one incoming dependency. Both ways means defining a word
and naming it from a description. These 14,498 eligible card–language pairs
are represented in the data. Learning both directions is a separate question.

| Training fact–operation pairs | Fixed | Guarded | Full |
|---|---:|---:|---:|
| Define | 771 | 18,796 | 18,796 |
| Recognize | 747 | 18,796 | 18,796 |
| Quantity | 179 | 179 | 180 |
| Verify | 1,441 | 2,322 | 22,842 |
| Part given whole | 249 | 585 | 669 |
| Whole given part | 428 | 669 | 669 |
| Function | 445 | 673 | 673 |
| Class | 1,617 | 2,558 | 2,561 |
| Reverse lookup | 2,486 | 6,136 | 6,940 |
| Multiply | 89 | 89 | 90 |

Of the 141,914 pairs omitted by the guarded schedule, 70,805 are list
members. Another 41,032 are checks or comparisons. The rest include
14,009 context gaps and 13,999 part-of-speech pairs. An unweighted count
of these pairs gives each returned name the same credit as recognizing a
concept from a definition. All 31 operations remain in each language.

- **Fixed** replays the release selection excluding validation and probe
  records. This gives 23,694 draws per epoch.
- **Full** distributes every distinct training text once over ten epochs and
  fills remaining slots from the fixed set. Up to 52 valid answers can
  share a question. Even with rotation there are 2,403 excess instances of
  a prompt within the same epoch.
- **Balanced** expands the fixed set except for coordinate drills, names
  and part-of-speech sources, formal anatomy counts and clozes solved by
  copying a hint. It cycles through up to ten answers per question, using
  at most one each epoch. Extra slots go to the least replayed eligible
  fixed prompts. The first three schedules each use 236,940 draws in total.
- **Guarded** also removes questions matching any prompt in the full access
  validation or probe split for that language. It trims replay to stay under
  each language's fixed chat-token budget in each epoch, leaving 204,761
  draws. Across the
  full training pool, 122 prompts also occur in probe with other answers.
  There is no prompt overlap with access validation. Probe reserves specific
  facts, so the shared prompts alone do not demonstrate answer leakage.

The six-language token audit uses the repository's 0.26.1 six-language split-digit
tokenizer, one separator per chat record, and a 512-token fit check. It measures
the access component before mixing with other record types. The model pilot
uses the checkpoint's own tokenizer and counts non-padding decoder inputs.

## Ukrainian L pilot

Each trial starts from the same unmodified full028-L final checkpoint
(36,310,793 parameters, training seed 0). Only the Ukrainian access records
are used for continuation. The experiment isolates different selections at
55 optimizer updates per epoch, 550 total. AdamW uses a peak of 0.00006, a
20-step warmup, linear decay in the last fifth, gradient clipping at 1 and
a fresh optimizer per trial. Each chat is independent. Loss covers the reply
and end marker. The fixed, full and balanced schedules have 72 examples
per batch. Guarded varies batch size to match input tokens and updates.

| Schedule at step 550 | Access validation / 2,055 | Extra recognition / 640 | Fixed relations / 330 | Old validation / 640 |
|---|---:|---:|---:|---:|
| Starting checkpoint | 153 | 4 | 0 | 448 |
| Fixed | 678 | 15 | 49 | 409 |
| Full | 933 | 40 | 20 | 422 |
| Balanced | 839 | 55 | 43 | 426 |
| Guarded | 872 | 56 | 33 | 420 |

Guarded and fixed used 1,463,159 and 1,463,210 input tokens respectively.
Supervised targets differed (308,633 and 318,310). Guarded gained 194
validation answers, including 129 additional context gaps. It lost 16
answers on alternate forms of fixed relation questions. The 56/640
recognition score is still only 8.75%. Every continuation loses some
original validation answers. Keep ordinary text and chat replay in a
production comparison.

**Repeat check.** The paired 275-step checkpoint was evaluated with
two shuffle and selection seeds, always from the same pretrained weights.
At seed 0 fixed and guarded score 722 and 805 on access validation and
16 and 39 on extra recognition. At seed 1 these are 718 and 783, and
17 and 38. Fixed relations decline in both comparisons (37 to 20 and
36 to 20). Only seed 0 ran to 550. The second pair follows the same
schedule through step 275 without early decay. The six runs total 2,750
optimizer updates. No aggregate or task reached a confirmed 90% learning
threshold. This is a preliminary selection study with one base model.

**Interpretation.** Full has the highest pooled validation score. Of the
2,055 tests, 1,176 are geography comparisons and checks, so this score
reflects the test mix. The biggest improvement from rotating the inventory
is on completing a missing word in a known form of sentence. Multiplication
remains weak (at most four correct out of 54). The experiment cannot
establish general reasoning gains, the best release size or an effect on
other languages.

**Scoring.** A greedy match requires every target token through the end
marker. We compute this with one forward pass using the reference prefix.
Access validation excludes lists, examples and applications with potentially
many answers. The extra recognition and fixed relation checks ask about the
same underlying knowledge in other words, generated with wording seed 1.
They exclude prompts seen in the full access training split and exact
question lines in the 0.28.0 Ukrainian training file. Only questions with
one generated target in the alternative pool are retained. The recognition
subset draws from facts absent from the fixed examples for that task. The
fixed relation subset uses facts represented in the fixed set. Exact match
can penalize valid alternatives. The retention sample uses first questions
from 640 shuffled 0.28.0 Ukrainian validation records.

## Reproduce

Use the repository training dependencies and run from its root. The audit
needs fresh output directories. Set `MODEL` to the checkpoint's final
folder and `OLD` to the datasets directory in a 0.28.0 checkout.

```sh
python -m nsm.core.access --out training/checkpoints/access-study/full --full --budget 32768
python -m nsm.core.access --out training/checkpoints/access-study/fixed --budget 4096
python -m experiments.access_mix.mix
python -m experiments.access_mix.pilot "$MODEL" "$OLD" --arms fixed balanced full
python -m experiments.access_mix.pilot "$MODEL" "$OLD" --arms guarded
python -m experiments.access_mix.pilot "$MODEL" "$OLD" --arms fixed guarded --seed 1 --until 5
python -m experiments.access_mix.report training/checkpoints/access-study
python -m unittest experiments.access_mix.test_mix nsm.test_access
```

[Measured counts](results/) include token budgets, exposure by operation and
epoch, and each set of scores. Use `python -m experiments.access_mix.report`
to tabulate the stored results without model weights.
The local GPU was an RTX A2000 Laptop 8 GB. No paid instances were launched.
Weights were never exported. SHA-256 of the starting model file is
`331065c09662275e3875739e640c2258d543a4d433a857773dd37e8ce12b67dc`.

## Release check on 0.33.0

`python -m experiments.access_mix.verify` uses the real training indices,
the tokenizer of 0.33.0 and the L dialogue recipe's mixed layouts. It
packs the access portion by itself so the check can verify every token
sequence. [Results by operation](results/release-033.json) cover one
ten-epoch cycle at seed 0. Each language contributes its own facts.

| Language | Distinct texts | Fact and operation pairs | Rare concepts both ways | Tokens used | Budget |
|---|---:|---:|---:|---:|---:|
| de | 17,973 | 17,840 | 2,412 | 1,180,465 | 1,180,511 |
| en | 18,421 | 18,183 | 2,549 | 1,104,070 | 1,104,123 |
| es | 18,027 | 17,847 | 2,373 | 1,164,910 | 1,164,955 |
| fr | 17,787 | 17,769 | 2,393 | 1,224,210 | 1,224,247 |
| pl | 18,973 | 18,957 | 2,417 | 1,180,329 | 1,180,378 |
| uk | 19,127 | 18,889 | 2,354 | 1,275,202 | 1,275,244 |
| All | 110,308 | 109,485 | 14,498 | 7,129,186 | 7,129,458 |

The fixed pass covers 25,606 pairs and 747 rare concepts both ways.
Rotation covers 31 operations in each language, including all 18,796
training definitions and all 18,796 inverse questions. Four additional
calendar questions were excluded compared with the pilot. The released
held sets already ask about days in a week (de), seasons (en and pl)
and months in a year (es). No rotating prompt occurs in either held set.
Geography accounts for 13,061 of 188,438 exposures (6.9%).

A separate Ukrainian 4XS smoke run used the 0.23.0 chat tokenizer and
the Ukrainian subset of the book reading questions. It completed ten
text steps with 62 rotating records and 13 book draws, then eight chat
steps with 20 quota-controlled dialogues. It tested the pipeline only.
These checks do not measure changes in model accuracy.

Replaying the eight chat steps from the text phase's `last.pt` in a
temporary copy reproduced the dataset metadata, including the rotation
hash and dialogue counts. Validation was 4.5151 bits per character in
both runs. The 37 final parameter tensors differed by at most 0.00001733
in absolute value. Reproducible selection does not imply bitwise
reproducible training. The packing test in `training.test_access` checks
exact token equality when seeking directly to a later epoch.
