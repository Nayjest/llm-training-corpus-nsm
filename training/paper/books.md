# From NSM to books

## Question

Does learning the NSM concepts in order help a model reason from
unfamiliar prose? An answer has to follow from the passage given with
the question. A lower perplexity alone shows only that the text became
more predictable.

## Comparison

Run [S](../configs/qwen3-s-books.toml) first, then
[M](../configs/qwen3-m-books.toml). Use the same datasets, tokenizer,
held-out passages and owner questions for all arms, first with seed 0,
then with 1 and 2. Compare final weights after chat. Keep the existing
valid and probe evaluation, including the per-language results, and
report each seed. Reject an arm if either accuracy falls below its
matched control in any language or in the mean. Retain the NSM-only
default until this check passes.

Each run uses the ten-epoch chat recipe, with all six languages of
datasets 0.19.0. Hold NSM exposure fixed. The same seed gives each book
arm the same passages and NSM layouts. Books take up to 30% of main
text targets. Equal token budgets can repeat passages in a smaller
language. Record both draws and distinct chunks. More draws from an
NSM pool likewise add tokens without adding new kinds of reasoning.
Report steps including chat. Extra training and the longer learning
rate schedule are possible explanations for a difference from
`none`. A causal claim of transfer would also need a compute-matched
control.

| `--book-schedule` | Order before the common chat phase |
|---|---|
| `none` | Shuffled NSM only. Score the same held-out books. |
| `levels` | NSM by concept level on the first pass, then shuffled NSM. |
| `mixed` | Shuffled NSM and shuffled passages interleaved throughout. |
| `books_first` | All selected passages shuffled, then all NSM passes. |
| `staged` | One shuffled NSM pass, shuffled passages with NSM replay, then NSM alone. |
| `ordered` | One NSM pass by level, then passages with NSM replay in order of increasing unfamiliarity, then NSM alone. |

The two staged arms reserve the last tenth of NSM rows for the return
to NSM. In `ordered` the bound on unseen word forms rises in five
percentage point bands, with shuffled ties. With just one epoch the
first tenth of NSM rows serves as the opening phase. Contrast `ordered`
with `staged` for difficulty, `levels` with `none` for NSM levels alone,
and `staged` with `books_first` and `mixed` for placement.

```sh
# Run from the repository root. Enable the fixed questions for the reading comparison.
for size in s m; do
  for seed in 0 1 2; do
    for order in none levels mixed books_first staged ordered; do
      python -m training.train "training/configs/qwen3-$size-books.toml" --book-schedule "$order" --seed "$seed"
    done
    python -m training.book_report "qwen3-$size-books" --seed "$seed"
  done
done
```

## Input measurements

The [quality-filtered training index](../../civilization_books/quality/training.jsonl) yielded 291
documents from 188 books. Of 167,223 chunks, 167,178 contain a word
and 64–510 content tokens. We reserved 3,354 and left 163,824 for
sampling. Tokens per word exclude separators. For NSM we counted
train records that fit, and for books we counted the whole selected
text before the minimum length filter. See [measurements and hashes](book-costs.json).

| language | NSM tokens/word | book tokens/word | ratio | usable chunks | held out | NSM dropped |
|---|---:|---:|---:|---:|---:|---:|
| de | 3.10 | 3.17 | 1.02 | 99.983% | 232 | 215 |
| en | 1.85 | 2.28 | 1.24 | 99.971% | 1,967 | 61 |
| es | 1.90 | 2.25 | 1.18 | 99.990% | 203 | 62 |
| fr | 2.94 | 2.92 | 0.99 | 99.984% | 369 | 374 |
| pl | 2.19 | 2.70 | 1.24 | 100.000% | 295 | 58 |
| uk | 2.27 | 2.93 | 1.29 | 99.922% | 288 | 58 |

The highest ratio was 1.29. We kept `bpe8k-d0.18.0-chat-digits`
unchanged. Its merges were learned before German and French entered
the release. Both languages cost more tokens per NSM word and lose
more NSM records at 512, even in the control. Compare each language
against itself. If a later collection exceeds about twice the
NSM cost per word, test a separate 8,192-token candidate with at most
one third of its training text from training passages. Compare the
NSM mean length and the count dropped at context 512 in every language
before considering a change.

## Results to report

For each size and seed the comparison command prints final valid and
probe accuracies and their changes in percentage points, reading
answers right over questions asked, and held-out token perplexity.
Read changes against the spread across seeds. The full training and
owner-written reading evaluations are pending. Short pipeline checks
cannot establish that reasoning transfers or that NSM accuracy holds.
