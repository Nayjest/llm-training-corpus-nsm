# From NSM to unfamiliar prose

## Pilot question

How much NSM accuracy is retained when a small, bounded share of packed
rows is replaced by multilingual reading passages? A short run can test
integration. Transfer to independent reasoning requires further controls
and a larger benchmark.

## Fixed comparisons

Use the S config first. Run the none and mixed schedules on the same
release with the same seed. These schedules use the same NSM order and
layout draws. Mixed replaces complete rows at regular intervals. This
holds the batch shapes, optimizer steps, learning-rate schedule and chat
budget fixed. It changes NSM exposure. Comparing equal NSM exposure is a
separate question. M and curriculum ablations are follow-ups.

```sh
python -m training.books training/configs/qwen3-s-books.toml --out training/checkpoints/book-costs.json --draws training/checkpoints/draws.tsv
python -m training.train training/configs/qwen3-s-books.toml --book-schedule none --seed 0
python -m training.train training/configs/qwen3-s-books.toml --book-schedule mixed --seed 0
python -m training.book_report qwen3-s-books --seed 0
```

One seed is a screen. Repeat the same pair with seeds 1 and 2, then use
```sh
python -m training.book_report qwen3-s-books --seeds 0 1 2 --margin-pp 1
```

The proposed noninferiority margin is one percentage point on valid
and probe accuracy, for the mean and each language. Report each paired
difference. For each metric use the mean and a two-sided 95% Student t
interval with two degrees of freedom. An interval wholly below the
negative margin indicates loss. A lower endpoint at or above that
threshold supports retention. Keep the control when intervals straddle
the threshold. Three seeds offer limited precision. Intervals are per
metric and the report gives no joint confidence guarantee.
A fixed-row comparison refuses unequal final step counts. The optional
ordered, staged, books_first and levels schedules are exploratory.
Ordered and levels use only the first tenth for their opening phase in
a one-epoch smoke run. Use ten epochs for the intended curriculum.

## Inputs and split

Use the [training](../../civilization_books/quality/training.jsonl)
and [evaluation](../../civilization_books/quality/held.jsonl) manifests.
All editions and translations of a held work are barred from training.
Grouping exact passages also protects against unchanged duplicate chunks.
Paraphrases and unrecorded related editions can still overlap.
The [reading check](../../civilization_books/quality/reading.jsonl)
uses 24 assistant-authored literal questions grounded in authentic
excerpts from 12 held files, two per language. Each file has two
questions. This checks retrieval and format following. It is too small
to measure general reading ability. Report exact answers, held-out
perplexity and NSM accuracy separately.

The existing six-language 8,192-token BPE was trained on NSM data.
The [measurement file](book-costs.json) records the release, tokenizer,
input checksums, usable passages and evaluation counts. Each content
span has 64–510 tokens and at least one word. Target counts below include
one closing token per chunk. The references for the [draw audit](../../civilization_books/quality/draws.tsv)
are 480 million pre-replacement NSM targets, seed 0, two passes at most
and 5% per work or pooled group per language. The sampler leaves 2% of
the work cap for chunk rounding when enough groups are available.
For tiny smoke budgets one indivisible chunk can exceed the nominal
work fraction. The minimum feasible language capacity bounds every
language equally. The audit simulates sampling and runs no optimizer.

| Language | Train files | Held files | Train targets | Held targets | NSM tokens/word | Book tokens/word | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| de | 33 | 2 | 5,438,668 | 101,690 | 1.97 | 2.37 | 1.21 |
| en | 61 | 2 | 12,550,674 | 124,875 | 1.87 | 2.18 | 1.17 |
| es | 48 | 2 | 6,720,013 | 268,187 | 1.95 | 2.25 | 1.15 |
| fr | 36 | 2 | 8,267,178 | 80,389 | 1.96 | 2.34 | 1.19 |
| pl | 41 | 2 | 8,804,282 | 93,099 | 2.28 | 2.82 | 1.24 |
| uk | 33 | 2 | 3,856,187 | 71,652 | 2.39 | 2.93 | 1.23 |


The earlier optimizer checks used a different corpus and a within-book
split. They provide no scores for this protocol.
