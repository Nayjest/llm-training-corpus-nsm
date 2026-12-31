# One full pass through the training books at S

Plan item 4, [F37](../README.md), [#515](https://github.com/Nayjest/llm-training-corpus-nsm/pull/515).
We asked how covering every eligible passage changes the final scores
when we keep the NSM sample fixed. Each of three paired seeds read prose
in both arms. The control sampled 24.7% of 96,493 passages from 277
training books. The other arm added the missing passages and reached
100% in every seed. Both excluded held-out works.

**Final chat improved in all three pairs.** The gain was 61 answers
over 2,931 attempts (+2.08 percentage points). Corpus benchmark accuracy
changed by −0.14 points. NSM validation in corpus format fell in all three
pairs (−1.09 points on average). Held-out prose became more predictable.

**The book questions show no clear improvement in comprehension.**
Correct content changed by three replies out of 1,620. Fewer questions
passed in both option orders. Neither arm passed a complete pair when
both the condition and option order varied. This supports a coverage
guarantee only.

## Paired results

| Minimum | Seed | NSM targets | Unique passages | Main + chat steps | Chat / 977 | Corpus / 977 | Content / 540 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 368,556,959 | 23,852 | 26,729 + 1,336 | 347 | 387 | 242 |
| 0 | 1 | 368,525,567 | 23,852 | 26,732 + 1,337 | 375 | 384 | 257 |
| 0 | 2 | 368,565,416 | 23,851 | 26,728 + 1,336 | 377 | 415 | 249 |
| 1 | 0 | 368,556,959 | 96,493 | 29,000 + 1,450 | 371 | 383 | 250 |
| 1 | 1 | 368,525,567 | 96,493 | 29,002 + 1,450 | 400 | 397 | 228 |
| 1 | 2 | 368,565,416 | 96,493 | 28,997 + 1,450 | 389 | 402 | 267 |

| Final measure | Sample | Full pass |
|---|---:|---:|
| All updates | 84,198 | 91,349 |
| Mean book share | 3.33% | 11.88% |
| Chat bench | 1,099 / 2,931 | 1,160 / 2,931 |
| Corpus bench | 1,186 / 2,931 | 1,182 / 2,931 |
| Mean held-out book perplexity | 65.84 | 39.70 |
| NSM valid | 45.52% | 44.44% |
| NSM probe | 43.69% | 42.97% |
| NSM valid_chat | 77.79% | 77.36% |
| NSM probe_chat | 72.13% | 72.48% |
| Correct content | 748 / 1,620 | 745 / 1,620 |
| Correct format | 1,440 / 1,620 | 1,476 / 1,620 |
| Correct in both orders | 38 / 810 | 25 / 810 |
| Correct change at fixed order | 18 / 576 | 4 / 576 |
| Both conditions in both orders | 0 / 288 | 0 / 288 |

The last five rows use the [cognition v2 scoring rules](../../bench/books/README.md).
A correct answer in words counts for content. Only a properly terminated
letter with a period satisfies the format. A correct change requires both
conditions to be right for one option order. The last row requires all four
responses to be right. The source audit for the full pass matched 15 of 16
anchors. Darwin's phrase spans two training chunks, so the single-chunk
test leaves that source unresolved.

## Scope and reproduction

- Six final VG1 S checkpoints (8,914,183 parameters, context 512), ten
  epochs, six languages, dataset 0.30.0. Training used
  [this revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/cdbd2f2b8299b0a6164db61e519ef5f30ba91470)
  and [the prose recipe](../../training/configs/experiments/book_pass/s-books-prose.toml).
  The [launch file](../../training/cloud-books-full.yml) pins both values
  explicitly. At the training revision the omitted value meant zero.
  Estimated cost for the Vast.ai launch was $0.90.
- The ordinary benchmarks used the same 977 prompts per format on the
  final weights locally. Training-time evaluation recorded the 540 book
  prompts per checkpoint. Means give each seed equal weight. Counts sum
  the three seeds. The same questions recur across seeds.
- Updates increased by 8.49%, including the chat phase at 5% of main
  steps. These runs cannot separate extra compute from coverage or
  establish transfer. They do not measure other sizes, newer datasets,
  or the recipe that substitutes questions in the main phase.
- [Result extracts](results.json) include run IDs, input hashes, scores
  and counts. Run `python -m experiments.book_pass.analyze --check` from
  the repository root to verify the pairings and tables. With the original
  six run folders, add `--runs training/runs` to recheck the benchmark
  counts, prompts and all 3,240 saved cognition replies against the extracts.
