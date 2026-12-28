# Book cognition v2

Do answers follow the facts when a single circumstance changes? The six
[final S checkpoints from #497](RESULTS.md) got **zero of 288 pairs in
each arm** right under both option orders. Repeating the same letter when
the options switched was common (719/810 with prose, 735/810 with chat
questions). The near-half content scores hide that behavior.

## Where to find a result

Final evaluation in `training.train` and `training.chat_phase` and either
mode of `training.bench` print a separate block. In a run's
`eval/d<version>/`, see `summary.json` → `book_cognition_v2` and
`book_cognition_v2.jsonl.gz`. The latter contains every reply, its end
flag, the displayed order (the letter of the correct option), scores,
case metadata and run-specific evidence. Best weights use a separate
`_best` suffix. The original `bench`, `bench_chat`, held-out reading and
NSM denominators stay unchanged. `training.report` lists the new scores
in their own table. Every size uses the same suite, including runs
without book training.

Use the [training dependencies](../../training/requirements.txt) and run
these commands from the repository root.

```sh
python -m training.book_bench --check --export training/checkpoints/cases-v2.jsonl
python -m unittest training.test_book_bench
python -m training.book_bench /path/to/training/runs/"$id" --device cuda
python -m bench.books.analyze
```

Set `id` to a run ID. The standalone command accepts multiple run directories or local run IDs.
It reads the recorded tokenizer and `checkpoints/<id>/final` from the
same checkout as each run. Its outputs are separate under
`training/checkpoints/book-cognition-v2-431/<id>/` by default. Override
with `--out`, `--device cpu`, `--batch` or `--case-seed`. The last command
regrades the archived answers, checks the summaries and matched samples,
and rebuilds [the tables](RESULTS.md) without weights.

## Cases and provenance

Each of [uk](uk.tsv), [en](en.tsv), [pl](pl.tsv), [es](es.tsv),
[fr](fr.tsv) and [de](de.tsv) has 13 standalone principles and 16 pairs
of applications. Each pair uses the same parameters and choices. One
fact changes and the correct choice reverses. The original IDs survive.
The 16 recall items and IDs 2, 18 and 38 were retired after review.
The suite has 270 questions and 540 separate prompts per six-language
model. Older models get their supported training languages.

Each topic in [sources.tsv](sources.tsv) links to one of 14 works in
[the corpus manifest](../../civilization_books/quality/training.jsonl).
Every case carries the work ID (`book_id` as a string), edition
(`document_id`), title, author, source language, short original phrase,
historical zero-based chunk (0.21 tokenizer) and the connection to the
skill. The source motivates a principle. The scenarios are authored
analogies. For example, Aesop's fox and goat in the well motivate checking
for an exit. The hatch and its occupant in cases 3 and 4 were invented.

Seed 431 is independent of the model seed. The exported provenance records
the origin, seed and parameters. NSM supplies names and inflections,
containers, objects and colors. [Map labels](landmarks.tsv) preserve the
reviewed order of eight NSM landmarks without articles. Savings amounts
straddle the affordability threshold and vote totals are odd.
`--check` verifies the manifest fields, eligibility, document hashes and
anchor phrases and scans training text for literal questions ignoring
case and whitespace. Use `--datasets` with an earlier release. This check
cannot exclude paraphrases or other occurrences of an idea.

## Evidence for a particular model

The source link and `exposure` answer different questions. For a complete
book schedule we check the manifests and held-out hashes, reconstruct the
budget before row replacement and replay the recorded seed, repetition
limits and work caps. Draws, unique chunks and language token totals must
match. A phrase must resolve uniquely inside the named document with the
run's tokenizer. Split, missing or ambiguous matches remain unresolved.

* `draws` counts selections of the resolved chunk. `main_anchor_rows`
  counts placements retaining the phrase, including after conversion
  to question rows when the live schedule is available.
* `chat_anchor_records` counts the exact phrase in additional packed
  excerpts. The replay checks used record and answer-token counts and
  excludes records that did not fit. Chat loss covers assistant turns.
* `verified_plan` is a checked reconstruction of the training input.
  It cannot establish that the model learned the idea from this passage.
  The counts are not optimizer telemetry. Partial schedules, best weights,
  inherited runs and missing evidence carry status labels instead of
  invented counts. Re-benching retains matching saved evidence. For old
  runs use the standalone command for replay. If main-phase question rows
  were substituted and the live schedule is unavailable, the evaluator
  leaves the exposure unknown.

## Scoring

Each turn contains only the two options, question and localized
[instruction](instructions.tsv). Greedy decoding uses the weights'
trained layout, a fresh context for each order and a limit of 64 new
tokens. A finished chat turn must end with `<|end|>`. In the corpus
layout a line break or end of record completes the answer. The space
after `<` belongs to the record syntax.

| Measure | Rule |
|---|---|
| Content | Correct letter or exact correct option text in a completed reply, normalized for NFC, case, outer whitespace and trailing periods, exclamation marks and question marks. |
| Format | Exactly `A.` or `B.` with a completed turn, even if wrong. |
| Strict | Both content and format pass. |
| Right text | Correct option written out instead of a letter. |
| Same letter | The same valid letter in both orders. |
| Both orders | A question answered correctly in both orders. |
| Changed fact | Both conditions correct with the displayed options held fixed. Two opportunities per pair. |
| All four | Both conditions correct in both orders. One opportunity per pair. |

Unfinished, ambiguous and unrecognized replies get no credit. Inspect
`forms`, `recognized` and the raw log before interpreting mistakes.
Content is a conservative matching score. It can miss valid paraphrases.
Pairs, translations, seeds and permutations reuse material.

## Limits of the comparison

Both arms used book prose in the main phase and the same sampled chunks
within seed. Only the second replaced 25% of chat rows with passage
questions. The six Value + Gated S runs used 0.26.0, seeds 0–2 and the
same tokenizer. We used the final exports because `last.pt` precedes
the chat phase. Evaluation ran locally with no paid GPU or new training.
The 4 additional content hits out of 1,620 are small and the sign changes
across seeds. Ukrainian went from 139 to 127 of 270. Three seeds and
16 translated situations cannot establish a treatment effect, broad
transfer, the value of books versus no books or results at other sizes.
