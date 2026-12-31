# Following the thread in six languages

Plan item 4, the surface layer. F40 and F46 motivate this data-path study.
It measures delivered examples and supervised tokens. A model comparison
still needs matched training runs. No rented compute or prior checkpoints
were used.

## Reproduce

From the repository root with the training dependencies installed, use new
output names. The generator and the two probe exporters use only the Python
standard library. On Windows set `$env:PYTHONUTF8 = '1'`,
`$env:PYTHONIOENCODING = 'utf-8'` and `$env:PYTHONPATH = '.'`.

```powershell
python -m training.audit_dialogue --seed 0 --out nsm/out/fresh-run
(Get-Content -Raw training/configs/experiments/dialogue/l-dialogue.toml).Replace('each = 2304', 'each = 0') | Set-Content -Encoding ascii -NoNewline nsm/out/replay-control.toml
python -m training.audit_dialogue --seed 0 --config nsm/out/replay-control.toml --out nsm/out/replay-control
python -m nsm.core.dialogue --probe --each 512 --out nsm/out/contrast.jsonl
python -m experiments.dialogue.order --out nsm/out/order.jsonl
python -m experiments.dialogue.analyze nsm/out/fresh-run nsm/out/contrast.jsonl nsm/out/order.jsonl --out nsm/out/report
python -m unittest nsm.test_dialogue training.test_dialogue training.test_instructions training.test_mix training.test_languages training.test_run_ids training.test_text_schedule explorer.test_coverage
```

The [tables](results/counts.md) come from [the CPU audit](results/audit.json).
Read [60 exported dialogues](results/examples.md) in the order of the user turns.
[Evidence](results/evidence.json) includes a complete example and a held
contrast pair for every cell, hashes of the exported splits and counts of
release questions checked. The auditor uses the profile's actual 8K digit-split
BPE, all fitting release training records in file order, the trainer's
`chat_batches` and the same shifted labels. It stops before the forward pass.
An integration test takes an actual CPU optimizer step on a two-block
Value + Gated decoder and checks that weights change.

Use `python -m nsm.core.dialogue --lang uk en --op switch what_if --seed 7919 --each 3000 --out nsm/out/draws.jsonl`
for a larger draw without tokenization. A training seed of 0 uses the
existing chat seed offset of 7919. The exporter groups records by cell.
Training shuffles the cells on every round and retries length rejects.
Neither reads a fixed pool.

## What one example teaches

The generator samples a state, a dialogue plan and user wordings. The
language resources are in `nsm/langs/*/dialogue.yaml`. Replies are computed
after each turn. The independent reader in `nsm/core/dialogue/replay.py`
receives only the language and user turns. It identifies names by their
inflected forms, replays the transfer, advances a cursor or projects a
timetable column, and reconstructs earlier answers for recall. Every
intermediate and final reply must match. Both implementations share the
lexicon and the correspondence of translations. Only words, places and
language labels use shared translation indices. Counted objects stay
local so the nouns agree with the surrounding grammar. Route replies
use a sentence or a pair of stop labels according to the target language.
A human review is still needed for meaning, idiom and agreement.

| Operation | State needed by the indexed request |
|---|---|
| continue | Current position, constant signed step, repeating pattern or weekday |
| switch | Previous time and person or last requested column of the two train options |
| reverse | Last chunk of words or endpoints in the opposite travel direction |
| more | Unused suffix of a distinct list or itinerary in the supplied order |
| correct | Original quantity question or timetable column after a repair, sometimes through clarification |
| translate | Previous answer, including a reversed answer or both route endpoints, rendered in another language |
| what_if | Last person asked about and a replacement, reversed or cancelled payment |
| clarify | A vague rejection needs a question. Two same-gender actors need a choice before resolving the reference |
| time | Last person and the other time, before or after a transfer |
| recall | The first or second assistant reply at a distance of several exchanges |

Each record has one indexed move. The `focus` field is its zero-based index
among user turns. After a clarification the user can give just a name,
change the time or ask a full question. A bare name inherits the earlier
time and must identify someone in the story. The probe cuts the input
at the indexed question, before any subsequent resolution. Only messages
reach the model. In transfer stories a question can precede the facts
only when it explicitly names the counted object.
Roles, ordering of the amounts, speaker references, donor and queried person
are drawn separately. Age, personal background and hidden intentions play no
part in the answers.

Two examples of the same request in the seed-zero stream, with line numbers
in `train.jsonl`. A single possible referent in line 685 gives a count.

```text
> Ось скільки в них було груш. У Людмили — 38, а в Олега — 29. Після цього Людмила віддала Олегові 6.
  Скільки це загалом?
< 67.
> А в неї?
< 32.
```

With two possible referents in line 10579, the assistant asks the user
to identify the person before answering.

```text
> Ось скільки в них було листівок. У Софії — 18, а в Тетяни — 13. Софія віддала Тетяні 3.
  Яку кількість було передано?
< 3.
> Скільки в них разом?
< 31.
> А в неї?
< Ти про Софію чи про Тетяну?
> Про Тетяну.
< 16.
```

In line 852 the user's one-word correction preserves the original time.

```text
> Of the pencils, 5 belonged to Anthony and 18 to Kate. Anthony gave Kate 3.
  How many did Anthony have at first?
< 5.
> Different question.
< What would you like to know?
> Kate.
< 18.
```

Line 4542 preserves the endpoints across languages.

```text
> What are the first and last stops?
  Here are the stops along the route: market, stadium, port, post office, hotel, park, school, city center, factory, theater.
< The first stop is the market and the last is the theater.
> In Spanish
< Primera parada: mercado. Última parada: teatro.
```

## What the counts mean

* A cell is the user language and the indexed operation. A translation
  contributes once to its source cell. `languages` in the audit breaks
  down the destination. `records` counts complete dialogues actually
  scheduled. `targets` counts all assistant tokens including each closing
  `<|end|>`. `focal_targets` counts only the indexed answer, including
  its close. These counts exclude the prompts, padding, inter-record
  delimiters and the older fresh instructions.
* Each cell deduplicates canonical scene keys. Transfers keep the
  sorted holdings and amount, independent of nouns, names, direction and
  questions. Trains keep sorted time/stop pairs. Word sets and stop sets
  ignore order. Arithmetic progressions keep the ascending given terms.
  Weekdays have only seven anchors, so different sequences of advances
  can reuse an anchor. The scene counts collapse those repeats. Across
  languages or tasks the same scene may recur in the same split.
* Linguistic counts use the parser's user templates, with slot values
  replaced by a single marker, case folded and punctuation and whitespace
  normalized. A dialogue form includes fact/question order and all user
  turns. A move form counts the indexed utterance alone. Different
  chains of familiar phrases can yield thousands of dialogue forms.
  The much smaller move counts show the actual limits of the inventory.
  Short means up to three words with internal apostrophes or hyphens
  counted inside a word. Verbatim reply counts include names.
* A stable hash reserves 48 of 256 buckets per family across seeds,
  tasks, mirrors and languages. A family is a canonical scene except
  for series, where the absolute step and the starting term modulo
  that step group shifted, extended and reversed windows. A hypothetical
  replacement amount must also belong to the same split. The analyzer
  checks the amounts in the exported stories and compares numeric
  families in training with the union of both probes. Individual sums,
  steps and partial calculations can still recur.
* The final variant of each entry in
  `MOVES` is reserved for the indexed probe turn. The analyzer checks
  for overlaps with training templates, rendered follow-ups and entire
  `> ` lines of the release after normalization. The release guard also
  checks generated exchanges for its own held content and checks
  translations in their destination language. These checks cover
  exact constructions and generated worlds. They cannot exclude every
  equivalent paraphrase or a related arithmetic problem elsewhere.
* The pronoun table counts only follow-ups immediately after a total.
  The full audit requires a clarification rate between 40% and 60% in
  each language. It also checks for clarifications on both turn two and
  a later turn, and for replies identifying the person without repeating
  the question. Same-gender pairs also appear with explicit references
  in other operations.
* The paired probe changes the context while keeping the indexed
  question verbatim and requiring a different answer. A pronoun can
  call for a number on one side and a clarification on the other.
  This selects contrasts and underrepresents moves that always have
  the same reply, such as a completely unspecified rejection. The
  separate order probe uses familiar wording on held scenes, crossing
  both transfer directions with both question orders. Its four pairs
  per scene share evidence. Do not treat them as independent trials.

## Training and regression checks

The earlier sampler at `18dd7691` held out a noun together with the
numbers. Removing the noun from the exported transfer keys exposed
4,430 shared triples out of 4,650 in the contrast probe. Grouping
series by step and residue exposed 119 shared families out of 119.
Rebuilding all three files gives zero overlaps in both comparisons,
also when counting the order probe and hypothetical replacements.
Regenerate the probes along with the training data when changing
the split. Old exports are incompatible.

The [opt-in L profile](../../training/configs/experiments/dialogue/l-dialogue.toml)
keeps the ten-epoch text phase and uses 3,072 chat steps instead of a
fraction of text steps. This is a separate budget. Compare it to the
same profile with `each = 0` and no overrides, using distinct run tags.
The ordinary recipes retain their original schedules. No published dataset
or decoder changes.

With the same 478,299 fitting records, seed, tokenizer and 98,304 rows,
the [replay control](results/control.json) and [dialogue run](results/audit.json)
deliver different amounts of supervision.

| CPU audit | Release targets | Older instruction targets | Dialogue targets | Total |
|---|---:|---:|---:|---:|
| Replay control | 10,771,623 | 1,717 | 0 | 10,773,340 |
| Dialogue profile | 6,810,991 | 1,717 | 3,394,174 | 10,206,882 |

Replacing 36,109 replay rows removes 3,960,632 release targets. The
dialogue profile has 566,458 fewer targets overall (5.26%) at equal
steps. This trade-off may affect retention. Neither CPU audit measures
what a trained model retains.

```powershell
python -m training.train training/configs/experiments/dialogue/l-dialogue.toml --seed 0 --tag dialog-a
python -m training.check_dialogue RUN_ID nsm/out/contrast.jsonl --out nsm/out/contrast-score.json
python -m training.check_dialogue RUN_ID nsm/out/order.jsonl --out nsm/out/order-score.json
python -m training.check_instructions RUN_ID
python -m training.check_instructions RUN_ID --no-options
```

Replace `RUN_ID` with the local run id. The checks score greedy replies
with the gold preceding conversation, including a correct end marker.
Read `correct` out of twice the pair count, `both` and `unchanged` out of
the pair count. The latter flags position-only behavior even when one
answer happens to match. For an effect estimate use at least three
matched seeds, count all optimizer steps, and compare the ordinary
benchmark, grounding and validation alongside both probes. This audit
makes no claim of improved accuracy, steps to threshold or transfer.

`each` sets the quota per source language and operation.
`quotas = { what_if = 3072 }` overrides one operation. Raise
`steps` or `max_share` if needed. The cap applies to complete rows
after packing. Selected rows replace ordinary replay within that budget.
Skill and book-question rows are excluded, and the original in-place
instruction sampler uses the remaining replay rows. Impossible quotas,
missing labels, a repeated indexed prompt within a cell or a missed
batch stop the run. The audit command targets this release-only replay
profile. Very large quotas can exhaust finite scene families.
Re-run the CPU audit after changing the recipe or tokenizer. A smoke run
uses up to two examples per operation and eight chat steps.

The worlds are deliberately small. Lists are supplied, names come from
the language's training cast, transfer counts use digits with restricted
noun agreement and language switching translates the immediately
preceding answer within an aligned vocabulary. The paired checks do
not measure free-running dialogue recovery.
