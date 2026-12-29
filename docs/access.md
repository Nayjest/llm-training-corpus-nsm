# Asking about the same knowledge in different ways

The [access generator](../nsm/core/access/) builds independent question and
answer pairs from finite facts. For example, the usual count for a person's
hands supports direct recall, recognition of a false count, comparison with
another body part and the total for a group.

## Run

```bash
python -m nsm --lang uk --types access --each 8 --print
python -m nsm.core.access --out access-run --seed 0 --budget 32768
python -m nsm.validate --scenario access
python -m unittest nsm.test_access
```

The first command previews unsplit records. The second requires a fresh
directory and runs all languages by default. Repeat `--lang uk --lang en`
to select languages. Use `--budget 0` for the whole training partition.
A different seed rotates wordings and draws from eligible examples.
The regular corpus uses the seed-zero pass through `ONE_PASS`.

With the training dependencies installed, check the exported files through
the release builder, tokenizer, assistant answer spans and row allocator.

```bash
python -m training.check_access --run access-run --context 512
```

This compares every split against the result of `build`, `unique` and
`split_of` for `access` alone. It loads the checked-in
`bpe8k-de-en-es-fr-pl-uk-d0.26.1-chat-digits` tokenizer, uses a temporary
encode cache, and reports how many training and sampled records fit each
layout. It loads no model. The regular release deduplicates all record
types together and sorts by layer. The [training reader](../training/data.py)
reads the type and layer from `records.yaml`, with default weight one.
Only `train.txt` is training data. The separate `sample.txt` is a subset
for measuring a bounded draw. Adding it to train would double its weight.
Code changes and a new version of [datasets](datasets.md) ship separately.

## What is counted

The [inventory](../nsm/core/access/inventory.py) visits all cards, deeper
explications, lexical senses and their typed edges, all primes, synonyms,
marked uses inside explanations, book situations, names, alphabets,
objects, their colors and uses. [Adapters](../nsm/core/access/special.py)
read calendar order, geography, historical dates, science rules, shapes,
measurements, estimates, occupations, explanations and prerequisites for
tasks. [Supplementary facts](../nsm/core/facts/access.yaml) give usual
counts, anatomy, classes, contrasts and example groups. The six
`nsm/langs/<code>/access.yaml` files provide inflections, questions,
prime examples and situations. Generation uses the standard library.

The unit of coverage is one language, one source-qualified fact
(`source/relation/subject/value`) and one [operation](../nsm/core/access/plan.py).
A list covers each member actually returned. Two sources can justify the
same text. They each retain credit, while a repeated text occupies one row.
The same fact can have exercises in multiple splits, so split columns need
not add to the unique count. Ten wordings of the same multiplication count
once toward that operation on the count fact. The metric does not enumerate
all phrasings, all N-element subsets or every possible number of people.

A category permits lookup in both directions. A part permits a whole and
the reverse. A count permits a quantity, a reverse question, comparison,
verification and multiplication. A directional comparison uses coordinates.
A definition supports recognition and may support a gap if it contains an
identified word. Marked mentions support contextual explanations. A
mention alone cannot establish a class, an opposite or a count. For
example, a reference to a hand in a definition gives no number of hands.
All 65 primes have examples and applications. Selected pairs also have
contrasts. GOOD and BAD have judgments about specific deeds.

The inventory includes scenario packs, roles, actions, states, feelings
and object classes. Their changing values belong to the scenario engines.
For example, who holds a key requires an instantiated state. World IDs,
forms and the Ukrainian dictionary index are catalog entries, not additional
assertions. No static fact is inferred from silence, a shared topic, a
translation gap or an arbitrary situation. The specialized sources retain
their own assumptions, including the calendar for Ukraine, the geography
cutoff and the simple material rules of the science exercises.

## Independent checks

The [reader](../nsm/core/access/readback.py) indexes prompt templates
and their arguments without calling the answer solver. It reads a rendered
question and answer, looks up all supported senses or inverse results,
checks list members, distinctness, count and initials, and checks calendar
order. It uses repeated addition for products and compares years,
coordinates and ordered magnitudes directly. Multiple possible answers
are accepted within the recorded inventory and grammar. Free paraphrases
outside that grammar are outside this check.

False cases use explicit incompatibility, reversed strict order or a
different value of a single-valued relation. A hidden choice between
two objects gives a definite answer only when both alternatives agree.
The three positions in `truth` are yes, no and unknown. The release's
probe checks run first. The same unordered pair of factors or hidden
objects stays on the same side of the access validation boundary across
wordings and languages. This tests combinations. It does not withhold
basic world knowledge shared with the other record types. Reserved book
passages stay out of the generator. Every export checks the chat round
trip and rejects exact training overlap with existing validation or probe
texts. A failed export stops, leaving its directory for inspection.

## Read the audit

| File | How to use it |
|---|---|
| `summary.json` | Read record counts, inventory sizes, truth balance, concept and sample statistics by language. |
| `coverage.csv` | Filter by language, domain, operation and source. An asterisk is a subtotal. Use one aggregation level at a time. |
| `gaps.csv` | Every required pair missing from the sample, with its source key and reason. A budget gap has a training record. A probe or validation gap is intentionally withheld. |
| `<lang>/catalog.json` | Inspect the inventory of finite and situation-dependent sources. |
| `<lang>/concepts.csv` | Inspect each card across common operations. “No typed evidence” means no relevant typed edge was found. It leaves the underlying question open. |
| `<lang>/facts.jsonl.gz` | Read each fact's required and covered operations, including blocks. Operations outside that fact shape are inapplicable. |
| `<lang>/records.jsonl.gz` | Inspect the first proof, operation, domain, layer, split and chat messages of each unique text. |
| `<lang>/records.yaml` | Use the same text, type, split and layer fields as the training reader. |

The draw first represents operation and domain combinations. It prioritizes
rare cards and names within each combination, includes lists and exercises
that cover several new facts, then fills from the remaining distinct pairs
before repeats. A rare card has at most one incoming dependency from
another card. This is a graph measure. The separate rare-name pool comes
from the names resource. The denominator for both directions on rare cards
uses the local definitions that reached training.

## Reference run

The seed-zero run against the 0.31.1 source inventory found 3,223 cards in
43 areas, 2,573 lexical senses (overlapping the cards), 65 primes and
179,491 language-specific evidence rows. Across 47 domains the plan uses
60 relations and 31 operations. It rendered 266,477 rows and retained
265,871 unique texts, with 263,934 for train, 634 for validation and
1,303 for probe. The training truth checks gave 26,438 yes, 26,436 no
and 1,308 unknown answers.

| Language | Local base definitions / cards | Unique texts | Covered / eligible pairs | Draw / train pairs | Rare cards both ways / train eligible |
|---|---:|---:|---:|---:|---:|
| uk | 2,990 / 3,223 | 43,854 | 49,767 / 49,767 | 44,408 / 49,673 | 2,357 / 2,357 |
| en | 3,213 / 3,223 | 46,325 | 57,608 / 57,608 | 49,516 / 57,183 | 2,550 / 2,550 |
| pl | 3,071 / 3,223 | 45,033 | 56,749 / 56,749 | 49,781 / 56,278 | 2,420 / 2,420 |
| es | 3,019 / 3,223 | 43,563 | 48,600 / 48,600 | 43,252 / 48,297 | 2,375 / 2,375 |
| de | 3,049 / 3,223 | 43,783 | 47,595 / 47,595 | 42,072 / 47,431 | 2,413 / 2,413 |
| fr | 3,040 / 3,223 | 43,313 | 47,201 / 47,201 | 42,024 / 46,865 | 2,395 / 2,395 |

Across languages, 307,520 of 314,840 required pairs outside the reserved
passages were realized (97.68%). The remaining 7,320 lack local definitions
(6,698), suitable single-word forms for part-of-speech exercises (402),
explications on draft cards (120), terms (88), or a card for the sense
`aloud` (12). A further 684 pairs use reserved passages. Of the full
fact-by-operation grid, 5,248,697 cells have no operation for that kind of
fact. For example, a calendar successor cannot supply a body-part count.
The inventory leaves facts embedded only in unstructured prose unasserted.

The draw of 32,768 texts per language covered 271,053 of 305,727
training pairs (88.66%). All training pairs were present for 28 of 31
operations. The budget left 14,036 comparisons, 15,240 truth checks and
5,398 part-of-speech pairs out. Of 15,498 rare card-language pairs,
14,589 had a local definition. All 14,510 train-eligible ones appeared
in both directions. These figures measure data exposure. They do not
measure a model's ability to answer.

## Examples from seed zero

| Question | Answer |
|---|---|
| Скільки рук у людини? | Дві. |
| Скільки рук зазвичай у трьох людей? | 6. |
| Перелічи кілька кольорів. | Чорний, білий і синій. |
| Назви три водні тварини. | Форель, рак і щука. |
| Антонім до «добрий»? | Поганий. |
| Вибрано одне слово з двох — «кріт» або «фіалка». Чи належить воно до категорії «тварина»? | Невідомо. |
| How many hands does a human have? | Two. |
| How many hands do three people usually have in total? | 6. |
| Three random animals. | Eagle, flounder and frog. |
| A passerby helped someone who had fallen get back up. Was that good or bad? | Good. |
