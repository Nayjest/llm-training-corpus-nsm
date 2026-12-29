# Asking about the same knowledge in different ways

The [access generator](../nsm/core/access/) builds independent question and
answer pairs from finite facts. For example, the usual count for a person's
hands supports direct recall, recognition of a false count, comparison with
another body part and the total for a group.

## Run

```bash
python -m nsm --lang uk --types access --each 8 --print
python -m nsm.core.access --out access-run --seed 0
python -m nsm.core.access --full --out access-all --seed 0 --budget 32768
python -m nsm.validate --scenario access
python -m unittest nsm.test_access
```

The first command previews unsplit records. Each export requires a fresh
directory and runs all languages by default. Repeat `--lang uk --lang en`
to select languages. A different seed rotates wordings and examples.

The regular corpus and the default export take the same bounded pass.
The [selection policy](../nsm/core/access/selection.py) allows **4,096
records per language** across all splits, with one answer per prompt.
This is a proposed mixture for the next release. Its effect on model
quality needs a training experiment.

| Within that limit | Maximum |
|---|---:|
| Geography, including definitions in that area | 300 |
| Part-of-speech questions and lists together | 96 |
| First name and surname lists together | 48 |
| Definitions, recognition, completions and form exercises together | 512 |
| Multiplications of body-part counts | 180 |

The pass keeps the prime examples and applications, judgments, short
counts and calendar sequences first. Then operations and domains take
turns. Paired checks travel together. Parts of speech take equal turns
and rare definitions have priority within an area. Formal anatomical
terms marked in the language resource and gaps that just copy a hint
stay in the exhaustive export. Different answers to an open question
remain possible when checking the text.

Use `--full` to audit every candidate separately from the release. In
either profile, `--budget` only controls the **subsequent** draw from
train. Zero uses all training records. The default 32,768 already fits
the whole release selection. Only the bounded seed-zero export matches
the regular corpus.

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
A list covers each member actually returned. In the full audit, two sources
can justify the same text and each retain credit. The bounded pass credits
the selected proof only.
The same fact can have exercises in multiple splits, so split columns need
not add to the unique count. Ten wordings of the same multiplication count
once toward that operation on the count fact. The metric does not enumerate
all phrasings, all N-element subsets or every possible number of people.

A category permits lookup in both directions. A part permits a whole and
the reverse. A count permits a quantity, a reverse question, comparison,
verification and multiplication. A directional comparison uses coordinates.
A definition supports recognition and may support a gap if it contains an
identified word. A marked mention supports restoring the attested form in
context. It gives no evidence about which sense the writer intended. For
example, a reference to a hand in a definition gives no number of hands.
All 65 primes have examples and applications. Selected pairs also have
contrasts. GOOD and BAD have judgments about specific deeds.

The taxonomy comes from typed relations and explicitly supplied classes.
Generic heads used in glosses are excluded before computing transitive
paths. Alternative spellings, gender and aspect forms and historical
variants are retained in the inventory. Only selected pairs of comparable
senses supply synonym questions. Contrast-specific labels keep adjectives
such as Ukrainian *істинний* separate from the noun *правда*.

The inventory includes scenario packs, roles, actions, states, feelings
and object classes. Their changing values belong to the scenario engines.
For example, who holds a key requires an instantiated state. World IDs,
forms and the Ukrainian dictionary index are catalog entries, not additional
assertions. No static fact is inferred from silence, a shared topic, a
translation gap or an arbitrary situation. The specialized sources retain
their own assumptions, including the calendar for Ukraine, the geography
cutoff and the simple material rules of the science exercises.

## Independent checks

The [reader](../nsm/core/access/readback.py) binds anatomy counts, their
checks, comparisons and products directly from the forms and numeral
tables. Other exercises share the generator's question enumeration
to index prompts. All answers are checked without calling the solver.
The reader takes a rendered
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
probe checks run first. Validation groups products by unordered factors,
hidden choices and comparisons by unordered pairs, gaps by definition,
larger lists by category, size and initial, and scene questions by role
including aliases. These keys group variants across languages. Each
export rejects a prompt shared between access train and validation.
The evaluations test exercises on knowledge that may also occur in
other record types. Reserved book
passages stay out of the generator. Every export checks the chat round
trip and rejects exact training overlap with existing validation or probe
texts. A failed export stops, leaving its directory for inspection.

## Read the audit

| File | How to use it |
|---|---|
| `summary.json` | Read record counts, inventory sizes, truth balance, concept and sample statistics by language. |
| `coverage.csv` | Filter by language, domain, operation and source. An asterisk is a subtotal. Use one aggregation level at a time. |
| `gaps.csv` | Every unsampled pair with its source key and reason. Release selection excludes an available candidate. A sample budget gap has a training record. A probe or validation gap is intentionally withheld. |
| `<lang>/catalog.json` | Inspect the inventory of finite and situation-dependent sources. |
| `<lang>/concepts.csv` | Inspect each card across common operations. “No typed evidence” means no relevant typed edge was found. It leaves the underlying question open. |
| `<lang>/facts.jsonl.gz` | Read each fact's required and covered operations, including blocks. Operations outside that fact shape are inapplicable. |
| `<lang>/records.jsonl.gz` | Inspect the first proof, operation, domain, layer, split and chat messages of each unique text. |
| `<lang>/records.yaml` | Use the same text, type, split and layer fields as the training reader. |

In the coverage table, `available` counts exercises before release selection,
`generated` counts those actually exported and `sample` counts the final
training draw. The table separates missing or unusable language data
(`missing`), curated exclusions (`excluded`), reserved passages and
operations that do not apply to a relation.

The training draw first represents operation and domain combinations. It prioritizes
rare cards and names within each combination, includes lists and exercises
that cover several new facts, then fills from the remaining distinct pairs
before repeats. A rare card has at most one incoming dependency from
another card. This is a graph measure. The separate rare-name pool comes
from the names resource. The denominator for both directions on rare cards
uses the local definitions that reached training.

## Reference run

Seed zero on the 0.32.0 sources found 3,223 cards in 43 areas, 2,573
lexical senses overlapping the cards, 65 primes and 179,371 evidence
rows across six languages. The plan uses 60 relations in 47 domains.
All six bounded passes retain all 31 operations and a distinct example
and application for each of the 65 primes.

### Bounded release

The regular pass keeps 24,576 unique prompts, with 23,694 records in
train, 667 in validation and 215 in probe. All training records fit
both corpus and chat layouts at context 512. The 4,096 records in each
language add 4.65–4.94% by count and 1.45–1.54% by UTF-8 bytes relative
to the existing split files, before deduplication with other types.
Ten single-turn prompts also occur in the existing training files.
All ask calendar counts and have equivalent answers in words and digits.

| Language | Train | Valid | Probe | Train pairs / available | Rare both / local rare | Train yes / no / unknown |
|---|---:|---:|---:|---:|---:|---:|
| de | 3,950 | 113 | 33 | 4,229 / 41,186 | 125 / 2,419 | 282 / 282 / 121 |
| en | 3,941 | 101 | 54 | 4,188 / 50,950 | 124 / 2,572 | 281 / 281 / 122 |
| es | 3,968 | 104 | 24 | 4,234 / 42,310 | 125 / 2,390 | 288 / 288 / 124 |
| fr | 3,957 | 107 | 32 | 4,269 / 40,901 | 124 / 2,405 | 285 / 285 / 127 |
| pl | 3,918 | 115 | 63 | 4,218 / 50,325 | 125 / 2,433 | 292 / 292 / 126 |
| uk | 3,960 | 127 | 9 | 4,207 / 43,475 | 124 / 2,358 | 283 / 283 / 125 |

The selection covers 26,186 of 269,147 available fact–operation pairs
across splits. The other 242,961 remain in the full export. Of the 771
rare card–language pairs selected for definition in train, 747 also have
recognition there. The table shows the larger denominator of all rare
cards with a local definition. Per language the selection includes 300
geography records, 48 direct part-of-speech questions plus 48 lists,
30–32 name lists including 15–16 surname lists, and 512 records derived
from definitions.

### Exhaustive audit

The full export renders 228,418 rows and keeps 227,821 unique texts.
It has 213,145 in train, 13,590 in validation and 1,086 in probe. The
32,768-record training draw per language retains all 251,403 training
pairs and all 14,498 eligible rare card–language pairs in both directions.
For example, one multiplication on a fact can preserve coverage when
another multiplication on the same fact is dropped.

| Language | Unique texts | Available pairs covered | Train pairs retained | Rare both / eligible |
|---|---:|---:|---:|---:|
| de | 37,427 | 41,186 / 41,186 | 38,649 / 38,649 | 2,412 / 2,412 |
| en | 39,719 | 50,950 / 50,950 | 47,700 / 47,700 | 2,549 / 2,549 |
| es | 37,323 | 42,310 / 42,310 | 39,330 / 39,330 | 2,373 / 2,373 |
| fr | 37,066 | 40,901 / 40,901 | 38,243 / 38,243 | 2,393 / 2,393 |
| pl | 38,665 | 50,325 / 50,325 | 46,593 / 46,593 | 2,417 / 2,417 |
| uk | 37,621 | 43,475 / 43,475 | 40,888 / 40,888 | 2,354 / 2,354 |

The available denominator excludes 684 reserved pairs, 1,612 unverified
variants and 732 generic gloss pairs. A further 5,795 pairs lack usable
data. Of these, 5,179 have no local definition, 404 require a single
part of speech for a phrase, 120 lack an explication, 80 lack a local
term and 12 are outside the card graph. The remaining 5,282,531 cells
are inapplicable to the relation.

### Examples from the bounded pass

| Question | Answer |
|---|---|
| Скільки рук у людини? | Дві. |
| Скільки рук зазвичай у трьох людей? | 6. |
| Перелічи кілька кольорів. | Чорний, білий і синій. |
| Назви три водні тварини. | Форель, рак і щука. |
| Назви три імені. | Ельдар, Остромир і Амалія. |
| Антонім до «добрий»? | Поганий. |
| Вибрано одне слово з двох — «осінь» або «домкрат». Чи належить воно до категорії «інструмент»? | Невідомо. |
| How many hands does a human have? | Two. |
| How many hands do three people usually have in total? | 6. |
| Three random animals. | Eagle, flounder and frog. |
| A passerby helped someone who had fallen get back up. Was that good or bad? | Good. |
