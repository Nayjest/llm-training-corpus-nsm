# Datasets

[README](../README.md) · **Datasets** · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

What `python -m nsm.release` writes, how big it is, what it covers, and
how far the generator can go.

## Files

Generated datasets are committed in [`datasets/`](../datasets/), one folder
per language, as plain UTF-8 text with LF line ends. They are built by
`python -m nsm.release`: deterministic (fixed seed — the same code gives
the same bytes) and deduplicated (every record text is unique). Chunks of
draws, the defrule draws and the dictionary passes each have a seed of
their own, so they run in parallel, one process per core, and are merged
in seed order: the bytes do not depend on how many cores there are.
Each scene is told with draws of its own, seeded from the chunk, so a
change in how one kind of text is told leaves the other scenes as they
were. Records come in level order (see [Levels](#levels)), and within a
level by a hash of where they were drawn, not of their text, so a record
that changes keeps its place and a release diff shows only the lines
that changed.

| File | Content |
|---|---|
| `<lang>/train.txt` | training text: records separated by one blank line |
| `<lang>/valid.txt` | held-out records, same format: a record goes here when `crc32(text) % 20 == 0`, so the split stays stable when the dataset grows |
| `<lang>/probe.txt` | records that show what train never shows: a green book, a red cup, a yellow apple, the facts 3 + 4 = 7, 2 + 6 = 8 and 6 × 7 = 42; the words of three concept cards; a false belief about a key and a moved box with a book; two held-out names (see [Valid and probe](#valid-and-probe)) |
| `<lang>/records.yaml` | every record with `type` (scenario or dictionary type), `split`, `layer` (its level), `word`, `text` |
| `<lang>/sample.yaml` | one record of each type — small enough to read in the browser |
| `stats.json` | the numbers below, per-type counts and the uniqueness curve |

```python
from pathlib import Path
records = Path("datasets/en/train.txt").read_text(encoding="utf-8").split("\n\n")
```

## Shipped size

Each language gets up to 25,000 unique stories, the arithmetic, clock,
calendar, explanation, science, measure, geography, history, program and word records and the talks; Ukrainian also gets the dictionary records (`defrule`, `define`, `name`, `newword`), at most 300 of a type about one word. This table
is rewritten by `python -m nsm.release`:

<!-- dataset-stats:start -->
| | `en` | `es` | `pl` | `uk` |
|---|---:|---:|---:|---:|
| records (train + valid + probe) | 32,160 + 1,730 + 470 | 32,123 + 1,746 + 460 | 32,242 + 1,653 + 484 | 36,355 + 1,917 + 480 |
| unique stories | 25,249 | 25,231 | 25,237 | 25,249 |
| arithmetic records | 1,925 | 1,925 | 1,925 | 1,925 |
| clock records | 240 | 240 | 240 | 240 |
| calendar records | 114 | 114 | 114 | 114 |
| explanation records | 40 | 40 | 40 | 40 |
| science records | 122 | 122 | 122 | 122 |
| measure records | 107 | 107 | 107 | 107 |
| geography records | 287 | 287 | 287 | 287 |
| history records | 310 | 310 | 310 | 310 |
| program records | 498 | 498 | 498 | 498 |
| word records | 912 | 895 | 940 | 937 |
| definition records | 557 | 561 | 560 | 560 |
| talk records | 3,999 | 3,999 | 3,999 | 3,999 |
| dictionary records (uk only) | — | — | — | 4,364 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 90% | 92% | 91% | 92% |
| characters | 11,790,903 | 12,460,078 | 11,780,677 | 11,409,959 |
| words (tokens) | 2,152,830 | 2,178,656 | 1,730,112 | 1,789,085 |
| distinct word forms | 1,440 | 1,619 | 2,571 | 2,615 |
| distinct characters | 88 | 99 | 103 | 120 |
| UTF-8 size | 11.3 MB | 12.5 MB | 12.1 MB | 18.9 MB |
| same text after `gzip -9` | 2.0 MB | 2.0 MB | 2.1 MB | 2.5 MB |
<!-- dataset-stats:end -->

"Distinct word forms" counts every inflected form separately («яблуко»,
«яблука», «яблуком» are three) and includes the names. Per-type counts
are in [`datasets/README.md`](../datasets/README.md).

## Levels

Every record has a level, its `layer` in `records.yaml`: the highest
level of the concept cards it says (see [Concepts, levels and
areas](concepts.md)). A story's or a talk's come from the ids of its
scene — the actions, things, traits, links and questions
(`nsm.concepts.world_ids`) — and a one-pass record's from its operation,
its things and what it asks, or, for a word record that quotes a
sentence, from that sentence's scene; a prime is level 0. A definition carries
its card's level, a Ukrainian dictionary record its word's layer, which
the concepts check keeps equal to the card's level. The three files are
in level order, and within a level the definitions come first, so a
model read from the start meets a concept's definition before the
scenes that use it. Shuffle the records to train without this order.
This table is rewritten by `python -m nsm.release`:

<!-- dataset-levels:start -->
| level | `en` | `es` | `pl` | `uk` |
|---|---:|---:|---:|---:|
| 0 | 9 (0%) | 12 (0%) | 10 (0%) | 12 (0%) |
| 1 | 399 (1%) | 403 (1%) | 413 (1%) | 3,870 (10%) |
| 2 | 2,603 (8%) | 2,677 (8%) | 2,658 (8%) | 3,512 (9%) |
| 3 | 13,472 (39%) | 13,330 (39%) | 13,246 (39%) | 13,381 (35%) |
| 4 | 12,844 (37%) | 12,983 (38%) | 12,900 (38%) | 12,829 (33%) |
| 5 | 3,065 (9%) | 3,208 (9%) | 3,191 (9%) | 3,176 (8%) |
| 6 | 1,431 (4%) | 1,425 (4%) | 1,667 (5%) | 1,427 (4%) |
| 7 | 519 (2%) | 273 (1%) | 276 (1%) | 289 (1%) |
| 8 | 18 (0%) | 18 (0%) | 18 (0%) | 256 (1%) |
<!-- dataset-levels:end -->

## Coverage

Size says how much text there is, not what it is about. The release
also counts how the stories split over the packs (the concept
families), how many of the world's objects the text names, and, in
Ukrainian, which NSM primes it says (`nsm/coverage.py`). A prime that is
never said is a concept the corpus does not teach yet. This table is
rewritten by `python -m nsm.release`:

<!-- coverage:start -->
| stories per pack | `en` | `es` | `pl` | `uk` |
|---|---:|---:|---:|---:|
| `counting` | 2,043 (8%) | 2,021 (8%) | 2,007 (8%) | 2,001 (8%) |
| `day` | 1,588 (6%) | 1,676 (7%) | 1,685 (7%) | 1,648 (7%) |
| `needs` | 1,389 (6%) | 1,373 (5%) | 1,387 (5%) | 1,411 (6%) |
| `belief` | 1,240 (5%) | 1,228 (5%) | 1,228 (5%) | 1,227 (5%) |
| `work` | 1,139 (5%) | 1,180 (5%) | 1,133 (4%) | 1,162 (5%) |
| `base` | 1,168 (5%) | 1,154 (5%) | 1,150 (5%) | 1,140 (5%) |
| `family` | 1,079 (4%) | 1,103 (4%) | 1,107 (4%) | 1,107 (4%) |
| `quantifiers` | 1,046 (4%) | 1,026 (4%) | 1,026 (4%) | 1,028 (4%) |
| `space` | 1,015 (4%) | 984 (4%) | 1,006 (4%) | 1,004 (4%) |
| `exchange` | 1,015 (4%) | 988 (4%) | 993 (4%) | 984 (4%) |
| `rules` | 954 (4%) | 969 (4%) | 953 (4%) | 957 (4%) |
| `holidays` | 929 (4%) | 689 (3%) | 928 (4%) | 930 (4%) |
| `time` | 776 (3%) | 771 (3%) | 755 (3%) | 746 (3%) |
| `properties` | 767 (3%) | 762 (3%) | 756 (3%) | 752 (3%) |
| `hearing` | 759 (3%) | 756 (3%) | 747 (3%) | 740 (3%) |
| `places` | 738 (3%) | 751 (3%) | 735 (3%) | 736 (3%) |
| `kinds` | 752 (3%) | 725 (3%) | 738 (3%) | 741 (3%) |
| `routines` | 741 (3%) | 730 (3%) | 744 (3%) | 733 (3%) |
| `deal` | 732 (3%) | 732 (3%) | 722 (3%) | 721 (3%) |
| `persistence` | 722 (3%) | 738 (3%) | 708 (3%) | 704 (3%) |
| `scenes` | 704 (3%) | 702 (3%) | 707 (3%) | 712 (3%) |
| `weather` | 663 (3%) | 692 (3%) | 656 (3%) | 650 (3%) |
| `matter` | 581 (2%) | 604 (2%) | 609 (2%) | 644 (3%) |
| `animals` | 497 (2%) | 551 (2%) | 522 (2%) | 528 (2%) |
| `ability` | 508 (2%) | 510 (2%) | 502 (2%) | 500 (2%) |
| `motion` | 472 (2%) | 505 (2%) | 475 (2%) | 467 (2%) |
| `physics` | 390 (2%) | 422 (2%) | 404 (2%) | 410 (2%) |
| `life` | 346 (1%) | 417 (2%) | 374 (1%) | 386 (2%) |
| `shop` | 255 (1%) | 235 (1%) | 246 (1%) | 245 (1%) |
| `goals` | 239 (1%) | 233 (1%) | 232 (1%) | 231 (1%) |
| `plurality` | 2 (0%) | 4 (0%) | 2 (0%) | 4 (0%) |
| objects named | 58 of 64 | 58 of 64 | 58 of 64 | 58 of 64 |

Objects never named: cook_food, count, draw, drive, read, write.

NSM primes said in `uk`: 63 of 65, counted by exponent, so a count is an upper bound: «мала» is SMALL and also "she had". Never: THERE IS, (IS) MINE. Fewer than 10 times: THE SAME (6), A SHORT TIME (4).
<!-- coverage:end -->

## Generator capacity

The shipped size is a choice, not a limit. Unique stories as a function
of scenes drawn (all 31 packs, measured 2026-12-08, with the
presentation forms):

| scenes drawn | `en` | `es` | `pl` | `uk` |
|---:|---:|---:|---:|---:|
| 1,000 | 988 | 993 | 989 | 992 |
| 5,000 | 4,894 | 4,936 | 4,920 | 4,920 |
| 20,000 | 18,943 | 19,289 | 19,199 | 19,254 |
| 50,000 | 45,118 | 46,519 | 46,286 | 46,491 |
| 100,000 | 85,591 | 89,288 | 88,596 | 89,328 |
| 200,000 | 161,056 | 169,394 | 167,716 | 169,540 |
| scenes per second (4 languages in parallel) | ~1,000 | ~990 | ~940 | ~930 |

The curve keeps rising: from 100,000 to 200,000 draws three in four
new scenes or more are still new texts. Variety is uneven across
scenarios — out of 3,000 draws `more_here` gives 2–4 texts,
`high_thing_alone` 2,203–2,442 and `fetch` 1,955–2,555, while
three-person scenarios such as `heard_lie`, `witness` and `rivalry`,
the counting scenarios, `buy_thing`, `birthday` and `name_day` (numbers
or two gifts × names × objects), the space scenarios (relations ×
containers × furniture), the properties scenarios (colours and sizes ×
objects) and the kinds scenarios give 2,750 to 3,000. Of the quantifier
scenarios, `all_in_the_box` and `fruits_in_all` give 2,998, while
`vegetables_in_all` and `toys_in_all` give about 2,620–2,650, because
only a few vegetables and toys can be counted. Scenarios with one
child, one grown-up and little else give few: out of 3,000 draws
`wake_child` gives 254–446 texts, `feed_cat` 409–672,
`grandparent_died` 390–714, `puddle_freezes` and `kettle_boils`
381–736, `put_on_warm` 446–668, `icicle_melts` 681–1,114, `rain_home`
696–1,107, `float_sink` 672–1,092, `glass_breaks` 941–1,429,
`plant_grows` 1,015–1,704, `new_year` 1,698–2,343, the holidays of one
calendar `thanksgiving` 1,699, `reyes` 1,858, `wigilia` 2,030 and
`easter_egg` 2,533, `tidy_rule` 1,098–2,109 and `winter_hat`
1,278–1,806 (fewest in English, which has fewer word forms to vary).
The routines of the `day` pack have one person and one food, so
`evening` gives 619–974 texts, `morning` 948–1,341 and `whole_day`
1,357–2,133. The presentation forms raised all of these: a scene told
as a list, as a table or with a title is a text of its own. The
scenes-per-second row depends on the machine's load: one language at a
time runs at about 820–930. More
variety comes from new objects, actions and branches (`vary`), not from
more draws.

## Valid and probe

Every text is kept once, so no text is in two splits.

`valid` is a held-out sample of the same distribution, not an
out-of-distribution test: a valid story differs from its nearest train
story by names, objects or a branch, never by a scenario. Its lines are
made by the same templates, so most of them, and most of its
question–answer pairs, occur in train word for word; what valid
measures is the whole record, not a new sentence.

`probe` is the out-of-distribution test. A record goes there, and never
to train or valid, when its text shows something held out (`nsm/release.py`).
The record's text decides, not the scene it came from: a red cup's scene
whose record only asks «Де чашка?» stays in train. Four groups are held out:

- **Combinations** (`PROBE`): a green book, a red cup, a yellow apple,
  and the arithmetic facts 3 + 4 = 7, 2 + 6 = 8 and 6 × 7 = 42 in any of
  their forms (4 + 3, 7 − 4, «три груші й чотири груші», 42 ÷ 6). Train
  still shows green things and books, red things and cups, 3, 4 and 7 in
  other sums, and the rest of the times table. The stories do count, so
  a fact like 7 − 3 can still turn up in train inside a story («мала
  сім, дала три»); the probe then asks whether it carries over to the
  bare numbers.
- **Words** (`HELD_CARDS`): the concept cards *invent*, *medicine* and
  *loop*. Their definitions, both ways, and any record that says the
  word in any form go to probe. No other card names them, so train
  never has the word at all. The Ukrainian dictionary holds out none of
  its words: all of them are story words.
- **A scenario with a thing** (`HELD_SCENES`): a false belief about a key
  and a moved box with a book in it, as stories and as talks. Keys and
  books stay in the other scenarios, and these scenarios keep the other
  things.
- **Names**: each language has a man's and a woman's name that train
  never shows (`held_out` in `names.yaml`: Robert and Emma, Pablo and
  Carmen, Paweł and Ewa, Богдан and Зоряна). The release tells
  `NAME_DRAWS` stories with them in place of the first name of each
  gender and keeps those that name one; a model copies a name it has
  never seen, or does not.

A model that composes what it has seen answers the probe; one that
memorizes pairs does not.
