# Datasets

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · **Datasets** · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

What `python -m nsm.release` writes, how big it is, what it covers, and
how far the generator can go.

## Files

Generated datasets are committed in [`datasets/`](../datasets/), one folder
per language, as plain UTF-8 text with LF line ends. They are built by
`python -m nsm.release`: deterministic (fixed seed — the same code gives
the same bytes) and deduplicated (every record text is unique). Chunks of
draws, the talks, the stories told with the held-out names, the defrule
draws and the dictionary passes each have a seed of their own, so they run in parallel, one process per core, and are merged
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
| `<lang>/records.yaml` | every record with `type` (the scenario, the record kind such as `arithmetic` or `talk`, or the dictionary type), `split`, `layer` (its level), `word`, `text` |
| `<lang>/sample.yaml` | one record of each type — small enough to read in the browser |
| `stats.json` | the numbers below, per-type counts and the uniqueness curve |

```python
from pathlib import Path
records = Path("datasets/en/train.txt").read_text(encoding="utf-8").split("\n\n")
```

## Shipped size

Each language gets up to 25,000 unique stories, plus the stories told
with the held-out names (about 250); the arithmetic, clock, calendar,
explanation, science, measure, geography, history, grid, shape, number,
logic, relation, sequence, mind, prediction, steps, estimate, people,
game, program, word and definition records; and the talks; Ukrainian also gets the dictionary records (`defrule`, `define`, `name`, `newword`), at most 300 of a type about one word. This table
is rewritten by `python -m nsm.release`:

<!-- dataset-stats:start -->
| | `en` | `es` | `pl` | `uk` |
|---|---:|---:|---:|---:|
| records (train + valid + probe) | 35,384 + 1,924 + 475 | 35,435 + 1,893 + 444 | 35,430 + 1,931 + 456 | 39,598 + 2,122 + 474 |
| unique stories | 25,245 | 25,242 | 25,244 | 25,258 |
| arithmetic records | 1,925 | 1,925 | 1,925 | 1,925 |
| clock records | 240 | 240 | 240 | 240 |
| calendar records | 114 | 114 | 114 | 114 |
| explanation records | 40 | 40 | 40 | 40 |
| science records | 122 | 122 | 122 | 122 |
| measure records | 107 | 107 | 107 | 107 |
| geography records | 287 | 287 | 287 | 287 |
| history records | 310 | 310 | 310 | 310 |
| grid records | 240 | 240 | 240 | 240 |
| shape records | 60 | 60 | 60 | 60 |
| number records | 420 | 420 | 420 | 420 |
| logic records | 240 | 240 | 240 | 240 |
| relation records | 120 | 120 | 120 | 120 |
| sequence records | 240 | 240 | 240 | 240 |
| mind records | 120 | 120 | 120 | 120 |
| prediction records | 240 | 240 | 240 | 240 |
| steps records | 240 | 240 | 240 | 240 |
| estimate records | 300 | 300 | 300 | 300 |
| people records | 360 | 360 | 360 | 360 |
| game records | 640 | 640 | 640 | 640 |
| program records | 498 | 498 | 498 | 498 |
| word records | 958 | 945 | 989 | 988 |
| definition records | 717 | 722 | 721 | 721 |
| talk records | 4,000 | 4,000 | 4,000 | 4,000 |
| dictionary records (uk only) | — | — | — | 4,364 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 90% | 93% | 92% | 93% |
| characters | 13,870,188 | 14,602,857 | 13,944,056 | 13,475,118 |
| words (tokens) | 2,383,108 | 2,415,734 | 1,953,179 | 1,989,163 |
| distinct word forms | 2,385 | 2,781 | 4,060 | 4,117 |
| distinct characters | 108 | 119 | 124 | 154 |
| UTF-8 size | 13.3 MB | 14.6 MB | 14.2 MB | 21.8 MB |
| same text after `gzip -9` | 2.4 MB | 2.4 MB | 2.5 MB | 3.0 MB |
<!-- dataset-stats:end -->

"Distinct word forms" counts every inflected form separately («яблуко»,
«яблука», «яблуком» are three) and includes the names and every number
written in digits (829 of the English forms, 955 in each of the
others). Per-type counts are in
[`datasets/README.md`](../datasets/README.md).

## Levels

Every record has a level, its `layer` in `records.yaml`: the highest
level of the concept cards it says (see [Concepts, levels and
areas](concepts.md)). A story's or a talk's come from the ids of its
scene — the actions, things, traits, links and questions
(`nsm.concepts.world_ids`) — and a one-pass record's from its operation,
its things and what it asks, or, for a word record that quotes a
sentence, from that sentence's scene; a prime is level 0. A definition carries
its card's level. A Ukrainian dictionary record takes the lowest
layer, from its word's up, at which its text is closed: an example may
say a word of a higher layer than the one defined («їсти» 1, «їжа» 2).
The concepts check keeps a word's layer equal to its card's level. The three files are
in level order, and within a level the definitions come first, so a
model read from the start meets a concept's definition before the
scenes that use it. Shuffle the records to train without this order.
This table is rewritten by `python -m nsm.release`:

<!-- dataset-levels:start -->
| level | `en` | `es` | `pl` | `uk` |
|---|---:|---:|---:|---:|
| 0 | 9 (0%) | 12 (0%) | 9 (0%) | 12 (0%) |
| 1 | 466 (1%) | 469 (1%) | 467 (1%) | 3,930 (9%) |
| 2 | 3,827 (10%) | 3,871 (10%) | 3,838 (10%) | 4,700 (11%) |
| 3 | 13,703 (36%) | 13,753 (36%) | 13,762 (36%) | 13,716 (33%) |
| 4 | 13,306 (35%) | 13,341 (35%) | 13,150 (35%) | 13,264 (31%) |
| 5 | 3,658 (10%) | 3,764 (10%) | 3,773 (10%) | 3,750 (9%) |
| 6 | 2,141 (6%) | 2,119 (6%) | 2,376 (6%) | 2,144 (5%) |
| 7 | 652 (2%) | 422 (1%) | 421 (1%) | 430 (1%) |
| 8 | 21 (0%) | 21 (0%) | 21 (0%) | 248 (1%) |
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
| `counting` | 1,828 (7%) | 1,799 (7%) | 1,797 (7%) | 1,781 (7%) |
| `day` | 1,481 (6%) | 1,573 (6%) | 1,566 (6%) | 1,557 (6%) |
| `needs` | 1,238 (5%) | 1,215 (5%) | 1,222 (5%) | 1,243 (5%) |
| `belief` | 1,114 (4%) | 1,100 (4%) | 1,097 (4%) | 1,093 (4%) |
| `work` | 1,059 (4%) | 1,060 (4%) | 1,028 (4%) | 1,047 (4%) |
| `couple` | 1,032 (4%) | 1,035 (4%) | 1,018 (4%) | 1,013 (4%) |
| `base` | 1,026 (4%) | 1,009 (4%) | 1,010 (4%) | 1,012 (4%) |
| `family` | 973 (4%) | 998 (4%) | 990 (4%) | 987 (4%) |
| `space` | 908 (4%) | 896 (4%) | 903 (4%) | 901 (4%) |
| `exchange` | 900 (4%) | 893 (4%) | 891 (4%) | 889 (4%) |
| `quantifiers` | 895 (4%) | 897 (4%) | 886 (4%) | 885 (4%) |
| `rules` | 869 (3%) | 887 (4%) | 877 (3%) | 886 (4%) |
| `holidays` | 850 (3%) | 618 (2%) | 856 (3%) | 844 (3%) |
| `persistence` | 711 (3%) | 692 (3%) | 698 (3%) | 702 (3%) |
| `time` | 674 (3%) | 683 (3%) | 667 (3%) | 662 (3%) |
| `routines` | 668 (3%) | 655 (3%) | 663 (3%) | 660 (3%) |
| `hearing` | 668 (3%) | 660 (3%) | 655 (3%) | 656 (3%) |
| `places` | 660 (3%) | 682 (3%) | 646 (3%) | 640 (3%) |
| `properties` | 658 (3%) | 660 (3%) | 648 (3%) | 652 (3%) |
| `deal` | 651 (3%) | 653 (3%) | 649 (3%) | 643 (3%) |
| `kinds` | 655 (3%) | 652 (3%) | 646 (3%) | 641 (3%) |
| `scenes` | 642 (3%) | 635 (3%) | 637 (3%) | 634 (3%) |
| `weather` | 620 (2%) | 615 (2%) | 615 (2%) | 623 (2%) |
| `effort` | 608 (2%) | 622 (2%) | 604 (2%) | 613 (2%) |
| `matter` | 542 (2%) | 585 (2%) | 561 (2%) | 595 (2%) |
| `animals` | 450 (2%) | 507 (2%) | 497 (2%) | 488 (2%) |
| `ability` | 455 (2%) | 449 (2%) | 450 (2%) | 450 (2%) |
| `motion` | 428 (2%) | 458 (2%) | 422 (2%) | 423 (2%) |
| `physics` | 405 (2%) | 428 (2%) | 437 (2%) | 431 (2%) |
| `tasks` | 416 (2%) | 410 (2%) | 402 (2%) | 406 (2%) |
| `naming` | 390 (2%) | 411 (2%) | 401 (2%) | 397 (2%) |
| `life` | 345 (1%) | 373 (1%) | 384 (2%) | 381 (2%) |
| `goals` | 216 (1%) | 211 (1%) | 215 (1%) | 212 (1%) |
| `shop` | 208 (1%) | 217 (1%) | 204 (1%) | 207 (1%) |
| `plurality` | 2 (0%) | 4 (0%) | 2 (0%) | 4 (0%) |
| objects named | 79 of 79 | 79 of 79 | 79 of 79 | 79 of 79 |

NSM primes said in `uk`: 63 of 65, counted by exponent, so a count is an upper bound: «мала» is SMALL and also "she had". Never: THERE IS, (IS) MINE. Fewer than 10 times: A SHORT TIME (8).
<!-- coverage:end -->

## Generator capacity

The shipped size is a choice, not a limit. Unique stories as a function
of scenes drawn (all 35 packs, measured 2026-12-08, with the
presentation forms):

| scenes drawn | `en` | `es` | `pl` | `uk` |
|---:|---:|---:|---:|---:|
| 1,000 | 997 | 997 | 997 | 998 |
| 5,000 | 4,921 | 4,937 | 4,935 | 4,931 |
| 20,000 | 19,072 | 19,351 | 19,334 | 19,333 |
| 50,000 | 45,535 | 46,912 | 46,724 | 46,974 |
| 100,000 | 86,363 | 90,052 | 89,571 | 90,380 |
| 200,000 | 161,583 | 170,459 | 169,028 | 171,288 |
| scenes per second (4 languages in parallel) | ~960 | ~960 | ~900 | ~900 |

The curve keeps rising: from 100,000 to 200,000 draws three in four
new scenes or more are still new texts. Variety is uneven across
scenarios — out of 3,000 draws `more_here` gives 2–4 texts,
`high_thing_alone` 2,213–2,442 and `fetch` 1,995–2,569, while
three-person scenarios such as `heard_lie`, `witness` and `rivalry`,
the counting scenarios, `buy_thing`, `birthday` and `name_day` (numbers
or two gifts × names × objects), the space scenarios (relations ×
containers × furniture), the properties scenarios (colours and sizes ×
objects) and the kinds scenarios give 2,750 to 3,000. Of the quantifier
scenarios, `all_in_the_box` and `fruits_in_all` give 2,996 and 3,000,
while `vegetables_in_all` and `toys_in_all` give about 2,650, because
only a few vegetables and toys can be counted. Scenarios with one
child, one grown-up and little else give few: out of 3,000 draws
`wake_child` gives 250–436 texts, `feed_cat` 410–694,
`grandparent_died` 391–704, `puddle_freezes` 374–669, `kettle_boils`
399–730, `put_on_warm` 447–663, `icicle_melts` 670–1,094, `rain_home`
701–1,116, `float_sink` 661–1,063, `glass_breaks` 936–1,418,
`plant_grows` 1,037–1,759, `new_year` 1,738–2,390, the holidays of one
calendar `thanksgiving` 1,705, `reyes` 1,826, `wigilia` 2,046 and
`easter_egg` 2,484, `tidy_rule` 1,091–2,082, `winter_hat`
1,315–1,845 and `cold_walk` 1,339–1,887 (fewest in English, which has
fewer word forms to vary).
A pet given one of six names that suit it gives more: `name_cat`
1,469–2,481 and `name_dog` 1,526–2,487, again fewest in English.
Of the couple's scenes, `jealous_trust` gives 2,977–2,981 texts and
`ask_out` 2,762–2,853, while `family_formed`, a wedding, a pregnancy
and maybe a birth with nothing else drawn, gives 1,348–1,615.
The routines of the `day` pack have one person and one food, so
`evening` gives 599–946 texts, `morning` 933–1,339 and `whole_day`
1,334–2,109. The presentation forms raised all of these: a scene told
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
