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
calendar, explanation, science, measure, geography, history, grid, shape, number, logic, relation, sequence, mind, prediction, game, program and word records and the talks; Ukrainian also gets the dictionary records (`defrule`, `define`, `name`, `newword`), at most 300 of a type about one word. This table
is rewritten by `python -m nsm.release`:

<!-- dataset-stats:start -->
| | `en` | `es` | `pl` | `uk` |
|---|---:|---:|---:|---:|
| records (train + valid + probe) | 35,441 + 1,809 + 426 | 35,297 + 1,917 + 464 | 35,373 + 1,874 + 476 | 39,480 + 2,135 + 499 |
| unique stories | 25,238 | 25,254 | 25,256 | 25,284 |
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
| people records | 300 | 300 | 300 | 300 |
| game records | 640 | 640 | 640 | 640 |
| program records | 498 | 498 | 498 | 498 |
| word records | 950 | 931 | 975 | 974 |
| definition records | 685 | 690 | 689 | 689 |
| talk records | 4,000 | 4,000 | 4,000 | 4,000 |
| dictionary records (uk only) | — | — | — | 4,364 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 89% | 93% | 92% | 92% |
| characters | 13,787,945 | 14,584,846 | 13,831,117 | 13,389,480 |
| words (tokens) | 2,373,959 | 2,410,780 | 1,935,145 | 1,977,160 |
| distinct word forms | 2,342 | 2,720 | 3,965 | 4,024 |
| distinct characters | 108 | 119 | 124 | 154 |
| UTF-8 size | 13.3 MB | 14.6 MB | 14.1 MB | 21.6 MB |
| same text after `gzip -9` | 2.3 MB | 2.4 MB | 2.5 MB | 3.0 MB |
<!-- dataset-stats:end -->

"Distinct word forms" counts every inflected form separately («яблуко»,
«яблука», «яблуком» are three) and includes the names and every number
written in digits (800 of the English forms). Per-type counts are in
[`datasets/README.md`](../datasets/README.md).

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
| 0 | 9 (0%) | 12 (0%) | 9 (0%) | 12 (0%) |
| 1 | 477 (1%) | 486 (1%) | 472 (1%) | 3,946 (9%) |
| 2 | 3,482 (9%) | 3,549 (9%) | 3,459 (9%) | 4,388 (10%) |
| 3 | 13,891 (37%) | 14,011 (37%) | 13,869 (37%) | 13,981 (33%) |
| 4 | 13,487 (36%) | 13,397 (36%) | 13,453 (36%) | 13,365 (32%) |
| 5 | 3,656 (10%) | 3,782 (10%) | 3,773 (10%) | 3,738 (9%) |
| 6 | 1,985 (5%) | 2,000 (5%) | 2,244 (6%) | 1,992 (5%) |
| 7 | 671 (2%) | 423 (1%) | 426 (1%) | 438 (1%) |
| 8 | 18 (0%) | 18 (0%) | 18 (0%) | 254 (1%) |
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
| `counting` | 1,893 (8%) | 1,878 (7%) | 1,869 (7%) | 1,868 (7%) |
| `day` | 1,502 (6%) | 1,586 (6%) | 1,577 (6%) | 1,550 (6%) |
| `needs` | 1,249 (5%) | 1,291 (5%) | 1,262 (5%) | 1,266 (5%) |
| `belief` | 1,168 (5%) | 1,160 (5%) | 1,146 (5%) | 1,145 (5%) |
| `work` | 1,091 (4%) | 1,096 (4%) | 1,101 (4%) | 1,108 (4%) |
| `base` | 1,075 (4%) | 1,079 (4%) | 1,060 (4%) | 1,057 (4%) |
| `family` | 1,030 (4%) | 1,060 (4%) | 1,046 (4%) | 1,044 (4%) |
| `exchange` | 938 (4%) | 941 (4%) | 932 (4%) | 924 (4%) |
| `space` | 944 (4%) | 935 (4%) | 924 (4%) | 922 (4%) |
| `quantifiers` | 916 (4%) | 916 (4%) | 912 (4%) | 908 (4%) |
| `rules` | 873 (3%) | 919 (4%) | 880 (3%) | 883 (3%) |
| `holidays` | 904 (4%) | 668 (3%) | 907 (4%) | 912 (4%) |
| `places` | 742 (3%) | 716 (3%) | 734 (3%) | 733 (3%) |
| `properties` | 722 (3%) | 746 (3%) | 710 (3%) | 709 (3%) |
| `time` | 720 (3%) | 716 (3%) | 711 (3%) | 710 (3%) |
| `routines` | 728 (3%) | 688 (3%) | 720 (3%) | 719 (3%) |
| `persistence` | 701 (3%) | 718 (3%) | 691 (3%) | 693 (3%) |
| `deal` | 685 (3%) | 681 (3%) | 675 (3%) | 674 (3%) |
| `hearing` | 685 (3%) | 666 (3%) | 671 (3%) | 664 (3%) |
| `scenes` | 665 (3%) | 644 (3%) | 668 (3%) | 672 (3%) |
| `kinds` | 653 (3%) | 647 (3%) | 632 (3%) | 638 (3%) |
| `effort` | 644 (3%) | 650 (3%) | 630 (2%) | 645 (3%) |
| `weather` | 617 (2%) | 635 (3%) | 618 (2%) | 632 (2%) |
| `matter` | 520 (2%) | 591 (2%) | 551 (2%) | 580 (2%) |
| `animals` | 484 (2%) | 518 (2%) | 505 (2%) | 496 (2%) |
| `ability` | 478 (2%) | 480 (2%) | 471 (2%) | 474 (2%) |
| `naming` | 456 (2%) | 463 (2%) | 470 (2%) | 477 (2%) |
| `motion` | 445 (2%) | 442 (2%) | 448 (2%) | 447 (2%) |
| `tasks` | 434 (2%) | 431 (2%) | 433 (2%) | 431 (2%) |
| `life` | 405 (2%) | 412 (2%) | 426 (2%) | 428 (2%) |
| `physics` | 400 (2%) | 384 (2%) | 411 (2%) | 412 (2%) |
| `shop` | 231 (1%) | 260 (1%) | 227 (1%) | 226 (1%) |
| `goals` | 238 (1%) | 233 (1%) | 236 (1%) | 233 (1%) |
| `plurality` | 2 (0%) | 4 (0%) | 2 (0%) | 4 (0%) |
| objects named | 79 of 79 | 79 of 79 | 79 of 79 | 79 of 79 |

NSM primes said in `uk`: 63 of 65, counted by exponent, so a count is an upper bound: «мала» is SMALL and also "she had". Never: THERE IS, (IS) MINE. Fewer than 10 times: A SHORT TIME (4).
<!-- coverage:end -->

## Generator capacity

The shipped size is a choice, not a limit. Unique stories as a function
of scenes drawn (all 34 packs, measured 2026-12-08, with the
presentation forms):

| scenes drawn | `en` | `es` | `pl` | `uk` |
|---:|---:|---:|---:|---:|
| 1,000 | 991 | 994 | 993 | 994 |
| 5,000 | 4,890 | 4,929 | 4,895 | 4,922 |
| 20,000 | 19,018 | 19,297 | 19,269 | 19,334 |
| 50,000 | 45,282 | 46,699 | 46,527 | 46,734 |
| 100,000 | 85,652 | 89,706 | 88,954 | 89,758 |
| 200,000 | 160,598 | 169,833 | 167,982 | 170,286 |
| scenes per second (4 languages in parallel) | ~960 | ~960 | ~900 | ~900 |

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
`easter_egg` 2,533, `tidy_rule` 1,098–2,109, `winter_hat`
1,278–1,806 and `cold_walk` 1,319–2,123 (fewest in English, which has
fewer word forms to vary).
A pet given one of six names that suit it gives more: `name_cat`
1,471–2,525 and `name_dog` 1,489–2,531, again fewest in English.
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
