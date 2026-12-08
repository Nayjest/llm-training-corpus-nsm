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
calendar, explanation, science, measure, geography, history, grid, game, program and word records and the talks; Ukrainian also gets the dictionary records (`defrule`, `define`, `name`, `newword`), at most 300 of a type about one word. This table
is rewritten by `python -m nsm.release`:

<!-- dataset-stats:start -->
| | `en` | `es` | `pl` | `uk` |
|---|---:|---:|---:|---:|
| records (train + valid + probe) | 32,817 + 1,738 + 511 | 32,795 + 1,754 + 490 | 32,906 + 1,686 + 497 | 37,026 + 1,958 + 461 |
| unique stories | 25,269 | 25,257 | 25,264 | 25,257 |
| arithmetic records | 1,925 | 1,925 | 1,925 | 1,925 |
| clock records | 240 | 240 | 240 | 240 |
| calendar records | 114 | 114 | 114 | 114 |
| explanation records | 40 | 40 | 40 | 40 |
| science records | 122 | 122 | 122 | 122 |
| measure records | 107 | 107 | 107 | 107 |
| geography records | 287 | 287 | 287 | 287 |
| history records | 310 | 310 | 310 | 310 |
| grid records | 240 | 240 | 240 | 240 |
| game records | 400 | 400 | 400 | 400 |
| program records | 498 | 498 | 498 | 498 |
| word records | 938 | 919 | 963 | 962 |
| definition records | 577 | 581 | 580 | 580 |
| talk records | 3,999 | 3,999 | 3,999 | 3,999 |
| dictionary records (uk only) | — | — | — | 4,364 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 88% | 92% | 92% | 92% |
| characters | 11,976,712 | 12,721,842 | 12,011,216 | 11,621,133 |
| words (tokens) | 2,191,110 | 2,226,114 | 1,772,277 | 1,827,409 |
| distinct word forms | 1,563 | 1,766 | 2,773 | 2,830 |
| distinct characters | 88 | 99 | 104 | 125 |
| UTF-8 size | 11.5 MB | 12.8 MB | 12.3 MB | 19.3 MB |
| same text after `gzip -9` | 2.0 MB | 2.1 MB | 2.2 MB | 2.6 MB |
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
| 1 | 413 (1%) | 420 (1%) | 418 (1%) | 3,877 (10%) |
| 2 | 2,974 (8%) | 3,003 (9%) | 3,053 (9%) | 3,913 (10%) |
| 3 | 13,561 (39%) | 13,519 (39%) | 13,450 (38%) | 13,359 (34%) |
| 4 | 12,911 (37%) | 12,945 (37%) | 12,848 (37%) | 12,962 (33%) |
| 5 | 3,276 (9%) | 3,435 (10%) | 3,358 (10%) | 3,376 (9%) |
| 6 | 1,395 (4%) | 1,420 (4%) | 1,663 (5%) | 1,412 (4%) |
| 7 | 509 (1%) | 267 (1%) | 271 (1%) | 283 (1%) |
| 8 | 18 (0%) | 18 (0%) | 18 (0%) | 251 (1%) |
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
| `counting` | 1,998 (8%) | 1,989 (8%) | 1,970 (8%) | 1,964 (8%) |
| `day` | 1,571 (6%) | 1,651 (7%) | 1,627 (6%) | 1,623 (6%) |
| `needs` | 1,373 (5%) | 1,384 (5%) | 1,360 (5%) | 1,374 (5%) |
| `belief` | 1,231 (5%) | 1,218 (5%) | 1,209 (5%) | 1,215 (5%) |
| `base` | 1,149 (5%) | 1,136 (4%) | 1,133 (4%) | 1,130 (4%) |
| `work` | 1,117 (4%) | 1,155 (5%) | 1,111 (4%) | 1,115 (4%) |
| `family` | 1,052 (4%) | 1,087 (4%) | 1,086 (4%) | 1,085 (4%) |
| `space` | 1,000 (4%) | 983 (4%) | 984 (4%) | 993 (4%) |
| `exchange` | 1,001 (4%) | 980 (4%) | 992 (4%) | 979 (4%) |
| `quantifiers` | 987 (4%) | 1,002 (4%) | 978 (4%) | 969 (4%) |
| `rules` | 946 (4%) | 997 (4%) | 958 (4%) | 963 (4%) |
| `holidays` | 917 (4%) | 671 (3%) | 912 (4%) | 917 (4%) |
| `properties` | 770 (3%) | 765 (3%) | 759 (3%) | 753 (3%) |
| `hearing` | 754 (3%) | 736 (3%) | 734 (3%) | 734 (3%) |
| `time` | 747 (3%) | 744 (3%) | 736 (3%) | 729 (3%) |
| `routines` | 735 (3%) | 725 (3%) | 723 (3%) | 721 (3%) |
| `kinds` | 738 (3%) | 718 (3%) | 724 (3%) | 719 (3%) |
| `deal` | 722 (3%) | 715 (3%) | 712 (3%) | 712 (3%) |
| `places` | 697 (3%) | 685 (3%) | 681 (3%) | 688 (3%) |
| `persistence` | 696 (3%) | 682 (3%) | 686 (3%) | 683 (3%) |
| `scenes` | 681 (3%) | 644 (3%) | 678 (3%) | 680 (3%) |
| `weather` | 661 (3%) | 672 (3%) | 668 (3%) | 676 (3%) |
| `matter` | 566 (2%) | 580 (2%) | 595 (2%) | 610 (2%) |
| `animals` | 498 (2%) | 564 (2%) | 556 (2%) | 506 (2%) |
| `ability` | 496 (2%) | 493 (2%) | 487 (2%) | 491 (2%) |
| `motion` | 464 (2%) | 484 (2%) | 467 (2%) | 464 (2%) |
| `physics` | 436 (2%) | 456 (2%) | 455 (2%) | 462 (2%) |
| `naming` | 440 (2%) | 461 (2%) | 449 (2%) | 458 (2%) |
| `life` | 353 (1%) | 406 (2%) | 372 (1%) | 381 (2%) |
| `shop` | 238 (1%) | 245 (1%) | 232 (1%) | 232 (1%) |
| `goals` | 233 (1%) | 225 (1%) | 228 (1%) | 227 (1%) |
| `plurality` | 2 (0%) | 4 (0%) | 2 (0%) | 4 (0%) |
| objects named | 76 of 76 | 76 of 76 | 76 of 76 | 76 of 76 |

NSM primes said in `uk`: 63 of 65, counted by exponent, so a count is an upper bound: «мала» is SMALL and also "she had". Never: THERE IS, (IS) MINE. Fewer than 10 times: THE SAME (6), A SHORT TIME (4).
<!-- coverage:end -->

## Generator capacity

The shipped size is a choice, not a limit. Unique stories as a function
of scenes drawn (all 32 packs, measured 2026-12-08, with the
presentation forms):

| scenes drawn | `en` | `es` | `pl` | `uk` |
|---:|---:|---:|---:|---:|
| 1,000 | 987 | 988 | 987 | 988 |
| 5,000 | 4,891 | 4,916 | 4,912 | 4,925 |
| 20,000 | 18,916 | 19,249 | 19,214 | 19,296 |
| 50,000 | 45,150 | 46,629 | 46,406 | 46,681 |
| 100,000 | 85,613 | 89,453 | 88,865 | 89,690 |
| 200,000 | 160,805 | 169,773 | 167,941 | 170,148 |
| scenes per second (4 languages in parallel) | ~1,080 | ~960 | ~900 | ~890 |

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
