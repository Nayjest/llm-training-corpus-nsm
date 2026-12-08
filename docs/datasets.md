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
| records (train + valid + probe) | 34,516 + 1,788 + 499 | 34,452 + 1,872 + 475 | 34,552 + 1,788 + 489 | 38,673 + 2,028 + 475 |
| unique stories | 25,256 | 25,266 | 25,253 | 25,237 |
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
| game records | 640 | 640 | 640 | 640 |
| program records | 498 | 498 | 498 | 498 |
| word records | 941 | 922 | 966 | 965 |
| definition records | 643 | 648 | 647 | 647 |
| talk records | 4,000 | 4,000 | 4,000 | 4,000 |
| dictionary records (uk only) | — | — | — | 4,364 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 89% | 92% | 92% | 92% |
| characters | 13,357,741 | 14,141,424 | 13,401,440 | 12,962,498 |
| words (tokens) | 2,295,699 | 2,335,447 | 1,867,317 | 1,911,308 |
| distinct word forms | 1,870 | 2,102 | 3,233 | 3,308 |
| distinct characters | 108 | 119 | 124 | 154 |
| UTF-8 size | 12.8 MB | 14.1 MB | 13.7 MB | 20.9 MB |
| same text after `gzip -9` | 2.2 MB | 2.3 MB | 2.4 MB | 2.8 MB |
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
| 1 | 405 (1%) | 425 (1%) | 416 (1%) | 3,882 (9%) |
| 2 | 3,086 (8%) | 3,119 (8%) | 3,131 (9%) | 3,988 (10%) |
| 3 | 14,114 (38%) | 14,053 (38%) | 14,117 (38%) | 14,187 (34%) |
| 4 | 13,188 (36%) | 13,194 (36%) | 13,043 (35%) | 12,966 (31%) |
| 5 | 3,533 (10%) | 3,680 (10%) | 3,628 (10%) | 3,640 (9%) |
| 6 | 1,816 (5%) | 1,895 (5%) | 2,065 (6%) | 1,838 (4%) |
| 7 | 628 (2%) | 397 (1%) | 395 (1%) | 407 (1%) |
| 8 | 24 (0%) | 24 (0%) | 24 (0%) | 256 (1%) |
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
| `counting` | 1,961 (8%) | 1,941 (8%) | 1,928 (8%) | 1,909 (8%) |
| `day` | 1,556 (6%) | 1,611 (6%) | 1,599 (6%) | 1,611 (6%) |
| `needs` | 1,355 (5%) | 1,366 (5%) | 1,357 (5%) | 1,369 (5%) |
| `belief` | 1,199 (5%) | 1,193 (5%) | 1,180 (5%) | 1,166 (5%) |
| `base` | 1,132 (4%) | 1,116 (4%) | 1,110 (4%) | 1,108 (4%) |
| `work` | 1,098 (4%) | 1,134 (4%) | 1,094 (4%) | 1,110 (4%) |
| `family` | 1,046 (4%) | 1,073 (4%) | 1,075 (4%) | 1,066 (4%) |
| `quantifiers` | 976 (4%) | 983 (4%) | 958 (4%) | 954 (4%) |
| `space` | 987 (4%) | 960 (4%) | 962 (4%) | 957 (4%) |
| `exchange` | 978 (4%) | 965 (4%) | 958 (4%) | 955 (4%) |
| `rules` | 928 (4%) | 964 (4%) | 943 (4%) | 957 (4%) |
| `holidays` | 889 (4%) | 663 (3%) | 898 (4%) | 898 (4%) |
| `properties` | 760 (3%) | 756 (3%) | 743 (3%) | 740 (3%) |
| `hearing` | 740 (3%) | 728 (3%) | 725 (3%) | 721 (3%) |
| `kinds` | 721 (3%) | 696 (3%) | 711 (3%) | 704 (3%) |
| `routines` | 715 (3%) | 706 (3%) | 702 (3%) | 703 (3%) |
| `deal` | 708 (3%) | 701 (3%) | 695 (3%) | 691 (3%) |
| `time` | 706 (3%) | 682 (3%) | 695 (3%) | 693 (3%) |
| `places` | 686 (3%) | 670 (3%) | 673 (3%) | 666 (3%) |
| `weather` | 657 (3%) | 705 (3%) | 657 (3%) | 670 (3%) |
| `persistence` | 675 (3%) | 668 (3%) | 666 (3%) | 661 (3%) |
| `scenes` | 676 (3%) | 640 (3%) | 671 (3%) | 661 (3%) |
| `matter` | 553 (2%) | 585 (2%) | 595 (2%) | 623 (2%) |
| `animals` | 487 (2%) | 539 (2%) | 542 (2%) | 529 (2%) |
| `ability` | 488 (2%) | 482 (2%) | 481 (2%) | 484 (2%) |
| `tasks` | 462 (2%) | 482 (2%) | 464 (2%) | 463 (2%) |
| `motion` | 457 (2%) | 477 (2%) | 457 (2%) | 453 (2%) |
| `naming` | 431 (2%) | 444 (2%) | 443 (2%) | 445 (2%) |
| `physics` | 427 (2%) | 446 (2%) | 441 (2%) | 448 (2%) |
| `life` | 340 (1%) | 415 (2%) | 379 (2%) | 368 (1%) |
| `shop` | 232 (1%) | 243 (1%) | 226 (1%) | 225 (1%) |
| `goals` | 228 (1%) | 228 (1%) | 223 (1%) | 225 (1%) |
| `plurality` | 2 (0%) | 4 (0%) | 2 (0%) | 4 (0%) |
| objects named | 76 of 76 | 76 of 76 | 76 of 76 | 76 of 76 |

NSM primes said in `uk`: 63 of 65, counted by exponent, so a count is an upper bound: «мала» is SMALL and also "she had". Never: THERE IS, (IS) MINE. Fewer than 10 times: A SHORT TIME (4).
<!-- coverage:end -->

## Generator capacity

The shipped size is a choice, not a limit. Unique stories as a function
of scenes drawn (all 33 packs, measured 2026-12-08, with the
presentation forms):

| scenes drawn | `en` | `es` | `pl` | `uk` |
|---:|---:|---:|---:|---:|
| 1,000 | 987 | 989 | 988 | 986 |
| 5,000 | 4,891 | 4,920 | 4,919 | 4,908 |
| 20,000 | 18,950 | 19,286 | 19,291 | 19,285 |
| 50,000 | 45,145 | 46,643 | 46,446 | 46,686 |
| 100,000 | 85,613 | 89,605 | 89,019 | 89,697 |
| 200,000 | 160,774 | 169,845 | 168,442 | 170,548 |
| scenes per second (4 languages in parallel) | ~960 | ~960 | ~920 | ~900 |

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
