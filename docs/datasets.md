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
| records (train + valid + probe) | 32,193 + 1,664 + 463 | 32,095 + 1,719 + 481 | 32,182 + 1,676 + 497 | 36,211 + 1,925 + 460 |
| unique stories | 25,248 | 25,240 | 25,258 | 25,230 |
| arithmetic records | 1,925 | 1,925 | 1,925 | 1,925 |
| clock records | 240 | 240 | 240 | 240 |
| calendar records | 114 | 114 | 114 | 114 |
| explanation records | 40 | 40 | 40 | 40 |
| science records | 101 | 101 | 101 | 101 |
| measure records | 107 | 107 | 107 | 107 |
| geography records | 287 | 287 | 287 | 287 |
| history records | 310 | 310 | 310 | 310 |
| program records | 498 | 498 | 498 | 498 |
| word records | 898 | 881 | 923 | 923 |
| definition records | 552 | 552 | 552 | 552 |
| talk records | 4,000 | 4,000 | 4,000 | 4,000 |
| dictionary records (uk only) | — | — | — | 4,269 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 89% | 93% | 92% | 92% |
| characters | 11,501,330 | 12,199,501 | 11,480,762 | 11,127,863 |
| words (tokens) | 2,106,062 | 2,132,161 | 1,688,893 | 1,747,981 |
| distinct word forms | 1,434 | 1,609 | 2,551 | 2,595 |
| distinct characters | 87 | 98 | 102 | 119 |
| UTF-8 size | 11.1 MB | 12.3 MB | 11.8 MB | 18.5 MB |
| same text after `gzip -9` | 1.9 MB | 2.0 MB | 2.0 MB | 2.4 MB |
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
| 0 | 7 (0%) | 9 (0%) | 8 (0%) | 9 (0%) |
| 1 | 399 (1%) | 407 (1%) | 405 (1%) | 3,760 (10%) |
| 2 | 2,621 (8%) | 2,669 (8%) | 2,655 (8%) | 3,541 (9%) |
| 3 | 13,454 (39%) | 13,500 (39%) | 13,370 (39%) | 13,339 (35%) |
| 4 | 12,766 (37%) | 12,735 (37%) | 12,701 (37%) | 12,729 (33%) |
| 5 | 3,097 (9%) | 3,227 (9%) | 3,249 (9%) | 3,252 (8%) |
| 6 | 1,440 (4%) | 1,457 (4%) | 1,675 (5%) | 1,440 (4%) |
| 7 | 513 (1%) | 268 (1%) | 269 (1%) | 281 (1%) |
| 8 | 23 (0%) | 23 (0%) | 23 (0%) | 245 (1%) |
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
| `counting` | 2,063 (8%) | 2,025 (8%) | 2,014 (8%) | 2,017 (8%) |
| `day` | 1,587 (6%) | 1,692 (7%) | 1,689 (7%) | 1,681 (7%) |
| `needs` | 1,354 (5%) | 1,366 (5%) | 1,366 (5%) | 1,367 (5%) |
| `belief` | 1,245 (5%) | 1,232 (5%) | 1,231 (5%) | 1,229 (5%) |
| `base` | 1,169 (5%) | 1,158 (5%) | 1,155 (5%) | 1,152 (5%) |
| `work` | 1,149 (5%) | 1,175 (5%) | 1,133 (4%) | 1,165 (5%) |
| `quantifiers` | 1,061 (4%) | 1,050 (4%) | 1,027 (4%) | 1,030 (4%) |
| `exchange` | 1,019 (4%) | 1,000 (4%) | 991 (4%) | 993 (4%) |
| `space` | 1,018 (4%) | 999 (4%) | 985 (4%) | 982 (4%) |
| `rules` | 974 (4%) | 974 (4%) | 963 (4%) | 975 (4%) |
| `holidays` | 953 (4%) | 710 (3%) | 945 (4%) | 946 (4%) |
| `family` | 851 (3%) | 887 (4%) | 881 (3%) | 884 (4%) |
| `time` | 784 (3%) | 764 (3%) | 767 (3%) | 765 (3%) |
| `persistence` | 765 (3%) | 779 (3%) | 744 (3%) | 745 (3%) |
| `places` | 772 (3%) | 742 (3%) | 753 (3%) | 755 (3%) |
| `properties` | 782 (3%) | 688 (3%) | 768 (3%) | 770 (3%) |
| `routines` | 745 (3%) | 758 (3%) | 734 (3%) | 728 (3%) |
| `hearing` | 745 (3%) | 738 (3%) | 735 (3%) | 737 (3%) |
| `deal` | 740 (3%) | 735 (3%) | 737 (3%) | 731 (3%) |
| `kinds` | 751 (3%) | 716 (3%) | 728 (3%) | 728 (3%) |
| `scenes` | 699 (3%) | 735 (3%) | 729 (3%) | 718 (3%) |
| `weather` | 689 (3%) | 728 (3%) | 681 (3%) | 686 (3%) |
| `matter` | 539 (2%) | 593 (2%) | 597 (2%) | 612 (2%) |
| `animals` | 512 (2%) | 592 (2%) | 562 (2%) | 516 (2%) |
| `ability` | 514 (2%) | 508 (2%) | 508 (2%) | 505 (2%) |
| `motion` | 502 (2%) | 508 (2%) | 500 (2%) | 505 (2%) |
| `life` | 375 (1%) | 456 (2%) | 423 (2%) | 418 (2%) |
| `physics` | 393 (2%) | 439 (2%) | 427 (2%) | 406 (2%) |
| `goals` | 254 (1%) | 255 (1%) | 248 (1%) | 247 (1%) |
| `shop` | 243 (1%) | 236 (1%) | 236 (1%) | 235 (1%) |
| `plurality` | 1 (0%) | 2 (0%) | 1 (0%) | 2 (0%) |
| objects named | 57 of 63 | 57 of 63 | 57 of 63 | 57 of 63 |

Objects never named: cook_food, count, draw, drive, read, write.

NSM primes said in `uk`: 63 of 65, counted by exponent, so a count is an upper bound: «мала» is SMALL and also "she had". Never: THERE IS, (IS) MINE. Fewer than 10 times: THE SAME (6), LITTLE (9), A SHORT TIME (4).
<!-- coverage:end -->

## Generator capacity

The shipped size is a choice, not a limit. Unique stories as a function
of scenes drawn (all 31 packs, measured 2026-12-07):

| scenes drawn | `en` | `es` | `pl` | `uk` |
|---:|---:|---:|---:|---:|
| 1,000 | 982 | 992 | 987 | 989 |
| 5,000 | 4,739 | 4,833 | 4,809 | 4,854 |
| 20,000 | 17,548 | 18,296 | 18,293 | 18,537 |
| 50,000 | 40,572 | 42,762 | 42,920 | 43,794 |
| 100,000 | 76,103 | 80,346 | 80,723 | 82,426 |
| 200,000 | 142,755 | 150,031 | 151,582 | 154,375 |
| scenes per second (4 languages in parallel) | ~1,000 | ~990 | ~940 | ~930 |

The curve keeps rising: from 100,000 to 200,000 draws about seven in
ten new scenes are still new texts. Variety is uneven across scenarios — out of
3,000 draws `more_here` gives 1–2 texts, `high_thing_alone`
1,057–1,170 and `fetch` 1,158–1,854, while three-person
scenarios such as `heard_lie`, `witness` and `rivalry`, the counting
scenarios, `buy_thing`, `birthday` and `name_day` (numbers or two gifts × names × objects), the space scenarios (relations
× containers × furniture), the properties scenarios (colours and
sizes × objects) and the kinds scenarios give 2,200 to 3,000. Of the
quantifier scenarios, `all_in_the_box` and `fruits_in_all` give about
2,960–2,990, while `vegetables_in_all` and `toys_in_all` give 2,050–2,170,
because only a few vegetables and toys can be counted. Scenarios with one child, one grown-up and little else give few: out
of 3,000 draws `feed_cat` gives 70–260 texts, `grandparent_died`
100–190, `puddle_freezes` and `kettle_boils` 100–190, `icicle_melts` 190–370,
`rain_home` 190–380, `glass_breaks` 290–540, `float_sink` 350–1,040,
`plant_grows` 440–1,040, `new_year` 357–1,108, and the holidays of one
calendar `thanksgiving` 311, `reyes` 655, `wigilia` 864 and `easter_egg` 1,297,
`tidy_rule` 290–1,070 and `winter_hat` 500–1,020 (fewest in English, which has fewer word
forms to vary). The routines of
the `day` pack have one person and one food, so out of 1,000 draws
`morning` gives about 300–450 texts and `whole_day` 140–300. The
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
