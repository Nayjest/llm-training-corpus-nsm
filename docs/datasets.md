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
were; and records are ordered by a hash of where they were drawn, not
of their text, so a record that changes keeps its place and a release
diff shows only the lines that changed.

| File | Content |
|---|---|
| `<lang>/train.txt` | training text: records separated by one blank line |
| `<lang>/valid.txt` | held-out records, same format: a record goes here when `crc32(text) % 20 == 0`, so the split stays stable when the dataset grows |
| `<lang>/probe.txt` | records that show what train never shows: a green book, a red cup, a yellow apple, the facts 3 + 4 = 7, 2 + 6 = 8 and 6 × 7 = 42; the words of three concept cards; a false belief about a key and a moved box with a book; two held-out names (see [Valid and probe](#valid-and-probe)) |
| `<lang>/records.yaml` | every record with `type` (scenario or dictionary type), `split`, `layer`, `word`, `text` |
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
| records (train + valid + probe) | 32,133 + 1,664 + 474 | 32,062 + 1,743 + 442 | 32,162 + 1,677 + 440 | 40,275 + 2,089 + 461 |
| unique stories | 25,232 | 25,225 | 25,215 | 25,245 |
| arithmetic records | 1,925 | 1,925 | 1,925 | 1,925 |
| clock records | 240 | 240 | 240 | 240 |
| calendar records | 114 | 114 | 114 | 114 |
| explanation records | 40 | 40 | 40 | 40 |
| science records | 101 | 101 | 101 | 101 |
| measure records | 107 | 107 | 107 | 107 |
| geography records | 287 | 287 | 287 | 287 |
| history records | 280 | 280 | 280 | 280 |
| program records | 498 | 498 | 498 | 498 |
| word records | 896 | 879 | 921 | 919 |
| definition records | 552 | 552 | 552 | 552 |
| talk records | 3,999 | 3,999 | 3,999 | 3,999 |
| dictionary records (uk only) | — | — | — | 8,518 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 78% | 83% | 83% | 83% |
| characters | 13,089,426 | 13,751,713 | 12,785,839 | 13,369,680 |
| words (tokens) | 2,425,738 | 2,437,941 | 1,933,375 | 2,150,414 |
| distinct word forms | 1,354 | 1,567 | 2,345 | 2,386 |
| distinct characters | 87 | 98 | 102 | 119 |
| UTF-8 size | 12.6 MB | 13.9 MB | 13.1 MB | 22.1 MB |
| same text after `gzip -9` | 2.3 MB | 2.4 MB | 2.4 MB | 3.1 MB |
<!-- dataset-stats:end -->

"Distinct word forms" counts every inflected form separately («яблуко»,
«яблука», «яблуком» are three) and includes the names. Per-type counts
are in [`datasets/README.md`](../datasets/README.md).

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
| `counting` | 2,209 (9%) | 2,119 (8%) | 2,119 (8%) | 2,095 (8%) |
| `day` | 1,188 (5%) | 1,424 (6%) | 1,426 (6%) | 1,392 (6%) |
| `belief` | 1,354 (5%) | 1,287 (5%) | 1,293 (5%) | 1,281 (5%) |
| `needs` | 1,271 (5%) | 1,274 (5%) | 1,225 (5%) | 1,238 (5%) |
| `base` | 1,262 (5%) | 1,207 (5%) | 1,212 (5%) | 1,200 (5%) |
| `quantifiers` | 1,126 (4%) | 1,075 (4%) | 1,091 (4%) | 1,072 (4%) |
| `properties` | 1,112 (4%) | 1,031 (4%) | 1,071 (4%) | 1,063 (4%) |
| `exchange` | 1,098 (4%) | 1,061 (4%) | 1,056 (4%) | 1,056 (4%) |
| `space` | 1,084 (4%) | 1,056 (4%) | 1,039 (4%) | 1,032 (4%) |
| `work` | 985 (4%) | 1,069 (4%) | 977 (4%) | 1,063 (4%) |
| `scenes` | 1,010 (4%) | 956 (4%) | 1,004 (4%) | 1,001 (4%) |
| `rules` | 923 (4%) | 1,021 (4%) | 965 (4%) | 985 (4%) |
| `holidays` | 861 (3%) | 702 (3%) | 936 (4%) | 954 (4%) |
| `family` | 824 (3%) | 814 (3%) | 830 (3%) | 812 (3%) |
| `time` | 834 (3%) | 814 (3%) | 799 (3%) | 797 (3%) |
| `places` | 829 (3%) | 780 (3%) | 800 (3%) | 792 (3%) |
| `persistence` | 814 (3%) | 799 (3%) | 772 (3%) | 767 (3%) |
| `kinds` | 817 (3%) | 768 (3%) | 783 (3%) | 780 (3%) |
| `routines` | 794 (3%) | 764 (3%) | 779 (3%) | 773 (3%) |
| `deal` | 812 (3%) | 766 (3%) | 769 (3%) | 760 (3%) |
| `hearing` | 787 (3%) | 760 (3%) | 763 (3%) | 757 (3%) |
| `weather` | 561 (2%) | 636 (3%) | 545 (2%) | 579 (2%) |
| `ability` | 535 (2%) | 522 (2%) | 510 (2%) | 504 (2%) |
| `motion` | 503 (2%) | 518 (2%) | 530 (2%) | 514 (2%) |
| `matter` | 291 (1%) | 434 (2%) | 366 (1%) | 437 (2%) |
| `physics` | 280 (1%) | 337 (1%) | 364 (1%) | 339 (1%) |
| `animals` | 266 (1%) | 352 (1%) | 336 (1%) | 340 (1%) |
| `life` | 237 (1%) | 356 (1%) | 312 (1%) | 324 (1%) |
| `shop` | 286 (1%) | 260 (1%) | 275 (1%) | 272 (1%) |
| `goals` | 278 (1%) | 261 (1%) | 267 (1%) | 264 (1%) |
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
