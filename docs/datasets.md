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
| `<lang>/probe.txt` | records that show what train never shows: a green ball, a red cup, a yellow apple, the facts 3 + 4 = 7, 2 + 6 = 8 and 6 × 7 = 42; the words of three concept cards; a false belief about a key and a moved box with a book; two held-out names (see [Valid and probe](#valid-and-probe)) |
| `<lang>/records.yaml` | every record with `type` (scenario or dictionary type), `split`, `layer`, `word`, `text` |
| `<lang>/sample.yaml` | one record of each type — small enough to read in the browser |
| `stats.json` | the numbers below, per-type counts and the uniqueness curve |

```python
from pathlib import Path
records = Path("datasets/en/train.txt").read_text(encoding="utf-8").split("\n\n")
```

## Shipped size

Each language gets up to 25,000 unique stories, the arithmetic, clock,
calendar, explanation, science, measure, geography, history, program and word records and the talks; Ukrainian also gets the dictionary records (`defrule`, `define`, `name`, `newword`). This table
is rewritten by `python -m nsm.release`:

<!-- dataset-stats:start -->
| | `en` | `es` | `pl` | `uk` |
|---|---:|---:|---:|---:|
| records (train + valid + probe) | 32,022 + 1,678 + 569 | 32,030 + 1,673 + 511 | 32,049 + 1,691 + 550 | 39,747 + 2,152 + 580 |
| unique stories | 25,266 | 25,228 | 25,259 | 25,273 |
| arithmetic records | 1,925 | 1,925 | 1,925 | 1,925 |
| clock records | 240 | 240 | 240 | 240 |
| calendar records | 114 | 114 | 114 | 114 |
| explanation records | 40 | 40 | 40 | 40 |
| science records | 101 | 101 | 101 | 101 |
| measure records | 107 | 107 | 107 | 107 |
| geography records | 287 | 287 | 287 | 287 |
| history records | 280 | 280 | 280 | 280 |
| program records | 498 | 498 | 498 | 498 |
| word records | 870 | 854 | 898 | 896 |
| definition records | 542 | 542 | 542 | 542 |
| talk records | 3,999 | 3,998 | 3,999 | 3,999 |
| dictionary records (uk only) | — | — | — | 8,177 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 79% | 83% | 83% | 84% |
| characters | 13,096,219 | 13,801,685 | 12,878,154 | 13,386,014 |
| words (tokens) | 2,451,013 | 2,466,711 | 1,963,706 | 2,171,003 |
| distinct word forms | 1,342 | 1,554 | 2,314 | 2,353 |
| distinct characters | 87 | 97 | 102 | 119 |
| UTF-8 size | 12.6 MB | 13.9 MB | 13.3 MB | 22.1 MB |
| same text after `gzip -9` | 2.3 MB | 2.4 MB | 2.5 MB | 3.1 MB |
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
| `counting` | 2,213 (9%) | 2,132 (8%) | 2,149 (9%) | 2,120 (8%) |
| `day` | 1,262 (5%) | 1,505 (6%) | 1,464 (6%) | 1,466 (6%) |
| `belief` | 1,353 (5%) | 1,294 (5%) | 1,308 (5%) | 1,296 (5%) |
| `needs` | 1,283 (5%) | 1,294 (5%) | 1,294 (5%) | 1,253 (5%) |
| `base` | 1,276 (5%) | 1,223 (5%) | 1,217 (5%) | 1,208 (5%) |
| `quantifiers` | 1,127 (4%) | 1,084 (4%) | 1,094 (4%) | 1,084 (4%) |
| `exchange` | 1,111 (4%) | 1,057 (4%) | 1,067 (4%) | 1,063 (4%) |
| `properties` | 1,110 (4%) | 1,039 (4%) | 1,077 (4%) | 1,059 (4%) |
| `space` | 1,083 (4%) | 1,067 (4%) | 1,056 (4%) | 1,044 (4%) |
| `scenes` | 1,023 (4%) | 981 (4%) | 1,023 (4%) | 1,009 (4%) |
| `rules` | 930 (4%) | 1,005 (4%) | 967 (4%) | 990 (4%) |
| `holidays` | 871 (3%) | 702 (3%) | 938 (4%) | 944 (4%) |
| `family` | 822 (3%) | 815 (3%) | 831 (3%) | 824 (3%) |
| `work` | 794 (3%) | 850 (3%) | 776 (3%) | 848 (3%) |
| `time` | 833 (3%) | 810 (3%) | 803 (3%) | 798 (3%) |
| `places` | 827 (3%) | 780 (3%) | 803 (3%) | 798 (3%) |
| `kinds` | 820 (3%) | 775 (3%) | 793 (3%) | 788 (3%) |
| `persistence` | 809 (3%) | 814 (3%) | 776 (3%) | 766 (3%) |
| `routines` | 808 (3%) | 777 (3%) | 790 (3%) | 778 (3%) |
| `deal` | 811 (3%) | 772 (3%) | 771 (3%) | 763 (3%) |
| `hearing` | 797 (3%) | 767 (3%) | 766 (3%) | 759 (3%) |
| `weather` | 569 (2%) | 624 (2%) | 557 (2%) | 588 (2%) |
| `motion` | 524 (2%) | 522 (2%) | 524 (2%) | 517 (2%) |
| `ability` | 527 (2%) | 525 (2%) | 504 (2%) | 497 (2%) |
| `matter` | 306 (1%) | 433 (2%) | 363 (1%) | 436 (2%) |
| `animals` | 294 (1%) | 361 (1%) | 360 (1%) | 366 (1%) |
| `physics` | 286 (1%) | 357 (1%) | 346 (1%) | 358 (1%) |
| `life` | 232 (1%) | 335 (1%) | 297 (1%) | 317 (1%) |
| `shop` | 285 (1%) | 261 (1%) | 276 (1%) | 271 (1%) |
| `goals` | 279 (1%) | 265 (1%) | 268 (1%) | 263 (1%) |
| `plurality` | 1 (0%) | 2 (0%) | 1 (0%) | 2 (0%) |
| objects named | 55 of 59 | 55 of 59 | 55 of 59 | 55 of 59 |

Objects never named: count, draw, read, write.

NSM primes said in `uk`: 63 of 65, counted by exponent, so a count is an upper bound: «мала» is SMALL and also "she had". Never: THERE IS, (IS) MINE. Fewer than 10 times: THE SAME (6), LITTLE (9), A SHORT TIME (4), MAYBE (8).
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

- **Combinations** (`PROBE`): a green ball, a red cup, a yellow apple,
  and the arithmetic facts 3 + 4 = 7, 2 + 6 = 8 and 6 × 7 = 42 in any of
  their forms (4 + 3, 7 − 4, «три груші й чотири груші», 42 ÷ 6). Train
  still shows green things and balls, red things and cups, 3, 4 and 7 in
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
