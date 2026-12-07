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
| `<lang>/probe.txt` | records with a combination train never shows: a green ball, a red cup, a yellow apple, the facts 3 + 4 = 7 and 2 + 6 = 8 |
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
| records (train + valid + probe) | 31,365 + 1,589 + 250 | 31,298 + 1,675 + 225 | 31,266 + 1,703 + 241 | 39,404 + 2,044 + 241 |
| unique stories | 25,000 | 25,000 | 25,000 | 25,000 |
| arithmetic records | 1,925 | 1,925 | 1,925 | 1,925 |
| clock records | 240 | 240 | 240 | 240 |
| calendar records | 114 | 114 | 114 | 114 |
| explanation records | 40 | 40 | 40 | 40 |
| science records | 101 | 101 | 101 | 101 |
| measure records | 107 | 107 | 107 | 107 |
| geography records | 287 | 287 | 287 | 287 |
| history records | 280 | 280 | 280 | 280 |
| program records | 498 | 498 | 498 | 498 |
| word records | 613 | 607 | 619 | 632 |
| talk records | 3,999 | 3,999 | 3,999 | 3,999 |
| dictionary records (uk only) | — | — | — | 8,466 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 78% | 84% | 84% | 85% |
| characters | 12,726,357 | 13,333,106 | 12,489,146 | 12,941,209 |
| words (tokens) | 2,371,040 | 2,360,619 | 1,887,504 | 2,104,031 |
| distinct word forms | 1,182 | 1,251 | 1,779 | 1,843 |
| distinct characters | 84 | 94 | 97 | 112 |
| UTF-8 size | 12.2 MB | 13.5 MB | 12.8 MB | 21.3 MB |
| same text after `gzip -9` | 2.2 MB | 2.3 MB | 2.4 MB | 3.0 MB |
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
| `counting` | 2,236 (9%) | 2,147 (9%) | 2,133 (9%) | 2,093 (8%) |
| `belief` | 1,361 (5%) | 1,300 (5%) | 1,297 (5%) | 1,271 (5%) |
| `day` | 1,137 (5%) | 1,305 (5%) | 1,364 (5%) | 1,338 (5%) |
| `base` | 1,289 (5%) | 1,226 (5%) | 1,216 (5%) | 1,199 (5%) |
| `quantifiers` | 1,151 (5%) | 1,081 (4%) | 1,111 (4%) | 1,086 (4%) |
| `needs` | 1,041 (4%) | 1,085 (4%) | 1,084 (4%) | 1,081 (4%) |
| `space` | 1,102 (4%) | 1,070 (4%) | 1,058 (4%) | 1,041 (4%) |
| `exchange` | 1,089 (4%) | 1,034 (4%) | 1,030 (4%) | 1,017 (4%) |
| `scenes` | 1,063 (4%) | 1,025 (4%) | 1,037 (4%) | 1,020 (4%) |
| `properties` | 1,048 (4%) | 1,037 (4%) | 994 (4%) | 973 (4%) |
| `rules` | 914 (4%) | 1,000 (4%) | 962 (4%) | 989 (4%) |
| `holidays` | 854 (3%) | 686 (3%) | 948 (4%) | 947 (4%) |
| `family` | 827 (3%) | 832 (3%) | 842 (3%) | 822 (3%) |
| `persistence` | 866 (3%) | 817 (3%) | 822 (3%) | 809 (3%) |
| `work` | 790 (3%) | 843 (3%) | 809 (3%) | 857 (3%) |
| `routines` | 846 (3%) | 845 (3%) | 810 (3%) | 795 (3%) |
| `time` | 860 (3%) | 798 (3%) | 817 (3%) | 803 (3%) |
| `deal` | 825 (3%) | 786 (3%) | 784 (3%) | 760 (3%) |
| `hearing` | 822 (3%) | 783 (3%) | 779 (3%) | 765 (3%) |
| `kinds` | 811 (3%) | 778 (3%) | 773 (3%) | 758 (3%) |
| `places` | 787 (3%) | 744 (3%) | 747 (3%) | 736 (3%) |
| `weather` | 586 (2%) | 687 (3%) | 622 (2%) | 661 (3%) |
| `motion` | 536 (2%) | 509 (2%) | 544 (2%) | 532 (2%) |
| `ability` | 543 (2%) | 517 (2%) | 501 (2%) | 494 (2%) |
| `physics` | 306 (1%) | 431 (2%) | 397 (2%) | 406 (2%) |
| `matter` | 292 (1%) | 421 (2%) | 356 (1%) | 431 (2%) |
| `animals` | 259 (1%) | 378 (2%) | 314 (1%) | 469 (2%) |
| `life` | 232 (1%) | 335 (1%) | 346 (1%) | 352 (1%) |
| `shop` | 264 (1%) | 251 (1%) | 256 (1%) | 252 (1%) |
| `goals` | 262 (1%) | 247 (1%) | 246 (1%) | 241 (1%) |
| `plurality` | 1 (0%) | 2 (0%) | 1 (0%) | 2 (0%) |
| objects named | 55 of 59 | 55 of 59 | 55 of 59 | 55 of 59 |

Objects never named: count, draw, read, write.

NSM primes said in `uk`: 54 of 65, counted by exponent, so a count is an upper bound: «мала» is SMALL and also "she had". Never: KIND, THE SAME, SOME, THERE IS, (IS) MINE, A SHORT TIME, FOR SOME TIME, MOMENT, ABOVE, SIDE, MAYBE. Fewer than 10 times: PART (3), MUCH (4), LITTLE (7), MOVE (3), TOUCH (2).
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

`valid` is a held-out sample of the same distribution, not an
out-of-distribution test: a valid story differs from its nearest train
story by names, objects or a branch, never by a scenario.

`probe` is the out-of-distribution test. A record goes there, and never
to train or valid, when it shows one of the held-out combinations
(`PROBE` in `nsm/release.py`): a green ball, a red cup, a yellow apple,
or the arithmetic facts 3 + 4 = 7, 2 + 6 = 8 and 6 × 7 = 42 in any of
their forms (4 + 3, 7 − 4, «три груші й чотири груші», 42 ÷ 6). Train
still shows green things and balls, red things and cups, 3, 4 and 7 in
other sums, and the rest of the times table. A
model that composes what it has seen answers the probe; one that
memorizes pairs does not. The stories do count, so a fact like 7 − 3 can
still turn up in train inside a story («мала сім, дала три»); the probe
then asks whether it carries over to the bare numbers.
