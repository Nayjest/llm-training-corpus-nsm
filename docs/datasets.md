# Datasets

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · **Datasets** · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

What `python -m nsm.release` writes, how big it is, what it covers, and
how far the generator can go.

## Files

Generated datasets are committed in [`datasets/`](../datasets/), one folder
per language, as plain UTF-8 text with LF line ends. They are built by
`python -m nsm.release`: deterministic (fixed seed — the same code gives
the same bytes) and deduplicated (every record text is unique). Chunks of
draws, the talks, the stories told of people with held-out names, the defrule
draws and the dictionary passes each have a seed of their own, so they run in parallel, one process per core, and are merged
in seed order: the bytes do not depend on how many cores there are.
Each scene, talk and dictionary record has draws of its own, seeded
from the chunk and its place: a draw's scenario is the one whose hash
with the draw is the highest, and its scene and its telling are seeded
by the scenario and the draw's number. A talk picks the scene it tells
of the same way. A change to one scenario, or one scenario more, changes
that scenario's records and the few talks that pick it, and leaves the
others as they were. Records come in level order (see [Levels](#levels)), and within a
level by a hash of where they were drawn, not of their text, so a record
that changes keeps its place and a release diff shows only the lines
that changed.

| File | Content |
|---|---|
| `<lang>/train.txt` | training text: records separated by one blank line |
| `<lang>/valid.txt` | held-out records, same format: a record goes here when `crc32(text) % 20 == 0`, the text told with names.yaml's names, so the split stays stable when the dataset grows or its people are named anew; a card's definitions never do, so train has the meaning of every word it says |
| `<lang>/probe.txt` | records that show what train never shows: a green book, a red cup, a yellow apple, the facts 3 + 4 = 7, 2 + 6 = 8 and 6 × 7 = 42; the words of three concept cards; a false belief about a key and a moved box with a book; two held-out names (see [Valid and probe](#valid-and-probe)) |
| `<lang>/records.yaml` | every record with `type` (the scenario, the record kind such as `arithmetic` or `talk`, or the dictionary type), `split`, `layer` (its level), `word`, `text` |
| `<lang>/sample.yaml` | one record of each type — small enough to read in the browser |
| `stats.json` | the numbers below, per-type counts and the uniqueness curve; the version and the sha256 of every file of the language folders |
| `CHANGELOG.md` | what each version changed, the newest first; the one file written by hand (see [Versions](#versions)) |

```python
from pathlib import Path
records = Path("datasets/en/train.txt").read_text(encoding="utf-8").split("\n\n")
```

## Versions

The datasets have a version of their own, apart from the code's: a
refactor leaves them as they are, and a model trained on them needs to
name the bytes it read. The version is the newest heading of
[`datasets/CHANGELOG.md`](../datasets/CHANGELOG.md). `python -m
nsm.release` writes it into `stats.json` and `datasets/README.md`, with
the sha256 of every file of the language folders (`sha256` in
`stats.json`). A pull request that changes `datasets/` adds a version to
the changelog first, then runs the release:

| Step | When |
|---|---|
| major | the format changes: the files, how a record is laid out, the splits |
| minor | a record changes: any file of a language's folder |
| patch | only the metadata changes: `stats.json`, `README.md` |

CI runs `python -m nsm.version --since <base>` on every pull request. It
fails when `datasets/` changed and the version did not take the step the
change needs, and when the changelog names a version the release has not
written yet; a major step is by review, since no check can tell a format
change. When `main` gets a new version, the workflow `tag.yml` tags that
commit `datasets-v<version>`.

## Shipped size

Each language gets up to 25,000 unique stories, plus the stories told
of people with held-out names (about 390); the arithmetic, clock, calendar,
explanation, science, measure, geography, history, grid, shape, number,
logic, relation, sequence, mind, prediction, steps, estimate, people,
figure, game, program, word and definition records; and the talks; Ukrainian also gets the dictionary records (`defrule`, `define`, `name`, `newword`), at most 300 of a type about one word. This table
is rewritten by `python -m nsm.release`:

<!-- dataset-stats:start -->
| | `de` | `en` | `es` | `fr` | `pl` | `uk` |
|---|---:|---:|---:|---:|---:|---:|
| records (train + valid + probe) | 64,984 + 3,274 + 911 | 64,809 + 3,244 + 1,013 | 65,240 + 3,282 + 1,127 | 64,721 + 3,243 + 1,146 | 65,591 + 3,329 + 953 | 69,687 + 3,551 + 883 |
| unique stories | 25,362 | 25,362 | 25,361 | 25,362 | 25,362 | 25,362 |
| arithmetic records | 8,346 | 8,346 | 8,346 | 8,346 | 8,346 | 8,346 |
| clock records | 1,164 | 1,164 | 1,164 | 1,164 | 1,164 | 1,164 |
| calendar records | 158 | 158 | 158 | 158 | 158 | 158 |
| explanation records | 40 | 40 | 40 | 40 | 40 | 40 |
| science records | 122 | 122 | 122 | 122 | 122 | 122 |
| measure records | 107 | 107 | 107 | 107 | 107 | 107 |
| geography records | 606 | 606 | 606 | 606 | 606 | 606 |
| history records | 310 | 310 | 310 | 310 | 310 | 310 |
| grid records | 240 | 240 | 240 | 240 | 240 | 240 |
| shape records | 60 | 60 | 60 | 60 | 60 | 60 |
| number records | 420 | 420 | 420 | 420 | 420 | 420 |
| logic records | 240 | 240 | 240 | 240 | 240 | 240 |
| relation records | 240 | 240 | 240 | 240 | 240 | 240 |
| sequence records | 240 | 240 | 240 | 240 | 240 | 240 |
| mind records | 120 | 120 | 120 | 120 | 120 | 120 |
| episode records | 144 | 144 | 144 | 144 | 144 | 144 |
| prediction records | 240 | 240 | 240 | 240 | 240 | 240 |
| steps records | 240 | 240 | 240 | 240 | 240 | 240 |
| estimate records | 300 | 300 | 300 | 300 | 300 | 300 |
| people records | 420 | 420 | 420 | 420 | 420 | 420 |
| proper-name records | 512 | 384 | 384 | 384 | 512 | 512 |
| figure records | 192 | 192 | 192 | 192 | 192 | 192 |
| game records | 640 | 640 | 640 | 640 | 640 | 640 |
| program records | 498 | 498 | 498 | 498 | 498 | 498 |
| word records | 1,172 | 1,186 | 1,191 | 1,153 | 1,228 | 1,229 |
| spelling records | 2,166 | 1,684 | 2,269 | 2,261 | 2,331 | 1,728 |
| symbolic records | 3,965 | 3,967 | 3,969 | 3,969 | 3,968 | 3,963 |
| application records | 625 | 625 | 625 | 625 | 625 | 625 |
| definition records | 3,039 | 3,027 | 3,035 | 3,035 | 3,033 | 3,034 |
| talk records | 3,999 | 3,999 | 3,999 | 3,999 | 3,999 | 3,999 |
| translation records | 4,337 | 4,334 | 4,310 | 4,326 | 4,312 | 4,325 |
| pretend records | — | 506 | 506 | — | 506 | 506 |
| dictionary records (uk only) | — | — | — | — | — | 4,840 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 98% | 98% | 98% | 97% | 98% | 99% |
| characters | 21,015,578 | 20,048,830 | 21,235,441 | 22,275,848 | 20,282,068 | 19,491,714 |
| words (tokens) | 3,296,789 | 3,508,247 | 3,540,896 | 3,688,845 | 2,939,877 | 2,909,160 |
| distinct word forms | 22,982 | 30,162 | 22,794 | 22,195 | 42,987 | 37,438 |
| distinct characters | 233 | 228 | 230 | 231 | 233 | 230 |
| UTF-8 size | 20.5 MB | 19.4 MB | 21.2 MB | 21.9 MB | 20.7 MB | 31.2 MB |
| same text after `gzip -9` | 4.9 MB | 4.6 MB | 4.8 MB | 4.9 MB | 5.0 MB | 5.9 MB |
<!-- dataset-stats:end -->

"Distinct word forms" counts every inflected form separately («яблуко»,
«яблука», «яблуком» are three) and includes the names and every number
written in digits (829 of the English forms, 955 in each of the
others). Per-type counts are in
[`datasets/README.md`](../datasets/README.md).

## Levels

Every record has a level, its `layer` in `records.yaml`: the highest
level of the concept cards it says (see [Concepts, levels and
areas](concepts.md)). A level is size, not difficulty: it says how much a
card stands on above the primes, so `reputation` is level 1 and the
apple level 4. Level 0.5 holds the basic frames of thought (to have,
again, a part, whether), so a record that says only those has `layer`
0.5. A story's or a talk's level comes from the ids of its
scene — the actions, things, traits, links and questions
(`nsm.concepts.world_ids`), and the frame of a story told with its
question first; a talk's, from what it tells and «answered» where its
layout says it, not from the scene its feeling comes from — and a one-pass record's from its operation, its
things, the words its grammar adds and what it asks, or, for a word
record that quotes a sentence, from that sentence's scene; a prime is
level 0. `nsm.test_levels` renders every English one-pass record and
fails where one says a card's word above its level. A definition carries
its card's level. A Ukrainian dictionary record takes the lowest
layer, from its word's up, at which its text is closed: an example may
say a word of a higher layer than the one defined («їсти» 1, «їжа» 2).
The concepts check keeps a word's layer equal to its card's level. The three files are
in level order, and within a level the definitions come first, the
cards a definition names before it, so a model read from the start
meets a concept's definition before the scenes that use it. Shuffle the records to train without this order.
This table is rewritten by `python -m nsm.release`:

<!-- dataset-levels:start -->
| level | `de` | `en` | `es` | `fr` | `pl` | `uk` |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 69 (0%) | 69 (0%) | 69 (0%) | 69 (0%) | 69 (0%) | 69 (0%) |
| 0.5 | 326 (0%) | 326 (0%) | 326 (0%) | 326 (0%) | 326 (0%) | 326 (0%) |
| 1 | 1,161 (2%) | 1,141 (2%) | 1,159 (2%) | 1,158 (2%) | 1,153 (2%) | 1,558 (2%) |
| 2 | 8,990 (13%) | 8,842 (13%) | 8,857 (13%) | 8,817 (13%) | 8,948 (13%) | 10,267 (14%) |
| 3 | 17,719 (26%) | 17,813 (26%) | 17,625 (25%) | 17,669 (26%) | 17,594 (25%) | 18,757 (25%) |
| 4 | 20,914 (30%) | 20,854 (30%) | 21,113 (30%) | 20,980 (30%) | 20,947 (30%) | 22,860 (31%) |
| 5 | 7,819 (11%) | 7,860 (11%) | 7,906 (11%) | 7,757 (11%) | 7,895 (11%) | 7,927 (11%) |
| 6 | 6,910 (10%) | 6,725 (10%) | 7,181 (10%) | 6,873 (10%) | 7,312 (10%) | 6,954 (9%) |
| 7 | 5,261 (8%) | 5,436 (8%) | 5,413 (8%) | 5,461 (8%) | 5,629 (8%) | 5,403 (7%) |
<!-- dataset-levels:end -->

## Coverage

Size says how much text there is, not what it is about. The release
also counts how the stories split over the packs (the concept
families), how many of the world's objects the text names, and, in
Ukrainian, which NSM primes it says (`nsm/coverage.py`). A prime that is
never said is a concept the corpus does not teach yet. This table is
rewritten by `python -m nsm.release`:

<!-- coverage:start -->
| stories per pack | `de` | `en` | `es` | `fr` | `pl` | `uk` |
|---|---:|---:|---:|---:|---:|---:|
| `counting` | 1,521 (6%) | 1,513 (6%) | 1,533 (6%) | 1,528 (6%) | 1,525 (6%) | 1,522 (6%) |
| `day` | 1,473 (6%) | 1,451 (6%) | 1,471 (6%) | 1,444 (6%) | 1,467 (6%) | 1,479 (6%) |
| `needs` | 1,091 (4%) | 1,084 (4%) | 1,098 (4%) | 1,081 (4%) | 1,092 (4%) | 1,085 (4%) |
| `couple` | 969 (4%) | 963 (4%) | 973 (4%) | 963 (4%) | 951 (4%) | 963 (4%) |
| `base` | 931 (4%) | 939 (4%) | 945 (4%) | 942 (4%) | 933 (4%) | 932 (4%) |
| `belief` | 939 (4%) | 934 (4%) | 943 (4%) | 941 (4%) | 937 (4%) | 925 (4%) |
| `family` | 902 (4%) | 898 (4%) | 911 (4%) | 893 (4%) | 914 (4%) | 923 (4%) |
| `work` | 904 (4%) | 905 (4%) | 910 (4%) | 903 (4%) | 902 (4%) | 895 (4%) |
| `choice` | 813 (3%) | 817 (3%) | 812 (3%) | 794 (3%) | 801 (3%) | 818 (3%) |
| `rules` | 779 (3%) | 781 (3%) | 786 (3%) | 785 (3%) | 782 (3%) | 780 (3%) |
| `space` | 745 (3%) | 748 (3%) | 757 (3%) | 751 (3%) | 749 (3%) | 739 (3%) |
| `quantifiers` | 741 (3%) | 735 (3%) | 747 (3%) | 737 (3%) | 737 (3%) | 739 (3%) |
| `exchange` | 732 (3%) | 732 (3%) | 734 (3%) | 735 (3%) | 728 (3%) | 728 (3%) |
| `social` | 728 (3%) | 727 (3%) | 733 (3%) | 719 (3%) | 724 (3%) | 727 (3%) |
| `ethics` | 709 (3%) | 700 (3%) | 703 (3%) | 698 (3%) | 700 (3%) | 704 (3%) |
| `holidays` | 690 (3%) | 743 (3%) | 512 (2%) | 729 (3%) | 716 (3%) | 702 (3%) |
| `persistence` | 605 (2%) | 600 (2%) | 606 (2%) | 603 (2%) | 602 (2%) | 593 (2%) |
| `places` | 591 (2%) | 592 (2%) | 592 (2%) | 594 (2%) | 590 (2%) | 592 (2%) |
| `properties` | 574 (2%) | 570 (2%) | 577 (2%) | 580 (2%) | 576 (2%) | 575 (2%) |
| `kinds` | 562 (2%) | 567 (2%) | 574 (2%) | 569 (2%) | 568 (2%) | 566 (2%) |
| `routines` | 561 (2%) | 561 (2%) | 566 (2%) | 563 (2%) | 562 (2%) | 558 (2%) |
| `scenes` | 555 (2%) | 555 (2%) | 560 (2%) | 556 (2%) | 556 (2%) | 554 (2%) |
| `motives` | 550 (2%) | 551 (2%) | 553 (2%) | 552 (2%) | 550 (2%) | 554 (2%) |
| `deal` | 540 (2%) | 542 (2%) | 549 (2%) | 544 (2%) | 540 (2%) | 541 (2%) |
| `time` | 539 (2%) | 540 (2%) | 541 (2%) | 540 (2%) | 538 (2%) | 537 (2%) |
| `hearing` | 540 (2%) | 539 (2%) | 541 (2%) | 540 (2%) | 537 (2%) | 537 (2%) |
| `weather` | 535 (2%) | 532 (2%) | 540 (2%) | 534 (2%) | 534 (2%) | 534 (2%) |
| `effort` | 529 (2%) | 530 (2%) | 537 (2%) | 527 (2%) | 534 (2%) | 533 (2%) |
| `matter` | 519 (2%) | 522 (2%) | 525 (2%) | 514 (2%) | 512 (2%) | 523 (2%) |
| `animals` | 502 (2%) | 502 (2%) | 513 (2%) | 507 (2%) | 506 (2%) | 493 (2%) |
| `life` | 376 (1%) | 372 (1%) | 384 (2%) | 381 (2%) | 381 (2%) | 379 (1%) |
| `naming` | 376 (1%) | 376 (1%) | 376 (1%) | 371 (1%) | 380 (1%) | 379 (1%) |
| `tasks` | 372 (1%) | 374 (1%) | 378 (1%) | 374 (1%) | 375 (1%) | 377 (1%) |
| `motion` | 372 (1%) | 371 (1%) | 373 (1%) | 374 (1%) | 372 (1%) | 375 (1%) |
| `ability` | 377 (1%) | 374 (1%) | 374 (1%) | 370 (1%) | 369 (1%) | 371 (1%) |
| `physics` | 368 (1%) | 365 (1%) | 376 (1%) | 367 (1%) | 369 (1%) | 373 (1%) |
| `business` | 362 (1%) | 363 (1%) | 365 (1%) | 365 (1%) | 363 (1%) | 366 (1%) |
| `shop` | 195 (1%) | 199 (1%) | 199 (1%) | 202 (1%) | 196 (1%) | 197 (1%) |
| `goals` | 195 (1%) | 195 (1%) | 194 (1%) | 192 (1%) | 194 (1%) | 194 (1%) |
| objects named | 89 of 89 | 89 of 89 | 89 of 89 | 89 of 89 | 89 of 89 | 89 of 89 |

NSM primes said in `uk`: 65 of 65, counted by exponent, so a count is an upper bound: «мала» is SMALL and also "she had". Never: none. Fewer than 10 times: none.
<!-- coverage:end -->

## Generator capacity

The shipped size is a choice, not a limit. Unique stories as a function
of scenes drawn (all 39 packs, measured 2026-12-08, with the
presentation forms):

| scenes drawn | `en` | `es` | `pl` | `uk` |
|---:|---:|---:|---:|---:|
| 1,000 | 994 | 994 | 995 | 998 |
| 5,000 | 4,885 | 4,911 | 4,931 | 4,928 |
| 20,000 | 18,793 | 19,160 | 19,078 | 19,196 |
| 50,000 | 44,529 | 46,062 | 45,752 | 46,178 |
| 100,000 | 84,097 | 88,274 | 87,163 | 88,446 |
| 200,000 | 156,825 | 166,520 | 163,959 | 166,968 |
| scenes per second (4 languages in parallel) | ~940 | ~920 | ~870 | ~870 |

The curve keeps rising: from 100,000 to 200,000 draws about three in
four new scenes are still new texts (73% in English, 77–79% in the
others). Variety is uneven across
scenarios — out of 3,000 draws `high_thing_alone` gives 2,213–2,442
and `fetch` 1,995–2,569, while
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
The moral choices give 2,317–2,794: `found_wallet` 2,317–2,580 (the
honest finder or the one who keeps the money a while), `doctor_duty`
2,435–2,671, `fair_pay` 2,639–2,794 and `friend_stole` 2,586–2,777.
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
- **Names**: one name and one surname in 20 (`names.HELD_EVERY`, by a
  hash), and the names marked `held_out` in `names.yaml` (Robert and
  Emma, Pablo and Carmen, Paweł and Ewa, Богдан and Зоряна), are names
  train never shows. The release tells `NAME_DRAWS` stories of people
  named from them; a model copies a name it has never seen, or does
  not. Train itself names its people from thousands of names and
  surnames, not from the 50 of `names.yaml`, which each stood in about
  1,000 train records.

A model that composes what it has seen answers the probe; one that
memorizes pairs does not.
