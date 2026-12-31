# Datasets

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · **Datasets** · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

What `python -m nsm.release` writes, how big it is, what it covers, and
how far the generator can go.

The optional [contrast stream](contrast.md#sample-audit-on-0330) has
separate coverage figures. Its audit counts concept and level occurrences
in standalone prompts. Fresh training draws do not enter the release totals.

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
| `<lang>/probe.txt` | records that show what train never shows: a green book, a red cup, a yellow apple, the facts 3 + 4 = 7, 2 + 6 = 8 and 6 × 7 = 42; the words of three concept cards; a false belief about a key and a moved box with a book; two held-out names; the structured records that show a hold-out (see [Valid and probe](#valid-and-probe)) |
| `<lang>/records.yaml` | every record with `type` (the scenario, the record kind such as `arithmetic` or `talk`, or the dictionary type), `split`, `layer` (its level), `word`, `tags` (what it shows, where it has any: `structured:convert`, `kind:sort_keys`, `from:csv`, `to:json`, `held:pair`, `book:practice`, `scene:false_belief`), `text` |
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
| records (train + valid + probe) | 89,568 + 4,081 + 995 | 88,716 + 4,012 + 1,264 | 89,307 + 4,238 + 1,295 | 89,145 + 3,963 + 1,305 | 90,057 + 4,133 + 1,195 | 93,895 + 4,345 + 934 |
| unique stories | 25,364 | 25,364 | 25,363 | 25,364 | 25,364 | 25,364 |
| arithmetic records | 8,346 | 8,346 | 8,346 | 8,346 | 8,346 | 8,346 |
| clock records | 2,004 | 2,004 | 2,004 | 2,004 | 2,004 | 2,004 |
| calendar records | 347 | 347 | 347 | 347 | 347 | 347 |
| explanation records | 40 | 40 | 40 | 40 | 40 | 40 |
| science records | 122 | 122 | 122 | 122 | 122 | 122 |
| measure records | 107 | 107 | 107 | 107 | 107 | 107 |
| geography records | 606 | 606 | 606 | 606 | 606 | 606 |
| history records | 310 | 310 | 310 | 310 | 310 | 310 |
| grid records | 240 | 240 | 240 | 240 | 240 | 240 |
| shape records | 60 | 60 | 60 | 60 | 60 | 60 |
| number records | 420 | 420 | 420 | 420 | 420 | 420 |
| logic records | 960 | 960 | 960 | 960 | 960 | 960 |
| relation records | 540 | 540 | 540 | 540 | 540 | 540 |
| sequence records | 660 | 660 | 660 | 660 | 660 | 660 |
| mind records | 480 | 480 | 480 | 480 | 480 | 480 |
| episode records | 288 | 288 | 288 | 288 | 288 | 288 |
| prediction records | 540 | 540 | 540 | 540 | 540 | 540 |
| steps records | 240 | 240 | 240 | 240 | 240 | 240 |
| estimate records | 300 | 300 | 300 | 300 | 300 | 300 |
| people records | 1,260 | 1,260 | 1,260 | 1,260 | 1,260 | 1,260 |
| proper-name records | 512 | 384 | 384 | 384 | 512 | 512 |
| figure records | 192 | 192 | 192 | 192 | 192 | 192 |
| game records | 640 | 640 | 640 | 640 | 640 | 640 |
| program records | 498 | 498 | 498 | 498 | 498 | 498 |
| word records | 1,230 | 1,226 | 1,224 | 1,204 | 1,267 | 1,271 |
| spelling records | 2,168 | 1,688 | 2,273 | 2,265 | 2,338 | 1,732 |
| symbolic records | 3,965 | 3,967 | 3,969 | 3,969 | 3,968 | 3,963 |
| application records | 625 | 625 | 625 | 625 | 625 | 625 |
| vocabulary records | 2,688 | 1,447 | 2,587 | 2,604 | 2,662 | 2,576 |
| access records | 4,096 | 4,096 | 4,096 | 4,096 | 4,096 | 4,096 |
| definition records | 13,990 | 14,675 | 13,803 | 13,896 | 14,042 | 13,677 |
| talk records | 4,000 | 4,000 | 4,000 | 4,000 | 4,000 | 4,000 |
| translation records | 4,382 | 4,390 | 4,378 | 4,378 | 4,376 | 4,382 |
| pretend records | — | 506 | 506 | — | 506 | 506 |
| transfer records | 780 | 780 | 780 | 780 | 780 | 780 |
| instruction records | 840 | 840 | 840 | 840 | 840 | 840 |
| dictionary records (uk only) | — | — | — | — | — | 4,840 |
| scenes drawn | 30,000 | 30,000 | 30,000 | 30,000 | 30,000 | 30,000 |
| new texts in last chunk | 99% | 98% | 98% | 98% | 98% | 99% |
| characters | 26,189,954 | 24,156,111 | 25,550,983 | 27,477,789 | 24,612,465 | 23,600,128 |
| words (tokens) | 4,116,780 | 4,236,779 | 4,256,151 | 4,558,691 | 3,586,945 | 3,529,052 |
| distinct word forms | 30,170 | 34,715 | 28,720 | 28,093 | 60,109 | 59,147 |
| distinct characters | 232 | 229 | 230 | 236 | 236 | 231 |
| UTF-8 size | 25.6 MB | 23.4 MB | 25.5 MB | 27.0 MB | 25.1 MB | 38.0 MB |
| same text after `gzip -9` | 6.2 MB | 5.7 MB | 5.9 MB | 6.2 MB | 6.2 MB | 7.4 MB |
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
| 0 | 118 (0%) | 69 (0%) | 134 (0%) | 112 (0%) | 169 (0%) | 186 (0%) |
| 0.5 | 344 (0%) | 326 (0%) | 341 (0%) | 337 (0%) | 345 (0%) | 345 (0%) |
| 1 | 6,065 (6%) | 5,835 (6%) | 5,969 (6%) | 6,133 (6%) | 6,295 (7%) | 6,531 (7%) |
| 2 | 12,156 (13%) | 11,814 (13%) | 11,901 (13%) | 11,746 (12%) | 12,162 (13%) | 13,275 (13%) |
| 3 | 21,194 (22%) | 21,286 (23%) | 21,137 (22%) | 21,157 (22%) | 21,009 (22%) | 22,184 (22%) |
| 4 | 24,332 (26%) | 24,237 (26%) | 24,427 (26%) | 24,316 (26%) | 24,287 (25%) | 26,175 (26%) |
| 5 | 10,559 (11%) | 10,471 (11%) | 10,718 (11%) | 10,587 (11%) | 10,574 (11%) | 10,527 (11%) |
| 6 | 9,627 (10%) | 9,497 (10%) | 9,888 (10%) | 9,584 (10%) | 10,049 (11%) | 9,629 (10%) |
| 7 | 10,249 (11%) | 10,457 (11%) | 10,325 (11%) | 10,441 (11%) | 10,495 (11%) | 10,322 (10%) |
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
| `counting` | 2,459 (10%) | 2,443 (10%) | 2,466 (10%) | 2,458 (10%) | 2,459 (10%) | 2,457 (10%) |
| `day` | 1,358 (5%) | 1,337 (5%) | 1,359 (5%) | 1,330 (5%) | 1,354 (5%) | 1,366 (5%) |
| `needs` | 1,000 (4%) | 993 (4%) | 1,006 (4%) | 992 (4%) | 1,004 (4%) | 998 (4%) |
| `couple` | 912 (4%) | 908 (4%) | 915 (4%) | 906 (4%) | 896 (4%) | 906 (4%) |
| `space` | 887 (3%) | 888 (4%) | 897 (4%) | 888 (4%) | 892 (4%) | 882 (3%) |
| `belief` | 884 (3%) | 881 (3%) | 889 (4%) | 889 (4%) | 883 (3%) | 870 (3%) |
| `base` | 864 (3%) | 873 (3%) | 878 (3%) | 874 (3%) | 867 (3%) | 865 (3%) |
| `family` | 858 (3%) | 854 (3%) | 863 (3%) | 847 (3%) | 863 (3%) | 873 (3%) |
| `work` | 836 (3%) | 838 (3%) | 842 (3%) | 837 (3%) | 837 (3%) | 830 (3%) |
| `animals` | 791 (3%) | 786 (3%) | 806 (3%) | 788 (3%) | 788 (3%) | 777 (3%) |
| `choice` | 753 (3%) | 754 (3%) | 753 (3%) | 738 (3%) | 743 (3%) | 757 (3%) |
| `rules` | 727 (3%) | 726 (3%) | 730 (3%) | 727 (3%) | 729 (3%) | 724 (3%) |
| `places` | 715 (3%) | 720 (3%) | 719 (3%) | 723 (3%) | 718 (3%) | 718 (3%) |
| `quantifiers` | 691 (3%) | 688 (3%) | 697 (3%) | 690 (3%) | 688 (3%) | 690 (3%) |
| `exchange` | 686 (3%) | 688 (3%) | 688 (3%) | 689 (3%) | 682 (3%) | 684 (3%) |
| `social` | 680 (3%) | 681 (3%) | 686 (3%) | 677 (3%) | 679 (3%) | 681 (3%) |
| `ethics` | 667 (3%) | 659 (3%) | 663 (3%) | 658 (3%) | 658 (3%) | 664 (3%) |
| `holidays` | 641 (3%) | 695 (3%) | 472 (2%) | 676 (3%) | 657 (3%) | 651 (3%) |
| `persistence` | 572 (2%) | 568 (2%) | 575 (2%) | 571 (2%) | 573 (2%) | 563 (2%) |
| `properties` | 531 (2%) | 528 (2%) | 533 (2%) | 536 (2%) | 533 (2%) | 532 (2%) |
| `kinds` | 525 (2%) | 528 (2%) | 535 (2%) | 530 (2%) | 529 (2%) | 530 (2%) |
| `scenes` | 524 (2%) | 524 (2%) | 526 (2%) | 527 (2%) | 522 (2%) | 521 (2%) |
| `routines` | 521 (2%) | 519 (2%) | 524 (2%) | 523 (2%) | 522 (2%) | 517 (2%) |
| `deal` | 510 (2%) | 511 (2%) | 517 (2%) | 511 (2%) | 509 (2%) | 510 (2%) |
| `motives` | 508 (2%) | 508 (2%) | 510 (2%) | 512 (2%) | 508 (2%) | 511 (2%) |
| `time` | 507 (2%) | 508 (2%) | 510 (2%) | 511 (2%) | 506 (2%) | 506 (2%) |
| `hearing` | 504 (2%) | 505 (2%) | 506 (2%) | 503 (2%) | 505 (2%) | 503 (2%) |
| `weather` | 500 (2%) | 497 (2%) | 505 (2%) | 499 (2%) | 500 (2%) | 498 (2%) |
| `effort` | 495 (2%) | 495 (2%) | 503 (2%) | 491 (2%) | 498 (2%) | 500 (2%) |
| `matter` | 463 (2%) | 468 (2%) | 469 (2%) | 462 (2%) | 461 (2%) | 468 (2%) |
| `life` | 359 (1%) | 357 (1%) | 366 (1%) | 362 (1%) | 362 (1%) | 363 (1%) |
| `tasks` | 349 (1%) | 351 (1%) | 354 (1%) | 350 (1%) | 352 (1%) | 353 (1%) |
| `motion` | 350 (1%) | 349 (1%) | 350 (1%) | 353 (1%) | 349 (1%) | 351 (1%) |
| `ability` | 352 (1%) | 349 (1%) | 348 (1%) | 348 (1%) | 343 (1%) | 345 (1%) |
| `naming` | 344 (1%) | 344 (1%) | 346 (1%) | 341 (1%) | 350 (1%) | 348 (1%) |
| `physics` | 340 (1%) | 337 (1%) | 347 (1%) | 338 (1%) | 342 (1%) | 345 (1%) |
| `business` | 339 (1%) | 340 (1%) | 344 (1%) | 342 (1%) | 340 (1%) | 343 (1%) |
| `goals` | 184 (1%) | 184 (1%) | 183 (1%) | 182 (1%) | 184 (1%) | 183 (1%) |
| `shop` | 178 (1%) | 182 (1%) | 183 (1%) | 185 (1%) | 179 (1%) | 181 (1%) |
| objects named | 91 of 91 | 91 of 91 | 91 of 91 | 91 of 91 | 91 of 91 | 91 of 91 |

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
whose record only asks «Де чашка?» stays in train. Five groups are held out:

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

- **Structured data** (`held` in `nsm/core/structured/schemas.yaml`):
  tables of seven to nine rows and six columns; the schemas `plants`
  and `trips` as data; twelve conversion pairs, each format once as a
  source and once as a target (`md_table→tsv`, `csv→fixed`,
  `json→html_list` and nine more); six task–format cells (a sum in an
  HTML table, a filter in YAML, sorting rows in TSV, a rename in JSON,
  a short row in a Markdown table, a count under headings). A record
  that shows one carries the tag `structured:held` and goes to probe.
  Train keeps every part: each format with its other partners and the
  reverse of each held pair, each task in its other formats, the
  schemas' words in other records, tables of up to six rows.

A model that composes what it has seen answers the probe; one that
memorizes pairs does not.
