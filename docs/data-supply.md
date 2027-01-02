# Data supply: fresh records and repeats

A release is a fixed sample of what the generators can write: 25,000
stories a language, one pass of every other record type, the grouped
families and the books. A run that reads more tokens than one epoch of it
reads the same records again: ten epochs read each record ten times, the
release's 2XL at its optimum forty. Most of those records need not repeat.
The generators can write new ones of the same kinds, in the same shares.
This page says which records a run can have fresh, which it must repeat,
and how a run of any size keeps the release's mix. The rules at the end
hold for every recipe.

## What bounds each type

Each type is in one of five classes, by what its generator can give:

- **Drawn.** The generator draws each record (a sum, a chat, a syllogism,
  a story), so a new draw is almost always a new text. Stories, talks and
  most one-pass types.
- **Partly drawn.** Some records are drawn and the rest enumerate data. In
  `arithmetic`, the sums within ten and the times table are all in the
  release, while the sums past ten are a sample. In `meaning`, each card is
  asked in a fixed set of ways, with one frame drawn for some of them.
- **Bounded.** The release has every record the data gives: every hour and
  half hour of the dial (`clock`), every day, month and season
  (`calendar`), one question per fact of the vocabulary.
- **Renewed in training.** The trainer draws these anew with streams of its
  own: the access questions rotate in ten-epoch cycles
  ([training/README.md](../training/README.md#access-rotation)), the
  structured records are replaced every epoch
  ([fresh structured records](../training/README.md#fresh-structured-records)),
  and the contrast families are drawn into spare space.
- **Fixed families.** The grouped types (dialogue, branch, roles, guided,
  composed, lesson, the fixed contrast sample) and the Ukrainian
  dictionary (define, defrule, name, newword) keep whole families in their
  splits, and their adapters draw them once per release.

A release can only show which class a type is in by drawing it again.
The one-pass types draw with keys of their own (`draws.rng`), not with the
run's seed, so any seed gives the release's records again; a seed only
renames the people, and the release counts two texts that differ in names
alone as one. A fresh pass (`draws.salted(n)`, nsm/core/draws.py) salts
every key, so the same generators, with the same shapes and constants,
make other draws. The table counts what four fresh passes add to the
release's training records.

<!-- supply:start -->
Measured on the pool of 5 of datasets 0.39.0 (`python -m training.pool 5 --fresh`, its `meta.json`): a type's training records in the release, what 4 fresh passes added, and its reads an epoch (5 for a type the passes cannot renew, 1 for one they renew in full). Drawn: the passes added at least 90% of what a full renewal would; bounded: under 20%.

| type | uk release train | uk added by 4 passes | uk reads an epoch | en added | class | what it draws from |
|---|---:|---:|---:|---:|---|---|
| conversation | 2,251 | 9,004 | 1.00 | 8,864 | drawn | drawn from pools of the other types |
| episode | 250 | 1,000 | 1.00 | 992 | drawn | 6 errands, about 600 story shapes |
| estimate | 282 | 1,128 | 1.00 | 1,139 | drawn | ranges to 99,999 |
| form | 377 | 1,508 | 1.00 | 1,508 | drawn | 3 forms, one wording each |
| history | 290 | 1,160 | 1.00 | 1,164 | drawn | 17 events, 650 triples |
| logic | 908 | 3,632 | 1.00 | 3,640 | drawn | 8 predicates, 4 statement types |
| mind | 459 | 1,836 | 1.00 | 1,812 | drawn | 8 things, 8 places, 4 boxes, 2-3 people |
| people | 1,187 | 4,748 | 1.00 | 4,744 | drawn | 7 kinds of facts about people |
| propername | 480 | 1,920 | 1.00 | 1,457 | drawn | 128 records of each of 3-4 kinds |
| relation | 511 | 2,044 | 1.00 | 2,053 | drawn | families of born and kin |
| shape | 54 | 216 | 1.00 | 228 | drawn | figures and angles at any slope; on grids of 64-100 in 0.39.0, none read |
| transfer | 722 | 2,888 | 1.00 | 2,877 | drawn | 7 families, 4 note words for two of them |
| geography | 575 | 2,299 | 1.00 | 2,231 | drawn | 974 country pairs, 21,000 direction chains, 110 river pairs |
| followup | 1,900 | 7,587 | 1.00 | 7,588 | drawn | 5 shapes of 2-3 people and 8 predicates |
| numbers | 397 | 1,581 | 1.00 | 1,595 | drawn | 7 kinds of number questions |
| predict | 511 | 2,029 | 1.01 | 2,020 | drawn | dominoes, gears, climbs and cycles to ten |
| steps | 231 | 914 | 1.01 | 907 | drawn | 8 jobs of 4-6 steps, 16 tools |
| instruct | 808 | 3,193 | 1.01 | 3,116 | drawn | lists, texts, branches and rules of many edits |
| grid | 233 | 917 | 1.01 | 896 | drawn | 3 points on a grid of 6 |
| translate | 4,163 | 16,234 | 1.02 | 16,128 | drawn | 2,400 scenes and 2,000 words in 5 other languages |
| unknown | 750 | 2,876 | 1.03 | 2,870 | drawn | 50 people, 8 predicates |
| game | 609 | 2,320 | 1.04 | 2,285 | drawn | tic-tac-toe positions, 76 cities, pebble states |
| figure | 178 | 657 | 1.07 | 674 | drawn | 19 comparisons, 3 likenesses, 7 heaps, 5 scenes, 3 sayings |
| pretend | 482 | 1,775 | 1.07 | 1,760 | drawn | 50 places and 30 facts, the false values drawn |
| symbolic | 3,706 | 13,399 | 1.08 | 13,364 | drawn | 104 kinds, 23 of them small tables |
| explain | 35 | 126 | 1.09 | 125 | drawn | 12 rules in 20 sets |
| sequence | 611 | 2,004 | 1.17 | 1,960 | partly drawn | 4,903 number rules, letter and pattern rules |
| spelling | 1,589 | 5,020 | 1.20 | 5,083 | partly drawn | the first names by a hash of 10-16 thousand |
| hello | 336 | 1,046 | 1.22 | 1,049 | partly drawn | 5 greetings, 8 openers, 4 closers |
| measure | 101 | 308 | 1.24 | 315 | partly drawn | 5 heavy and 4 long things |
| arithmetic | 7,729 | 23,400 | 1.24 | 23,401 | partly drawn | sums within ten, the table, halves and parity all used; past ten sampled |
| program | 477 | 1,312 | 1.33 | 1,308 | partly drawn | 28 domains, some small |
| science | 117 | 274 | 1.50 | 282 | partly drawn | 16 things, 2 traits |
| words | 1,219 | 2,315 | 1.73 | 2,193 | partly drawn | 62 objects, 65 verbs, one scene per scenario |
| application | 568 | 937 | 1.89 | 937 | partly drawn | 114 hand-written passages; only distractors and order drawn |
| known | 2,863 | 3,910 | 2.11 | 3,870 | partly drawn | 50 countries and 11 rivers in 5 wordings each, the checks sampled |
| about | 1,752 | 2,272 | 2.18 | 2,275 | partly drawn | 486 cards, 50 countries, 189 facts, each in a fixed set of asks |
| meaning | 13,673 | 7,477 | 3.23 | 7,935 | bounded | about 3,000 cards, each in a fixed set of asks |
| vocabulary | 2,436 | 89 | 4.82 | 103 | bounded | one question per fact of 2,573 senses |
| calendar | 326 | 0 | 5.00 | 0 | bounded | 7 days, 12 months, 4 seasons, every question asked |
| clock | 1,829 | 0 | 5.00 | 0 | bounded | every full and half hour of a 12-hour dial, every move |
<!-- supply:end -->

Over all these types, four passes add 59% of what a full renewal would:
137,355 Ukrainian records where 231,900 would renew every one (59.5% in
English). Most of what still repeats is `meaning`, `vocabulary`, `clock`
and `calendar`.

Stories and talks are not in the table: every extra draw gives a new one.
The last chunk of the release's stories was 98.9% new in Ukrainian and
98.4% in English, and 4,000 talk draws held no repeat. A few scenarios have
small spaces because their slots are fixed: `feed_dog`, for example, has
one dog, one food and one variation, so only the telling, the questions
and the typos vary. It gives about 540 Ukrainian texts, and a pool of five
repeats some of them.

## How a run keeps the mix: a fresh pool

`python -m training.pool K --fresh` (`[data] pool = K` with `fresh = true`
in a config) writes a training split K times the release's, for one
version and one K, the same bytes on every machine:

- the release's train records;
- K times its stories, in its own chunks, and K times its talks, in seeds
  past its own;
- K − 1 fresh passes of every one-pass type but access and structured
  (`pool.DRAWN`). A pass adds only records the release does not have and
  would put in train, and a type takes at most K − 1 times its release
  records from the passes.

Each type then keeps its share of the release. A type with n training
records in the release is read K·n times an epoch, spread over the u
records the pool has of it (`reads.json`, `pool.spread`):

- a drawn type has about K·n records, each read about once;
- a bounded type has its n, each read K times;
- a partly drawn type has somewhere between, each read K·n/u times.

The fixed families and the types renewed in training are read K times, as
on the release. So an epoch of the pool reads the mix of K epochs of the
release, but a record is repeated only where its generator has no other.
`meta.json` lists, for each drawn type, its release records, what the
passes added and its reads.

A run of D tokens needs D / T epochs of the release, where T is the tokens
of one epoch (about 50M in 0.39.0, books aside). A pool of K read E times
gives K·E of them. Pick K as large as the machine's memory allows and E =
D / (K·T). The trainer holds every record of the pool in memory, about 4.5 kB
each with its chat layout (measured on 20,000 Ukrainian records). The pool
of five for six languages holds about 2.2 million records, so about 10 GB,
and the release launch asks for hosts with at least 32 GB
(`offer.cpu_ram`). The release's recipes read a pool of five: S, M
and L twice (ten epochs of the release), 2XL eight times (forty epochs).
So a record a generator can renew is read about twice instead of ten
times, or eight times instead of forty.

## Long records

The corpus's rows are 512 tokens. In 0.39.0 about 75 records a language do
not fit one: every `shape` record (60 a language), whose picture runs to
4,000–10,000 tokens, and the longest `conversation` and `episode` records,
up to 2,079 characters. A run with `[books] records = true` reads those that fit a book
row of `[books] context` (2,048): in long rows of their own, spread over
each epoch among the passages' rows (`data.Long`, `BookSchedule`). Each is
read whole and once an epoch, as the records of 512 are. A record longer
than the long row is still left out, so a generator must not write one.
`shape` drew on grids of 64 to 100 cells a side until datasets 0.40.0, so
its records were never read. It now draws on grids of 20, 28 and 36
cells, and its longest record is under 1,500 tokens in every language and
layout.

## Books

The books are bounded data: about 56M tokens of the six languages, with
no generator behind them. The mixed schedule asks for 5% of the tokens,
reads every passage in full at least once a run (`min_passes = 1`) and at
most twice (`max_passes = 2`). A passage asked in questions counts toward
the second read. At 2XL for ten epochs one full read is about 11% of the
tokens. At forty epochs the 5% share buys almost two reads, and past that
the share falls: only more books would keep it.

The passages are cut at the model's context, before a space, never inside a
character, one section of a document at a time
([books.py](../training/books.py) `chunks`, `sections`). Held-out books,
reading questions and question tests keep rows of 512, so their scores
compare with every earlier run. With `[books] context = 2048`, training
reads up to four consecutive passages of one section as one row of at most
2,046 tokens (`books.joined`). A gap ends the run of passages: a passage
that is too short or shared with held-out text. On 0.36.0, 97,816 passages
became 24,945 rows, 24,179 of them of four passages, and the long rows are
97% full. So a long row is the book's text as it runs. It starts where a
cut of 512 fell, mostly inside a sentence, as any slice of a long text
does. The release sizes S, M, L and 2XL read book rows of 2,048. The
archived XL and 3XL scaling configs do not.

## The rules

1. **Every type in its release share.** At any size and budget, an epoch
   reads each type as often, relative to the others, as the release has
   it. A type is neither cut because it cannot grow nor multiplied because
   it can.
2. **Fresh before repeated.** A record is read again only when its
   generator has no new one to give. A run of more than one epoch of the
   release reads a fresh pool (`[data] pool`, `fresh`), not the release
   again.
3. **Repeats are counted.** The pool's `meta.json` gives each type's reads
   an epoch. A type whose reads grow with K is bounded by its data, and it
   comes first when a generator is widened (the table's last column).
4. **Every fresh record is checked.** `nsm.check` runs the validator on a
   fresh pass of every drawn type in every language (`nsm.validate --fresh
   1`). A fresh record must be answerable from its text alone, as a
   release record is.
5. **Nothing is longer than the longest row.** A record that does not fit
   512 tokens is read in a book row (`[books] records`). A generator writes
   nothing longer than that row.
6. **The streams renewed in training stay theirs.** The access rotation,
   the structured records and the live contrast families are not in a
   pool's passes. A pool reads their release records K times, and the
   streams renew them as on the release.
7. **Books are read in full and at most twice.** The collection is the
   limit, so past about 20 epochs of the release its share falls. A new
   book, not a new read, changes that.

## Widening the bounded types

A bounded or partly drawn type repeats in a fresh pool. These are the
changes that would make it draw, each still checkable from the text:

| type | bounded by | widening |
|---|---|---|
| clock | 24 times of a 12-hour dial | times to five minutes, durations in minutes; new minute forms in six grammars, a new `clocks` check |
| calendar | 7 days, 12 months, 4 seasons | dates with month lengths, the weekday of a date, days between dates |
| vocabulary | one question per fact | each case of a noun asked alone, every sibling in a genus question, both orders of a choice |
| meaning | one frame of three for some asks | every frame of `name`, `what` and the deeper definitions |
| known, about, words | each fact in a fixed set of wordings | every offered value in checks, every follow-up, every scene of a scenario |
| measure, science, steps, figure | a few things, jobs and images | new things, materials, jobs and images in the grammars |
| logic | 8 of the 17 predicates | all 17; the grammars have them already |
| grid | one grid size of 6 | larger grids |
| branch, guided, composed | 15 objects, at most 210 families | more objects and plots |
| lesson | 31 values in each capacity domain | wider ranges, several templates a domain |
| stories | fixed slots in about 15 scenarios | class slots (a pet, food it eats), a second variation |
