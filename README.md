# llm-training-corpus-nsm

**A synthetic training corpus for small language models: minimal
vocabulary, maximal structure, no LLM anywhere in the generation.**

Stories are simulated, not written. A scenario runs in a tiny world
model, every step is checked against the world state, and the result is
rendered in **English, Ukrainian, Spanish and Polish** together with
questions whose answers are read from the final state — so they cannot
contradict the text. The vocabulary is built on the semantic primes of
Natural Semantic Metalanguage (NSM): the whole English dataset uses
about 450 distinct word forms, names included.

Pure Python standard library, no dependencies. Ready-made datasets are
in [`datasets/`](datasets/); an optional [web explorer](#explorer-a-web-ui)
browses them.

```text
Sophia had a book that Daniel really wanted. Sophia left it at home and
went out. Daniel took the book. When Sophia came back, she thought that
the book was still at home and looked for it there, but she did not
find it. She was surprised. She felt sad.
> Why did Sophia not find the book?
< Because Daniel took the book.
> Why was Sophia surprised?
< Because Sophia thought that the book was still at home.
> Who left the book at home?
< Sophia.
> Is it true that the book is at home?
< No.
> Is it true that Daniel has the book?
< Yes.
> How does Sophia feel?
< Sad.
> Who had the book at first?
< Sophia.
```

The same scene in Ukrainian (Spanish and Polish are rendered from it the
same way; `python -m nsm --lang uk --types false_belief --n 1 --seed 8
--print`):

```text
У Софії була книжка, яку дуже хотів Петро. Софія залишила її вдома й
кудись пішла. Петро взяв книжку. Коли Софія повернулася, вона думала, що
книжка досі вдома, і шукала її там, але не знайшла. Вона здивувалася.
Вона дуже засмутилася.
> Чому Софія не знайшла книжки?
< Бо Петро взяв книжку.
> Чому Софія здивувалася?
< Бо Софія думала, що книжка досі вдома.
> Хто залишив книжку вдома?
< Софія.
...
```

## Contents

1. [Why](#1-why)
1. [Quick start](#2-quick-start)
   - [Explorer: a web UI](#explorer-a-web-ui)
1. [Repository layout](#3-repository-layout)
1. [Datasets and their size](#4-datasets-and-their-size)
   - [Shipped size](#shipped-size)
   - [Coverage](#coverage)
   - [Generator capacity](#generator-capacity)
1. [Record types](#5-record-types)
1. [How it works](#6-how-it-works)
   - [Three parts that do not mix](#three-parts-that-do-not-mix)
   - [Actions and scenarios are data](#actions-and-scenarios-are-data)
   - [Packs: switched on separately](#packs-switched-on-separately)
   - [Rendering](#rendering)
   - [The Ukrainian layered dictionary](#the-ukrainian-layered-dictionary)
   - [Usage examples come from the same machinery](#usage-examples-come-from-the-same-machinery)
1. [Scenario catalogue](#7-scenario-catalogue)
1. [Quality checks](#8-quality-checks)
1. [Status and open questions](#9-status-and-open-questions)
1. [Evaluation plan](#10-evaluation-plan)
1. [References](#11-references)

Development rules live in [PRINCIPLES.md](PRINCIPLES.md). The only part
that needs an LLM — defining new dictionary words — is the separate
add-on [`tiny_nsm_ua/`](tiny_nsm_ua/README.md).

## 1. Why

**A restricted vocabulary makes a small model coherent** — that is the
lesson of TinyStories. But there the vocabulary is arbitrary ("words a
small child knows") and the stories are written by a large model, so the
corpus inherits its errors and cannot be checked.

**NSM gives a vocabulary with a rationale.** Its 65 semantic primes
(SOMEONE, SOMETHING, WANT, KNOW, THINK, SAY, GOOD, BAD, BECAUSE, …) are
found in all languages and cannot be defined through anything simpler.
Semantic molecules — *hand, water, eat, child* — are words defined
through the primes and then used as building blocks for the definitions
of more complex words. This gives a layered vocabulary: layer 0 is the
primes, layer *k* is defined only through layers below *k*.

**The subject of the corpus is not the world but the mechanics of
explanation: reducing the new to the known.** A model trained on it
learns to keep track of who has what and who knows what, to answer
"where", "why" and "who" from what it has read, to tell what someone
believes from what is true, and — in Ukrainian — to take in a new word
from its definition and use it straight away.

**Everything is checkable.** The generator is a simulation, not a
language model:

* a step happens only if its preconditions hold in the world state;
* every question is answered from the final state;
* the Ukrainian dictionary records are checked for **lexical closure**:
  a text of layer *k* may use content words of layers ≤ *k* only, plus
  function words and names. Since the dictionary is tiny, every word
  form is listed in advance and the check is an **exact form match** —
  no lemmatizer, no homonymy: «води» belongs to the paradigm of «вода»,
  full stop. A word whose forms are not in the table is outside the
  lexicon by definition.

## 2. Quick start

Python 3.10+, standard library only.

```bash
python -m nsm --each 1 --print                # one text of every type (uk)
python -m nsm --lang en --types stories --n 5 --print
python -m nsm --lang es --types arithmetic --print 4
python -m nsm --lang en --types clock --print 4
python -m nsm --lang pl --types calendar --print 4
python -m nsm --lang es --types explain --print 2
python -m nsm --lang pl --types science --print 2
python -m nsm --lang en --types measure --print 2
python -m nsm --lang pl --types geography --print 3
python -m nsm --lang en --types history --print 2
python -m nsm --lang es --types program --print 3
python -m nsm --lang uk --types words --print 6
python -m nsm --lang pl --types talk --n 3 --print
python -m nsm --lang pl --n 2000              # → nsm/out/corpus-pl.{yaml,txt}
python -m nsm.release                         # rebuild datasets/ (half a minute on 24 cores)
```

`--n` is the number of scenes in total; `--each K` gives K texts of
every type; `--packs base,belief` limits the scene packs; `--seed` makes
the output reproducible. Without `--print` the corpus is written to
`nsm/out/corpus-<lang>.yaml` (records with metadata) and
`nsm/out/corpus-<lang>.txt` (plain training text).

### Explorer: a web UI

A small read-only web app for looking at the data while working on it.
It is the only part with dependencies (FastAPI, uvicorn, Jinja2), and
`nsm/` does not import it.

```bash
pip install -r explorer/requirements.txt
python -m explorer                            # → http://127.0.0.1:8765 (--port to change)
python -m unittest explorer.test_app          # smoke test of every page
```

| Page | What it shows |
|---|---|
| Datasets | `datasets/<lang>/records.yaml` filtered by type, split and word, with substring or regex search; counts from `stats.json` |
| Generate | fresh scenes for a seed, scenario or set of packs; the same scene in every chosen language side by side, next to its propositions and questions |
| Packs | each pack's scenarios (what they `needs`, which languages support them) and actions, as written in the YAML |
| Grammar | every predicate template, question and answer, one row per predicate, one column per language |
| Checks | `nsm.audit`, `nsm.validate` and `closure --audit` on demand |
| Dictionary | a Ukrainian word by any of its forms; the closure check of any text at a layer, offending words marked |

It writes nothing. Data is read once and kept in memory, so restart it
after editing packs, grammar or the dictionary.

## 3. Repository layout

```text
llm-training-corpus-nsm/
├── README.md                this file
├── PRINCIPLES.md            development rules
├── docs/                    concepts.md (levels, areas, pictures), proposals/
├── datasets/                generated by python -m nsm.release — do not edit
│   ├── README.md            file formats, size and per-type tables
│   ├── stats.json           sizes, per-type counts, uniqueness curves
│   └── en/ es/ pl/ uk/
│       ├── train.txt        training text, records separated by a blank line
│       ├── valid.txt        held-out records (crc32(text) % 20 == 0)
│       ├── probe.txt        records with combinations train never shows
│       ├── records.yaml     every record with type, split, layer, word
│       └── sample.yaml      one record of each type
├── nsm/                     the generator — standard library only
│   ├── __main__.py          entry point: python -m nsm
│   ├── release.py           builds datasets/
│   ├── audit.py             does every language have all the forms it needs
│   ├── validate.py          rules against meaningless text
│   ├── coverage.py          what the data covers: packs, objects, NSM primes
│   ├── concepts/            CONCEPT CARDS — levels and areas of every meaning
│   │   ├── <area>.yaml      one card per concept: NSM English explication, {molecules}
│   │   ├── areas.yaml       areas in picture order, with their target circle
│   │   ├── world.yaml       which primes and concepts each world id says
│   │   ├── english.yaml     English exponents of the primes, function words
│   │   └── draw.py          the pictures and tables of docs/concepts.md
│   ├── core/                CONTENT AND MECHANICS — shared by all languages
│   │   ├── packs/*.yaml     scene packs: actions + scenarios, switched on separately
│   │   ├── objects.yaml     the objects of the world by class, with their colours; every language names each
│   │   ├── plan.py          World, Action, pack loading
│   │   ├── story.py         runs a scenario → Scene with questions
│   │   ├── realize.py       text in a language: templates, agreement, pronouns
│   │   ├── arithmetic.py    arithmetic records: numbers to 100, + − × ÷, halves, even and odd
│   │   ├── clock.py         clock records: hours later and earlier, half an hour on, hours between
│   │   ├── calendar.py      calendar records: days of the week, months, seasons and their months
│   │   ├── explain.py       explanation records: general rules in the present, why, is it true, when
│   │   ├── science.py       science records: alive or not, made of what, why, is it true
│   │   ├── measure.py       measure records: heavier, longer, the heaviest; the shapes
│   │   ├── geography.py     geography records: capitals, continents, languages, directions, rivers
│   │   ├── history.py       history records: dated events, years between them, before a birth
│   │   ├── program.py       program records: a Python program run for its answers
│   │   ├── words.py         word records: letters, one and many, thing or action, sentences
│   │   ├── talk.py          talks: two people meet, one tells why they feel good or bad
│   │   ├── group.py         group talks: three or four children choose a game
│   │   └── corpus.py, yamlio.py   corpus records and a tiny YAML reader/writer
│   ├── langs/               WORDS — separately for each language
│   │   └── en/ es/ pl/ uk/  primes.yaml, molecules.yaml, names.yaml, grammar.yaml
│   ├── lexicon/             UKRAINIAN LAYERED DICTIONARY — uk only
│   │   ├── words.yaml       one block per word with all its forms (from VESUM)
│   │   ├── model.py         Form, Word, Kind, Lexicon + closure check
│   │   ├── build.py         sources + VESUM → words.yaml
│   │   ├── closure.py       closure check from the command line
│   │   ├── defrule.py       definition as rule, case and conclusion
│   │   ├── examples.py      usage examples from the scene machinery
│   │   └── sources/         primes.tsv, molecules.tsv, classes.tsv, function.txt, names.txt
│   └── data/                150 NSM canonical sentences
├── explorer/                read-only web UI: python -m explorer (needs FastAPI)
│   ├── app.py               pages; data is read on first use and cached
│   ├── templates/           one Jinja page per section
│   └── test_app.py          smoke test of every page
└── tiny_nsm_ua/             LLM add-on: defines new molecules (needs ai-microcore)
    ├── lexicon.py           molecules → nsm/lexicon/sources/ (prompt: tpl/define.j2)
    ├── enrich.py            paraphrase and free-text types (tpl/paraphrase.j2, text.j2)
    ├── ltwf.py → ltwf.json  LTWF lesson ladder: lessons 1–12, 306 molecules
    └── data/                LTWF reference and Minimal English paraphrases
```

The VESUM dump (18 MB, GPL-3.0) is not committed; it is needed only to
rebuild `words.yaml`: `python -m nsm.lexicon.build --fetch`. After adding
rows to `sources/molecules.tsv`, rebuild the dictionary, otherwise the
new words have no forms — `closure --audit` shows it.

## 4. Datasets and their size

Generated datasets are committed in [`datasets/`](datasets/), one folder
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

### Shipped size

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
are in [`datasets/README.md`](datasets/README.md).

### Coverage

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

### Generator capacity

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

## 5. Record types

The format is chat-like: `> ` starts a request or question, `< ` an
answer. One marker per turn is enough for a character-level model and
does not grow the alphabet.

| Type | Languages | What it is | Source of truth |
|---|---|---|---|
| stories (112 scenarios) | en, es, pl, uk | a narrative, then questions about the final state; four of them (`scenes`) describe a place where nothing happens, three (`routines`) and seven (`day`) are one person's steps in order | the world simulation |
| `arithmetic` | en, es, pl, uk | `> Два і три — це скільки?` / `< П'ять.` | the sum itself |
| `clock` | en, es, pl, uk | `> Зараз одинадцята. Котра година буде через три години?` / `< Друга.` | the dial itself |
| `calendar` | en, es, pl, uk | `> Який день іде після понеділка?` / `< Вівторок.` — days of the week, months, seasons and their months | the week, the year and the seasons themselves |
| `explain` | en, es, pl, uk | `Взимку холодно. Коли холодно, вода стає льодом.` then `> Чому взимку вода стає льодом?` — general rules in the present, then why, is it true, when | the rules the text says |
| `science` | en, es, pl, uk | `Кіт живий. М'яч неживий. Усе живе росте, а неживе не росте.` then `> Чому кіт росте?`; `Олівець зроблений з дерева. Дерево плаває.` then `> З чого зроблений олівець?` — what is alive and what a thing is made of, then why, is it true, what of | the facts and rules themselves |
| `measure` | en, es, pl, uk | `Стіл важчий за стілець. Книжка легша за стілець.` then `> Що важче: стіл чи книжка?`, the lightest, is it true; `Коло не має кутів. Трикутник має три сторони й три кути…` then how many corners, which shape | the order of things in life, and the shapes themselves |
| `geography` | en, es, pl, uk | `Варшава — столиця Польщі. Польща — країна в Європі. У Польщі говорять польською.` then a city's continent and language; `Київ лежить на схід від Варшави…` then which city lies farther east; `Дніпро тече через Київ і впадає в Чорне море.` then which country it flows through | the world: capitals, continents, languages, coordinates, rivers |
| `history` | en, es, pl, uk | `1876 року Александер Белл здійснив перший телефонний дзвінок. 1928 року Александер Флемінг відкрив пеніцилін.` then which came first, how many years from one to the other, which came last; `Іван народився 1936 року…` then what happened before the birth, how many years from it to a later event | the years the events were |
| `program` | en, es, pl, uk | `ціна = 22` `кількість = 9` `print(ціна * кількість)` then `> Що виведе програма?` / `< 198`, why a branch is taken, how many times a line runs or a function is called, what the program computes | the program, run |
| `words` | en, es, pl, uk | `> Скільки літер у слові «груша»?` / `< П'ять.` — letters, one and many, thing or action, words of a sentence, a question or not | the language's own words and sentences |
| `talk` | en, es, pl, uk | two people meet; one tells why they feel good, bad or angry, says sorry for a wrong, or asks for a thing — or three or four children choose a game; in one of six dialogue layouts; then questions | a scene that ends in a feeling, a wrong or a request; none for a group |
| `defrule` | uk | a molecule's definition as a rule, then a case and its conclusion | definition + scene |
| `define` | uk | `> Що значить «X»?` / `< definition. Наприклад: …` | `molecules.tsv` + scene |
| `name` | uk | `> definition — яке це слово?` / `< X.` | `molecules.tsv` |
| `newword` | uk | `> Слово «X» значить …` / `> Скажи щось зі словом «X».` / `< one to three examples` | `molecules.tsv` + scene |

```text
> Слово «боятися» значить думати, що може статися щось погане, і відчувати щось погане.
> Скажи щось зі словом «боятися».
< Іван боявся.
```

(*"The word 'to fear' means to think that something bad can happen and
to feel something bad. — Say something with the word 'to fear'. — Ivan
was afraid."*) The dictionary types exist only in Ukrainian so far,
because only the Ukrainian dictionary has molecules (18 of them).

`arithmetic` is the counting of the stories with the things taken away.
Within ten it says every sum, difference and comparison, and the sums
once more with a thing, where the noun's form follows the number. Past
ten, to a hundred, it says 150 sums, 150 differences and 150
comparisons, the whole times table to ten by ten and every division in
it, the half of every even number, the quarter of every fourth, and
whether each number is even or odd. An operation with two templates is
said in both, so «і» and «плюс» stand on the same numbers. That is
1,685 records per language, one pass, no draws:

```text
> Скільки буде шість мінус два?
< Чотири.
> Одна груша й чотири груші — це скільки груш?
< П'ять груш.
> Скільки буде п'ятдесят два плюс двадцять три?
< Сімдесят п'ять.
> Шістдесят три поділити на сім — це скільки?
< Дев'ять.
> Половина числа п'ятдесят чотири — це скільки?
< Двадцять сім.
> Двадцять п'ять — парне чи непарне число?
< Непарне.
```

No answer is zero or above a hundred. Things are counted within ten
only: past it the noun's form follows rules of its own in each language
(«двадцять дві груші», «dwadzieścia jeden gruszek»). The templates are
the grammar's `arithmetic` section. A number past ten is said from its
`words`: a teen, a ten, or a ten and a unit in the language's
`compound` («двадцять три», "twenty-three", «treinta y uno»);
`numbers` says any number otherwise (Spanish «uno», not «un»;
«veintitrés» in one word). `past_ten` asks an operation otherwise past
ten: Spanish adds with «más» there, since «ochenta y seis y diez» reads
as one number joined to another by the compound's «y».

`clock` (`nsm/core/clock.py`) reads a twelve-hour dial in full hours
and halves: what time it will be one to six hours later or was one to
six hours earlier, what it will be in half an hour, and how many hours
lie between two full hours. Eleven and three hours is two; the hour
after twelve is one. That is 240 records per language, one pass:

```text
> Зараз одинадцята. Котра година буде через три години?
< Друга.
> Зараз пів на восьму. Котра година буде через пів години?
< Восьма.
> Скільки годин від дванадцятої до шостої?
< Шість годин.
```

The grammar's `clock` section names the hours 1–12 in each case a
question needs («третя», «третю», «третьої»), says a full hour and a
half (`full`, `half`: «пів на четверту» names the next hour, "half past
three" and «las tres y media» the hour itself, «wpół do czwartej» the
next one again) and counts hours with the numerals («дві години», «za
pięć godzin»); `one` says a single hour where a language drops the
numeral («через годину», "in an hour").

`calendar` (`nsm/core/calendar.py`) asks about the week and the year:
the day after or before a day, tomorrow and yesterday, the day two to
six days on; the month after or before a month, the season of a month,
the months of a season, the season after or before one; and how many
days, months and seasons there are. The seasons are those of the north
of the Earth, where Ukraine, Poland and Spain lie: December, January
and February are winter. That is 114 records per language, one pass:

```text
> Сьогодні п'ятниця. Який день буде через два дні?
< Неділя.
> Яка пора року у вересні?
< Осінь.
> Які місяці зимові?
< Грудень, січень і лютий.
```

The grammar's `calendar` section names the days, the months and the
seasons in each case a question needs («після понеділка», «перед
середою», «we wrześniu»), a season's adjective for its months
(«зимові», "winter months"), counts days with the numerals («через п'ять
днів», «za pięć dni») and lists three months; `answers` puts an answer
in another case than the nominative (Spanish «¿Qué día viene después
del lunes? — El martes»). `nsm.audit` checks that each case form is
closest to its own nominative, so a list out of order shows.

`explain` (`nsm/core/explain.py`) says how the world goes in general,
in the present, and asks why. No one acts: a time brings a state
(winter brings cold, night brings dark) and a state brings an effect
(cold turns water into ice, dark lets you see the stars). A record says
a chain from a time to a state to an effect and a contrast — another
time with the opposite state, and an effect of that — and asks three
questions: why the effect comes at its time (two rules, one after the
other), whether a state or an effect comes at one of the two times (as
true or as false by the record's own draw, read from the rules and the
opposites: cold and warm, dark and light), and when the contrast's
effect comes. That is 40 records per language, one pass:

```text
Взимку холодно. Влітку тепло. Коли холодно, вода стає льодом. Коли
тепло, рослини ростуть.
> Чому взимку вода стає льодом?
< Бо взимку холодно, а коли холодно, вода стає льодом.
> Чи правда, що взимку рослини ростуть?
< Ні.
> Коли рослини ростуть?
< Коли тепло.
```

The grammar's `explain` section says each time and state as the start
of a sentence («взимку», «коли холодно»), each state and effect as a
clause, in question order where the language needs it ("Why does water
turn into ice in winter?", «¿Cuándo se derrite el hielo?»), and the
frames of a rule, the three questions and "because". `nsm.validate`
reads the rules back from the sentences and answers every question from
them alone.

`science` (`nsm/core/science.py`) is built the same way, for what
things are. One kind of record says that a cat, a dog or a flower is
alive and a ball, a cup or a key is not, and that living things grow
and need water, while things that are not alive do not. It asks why the
living one grows or needs water, and whether one of the two does. The
other kind says what two things are made of — wood, metal or glass —
and what the material does: wood floats, metal sinks, glass breaks
easily. It asks what one is made of, why the other does what it does,
and whether one of them floats or sinks. "Is it true" is answered by a
rule or its opposite (what floats does not sink), as yes or as no by
the record's own draw. A thing whose material the rules say nothing
more about is never asked about. A yes-no never repeats the why. That
is 101 records per language, one pass:

```text
Олівець зроблений з дерева. Банка зроблена зі скла. Скло легко
б'ється. Дерево плаває.
> З чого зроблений олівець?
< З дерева.
> Чому банка легко б'ється?
< Бо банка зроблена зі скла, а скло легко б'ється.
> Чи тоне олівець?
< Ні.
```

The grammar's `science` section shapes a thing as a subject (`article`
by gender: "a pencil", «el lápiz») with the words that agree with it
(«живий», «зроблена», «żywa»). It says each fact, and each rule with
the `clause` and `ask` a question takes for one thing. `nsm.validate`
reads the facts back from the sentences and answers every question from
them alone.

`measure` (`nsm/core/measure.py`) compares and counts. A comparison
says two facts about three things, each heavier or lighter, longer or
shorter than the next. It then asks which of the two never compared is
heavier, which of the three is the heaviest or the lightest, and
whether one is heavier than another (as yes or as no by the record's
own draw, and never a fact the text says word for word). The answers
follow by going on from one comparison to the next. The things stand
in the order they have in life — a bed, a table, a chair, a book, a
pencil by weight; a bed, a table, a pencil, a key by length — so the
text is never wrong about the world, and `nsm.validate` checks that
too. A shapes record says that a circle has no corners, a triangle
three sides and three corners, a square four sides of the same length
and four corners, and asks how many corners one has, which shape has
three or four, and whether one has corners at all. That is 107 records
per language, one pass:

```text
A table is heavier than a pencil. A table is lighter than a bed.
> Which is heavier: a bed or a pencil?
< A bed.
> Which of the three is the heaviest?
< A bed.
> Is it true that a pencil is lighter than a bed?
< Yes.
```

The grammar's `measure` section gives the comparatives by gender
(«важчий», «довша», «cięższe»), the case of the thing compared with
(«за стілець», «od krzesła»), the dimension words of a question
("heaviest", «pesa menos», «najdłuższe»), and the shapes said whole.

`geography` (`nsm/core/geography.py`) says facts about real places
and asks what follows from them. There are three kinds of record:

- **Countries.** Two capitals, whose capitals they are, the continent of
  each country and the language spoken there. It asks the continent of
  one city and the language of the other, both through its country, and
  whether a city lies on a continent (its own or the other's, as yes or
  no by draw).
- **Directions.** Three capitals in a row, each lying north or east of
  the next, said either way round («Каїр лежить на південь від Рима»).
  It asks which of the two ends lies farther one way, and whether one
  lies north (south, east, west) of the other. Neither is a sentence of
  the text; both follow by going from one city to the next.
- **Rivers.** Two rivers, the capital each flows through and where it
  flows into, and whose capital the first one's city is. It asks which
  country the first flows through, what the second flows into, and
  which river flows through the second's city.

Every fact is so in the world. Capitals, continents and languages are
the module's tables. A city lies north or east of another only if its
latitude or longitude is 4 degrees greater. East and west are only said
within 100 degrees of longitude, so going the other way round the Earth
never makes the opposite true. There are 14 countries on five
continents and six rivers (the Dnipro, the Vistula, the Thames, the
Seine, the Tiber, the Nile), 287 records per language:

```text
Brasília leży na południe od Waszyngtonu. Paryż leży na północ od Waszyngtonu.
> Które miasto leży dalej na północ: Paryż czy Brasília?
< Paryż.
> Czy Paryż leży na północ od Brasílii?
< Tak.
```

The grammar's `geography` section gives the sentences and questions.
In them, {city} is a place in the nominative and {city:gen} in another
form, `in` with its preposition («у Варшаві», "w Warszawie" —
Ukrainian «у»/«в» and Polish «w»/«we» are left to the euphony). It also
gives each place in the forms the templates ask, which `nsm.audit`
checks. `nsm.validate` reads every fact back from its sentence and
checks it against the world. It then answers each question from the
facts alone.

`history` (`nsm/core/history.py`) says dated events and asks what
follows from their years. There are two kinds of record:

- **Events.** Three events with their years, in no order. It asks which
  of two came first, how many years passed from the earlier of two to
  the later, and which of the three came last.
- **A life.** The year someone was born (one of the language's names,
  1930–1995) and three events: one before the birth, one after it, and
  a third on either side. It asks which of two came before the birth,
  how many years passed from the birth to the later event, and whether
  the third happened before the birth (yes or no by draw).

The events are 17, from 1492 (Columbus reaches America) to 2002 (euro
cash): inventions (the first telephone call, Benz's patent, the Wright
brothers' flight, the first mobile phone call, the first website), the
ends of the two world wars, independence and constitutions (the United
States, Poland, Spain, Ukraine), penicillin, the first human flight into
space, the Moon landing, the fall of the Berlin Wall. Every year is the
year the event was. Two events of one year (1918, 1991) are never in
one record. Of every three events of three different years, 160 are
drawn, and ten lives per name: 280 records per language.

```text
1991 року Тім Бернерс-Лі запустив перший вебсайт. Іван народився 1936 року. 1876 року Александер Белл здійснив перший телефонний дзвінок. 1989 року впав Берлінський мур.
> Що сталося до народження Івана: падіння Берлінського муру чи перший телефонний дзвінок?
< Перший телефонний дзвінок.
> Скільки років минуло від народження Івана до падіння Берлінського муру?
< 53 роки.
> Чи сталася до народження Івана така подія: запуск першого вебсайту?
< Ні.
```

The grammar's `history` section gives the sentences and the questions.
An event has three phrases: `said`, the clause after the year («упав
Берлінський мур»); `noun`, its name in a question or an answer
(«падіння Берлінського муру»); and `gen`, the form after «від» and «до»
in Ukrainian and «od» and «do» in Polish. The word for years follows
the number by its plural category: «53 роки», «411 років», «21 рік»;
«22 lata», «21 lat». `nsm.audit` checks that every event and category
is there. `nsm.validate` reads every sentence back as an event in any
year from 1000 to 2030 or a birth, and checks each event's year. It
then reads each question back among all the grammar can ask of these
facts and answers it from the years alone.

`program` (`nsm/core/program.py`) writes a short Python program and
asks what it does. Python keywords stay English; the names and the
strings are the record's language, as Python allows («ціна»,
«precio_rebajado», «dni_robocze»). A program is a shape and a domain
from adult life:

- two values and an operation: a price times a quantity, a wage, a
  distance, what is left of a budget, a bill split evenly, eggs left
  over after filling boxes (`%`);
- a value changed step by step: savings, a warehouse's stock, a bank
  balance;
- a branch: a speeding fine, a pass mark, an age limit, enough funds
  for a payment, a hot day. Now and then the value is the limit itself,
  so the answer turns on "not greater";
- a loop that sums a list of payments, stages or shifts;
- a loop over a range: hours to minutes, days to hours;
- a list from the calendar read by its index: the workdays, a quarter's
  months, the seasons;
- a function called once or twice: the area or the perimeter of a
  rectangle, a price after a discount;
- the length of a word, and whether a number is even.

Every answer is what the program does. It is run with its lines and
calls traced, and the answer is:
- what it printed, how many lines, the last line;
- how many times the loop body ran, or how many times the function was
  called;
- at which index the list holds a word;
- why the branch was taken, by the values the condition compared.

A program that computes something from life is also asked what it
computes, answered from its domain. That is about 500 records per
language, the same programs in each:

```text
saldo = 170
precio = 180
if saldo < precio:
    print("saldo insuficiente")
else:
    print("pago aceptado")
> ¿Qué imprime el programa?
< saldo insuficiente
> ¿Por qué el programa imprime «saldo insuficiente»?
< Porque 170 es menor que 180.
```

The grammar's `program` section gives:
- the questions and the `because` frames;
- `names` for the variables and functions, each a valid Python name;
- `says` for the strings printed, and `tasks` for what a domain
  computes;
- `words` whose length is counted.

`nsm.validate` reads each program back from the text, runs it again
and checks every answer against the run.

`words` (`nsm/core/words.py`) asks about the language itself, from
its own data:
- the first and the last letter of each object's word, and how many
  letters it has;
- one and many: «Одна груша, а п'ять? — П'ять груш»;
- whether a word names a thing or an action, for the nouns and for the
  verbs that have an `inf`;
- how many words a sentence of a story has;
- whether a sentence or a story's question is a question.

So the records differ in number from language to language, about 350
each:

```text
> Яка остання літера в слові «лялька»?
< А.
> Один олівець, а два?
< Два олівці.
> Слово «сховати» називає річ чи дію?
< Дію.
> Скільки слів у реченні «У Марічки був ключ»?
< Чотири.
```

A letter is what `str.isalpha` says it is: the apostrophe of «м'яч» is
none, so it has three. A word of a sentence is what stands between
spaces. The sentences are one scene of every scenario, drawn with seeds
of their own, the first plain sentence of three to ten words and the
first question without quotes inside.

`talk` (`nsm/core/talk.py`) takes a scene that ends in a feeling and
does not tell it. A friend who was not there meets the one who felt;
they greet each other, the friend asks how they are and what happened,
and the cause comes in the teller's own words, in the first person. The
friend is glad, or sorry and offers to help where the trouble allows.
An angry teller says with whom: «Я сердита на Олю!» — «Що сталося?» —
«Оля не дала мені морквини». The questions ask it back in the third
person:

```text
Марічка пішла до Лесі.
— Привіт, Марічко! — сказала Леся.
— Привіт! — сказала Марічка. — Як ти?
— Погано.
— Що сталося?
— Я довго шукала ключ, але не знайшла його, — сказала Леся.
— Мені шкода. Давай шукати його разом!
— Дякую! — сказала Леся.
> Хто привітався першим?
< Леся.
> Чому Леся засмутилася?
< Бо Леся не знайшла ключа.
```

(*"Marichka went to Lesia. 'Hi, Marichka!' said Lesia. 'Hi!' said
Marichka. 'How are you?' 'Bad.' 'What happened?' 'I looked for the key
for a long time, but did not find it,' said Lesia. 'I'm sorry. Let's
look for it together!' 'Thank you!' said Lesia. — Who said hello first?
— Lesia. — Why was Lesia upset? — Because Lesia did not find the
key."*) The same talk comes in one of six layouts, drawn per record:
a script (`Леся: Погано.`), a play with the inner state as a stage
direction (`Леся (сумно): Погано.`), prose with dashes as above (quotes
in English), quotations after «сказала:», reported speech («Леся
сказала, що довго шукала ключ, але не знайшла його»; English and Spanish
put it in the pluperfect), and a chat log with times (`[18:05] Леся:
Погано.`) in the part of the day the scene ended in. Each language says
how in the `talk` part of its `grammar.yaml`; the code is shared.

Two more kinds of talk take the same scenes, and a fourth needs none
(`KINDS`: a feeling and a group a third of the time each, an apology
and a request a sixth each). In an **apology**
the one who did the wrong a scene ends in comes and says sorry, the
wrong in the first person and the other in the second; the other
forgives, or not:

```text
Ганна: Привіт, Даниле!
Данило: Привіт, Ганно!
Ганна: Пробач мені, будь ласка. Я не дала тобі яблука.
Данило: Ні, не прощаю.
Ганна: Мені дуже шкода.
> Хто попросив вибачення в Данила?
< Ганна.
> Чому Ганна попросила вибачення в Данила?
< Бо Ганна не дала Данилові яблука.
> Чи правда, що Данило пробачив Ганні?
< Ні.
```

In a **request** one asks, with «будь ласка», for what the other has
(a scene's `ask_for`), and gets it — «Добре. Ось вона» — or hears «Ні.
Я не хочу», which is where DON'T WANT comes into the texts:

```text
Данило пішов до Івана.
— Привіт, Іване! — сказав Данило. — Можна мені жовту цукерку, будь ласка?
— Привіт! — сказав Іван. — Ні. Я не хочу.
— Шкода, — сказав Данило.
> Хто попросив в Івана жовту цукерку?
< Данило.
> Чому Іван не дав Данилові жовтої цукерки?
< Бо Іван не хотів.
```

In a **group** talk (`nsm/core/group.py`) three or four children come
out to play and choose a game: ball, dolls or hide-and-seek. One
proposes, and each line moves the group. All agree; or one does not
want that game and offers another, then gives in when all the others
want the first — or goes home; or someone proposes both, one after the
other; or the group sees a child standing alone and calls them in:

```text
Андрій, Оля й Софія вийшли погратися.
— А давайте грати в хованки! — сказав Андрій.
— Так, давайте! — сказала Оля.
— Я не хочу грати в хованки, — сказала Софія. — Давайте краще грати в ляльки!
— А ми хочемо грати в хованки, — сказав Андрій.
— Добре, я теж буду грати в хованки, — сказала Софія.
> Хто запропонував грати в хованки?
< Андрій.
> Хто не хотів грати в хованки?
< Софія.
> Чому Софія передумала?
< Бо всі інші хотіли грати в хованки.
> Чи правда, що діти грали в м'яч?
< Ні.
```

The questions ask about these dynamics: who proposed, who agreed
first, who did not want it, who changed her mind or went home and why,
who was alone and who called them, whether all the children played.
`nsm.validate` replays the lines to check each answer. A game is a slot
of its own (`{game:inf}` «грати в м'яч», "play ball", «zagrać w piłkę»,
from the grammar's `games`), and a word about several children agrees
with all of them: «Andrzej, Oliwia, Grażyna i Piotr wyszli się bawić»
with a boy among them, «wyszły» if all are girls; «ven a jugar con
nosotras».

## 6. How it works

### Three parts that do not mix

| Part | Knows | Does not know |
|---|---|---|
| `nsm/core` — content and mechanics | actions, scenarios, world state, questions, rendering rules | any particular language |
| `nsm/langs/<code>` — words | the words of one language and its grammar templates | scenes |
| `nsm/lexicon` — the Ukrainian layered dictionary | primes, molecules, all word forms, closure | scenes |

They meet only in `nsm/__main__.py`. A new language is four data files,
not code.

### Actions and scenarios are data

A plot is not written in Python. An action says what it needs and what
it changes:

```yaml
- action: hide
  roles: {agent: person, patient: thing, other: person}
  requires: [[at, patient, agent]]             # the thing must be with the one who hides it
  add: [[hidden, patient], [not_knows, other, patient], [knows_where, agent, patient]]
  say: hide
  entails:                                     # what follows from it
    - {pred: cannot_see, link: so, args: {experiencer: other, stimulus: patient}}
    - {pred: not_know_where, args: {experiencer: other, theme: patient}}
```

A scenario is an initial world state and a sequence of actions:

```yaml
- scenario: hide_find
  needs: [hide, search, find]
  people: [A, B]
  things: {X: thing_or_food}
  start: [[at, X, A], [wants, B, X], [near, B]]
  vary: [{on: [far, B], off: [near, B]}]
  steps:
    - {action: hide, agent: A, patient: X, other: B}
    - {action: move_near, agent: B, other: A}
    - {action: search, agent: B, patient: X}
    - {action: find, agent: B, patient: X}
```

The world checks the preconditions of every step: a step whose
precondition does not hold simply does not happen. Sentences with "so"
and "after this" come from `entails`. A feeling that follows may name a
cause of its own: the searcher is surprised not because they searched,
but because of what they thought —
`{pred: feel_surprised, args: {experiencer: agent}, because: think_spot}`.

**Questions are derived from the state**, so they are always true:
"where" reads the final `at`, or follows the spots outward for what lies
somewhere («У коробці під ліжком»), "why" takes the cause the action declared
in its `because` field (a feeling's own cause first: «Чому Софія
здивувалася? — Бо Софія думала, що книжка досі вдома»), "who" is the performer of the first action, "is
it true that" checks knowledge and belief facts — knowledge as the text
last put it or the other way round ("Is it true that Anna does not know
where the egg is? — No."), at random, so "yes" is no better a guess
than "no" — "what does X feel"
reads the last `feel_good`, `feel_bad` or `feel_angry` ("Angry." in
English, "bad" in the others; surprise is neither good nor bad and is
not asked), unless someone did something to
that person after it (told where the thing is after «засмутилася», she
may not be sad any more); a happy ending is asked about in 60% of the
stories, so "happy" is no better a guess than "sad" — "how many" reads
the final amounts of whoever the story changed, and "who has more"
compares two holders (equal amounts have an answer too: «Порівну», "They have the same
number"). "What is on the shelf" goes the other way, from a place to the
one thing right on, in or under it. "Is it true that the ball is under
the bed" asks about a thing's own spot or about one it is not at: the
same place with another relation first, never a place the thing lies on
through its box. Where nothing can be claimed falsely (everything in
one bag), it is not asked, rather than asked with "yes". A true one
replaces a one-step "where" and a "what is there" about the same spot,
which would say the same. For things told apart by a trait, "which one
does X have", "what colour is it" and "who has the bigger one" read who holds what.
"Who had it at first" asks about any thing that changed hands, and its
answer is often not the one "where is it" gives. "What happened after
that" names an event and asks for the next one by when it happened. It
is always asked where the text tells that event somewhere other than
right after, so the time words answer it and the order of sentences
would not. Elsewhere it is asked in about a quarter of the stories.

```text
В Івана була квітка. Софія довго шукала її. До того Іван сховав її, тож
Софія не бачила її й не знала, де квітка. Але вона знайшла її.
...
> Софія довго шукала квітку. Що було потім?
< Софія знайшла квітку.
```

Some questions have no answer in the text, and say so: «Невідомо»,
"We don't know". A story with no time word at all may be asked "when"
about something that happened, and a thing that comes in colours but
whose colour is never said may be asked "what colour":

```text
Груша була в Олі. Тарас дуже хотів її. Оля залишила її вдома й пішла.
Тарас узяв грушу.
> Де груша?
< У Тараса.
> Хто залишив грушу вдома?
< Оля.
> У кого спочатку була груша?
< В Олі.
> Якого кольору груша?
< Невідомо.
```

Without these, every question has its answer in the text, and nothing
teaches where the text ends. They are asked now and then, less often
than the same questions are answered from the text, so «Невідомо» is
never the safe guess. The draw is the scene's own, so it does not change
the scenes that follow.

**Counting.** A countable object (`countable` in `objects.yaml`) has
amounts besides facts. `numbers` draws them per scene, a bound may use
an earlier number; `count` in `start` gives one, and `move` in an action
hands a step's `amount` from one holder to another, from nowhere (found)
or to nowhere (eaten):

```yaml
- action: give_n
  roles: {agent: person, recipient: person, patient: countable}
  forbids: [[at, patient, recipient]]
  move: {what: patient, from: agent, to: recipient}
  say: give_n
  entails:
    - {pred: have_n, link: now, obvious: true, count: [patient, agent], args: {holder: agent, theme: patient}}

- scenario: share
  needs: [give_n]
  people: [A, B]
  things: {X: countable}
  numbers: {N: [2, 10], M: [1, N-1]}       # M < N: nobody is left with none
  start: [[count, X, A, N]]
  opening:
    - {pred: have_n, args: {holder: A, theme: X}, count: [X, A]}
  steps:
    - {action: give_n, agent: A, recipient: B, patient: X, amount: M}
```

The result of a move is `obvious`, so half of the texts leave it out
and the question needs the arithmetic:

```text
Марічка мала вісім слив. З'їла дві сливи.
> Скільки слив у Марічки?
< Шість слив.
```

**Space.** A thing can lie in, on or under another: `[spot, X, rel, P]`.
An object's classes say which relations it affords (a box `in` and `on`,
a shelf only `on`, a bed `on` and `under`), and `relations` draws one per
scene, so the same scenario says «під ліжком» in one text and «на
полиці» in another. `_` in a fact matches anyone, so moving a thing
needs no knowledge of where it lay:

```yaml
- action: move_spot
  roles: {agent: person, patient: thing, rel: relation, place: container_or_furniture}
  requires: [[spot, patient, _, _]]
  forbids: [[spot, patient, rel, place]]
  del: [[spot, patient, _, _], [believes_spot, agent, patient, _, _]]
  add: [[spot, patient, rel, place], [believes_spot, agent, patient, rel, place], [knows_where, agent, patient]]
  say: move_spot

- scenario: box_moved
  things: {X: thing_or_food, C: container, P1: furniture, P2: furniture, H: home}
  relations: {R1: P1, R2: P2}           # R1: whatever P1 affords
  start: [[at, X, A], [spot, C, R1, P1], [believes_spot, A, C, R1, P1], [in, A, H], [in, B, H]]
  ...
```

Spots nest, and "where" follows them outward, so the answer may name a
place the text never put the thing in:

```text
Під столом була сумка. У Ганни була слива. Ганна поклала сливу в сумку й
кудись пішла. Данило переніс сумку під ліжко. Коли Ганна повернулася,
вона думала, що сумка досі під столом. Шукала її під столом, але не
знайшла.
> Де слива?
< У сумці під ліжком.
> Чи правда, що сумка під столом?
< Ні.
```

**Properties.** Two of a kind — two balls, two pears — are the same
object told apart by a trait. `objects.yaml` lists the colours each
object comes in (a cucumber is only green, a ball any of six), `X2: X1`
in a scenario casts X2 as the same kind of thing as X1, and `traits`
draws a colour or a size for each, never the same one twice:

```yaml
- scenario: pick_color
  needs: [ask_for, give]
  people: [A, B]
  things: {X1: [thing_or_food, countable, colored], X2: X1}
  traits: {X1: color, X2: color}
  ...
```

The adjective is said at the first mention, and every time while
another of its kind is in the scene. An adjective is a stem and a
declension type in `primes.yaml`; the language's `declension` gives the
ending by gender and case, so eight adjectives need no table of forms:

```text
Ганна мала дві цукерки: зелену й червону. Микола сказав Ганні: «Я хочу
зелену цукерку». Тож Ганна дала йому зелену цукерку. Він дуже зрадів.
> Яка цукерка в Миколи?
< Зелена.
> Яка цукерка в Ганни?
< Червона.
```

**Family and work.** A person may be one of the family or of work,
called by that word as by a name: `cast: {G: [grandmother, grandfather]}`
always makes G one of them, `adult: {A: [mother, father]}` does it in
40% of the scenes and leaves a child otherwise. A role of work has a
man's word and a woman's, and the scene draws one; the pronouns and
the verbs agree with it:

```text
Іван захворів, тому тато повів його до лікарки. Вона оглянула Івана.
Вона дала Іванові таблетку. Іван випив її. Скоро він одужав.
> Чому тато повів Івана до лікарки?
< Бо Іван захворів.
> Чи правда, що Іван здоровий?
< Так.
```

**Rules.** A grown-up says a rule in quotes, the child acts by it,
and "why" is answered by the rule. The rule is then asked as a rule,
in the present — as said or the other way round, by the scene's own
draw, so that «так» is no better a guess than «ні»:

```text
У Ганни була лялька. Оля дуже хотіла її й без дозволу взяла в Ганни
ляльку. Ганна розсердилася на Олю. Вчителька сказала Олі: «Не можна
брати чужі речі без дозволу». Тому Оля віддала Ганні ляльку. Тоді Оля
попросила в Ганни ляльку. Тож Ганна дала Олі ляльку. Оля зраділа.
> Чому Оля віддала Ганні ляльку?
< Бо вчителька сказала Олі: «Не можна брати чужі речі без дозволу».
> Чи правда, що не можна брати чужі речі без дозволу?
< Так.
```

**Time.** Every proposition has a moment, the step it belongs to. A
step may be anchored to a part of the day (`link: morning` says
«Вранці …»), and the day part holds until the next anchor. A step with
`link: before` happens in its place but is told after the step that
follows it, so the text order is not the order of events. Where the
language has a pluperfect, such a step takes it (the verb's `plup`
form, checked by `nsm.audit`): «Before that she had put the key in the
basket», «Antes de eso había puesto la llave en la cesta»; its questions
keep the simple past:

```yaml
- scenario: left_in_the_morning
  steps:
    - {action: put_spot, agent: A, patient: X, rel: R1, place: P1, link: before}
    - {action: leave, agent: A, place: H, link: morning}
    - {action: move_spot, agent: B, patient: X, rel: R2, place: P2}
    - {action: come_back, agent: A, place: H, link: evening}
    ...
```

"When" asks about a step that has its own time word. "What happened
first" is asked only where the text uses time words, and its two options
come in either order, so the answer has to be read from them. When one
person did both, the second option leaves the subject out:

```text
Ключ був в Івана. Вранці Іван пішов. Перед тим поклав ключ у кошик. Оля
перенесла ключ на ліжко. Увечері Іван повернувся й думав, що ключ досі
в кошику. …
> Коли Іван пішов?
< Вранці.
> Що було раніше: Іван пішов чи поклав ключ у кошик?
< Іван поклав ключ у кошик.
> У кого спочатку був ключ?
< В Івана.
```

**Kinds.** `objects.yaml` gives an object its `kind`, and the chain goes
up: a pear is a fruit, a fruit is food; a carrot is a vegetable; a ball
and a doll are toys. Every object is also of the class of each kind
above it, so a scenario can ask for a `fruit`. A step with
`by_kind: [patient]` calls the thing by its kind, and the text never
says which thing that is:

```yaml
- scenario: share_by_kind
  things: {X: fruit, Y: vegetable_or_toy}
  steps:
    - {action: ask_for, agent: B, addressee: A, patient: X, by_kind: [patient]}
    ...
```

So "where is the pear" takes knowing that the pear is the fruit. The
yes/no questions ask the chain outright. A kind is asked only where it
fits one thing in the scene and not another, and "yes" and "no" are
equally likely, so neither the kind word nor the base rate gives the
answer away:

```text
Тарас мав грушу й морквину. Оксана сказала Тарасові: «Я хочу фрукт».
Тож Тарас дав Оксані фрукт. Тепер фрукт був в Оксани. Оксана дуже
зраділа. Оля сказала Тарасові: «Я хочу овоч». Тож Тарас дав Олі овоч. …
> Де груша?
< В Оксани.
> Чи правда, що морквина — це фрукт?
< Ні.
```

A thing called by another word than before is named, never replaced by
a pronoun: «поклав його в сумку» right after «мав морквину й сливу»
would point at a word the reader has not seen.

**Quantifiers.** "All" is said once, of a whole group, and never of the
one thing someone takes out of it. Two groups of the same thing lie in
two boxes, each group of its own colour. Which box the thing comes from
is a branch (`when` on a step), so the first box named is not always the
answer:

```text
У коробці було чотири цукерки, і всі вони були червоні. У сумці було
п'ять цукерок, і всі вони були зелені. Марічка взяла одну цукерку з
коробки.
> Скільки цукерок у коробці?
< Три цукерки.
> Яка цукерка в Марічки?
< Червона.
```

Things of one kind are counted together. Wherever someone holds two
things of one countable kind, the questions ask for the sum: three pears
and two apples are five fruits. A kind that cannot be counted («їжа»,
"food") is not asked:

```text
Peter had two cucumbers and eight carrots. He ate one cucumber. Now he
had one cucumber.
> How many vegetables does Peter have?
< Nine vegetables.
```

The same person doing the same thing twice in a row is one sentence with
one verb: «Тарас мав два яблука й вісім слив», not «… й мав вісім слив».
A verb agrees with a counted subject where the language asks for it:
«W pudełku były cztery cukierki», «było pięć cukierków».

### Packs: switched on separately

Each pack is a file `nsm/core/packs/<name>.yaml` with actions and
scenarios. A scenario declares `needs`; if no loaded pack provides one of
those actions, the scenario silently drops out. Packs therefore do not
depend on each other.

| Pack | New words | Scenarios | What it adds |
|---|---|---|---|
| `base` | — | 5 | possession, request, search, fear |
| `exchange` | **0** | 4 | exchange and return; two things in a scene; continuations of base stories |
| `belief` | **2** (`lie`, `surprised`) | 5 | knowledge, truth and lies; witness and messenger |
| `motion` | **1** (`take`) | 2 | a thing belongs to no one — you have to get it yourself |
| `places` | **3** (`put`, `come_back`, `surprised`) | 3 | a thing lies in a place; an outdated belief about the world |
| `persistence` | **0** | 3 | it did not work — try again; a friend steps in; two want the same |
| `plurality` | **1** (`people`) | 1 | comparing amounts as a conclusion |
| `hearing` | **2** (`hear`, `not_hear`) | 3 | hearing as a source of knowledge; whoever was far did not hear |
| `deal` | **1** (`angry`) | 3 | the condition "if you…, I…": exchange, refusal, broken promise |
| `ability` | **2** (`high`, `can_do`) | 2 | the limit of one's own ability and asking for help |
| `counting` | numerals 1–10; uk `have`, `eat_up` | 8 | how many: add, take away, compare, give half — the answer is often left to compute |
| `space` | **3** (`place`, `move_over`, `surprised`) + in / on / under | 4 | containers and furniture; nesting; an outdated belief about where a box is |
| `properties` | **8** adjectives: six colours, big, small | 4 | two of a kind told apart by colour or size: which one, what colour, who has the bigger one |
| `time` | **3** time words: morning, evening, before that | 3 | parts of the day; an earlier event told later; when, what happened first |
| `kinds` | **3** kinds: fruit, vegetable, toy; objects doll, carrot | 3 | what a thing is a kind of, transitively; a thing called by its kind |
| `quantifiers` | **1** (`take_from`) + "all", "from" | 4 | what holds for all holds for each; things of one kind counted together |
| `goals` | **0** | 1 | the plot is searched for: a goal, drawn obstacles, the shortest way through other packs' actions |
| `scenes` | **0** | 4 | a place described, nothing happens: where things lie, nested, and two of a kind told apart by colour or size |
| `routines` | **0** | 3 | one person's steps one after another, some told back or spread over the day: what happened after that |
| `needs` | **10**: drink, run, go to bed, sleep, wake up, put on; thirsty, tired, cold, warm; drinks and clothes (water, milk, juice; jacket, hat, sweater) | 5 | hunger, thirst, tiredness and cold, and what takes them away: «Чи правда, що Оля хоче пити?» is answered from the world at the end, said or not |
| `day` | **6**: wash the face and the hands, brush the teeth, get dressed, have breakfast, have dinner (or eat a pear for them); the next morning | 7 | the day's routine in order and by part of the day; a morning that begins hungry or cold, and the routine takes it away |
| `family` | **7**: mother, father, grandmother, grandfather; brother, sister; wake someone up | 4 | mother, father, grandmother and grandfather as people of the scene, called by their role word; brother and sister; a visit to grandmother, a gift to grandfather, a parent who wakes a child. Scenarios of other packs (`give_eat`, `come_and_ask`, `give_drink`, `high_thing`) cast a parent or a grandparent as the adult in some of their scenes |
| `work` | **21**: doctor, teacher, cook, driver; ill, well, get well, examine, take someone to, a pill, take a pill; can (know how), teach, read, write, count, draw; make soup, soup; drive someone to; soon | 4 | what each work does for someone: the doctor makes an ill child well, the teacher teaches a child to read, write, count or draw, the cook makes soup for a hungry child, the driver takes a child far away to a grandparent; «Чи правда, що Тарас хворий?» and «…уміє читати?» are read from the world at the end |
| `rules` | **2**: take without asking, give back; must, may and may not in the rule lines | 4 | a grown-up says a rule — you may not take other people's things without asking, wash your hands before you eat, put your toys away — and the child acts by it; "why" is answered by the rule, and the rule is asked as a rule: «Чи правда, що можна брати чужі речі без дозволу? — Ні»; may I have it? — yes, but have dinner first |
| `weather` | **3**: go for a walk, play outside, play at home (with a toy: the instrumental case in uk and pl, «з лялькою», «lalką»); the lines for winter, summer, frost, heat and rain | 3 | the season and the weather outside decide what a child does: dress warmly before a walk in the frost, get thirsty playing in the heat, stay at home in the rain; "why" is answered by the weather or by what the grown-up said, and the season is asked as a law: «Чи правда, що взимку тепло? — Ні» |
| `animals` | **7**: cat, dog, animal; fish and meat, what a pet eats; meow, bark (and «нагодуй», feed, in a quote) | 3 | a pet is a participant of its own, called by its word and never by a name: it gets hungry and meows, wants a walk and barks; the child feeds it, on their own or because a grown-up said «Нагодуй пса», or takes the dog out — in the frost after dressing warmly. «Чи правда, що кіт хоче їсти?» is read from the world at the end, as for a person |
| `life` | **8**: very old, love, die, be very sad; seed, plant, water, grow out of (and «пам'ятатимемо», remember, in a quote) | 2 | life ends and begins, told plainly and calmly: a grandparent was very old and died, the child was very sad, and a parent said «Ми завжди пам'ятатимемо дідуся»; a child planted a seed and watered it, so a flower of some colour grew out of it. 'Why was she sad?' is answered by the death, 'why did the flower grow?' by the watering |
| `matter` | **12**: icicle, snowball, puddle, kettle, pot; bring home, melt and turn into water, freeze, see, put on the stove, boil, step away (and steam, «гарячий», hot, in lines and quotes) | 3 | water and its states: an icicle or a snowball brought home melts in the warm, a puddle freezes on a very cold night, water boils in a kettle or a pot on the stove and steam comes out — careful, it is hot. A grown-up says the general rule, and the rule is asked as a rule, like the rules of the `explain` records: «Чи правда, що коли тепло, лід і сніг тануть? — Так» |
| `physics` | **16**: glass, jar, bottle, pebble, stick, twig; carry, drop, fall, break, lift, throw into the water, sink, float; heavy, light (and the floor, the river, glass, stone and wood in lines and quotes) | 2 | what falls breaks, what is heavy sinks: a glass (a jar, a bottle) a child drops falls on the floor and breaks; by the river a child lifts a heavy pebble and throws it into the water, so it sinks, then a light stick that floats. A grown-up says the rule, and it is asked as a rule: «Чи правда, що камінь тоне, а дерево плаває? — Так» |
| `shop` | **8**: shop, seller (a man's word and a woman's), coin; go to the shop, buy, cost, pay, sell | 1 | money and buying: a child comes to a shop with some coins and wants to buy something, asks the seller how much it costs, pays the price and the seller sells it. "Why did the seller sell it?" is answered by the payment, and «Скільки монет у Тараса?» takes 5 − 3. The coins are not counted at the seller: a shop has coins of its own, and nobody says how many |
| `holidays` | **22**: birthday, the New Year, give as a present, celebrate, come to visit, stay up until midnight, at midnight; uk carol, Святвечір, Великдень, писанка, paint an egg; pl Wigilia, imieniny, the first star, share the wafer; es la noche de Reyes, shoes; en Christmas Eve, the Christmas tree, Thanksgiving, be thankful | 9 | days not like the others: a birthday and the New Year in all four languages, and each calendar's own holidays in its language only (`langs`). The gift is one act on every holiday; the step says why it was given, so «Чому Андрій подарував Олі книжку? — Бо Оля святкувала день народження». «Коли мама сказала: «З Новим роком!»? — Опівночі» |

```bash
python -m nsm --packs base,belief --n 100     # two packs only
python -m nsm --n 100                         # all of them
```

**One calendar's scenario.** `langs: [pl]` tells a scenario in those
languages only: Wigilia is a Polish evening, Thanksgiving an American
dinner. Elsewhere it is not drawn, and the audit does not ask other
languages for its words.

**A step's own cause.** `because:` on a step overrides the action's: the
same gift answers «Чому?» with the birthday in one scenario and with the
name day in another.

**Composition.** A scenario may declare `after: <other scenario>`: the
end of that one becomes the start of this one, the participants are
shared, and an opening that has already been said is not repeated.
Existing parts give longer stories without a single new word.

**A third participant.** Roles in a scenario are arbitrary, so
`people: [A, B, C]` opens up a witness, a messenger, and someone to turn
to after a refusal.

**Belief versus reality.** A scenario with a false belief gets its own
question: the text says "Olena thought the thing was in this house", and
the question checks whether that was really so — "Is it true that the
thing is in this house? — No." This pair is what separates tracking the
state of the world from tracking someone's belief about it. A second
question asks about where the thing really is, the two in either order,
so neither the place they thought of nor the first question gives the
answer away; "where is it" is then not asked, the second question says
the same:

```text
John had a key that Helen wanted. John left it at home and went out.
Helen took the key. When John came back, he thought that the key was
still at home and looked for it there, but he did not find it.
...
> Is it true that Helen has the key?
< Yes.
> Is it true that the key is at home?
< No.
```

**False belief.** The `places` pack gives what the corpus is built for:
a person puts a thing down and leaves, another takes it, the first comes
back and looks where they left it. The model has to track not only the
world but also **whose picture of it is outdated** — without any lie,
by the order of events alone. "Leave" needs no word of its own: it is a
motion verb plus "from here".

**Branches.** `vary` switches a fact on at random, or several at once
(`on: [[wants, B, Y], [wants, C, X]]`: who wants what swaps as a whole),
and a step whose precondition then fails does not happen. A step, like
an opening line, may also name the fact it needs (`when: [from, C1]`).
One scenario gives several different texts without new words.

**Goals.** A scenario may give a `goal` instead of `steps`: facts the
story must end with (`goal: [[at, X, B]]`, B has the thing). `one_of`
draws one of several starts (the thing is with A, or it lies up high),
`vary` adds obstacles (B is far away, A is not kind, A has a friend),
and `nsm/core/goals.py` searches the actions named in `needs`
breadth-first for the shortest plot from that start to the goal.
Equally short plots come out in turn, so a refusal is followed by «Потім
вона довго думала» one time and by a friend's «Дай йому…» another. The
opening says only what the plot turns on: no «Оксана була добра» when
nobody asks Oksana for anything. `get_it` gives 12 plot shapes, from
two steps (asked, given) to eight; this one has seven:

```text
Огірок був високо. Микола був близько й не був добрий. Андрій був другом
Миколи. Марічка дуже хотіла огірок, але не могла дістати його. Вона дуже
засмутилася й сказала Миколі: «Я хочу огірок». Микола міг дістати його й
узяв. Тепер огірок був у Миколи. Але Микола не дав Марічці огірка. Андрій
сказав Миколі: «Дай Марічці огірок». Тож Микола дав їй огірок. Тепер у
неї був огірок. Вона зраділа.
```

The search knows facts, not amounts, so counting scenarios keep their
fixed steps. `nsm.validate` checks that every start a goal scenario can
draw has a plot, and that no plot has a dead step.

**Needs of the body.** Hungry, thirsty, tired and cold are facts of
the world like `wants` (`story.BODY`). An opening line says one, an
action brings it (ran for a long time → tired) or takes it away
(drank, slept, put on a sweater). «Is it true that she is thirsty»
asks about a need the text has said and is answered from the world at
the end, so the answer holds when the text leaves «now she was not
thirsty» unsaid. The `day` pack puts the same needs into the day's
routine:

```text
Шапка була в Марічки. Вранці вона прокинулася. Їй було холодно, тож
вона одягнула шапку. Тепер їй було тепло. Тоді вона поснідала.
> Чому Марічка одягнула шапку?
< Бо Марічці було холодно.
> Чи правда, що Марічці тепло?
< Так.
```

### Rendering

`nsm/core/realize.py` turns a scene into text using the language's
`grammar.yaml`: a template per predicate (a list means variants; a
question about a fact reuses the variant the story told it with, in
question order where the language has one: "Why did Grace not find
it?", «¿Cuándo volvió Andrés?» — `ask` in the grammar), gender and case
agreement, subject drop where the language allows it, and
pronoun rules — one pronoun per sentence, preferably the object; a
pronoun in one sentence stays bound to its hero in the next; a subject
that goes on competes only with its last sentence, and nobody who could
not do what the verb says («Він зрадів» is no key) is a rival; a person is
named before being referred to (see principles 10–13).

On top of that sits a small discourse layer (principles 14–16). The
`link` a proposition carries decides how it meets the previous one:

| Device | Grammar key | Ukrainian | English |
|---|---|---|---|
| same subject, subject left out | `join_and` | «залишив його вдома й пішов» | "left it at home and went away" |
| contrast | `join_but` | «шукав його там, але не знайшов» | "looked for it there, but did not find it" |
| consequence, cause | `join_so`, `join_because` | «…, тому не бачив його» | "…, so he could not see it" |
| brief event first | `when` | «Коли Тарас повернувся, він думав…» | "When Taras came back, he thought…" |
| about the noun just said | `rel_<pred>`, `join_rel` | «був м'яч, який хотів Данило» | "had a ball that Danylo wanted" |
| opening a sentence | `link_<x>`, `link_<x>_state` | «Потім…», «Тепер…», «Нарешті…» | "Then…", "Now…", "Finally…" |

A consequence marked `obvious` in a pack is said only half of the time,
and never joined to its own action by "and" ("She took the pear. Now
she had it", not "She took the pear and had it"); a sentence says a noun
once ("Peter took the key. He put the key on the shelf", not "took the
key and put the key on the shelf"), while the same verb twice is said
once: "had five cucumbers and five carrots"; a relative clause takes a
variant that does not repeat a word of its main clause: «дуже хотів
ключ, який хотіла Оксана», not «…, який дуже хотіла Оксана», and any
template's variant does the same with the sentence before, which comes
before variety: «Він дуже зрадів, але не дав Оксані груші. Оксана
розсердилася на нього», not «Оксана дуже розсердилася»; an `opt` object is left out of a joined clause; a place word with a
`there` form becomes «там» on its second mention. Spanish clitics
(«se la dio») are pronoun cases `cl*` with their own slot before the
verb; a pronoun after a preposition is the case `objp` («розсердилася
на неї», «rozzłościła się na nią»); an English first mention in a
negative clause (`{patient:obj:not}`) takes the noun's `first_not`:
"did not give me any bread", not "some bread"; a Polish weak pronoun that would end a clause moves before its
verb by an `order` rewrite of the finished text: «Michał go nie widział»,
«długo go szukał». Two flags tune subjects per language: `subject_pronouns` (Spanish
and Polish drop the subject rather than say «él», «on») and
`when_pronoun` (whether the main clause after «when» names the subject
with a pronoun).

Numbers are grammar too. `numerals` gives 1–10 in every gender and case
a language has («одна / одну / одне», «jeden / jedną / jedno», «un /
una»), and `counted` says which form of the noun a number takes: in
Ukrainian and Polish the slot's own case for 1, `pl` from 2, `genpl`
from 5 («одна груша, дві груші, п'ять груш»). Slot modifiers say a
prop's count: `num` («дві груші»), `more` («ще дві груші», "two more
pears", «dos peras más») and `kind` — the noun alone, for «Скільки
груш…?». None of them ever becomes a pronoun.

Prepositions of place are grammar as well. `spots` gives a frame per
relation: `at` for where a thing is, `to` for where it goes, each naming
the case its noun takes — «під {ins}» and «під {obj}» in Ukrainian
(«під ліжком», «під ліжко»), «do {gen}» in Polish («do pudełka»),
"into {obj}" in English. A slot `{place:at}` says the place with the
preposition of the prop's relation; a template may also have a version
for one relation (`put_spot_in`: Polish «włożyła do pudełka», but
«położyła na półce»).

The same false-belief scene (`--seed 7`), before and after this layer:

```text
Яблуко було в Олі. Ганна хотіла його. Оля поклала яблуко вдома. Оля
пішла звідси. Ганна узяла яблуко. Після цього Оля повернулась. Оля
думала, що яблуко вдома. Шукала яблуко вдома. Тому не знайшла яблука.

Яблуко було в Олі. Ганна дуже хотіла його. Оля залишила його вдома й
кудись пішла. Ганна взяла яблуко. Згодом Оля повернулася й думала, що
яблуко досі вдома. Шукала його там, але не знайшла.
```

Each language keeps its words separated by kind:

| File | Content |
|---|---|
| `primes.yaml` | base vocabulary: a word for every object of `nsm/core/objects.yaml` (`object: ball`), grouped by semantic class (`thing`, `food`, `home`, `container`, `furniture`), with forms for the templates |
| `molecules.yaml` | action and state words **with usage metadata**: which action they realize (`action`) and which participants they combine with (`combines`) |
| `names.yaml` | people's names with their forms; then mother, father, grandmother and grandfather, and a doctor, a teacher, a cook, a driver and a seller (`role:`), called by their role word as a name: «мама», "Mom", «la abuela»; a role of work has a man's word and a woman's, «лікар» and «лікарка» |
| `grammar.yaml` | pronouns, templates, connectors, questions and answers — no content words |

```yaml
- key: hide
  action: hide                                     # which action it realizes
  combines: "agent: person, patient: thing|food"   # what it combines with
  forms:
    past: {m: сховав, f: сховала}
```

This is how the generator knows that one can hide a thing or food, but
eat only food.

### The Ukrainian layered dictionary

`nsm/lexicon/words.yaml` holds one block per word with its kind
(`prime` / `molecule` / `function` / `name` / `phrase`), layer, semantic
classes, definition and full paradigm. It is built from
`nsm/lexicon/sources/` and the VESUM morphological dictionary by
`python -m nsm.lexicon.build`.

```yaml
- lemma: людина
  kind: prime
  prime: SOMEONE
  classes: [person]
  forms:
    f.nom: людина
    f.gen: людини
    f.dat: людині
```

```python
from nsm.lexicon.model import Lexicon
lex = Lexicon.load()
lex.check("Хтось хоче щось зробити.", layer=0)   # [] — closed
lex["людина"].form("dat")                        # «людині» — gender is known
lex["робити"].agree("f", "past")                 # «робила»
lex.of_class("thing")                            # words for things one can hold
```

`Lexicon` keeps a form → lemmas index, so the closure check needs no
lemmatizer. Current content: 92 prime exponents (the 65 primes with
their allolexes), 18 molecules in two layers, 83 function words, 13
names, 7 phrases — 2,023 word forms in total (`python -m nsm.lexicon.closure --stats`).

### Usage examples come from the same machinery

A molecule that names an action of the world (column `action` in
`molecules.tsv`) keeps no ready-made example. Instead the generator
builds a throw-away scenario seeded with exactly that action's
preconditions, runs it and shows the result. Each call draws other
names, so the verb's gender changes; different actions put the object
in different cases; where the aspect allows, the tense changes too,
and the questions follow it («Хто їсть їжу?»). The action's consequences
are added only sometimes, as an optional continuation. An example keeps
to the objects the dictionary can name — «річ», «їжа» rather than
«м'яч» — so the record stays inside the lexicon it teaches.

So the dictionary pattern is **composed of another pattern**: it states
the meaning once and asks the scenes for as many examples as it wants.

```text
> Слово «брехати» значить казати щось і знати, що це не правда.
> Скажи ще щось зі словом «брехати».
< Андрій брехав Данилові. Ганна брехала Миколі.
```

The same move turned `defrule` into data: it used to carry its own copy
of the machinery and a table of two rules; now it works for any
molecule whose action has a consequence.

## 7. Scenario catalogue

| Scenario | Pack | Chain of events |
|---|---|---|
| `hide_find` | base | hid → cannot be seen → does not know → searches → found → knows |
| `give_eat` | base | hunger → (came near) → request → gift → ate |
| `refusal` | base | the same, but the owner is not good → refusal → feels bad |
| `come_and_ask` | base | far → came near → asked → received |
| `fear` | base | alone → thinks of something bad → fear → a friend's words → calm |
| `trade` | exchange | two swap two different things; then what colour each one was |
| `return_thing` | exchange | gave, then asked back and got it |
| `give_then_hide` | exchange | *continues* `come_and_ask`: received the thing and hid it |
| `refused_then_asked_other` | exchange | *continues* `refusal`: refused — went to a third person |
| `learn_where` | belief | one knows, the other does not → told → both know |
| `lying` | belief | hid → lied → searched in the wrong place → did not find → surprised, feels bad |
| `truth_after_lie` | belief | the same, then told the truth → found |
| `witness` | belief | a third saw where it was hidden and told the searcher |
| `messenger` | belief | one told another, who passed it on to a third |
| `fetch` | motion | far and hungry → came near → took → ate |
| `take_and_hide` | motion | took a thing that is no one's → hid it → another searched → found |
| `put_and_take` | places | put it at home and left — another took it |
| `false_belief` | places | **false-belief test**: came back and searches where they left it → surprised, feels bad |
| `false_belief_resolved` | places | the same, then they are told the truth |
| `asked_twice` | persistence | refused → changed their mind → asked again → gave |
| `friend_persuades` | persistence | a friend said "give it to him" — and they gave |
| `rivalry` | persistence | two want the same; the second is too late |
| `more_here` | plurality | many here, few there, so more here |
| `overheard` | hearing | a third was near and heard what was said to someone else |
| `heard_lie` | hearing | a third heard the lie — and searches in the wrong place with the deceived |
| `did_not_hear` | hearing | was far → did not hear → came near, asked again, learned |
| `deal_done` | deal | "if you give me…" → agreement → both gave, both feel good |
| `deal_refused` | deal | the same, but the answer is "No" |
| `deal_broken` | deal | agreed, took their part — and did not give what was promised → the other is angry with them |
| `high_thing` | ability | the thing is high: could not reach it, asked, the other could |
| `high_thing_alone` | ability | nobody around — never reached it |
| `room` | scenes | a box on the shelf, a ball in the box, a pear under the chair: where is the ball («У коробці на полиці»), what is on the shelf |
| `on_and_under` | scenes | one thing on the table, another under it: is it true that the key is on the table |
| `colors_apart` | scenes | two of a kind in two places, told apart by colour: where is the red one, what is in the basket |
| `sizes_apart` | scenes | the same by size: where is the big one |
| `tidy_up` | routines | took the apple → put it in the basket → moved the basket onto the shelf |
| `tidy_up_told_back` | routines | the same, the putting told after the moving («Перед тим поклала…»): what happened after taking the apple |
| `two_into_one` | routines | one thing put away in the morning, another in the evening: when, and which first |
| `get_it` | goals | wants a thing; where it is, who is far, who is kind and who has a friend are drawn, and the planner finds the plot: asked → given; refused → thought again or a friend spoke up → given; too high → asked one who can → they took it (and maybe refused first) → gave |
| `share` | counting | had N, gave M: how many are left (N − M) |
| `share_half` | counting | had an even N, gave half — the amount unsaid: N ÷ 2 each, and the same |
| `gift_more` | counting | both have some, one gives the other more: N + M and K − M |
| `eat_some` | counting | had N, ate M |
| `found_more` | counting | had N, found M more |
| `share_then_eat` | counting | gave some, the other ate part of them: two steps |
| `two_gifts` | counting | gave to two people in turn: N − M − K |
| `compare` | counting | two amounts: who has more, or the same |
| `pack_away` | space | put it in a box, moved the box: where the thing is now — nested |
| `moved_while_away` | space | **false-belief test** in space: put under the bed, moved into the bag while away |
| `moved_resolved` | space | the same, then they are told where it is |
| `box_moved` | space | the thing is still in the box, but the box is not where they left it |
| `pick_color` | properties | had two of a kind, gave the one of the asked colour: who has which |
| `pick_size` | properties | the same by size: then who has the bigger one |
| `swap_colors` | properties | each had one, each wanted the other's colour |
| `sort_colors` | properties | two of a kind put in two places: where is the red one |
| `lend_for_a_day` | time | lent in the morning, asked back in the evening: when, and who had it at first |
| `hidden_before` | time | the search is told first, the hiding after it: what happened first |
| `left_in_the_morning` | time | **false-belief test** over a day: put away before leaving in the morning, moved while away, looked for in the evening |
| `sort_by_kind` | kinds | had a fruit and a vegetable (or a toy), put each away by its kind: where is the pear |
| `ask_by_kind` | kinds | asked for "a fruit": which of the two was given |
| `share_by_kind` | kinds | two asked for two kinds: who has the pear now |
| `all_in_the_box` | quantifiers | all in one box are red, all in the other green; took one: which one is it |
| `fruits_in_all` | quantifiers | pears and apples, gave some pears: how many fruits are left |
| `vegetables_in_all` | quantifiers | cucumbers and carrots, ate some: how many vegetables are left |
| `toys_in_all` | quantifiers | balls and dolls, found more: how many toys in all |
| `give_drink` | needs | thirsty → (came near) → asked for a drink → given → drank: is it true that she is thirsty |
| `eat_and_drink` | needs | hungry and thirsty at once → ate the pear → drank the milk |
| `put_on_warm` | needs | cold → put on the jacket she had → warm |
| `ask_warm` | needs | cold → asked for a hat → given, put it on, warm; or refused, still cold |
| `tired_sleep` | needs | ran all evening → tired → went to bed → slept → woke up rested the next morning |
| `morning` | day | woke up → washed → brushed her teeth → got dressed → ate a pear for breakfast: what happened after that |
| `morning_told_back` | day | the same, the dressing told after the breakfast («Перед тим він одягнувся») |
| `evening` | day | ate a carrot for dinner → brushed her teeth → went to bed |
| `whole_day` | day | the morning with its breakfast, then the evening with dinner: when did she have dinner, which came first |
| `hungry_morning` | day | woke up hungry and thirsty → ate → drank |
| `cold_morning` | day | woke up cold → put on the sweater → warm → had breakfast: why did she put it on |
| `wash_before_eating` | day | hungry → washed her hands → ate |
| `visit_grandparent` | family | grandmother had food → the child went to her → she gave it → the child thanked her |
| `give_grandparent` | family | grandfather (or mother) wanted the pear the child had → the child gave it → he thanked the child |
| `siblings_share` | family | «Оксана — сестра Софії»; mother gave one of them N → she gave her sister half: who is whose sister, how many each |
| `wake_child` | family | in the morning father woke the child up → washed → got dressed → had breakfast: who woke her |
| `see_doctor` | work | got ill → so mother took her to the doctor → examined → gave a pill → took it → soon got well: why did mother take her, is she ill |
| `learn_skill` | work | could not read (write, count, draw) → so the teacher taught her → now she can → thanked the teacher: is it true that she can read |
| `cook_soup` | work | hungry → so the cook made soup → gave it to him → ate it → thanked the cook: why did the cook make soup |
| `ride_to_grandparent` | work | grandma had a pear, the child was far away → the driver drove him to grandma's → thanked the driver → grandma gave him the pear |
| `ask_first` | rules | took her toy without asking → she was angry → the teacher said one may not → so he gave it back → asked for it → she gave it to him: why did he give it back, is it true that one may take others' things |
| `wash_rule` | rules | hungry → mother said hands are washed before eating → so he washed them → ate: who told him, is it true that one must |
| `tidy_rule` | rules | had a ball and a doll → father said to put the toys away → so she put both into a box: why, is it true that one must |
| `may_after_dinner` | rules | «Можна мені сливу?» → «Можна, але спочатку повечеряй» → so he had dinner → then got it: why did he have dinner, who asked for it |
| `winter_hat` | weather | winter, cold outside → had a hat and wanted a walk → «Надворі холодно, одягнися тепло» → so she put the hat on and went for a walk: why, who told her to dress warmly, is it true that it is warm in winter |
| `summer_drink` | weather | summer, hot outside → played outside for a long time → so thirsty → asked grandmother for water → then got it and drank: why was she thirsty, is it true that it is cold in summer |
| `rain_home` | weather | it was raining → had a ball and wanted a walk → «Надворі дощ, гуляти не можна» → so played with the ball at home: where is the ball, why, who said one may not go out |
| `feed_cat` | animals | had a cat, it was hungry → so it meowed → she gave it some fish → it ate it: why did the cat meow, who gave it the fish, is it true that the cat is hungry |
| `feed_dog` | animals | had a dog, it was hungry → grandfather said «Нагодуй пса» → so he gave it meat → it ate it: why did he give it meat, who told him to feed the dog |
| `walk_dog` | animals | had a dog that wanted a walk → so it barked → (in winter, in the frost: put on a hat) → took it for a walk → the dog was glad: why did the dog bark, who took it out |
| `grandparent_died` | life | grandmother was very old, he loved her very much → she died → so he was very sad → father said «Ми завжди пам'ятатимемо бабусю»: why was he sad, who died |
| `plant_grows` | life | had a seed → planted it in the ground → watered it → so a red flower grew out of it → was glad: why did the flower grow, who planted the seed, what colour is the flower |
| `icicle_melts` | matter | cold outside → brought an icicle (a snowball) home → it was warm at home, so it melted and turned into water → grandmother said «Коли тепло, лід і сніг тануть»: why did it melt, who brought it, is it true that ice and snow melt when it is warm |
| `puddle_freezes` | matter | a puddle near the house → it was very cold at night, so the puddle froze → the next morning she saw ice on it → father said «Коли холодно, вода стає льодом»: why did it freeze, when did she see the ice, is it true that water turns into ice when it is warm |
| `kettle_boils` | matter | mother put the kettle (a pot) on the stove → so the water boiled, steam came out → «Обережно, чайник гарячий!» → he stepped away from the stove: why did the water boil, who put the kettle on, is it true that one may touch hot things |
| `glass_breaks` | physics | was carrying a glass (a jar, a bottle), but dropped it → it fell on the floor, so it broke → grandmother said «Скло легко б'ється»: why did it break, who was carrying it, is it true that glass does not break |
| `float_sink` | physics | by the river → lifted a pebble, it was heavy → threw it into the water, so it sank → then lifted a stick (a twig), it was light → threw it in, but it floated → grandfather said «Камінь тоне, а дерево плаває»: why did the pebble sink, who lifted it, is it true that a stone floats and wood sinks |
| `buy_thing` | shop | came to the shop with five coins, wanted to buy a pear → asked the seller how much the pear cost → «…коштує три монети» → paid three coins, so the seller sold her the pear → (now she had two coins) → thanked the seller: why did the seller sell it, who asked the price, how many coins does she have |
| `birthday` | holidays | celebrated her birthday, so Andrew gave her a book → she was glad and thanked him → then Anna came to visit and gave her a cup → thanked her: why did Andrew give her the book, who gave it, where is it |
| `new_year` | holidays | New Year's Eve; wanted to see the New Year in, so stayed up until midnight → at midnight Mom said «З Новим роком!» → «І тебе з Новим роком, мамо!» → then went to bed: why did he stay up, when did Mom say it |
| `christmas_carols` | holidays (uk) | Святвечір → went carolling to grandma → sang her a carol, so she gave him a pear → thanked her: why did she give him the pear, who went carolling |
| `easter_egg` | holidays (uk) | Великдень; wanted to make a pysanka, so painted an egg → gave it to grandpa → he thanked her: why did she paint the egg, where is the egg |
| `wigilia` | holidays (pl) | Wigilia; waited for the first star → at last saw it, so Mom shared the wafer with her → «Wesołych Świąt!» → «Wesołych Świąt, mamo!»: why did Mom share the wafer, who saw the star |
| `name_day` | holidays (pl) | had her name day, so Michał gave her a book → thanked him → Maria came to visit and gave her a cup → thanked her: why did Michał give her the book |
| `reyes` | holidays (es) | la noche de Reyes → in the evening left her shoes by the door and went to bed → the next morning found a ball by them, a gift of the Three Kings → was glad: when did she find it, where is the ball |
| `christmas_present` | holidays (en) | Christmas Eve → in the evening Grandpa left a book under the Christmas tree → then she went to bed → the next morning found it and was glad → thanked Grandpa: who left the book, when did she find it |
| `thanksgiving` | holidays (en) | Thanksgiving → came to Grandma's for dinner → so Grandma asked “What are you thankful for?” → “I am thankful for you, Grandma” → she was glad: why did Grandma ask |

Whoever searches in the wrong place — every false-belief test, `lying`,
`heard_lie` — is surprised before they are sad, and "why" asks what
they thought: «Чому Петро здивувався? — Бо Петро думав, що ключ досі на
полиці».

## 8. Quality checks

Whatever a machine can check is checked by a machine (principle 5):

```bash
python -m nsm.audit                           # every form the templates need, every scenario told, per language
python -m nsm.validate                        # meaningless steps and sentences, all scenarios
python -m nsm.lexicon.closure --audit         # allowed words without a paradigm
python -m nsm.lexicon.closure --layer 1 "Тварина — це щось живе."
python -m nsm.lexicon.defrule --n 3 --check
python -m nsm.concepts --audit                # concept cards: closure, levels, coupling
python -m unittest nsm.concepts.test_concepts # …and docs/concepts.md is up to date
```

`nsm.validate` rules — each one appeared after a real flaw in the
output. They catch meaninglessness, not style; style is the job of the
realizer (principles 14–16) and of reading the output (principle 11):

| Rule | Catches |
|---|---|
| `dead-step` | a step whose effects nothing later needs |
| `dead-fact` | an opening fact nobody reads or says |
| `goal` | a goal scenario's start from which no plot reaches the goal, or a plot with a dead step |
| `held` | an action that takes a thing from someone without requiring that they have it |
| `repeat` | two sentences in a row with the same predicate and participants |
| `early-pronoun` | a person appears as a pronoun before being named (a line about no one, "It was winter", holds no pronoun) |
| `unfilled-slot` | a template slot left empty |
| `short-sentence` | a one-word sentence — a participant went missing |
| `same-sentence` | the same sentence twice in one text |
| `count` | a stated amount, in someone's hands or in a box, or a "how many" / "who has more" answer that does not follow from the moves before it, replayed from the text alone; a "how many fruits" that is not the sum of every fruit; a number outside 1–10 |
| `space` | a "where" chain, a "what is there" or an "is it there" answer that does not follow from where the text put things, or a "where — Helen has it" or "is it true that Helen has it" answer that does not follow from who took or gave what; an "is it there" "no" about a place the thing lies on inside its box; a "still there" about a spot the text never gave; a failed search where the thing does lie |
| `know` | an "is it true that she (does not) know where it is" answer other than the last thing the text says about whether she knows |
| `trait` | two of a kind not told apart (no trait, or the same one); a trait the text never says; a "which one" or "who has the bigger one" answer that does not follow from who has what; "what colour" answered "we don't know" where the text says it |
| `time` | the evening before the morning (the next morning comes after it); a "when" answer other than the time word the text said ("we don't know" if it said none); a "what happened first" answer that does not follow from the time words (a step told with "before that" happened before the one told just before it); a "what happened after that" answer other than the next event by those words; a "who had it at first" answer other than the first holder the text names |
| `need` | an "is it true that she is thirsty" (hungry, tired, cold, warm, ill, can read) answer other than what the text gives: a line that says a need sets it, an action that brings or takes it away changes it whether the text says so or not, in the order things happened; a need asked that the text never says |
| `words` | a word record whose answer does not follow from the word or sentence it quotes, read from the question alone: a letter, a count of letters or words, a noun or a verb, the mark a sentence ends with; a «one and many» whose noun is not in the form the number takes |
| `clock` | a clock record whose times and hours, read back from its words, are not the question's, or whose answer is not what a dial of half hours gives |
| `calendar` | a calendar record whose days, months and seasons, read back from its words, are not the question's, or whose answer is not what a week of seven days, a year of twelve months and four seasons of three give |
| `explain` | an explanation sentence that is no general rule, or a "why", "is it true" or "when" answer that does not follow from the rules the text says: "why" by two of them, from a time to a state to an effect; "is it true" by them and the opposites (cold and warm, dark and light); "when" by the state the effect needs |
| `science` | a science sentence that is no fact or rule of `core/science.py`, or a "why", "is it true" or "what of" answer that does not follow from what the text says: "why" by the thing's fact and the rule, "is it true" by a rule or its opposite (what floats does not sink), "what of" by the thing's material |
| `measure` | a comparison that is not so in life (a pencil heavier than a book), a shape said otherwise than it is, or a "which is heavier", "the heaviest", "is it true", "how many corners" or "which shape" answer that does not follow from what the text says, going on from one comparison to the next |
| `geography` | a sentence that is no capital, continent, language, direction or river the grammar can say, or is not so in the world; an answer that does not follow from what the text says: a city's continent and language through its country, a direction from one city to the next, a river's country through the capital it flows through |
| `history` | a sentence that is no event or birth the grammar can say, or an event in a year it was not; an answer that does not follow from the years the text says: which came first or last, how many years from one to another, what came before the birth, whether an event did |
| `program` | a program that does not run or binds a name that is not the language's, or an answer that is not what the program does when run again from the text: what it prints, how many lines, the last one, how many times a line runs or a function is called, a word's index in a list, why a branch is taken; or what it computes, by the domain its names belong to |
| `arithmetic` | an arithmetic record whose numbers, read back from its words (the longest phrase first: «тридцять один» is 31), are not the sum's, or whose answer is not what the operation gives, is above 100 (things: above 10), or for even and odd is not the word the number calls for |
| `talk` | a talk with an unfilled slot or one speaker twice in a row; a friend who was in the scene; one who says sorry for a wrong they did not do; a teller who names themselves instead of saying «я», or the one spoken to instead of «ти»; a "who said hello first", "who said sorry", "who asked", "how does she feel", "why" or yes-no answer the talk does not give; a chat clock that goes back or leaves the part of the day; in a group talk, an answer its lines do not replay to (who proposed, agreed first, did not want it, changed her mind or went home and why, was alone, called them, played), a child who says their own name or speaks after going home, an opening that names other children than played together |
| `kind` | a thing called by a kind it is not of, or by a kind another thing of the scene shares («поклала фрукт у кошик» with two fruits in hand); a kind word the text never says, hidden behind a pronoun; an "is it a kind of" answer the chain of kinds does not give |
| `family` | two people of the scene in one family role (two grandmothers); a parent or grandparent with two children who are not said to be brother and sister |
| `law` | an "is it true that one may take other people's things without asking" answer other than the rule the text said ("no" for the rule the other way round), or an "is it true that it is warm in winter" other than the season the text said; a rule asked that the text never says |

The dataset builder also drops records that are not closed over the
lexicon and refuses to write a record with an unfilled slot.

## 9. Status and open questions

Decisions that hold:

* **Scenarios are data, not code.** Actions with their preconditions and
  effects, and the scenarios, live in `nsm/core/packs/*.yaml`. A new
  story is a YAML record; the world itself checks that an action is
  possible.
* **Questions are derived from the state** and cannot contradict the
  text. An action declares its own cause (`because`); otherwise "why"
  would point at the previous sentence rather than the real cause.
* **Scenes are language-neutral.** The same scenario gives agreed text
  in four languages; a new language is four data files.
* **Ukrainian morphology is our own table, not a library.** `pymorphy3`
  is fine for lemmatization, but its form generation is broken
  («людиної» instead of «людини»). The forms come from VESUM.
* **Closure is an exact form match**, without a lemmatizer. It applies
  only to Ukrainian for now, because only Ukrainian has a layered
  dictionary.

Open questions:

* **Spanish and Polish were not written by native speakers.** Structure
  and morphology are checked mechanically, naturalness is not. The most
  likely places for errors: word order with clitic pronouns in Polish,
  `ser`/`estar` and `pretérito`/`imperfecto` in Spanish.
* **There are only 18 molecules, all Ukrainian**, so `defrule`,
  `define`, `name` and `newword` exist only for `uk`. `tiny_nsm_ua/`
  is the path to ~300, but the pilot with a 20B model gave weak
  definitions — a stronger model is needed.
* Some scenarios have very little variety (see
  [Generator capacity](#generator-capacity)); the knowledge scenarios
  (messenger, overheard) still repeat «where the thing is» in several
  sentences in a row.
* **Fluency is checked by reading, not by a tool.** LanguageTool and
  similar checkers need Java and a server; the joins, ellipsis and
  euphony rules were tuned on samples of a few hundred stories per
  language. A grammar checker over the whole release is a cheap next
  step.
* **What comes next** — areas beyond the scene world (body, talk,
  groups, routines, seasons, the sky, the life cycle, school basics),
  placed on levels computed from their definitions: the plan in
  [docs/proposals/expansion.md](docs/proposals/expansion.md). The
  concept cards and their pictures are in
  [docs/concepts.md](docs/concepts.md). They show that the scenes speak
  in words of levels 2–4 (things, food, colours, parts of the day). The
  foundation those words stand on — the hand, the ground, the sky, a
  plant, growing — is not said by any scene yet.

## 10. Evaluation plan

Train two architectures of the same size on the same corpus and compare
them with a paired test (McNemar on per-character wins and losses), on
`valid` (the same distribution) and on `probe` (combinations never seen
in training).
Measure bits per character separately on: the answers of `name`
(reducing the new to the known), words introduced for the first time in
context (`newword` with held-out words that never occur in train), and
the rest of the text. The argument is a gap that grows as the data
shrinks: 1/10 and 1/100 of the corpus.

## 11. References

**NSM: primes, molecules, canonical sentences**
* Goddard C., Wierzbicka A. *Words and Meanings.* OUP, 2014 — atoms and molecules: https://academic.oup.com/book/26701/chapter/195503955
* Goddard C. Semantic molecules and semantic complexity. *Review of Cognitive Linguistics* 8(1), 2010: https://benjamins.com/catalog/rcl.8.1.05god
* Goddard C. Minimal English: The Science Behind It. Springer, 2018: https://link.springer.com/chapter/10.1007/978-3-319-62512-6_3
* Goddard C., Wierzbicka A. 150 canonical sentences… (2017) — the MRS version is in `nsm/data/`: https://learnthesewordsfirst.com/tools
* Overview: https://en.wikipedia.org/wiki/Natural_semantic_metalanguage

**Ukrainian morphology**
* VESUM, `brown-uk/dict_uk` (GPL-3.0): https://github.com/brown-uk/dict_uk

**Restricted vocabulary for small models**
* Eldan R., Li Y. TinyStories, 2023: https://arxiv.org/abs/2305.07759
