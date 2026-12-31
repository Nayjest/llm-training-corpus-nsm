# llm-training-corpus-nsm

**A synthetic training corpus for small language models: minimal
vocabulary, maximal structure, no LLM anywhere in the generation.**

Stories are simulated, not written. A scenario runs in a tiny world
model, every step is checked against the world state, and the result is
rendered in **English, French, German, Polish, Spanish and Ukrainian**.
Questions draw their answers from the simulated world. The vocabulary
builds on the semantic primes of Natural Semantic Metalanguage (NSM).
The [release tables](datasets/README.md) give the record and vocabulary
counts for each language.

Pure Python standard library, no dependencies. Ready-made datasets are
in [`datasets/`](datasets/); an optional [web explorer](#explorer-a-web-ui)
browses them.

```text
Erika and the carrot
Ben really wanted a carrot. Erika had it. She left it at home and went
out. Ben took the carrot. Later Erika came back and thought that the
carrot was still at home. She looked for it there, but she did not find
it and was very surprised. Where could the carrot be? Erika was sad.
> For what reason didn't Erika find the carrot?
< Because Ben took the carrot.
> Ben has the carrot, right?
< Yes.
> Do you know how Erika feels?
< Sad.
> And why?
< Because Erika did not find the carrot.
> Ben took the carrot. What happened after that?
< Erika came back.
> And then?
< Erika looked for the carrot at home.
```

The Ukrainian example below follows the same scenario. Both examples
come from the released datasets. Run `python -m nsm --lang uk --types
false_belief --n 1 --print` to draw another one.

```text
Судислав Крип'якевич дуже хотів з'їсти хліб. В Антала Андрущака був
хліб. Антал залишив його вдома й кудись пішов. Судислав узяв хліб. Потім
Антал повернувся. Він думав, що хліб досі вдома. Шукав його там, але не
знайшов. Де ж був хліб? Антал дуже здивувався й засмутився.
> Перекажи текст одним реченням.
< Судислав узяв хліб, а Антал шукав його вдома, але не знайшов.
> Цікаво, чому Антал дуже здивувався?
< Бо Антал думав, що хліб досі вдома.
> Чи хліб удома?
< Ні.
> Підкажи, як почувається Антал.
< Сумує.
> А чому?
< Бо Антал не знайшов хліба.
> Антал повернувся. Що було потім?
< Антал шукав хліб удома.
```

## Contents

1. [Why](#1-why)
1. [Quick start](#2-quick-start)
   - [Explorer: a web UI](#explorer-a-web-ui)
1. [Repository layout](#3-repository-layout)
1. [Datasets](#4-datasets)
1. [Record types](#5-record-types)
1. [How it works](#6-how-it-works)
1. [Quality checks](#7-quality-checks)
1. [Status and open questions](#8-status-and-open-questions)
1. [Evaluation plan](#9-evaluation-plan)
1. [References](#10-references)
1. [License](#11-license)

Development rules live in [PRINCIPLES.md](PRINCIPLES.md). The only part
that needs an LLM — defining new dictionary words — is the separate
add-on [`tiny_nsm_ua/`](tiny_nsm_ua/README.md).

## Documentation

| Page | What it covers |
|---|---|
| [Architecture](docs/architecture.md) | the parts and how they meet, a story from scenario to text, the release, the checks, where the boundaries leak — with diagrams |
| [Extending](docs/extending.md) | how to add a scenario, an action, a pack, a record type, a language, a concept card, and every file each one touches |
| [Datasets](docs/datasets.md) | the files, their size, coverage of packs, objects and primes, generator capacity, `valid` and `probe` |
| [Contrast families](docs/contrast.md) | generate related worlds, check first questions, audit the training budget and score held-out pairs |
| [Record types](docs/records.md) | every record type beyond the stories, with examples |
| [Symbolic](docs/symbolic.md) | the symbolic type in full: its 104 kinds with levels and examples (79 skills and 25 of them in words), step formats, records per kind, streaming fresh records for training, sequence formats and token costs, trainability screen summary, benchmarks |
| [Scenarios and packs](docs/scenarios.md) | actions and scenarios as data, packs, composition, branches, goals |
| [World and questions](docs/questions.md) | how each question is read from the world state: counting, space, traits, family and work, rules, time, kinds, quantifiers |
| [Scenario catalogue](docs/catalogue.md) | every scenario and its chain of events |
| [Rendering](docs/rendering.md) | templates, agreement, pronouns, the discourse layer, numbers, places |
| [Languages and the dictionary](docs/languages.md) | the five files of a language, the Ukrainian layered dictionary, usage examples |
| [Concepts, levels and areas](docs/concepts.md) | concept cards, computed levels, coupled areas, pictures |
| [Verification](docs/verification.md) | `nsm.audit`, `nsm.validate` and its rules, `nsm.guess`, `nsm.check`, the tests |
| [Expansion plan](docs/proposals/expansion.md) | the accepted plan the steps follow: 1–27 done |
| [Retrospective 1](docs/proposals/retrospective-1.md) | step 12: a review of the work by fresh eyes, and what came of it |
| [Retrospective 2](docs/proposals/retrospective-2.md) | step 27: the second review, over steps 13–26, and its order of fixes |
| [Fact engine](docs/proposals/fact-engine.md) | facts and rules as data for geography, science, measure and relation: what was built, and what was not |
| [Concept graph](graph/README.md) | the concept cards as a graph, reasoned over without an LLM; the [.kg language](graph/KG.md) and the [report](graph/REPORT.md) on bAbI, ToMi, ProofWriter, CLUTRR and PlanBench, and rules learnt from examples |
| [Organizations](docs/proposals/organizations.md) | proposed: an organization, an owner, a worker, a customer, a product and a service, a first pack, then the names of companies and brands |
| [Chat](docs/proposals/chat.md) | proposed: a chat template, layouts mixed from the start and a short chat phase, an experiment on the order, and `training.chat` to talk to a model |
| [Chat turns](docs/proposals/chat-turns.md) | accepted, being built: records for the turns the chat-phase models fail on — a bare «Чому?», «А Катя?» and «А хто ще?», arithmetic in digits, and openings with no text |
| [Chat gaps](docs/proposals/chat-gaps.md) | accepted, built in datasets 0.16.0 and 0.17.0: what the 0.13.0 chat models still get wrong — facts in every shape, what the corpus knows about a thing asked with no text, typed input and typos, questions about the chat, steps for two operations and sums in words, and benching chats in real turns |
| [Translation](docs/proposals/translation.md) | accepted, built in datasets 0.18.0: records with two languages — a scene told in one language and translated into another, questions in another language than the text, a language switch in a conversation, and words and meanings across languages, built on the same scene each language draws from one seed |
| [Dialogue](docs/proposals/dialogue.md) | accepted, being built: towards a sane dialogue with the corpus we have: what #431's books would and would not change, and four levers, each with a cheap experiment: many wordings of every question, answering from the text and not the world, one model size up, longer conversations |
| [Formats](docs/proposals/formats.md) | accepted, not built yet: a record type for structured data — Markdown tables, lists and headings, CSV and TSV, JSON, YAML, key: value lines, aligned text and HTML — read, transformed, converted into one another and repaired, every answer computed from rows the generator draws and found again by the validator with the standard library |
| [Graph in the explorer](docs/proposals/explorer-graph.md) | built: the explorer's Graph tab — why an answer is given (or not), where each fact comes from, what if a file or sentence is taken away |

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
python -m nsm --lang uk --types grid --print 2
python -m nsm --lang en --types shape --print 1
python -m nsm --lang pl --types numbers --print 4
python -m nsm --lang en --types logic --print 2
python -m nsm --lang uk --types relation --print 2
python -m nsm --lang es --types sequence --print 4
python -m nsm --lang pl --types mind --print 2
python -m nsm --lang en --types predict --print 4
python -m nsm --lang uk --types steps --print 4
python -m nsm --lang pl --types estimate --print 4
python -m nsm --lang en --types people --print 2
python -m nsm --lang uk --types propername --print 4
python -m nsm --lang uk --types figure --print 2
python -m nsm --lang es --types game --print 2
python -m nsm --lang es --types program --print 3
python -m nsm --lang uk --types words --print 6
python -m nsm --lang en --types spelling --print 6
python -m nsm --lang uk --types symbolic --print 4
python -m nsm --lang uk --types application --print 4
python -m nsm --lang uk --types vocabulary --print 4
python -m nsm --lang uk --types instruct --print 4
python -m nsm --lang uk --types access --each 8 --print
python -m nsm --lang uk --types transfer --each 6 --print
python -m nsm --lang uk --types structured --print 4
python -m nsm --lang pl --types talk --n 3 --print
python -m nsm --lang pl --n 2000              # → nsm/out/corpus-pl.{yaml,txt}
python -m nsm.release                         # rebuild datasets/ (half a minute on 24 cores)
python -m training.chat <run>                 # talk to a trained model, in messages
python -m training.cloud up                   # train the runs of training/cloud.yml on rented GPUs
```

`--n` is the number of scenes in total; `--each K` gives K texts of
every type; `--packs base,belief` limits the scene packs; `--seed` makes
the output reproducible. Without `--print` the corpus is written to
`nsm/out/corpus-<lang>.yaml` (records with metadata) and
`nsm/out/corpus-<lang>.txt` (plain training text).

### Explorer: a web UI

Open **Guide** at `/guide` to trace a story from its rules to a released
record and a benchmark question. **Datasets** remains at `/`. The app
reads the files in this checkout and caches data in memory. Restart it
after changing the data. Its dependencies stay separate from `nsm/`.

```bash
pip install -r explorer/requirements.txt
python -m explorer                            # → http://127.0.0.1:8765 (--port to change)
python -m unittest explorer.test_app          # smoke test of every page
python -m unittest explorer.test_coverage     # check the guide against the repository
```

| Page | What it shows |
|---|---|
| Guide | Release counts and splits, a table of record types by language, examples and a searchable index of local documentation. [Coverage checks](docs/verification.md#explorer-coverage) catch missing links before a release. |
| Release changes | Compare two snapshots or the working copy at `/releases`. Inspect record changes by language and type, concept cards and release notes. Uses the locally available Git history of `datasets/stats.json` on HEAD and origin/main. |
| Concept map | Start at `/dependencies?item=country`. Trace definitions, frames and optional prime mentions in either direction. Fold levels or open a card. |
| Scenario workshop | Edit a standalone scenario at `/learn`, check it in a temporary pack and inspect a generated scene. Drafts appear in the local URL. Download the YAML to keep it. |
| Model answers | At `/answers`, compare saved answers to the same question or continuations of the same prompt. Filter by task, changed text or changed score. Benchmark pairs with different known contexts are excluded. Unverified contexts are flagged. Different benchmark versions can be compared by answer text only. |
| Datasets | Filter `datasets/<lang>/records.yaml` by type, split, word, tag (when records carry `tags`) or text. Record text keeps its lines: a wide line scrolls instead of wrapping. Expand a record to see the messages returned by `nsm.chat`, with tables, boards and code in a monospace block. |
| Books | Search `/books` by author, title or ID. Select a language and collection, compare editions, and read a verified excerpt or a held-out question. The vocabulary index at `/vocabulary` connects exercises to concepts. |
| Bench | Browse the current benchmark version, case and check counts, filter by language and skill, reveal scoring phrases (or the expected block of a `block` item) and find related records. |
| Training | Compare validation and probe accuracy from completed `training/runs/*/run.json` files by configuration and dataset release. |
| Generate | fresh scenes for a seed, scenario or set of packs; the same scene in every chosen language side by side, next to its propositions and questions. `/generate/records` draws any other record type of `kinds.RECORDS` in each language side by side, with `nsm.validate`'s verdict on request |
| Packs | each pack's scenarios (what they `needs`, which languages support them) and actions, as written in the YAML |
| Grammar | every predicate template, question and answer, one row per predicate, one column per language |
| Concepts | Browse primes and cards by level and area in any corpus language. Open a card for its definition, deeper explanations, frames, dependencies and examples. |
| Checks | `nsm.audit`, `nsm.validate` and `closure --audit` on demand |
| Dictionary | a Ukrainian word by any of its forms (with kind/layer badges and its concept page); the closure check of any text at a layer, offending words marked; all words listed by prime group and molecule layer |
| Graph | [`graph/`](graph/README.md), the rule engine and the card graph, as a research bench: a story or question with the template that read each sentence, the proof of each answer as a tree and why a question has no answer; minds as contexts; situations with how a card's score is made and its near misses; every `.kg` file, rule and predicate linked to who makes and uses it; the cards as statements; a lab to compare knowledge sets, run the hand-written stories, find what never fires or does not connect. Every page's URL is the experiment; `?format=json` gives its data |

Books reads `civilization_books/quality/catalog.tsv` and uses the
attribution and sampling tables where available. In a collector's checkout
without that catalog it reads `revision/combined.jsonl`. Catalog-only
entries have no preview. The app verifies the SHA-256 of a text before
showing its opening or a sampled window.

The Concepts page samples scenes once (`nsm.concepts.usage`).
The server starts this work in the background.

## 3. Repository layout

```
llm-training-corpus-nsm/
├── README.md                this file: an overview
├── PRINCIPLES.md            development rules
├── LICENSE, LICENSE-DATA    Apache-2.0 for code, CC BY 4.0 for data and docs
├── THIRD-PARTY.md           files that hold other people's work, and their terms
├── pyproject.toml           package metadata: Python 3.10+, no dependencies; pyflakes for dev
├── .github/workflows/       CI: ci.yml (nsm.ci, nsm.version), output.yml (nsm.diff), full.yml (nsm.check), tag.yml
├── docs/                    the documentation pages (see Documentation above)
│   ├── architecture.md      the parts, the pipeline, the release, the checks, known leaks
│   ├── extending.md         how to add each kind of piece, file by file
│   ├── datasets.md          files, size, coverage, capacity (tables rewritten by nsm.release)
│   ├── records.md           record types beyond the stories, with examples
│   ├── scenarios.md         actions, scenarios and packs as data
│   ├── questions.md         what the world keeps and how questions read it
│   ├── catalogue.md         every scenario and its chain of events
│   ├── rendering.md         from a scene to text
│   ├── languages.md         the files of a language; the Ukrainian dictionary
│   ├── concepts.md          concept cards, levels, areas (tables and pictures by nsm.concepts)
│   ├── verification.md      every check and what it catches
│   ├── img/                 levels.svg, coupling.svg
│   └── proposals/           the expansion plan, the two retrospectives
├── datasets/                generated by python -m nsm.release — do not edit
│   ├── README.md            file formats, size and per-type tables
│   ├── CHANGELOG.md         the versions, the newest first — the one file written by hand
│   ├── stats.json           version, sha256 of every file, sizes, per-type counts, uniqueness curves
│   └── en/ es/ pl/ uk/
│       ├── train.txt        training text, records separated by a blank line
│       ├── valid.txt        held-out records (crc32(text) % 20 == 0)
│       ├── probe.txt        records that show what train never shows
│       ├── records.yaml     every record with type, split, layer, word
│       └── sample.yaml      one record of each type
├── nsm/                     the generator — standard library only
│   ├── __main__.py          entry point: python -m nsm
│   ├── release.py           builds datasets/
│   ├── version.py           the datasets' version, and does a change to them have one of its own
│   ├── check.py             every check before a merge, in parallel
│   ├── ci.py                the quick part of check.py, as CI runs it on every pull request
│   ├── diff.py              what a change does to a fixed sample of the output
│   ├── audit.py             does every language have all the forms it needs
│   ├── validate.py          rules against meaningless text; a checker per record type
│   ├── structured_read.py   the readers of the structured records' formats, apart from the writers
│   ├── structured_check.py  the structured records read back and answered again from the text
│   ├── guess.py             questions a reader could answer without the text
│   ├── coverage.py          what the data covers: packs, objects, NSM primes
│   ├── capacity.py          how many unique stories so many draws give
│   ├── test_docs.py         every example in the docs is the corpus
│   ├── test_release.py      release tables stable under any hash seed
│   ├── test_version.py      the version steps; the committed datasets are their version's bytes
│   ├── test_edges.py        no record starts or ends with a space or a line break
│   ├── test_*.py            36 more: record types, packs, forms, the guess
│   ├── concepts/            CONCEPT CARDS — levels and areas of every meaning
│   │   ├── __init__.py      cards, levels, areas; the concepts each record says (its layer)
│   │   ├── __main__.py      python -m nsm.concepts --audit --draw
│   │   ├── test_concepts.py cards closed and levelled, docs/concepts.md up to date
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
│   │   ├── goals.py         a goal scenario's plot: the shortest way to the goal
│   │   ├── forms.py         presentation forms: a title, a question first, a list, a table
│   │   ├── realize.py       text in a language: templates, agreement, pronouns
│   │   ├── compose.py       how its sentences are put together: rhythm, connectives, clause order
│   │   ├── together.py      a subject's facts in one sentence: «важчий за книжку, але легший за ліжко»
│   │   ├── arithmetic.py    arithmetic records: numbers to 100, + − × ÷, halves, even and odd
│   │   ├── clock.py         clock records: hours later and earlier, half an hour on, hours between
│   │   ├── calendar.py      calendar records: days of the week, months, seasons and their months
│   │   ├── explain.py       explanation records: general rules in the present, why, is it true, when
│   │   ├── science.py       science records: alive or not, made of what, why, is it true
│   │   ├── measure.py       measure records: heavier, longer, the heaviest; the shapes
│   │   ├── geography.py     geography records: capitals, continents, languages, directions, rivers
│   │   ├── history.py       history records: dated events, years between them, before a birth
│   │   ├── grid.py          grid records: points on a grid, their coordinates, a move by so many steps
│   │   ├── shape.py         shape records: a figure or angles drawn on a big grid, what it is, an angle's kind
│   │   ├── numbers.py       number records: powers, roots, fractions and decimals, the number line,
│   │   │                    right triangles, sine, cosine and tangent
│   │   ├── logic.py         logic records: everyone, nobody, some; what follows of a person or of all
│   │   ├── relation.py      relation records: who was born first, how two of a family are related
│   │   ├── sequence.py      sequence records: numbers, letters, symbols by one rule; what comes next, the rule
│   │   ├── mind.py          mind records: who saw and was told what; where one will look, what one thinks another believes, why one was surprised
│   │   ├── episode.py       episodes: a plan and its fallbacks, the ways tried, what would have happened otherwise
│   │   ├── predict.py       prediction records: dominoes, gears, a snail on a wall, a lamp; what a scene comes to
│   │   ├── steps.py         steps records: a job's steps, what must come first, the tool each step takes, two sharing the work
│   │   ├── estimate.py      estimate records: a number rounded; a sum, a price, a trip estimated against the exact value
│   │   ├── people.py        people records: works and ages, languages, where people live, groups, who manages whom, a couple's years, character
│   │   ├── propername.py    proper-name records: which word is the first name, a child's surname, a name in a case, a greeting
│   │   ├── figure.py        figure records: a comparison, a metaphor, a personification, an exaggeration explained
│   │   ├── game.py          game records: tic-tac-toe positions, whose turn, the winning move, who won
│   │   ├── chain.py         the city chain of the game records: each city from the last letter of the one before
│   │   ├── pebbles.py       the pebble game of the game records: one to three a move, the last one wins, solved by search
│   │   ├── program.py       program records: a Python program run for its answers
│   │   ├── words.py         word records: letters, one and many, thing or action, sentences, the alphabet
│   │   ├── spelling.py      spelling records: a name or a word letter by letter, case, letters that look alike, ASCII, marks
│   │   ├── application.py   a concept applied to one of two to four passages
│   │   ├── vocabulary.py    a book sense in a sentence of its facts, asked about
│   │   ├── instruct.py      a list or a text edited turn by turn as the user asks
│   │   ├── access/          independent questions across the knowledge sources and a coverage audit
│   │   ├── structured/      tables and files of data: schemas.yaml, the world, the writers, the tasks
│   │   ├── meaning.py       definition records: every concept card in the language's NSM, both ways
│   │   ├── talk.py          talks: two people meet, one tells why they feel good or bad
│   │   ├── group.py         group talks: three or four children choose a game
│   │   └── corpus.py, yamlio.py   corpus records and a tiny YAML reader/writer
│   ├── langs/               WORDS — separately for each language
│   │   └── en/ es/ pl/ uk/  primes.yaml, molecules.yaml, names.yaml, grammar.yaml, definitions.yaml,
│   │                        senses.yaml (the book senses' words and forms), same.yaml
│   ├── lexicon/             UKRAINIAN LAYERED DICTIONARY, and the BOOK SENSES of every language
│   │   ├── words.yaml       one block per word with all its forms (from VESUM)
│   │   ├── model.py         Form, Word, Kind, Lexicon + closure check
│   │   ├── build.py         sources + VESUM → words.yaml
│   │   ├── closure.py       closure check from the command line
│   │   ├── defrule.py       definition as rule, case and conclusion
│   │   ├── examples.py      usage examples from the scene machinery
│   │   ├── senses.yaml      the book senses: each one's genus and relations, or NSM lines
│   │   ├── senses.py        a concept card for each, its definition in every language
│   │   ├── books.py         the training books' lemmas, category-balanced
│   │   ├── dictionary.py, forms.py   lemmas and forms → langs/<code>/senses.yaml
│   │   └── sources/         primes.tsv, molecules.tsv, classes.tsv, function.txt, names.txt,
│   │                        book_categories.tsv, senses/<code>/ (each language's words of the senses)
│   └── data/                150 NSM canonical sentences
├── explorer/                read-only web UI: python -m explorer (needs FastAPI)
│   ├── app.py               pages; data is read on first use and cached
│   ├── templates/           one Jinja page per section
│   └── test_app.py          smoke test of every page
├── bench/                   versioned benchmark cases, scoring rules and API runner
│   ├── run.py               asks the model and scores it; --check holds the cases to the words of train
│   └── cases/<lang>.yaml    the cases: text, questions, expected words, what each checks and why it is new
├── graph/                   the concept cards as a graph, and a rule engine whose abilities are .kg data (standard library only)
│   ├── kg.py                the kernel: rules, negation, weights, contexts, templates, laws, trials, plans, learning
│   ├── knowledge/           what it knows: arithmetic, rows, time, stories, minds, logic, kinship, planning, cards.kg
│   ├── knowledge_more/      one ability per file, each tested with and without it
│   └── REPORT.md            bAbI, ToMi, ProofWriter, CLUTRR, PlanBench; rules learnt: approach, effect, scores
└── tiny_nsm_ua/             LLM add-on: defines new molecules (needs ai-microcore)
    ├── lexicon.py           molecules → nsm/lexicon/sources/ (prompt: tpl/define.j2)
    ├── enrich.py            paraphrase and free-text types (tpl/paraphrase.j2, text.j2)
    ├── ltwf.py → ltwf.json  LTWF lesson ladder: lessons 1–12, 306 molecules
    └── data/                LTWF reference and Minimal English paraphrases
```

The VESUM dump (18 MB) is not committed; it is needed only to
rebuild `words.yaml`: `python -m nsm.lexicon.build --fetch`. After adding
rows to `sources/molecules.tsv`, rebuild the dictionary, otherwise the
new words have no forms — `closure --audit` shows it.

## 4. Datasets

Generated datasets are committed in [`datasets/`](datasets/), one folder
per language, as plain UTF-8 text: `train.txt`, `valid.txt` (held out
from the same distribution), `probe.txt` (combinations, words, a
scenario with a thing and names train never shows), `records.yaml` (every record with its type) and `sample.yaml`
(one record of each type). `python -m nsm.release` builds them,
deterministically: the same code gives the same bytes. Each language
gets up to 25,000 unique stories and every record of the other types;
Ukrainian also gets the dictionary records. That is 38,147 records in
English, 38,150 in Spanish, 38,183 in Polish and 43,028 in Ukrainian. The files, their size and
coverage, and how far the generator can go are in
[docs/datasets.md](docs/datasets.md).

## 5. Record types

The format is chat-like: `> ` starts a request or question, `< ` an
answer. One marker per turn is enough for a character-level model and
does not grow the alphabet. An answer of several lines is a fenced
block that opens on its `< ` line and runs to its closing fence
([`nsm/chat.py`](nsm/chat.py)).

| Type | Languages | What it is | Source of truth |
|---|---|---|---|
| stories (146 scenarios; 136 to 137 in each language) | en, es, pl, uk, de, fr | a narrative, then questions about the final state; three of them (`scenes`) describe a place where nothing happens, three (`routines`) and eight (`day`) are one person's steps in order; eleven holidays are told only in the languages that keep them; some have a title, some ask a question before the text, some tell what happened as a numbered list, some open with a table ([forms](docs/rendering.md#presentation-forms)) | the world simulation |
| `arithmetic` | en, es, pl, uk, de, fr | `> Два й три — це скільки?` / `< П'ять.`; the same in digits, `> 9 * 1 =` / `< 9.`, the times table seen six times, and a drill of two-digit sums answered with their steps first: `> 13+74` / `< 3 + 4 = 7, 10 + 70 = 80, 80 + 7 = 87. Отже, 87.`; as people type them, `> скільки 7 на 8`, `> два плюс два`, and two operations with their steps, `> 26 - 2 × 5` / `< 2 × 5 = 10, 26 - 10 = 16. Отже, 16.`; a two-digit sum typed in words with its steps in words | the sum itself, read back from the words or the digits |
| `clock` | en, es, pl, uk, de, fr | `> Зараз одинадцята. Котра година буде через три години?` / `< Друга.` | the dial itself |
| `calendar` | en, es, pl, uk, de, fr | `> Який день іде після понеділка?` / `< Вівторок.` — days of the week, months, seasons and their months | the week, the year and the seasons themselves |
| `explain` | en, es, pl, uk, de, fr | `Взимку холодно. Коли холодно, вода стає льодом.` then `> Чому взимку вода стає льодом?` — general rules in the present, then why, is it true, when | the rules the text says |
| `science` | en, es, pl, uk, de, fr | `Кіт живий. М'яч неживий. Усе живе росте, а неживе не росте.` then `> Чому кіт росте?`; `Олівець зроблений із дерева. Дерево плаває.` then `> З чого зроблений олівець?` — what is alive and what a thing is made of, then why, is it true, what of | the facts and rules themselves |
| `measure` | en, es, pl, uk, de, fr | `Стіл важчий за книжку. Ліжко важче за стіл.` then `> Що важче: книжка чи ліжко?`, the lightest, is it true; `Коло не має кутів. Трикутник має три сторони й три кути…` then how many corners, which shape | the order of things in life, and the shapes themselves |
| `geography` | en, es, pl, uk, de, fr | `Пекін — столиця Китаю. Варшава — столиця Польщі. Китай — країна в Азії. Польща — країна в Європі.` then a city's continent and language; `Київ лежить на схід від Варшави…` then which city lies farther east; `Дніпро тече через Київ і впадає в Чорне море.` then which country it flows through | the world: capitals, continents, languages, coordinates, rivers |
| `history` | en, es, pl, uk, de, fr | `1876 року Александер Белл здійснив перший телефонний дзвінок. 1928 року Александер Флемінг відкрив пеніцилін.` then which came first, how many years from one to the other, which came last; `Іван народився 1936 року…` then what happened before the birth, how many years from it to a later event | the years the events were |
| `grid` | en, es, pl, uk, de, fr | `На сітці позначено точки A(5; 4), B(3; 3) і C(3; 5).` then `> Яка точка вище: A чи C?`, how many steps from one point to another, where a moved point ends up; or the points drawn on the grid, then a point's coordinates and which point is at a place | the points themselves |
| `shape` | en, es, pl, uk, de, fr | `На малюнку фігура й точка P:` and the figure drawn on a grid of 64, 80 or 100 cells a side, then `> Яка це фігура?`, how many sides or corners, `> Кут B прямий, гострий чи тупий?`, whether P lies inside; or two or three rays from one point, then each angle's kind, whether P lies inside the angle, which angle is bigger | the drawing itself |
| `numbers` | en, es, pl, uk, de, fr | `> Скільки буде 2⁷?` / `< 128.`, the square or cube of a number, which of two powers is greater; a root, between which two whole numbers it lies; a fraction as a decimal and back, a fraction reduced; or points on a number line drawn in characters, then which number a point marks, which is greater or closer to zero, how far apart two are; a side of a right triangle, whether three sides make one; the sine, cosine or tangent of a triangle's angle, of 0°, 30°, 45°, 60°, 90°, which acute angle has one; half of them say the rule first | the numbers themselves, exactly |
| `logic` | en, es, pl, uk, de, fr | `Кожен, хто має собаку, живе біля моря.` and a fact about each of two or three people, then `> Чи має Мирослава собаку?` / `< Ні.`; or two statements joined by their middle («кожен, хто…», «ніхто з тих, хто…», «деякі з тих, хто…»), then what follows of a person or `> Чи правда, що…?` of everyone; the answer yes, no, or `< Невідомо.` where what is said decides neither; half of them say so first | what is said, every world it allows searched |
| `unknown` | en, es, pl, uk, de, fr | facts about two people, then `> Де живе Назар?` / `< Невідомо.` — where someone lives, which nothing in the text says, of a person there or of one not there at all; as many with no text at all, `> Чи має Тарас собаку?` / `< Невідомо.`; half open with a system line (answer from the text, briefly, that you do not know) | the facts read back: no sentence says where anyone lives; with no text, nothing is said |
| `followup` | en, es, pl, uk, de, fr | facts about two people, then `> Хто має собаку?` / `< Іван.`, then a pronoun question about that person, `> Чи говорить вона французькою?` / `< Так.`, answered from their facts; or a yes-no question, then `> А Мар'ям?` of the other one, or the user correcting whom they asked of, `> Ні, я про Мар'ям.`; or, of three people, `> А хто ще?` / `< Оксана.` or `< Більше ніхто.`; or a pronoun two turns back, past a question of the other person; half open with a system line | the facts: who alone has what, the answered person's own pronoun, of the other gender than the one between, who else has it |
| `form` | en, es, pl, uk, de, fr | an instruction opens the record («Відповідай одним словом.»), then the question in that form — one word (`< Іван.`), a full sentence, or так чи ні | the facts, and the form the instruction asks, checked mechanically |
| `conversation` | en, es, pl, uk, de, fr | a chat that changes topic: a greeting, then two to four records of other types — a text and its questions (or a story, asked again at the end two topics on), a sum, what a word means, the calendar, the clock, a question with no text — then thanks or goodbye; some end with a question about the chat itself, `> Що я спитав?` / `< Ти спитав: «…»`, «Повтори.»; one in ten goes on in another language, half of them asking for it first (`> Можна далі англійською?` / `< OK.`) | each part found whole among the records of its type, two topics in a row of different types |
| `known` | en, es, pl, uk, de, fr | a question with no text, `> Яка столиця Польщі?` / `< Варшава.`, each fact in five wordings, answered from the geography world; a country it does not hold and «now» (the time, the day, the date) `< Не знаю.` | the world of the geography records, by the country or city the question names |
| `about` | en, es, pl, uk, de, fr | what it knows of a thing, a person or a country, asked with no text: `> Розкажи про котів.` and the card's explication, then what the worlds say of it (`Кіт живий: він росте й потребує води.`); a country's continent, capital and language; «Розкажи щось цікаве.» and one fact of the worlds; «Чому вночі погано видно?» as the explanations answer it, «Чому трава зелена?» `< Не знаю.` | the card in the language's definitions and the worlds of the geography, science and explanation records |
| `translate` | en, es, pl, uk, de, fr | a scene told in one language and translated into another, both ways between the file's language and each other: `> Переклади цей текст польською.`, the text, and its Polish telling on the answer line; the text, then «Скажи те саме українською.»; a question or answer of the scene in quotes, translated and not answered; half the texts then asked one question in the file's language; a card's word into another language, a word of another language explained, and the language a sentence is in; and one story or talk in ten of the other types asked in two languages, its text in one and its questions in the other, or its first question asking to be answered in another language | the two tellings of one scene from the same draws, of the same people; the request names the language translated into; a question after the text answered as that language's telling answers it |
| `pretend` | en, es, pl, uk | a fact of the world turned around in a game or a tale, `У грі, яку вигадали діти, столиця Польщі — Рим.`, asked of the text (`< Рим.`), then «А насправді?» answered from the world (`< Варшава.`); so too a thing of the science world (`стіл тоне`, `Чи плаває стіл у цій казці? < Ні.`, `< Так, стіл плаває.`) and a pet named as a capital (`Де зараз Каїр? < На ліжку.`, `А де місто Каїр? < В Африці.`) | the value the text gives found by the frame, never the world's for a place; the turn to the world answered as `known` or the science world answers it |
| [`instruct`](docs/records.md#instructions) | en, es, pl, uk, de, fr | a list or a short text edited turn by turn as the user asks, each answer the whole result: `Мій список чисел: 58, 47, 8, 75.` / `> Прибери число 71.` / `< У списку немає числа 71.` — some two hundred things of each language's own, sorted by its alphabet, reversed, items removed, added, replaced, filtered, changes undone, an impossible edit refused; a story's sentences deleted, swapped, kept, added, numbered, a name replaced in every form; a condition with both branches, steps in one turn, «Відповідай лише числом»; a rule kept by every answer until a turn drops it, and given again | the list or text read back and each turn's edit done again by `nsm.validate` |
| `hello` | en, es, pl, uk, de, fr | the social turns of a chat: `> Привіт! Що ти вмієш?` and the reply — the same greeting back, what the corpus teaches (to «Як справи?» only «Усе гаразд, дякую.»), an invitation; «Ти любиш тепло?» — «Я програма, у мене немає ні вподобань, ні почуттів. А ти?»; «Як твоє ім'я?» — «У мене немає імені: я програма.»; thanks, sorry, «добре», goodbye and their replies; some a short chat with facts and a question between | the opening, the reply and the closer among the grammar's `hello` wordings; the facts, as the other chat kinds |
| `relation` | en, es, pl, uk, de, fr | `Оля народилася раніше, ніж Петро. Іван народився пізніше, ніж Петро.` and one more, then `> Хто народився раніше: Оля чи Іван?` / `< Оля.`, who was born first or last, whether one was born before another; or `Ганна — мама Олі. Петро — брат Олі. Оля — мама Івана.`, then `> Ким Ганна доводиться Іванові?` / `< Бабусею.`, whether one is another's uncle, cousin…; never what one fact says, `< Невідомо.` where the facts do not join them | the facts, every order of births searched; the family each record is drawn from |
| `sequence` | en, es, pl, uk, de, fr | `Числа йдуть за одним правилом: 3, 7, 11, 15, 19.`, then `> Яке число буде наступним?` / `< 23.`, the number at a later place or before the first, and the rule in words; or six numbers with one wrong, then which one and what it should be; or letters of the language's alphabet two places apart, or symbols repeating in groups, then what comes next and the rule | every rule of eight families searched; the alphabet; the shortest group |
| `mind` | en, es, pl, uk, de, fr | `Оля поклала м'яч у шухляду. Тарас вийшов із кімнати. Марічка переклала м'яч у сумку.`, who comes back, who tells whom (sincerely or a lie), then `> Де Тарас шукатиме м'яч?` / `< У шухляді.`, where the thing is, whether someone knows, `> Де, на думку Олі, Тарас шукатиме м'яч?`; or a box from under candies with buttons in it, opened while some are out, then what each thinks is inside and what one thinks another would answer; in half, one then searches or opens the box, and `> Чому Оля здивувалася, коли відкрила коробку?` / `< Бо вона думала, що там цукерки.`, or whether they were (yes as often as no) | the events, followed one by one; the rule of who sees and who is told, said first |
| `episode` | en, es, pl, uk, de, fr | `Оля подумала: «Куплю яйця в крамниці. Якщо крамниця буде зачинена, попрошу в сусідки»`, the ways tried until one works or the goal is given up, told in order or the outcome first; or someone else had solved it already, told at once or at the end; then `> Чому Оля пішла до сусідки?` / `< Бо крамниця була зачинена.`, `> Якби крамниця була відчинена, чи пішла б Оля до сусідки?` / `< Ні: вона купила б яйця в крамниці.`, what was planned for a failure, how it ended, and two questions answered by a concept's definition: whether the person gave up, why the other one's words surprised them | the plan run against the world: the ways tried in order, the first that does not fail taken |
| `predict` | en, es, pl, uk, de, fr | the rule and a row `A B . . . C D . E F G`, `Юлія штовхнула доміно E праворуч.`, then `> Скільки доміно залишиться стояти?` / `< Чотири.`, whether one falls, which falls last; or gears meshed one with another and one turned, then which way one turns, whether two turn the same way, whether they turn at all (a ring of an odd number jams); or a snail that climbs a wall by day and slides by night, then how many days it needs, how high it is after so many, whether it gets there in time; or a lamp that shines colours in turn, then its colour in so many minutes, in how many another comes on | the scene, run step by step: a test finds each answer again by arithmetic |
| `steps` | en, es, pl, uk, de, fr | `Щоб посадити дерево, треба поставити саджанець у яму, засипати яму землею, полити саджанець і викопати яму (не обов'язково в такому порядку).`, what each step needs first, then `> З чого можна почати?` / `< Викопати яму.`, what has to be done before a step, whether one step can come before another, what can be done now that some are done; or `Максим хоче зробити шпаківню.`, the tools he has, then `> Для чого Максимові драбина?` / `< Щоб повісити шпаківню на дерево.`, which tool a step takes, whether he will need a tool; or two who share the job, each step so many minutes, then `> Через скільки хвилин усе буде зроблено?` / `< Через 12 хвилин.`, whether one will have to wait, who finishes first; or what each was to do and what a check at the end finds done, then what is left, who was to do it | the job's steps and what each needs: a test tries every order they can be done in, and runs a team's work minute by minute |
| `estimate` | en, es, pl, uk, de, fr | `Микола вибрав у магазині три речі. Вони коштують 38, 12 і 147 гривень.`, then `> Округли ціни до десятків. Скільки приблизно коштують усі три речі разом?` / `< Приблизно 200 гривень: 40 + 10 + 150 = 200.`, whether the money is enough or about how much change, the exact cost and how far the estimate is from it; or a number rounded to tens, hundreds or thousands, which round number it is nearer, the least or the greatest that rounds to one; or a sum, a difference or a product estimated, then whether someone's result can be right; or a trip in three parts, then about how long it takes and when one gets there; or which of four numbers, each ten times the one before, is nearest to a number, a product, the seconds in a day | the numbers, rounded and worked out: a test rounds every number again and works out every equation the text says |
| `people` | en, es, pl, uk, de, fr | `Ярослав — водій, йому 34 роки. Леся — лікарка, їй 26 років.` and one more, then `> Хто старший: Ярослав чи Леся? На скільки років?` / `< Ярослав, на 8 років.`, who is the oldest or the youngest, how old one will be or was, who does what a work does, what one's work is; or four people and the languages they speak, then whether two can talk, who can help two who cannot, who speaks a language; or four people and where two of them live (`Марта й Олена живуть на одній вулиці, але в різних будинках.`), then whether two others live in one place, `< Невідомо.` where the facts do not tell; or one person's town, company, choir or team, how long they have been in each, how old and how big each is, then where there are more people, what they started first; or six people at a company and who manages whom, then who manages someone through others; or a couple, the ages they met at, how many years later they married and had a child, then how old one was then, how many years passed, what came first; or three people's habits (`Оксана завжди каже правду, навіть коли це їй шкодить.`), then who is honest, who may lie to you, what one is like | the people read back from the text: a test finds the oldest by sorting the ages and the helper by trying everyone else; where two live by the validator's rules and every way four people can live |
| `propername` | en, es, pl, uk, de, fr | `У списку записано: «Тащук Євген».`, then `> Яке тут ім'я?` / `< Євген.`, the surname, a man or a woman, `> Як записати це, почавши з імені?` / `< Євген Тащук.`; or `Отто Богачевський має доньку Альбертину й сина Курта.`, then `> Яке прізвище в Альбертини?` / `< Богачевська.`; or `Пан Семанюк допоміг Францішкові. Францішек подякував йому…`, then `> Кому подякував Францішек?` / `< Панові Семанюку.`, the name in the case each verb takes (Polish and Ukrainian); or a neighbour and a friend, then `> Як Василь привітається з Єпистимою?` / `< Добрий день, пані Недопако!`, `< Привіт, Данку!` | the language's lists of names and their forms: the validator reads each record back to the people it names |
| `figure` | en, es, pl, uk, de, fr | `Кіт Софії був чорний, як ніч.` then `> Що означає «чорний, як ніч»?` / `< Дуже чорний.`, why it is compared with night, a yes-no about what it means, and `> «Чорний, як ніч» — це порівняння, метафора, уособлення чи перебільшення?` / `< Порівняння: у ньому є слово «як».`; or someone swam like a fish; a mountain of books on the table; the kettle sang; «Я тобі тисячу разів казала!» | the figure tables of `figure.py`: the validator reads each text back to the one figure and people that say it |
| `game` | en, es, pl, uk, de, fr | the rules of tic-tac-toe and a board drawn as a grid, then `> Чий зараз хід: X чи O?`, can that player win at once and where, where to block the other, who won, how many moves were made; or a chain of cities, each from the last letter of the one before, then were the rules kept, which city broke them, the next letter, which of three cities can come next; or a pebble game, one to three pebbles a move and the last one wins, then how many are left, can the one to move win whatever the other does, with how many | the board, the chain or the pebbles, solved |
| `program` | en, es, pl, uk, de, fr | `ціна = 22` `кількість = 9` `print(ціна * кількість)` then `> Що виведе програма?` / `< 198`, why a branch is taken, how many times a line runs or a function is called, what the program computes | the program, run |
| `words` | en, es, pl, uk, de, fr | `> Скільки літер у слові «груша»?` / `< П'ять.` — letters, one and many, thing or action, words of a sentence, a question or not; the alphabet, spelling, a dictionary's order | the language's own words, sentences and alphabet |
| `spelling` | en, es, pl, uk, de, fr | `> Продиктуй по літерах прізвище «Федорчук».` / `< Ф-е-д-о-р-ч-у-к.` — a word as it is written, not what it means: spelled and built back from its letters, its first, last and nth letter, how many letters and how many of one; capitals and small letters; which Ukrainian and Latin letters look alike, `> Яка латинська літера схожа на українську «В»?` / `< Латинська «B».`; in es and pl ASCII, the marked letters and the word without them | the language's names and lexicon, as they are written; its alphabet, twins and marks |
| `symbolic` | en, es, pl, uk, de, fr | `> Повтори точно: Цифри такі: 9 1 0 2.` / `< 9 1 0 2.` — symbols as written, in short dialogues: the 79 skills of the symbolic-foundations catalogue — copy and edit a sequence (mirror, reverse, insert, delete, swap, sort), calculate with the result alone or worked out in steps (`27-15=20-10=10 ; 7-5=2 ; 27-15=12`), convert between bases, track and repair brackets, walk a ring a move a turn — and twenty-five of them in words («Скільки буде сім помножити на сім?» / «Сорок дев'ять.»), in digits, or mixed | the task as written (digits, expressions, `n=`/`ins=`/`value=`), worked out again by `nsm.validate` |
| `talk` | en, es, pl, uk, de, fr | two people meet; one tells why they feel good, bad or angry, says sorry for a wrong, or asks for a thing — or three or four children choose a game; in one of six dialogue layouts, or a scene's feeling told briefly with its cause («Данило розчарувався, бо Ганна не дала йому куртки.»); then questions | a scene that ends in a feeling, a wrong or a request; none for a group |
| [`application`](docs/records.md#applications) | en, es, pl, uk, de, fr | Choose or quote a passage that illustrates a concept from the [book vocabulary](docs/book-vocabulary.md). | the role of each passage |
| [`vocabulary`](docs/records.md#vocabulary) | en, es, pl, uk, de, fr | `Сокири роблять з металу.` / `> З чого роблять сокири?` / `< З металу.` — a fact of a [book sense](docs/book-vocabulary.md#the-book-senses) in a plain sentence, asked about in another form of the word; a word the language says for another | the book senses' network |
| [`transfer`](docs/records.md#transfer) | en, es, pl, uk, de, fr | the same note read on two days (`«Повернуся завтра» … написано в понеділок` → `< У вівторок.`), the seasons of the two halves of the Earth, `Округ : країна = кора : ?` among three options (capitals, kinds, materials, parts, where an animal lives), a property carried over only through what decides it (`< З цього не скажеш: розмір не вирішує, плаває річ чи тоне.`), and what a few things from a basket say of the next and of all | the world's days, seasons, capitals, kinds and materials, and what the text says decides; `nsm.validate` answers again from the text |
| [`structured`](docs/records.md#structured) | en, es, pl, uk, de, fr | a table, a list or a file of data in one of twelve formats (Markdown tables, lists and headings, CSV, TSV, JSON, YAML, `key: value`, aligned text, HTML) and two to four questions of it: a cell, a count, the rows that meet a condition, a sum, the most or the least, a yes-no (`> Скільки років Марті?` / `< 27.`) | rows of facts the corpus already says: names, cities, things, colours, days; `nsm.validate` parses the text with readers of its own and answers again |
| [`access`](docs/records.md#access) | en, es, pl, uk, de, fr | `> Скільки рук зазвичай у трьох людей?` / `< 6.` and stand-alone questions, examples, lists and checks | [the inventory and coverage audit](docs/access.md) |
| `meaning` | en, es, pl, uk, de, fr | `> Що означає «радий»?` / `< Хтось відчуває щось добре. Ця людина так відчуває, бо сталося щось добре.` in each of three wordings, `> Що таке хліб?` and `> Хто такий лікар?` for a thing or a person, and the definition back to its word — every concept card said in the language's own NSM | the concept cards |
| `defrule` | uk | a molecule's definition as a rule, then a case and its conclusion | definition + scene |
| `define` | uk | `> Що означає «X»?` / `< definition. Наприклад: …` | `molecules.tsv` + scene |
| `name` | uk | `> definition — яке це слово?` / `< X.` | `molecules.tsv` |
| `newword` | uk | `> Слово «X» означає …` / `> Скажи щось зі словом «X».` / `< one to three examples` | `molecules.tsv` + scene |

Every type is described, with examples from the datasets, in
[docs/records.md](docs/records.md).

## 6. How it works

```mermaid
flowchart LR
  P["packs<br/>actions + scenarios"] --> W["world model<br/>plan · story · goals"]
  W --> S["scene<br/>propositions + questions,<br/>no language"]
  S --> R["realize + langs/xx<br/>en · uk · es · pl"]
  G["Other record types<br/>arithmetic … application"] --> R
  R --> D["datasets/xx<br/>train · valid · probe"]
  D --> C["checks<br/>audit · validate · guess · tests"]
```

### Three parts that do not mix

| Part | Knows | Does not know |
|---|---|---|
| `nsm/core` — content and mechanics | actions, scenarios, world state, questions, every record generator | the words of any particular language |
| `nsm/langs/<code>` — words | the words of one language and its grammar templates | scenes |
| `nsm/lexicon` — the Ukrainian layered dictionary | primes, molecules, all word forms, closure | scenes |

They meet in `nsm/__main__.py` and `nsm/release.py`, and the record
generators of `core` fill the templates of a language they are given.
A new language is five data files, plus code in the few places that
[Extending](docs/extending.md#a-language) lists. The whole picture, and
where the parts are still coupled, is in
[Architecture](docs/architecture.md).

### Where to read on

- [Scenarios and packs](docs/scenarios.md): a plot is YAML — an action
  says what it needs and what it changes, a scenario is a start and
  steps; the world runs it and drops a step whose precondition fails.
- [World and questions](docs/questions.md): every answer is read from
  the final state.
- [Scenario catalogue](docs/catalogue.md): every scenario's chain of
  events.
- [Rendering](docs/rendering.md) and [Languages and the
  dictionary](docs/languages.md): how one scene becomes agreed text in
  six languages, and how Ukrainian is checked for lexical closure.
- [Concepts, levels and areas](docs/concepts.md): where each meaning
  sits above the primes.

## 7. Quality checks

Whatever a machine can check is checked by a machine ([principle](PRINCIPLES.md) 5):

```bash
python -m nsm.check                           # all of the below in parallel: the gate before a merge
python -m nsm.check --fast                    # without the capacity, the release and the guess
python -m nsm.ci                              # the quick part, as CI runs it: tests, audits, pyflakes
python -m nsm.diff                            # what this checkout does to the output, against origin/main
python -m nsm.audit                           # every form the templates need, every scenario told, per language
python -m nsm.validate                        # meaningless steps and sentences, all scenarios
python -m nsm.lexicon.closure --audit         # allowed words without a paradigm
python -m nsm.lexicon.closure --layer 1 "Тварина — це щось живе."
python -m nsm.lexicon.defrule --n 3 --check
python -m nsm.concepts --audit                # concept cards: closure, levels, coupling
python -m unittest nsm.concepts.test_concepts # …and docs/concepts.md is up to date
python -m unittest nsm.test_docs              # every example in the docs is the corpus
python -m unittest nsm.test_release           # release tables the same under any hash seed
python -m nsm.guess                           # questions a reader could answer without the text
python -m nsm.capacity                        # how many unique stories so many draws give
```

Seventeen of the 28 record types, and some packs, have unit tests of their own
(`nsm/test_*.py`); `nsm.check` runs them all.

On GitHub, a pull request runs `nsm.ci`, and `nsm.diff` against its base
when it changes `nsm/`; the whole `nsm.check` runs on demand ([CI](docs/verification.md#ci)).

The rules of `nsm.validate`, one for each flaw it was written after, are
in [docs/verification.md](docs/verification.md).

## 8. Status and open questions

Decisions that hold:

* **Scenarios are data, not code.** Actions with their preconditions and
  effects, and the scenarios, live in `nsm/core/packs/*.yaml`. A new
  story is a YAML record; the world itself checks that an action is
  possible.
* **Questions are derived from the state** and cannot contradict the
  text. An action declares its own cause (`because`); otherwise "why"
  would point at the previous sentence rather than the real cause.
* **Scenes are language-neutral.** The same scenario gives agreed text
  in six languages; a new language is five data files, its differences
  said in its grammar ([Extending](docs/extending.md#a-language)).
* **Ukrainian morphology is our own table, not a library.** `pymorphy3`
  is fine for lemmatization, but its form generation is broken
  («людиної» instead of «людини»). The forms come from VESUM.
* **Closure is an exact form match**, without a lemmatizer. It applies
  only to Ukrainian for now, because only Ukrainian has a layered
  dictionary.
* **A dialogue move is taught by showing it.** Corrections, a pronoun
  that reaches back, a question about the chat itself: the chat models
  learn the moves the records show, and next to nothing of those they
  do not (F39, F43). Many forms of a fact move new wordings where more
  lead-ins did not (F36, F42), and more chat lifts the whole bench. How
  to add a move: [Extending](docs/extending.md#a-dialogue-move).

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
  [Generator capacity](docs/datasets.md#generator-capacity)); the knowledge scenarios
  (messenger, overheard) still repeat «where the thing is» in several
  sentences in a row.
* **Fluency is checked by reading, not by a tool.** LanguageTool and
  similar checkers need Java and a server; the joins, ellipsis and
  euphony rules were tuned on samples of a few hundred stories per
  language. A grammar checker over the whole release is a cheap next
  step.
* **Some boundaries leak.** A pack's meaning is partly held in Python
  tables of `story.py`, a few modules branch on a language code, a
  record type is listed by hand in seven modules, and some mistakes in
  the data fail silently. The list, with its effects, is in
  [Architecture](docs/architecture.md#where-the-boundaries-leak).
* **What comes next.** Steps 1–26 of the
  [expansion plan](docs/proposals/expansion.md) are done: the body and
  the day, talk and groups, family and work, the calendar and the sky,
  the life cycle and physics, geography, history and programs, games,
  geometry and number, reasoning, estimation, people, a couple's life,
  behaviour and its motives, freedom and choice, morality and ethics,
  and figurative language. Step 27, a second review by fresh eyes,
  is in [retrospective 2](docs/proposals/retrospective-2.md), with the
  order in which its findings are fixed.
  The concept cards, their levels and their pictures are in
  [docs/concepts.md](docs/concepts.md).

## 9. Evaluation plan

Train two architectures of the same size on the same corpus and compare
them with a paired test (McNemar on per-character wins and losses), on
`valid` (the same distribution) and on `probe` (what training never
shows: combinations, words, a scenario with a thing, names; see
[Valid and probe](docs/datasets.md#valid-and-probe)).
Measure bits per character separately on: the answers of `name`
(reducing the new to the known), the definitions of the held-out words
(`meaning` records in `probe`, words that never occur in train), the
held-out names in the probe's stories, and the rest of the text. The argument is a gap that grows as the data
shrinks: 1/10 and 1/100 of the corpus.

[Benchmark v2.0.0](bench/README.md) asks 977 independent checks across
540 cases in six languages. Each reply earns one point if the selected
answer matches the case’s accepted phrases under its scoring rules.
A copied prompt alone earns no credit. Use the same benchmark version
when comparing models.

## 10. References

**NSM: primes, molecules, canonical sentences**
* Goddard C., Wierzbicka A. *Words and Meanings.* OUP, 2014 — atoms and molecules: https://academic.oup.com/book/26701/chapter/195503955
* Goddard C. Semantic molecules and semantic complexity. *Review of Cognitive Linguistics* 8(1), 2010: https://benjamins.com/catalog/rcl.8.1.05god
* Goddard C. Minimal English: The Science Behind It. Springer, 2018: https://link.springer.com/chapter/10.1007/978-3-319-62512-6_3
* Goddard C., Wierzbicka A. 150 canonical sentences… (2017) — the MRS version is in `nsm/data/`: https://learnthesewordsfirst.com/tools
* Overview: https://en.wikipedia.org/wiki/Natural_semantic_metalanguage

**Ukrainian morphology**
* VESUM, `brown-uk/dict_uk` (the data under CC BY-NC-SA 4.0, the software under GPL-3.0): https://github.com/brown-uk/dict_uk

**Restricted vocabulary for small models**
* Eldan R., Li Y. TinyStories, 2023: https://arxiv.org/abs/2305.07759

## 11. License

© 2026 Vitalii Stepanenko.

| What | License |
|---|---|
| Code: everything not named below | [Apache-2.0](LICENSE) |
| Data and docs: `datasets/`, the `.yaml`, `.tsv` and `.txt` files of `nsm/`, `bench/cases/`, and every `.md` page with its pictures | [CC BY 4.0](LICENSE-DATA) |
| Other people's work: `civilization_books/`, the VESUM and SGJP word forms, the Learn These Words First files | the terms of each source: [third-party material](THIRD-PARTY.md) |

The last row comes first: a file named in THIRD-PARTY.md is not under
the two licenses above it. The Ukrainian word forms from VESUM do not
allow commercial use.
