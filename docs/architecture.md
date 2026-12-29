# Architecture

[README](../README.md) · **Architecture** · [Extending](extending.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

This page shows how the generator is put together today:

- which parts it has and what each part knows;
- how a story and the other records are made;
- how a release is built and checked;
- where the parts are still coupled more than the [principles](../PRINCIPLES.md) ask.

The counts of the code were measured at step 26b (the `figure` records). The figures of the datasets are those of the last release, step 26.

## Contents

- [The parts](#the-parts)
- [A story, from scenario to text](#a-story-from-scenario-to-text)
- [The other record types](#the-other-record-types)
- [Contrast families](#contrast-families)
- [Languages](#languages)
- [The release](#the-release)
- [The checks](#the-checks)
- [Determinism](#determinism)
- [Where the boundaries leak](#where-the-boundaries-leak)
- [Module map](#module-map)

## The parts

```mermaid
flowchart TB
  subgraph DATA["Data: YAML"]
    direction LR
    PACKS["core/packs/*.yaml<br/>39 packs · 357 actions · 146 scenarios"]
    OBJ["core/objects.yaml<br/>things by class, their colours"]
    LANGS["langs/xx/*.yaml<br/>5 files per language"]
    CARDS["concepts/*.yaml<br/>460 concept cards in 41 areas"]
    LEX["lexicon/words.yaml<br/>Ukrainian words with every form"]
  end
  subgraph CORE["nsm/core: content and mechanics"]
    PLAN["plan.py<br/>World, Action, read_packs"]
    GOALS["goals.py<br/>shortest plot to a goal"]
    STORY["story.py<br/>Scene: propositions + questions"]
    GEN["27 record generators<br/>arithmetic.py … spelling.py, talk.py, meaning.py"]
  end
  subgraph TEXT["Text in a language"]
    FORMS["forms.py<br/>title · question first · list · table"]
    REAL["realize.py · Language<br/>templates, agreement, pronouns, joins"]
  end
  MAIN["__main__.py · build()"]
  REL["release.py"]
  OUT[("datasets/xx/<br/>train · valid · probe<br/>records.yaml · sample.yaml")]
  CHECKS["checks: audit · validate · closure<br/>concepts --audit · tests · guess<br/>check.py runs them all"]

  PACKS --> PLAN --> STORY
  GOALS --> STORY
  OBJ --> STORY
  STORY --> FORMS --> REAL
  LANGS --> REAL
  REAL --> GEN
  GEN --> MAIN
  REAL --> MAIN
  CARDS -- "level of each record" --> MAIN
  LEX -- "uk dictionary records, closure" --> MAIN
  MAIN --> REL --> OUT
  OUT --> CHECKS
```

| Part | Where | Knows | Does not know | Size |
|---|---|---|---|---|
| Content and mechanics | `nsm/core` | actions, scenarios, the world, questions, every record generator | the words of any language (with the exceptions under [Where the boundaries leak](#where-the-boundaries-leak)) | 36 modules, 12,899 lines; packs 5,630 lines of YAML |
| Words | `nsm/langs/<code>` | names, nouns and their forms, verbs, the templates of predicates, questions and answers, euphony and typography | scenes | 5 YAML files a language, 4,600–7,100 lines each |
| Concepts | `nsm/concepts` | 460 concept cards in NSM English, their levels (computed) and areas, which concepts each world id says | scenes and their text | 1,249 lines of Python, 3,375 of YAML |
| Ukrainian dictionary | `nsm/lexicon` | primes, molecules, function words and names with every word form; lexical closure | scenes | 246 words in `words.yaml` |
| Entry points | `nsm/__main__.py`, `nsm/release.py` | which record types exist and how to mix them | — | 395 + 618 lines |
| Checks | `nsm/audit.py`, `validate.py`, `guess.py`, `check.py`, `coverage.py`, `capacity.py`, `test_*.py` | what a record must satisfy | — | 5,500 lines + 27 test modules |
| Explorer | `explorer/` | a read-only web UI over all of the above (FastAPI) | — | `nsm` never imports it |
| LLM add-on | `tiny_nsm_ua/` | defines new molecules with an LLM | — | generation never uses it |

## A story, from scenario to text

A scenario is data. A pack gives its people and things, the facts it starts from, and its steps or its goal. The world runs the scenario. The questions are read from the state the world ends in, never from the text.

```mermaid
sequenceDiagram
  autonumber
  participant B as __main__.build
  participant S as story.generate / run
  participant W as plan.World
  participant G as goals.plan
  participant F as forms.render
  participant L as realize.Language
  B->>S: library, rng, scenario id
  S->>S: chain the scenarios named by `after`
  S->>S: cast people (names, `genders`), things (`things`, `cast`),<br/>numbers, traits, relations
  S->>W: `start` facts, one of `one_of`, each `vary` branch on or off
  alt the scenario has a `goal`
    S->>G: start world, the `needs` actions
    G-->>S: the shortest plot (breadth-first, at most 8 steps)
  end
  loop every step
    S->>W: possible? (`requires` hold, `forbids` do not)
    W-->>S: apply `add`, `del`, `move`, `entails`, or skip the step
  end
  S->>S: questions from the final world:<br/>where, who, why, yes-no, feelings, how many,<br/>when, what first, what next, kinds, “unknown”
  S-->>B: Scene(pattern, props, questions)
  B->>F: language, scene, the scene's own rng
  F->>L: the opening and the steps, then questions and answers
  L-->>B: text
```

The parts and where to read on:

| Step | Code | Details |
|---|---|---|
| actions and scenarios as data | `plan.py`, `core/packs/*.yaml` | [Scenarios and packs](scenarios.md) |
| the cast, the run, branches, goals | `story.py`, `goals.py` | [Scenarios and packs](scenarios.md), [Scenario catalogue](catalogue.md) |
| questions read from the state | `story.py` (`_questions`, `_spatial`, `_timeline`, `_kinds`, `_unknown`) | [World and questions](questions.md) |
| one scene, several layouts | `forms.py` | [Rendering: presentation forms](rendering.md#presentation-forms) |
| templates, agreement, pronouns, joins | `realize.py` | [Rendering](rendering.md) |
| how the sentences are put together: rhythm, connectives, clause order, reported speech | `compose.py` | [Rendering: composition](rendering.md#composition) |

A step whose preconditions do not hold does not happen. That is how `vary` makes branches: a branch switches a start fact on or off, and the steps that depended on it drop out of the story.

## The other record types

Twenty-six record types besides the stories are made in every language. Four more are Ukrainian only.

| Kind | Types | How they are made |
|---|---|---|
| one pass | `arithmetic`, `clock`, `calendar`, `explain`, `science`, `measure`, `geography`, `history`, `grid`, `shape`, `numbers`, `logic`, `relation`, `sequence`, `mind`, `episode`, `predict`, `steps`, `estimate`, `people`, `propername`, `figure`, `game`, `program`, `spelling`, `words`, `meaning` | `records(lang)` in `nsm/core/<type>.py` returns every record once, as (record, text) pairs. `arithmetic` and `words` also take the object library. `--n` does not apply; `--each` cuts the list. |
| drawn | `talk` (`talk.py`, `group.py`) | draws like the stories; the release deduplicates them |
| Ukrainian dictionary | `defrule`, `define`, `name`, `newword` | `nsm/lexicon`: a molecule's definition, plus examples from the scene machinery (`lexicon/examples.py`) |

Each record type keeps its facts in its own module, as Python tables: the dated events, the jobs' steps. Geography, science, measure and relation keep theirs in `core/facts/*.yaml`, with the rules that join them, and `core/infer.py` derives the answers. A type also keeps its own grammar section in each language's `grammar.yaml`. A record's *layer* is the highest level of the concepts it says. A function in `nsm.concepts` (`clock_ids`, `people_ids`, …) lists those concepts for each type.

Every type, with examples, is in [Record types](records.md). What adding one involves today is in [Extending](extending.md#a-record-type).

## Contrast families

The [contrast generator](contrast.md) supplies optional fresh chat data.
`nsm.core.contrast` groups world traces under one semantic key. The key
owns the split for all branches, casts, languages and questions. A trace
stores its initial facts, events, states and the answers to its questions.
`Surface` chooses names, mention order, phrases and turn order separately.
Every question opens a chat of its own. A multi-turn chat stays in one
world. The reader solves from the visible story and current question.

`nsm.contrast` exports chats, matched pairs and a coverage audit. The
Explorer page at `/generate/contrast` uses the same streams and pair
selection. `topics.py` resolves world ids through the concept hierarchy.
Concepts, levels, keys and pair labels stay outside the chat messages.

`training.contrast` reserves complete families inside the chat replay
budget. It verifies the chat layout and shifted assistant labels. The
text epochs retain their own access rotation. The published release and
its coverage tables remain independent of this stream.

## Languages

The release uses these core resources in `nsm/langs/<code>/`. The
optional contrast stream also reads `contrast.yaml` through
`nsm.core.contrast.surface.words`.

| File | What it holds |
|---|---|
| `primes.yaml` | the exponents of the NSM primes |
| `molecules.yaml` | nouns with their forms, verbs, adjectives as stems with a declension |
| `names.yaml` | 50 names, a man's and a woman's in turn, that the checks read a record with; two names held out for `probe` (`held_out`); the words that call a person by role: the family, a job, a neighbour |
| `first_names.yaml`, `surnames.yaml` | the thousands of names and surnames a record's people are named by ([People and their names](languages.md#people-and-their-names)) |
| `grammar.yaml` | the templates of the predicates, questions and answers; the templates of every record type; euphony rules; layouts |
| `definitions.yaml` | the concept cards said in the language's own NSM (the `meaning` records) |

`realize.Language` loads them. `Language.supports(scenario, actions)` says whether the language has a template for every predicate the scenario says (its opening, its steps, what they entail, a rule asked about) and a form for every verb in those templates, and whether the scenario's `langs` include the language. A scenario that is not supported is left out of that language. Ukrainian alone has the [layered dictionary](languages.md) with its closure check.

The languages are not all told the same scenarios: eleven holiday scenarios name the languages they are told in (`langs`), so each language tells 136 to 137 of the 146: two holidays of its own in each, one in Spanish.

## The release

```mermaid
flowchart LR
  subgraph DRAW["per language, in parallel processes"]
    ST["stories<br/>30,000 draws in chunks of 5,000"]
    NM["4,000 stories with<br/>the held-out names"]
    TK["talks<br/>4,000 draws in 8 seeds"]
    OP["one-pass types<br/>every record once"]
    UK["uk dictionary<br/>defrule + define, name, newword"]
  end
  DEDUP["one copy of each text<br/>stories up to 25,000 unique<br/>≤ 300 dictionary records a word"]
  SPLIT{"split"}
  PROBE["probe.txt<br/>held-out combinations,<br/>words, scene things, names"]
  VALID["valid.txt<br/>crc32(text) % 20 == 0,<br/>names.yaml's names"]
  TRAIN["train.txt"]
  META["records.yaml · sample.yaml<br/>stats.json · datasets/README.md<br/>tables in docs/datasets.md"]
  DRAW --> DEDUP --> SPLIT
  SPLIT -- "shows what is held out" --> PROBE
  SPLIT -- "1 in 20" --> VALID
  SPLIT -- "the rest" --> TRAIN
  PROBE & VALID & TRAIN --> META
```

- **Held out by design.** `PROBE` combinations (a green book, a red cup, 3 + 4 = 7, 6 × 7), the words of `HELD_CARDS`, a scenario's thing in `HELD_SCENES`, one name and one surname in `names.HELD_EVERY` and the names marked `held_out`. A record whose text shows any of them goes to `probe`, so train never has it.
- **A stable order.** Records are ordered by level, then by a hash of where they were drawn. A text that changes keeps its place, and a release diff shows the changed lines instead of a reshuffle.
- **Size.** The current release has 38,147 records in English, 38,150 in Spanish, 38,183 in Polish and 43,028 in Ukrainian. That is 14–23 MB of text per language, and `datasets/` is about 150 MB with `records.yaml`. The files and their tables are in [Datasets](datasets.md).

`python -m nsm.release` rewrites everything under `datasets/`, plus the tables between the `dataset-stats`, `dataset-levels` and `coverage` markers of `docs/datasets.md`. Those are never edited by hand.

## The checks

```mermaid
flowchart LR
  subgraph SRC["on the sources"]
    AU["nsm.audit<br/>every form a template needs,<br/>every scenario told, per language"]
    CA["nsm.concepts --audit<br/>closure, levels, coupling"]
    LC["nsm.lexicon.closure --audit<br/>allowed words with a paradigm"]
  end
  subgraph GENR["on generated text"]
    VA["nsm.validate<br/>story rules + a checker per record type"]
    DR["nsm.lexicon.defrule --check"]
  end
  subgraph DS["on the released datasets"]
    TD["test_docs<br/>doc examples are records"]
    TR["test_release<br/>tables stable under any hash seed"]
    GU["nsm.guess<br/>answers guessable without the text"]
  end
  UT["unit tests: test_*.py<br/>record types, packs, forms"]
  CHK["nsm.check: all of the above in parallel,<br/>validate under hash seeds 0–3"]
  SRC --> CHK
  GENR --> CHK
  DS --> CHK
  UT --> CHK
```

What each check catches, rule by rule, is in [Verification](verification.md). `python -m nsm.check` is the gate before a merge, and `python -m nsm.check --fast` leaves out the capacity, the release and the guess.

## Determinism

The same arguments give the same bytes:

- every draw comes from a seeded `random.Random`;
- every record has draws of its own, seeded from the seed and the record's place (its scenario and number, its word, its talk), never from where the record before it stopped: a change to one scenario, one more scenario, or one more draw in a text leaves the other records as they were;
- a drawn scene's scenario is the one whose hash with the draw is the highest (`story.pick`), so a new scenario takes about one draw in k + 1 and every other draw keeps its scenario; a talk picks the scene it tells of the same way (`story.scene_of`);
- a `words` record is placed in the release by its question, not by its number in the list, so a scenario more adds its sentence and the other records keep their place; a `spelling` record by its operation and its word, so a name more in a list adds its records and moves no other;
- the release runs chunks with seeds of their own in parallel, and merges them in seed order.

Python's hash seed changes the order of a `set`, and a few places still depend on it. That is why `nsm.check` runs the validator under four hash seeds, and why `test_release` checks that ties in the release tables go by name, never by the order of a set.

## Where the boundaries leak

The principles say that `core` knows no language, that a pack's meaning lives in the pack, and that a new piece is added as a file. In several places the code today does not keep that:

| Boundary | Where it leaks | Effect |
|---|---|---|
| A pack's meaning lives in the pack | the states the questions ask and the feelings they read are `state` and `pred` records of the packs (`plan.laws`), but the question code still names predicates (`hide`, `know_where`, `think_where`, `be_sibling`, …) | 46 of the 54 commits that changed a pack also changed `story.py`, and 34 changed `realize.py` |
| `core` knows no language | `meaning.py` (`en` reads the explication itself), `release.py` (the lexicon and dictionary records for uk, word stems for non-English) and `__main__.py` (the uk-only types) branch on a language code; the plural rules of uk and pl are in `Language.plural` | a new language with other plural rules needs a change to `Language.plural` |
| A record type is one module | its name is listed once, in `core/kinds.py`, which `__main__.py`, `release.py` and the validator read; but it still needs its check in `validate.py` (`CHECKS`), what it says in `concepts/__init__.py` (`IDS`), a `Language` field in `realize.py` and its forms in `audit.py`, which `test_kinds` asks for but does not write | adding `estimate` touched 7 Python modules besides its own and its test |
| A person's gender is data | `names.yaml` has `gender`, and agreement reads it, but drawing people takes a gender from the parity of a name's index (an even index is a man): the couples of `story.py` (`genders`), and the record types through `names.gender`; `audit` checks that the names alternate | a names file out of order gives couples of one gender and wrong pronouns in those records |
| Mistakes fail loudly | the packs do: `read_packs` refuses an unknown pack name, a key it does not read, a duplicate id and a step its `needs` leave out. Still silent: a scenario whose `needs` are not loaded drops out; `Language.supports` hides a scenario in a language. | a typo in a pack is an error; one in a language file is still silence |
| Small modules | 24 of the 54 modules (tests aside) are over 250 lines; `validate.py` has 3,455, `realize.py` 1,612, `audit.py` 1,479 and `story.py` 1,271 | — |

These are known, and so is the plan to close them; see [Extending](extending.md) for how to work with them today.

## Module map

<details>
<summary>Every module of <code>nsm/</code>, with its size</summary>

| Module | Lines | What it does |
|---|---|---|
| `__main__.py` | 390 | `python -m nsm`: builds a corpus of the chosen types and languages |
| `release.py` | 634 | builds `datasets/` and its tables |
| `version.py` | 167 | the version of `datasets/`, and the step a change to them needs |
| `audit.py` | 1,456 | does every language have every form the templates need |
| `validate.py` | 3,388 | rules against meaningless text; a checker per record type |
| `guess.py` | 196 | questions a reader could answer without the text |
| `check.py` | 217 | every check before a merge, in parallel |
| `ci.py` | 72 | the quick part of `check.py`, as CI runs it |
| `diff.py` | 168 | what a change does to a fixed sample of the output |
| `coverage.py` | 78 | stories per pack, objects named, primes said |
| `capacity.py` | 65 | how many unique stories the generator can give |
| `core/plan.py` | 173 | `World`, `Action`, `read_packs` |
| `core/story.py` | 1,271 | scenarios to scenes, questions from the state |
| `core/goals.py` | 98 | the shortest plot to a goal |
| `core/realize.py` | 1,611 | `Language`: a scene to text |
| `core/forms.py` | 225 | presentation forms |
| `core/corpus.py`, `core/yamlio.py` | 63, 169 | the record item; the YAML reader and writer |
| `core/talk.py`, `core/group.py` | 558, 178 | talks |
| `core/meaning.py` | 259 | definition records from the concept cards |
| `core/words.py` | 242 | word records |
| `core/spelling.py` | 414 | spelling records: a word as it is written |
| `core/names.py` | 24 | the names records draw: how many, a name's gender by its index, its forms |
| `core/kinds.py` | 15 | the record types that are no story, by name, in one order |
| `core/infer.py`, `core/facts/*.yaml` | 111, 159 | facts and the rules that join them; the world of geography, science, measure and relation |
| `core/arithmetic.py` … `core/program.py` | 111–880 each | the other record types; `game.py` uses `chain.py` and `pebbles.py` |
| `concepts/__init__.py` | 734 | concept cards: levels, areas, the concepts each record says |
| `concepts/draw.py`, `concepts/__main__.py` | 330, 73 | the pictures and tables of [Concepts](concepts.md) |
| `lexicon/model.py` | 232 | `Form`, `Word`, `Kind`, `Lexicon`, closure |
| `lexicon/build.py`, `closure.py`, `defrule.py`, `examples.py` | 201, 56, 77, 128 | the dictionary: built from VESUM, checked, used |

</details>
