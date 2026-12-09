# Working notes for agents

A synthetic corpus for small language models, in English, Spanish,
Polish and Ukrainian, generated **without any LLM**. Scenarios run in a
tiny world model, and the answers are read from its state. One-pass
record types (arithmetic, grids, logic, estimates, figures of speech, …)
build their records from Python tables. Concept cards give every word an
NSM explication and a computed level. Start with [README](README.md),
[PRINCIPLES](PRINCIPLES.md) and [Extending](docs/extending.md). The
[expansion plan](docs/proposals/expansion.md) is the roadmap, and the
latest [retrospective](docs/proposals/retrospective-2.md) lists what is
still open.

## Rules

- **No LLM** in generation. Pure standard-library Python; only the
  explorer needs FastAPI.
- **KISS.** Small modules and direct names. Language data goes in
  `nsm/langs/<code>/*.yaml`, never in Python. A module that branches on
  a language code is a leak (see
  [Architecture](docs/architecture.md#where-the-boundaries-leak)).
- **Answers come from state, never from text.** The validator reads
  every text back and answers each question again. A new record type
  is named once, in `nsm/core/kinds.py`. It also needs:
  - its check in `validate.CHECKS`;
  - what a record says in `concepts.IDS`;
  - a `Language` field;
  - the forms it needs in `nsm/audit.py`;
  - a test that finds its answers by other means.

  `test_kinds` fails until the first three are there.
- **A pack's meaning lives in the pack.** A state the questions ask at
  the end is a `state` record of its pack. A feeling or a trait is a
  `pred` record. `plan.laws()` reads both. Do not add predicate tables
  to `story.py`.
- **English** identifiers, comments, docs and PR texts. Language data is
  in the target language. The register is adult, plain and short.
- **Never commit** `tiny_nsm_ua/.env`, `tiny_nsm_ua/storage/`,
  `nsm/lexicon/data/vesum.txt.bz2` or `.idea/`.

## Commands

```bash
python -m nsm --lang uk --types figure --print 4      # look at records
python -m nsm.diff                                    # a fixed sample here against origin/main (~30 s)
python -m nsm.validate --lang uk --scenario figure    # one type or scenario
python -m nsm.audit                                   # every form every template needs
python -m nsm.concepts --audit                        # cards, levels, coupling
python -m nsm.concepts --draw                         # docs/concepts.md and docs/img/*.svg
NSM_RELEASE_PENDING=1 python -m nsm.check --fast      # all checks but the release (~5 min)
python -m nsm.release                                 # rebuild datasets/ (~10 min)
python -m unittest nsm.test_docs nsm.concepts.test_concepts
```

On Windows set `PYTHONIOENCODING=utf-8` and `PYTHONPATH=.`.
`NSM_RELEASE_PENDING=1` lets a code PR pass while its datasets come in
the next PR.

## How a change ships

1. **A code PR**, then **a datasets PR**. For the datasets:
   - run `python -m nsm.release`;
   - re-pick the doc examples it breaks;
   - update the counts in README, architecture.md, PRINCIPLES.md and
     datasets.md.
2. **Verify the texts before and after.** `python -m nsm.diff` shows
   which record kinds a change reached. A refactor must print "the
   output is the same". For a change to generation, read every kind of
   change in the diff, not only the kind you meant to change.
3. **Look at the records as a reader would.** Tests pass on text that
   no one can use. Before opening a PR, read the rendered records and
   answer their questions from the text alone. Take the hardest case:
   the smallest picture, the two closest answers, the shortest text. A
   shape picture shrunk to 16–24 cells passed every test, but its
   angles could no longer be read, and the PR was closed (#224).
4. **What a reader sees is the owner's call.** A new layout, size or
   format goes to the owner first: open the PR with a few rendered
   records, leave it unmerged, and go on with other work until the
   owner answers. This holds even when told to work without questions.
   So does a proposal or a choice between designs. A finding of a
   retrospective is a hypothesis: measure it before building it. The
   fact engine retrospective 1 asked for fits four of 21 record types
   (#231).
5. **A PR description shows the texts.** Include records in Ukrainian
   and in English. For a change to generation, show the same record
   before and after. Copy the examples from real output, never write
   them from memory. Write the description after the last commit, and
   take its counts and tables from a script, not by hand.
6. **No attribution lines** (no Co-Authored-By, no "Generated with")
   in commits or PRs.
7. **Check main for other sessions' work.** Other sessions push to
   main too. After a merge, look at `git log origin/main` for a code
   PR that shipped no datasets.

## Pitfalls already met

- **Doc examples.** `nsm.test_docs` requires every `text` block in the
  docs to be a record of `datasets/`. Examples for a new type can pass
  only after a release, and any release can break older examples. When
  re-picking one, also fix the English gloss and the prose that names
  its people.
- **Spoken cards need explications.** A card that a record says must be
  explicated, or `test_concepts` fails. Add the card's words to all four
  `definitions.yaml`.
- **Levels.** A one-pass record's level comes from the ids its
  `concepts.IDS` function names, mapped in `world.yaml`. A template
  that adds a word («In the morning…») needs its id there too.
  `nsm.test_levels` finds English card words above a record's level.
  Every world id must have a card or a `world.yaml` line.
- **Every slot in every gender.** `nsm.audit` renders each template with
  people of both genders. Names alternate man, woman in `names.yaml`,
  and records take a gender from the index (`names.gender`). A person's
  entry keeps only `name`, `gender` and `forms`: put any other key
  inside `forms`.
- **Shared helpers.** Use the existing ones:
  - `names.PEOPLE`, `names.person`, `names.gender` for names;
  - `realize.capitalized` and `realize.listed` («a, b і c»);
  - `Language.plural` for a counted noun.

  Do not copy them into a new module.
- **Packs are strict.** An unknown key in a pack fails the loader. An
  action is `state: true` when it says how someone is, and `timed` when
  it says its own time. A `state` needs both `holds` and `gone`.
- **Validate rules for scenarios.** A middle step's `add` must be needed
  by a later step; a step with no `add` is narration and passes. Every
  fact of `start` must be read by some step.
- **Ratchets.** `nsm/concepts/test_concepts.py` keeps counts that may
  only fall (`ONE_PACK`, `ISLANDS`). When a change lowers one, lower the
  number in the test and in docs/concepts.md to match.
- **Ukrainian euphony.** Templates write «в» and «з»; `lang.fill` turns
  them into «у» and «із» where needed. Capitalise a sentence first, then
  call `fill`. A test that compares a sentence should fill it the same
  way.
- **Joined sentences.** A template that does not lead with its subject
  is not joined with «і»/"and". Neither is a sentence after one that
  already has the language's «і», or after one with ": ". In a «so»
  link, the stated cause must be the sentence just before the act.
- **English questions.** Every verb joined by "and" is in the base form.
  A comma goes inside the quotes ("no," it means), and the meaning
  validator does not end a sentence there.
- **Spanish objects.** An object pronoun is `{x:cl} V {x:dat}`, never
  «a {x:obj}».
- **YAML keys.** The project's YAML reader keeps the quotes of a quoted
  flow-map key: write `{m: him, f: her}`, never `{"m": …}`.
- **Talks are drawn once for all languages.** A scenario with `langs`
  never feeds a talk. A test that needs one exact talk breaks when the
  draws shift; search for the kind of text instead and require that it
  is found.
- **Guessable answers.** A yes-no question whose answer every scene
  shares is caught only by `nsm.guess` after a trial release. Give such
  scenes a branch with the other answer.
- **Generated docs.** `nsm.check` rewrites docs/concepts.md and
  docs/img/*.svg. A diff of line endings alone is noise
  (`git checkout` it); a real one belongs to the PR.
- **Shell and files.**
  - A quoted heredoc can still turn `\\` into `\`, and `\n` inside a
    string into a real newline. Write patch scripts and tests with a
    file tool, or build a backslash as `chr(92)`.
  - Python on Windows writes CRLF; keep a file's own line endings.
  - Module-level names in `realize.py` (`SLOT`, `SUBJECT`, …) and in
    `validate.py` (a `names()` check) are shared: a new import or
    constant with the same name breaks them. Run `pyflakes`.
  - `gh pr create` can answer 502 and still create the PR; check
    `gh pr list --head <branch>`.
