# Extending

[README](../README.md) · [Architecture](architecture.md) · **Extending** · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

This page explains how to add each kind of piece today, naming every file it touches and the check that catches a mistake. The reasons behind the layout are in [Architecture](architecture.md).

The pieces covered here:

- [A scenario](#a-scenario)
- [An action](#an-action)
- [A pack](#a-pack)
- [A record type](#a-record-type)
- [Marks](#marks)
- [A contrast domain](#a-contrast-domain)
- [A schema](#a-schema)
- [A format](#a-format)
- [A language](#a-language)
- [A concept card](#a-concept-card)
- [A book sense](#a-book-sense)
- [A Ukrainian molecule](#a-ukrainian-molecule)
- [Before a merge](#before-a-merge)

Several mistakes produce no error at all; the [loud failures](#what-fails-silently) section lists them. Look there before you trust a quiet run.

## A scenario

A scenario made only of actions that already exist is one YAML record.

1. **Add a `scenario:` record to a pack** in `nsm/core/packs/<pack>.yaml`. Its keys are:
   - `people` and `things` (with `cast`, `genders` and `adult` where needed);
   - `start` (and `one_of`);
   - `opening`;
   - `steps`, or a `goal`;
   - optionally `vary`, `after`, `numbers`, `relations`, `traits` and `langs`.

   Every key is explained in [Scenarios and packs](scenarios.md).
2. **Write the actions in `steps` once.** The loader infers `needs` in order of first use. A `goal` needs an explicit list of actions the planner may use. A hand-written list on a scripted story still has to cover every step. With `--packs`, stories drop out if their actions or earlier parts are missing.
3. **Look at it in every language:**

   ```bash
   python -m nsm --lang en --types my_scenario --n 3 --print
   python -m nsm --lang uk --types my_scenario --n 3 --print
   ```

4. **Run the checks:**
   - `python -m nsm.validate --scenario my_scenario` finds dead steps and facts, wrong counts, places, times and pronouns;
   - `python -m nsm.audit` finds a language that cannot tell the scenario.
5. **Document it:** add the scenario and its chain of events to [Scenario catalogue](catalogue.md).

## An action

1. **Add an `action:` record:**
   - `roles` and `say`;
   - `requires` and `forbids`;
   - `add` and `del`;
   - optionally `entails` (with `obvious`, `count` and `because`), `link`, `because` and `move`;
   - `state: true` if it tells how someone was, not what happened («knew that…», «really wanted to swim»), and `timed: true` if its words say when or where («on Saturday», «the next day»). Neither "when" nor "what happened after that" asks about such a step ([Questions](questions.md)).
2. **Give it words in each language:**
   - a template for each predicate it says, in `nsm/langs/<code>/grammar.yaml`;
   - verb and noun forms in `molecules.yaml`.

   `python -m nsm.audit` lists every form that is missing, per language. A language without them does not tell the scenarios that need the action; `Language.supports` leaves them out.
3. **Say which concepts it uses.** Give the predicate's world id its line in `nsm/concepts/world.yaml`: which primes and concept cards it says. The levels of the records depend on it, and the concept-card test fails without it.
4. **Teach the questions about a new kind of state.** If the action brings a state that questions should ask about at the end («Чи Оля досі працює в магазині?»), give it a `state` record in the pack: the line said while it holds, the one once it does not, and any other lines that say either. A new feeling gets a `pred` record: good or bad, whether its cause is its own `because`. See [Scenarios and packs](scenarios.md#states-and-feelings-are-data). A question of a new shape (not a yes-no about a state, a feeling or a why) still needs code in `nsm/core/story.py`, and sometimes in `realize.py`: the [known leak](architecture.md#where-the-boundaries-leak) of a pack's meaning into Python.

## A pack

1. **Create `nsm/core/packs/<name>.yaml`** with its actions and scenarios. Every pack is loaded by default, and `--packs a,b` limits the run to those packs.
2. **Write a header comment** saying what the pack adds and why. The existing packs show the style.
3. **Rebuild the datasets.** After `python -m nsm.release` the coverage table in [Datasets](datasets.md) gains the pack's row by itself.

## A record type

A record type is a module of its own. Its name is listed once, in `nsm/core/kinds.py`, but it still needs its part in several other modules; `test_kinds` fails until the check, the concepts and the grammar section are there. A type like `estimate` takes these:

| # | File | What to add |
|---|---|---|
| 1 | `nsm/core/<type>.py` | `records(lang)` returning `(record, text)` pairs in a fixed order. Facts of the world and the rules that join them go in `nsm/core/facts/<type>.yaml`; `core/infer.py` derives what follows |
| 2 | `nsm/langs/<code>/grammar.yaml`, all four | a `<type>:` section with its templates, questions and answers |
| 3 | `nsm/langs/<code>/definitions.yaml` | the new concept cards, said in each language |
| 4 | `nsm/core/realize.py` | a field of `Grammar` for the new section, and its loading |
| 5 | `nsm/core/kinds.py` | the name in `ONE_PASS`; `python -m nsm` (its loop, `--types` and the defaults), the release and the validator read it from there |
| 6 | `nsm/release.py` | a row of the size table |
| 7 | `nsm/concepts/__init__.py` | `<type>_ids`, the concepts a record says, which give its layer, and its entry in `IDS` |
| 8 | `nsm/concepts/<area>.yaml`, `world.yaml` | the cards of the new concepts, and the world ids that say them |
| 9 | `nsm/audit.py` | the forms the section must have in every language; the order of the names, if the type draws people |
| 10 | `nsm/validate.py` | a checker in `CHECKS` that works the answers out again from the text |
| 11 | `nsm/test_<type>.py` | unit tests; `check.py` finds every `test_*.py` itself |
| 12 | `README.md`, [Record types](records.md), [Verification](verification.md) | a quick-start line, a row of the record-types table, a section with examples, the checker's line |

Then run the release and `python -m nsm.concepts --audit --draw`. The levels and the pictures in [Concepts](concepts.md) change with the new cards.

A type whose answers a known shortcut gets wrong, or that draws values freely, can also give training [marks](#marks).

### Grouped records

Register a family generator in `kinds.GROUPED` when its unit of validation
and splitting is a group. Its adapter yields a split, a stable group key
and the complete list of validated items. See `transfer_release.py` and
`branch_release.py`. Add the adapter to `release.release` and test replay
from the rendered text. The release rejects a whole group on a collision
or a practice item that mentions a reserved fact, name or word. It never
reassigns live practice to evaluation. Verify actual training coverage
when a live source replaces a published type.

## Marks

A record type can tell training what the generator knows of a record's text that the text does not say ([Record types](records.md#marks)): which spans it drew freely, and which answers a known shortcut gets wrong. Names need nothing: `names.told` marks each person's first name and surname at the first mention, in every type that draws people. The rest is a function of the type's module. `build` reads it for the one-pass types only (`kinds.ONE_PASS`), so a story, a talk or a type built its own way carries name marks alone.

1. **Write `marks(lang, record, text)`** in `nsm/core/<type>.py`, beside `records`. `build(..., marks=True)` calls it with each record and its text before the names are told: `text` still holds the name markers, and `lang` writes them. It returns a tuple of marks made with `corpus.free` and `corpus.contrast`. Without `marks=True` it is never called. The smallest is `episode.marks`; `pretend.marks` makes both kinds.
2. **Mark an answer that a shortcut gets wrong** with `contrast(family, n, shortcut)`.
   - `n` counts the record's answer lines (`< …`) from 0.
   - `shortcut` is what a reader who takes the shortcut would answer, said as the answer line would say it, without its `< `. Say it with the module's own wording (`mind` uses its `said`) and the same name markers as the text: `build` tells it of the same people, as a later mention. A trainer weights the token where the answer and the shortcut first differ.
   - Give `""` where the answer's first word decides and the shortcut has no wording of its own («Ні», «Невідомо»).
   - Mark only the answers the shortcut does get wrong: a record told as the world says it has none (`pretend`'s `SAME`).
3. **Mark a span drawn freely** with `free(family, line, at, span, alts)`.
   - `line` is the line of the text, from 0, and `at` the span's first character in it, in the text as `marks` gets it.
   - `alts` is what could have stood there: `(form, weight)` pairs whose weights sum to 1, the span's own form among them. Each form is what the text would say there, so render the line with each alternative and take the part where they differ, widened to whole words (`pretend._drawn`).
   - Mark a span where it first appears. What the text says again later is read from the text, not drawn: a name is marked at its first mention only.
4. **Name the family** `<type>:<what>`, as `mind:belief`. It is for counts: a trainer reads the role, not the family.
5. **Test it.** Add the type to `TYPES` in `nsm/test_marks.py`. Its tests check that the text is the same with marks or without, that a free mark says the text it points at and its weights sum to 1, and that an answer mark points at an answer that differs from its shortcut. A test of the type's own families, like `test_pretend`, checks which records get which marks.

`build` drops a mark that no longer fits once the names are told: a free span not found again in its line, or a shortcut that names someone the text does not. It drops it without an error ([What fails silently](#what-fails-silently)).

## A dialogue move

A chat model learns a move of a conversation when the corpus shows it,
and hardly beyond: a correction, a pronoun that reaches two turns back,
«which capital did you name first?». The measurements of the
[dialogue proposal](proposals/dialogue.md) say so at L, three seeds an
arm:

| what the records showed | the probe of that move | a move they did not show |
|---|---|---|
| corrections of where a thing is («Ні, я про ключ.») | 1 → 6 of 12 | a story asked again after two topics: 2 → 1 of 12 |
| which capital came first | 0 → 5 of 12 | «А друга?»: 5 → 5 of 24 |
| a game's capital turned around | 1.7 → 5.7 of 17, on those facts | a cat named Tokyo, a metal key that floats: no change (F39) |
| 4–7 lead-ins for a question | — | the probe's other wordings: no change (F36) |
| each fact in many forms of sentence | new wordings 31.9% → 35.8% | (F42) |

The rest of the bench rose with longer chats too, 9 of 495, from more
chat to read (F43). So a move is added like this:

1. Write its bench cases first, in `bench/cases/<lang>.yaml`, in words
   train already has (`bench/run.py --check`). They are the chat so far
   with the answers a model should give, then the move as the last turn.
2. Show the move in records, as many kinds of it as the move has, each
   answered from the world or the text, and read back by
   `nsm.validate`. Moves that only reword an existing one are cheap:
   «Ні, я про ключ.» is a wording of the bare follow-up «А ключ?».
3. Train at L at three seeds against the release before, and read the
   probe case by case: a move that no record shows will not move.

## A schema

A schema of the [structured records](proposals/formats.md) is what each
row of a table is: people, pets, a shopping list. It is data, not code.

1. **Add a record to `schemas` in `nsm/core/structured/schemas.yaml`:**
   its `key` (the column that names a row) and its columns, each with
   its English identifier (`column`, the JSON and YAML key) and its
   `kind`: a first name, a city, a thing of `objects.yaml`, a word of
   the language file, a number in a range, a yes-no. The file's header
   lists the kinds.
2. **Give it words in each `nsm/langs/<code>/structured.yaml`:** a
   header for every new column, the words of a `word` column under
   `values`, and the schema's file names and titles under `schemas`.
3. **Run `python -m nsm.audit`** until it reports nothing missing, and
   `python -m unittest nsm.test_structured`: it draws tables of every
   schema and reads each format back.

A schema held out of train goes in `held.schemas`.

## A format

A format is a writer, the shapes it holds and its styles.

1. **Add it to `formats` in `nsm/core/structured/schemas.yaml`:** its
   extension, the tag of a fence around it, the shapes it can write
   (`rows`, `one`, `lists`), its styles (the first is its default), and
   `data: true` if it writes a yes-no as `true` and `false`.
2. **Write its writer in `nsm/core/structured/write.py`**, one function
   for every style, and add it to `WRITERS`. No line may be empty, end
   with a space or start with `> ` or `< `.
3. **Name it in each language's `structured.yaml`** under `formats`.
4. **Read it back** in `nsm.test_structured` with the standard library.

## A contrast domain

Use the [contrast stream](contrast.md) for a family of fresh chats about
related worlds. The following modules are in `nsm/core/contrast/`.

1. Define the shared facts, the intervention and the expected invariants.
   In `world.py` or a domain module, reuse a native solver and build a
   `Family` of `Trace` objects. Each edge changes one factor. Keep the
   question frame identical across it. Include a changed answer and a
   preserved answer. Choose a key that groups all interventions, renamings,
   translations and equivalent reversals. Reuse an existing holdout when
   the underlying task already has one.
2. Register the domain in `DOMAINS` and `draw` in `__init__.py`. For
   question-only contrasts, add to `QUERY_AXES` or match the argument
   changed in `Batch.pairs`. Draw surface choices separately from world
   parameters. Check that a mention-order control keeps the facts intact.
3. Use an existing language resource or add reversible templates to
   `nsm/langs/<code>/contrast.yaml` in all six languages. Extend
   `Surface.story`, `question` and `answer` where needed. Let `Surface.cases`
   build each first turn and the shuffled follow-ups.
4. In `read.py`, recognize a visible opening or rule and reconstruct the
   answer independently. Reject malformed or ambiguous inputs. A newline
   alone cannot identify a domain. In `topics.py`, map the narrative and
   question to existing world ids, checking word senses against the cards.
5. Update `inventory` and `structure` in `nsm/contrast.py`. Exercise the
   paired controls, corrupt answers, change a visible fact, and check
   split ownership and morphology in `nsm/test_contrast.py`. Inspect the
   result under **Generate → Contrast families** in Explorer.
6. Run `python -m unittest nsm.test_contrast training.test_contrast` in
   the training environment. Repeat the [coverage, paired and budget
   checks](contrast.md#training-and-evaluation). A new domain adds a
   quota in every language and can exhaust the existing recipe.

## A language

The five core files in `nsm/langs/<code>/` are `primes.yaml`, `molecules.yaml`, `names.yaml`, `grammar.yaml` and `definitions.yaml`. The optional name lists are `first_names.yaml` and `surnames.yaml`. For [contrast families](#a-contrast-domain) also provide `contrast.yaml` and check the language list shared with `nsm.core.dialogue.words`. The record types with a file of their own read `access.yaml`, `transfer.yaml` and `structured.yaml` ([a schema](#a-schema)); `nsm.audit` lists what each lacks.

1. **Copy the five files** of the nearest language and translate them. `Language.available()` finds the new folder by itself, and so do the generator, the release, `nsm.diff`, `nsm.chat` and the tests.
2. **Put the names in order.** `names.yaml` lists 50 names, a man's and a woman's in turn, then two names marked `held_out`, then the words for roles. Agreement reads each name's `gender`, but the drawing of people does not. It takes a gender from a name's place (`names.gender`): a couple in `story.py`, and the people of every record type that draws them. `python -m nsm.audit` checks the order.
   The names a record's people are called by come from `first_names.yaml` and `surnames.yaml`, which `tools/names/export.py` writes from public lists with their forms, and from `naming` in `grammar.yaml`: the styles, titles and euphony ([People and their names](languages.md#people-and-their-names)). Without the two files a language names its people from `names.yaml`, as before.
3. **Say in `grammar.yaml` what other languages leave to the defaults:**
   - `plural`: the plural categories of a whole number, first rule a number matches (`is`, `mod10`, `mod100`, `not_mod100`); none — "one" for 1, else "other". Ukrainian and Polish have `one`, `few`, `many`, French counts 0 as one;
   - `stem_cut`: how many letters a held-out word loses to find its other forms in `nsm/release.py` (`stem`); 2 by default, English 0;
   - `determiner`: articles by gender, or by case and then gender («einen», «einem»), with an optional `first_not` («keinen»); a declension may end otherwise after each article (`nom.first`, `nom.later`, `nom.bare`: «ein roter», «der rote»);
   - `word_order: v2` for a verb-second language (German): a verb form puts what follows `~` at its clause's end («hatte ~versteckt», «hob ~+auf»), and a connective's template puts `⇄` before `{s}` to put the verb before the subject («dann ⇄{s}») or `⇥` to put it last («, weil ⇥{s}»). See [Rendering](rendering.md#verb-second-order).

   The definitions of the concept cards are still code: English reads the NSM explication itself, and every other language says it in `definitions.yaml` (`nsm/core/meaning.py`).
4. **Run `python -m nsm.audit --lang <code>`** until it reports nothing missing. Then read a few hundred stories of every type: only the structure is checked by machine.

The Ukrainian layered dictionary and its closure check exist for `uk` only. See [Languages and the dictionary](languages.md).

## A concept card

1. **Add the card** to `nsm/concepts/<area>.yaml`: an NSM English explication, with the molecules it uses in `{braces}`.
2. **Say it in every language** in `nsm/langs/<code>/definitions.yaml`. The `meaning` records are made from these.
3. **Run `python -m nsm.concepts --audit --draw`.** It checks closure, levels and coupling, and redraws [Concepts](concepts.md).

## A book sense

A word of the books that the corpus lacks is a line of the network, not a
card written by hand.

1. **Add its record** to `nsm/lexicon/senses.yaml`: its genus and relations, or
   lines of NSM English ([the shapes](book-vocabulary.md#the-network)). What it
   names must be a card, a sense or a prime defined without it.
2. **Give each language its word** in `nsm/lexicon/sources/senses/<code>/`:
   the lemma, the forms the dictionary does not give, and its lines if it is said
   in NSM lines. A language with no word of its own for it writes `drop`.
3. **Write the forms:** `python -m nsm.lexicon.forms`, then check the part:
   `python -m nsm.lexicon.forms --lang pl --check nsm/lexicon/sources/senses/pl/1-1.yaml`.
4. **Run `python -m nsm.concepts --audit --draw` and `python -m nsm.audit`.**
   The card gets its level from what it names; the audit holds its lines to the
   language's NSM and its word to one card.

## A Ukrainian molecule

1. **Add a row** to `nsm/lexicon/sources/molecules.tsv`.
2. **Rebuild `words.yaml`** with `python -m nsm.lexicon.build --fetch`. The fetch is needed once, to get VESUM.
3. **Run `python -m nsm.lexicon.closure --audit`:** a word with no forms is outside the lexicon.

## Before a merge

```bash
python -m nsm.check                 # every check, in parallel; exit status 1 if one fails
python -m nsm.check --fast          # without the capacity, the release and the guess
python -m nsm.diff                  # what the change does to the output, against origin/main
python -m nsm.release               # if the output changed: rebuild datasets/
```

`nsm.check` rewrites committed files. Without `--fast` it runs the release, and even with `--fast` it redraws [Concepts](concepts.md) and its pictures. Look at the `git diff --stat` it prints at the end before committing.

A change that must not alter the output, such as a refactor, should leave `nsm.diff` with "the output is the same"; on its PR, the label `same output` makes CI hold it to that ([CI](verification.md#ci)).

The datasets go in a PR of their own after the change ("Datasets for step N"), so that the code change and the release diff are reviewed apart.

## What fails silently

The packs are read strictly. `read_packs` raises a `PackError`, naming the file and line of each, for:

- a key no record of its kind has: in an action, an entailment, a `move`, a scenario, an opening line or a `vary` branch;
- a second action or scenario with the same id;
- a step whose action does not exist or is not in its scenario's `needs`;
- a step that gives its action a role it does not have, or leaves one unbound;
- a `needs` or an `after` that names nothing;
- a header whose `pack` is not the file's name;
- an unknown name in `--packs`.

`python -m unittest nsm.test_packs` runs the same check, and CI runs it on every pull request.

Each of these still passes without an error, and a quiet run does not mean it worked:

| Mistake | What happens | How to notice |
|---|---|---|
| a `needs` naming an action of a pack not loaded | the scenario drops out (on purpose: `--packs`) | `python -m nsm --types my_scenario` fails to find it |
| a language without the words of a scenario | the scenario is not told in it | `nsm.audit` lists it; `nsm.validate` skips it |
| names out of order in `names.yaml` | a couple of one gender; wrong "he" or "she" in records that draw people | `nsm.audit` |
| a [mark](#marks) that does not fit its text once the names are told | `build` drops it, and training never sees it | `nsm.test_marks`, with the type in its `TYPES`; count the `marks` of `build(..., marks=True)` |
