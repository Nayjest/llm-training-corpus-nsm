# Verification

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · **Verification**

What is checked by a machine, and the rule each check enforces.

- [Commands](#commands)
- [The gate: `nsm.check`](#the-gate-nsmcheck)
- [CI](#ci)
- [Explorer coverage](#explorer-coverage)
- [The forms: `nsm.audit`](#the-forms-nsmaudit)
- [The rules of `nsm.validate`](#the-rules-of-nsmvalidate)
- [The tests](#the-tests)
- [The docs test](#the-docs-test)
- [The guess check](#the-guess-check)

## Commands

Whatever a machine can check is checked by a machine ([principle](../PRINCIPLES.md) 5):

```bash
python -m nsm.audit                           # every form the templates need, every scenario told, per language
python -m nsm.audit --lang pl                 # one language
python -m nsm.validate                        # meaningless steps and sentences, all scenarios and record kinds
python -m nsm.validate --scenario hide_find,clock --lang uk --seed 1
python -m nsm.lexicon.closure --audit         # allowed words without a paradigm
python -m nsm.lexicon.closure --layer 1 "Тварина — це щось живе."
python -m nsm.lexicon.defrule --n 3 --check
python -m nsm.concepts --audit                # concept cards: closure, levels, coupling
python -m unittest nsm.concepts.test_concepts # …and docs/concepts.md is up to date
python -m unittest nsm.test_docs              # every example in the docs is the corpus
python -m unittest nsm.test_release           # release tables the same under any hash seed
python -m unittest nsm.test_booking           # replay the waiting lists from the published wording in all six languages
python -m unittest nsm.test_forms             # a title, a question first, a list, a table, a summary, a dialogue or a device adds nothing to the text
python -m nsm.guess                           # questions a reader could answer without the text
python -m nsm.guess --lang uk --all           # …and every fixed pattern, of each kind
python -m nsm.capacity                        # unique stories per draws, and scenes per second
python -m nsm.check                           # the whole pre-merge chain, in parallel; --fast: no capacity, release, guess
python -m nsm.check --scenario kettle_boils   # …and these scenarios on their own too
python -m nsm.ci                              # the quick part of nsm.check, as CI runs it
python -m nsm.diff                            # what this checkout does to the output, against origin/main
python -m nsm.diff HEAD~1 --lang en --out diff  # …against another commit, with both samples and their diff
python -m nsm.version --since origin/main     # a change to datasets/ has a version of its own
```

## The gate: `nsm.check`

`python -m nsm.check` runs every check at once, each as the command one
would type, in a process of its own:

- the validator under hash seeds 0–3 and seeds 0 and 1 (the order of a
  `set` follows the hash seed, so each needs a process of its own), and
  once per record kind of `validate.RECORDS` and per `--scenario`;
- the audit, the concept cards (`nsm.concepts --audit --draw`), the
  closure audit, twenty `defrule` records that must all be closed, and
  `pyflakes nsm explorer`;
- the unit tests (below), after the concept pictures and
  the release they read;
- the release, then `nsm.guess` on what it wrote, and the capacity
  curve (`nsm.capacity --no-speed`) at a lower priority.

Each step prints ok or FAIL, its time and the lines worth reading; at
the end comes `git diff --stat` of the generated files, and the exit
status is 1 if any step failed. **It rewrites committed files:** the
release rewrites `datasets/` and the tables of
[Datasets](datasets.md), and even `--fast` redraws
[Concepts](concepts.md) and `docs/img/*.svg`. Review that diff before
committing.

## CI

The workflows in `.github/workflows/` run on GitHub.

| Workflow | When | What | Time |
|---|---|---|---|
| `explorer.yml` | Markdown under `training/`, `experiments/`, `civilization_books/` or `docs/proposals/`, or the workflow itself | [Explorer coverage](#explorer-coverage) with a sparse checkout | short check |
| `light.yml` | changes under `training/` or `experiments/` | pyflakes and the tokenizer digit check | about half a minute |
| `ci.yml` | a pull request that changes more than `training/`, `experiments/`, `civilization_books/` and `docs/proposals/` | `python -m nsm.version --since` the base (a change to `datasets/` has a [version](datasets.md#versions) of its own), `python -m nsm.ci` (with `NSM_RELEASE_PENDING=1` when `datasets/` is left alone, [below](#the-docs-test)), then that `docs/` is committed as `nsm.concepts --draw` draws it. Two jobs share the steps. | about 3–4 min |
| `output.yml` | changes under `nsm/` except `test_*.py`, `nsm/ci.py` and `nsm/shared.py` | `python -m nsm.diff` against the base, on Python 3.10. Each of two jobs compares half the languages. | about 2–3 min |
| `full.yml` | on demand: the Actions tab, or the label `full check` | the whole `python -m nsm.check` | tens of minutes |
| `tag.yml` | a push to `main` that changes `datasets/stats.json` | tags the commit `datasets-v<version>` when the version is new | seconds |

A PR confined to Markdown in the root or `docs/` (except generated
`docs/concepts.md`), the licenses and `bench/` runs the docs tests and
the Explorer coverage tests.
When `bench/` changes, CI also checks its cases against the datasets,
runs the grading tests and checks its Python files with pyflakes. These
checks need PyYAML and run without a model.

The usual `nsm.ci` suite includes every test module
(found as `python -m unittest` finds it, so a new one needs no list),
the audit, the concept cards, pyflakes, the closure audit and twenty
`defrule` records, as many at a time as there are processors, the longest
first. CI runs it as two jobs, `--shard 1/2` and `--shard 2/2`, that share
the steps out by the seconds listed in `nsm/ci.py`; each step is in exactly
one, and a new test module needs no entry there. The edge and name tests
share a process so they can reuse lists of records (`nsm/shared.py`).
They and `nsm.diff` take only the first records from types that provide
`iter_records`. The translation tests check the full set while the
language and conversation tests check bilingual stories and chats.

CI checks out the version files first. With `--fetch-datasets` it adds
the language folders to the sparse checkout while the generator tests
listed in `EARLY` run. The generated examples can be checked immediately.
`nsm.test_release` checks the committed record boundaries after checkout
on release PRs. All other checks wait for the data, including new modules.
Local runs use the existing checkout.

`nsm.diff` makes a fixed sample twice, in this checkout and in the other
commit's `nsm/`: ten records of every kind, every story scenario among
them, in every language, with seed 0 and hash seed 0. Each CI job runs
up to six sample processes at once, one for each language and revision
in its shard. Locally, `--workers N` sets the limit, which defaults to the
CPU count. The report lists the kinds that are new, gone or changed.
With `--out`, the command writes both samples and their diff.
On a pull request the report is on the run's
page and the diff is an artifact. A difference only fails the run when
the pull request has the label `same output`, which is the guard for a
refactor: a change that must not alter what the generator says. Each
record has draws of its own, so the report names only the kinds a change
touched. A sample is not the release: a form none of its
records uses can change unseen, so `python -m nsm.release` and
`git diff datasets/` remain the whole test.

## Explorer coverage

Run `python -m unittest explorer.test_coverage` with the
[Explorer dependencies](../explorer/requirements.txt) installed. It renders
pages through FastAPI without starting a server. It needs the release
metadata but no record files, training runs or book texts.

- New record types from `nsm.core.kinds.RECORDS` and the CLI's `UK_ONLY`
  appear in the Guide before a dataset release. Give each a heading
  in [Record types](records.md) or map its section in
  [guide.py](../explorer/guide.py). Released counts link to examples in each language.
- The Guide must index tracked Markdown outside hidden directories, except
  agent instructions (`CLAUDE.md` and `AGENTS.md`). For a new location,
  add a narrow public pattern to [reference.py](../explorer/reference.py).
  Check links to renamed sections in the rendered reader.
- Public GET pages without path parameters need a link from Guide or the
  Graph navigation. Packs must provide an anchor for every scenario and
  action, and Bench must expose every case in each available language.

The normal and documentation-only CI selections include these tests.
The Explorer workflow also covers Markdown changes in the directories
excluded from the normal CI trigger.

## The forms: `nsm.audit`

`python -m nsm.audit` asks each language for every form its templates
and records need, derived from the roles rather than "everything for
everyone":

- **people:** every name, held-out name and role word in every person
  case; a role word for every family, work and neighbour role; the
  names a man's and a woman's in turn; each naming style says only
  `{first}`, `{surname}`, `{surname2}` and `{title}`, there is a title
  of each gender a style asks for, every drawn name and surname is one
  word, and train and the held-out names have enough of each gender;
- **things:** a word for every object and an object for every word,
  with the cases of a thing (the place cases for a home);
- **verbs and templates:** every verb in its tenses and genders, every
  slot's case, relative and clitic pronouns in every gender, counting,
  places, agreement, connectors, adjectives, told-back events, games,
  skills, pet names, and an answer «unknown»;
- **scenarios:** each scenario supported in every language it is told
  in;
- **record kinds:** the grammar section of each kind, including a unique
  question and two distinct situations per application role, unambiguous
  choices and disjoint training and validation passages;
- **definitions:** the frames of the `meaning` records and every card's
  lines — no card left out, no word twice, the card's line count, the
  card's molecules on each line and of a lower level, no word outside
  the language's NSM, no two definitions alike.


## The rules of `nsm.validate`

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
| `form` | a presentation form (`core/forms.py`) whose story is not the plain one, whose questions or answers differ from the plain text's, or whose question asked first has no frame after it |
| `listed` | a story told as a list whose lines are not an opening and items numbered 1, 2, 3…, whose item is not a whole sentence, says a pronoun before the name, repeats a sentence or leaves a slot, or whose questions are fewer or more than the plain text's, or answer yes, no or «unknown» otherwise |
| `table` | a story whose opening is a table without its line, its two heads or a row for each fact, with a cell that says a word neither the plain text nor the scene's people and things say, a pronoun before the name in the text after it, or other questions or answers than the plain text's |
| `summary` | a retelling that is not asked right after the plain story in one of the language's frames, that is not one sentence shorter than the story, says a word the scene's templates, verbs, people and things do not give, names someone outside the story or a thing twice; or other questions after it than the plain text's |
| `told` | a story told on request whose request is not one of the language's, or names a thing the scene does not have; whose answer is not the plain story; or with other questions after it than the plain text's |
| `dialogue` | a dialogue that is not two to four lines of whole sentences in the language's dash or quotes, whose speaker names themselves, does not name the other in their first line, tells what someone else did or does not say it in the first person; with no question, or an answer that is not the plain text's, one of the speakers or worded by the lines |
| `title` | a title with a word that is no form of a person or thing of the scene (the language's euphony allowed: «й учителька»), or with an end stop or an unfilled slot |
| `count` | a stated amount, in someone's hands or in a box, or a "how many" / "who has more" answer that does not follow from the moves before it, replayed from the text alone; a "how many fruits" that is not the sum of every fruit; a number outside 1–10 |
| `space` | a "where" chain, a "what is there" or an "is it there" answer that does not follow from where the text put things, or a "where — Helen has it" or "is it true that Helen has it" answer that does not follow from who took or gave what; an "is it there" "no" about a place the thing lies on inside its box; a "still there" about a spot the text never gave; a search where neither the text nor a lie in it («Ключ на полиці») put the thing; a failed search where the thing does lie |
| `know` | an "is it true that she (does not) know where it is" answer other than the last thing the text says about whether she knows |
| `trait` | two of a kind not told apart (no trait, or the same one); a trait the text never says; a "which one" or "who has the bigger one" answer that does not follow from who has what; "what colour" answered "we don't know" where the text says it, or of a counted group («вісім слив») |
| `time` | the evening before the morning (the next morning comes after it); a "when" answer other than the time word the text said ("we don't know" if it said none); a "what happened first" answer that does not follow from the time words (a step told with "before that" happened before the one told just before it); a "what happened after that" answer other than the next event by those words, a state between («Mom could reach it») left out; a "who had it at first" answer other than the first holder the text names; a "did she have it at first" answer other than that holder, or one asked of a family word where the first holder is a name (or the other way round) |
| `need` | an "is it true that she is thirsty" (hungry, tired, cold, warm, ill, can read) answer other than what the text gives: a line that says a need sets it, an action that brings or takes it away changes it whether the text says so or not, in the order things happened; a need asked that the text never says |
| `words` | a word record whose answer does not follow from the word or sentence it quotes, read from the question alone: a letter, a count of letters or words, a noun or a verb, the mark a sentence ends with; a «one and many» whose noun is not in the form the number takes; a letter's neighbour or kind, a vowel count, the size of the alphabet, a spelling, the word a spelling makes, or the first of two words, not as the grammar's alphabet gives it; what a thing named for something is for, or the name of a thing for something, other than the one `named_for` entry the question says |
| `symbolic` | a symbolic record whose answer does not follow from the data its question prints, read back from the question alone: a copied (in any of its formats), mirrored, reversed, counted-on, sorted, split, position-found, counted, inserted, deleted, replaced, swapped or doubled sequence other than the sequence as written gives; a sum, difference, product, quotient, remainder, power, factorial, comparison or digit sum, or its written steps (columns, long division, digit-by-digit products, an expression reduced, repeated halving or division by a base, Horner's rule, a byte shifted, a progression's terms, a Collatz walk), other than the expression or number as written gives; a base conversion, prime list, primality, divisor, bit length, byte values, bracket depth, balance, completion, flipped-bracket place, or a place on a ring after each move, other than the data as written gives; for a kind in words, an answer other than its numbers read back in the language's words give (`core/number_words.py`), in the form the question asks for, words or digits; a record of more lines than turns |
| `spelling` | a spelling record whose answer does not follow from the word it quotes, read from the question alone: a spelling, the word a spelling makes, a first, last or nth letter, a count of letters or of one letter, the word in capitals, in small letters or with a capital first, or the word without its marks, other than the quoted word gives; a look-alike other than the grammar's `twins` pairs, or one that does not name its alphabet; the first letter outside ASCII other than the word has, or at another place; the marked letters other than those the word has |
| `clock` | a clock record whose times and hours, read back from its words, are not the question's, or whose answer is not what a dial of half hours gives |
| `calendar` | a calendar record whose days, months and seasons, read back from its words, are not the question's, or whose answer is not what a week of seven days, a year of twelve months and four seasons of three give |
| `explain` | an explanation sentence that is no general rule, or a "why", "is it true" or "when" answer that does not follow from the rules the text says: "why" by two of them, from a time to a state to an effect; "is it true" by them and the opposites (cold and warm, dark and light); "when" by the state the effect needs |
| `science` | a science sentence that is no fact or rule of `core/science.py`, or a "why", "is it true" or "what of" answer that does not follow from what the text says: "why" by the thing's fact and the rule, "is it true" by a rule or its opposite (what floats does not sink), "what of" by the thing's material |
| `measure` | a comparison that is not so in life (a pencil heavier than a book), a shape said otherwise than it is, or a "which is heavier", "the heaviest", "is it true", "how many corners" or "which shape" answer that does not follow from what the text says, going on from one comparison to the next |
| `geography` | a sentence that is no capital, continent, language, direction or river the grammar can say, or is not so in the world; an answer that does not follow from what the text says: a city's continent and language through its country, a direction from one city to the next, a river's country through the capital it flows through |
| `grid` | points, read back from the drawing or from the numbers, that are not three points in three places on the grid; a text that is not what the grammar says of them; an answer other than the points give: a point's place, which of two lies farther right, left, higher or lower, the steps between two in one row or column, where a moved point ends up |
| `shape` | a drawing whose letters, read back, do not make the figure or the rays drawn (a corner moved, a line that is not theirs, four corners that are no square or rectangle); a text that is not what the grammar says of it; an answer other than the letters give: the figure, its sides or corners, an angle's kind by the dot product of its sides, whether P lies inside, the bigger angle |
| `numbers` | a number, read back from a question as its template writes it, whose answer is not the record's: a power, a root, the two whole numbers a root lies between, a fraction as a decimal or in lowest terms, the greater of two; a number line whose marks are not whole numbers in turn, a point off the line, or a point whose number, read from its column, does not give the answers; a triangle whose sides, read from its sentence, have no right angle at C, or do not give the sine, cosine or tangent answered; a side of a right triangle, a yes or no of three sides, a function's value or an angle the numbers do not give; a text that is not what the grammar says |
| `logic` | a sentence that is no statement or fact the grammar can say of the predicates and names; statements and facts, read back, that cannot all be so; a text that is not what the grammar says of them; a question of someone the record does not name, or of a predicate it does not; an answer other than what follows: yes where every world the record allows says yes, no where every one says no, «невідомо» otherwise |
| `relation` | a sentence that is no fact the grammar can say of the people the record names; facts, read back, that cannot all be so (born before oneself, two mothers, a brother who is a son); a text that is not what the grammar says of them; a question of someone the record does not name, or of two that one fact joins; an answer other than what the facts give: who was born earlier, first or last, how two are related, «невідомо» where the facts do not tell |
| `sequence` | a list, read back from the opening, that no rule of the eight families gives alone (for a broken one, no one place where one number breaks it), letters not of the language's alphabet or not a step apart, symbols that show no group twice; a text that is not what the grammar says of them; a question the grammar does not ask of that kind; an answer other than the rule gives: what comes next, at a place, before the first, which number breaks it, what it should be, the rule |
| `episode` | a story that is no errand, plan (of two ways or three) and tries the grammar can tell of the people it names, or more than one; a question of a way the plan does not have; a question the story does not settle (why of the first way, a counterfactual of what happened anyway or of an end the plan does not decide, giving up asked of a way that did not fail, the help or the words of no one else); an answer other than the plan and the tries give: why the next way, what would have happened had one way gone otherwise (the next way, or the goal reached or not), what was planned for a failure, how it ended, whether the person gave up when a way failed (only when it was the plan's last), whether there was an easier way, whether the person knew, and why the other one's words surprised them (what the person had been sure of) |
| `mind` | a sentence that is no event the grammar can say of the people the record names and its thing or box; events, read back, that break the rule (one out acts, one in comes back, a telling a third hears), a thing never put away, a box that holds what it says or that no one opens; a text that is not what the grammar says of them (a box opened before others is shown to them); a question of someone the record does not name; a question of surprise of one the text does not tell search or open the box once, or why of one who was not surprised; an answer other than the events give: where the thing is or what the box holds, what one believes, whether they know, what one thinks another believes, whether (and why) one who looked was surprised: what they believed just before was not so |
| `predict` | a sentence that is no push, turn, mesh, wall or lamp phase the grammar can say; a row whose letters do not run from A, a push of a letter not in it; gears that are not one machine; a lamp that names a colour twice or has just turned a colour it does not shine; a text that is not what the grammar says of the scene read back; a question the grammar cannot ask of it, or of the moment the lamp changes, or of when the colour already on comes on; an answer other than running the scene gives |
| `steps` | an opening that is not what the grammar says of one of the jobs, its steps in any order, or of a person who wants it done; tools, read back from the text, that lack one a step of the job takes or hold one that could do a step too (scissors for a knife); a step said done before what it needs; a question of a tool the job does not use, or one the grammar cannot ask; a step that takes more or fewer minutes than it does in life; a check that finds a step done before what it needs, or nothing left; an answer other than the job gives: where to start, what comes before a step, whether one step can come before another, what can be done now, which tool a step takes, what a tool is for, whether a tool is needed, when all is done, whether one waits, who finishes first, how long one would take alone, what is left, whether one did their part, who was to do a step |
| `estimate` | numbers, read back from the opening and the questions, that the grammar does not say so (with a person, a ride, a unit to round to); an equation an answer says that does not hold, or does not round the record's own numbers (each by the remainder, halfway up; a product's factors to their first digit); a number halfway where the rule is not said; an estimate that is the exact value; money too close to the cost to tell by an estimate; choices that do not go up ten times each, or none near the number; a count of seconds, minutes or hours a span does not have; an answer other than the arithmetic gives: the round number, the nearer one, the edge of what rounds to one, the estimate, whether a result can be right, the exact value and how far, enough or not, the change, when one gets there, the nearest choice |
| `people` | a sentence that is no work and age, no languages, no fact of where two live, or no group of one, the grammar can say of the people the record names; two ages closer than two years, or two people of one work; someone who speaks nothing; facts of where people live that do not join all of them once each; groups that are not a town and two others, too big, too small or too old, or one in a group longer than it has been; people at a company not all managed through one of them, two who manage each other, a chain too long or one who manages too many; a couple that is not a man and a woman of different ages, or whose wedding or child is not after they met or both in one year; three people not of both traits of one axis, or two told by one habit; a question the grammar does not ask of them, of how old one was when someone older was born, of what a fact already says, or of help for two who can talk or whom more or fewer than one can help; an answer other than the people read back give: the oldest, the youngest, who is older and by how much, an age then, who does what a work does, the work, whether two can talk and in which language, who speaks a language, who can help, whether two live in one place (yes, no or unknown, by the validator's own rules), where there are more people, how many besides one, what one started first, how old a group was then, whether one has been in it from the start, who manages someone directly, whom one does, who manages someone through others, who manages everyone, whether one manages another, whether two have the same boss, how old one was at a wedding or a birth, the years between them, which came first, who is of a trait, who will do what a trait does, what one is like, whether one is of a trait (known on its own axis only) |
| `propername` | a first line that, read back from the words of the language's lists of names in any of their forms, names no one set of people in one way the kind names them, or that the record's questions do not fit; a question that line cannot be asked, or asked twice; an answer other than the reading gives: the first name, the surname, a man or a woman, the name in the other order, a child's surname in the form of the child's gender (or a Spanish child's two), the name in the case the verb takes, the greeting by title and surname or by first name in the vocative; a gender, an order, a style or a role that comes more often than another of its kind |
| `figure` | an opening that no figure, thing and people of the grammar say, or that two say; a question the grammar does not ask of that figure, a quote the opening does not say, or a yes-no that asks neither what the figure means nor its opposite; a kind that asks yes more often than no, or less; an answer other than the figure's own: what it means, why its image fits, yes or no, its kind and the sign of it |
| `game` | a board, read back from the drawing, that no game of tic-tac-toe reaches (O first, two moves in a row, a move after three in a row); a text that is not what the grammar says; an answer other than the solver gives: whose turn, whether that player wins at once and where, where to block, who won, how many moves. A city chain whose cities, read back from the text, are not ones the game knows; an answer other than the solver gives: whether the rules were kept, which city broke them (none when two did), the next letter, which of three cities can come next. A pebble game whose moves, read back from the text, are not one to three of the pebbles there are or do not alternate between the players; an answer other than the search gives: how many are left, who moves, whether that one wins whatever the other does, how many to take to win, who wins if nobody makes a mistake, who won |
| `history` | a sentence that is no event or birth the grammar can say, or an event in a year it was not; an answer that does not follow from the years the text says: which came first or last, how many years from one to another, what came before the birth, whether an event did |
| `program` | a program that does not run or binds a name that is not the language's, or an answer that is not what the program does when run again from the text: what it prints, how many lines, the last one, how many times a line runs or a function is called, a word's index in a list, why a branch is taken; or what it computes, by the domain its names belong to |
| `application` | an unknown passage or question, mixed families, two options for the same role, or an answer that selects or copies the wrong passage |
| [`access`](access.md) | unknown prompts, wrong direction or quantity, claims without evidence, repeated or out-of-class list members, wrong calendar order and answers outside the possible readings of a word |
| `vocabulary` | a statement that is not the sentence of exactly one fact of the [book senses](book-vocabulary.md#the-book-senses); an answer other than that fact gives; a genus question that does not offer its answer, or offers a genus the sense has as the other option; a synonym said to mean a word the language does not define |
| `meaning` | a definition record that is not one of the language's frames around a card's word, or a definition and a frame; a definition that says a word neither the language's NSM nor one of the card's own molecules («узяв» for «взяв» is the same word), or a sentence that does not start with a capital; a word and a definition that do not name the same card both ways; a card asked other than once each way; a word of a card's `also` not asked once, or not answered with the card's word and its definition |
| `arithmetic` | an arithmetic record whose numbers, read back from its words (the longest phrase first: «тридцять один» is 31), are not the sum's, or whose answer is not what the operation gives, is above 100 (things: above 10), or for even and odd is not the word the number calls for |
| `talk` | a talk with an unfilled slot or one speaker twice in a row; a friend who was in the scene; one who says sorry for a wrong they did not do; a teller who names themselves instead of saying «я», or, in an apology, the one spoken to instead of «ти»; a "who said hello first", "who said sorry", "who asked", "how does she feel", "why" or yes-no answer the talk does not give; a bare «Чому?» not right after "how does she feel" of the same one; a chat clock that goes back or leaves the part of the day; in a group talk, an answer its lines do not replay to (who proposed, agreed first, did not want it, changed her mind or went home and why, was alone, called them, played), a child who says their own name or speaks after going home, one who both gave in and went home, a line about a child not in the talk, an opening that names other children than played together |
| `translate` | a request the grammar does not make, or one that names another language than the one the record translates into, or none; a text and its translation that are not the two tellings of one scene in the record's shape; a sentence asked of in quotes that is no question or answer of the scene, or not answered by the same one in the other language; a question after the text that is not one of the scene's in the record's own language, or answered otherwise than that telling answers it; a marker or slot left |
| `transfer` | an opening the language does not say, or one that tells the world otherwise (a city in the wrong half of the Earth, a thing of another material or not doing what its material does, a living thing not alive); a note's word of the wrong tense; options without exactly one right term; a question of what the text does not name; an answer other than the note's day, the half's season, the world's term, what the deciding feature carries over (and «can't tell» for one that decides nothing) or what the things seen say |
| `structured` | a record that breaks the corpus format (an empty line, a space at a line's end, over 640 characters); data that does not read in its format (`nsm.structured_read`: `json.loads` with no key twice, `csv.reader` by the header's separator, `yamlio` after a strict check of the indent, `html.parser` with a stack of open tags, a Markdown table with its row of dashes, lists, headings, `key: value` records, aligned columns; `text`, people told in sentences, by `nsm.structured_text`: each sentence the `people` records' profile or the city sentence, read with its slots open and told again to give the text back), a fence tagged with another format, a list whose lines name no column with no lead that names them; columns no schema has; a question the language does not ask of the table read back, of any of its columns, rows and values; an answer other than the rows read back give: the cell, how many and which rows, the rows a value or a number finds, the sum and its steps, the price times the count, the row with the most or the least, yes or no. A changed table (`transform`, `nsm.structured_change`): a request the language does not make of the table read back, one or two in a row; an answer other than the request applied by the validator's own code (rows sorted by the alphabet, columns dropped, kept, renamed or added, rows kept), in another format, or not written in the input's style (exactly, for a Markdown table, aligned text, JSON, CSV and TSV). A conversion (`convert`): a request the language does not make of the input to a format that holds its shape; an answer in another format, with other names or rows than the input's, or not in the default style or the one the request names. A repair (`repair`, `nsm.structured_repair`): valid data that does not read, or is not called valid; broken data that reads, or a fix that does not read or differs from it in more than the one place of a known mistake; an answer that does not say that mistake where the validator finds it from the two texts (the line, the column, a parser's message, the record, the field, the text before it or around it, the line quoted or marked with a caret, the fragment, a diff, an edge); a value filled in other than the one the sentence before the data gives. CSV is read with `strict`, so a quote opened and never closed does not read even in the last row |
| `pretend` | a question about the text the grammar does not ask; a text whose value is the world's, or more than one; a text that does not tell a fact of the thing or put the pet the question names; the question about the text answered otherwise than as the text tells it; the turn to the world answered otherwise than as the world says |
| `instruct` | a list or text the grammar does not open with; a turn no wording of the grammar asks, or one that asks for an edit the list cannot take (an item it lacks, an item it has already); an answer other than the list or text the turns make — sorted by the language's alphabet, a condition tested on the list as it is then, an undo going back one change, a rule kept by every answer until a turn drops it — or than the count, item, yes or no asked; an edit the list cannot take, or an undo with nothing to undo, answered otherwise than with the grammar's refusal; «still» asked of an item the list never held; a rule dropped that no one gave, or set over another without dropping it; a count asked «now» before anything was edited, or without «now» after; a name replaced otherwise than by the same form of the new name in every place |
| `kind` | a thing called by a kind it is not of, or by a kind another thing of the scene shares («поклала фрукт у кошик» with two fruits in hand); a kind word the text never says, hidden behind a pronoun; an "is it a kind of" answer the chain of kinds does not give |
| `family` | two people of the scene in one family role (two grandmothers); a parent or grandparent with two children who are not said to be brother and sister |
| `name` | a pet said to be called («Кота звали Вусик») or called out («Вусику!») by a name it was not given, or before it was given one; a "what is the cat called" or "is it true that the cat is called Fluffy" answer other than the name the text gave |

What it draws: 12 scenes per scenario, each told in every language
that supports it; 240 talks; 6 plots from every start of a goal
scenario; and one full pass of every record kind. A scenario a language
does not support is skipped there without a word; `nsm.audit` is what
reports it.

`python -m nsm.validate --scenario form` also checks 64
[fresh instructions](../training/README.md#fresh-instructions-within-the-planned-steps)
on each side of the name-pair split per language. The reader receives
only the prompt. It recovers a missing word anywhere in the quoted sentence
or reads both people's facts back with `together.read`, matches the
question to a predicate in any of its joinable forms and requires a
unique answer. It checks the number and option tasks as well.

The dataset builder also drops records that are not closed over the
lexicon and refuses to write a record with an unfilled slot.

## The tests

`nsm.check` discovers every test module in `nsm/` and `explorer/`.
Each also runs alone, as in `python -m unittest nsm.test_people`.

| Module | What it tests | Tests |
|---|---|---:|
| `nsm.test_docs` | every example in the docs is the corpus (below) | 5 |
| `nsm.test_release` | stable release tables, held-out records, level order and record boundaries in the committed datasets | 17 |
| `nsm.test_edges` | no leading or trailing whitespace in four generated records of every type in every language | 1 |
| `nsm.test_forms` | a presentation form adds nothing to the plain text, including when names are replaced by markers and restored | 36 |
| `nsm.test_choices` | fresh prompts round-trip as chat, gaps use words of at least four letters, reduced grammars keep facts distinct, and changing one fact switches the answer | 9 |
| `nsm.test_language` | the script used by each speaker and the answers in bilingual stories and talks | 5 |
| `nsm.test_conversation` | topic selection, sampling, recall, requests to switch languages, and the end that goes back to the text or asks which capital came first | 13 |
| `nsm.test_guess` | the patterns and the check of `nsm.guess`; «у», «на» or «під» in a yes-no about a spot does not give the answer; the three structured rules hold on the records and fail where they are broken | 20 |
| `nsm.concepts.test_concepts` | the cards are closed and levelled; [Concepts](concepts.md) and its pictures are current | 9 |
| `explorer.test_app` | pages, interactive tools and handling of missing data | 27 |
| `explorer.test_coverage` | [Guide coverage](#explorer-coverage) and section links | 6 |
| `nsm.test_grid`, `test_shape`, `test_numbers`, `test_logic`, `test_relation`, `test_sequence`, `test_mind`, `test_episode`, `test_predict`, `test_meaning`, `test_steps`, `test_estimate`, `test_people`, `test_propername`, `test_figure`, `test_game`, `test_words`, `test_spelling`, `test_symbolic`, `test_number_words`, `test_translate`, `test_pretend`, `test_transfer`, `test_instruct`, `test_structured` | one record type each: its answers found again by other means, and each checker of `nsm.validate` made to fire | 4–23 each |
| `nsm.test_packs` | the packs are read strictly: nothing `plan.problems` finds, and each thing it looks for found in a pack written to break it | 9 |
| `nsm.test_choice`, `test_couple`, `test_effort`, `test_ethics`, `test_motives`, `test_naming`, `test_social`, `test_tasks` | one pack each | 3–8 each |

Eleven record types have no module of their own: `arithmetic`, `clock`,
`calendar`, `explain`, `science`, `measure`, `geography`, `history`,
`program`, `talk` and `meaning`. Their checkers in `nsm.validate` are
what checks them.

Whether a record type's records are clean is `nsm.validate`'s to say
(`--scenario <type>`, once per type in `nsm.check`); the tests do not run
it again. A test that breaks records to see a checker fire hands the
checker only the records it broke, not every record of the type
again. A language is read from its files once per
process (`Language.load` is cached), so a test may load it as often as
it likes.

## The docs test

`python -m unittest nsm.test_docs` keeps the docs true to the corpus. A
`text` block in the README, in `datasets/README.md` or in a page of
`docs/` is records of the datasets: records apart by a blank line, a
record cut short by a line «…», and each part must be found as it is in
some language's train, valid or probe text. So an example cannot drift
from what the generator writes: when a release changes a record, the
test names the example to replace. A change and its datasets come in
two pull requests, so a change may show examples only its release will
make. CI sets `NSM_RELEASE_PENDING=1` on a pull request that leaves
`datasets/` alone (its hand-written changelog aside), and with it an example not found yet is named and
skipped instead of failed; the release's pull request, which changes
`datasets/`, checks every example. Locally, `NSM_RELEASE_PENDING=1
python -m nsm.check --fast` does the same before the release. A `yaml` block is lines of the
sources: each line, its comment left out, must be a line of some YAML
file in `nsm/`. A `python` block must run, a `bash` block must call
modules that exist, and every relative link must lead to a file and its
anchor to a heading there. A block of no kind (a directory tree, an
early rendering kept for comparison) is not an example and is not
checked.

## The guess check

`python -m nsm.guess` reads the released train records and masks the
people, things, colours and numbers of every question, so that the same
question about other people is one pattern. Where a pattern has 50
records or more and one answer in 90% of them, and the generator draws
that answer (a yes-no question about a story or a talk, «who had it at
first» or «who said hello first» where the text names two people or
more), the check fails: a reader could answer it without the text.
«First» with one person named is counted but never fails. A pack fails
where the guesser gets more than 90% of its answers right, or more than
its own line for the few packs that were above 90% already. It reads the train records of stories and talks in
`datasets/<lang>/records.yaml`. It runs after the release in `nsm.check`; what it
measures and how the scenarios keep it is in
[questions.md](questions.md#guessing-without-the-text).

The structured records are read back by their checker and held to three
rules of their own, each over 50 answers or more: a yes-no — of a cell,
or whether data is valid — is yes in 40% to 60% of them; the rows a
filter finds hold the table's first row no more than 10 points more
often than chance would put it there; one value is no more than half of
a column's looked-up cells.
