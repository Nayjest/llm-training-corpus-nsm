# bench — does a model trained on the corpus do what it teaches?

**Benchmark v7.0.0** tests whether a small model can apply what it
learned from [the corpus](../datasets/) to new stories, questions and
conversations. Each check earns one point for a correct reply in any
accepted form. There is no separate formatting score, except that a
check whose answer is a block of data (see [Formats](#formats)) wants
the data in the format it asks for.

| Language file | Cases | Checks | Skills |
|---|---:|---:|---:|
| German (de) | 76 | 173 | 11 |
| English (en) | 266 | 614 | 72 |
| Spanish (es) | 257 | 611 | 67 |
| French (fr) | 76 | 173 | 11 |
| Polish (pl) | 258 | 618 | 67 |
| Ukrainian (uk) | 261 | 629 | 67 |
| All files | 1194 | 2818 | 72 |

A **case** holds one text or conversation. Each question about it is
a separate **check**. A case without an `ask` list gives one check.
There are 2,609 explicit questions, 205 replies to a final chat turn and
four story continuations. 156 of the questions, 26 a language, are
answered with a block of data. The 72 skills are the union across files.
German and French cover `thread`, the tables and the formats, so their
rates describe a narrower set of skills.

The 2,818 checks contain **2,804 distinct prompts**. Four arithmetic prompts
each appear in four language files, adding 12 checks. Two bilingual
prompts each appear in two files, adding two more. No prompt repeats
within a file. The file determines the language breakdown even when a
translation asks for an answer in another language.

Local models also get [book cognition v2](books/README.md) in final
evaluation and `training.bench`. Its per-case sources, replies and scores
stay separate from the cases and totals described here.

```bash
pip install -r bench/requirements.txt
cp bench/.env.example bench/.env          # where the model is served
python bench/run.py --version             # benchmark version, separate from the dataset
python bench/run.py --check               # the cases against datasets/, no model needed
python bench/run.py                       # ask the model, print the score
python bench/run.py --lang uk --out uk.jsonl
python bench/run.py --lang uk --log       # and print each request and the whole response
```

Each answer is printed on its own line as it comes, numbered among all
the questions (`2/233  pass  uk.look_where  Де Олена шукатиме грушу?  → …`). In the
answer, the expected phrase it says is green and a rejected one red; a
`FAIL` is red and lists what was expected. `NO_COLOR=1` turns the colours
off. `--log` turns on ai-microcore's logging, which shows each prompt and
the whole response, before the bench extracts the first reply.

The model is reached through [ai-microcore](https://github.com/Nayjest/ai-microcore),
so any OpenAI-compatible server will do. `CHAT_MODE=false` in `.env` sends
the prompt to the text-completion API as it is. A variable `bench/.env`
sets wins over the same one set in the shell.

## Versions and comparisons

The [version registry](versions.json) records the check count and SHA-256
digests of the ordered items and the grader. Version 1.0.0 names the
previous 977 checks, preserved in [the study snapshot](../experiments/confirm_sat/cases.json)
with the [first-line grader](../training/bench_v1.py). Older 881- and
925-check studies use that grader with their own frozen inputs.

Version 2.0.0 rebalances choices, clarifies questions, expands accepted
phrases and changes how explanations, equations and copied prompts are
graded. Equal denominators do not make results comparable. Rerun changed
prompts. For unchanged ones, rescore the same complete replies under one
version and report how many checks were shared. Keep generation settings
and chat layout consistent.

Version 3.0.0 keeps every check of 2.0.0 with the same grader and adds
809 checks in 270 cases for the packs and record types no case reached
before (see [Skill, not recall](#skill-not-recall) and the
[coverage proposal](../docs/proposals/bench-coverage.md)). Compare a
2.0.0 score only with the 977 shared checks of a 3.0.0 run.

Version 4.0.0 rewords the questions of the `para_<n>_new` cases,
because the corpus now asks story questions as requests, with the thing
first, after «То …» or "So …", with a tag and as a statement then «Чому?».
The new questions ask the same facts another way: through a verb that
implies the fact ("Whose is the ball now?", «Кому Андрій віддав
парасольку?»), a passive, a hedge after the question ("…, do you think?",
"…, I take it?"), «… Так чи ні?», «chyba», «Al parecer, … ¿Es correcto?»,
a sum told before the question, or a choice of two (about one case in
three). No question matches a question template of
`nsm/langs/<lang>/grammar.yaml` of its language, and `--check` keeps
each out of train, valid and probe; a form can still be one another
language's corpus uses. A `para_new` score of 3.0.0 does not compare with
one of 4.0.0. The grader of 4.0.0 also reads the result after the
corpus's arithmetic closers in every language («⇒ 4.», «Виходить 4.»,
"So we get 4.", «Es kommt 4 heraus.»), which 3.0.0 graded by the first
number of the derivation, and four older choices (whose turn in
tic-tac-toe in three languages, which hundred 6,049 is closer to) reject
the other option, so repeating both options no longer passes.

Version 5.0.0 keeps the grader of 4.0.0 and changes 15 cases that the
0.34.0 corpus reached. Its clock now asks "in N hours" up to 23 hours
and its calendar "in N days" up to 21 days, so `clock_later` asks 25
hours and `calendar_later` 30 days (the same answers, still a step train
never takes). `grandparent_died` asks «Why was Grace sad?» without
"very", a form train lacks, since train now answers half of «Why was N
very sad?» with Grandma. `uk.easter_egg` gives Оля two eggs and
`uk.all_in_the_box` takes a pear from the green ones, so train's most
usual answers («Одне яйце.», «Жовта.») fail. `en.family` and
`en.grounding_language` name Henry and Tony, whose possessives train
has. A score of 4.0.0 compares with one of 5.0.0 only on the shared
checks.

Version 6.0.0 keeps every check of 5.0.0 with the same grader and adds
312 checks in 64 cases on tables, JSON and YAML (see [Tables](#tables)).
Compare a 5.0.0 score only with the 1,786 shared checks of a 6.0.0 run.

Version 7.0.0 keeps every check of 6.0.0 and adds 720 checks in 320
cases: the six skills of [Formats](#formats) in all six languages (270
cases, 474 checks), the tables, JSON and YAML of 6.0.0 in German and
French (32 cases, 156 checks), and twins of the JSON and YAML cases of
Spanish, Polish and Ukrainian with English keys (18 cases, 90 checks).
Its grader adds the `block` rule, which grades a reply of several lines
as data, and the runners keep such a reply whole to its closing fence.
A phrase check is graded as in 6.0.0, so a 6.0.0 score compares with a
7.0.0 one on the 2,098 shared checks.

The API runner and `training.bench` save `bench_version` and the case
`text` in every new JSONL row. Training totals also carry `bench_version`.
An older file without this field is unversioned. Its dataset version
alone cannot identify the questions or grading rules. Explorer shows the
live inventory at `/bench` and the recorded scores at `/answers`. It
compares only text across different benchmark versions.

When changing prompts, phrase lists, order or scoring, bump `VERSION`
in [run.py](run.py), append a registry entry and update this inventory.
The release test in [test_run.py](test_run.py) verifies the digests.
Use a new major version for incompatible scores. Documentation changes
alone need no new version.

## How a case is asked

For each question the prompt is the text, then the question in the
corpus's format, and the model writes the answer. For example,

```
Megan put her cup under the bed and went out. Paul moved it into a bag on the table, and then Megan came back.
> Where will Megan look for the cup?
<
```

Without an `ask` list the model replies to the final `>` turn ending
in a `<` marker or finishes an incomplete text (`…thought that the cup was still` → `under the bed`).

## How replies are graded

A check with a `block` answer is graded by the reply's data (see
[Formats](#formats)). For every other check the runner joins wrapped
lines and ignores Markdown fences. A leading
Markdown quote such as `> 3` can be an answer. A number on a line of
its own stays separate from a following calculation or explanation. A new
dialogue turn ends the reply. If the model starts by replaying the
last user turn or a sequence of turns from the end of the prompt, the
runner keeps the reply after that exact sequence. A newline stop in
the model settings still limits generation to one line.

The grader skips a copied passage or question at the start of a reply,
even with different casing, spacing, punctuation, Markdown or an answer
label. A copy with no answer left earns no credit. For a reply of at
least ten words with two sentence endings, it also checks whether the
whole reply reproduces the story with one word omitted or replaced.
A name, a selected fact from a longer passage, and an earlier answer
the user asks to hear again can still earn credit.

When a model shows its work, the grader looks for an explicit result
such as “Final answer: 3”, a concluding sentence or the result of an
equation. This lets “90 − 47 = 43” earn credit for 43 even when 47 is
a distractor. A direct “No.” can still be followed by an explanation.
An opening statement such as “Kate has 3 pears (3 + 7 = 10)” keeps
its stated quantity. “Kate has 8 pears. 8 − 5 = 3.” fails a check for
three. The grader uses the same phrase lists for short and long replies.

For an explicit question, the grader reads the first substantive
sentence of the selected reply. It skips short acknowledgements and
single words repeated from the question when they contain no answer.
A phrase starting in that sentence can finish in the next one, as in
“She started with ten. She has three left.” A matching word in an
unrelated later sentence does not count. Chat replies and text
continuations have no sentence limit.

Within the selected reply, the first match must be in `expect`.
For example, “Стіл важчий за ключ” answers “стіл” even if “ключ” is
in `reject`. Listing both options without selecting one fails. Where
two phrases start at the same word, the longer one takes precedence.
With `reject: [no se sabe]`, “No se sabe” does not answer “No”. With
`reject: [bag under the bed]`, “In the bag under the bed” does not
answer `bag`.

An explanation after a correct answer is allowed. A case can specify
which reasons to accept by listing longer phrases for that answer.
With `expect: [Ні, "Ні: … купила б молоко"]`, both «Ні.» and «Ні, бо вона
купила б молоко» pass. «Ні: вона позичила б м'яч» fails. A colon after
a word in a phrase matches a colon, a dash or a word for "because".
The matcher checks listed phrases. It cannot verify every claim in
an explanation or every intermediate calculation.

Phrases match in any case and as whole words (`no` is not said by
"know"), and numbers are whole too: `4 7 0 3 9` is not said by "4 7 0 3
9 9", nor `12` by "10/12". Any apostrophe stands for another (`п'ять`,
`п’ять`, `пʼять`), and any run of spaces or of markdown's `*` for one
space (`en la **caja**`). `…` in a phrase stands for any words: `Kate …
6 years` is said by "Kate is older than Paul by 6 years". Every question
is asked on its own: the model never sees its own answers. The score is
printed per skill, per language and in all; `--out` keeps every answer,
to compare two models item by item. `python -m unittest bench.test_run`
tests the grading on real answers of trained models.

## Choosing between two answers

Keep a short choice when producing a whole sentence would distract from
the skill being tested. Use an open question when the answer could be
a tie or the story leaves it unknown. Keep all paraphrases of one fact
consistent and vary the correct position across stories and languages.

| Language | Yes | No | First option | Second option |
|---|---:|---:|---:|---:|
| German | 22 | 22 | 2 | 2 |
| English | 79 | 80 | 10 | 10 |
| Spanish | 82 | 83 | 10 | 10 |
| French | 22 | 22 | 2 | 2 |
| Polish | 84 | 83 | 9 | 10 |
| Ukrainian | 88 | 87 | 11 | 10 |
| Total | 377 | 377 | 44 | 44 |

These are counts of checks by prompt language. Yes/no includes
questions with an explanation in the reference and four that ask for
another language. A single position or polarity should win at most half
the time, rounded up. The unit tests check this overall and per language.
An echo of the question or both alternatives does not count as a choice,
and a choice that names its answer names a rejected option too.

Balance removes the advantage of always choosing one side. Uniform
guessing still averages 50% on these 842 checks if the model identifies
the choices and expresses them in the requested language. With no
other answers correct that contributes 421 of 2,818 points on average.
This is a reference for interpreting the single score. There is no
guessing penalty. The remaining questions can also have predictable
answers, so 421 is not a chance estimate for the entire benchmark.

For symbolic tasks the requested result is sufficient. The subtraction
and integer division cases retain their historical IDs for comparisons.
The wording and grading have changed, so rerun changed prompts before
comparing models across versions.

## The chat probe

English, Spanish, Polish and Ukrainian each have 30 chat checks.
The cases of skill `chat` ask what a person types into a chat, not the
corpus's own question forms: a bare expression («1+1=», «1+1=?»,
«2+2*2»), numbers in words with no mark, a word for times («скільки 9
на 7»), lower case with no final mark, a typo (`new_words`), the
assistant's likes in a stated role, and the chat itself («Що я
спитав?», «повтори»). The accepted phrases use the requested language.
For example, the Spanish capital check accepts “Varsovia” and the
Ukrainian one accepts “Варшава”. Digits work across languages. The
matcher does not classify the language of the whole explanation.

Eighteen more ([chat gaps](../docs/proposals/chat-gaps.md)) were written
before the records that teach them, worded unlike any record: a fact
asked as a request or offered for a yes or no («Рим — столиця Франції,
так?»), «А Німеччини?» after a capital, what the model knows about a
thing («Хто такий кіт?»), a reason asked with no text, a dog's name
that the speaker never mentioned, the name of a program in a stated role,
typos, typed questions after a text, the first question of the chat,
its own last answer, two operations with a minus, and a difference in
words. These 18 are included in each set of 30.

## Translation

The cases of skill `translate` ([translation](../docs/proposals/translation.md))
were written before the records that teach them: a word into another
language, a word of another language explained, a sentence of the
corpus's own scenes into and out of the file's language, a question
translated rather than answered, a text in one language with its
question in another, a request to answer in another language, the
language a sentence is written in, and a chat that switches language.
There are ten checks each in English, Spanish, Polish and Ukrainian.
Words outside the training vocabulary are listed in
`new_words`, which also lets a case show their letters.

## Wordings and grounding

Two probes of the [dialogue](../docs/proposals/dialogue.md) proposal
cover English, Spanish, Polish and Ukrainian.

- **Wordings.** Ten texts per language give 20 familiar and 60 new questions.
  The case `para_<n>`, skill `para_seen`, asks each fact once, worded as
  the records word such a question. The case `para_<n>_new`, skill
  `para_new`, has the same text and asks each fact three more ways that
  no record uses: a verb that implies the fact («Кому Андрій віддав
  парасольку?», "Whose is the ball now?"), a passive, a hedge after the
  question, a sum told first, «Так чи ні?» or a choice of two. The
  two skills' scores differ only by the wording, and the gap between
  them is what lever L1 should close.
- **Grounding.** Ten cases per language, skill `grounding`, where a
  world sentence of the corpus or a scenario's usual answer would be
  wrong for the text. Examples: a person named like a capital, an icicle
  melting in a cold house because it is put on the stove, a game where
  the garden is a country. The text's answer comes first in `expect`, and
  the world's answer is in `reject`. This is lever L2.

Grounding has 66 checks in total, with 16 in English, 13 in Spanish,
17 in Polish and 20 in Ukrainian.

## Longer conversations

All six languages have 15 `thread` cases and 16 checks each, giving
96 checks. The conversation in `text` supplies the previous replies.
The model answers each follow-up independently. The [dialogue proposal](../docs/proposals/dialogue.md)
describes the original design. The checks include the following.

- a pronoun for a person named two or three turns before («А чому вона
  дала йому яблуко?»);
- «А друга?», "And the other one?", after one of two things;
- a correction from the user, after an answer about the wrong person or
  thing («Ні, я про Олю.»);
- a story asked again after two other topics, and the model's own first
  answer of a kind («Яку столицю ти назвав першою?»);
- a fourth and a fifth question on one story.

The second group of five cases per language includes returning to an
earlier topic, asking about a second object or person and correcting
the assistant. Historical results on subsets of 44 or 60 questions
use earlier versions of this probe.

## Tables

Every language has five cases of skill `table` and 24 checks, and
three each of `json` and `yaml`, 15 checks each; Spanish, Polish and
Ukrainian have three more of each, below. A table case opens with a Markdown table, as
`nsm.core.forms.table` writes one, and has a twin of skill
`table_prose`, id ending in `_prose`, that tells the same facts as
prose and asks the same questions. The two skills differ only in the
layout, so the gap between their scores is what the table costs.

Train's tables have two columns («Хто | Що» or «Що | Де») and two or
three rows. `table_who_what` and `table_what_where` keep that shape
with three rows of new names and things, then a sentence that changes
one of them (`transfer`). `table_four_rows` and `table_six_rows` have
more rows than train shows, and `table_three_columns` has a third
column, «Хто | Що | Де» (`beyond`).

Skills `json` and `yaml` lay the rows of `table_who_what`,
`table_what_where` and `table_three_columns` out as a JSON list of
objects and a YAML list of mappings, with the same text after them and
the same questions. Their keys are English (`who`, `what`, `where`) in
English, German and French. In Spanish, Polish and Ukrainian the cases
of 6.0.0 keep the table's header words as keys («хто», «що», «де») and
stay `beyond`. Each has a twin, id ending in `_english`, with English keys,
as every JSON and YAML key of the structured records is (`transfer`).
Train shows neither format, nor the characters `{` and `}`, which the
JSON cases name in `new_words`. The `_prose` twins are their control too. `python -m training.forms` gives
the same comparison on valid and probe, by the form each story record
is laid out in.

## Formats

The six `data_*` skills of the [formats proposal](../docs/proposals/formats.md)
(§9.1) give data in a table, a list or a file and ask about it. Every
language has the same 45 cases and 79 checks:

| Skill | Cases | Checks | What the cases ask | Generalizes |
|---|---:|---:|---|---|
| `data_read` | 10 | 30 | three questions a case (a value, a count, rows found by a value or a number, a sum, the most or the least, yes or no) in CSV, TSV, `key: value` records, aligned text, an HTML list, a nested Markdown list, Markdown headings, JSON two levels deep, a YAML mapping holding a list of mappings, and a Markdown table of eight rows with alignment colons | `transfer` 6, `beyond` 4 (six columns, the JSON, the YAML, eight rows) |
| `data_read_prose` | 5 | 15 | the CSV, `key: value`, aligned text, HTML list and headings cases told as sentences, with the same questions | `transfer` 5 |
| `data_order` | 6 | 6 | rows sorted by a number and by a word, the keys of JSON and YAML sorted, a Markdown table and aligned text aligned | `transfer` 4, `beyond` 2 (seven rows) |
| `data_transform` | 6 | 6 | a column added by a rule and from sentences, a column dropped, a key renamed, two fields kept and then sorted, records kept by a number and written as CSV | `transfer` 4, `beyond` 2 (two requests no record chains) |
| `data_convert` | 10 | 10 | four pairs probe holds out, three pairs of train on new rows, values with a comma quoted in CSV into JSON, seven rows of JSON into YAML, eight rows of a table with alignment colons into CSV | `beyond` 6, `transfer` 4 |
| `data_repair` | 8 | 12 | four broken inputs (a comma missing in JSON, a YAML indent, a CSV row a value short whose value a sentence gives, an `<li>` not closed), each asked whether it is valid and then fixed, and four valid ones (JSON, YAML, a Markdown table of six columns, a TSV of seven rows) asked whether they are valid | `transfer` 6, `beyond` 2 |

`data_read` and `data_read_prose` differ only by layout: the five
`data_read` cases with a twin, id ending in `_prose`, ask the same
questions of the same facts, so the gap between the two skills is what
the layout costs. `data_convert` asks four of the pairs of formats that
probe holds out (`held.pairs` of `nsm/core/structured/schemas.yaml`):
a Markdown table as TSV, CSV as aligned text, JSON as an HTML list and
YAML as a Markdown table. No case uses the schemas probe holds out
(`plants`, `trips`) or the tasks it holds out in a format (`held.cells`).
The word sort takes words whose order by code point is not the
alphabet's: «Є» and «І» in Ukrainian, «Ł» in Polish, an umlaut or
an accent in German, French and Spanish. English letters sort by code
point as by the alphabet, so its case is a plain sort.

Names follow the records: JSON and YAML keys are English, tables and
lists name their columns in the language (the TSV of six columns has
English headers, as half the records' CSV and TSV do), and a conversion
keeps English names in every format. The questions and requests are the
records' own wordings from `nsm/langs/<lang>/structured.yaml`, except
the questions of the five cases with a prose twin, which are worded to
read well of both. Most words a case says that train lacks are those
the structured records bring, which the datasets do not hold yet; the
cases name them in `new_words` until the datasets have them.

A request whose answer is data has `block:` in place of `expect:`:

```yaml
    - q: "Sort the rows by the “Age” column, from smallest to largest."
      block:
        format: csv            # nsm.structured_read reads the reply as this
        order: [rows, keys]    # the rows' order and the columns' order count
        text: |-
          Name,Age
          Paul,19
          Kate,34
```

The grader takes the reply's first fenced block, or the whole reply if
it has none, and reads it and `text` as `format` with
`nsm.structured_read`, the validator's readers. It passes when the two
hold the same columns and rows: the columns in their order where `keys`
counts, else matched by name; the rows in their order where `rows`
counts, else in any order. A value is compared as data. The spaces
around a word do not count, but a number is neither its digits in
quotes nor a yes-no. CSV with semicolons is CSV. With `exact: true`, for
a table to align, the lines must equal the text's, spaces at the ends
of lines aside. A reply in another format, or one the reader cannot
read, fails. Both runners let a reply that opens a fenced block run to
its closing fence or to 400 new tokens, and keep it whole as the
answer.

## Skill, not recall

A case can pass for three reasons other than the skill it names: train
holds its question with the same answer, the answer train usually gives
to that form of question happens to be right, or the model always says
"yes". The cases that name a pack or record type no case reached before
v3.0.0 (the section of each file before the tables), the table
cases and the formats cases say what they generalize and keep rules against all three, which
`--check` enforces:

- `generalizes` says what is new: `transfer` (a taught skill on names
  and wording no record has), `twist` (the scenario's usual answer is
  wrong here: a witness who keeps silent, Grandma rather than Grandpa,
  an even ring of gears that does not jam), `beyond` (a range train never
  shows: 46 pebbles where train has 5 to 40, a surname it never spells)
  or `compose` (two packs in one story). `novelty` says how, `subskill`
  names the record's question (`game.pebbles.can_win`), and `form` says
  whether the questions are worded as train words them (`seen`) or not
  (`new`).
- Its yes/no questions take both answers, so a constant "yes" fails it.
  A repair case asks of one input whether it is valid; its skill then
  holds as many valid inputs as broken ones in the file.
- A question that train's most usual answer to its form would pass
  (half or more of at least five answers), or whose question and answer
  train holds as they are, needs another question of the same form in
  the case that this answer fails. "Who died?" → "Grandpa" is what
  train says; the case makes Grandma die. "Do you know where Paul
  lives?" → "We don't know" is paired with "Do you know where Kate
  lives?" for a Kate the text places in Riga.

The score is also summed by `generalizes`: a model that passes
`transfer` but not `twist` follows the scenarios rather than the text.

## A case

Cases live in `cases/<lang>.yaml`, the language taken from the file's name.
A case that asks the same thing in another language keeps its id, so
`en.look_where` and `pl.look_where` can be set side by side.

A text takes train's words, not its sentences. It reads as a native
speaker would tell the scene, in that language and not as a translation:
things that are together come in together, a person's next action is
joined to the last, a repeated noun becomes a pronoun or goes. Some of
train's own texts list one fact per sentence («Біля Софії лежала слива.
Книжка лежала біля Софії.»); such a text is not a model to copy. Only
the questions keep the corpus's forms, so the model knows what is asked.

```yaml
- id: look_where                   # unique in its file
  skill: belief                    # the score is summed per skill
  checks: first-order false belief; the one who was away looks where they left the thing
  related: [moved_while_away, false_belief, mind]   # scenarios and record types that teach it
  novelty: the story stops before the search; train asks "Where will X look?" only in mind records
  text: |-
    Megan put her cup under the bed and went out. Paul moved it into a bag on the table, and then Megan came back.
  ask:
    - q: Where will Megan look for the cup?
      expect: [under the bed]      # any of these passes; the first is the corpus's own answer
      reject: [bag]                # any of these fails, if said before what is expected
    - q: Is it true that the cup is in the bag?
      expect: ["yes"]              # quote yes, no and numbers: YAML reads them otherwise
      reject: ["no"]
```

Without `ask`, `expect` and `reject` stand at the top of the case and
the model continues `text`. `new_words` names words a case says on
purpose although train never shows them, such as the held-out names
Robert and Emma.

The first phrase of `expect` is the answer the corpus would give
(`бабусею`, `6 years`). The others are other ways to say the
same: another form of the word (`бабуся`), or the words of a chat model
asked to compare (`six years`, `cannot be determined`). A question
whose answer is a person also takes the bare name (`Grace` besides
`Grace has it`), with the other people in `reject`.

A phrase of `expect` names what makes the answer right, so that a wrong
answer cannot say it: the person in a reason (`Grace was thirsty`, not
`thirsty`, which "Because Daniel was thirsty" says too), and the reason
after a yes or no (`Ні: … купила б молоко`), besides the bare `Ні`. A
wrong answer that starts as a right one goes in `reject`, long
enough to be what is said: `ask the neighbour for` against `ask the
neighbour`, with `ask the neighbour for some` in `expect`.

## What `--check` makes sure of

- the text is in none of `train.txt`, `valid.txt`, `probe.txt` of its
  language (whitespace aside), so the model has not seen it;
- every word of the text, the questions and the first phrase of each
  `expect` is a word form of `train.txt`, except `new_words`, and every
  character is one train has or a word of `new_words` has: a model cannot be asked in words it never
  read, and the corpus's own answer is one it can write;
- the questions of skills ending in `_new` are absent from all three splits;
- every `expect` and `reject` is a string, and no two cases share an id;
- a `block` has a `text` and a `format`, an `order` among `rows` and
  `keys`, and a text that reads as its format and passes itself; its
  words are held to train as the first phrase of `expect` is;
- every name in `related` is a scenario or record type of that
  language's datasets (`stats.json`), so a case does not point at
  something train no longer has.
- a case with `generalizes` has `subskill`, `form` and `novelty`, both
  answers among its yes/no questions (or one, and a skill that balances
  them), and no question that train's usual
  answer passes without a question of the same form that it fails (see
  [Skill, not recall](#skill-not-recall)).

It checks against `datasets/`. A model trained on a corpus built
another way (`python -m nsm --n …`) may have read other texts. After a
release, `--check` shows any word train no longer has. It cannot tell
whether a text is natural: read each new or changed text aloud.
