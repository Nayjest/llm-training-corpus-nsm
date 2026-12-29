# bench — does a model trained on the corpus do what it teaches?

A small benchmark for the models trained on [`datasets/`](../datasets/).
Each case is a short text that no dataset holds, written only in words
train shows and in the corpus's own record format, with questions about
it. The model is asked to continue the text, not to chat; its answer is
checked for the phrases a right answer says.

Local models also get [book cognition v2](books/README.md) in final
evaluation and `training.bench`. Its per-case sources, replies and scores
stay separate from the cases and totals described here.

```bash
pip install -r bench/requirements.txt
cp bench/.env.example bench/.env          # where the model is served
python bench/run.py --check               # the cases against datasets/, no model needed
python bench/run.py                       # ask the model, print the score
python bench/run.py --lang uk --out uk.jsonl
python bench/run.py --lang uk --log       # and print each request and the whole response
```

Each answer is printed on its own line as it comes, numbered among all
the questions (`12/48  pass  uk.look_where  Де груша?  → …`). In the
answer, the expected phrase it says is green and a rejected one red; a
`FAIL` is red and lists what was expected. `NO_COLOR=1` turns the colours
off. `--log` turns on ai-microcore's logging, which shows each prompt and
the whole response, before the bench extracts the first reply.

The model is reached through [ai-microcore](https://github.com/Nayjest/ai-microcore),
so any OpenAI-compatible server will do. `CHAT_MODE=false` in `.env` sends
the prompt to the text-completion API as it is. A variable `bench/.env`
sets wins over the same one set in the shell.

## How a case is asked

For each question the prompt is the text, then the question in the
corpus's format, and the model writes the answer:

```
Megan put her cup under the bed and went out. Paul moved it into a bag on the table, and then Megan came back.
> Where will Megan look for the cup?
<
```

A case without questions is a text cut off mid-sentence, and the model
finishes it (`…thought that the cup was still` → `under the bed`).

## How replies are graded

The runner joins wrapped lines and ignores Markdown fences. A new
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
The grader uses the same phrase lists for short and long replies.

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
| English | 21 | 22 | 2 | 3 |
| Spanish | 17 | 18 | 3 | 3 |
| Polish | 18 | 17 | 5 | 4 |
| Ukrainian | 20 | 20 | 5 | 5 |
| Total | 76 | 77 | 15 | 15 |

These are counts of checks by prompt language. Yes/no includes 12
questions with an explanation in the reference and four that ask for
another language. A single position or polarity should win at most half
the time, rounded up. The unit tests check this overall and per language.
An echo of the question or both alternatives does not count as a choice.

Balance removes the advantage of always choosing one side. Uniform
guessing still averages 50% on these 183 checks if the model identifies
the choices and expresses them in the requested language. With no
other answers correct that contributes 91.5 of 977 points on average.
This is a reference for interpreting the single score. There is no
guessing penalty. The remaining questions can also have predictable
answers, so 91.5 is not a chance estimate for the entire benchmark.

For symbolic tasks the requested result is sufficient. The subtraction
and integer division cases retain their historical IDs for comparisons.
The wording and grading have changed, so rerun changed prompts before
comparing models across versions.

## The chat probe

The cases of skill `chat` ask what a person types into a chat, not the
corpus's own question forms: a bare expression («1+1=», «1+1=?»,
«2+2*2»), numbers in words with no mark, a word for times («скільки 9
на 7»), lower case with no final mark, a typo (`new_words`), the
assistant's likes in a stated role, and the chat itself («Що я
спитав?», «повтори»). Each passes only in the language it was asked in:
an English "Yes." to a Ukrainian question is in `reject`.

Eighteen more ([chat gaps](../docs/proposals/chat-gaps.md)) were written
before the records that teach them, worded unlike any record: a fact
asked as a request or offered for a yes or no («Рим — столиця Франції,
так?»), «А Німеччини?» after a capital, what the model knows about a
thing («Хто такий кіт?»), a reason asked with no text, a dog's name
that the speaker never mentioned, the name of a program in a stated role,
typos, typed questions after a text, the first question of the chat,
its own last answer, two operations with a minus, and a difference in
words. Thirty in each language, scored with the rest.

## Translation

The cases of skill `translate` ([translation](../docs/proposals/translation.md))
were written before the records that teach them: a word into another
language, a word of another language explained, a sentence of the
corpus's own scenes into and out of the file's language, a question
translated rather than answered, a text in one language with its
question in another, a request to answer in another language, the
language a sentence is written in, and a chat that switches language.
Each is worded unlike the records will be («Як буде англійською …»,
«Переклади англійською: …» on one line). Ten in each language. The words
of the other language, and the requests no record says yet, are in
`new_words`, which also lets a case show their letters.

## Wordings and grounding

Two probes of the [dialogue](../docs/proposals/dialogue.md) proposal,
written before the records that teach them:

- **Wordings.** Ten short texts in each language, each with two facts.
  The case `para_<n>`, skill `para_seen`, asks each fact once, worded as
  the records word such a question. The case `para_<n>_new`, skill
  `para_new`, has the same text and asks each fact three more ways that
  no record uses: a request («Скажи, у кого тепер парасолька.»), another
  word order, a colloquial word, a lead-in, a tag or a choice of two. The
  two skills' scores differ only by the wording, and the gap between
  them is what lever L1 should close.
- **Grounding.** Ten cases in each language, skill `grounding`, where a
  world sentence of the corpus or a scenario's usual answer would be
  wrong for the text. Examples: a person named like a capital, an icicle
  melting in a cold house because it is put on the stove, a game where
  the garden is a country. The text's answer comes first in `expect`, and
  the world's answer is in `reject`. This is lever L2.

Every word is one train shows, so neither probe needs `new_words`.

## Longer conversations

Lever L4 of the [dialogue](../docs/proposals/dialogue.md) proposal, also
written before the records that teach it. Ten cases in each language,
skill `thread`, each a chat of five turns or more whose last turn points
back:

- a pronoun for a person named two or three turns before («А чому вона
  дала йому яблуко?»);
- «А друга?», "And the other one?", after one of two things;
- a correction from the user, after an answer about the wrong person or
  thing («Ні, я про Олю.»);
- a story asked again after two other topics, and the model's own first
  answer of a kind («Яку столицю ти назвав першою?»);
- a fourth and a fifth question on one story.

The chat so far is in `text`, with the answers a model should have
given, and only the last turn is asked. On datasets 0.23.0 the three
L models pass 13, 14 and 7 of the 44 questions. None of them passes a
correction or the first answer of a kind.

A second round adds five cases in each language for the moves L4's
first records did not teach (F43): a story asked again after two other
topics, of the other person or the other thing («А що купила Марта?»),
«А другий?» of the second of two balls, and how many the other person
has, asked bare («А в Остапа?») or as a correction («Ні, я про
Данила.»). German and French have the fifteen `thread` cases and no
others yet. On datasets 0.25.0 the three L models, trained on four
languages, pass 10 of the 60 new questions in uk, en, es and pl, and
1–5 of 6 at most of any case in German and French.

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
- every `expect` and `reject` is a string, and no two cases share an id;
- every name in `related` is a scenario or record type of that
  language's datasets (`stats.json`), so a case does not point at
  something train no longer has.

It checks against `datasets/`. A model trained on a corpus built
another way (`python -m nsm --n …`) may have read other texts. After a
release, `--check` shows any word train no longer has. It cannot tell
whether a text is natural: read each new or changed text aloud.
