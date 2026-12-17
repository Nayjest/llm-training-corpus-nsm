# Proposal: chat turns the corpus does not have yet

Status: **accepted** (2026-12-17, PR #304). The owner's decisions are
in §6: the most diverse, high-quality dataset at once, so that a model
talks adequately on general topics as soon as possible. Nothing is
staged as "first this, later that". The work follows §5 and §6, one PR
per record type or question form.

The 0.11.0 models with a chat phase (`2026-12-17_qwen3-{s,m}-chat_d0.11.0_s0`,
PR #300) answer in the chat template about as well as in the corpus
format: 82–85% of the valid answers. Three kinds of turn still fail in
real chats (`python -m training.chat <run> --fresh`), because no record
has their shape:

| Turn | What the models answered |
|---|---|
| "How does Tom feel?" → "Happy." → "Why?" | "Happy." / "Tom has it." |
| "17 + 25", "1+5=" | "256." |
| «Привіт! Як справи?», "Hello! Who are you?", "Tell me a story about a cat" | a random name or word |

This proposal adds records for each. It keeps the rules of
[PRINCIPLES](../../PRINCIPLES.md) and [Extending](../extending.md):

- every answer is computed from the world state, and `nsm.validate`
  answers it again from the text alone;
- every phrase lives in `nsm/langs/<code>/*.yaml`;
- a new record type is registered in `nsm/core/kinds.py`.

It continues §5 of the [chat proposal](chat.md), whose `unknown`,
`followup` and `form` records (`nsm/core/chatfacts.py`) are built.

Records marked *now* below are copied from `datasets/` (0.11.0) or from
the generator. Records marked *proposed* are written by hand in the
shape the code would produce; the PRs will show real ones.

## 1. Why the corpus does not teach these turns

### Bare follow-ups

**What `followup` covers.** It has one shape: "who p?", answered with a
name, then a full yes-no question about that person. Only the subject
of the second question becomes a pronoun. *Now*:

```text
Генрик Гайовий співає в хорі й має собаку. Авраам не має собаки.
> Хто має собаку?
< Гайовий.
> Чи співає він у хорі?
< Так.
```

```text
Fernando reads every day but does not get up early. Tasia does not read every day.
> Who reads every day?
< Fernando.
> Does he get up early?
< No.
```

**Why each bare follow-up is missing:**

- **"Why?"** `followup` is built on the facts of `logic`, and those
  facts have no causes. Causes live in talks and stories, which always
  ask in full. In `talk`, «Як почувається X?» is followed right away by
  «Чому X почувається добре?» in all 1,487 Ukrainian and 1,481 English
  train records that have the pair. A bare «Чому?» never occurs.
- **"And Kate?"** No record asks the same question of another person
  with the rest left out. `followup` keeps the person and changes the
  predicate.
- **"Who else?"** `followup` draws two people, and the predicate holds
  for exactly one of them. "Who else" would always be "nobody", so it is
  never asked.

### Digits

**`arithmetic` spells every number.** *Now*:

```text
> Скільки буде сімнадцять плюс двадцять сім?
< Сорок чотири.
```

```text
> What is seventeen plus twenty-seven?
< Forty-four.
```

**Sums in digits appear only in `symbolic`.** There they sit inside a
worded request to show the steps, and the answer is a trace. *Now*:

```text
> Порахуй: Додай покроково, десятки, потім одиниці: 77+72.
< 77+72=70+70=140 ; 7+2=9 ; 77+72=149.
```

A bare «17 + 25» or «1+5=» never occurs. The direct-answer sibling
`add_small` was left out of `symbolic` because it did not train in the
learnability screen ([Symbolic](../symbolic.md)).

**How well each answer form trains.** On valid, at corpus scale:

| Run | `arithmetic`, direct answer, spelled out | `symbolic`, mostly traces |
|---|---:|---:|
| S, 0.11.0 | 124/343 (36%) | 149/205 (73%) |
| M, 0.11.0 | 144/343 (42%) | 174/205 (85%) |

### Openings with no text

**Every record's first user turn holds something to answer from.** It
is either a text, or a question that needs none: arithmetic, the clock,
the calendar, geography, science. No record greets the assistant, asks
about it, or asks about a person whom no text names.

**Greetings occur only between characters, in `talk`.** *Now*:

```text
Лукина Скорик: Привіт, Феліціє! Як ти?
Феліція: Привіт, Лукино! Добре!
```

The next line of such a script starts with a name. A model that
continues it answers a greeting with a name or with «Добре». That is
probably where the replies seen in the chats come from.

## 2. Bare follow-ups

### 2.1 «Чому?» in talks (a question form of `talk`)

**The change.** In half of the talk records that ask how someone feels
and then why, the "why" is asked bare. The other half keep the full
question, so a model learns that both forms ask the same thing.

*Now*:

```text
…
> Як почувається Феліція?
< Добре.
> Чому Феліція почувається добре?
< Бо Феліція знайшла їжу.
```

*Proposed*:

```text
…
> Як почувається Феліція?
< Добре.
> Чому?
< Бо Феліція знайшла їжу.
```

```text
…
> How does Enriqueta feel?
< Happy.
> Why?
< Because Enriqueta found the food.
```

**Where it lives.**

- **Wording.** `talk.why_bare` in each grammar: «Чому?», "Why?",
  «¿Por qué?», «Dlaczego?».
- **Validator.** It reads a bare «Чому?» as the "why" of the feeling
  the question before it asked about, and answers it from the talk as
  it does now.

**Later: stories.** Of 3,000 drawn scenes, 1,313 end with a feeling.
In 589 of them the text states that feeling's cause. "How does X feel"
is asked in 339 of those, but "why" of that feeling in only 8. A "how
does X feel" followed by a bare «Чому?» in those stories would be a PR
of its own (D1).

### 2.2 «А Катя?» and «А хто ще?» (two new shapes of `followup`)

**`and`: the same question of another person.** Two or three people, a
yes-no question about one, then the same question about another, with
only the name. The answer is yes, no or «невідомо», a third each.
«Невідомо» comes when the text says nothing about that person and
predicate.

*Proposed*:

```text
Романа читає щодня й має собаку. Мар'ям не має собаки.
> Чи має Романа собаку?
< Так.
> А Мар'ям?
< Ні.
```

```text
Tangela sings in a choir and has a dog. Kristy gets up early.
> Does Tangela have a dog?
< Yes.
> And Kristy?
< We don't know.
```

**`else`: who else.** Three people, and the text says of each whether
the predicate holds. A yes-no question gets "yes". Then «А хто ще?»
gets another name, or «Більше ніхто.», half each. After a name, half of
the records ask «А ще?», and the answer is «Більше ніхто.».

*Proposed*:

```text
Іван має собаку. Оксана читає щодня й має собаку. Тарас не має собаки.
> Чи має Іван собаку?
< Так.
> А хто ще?
< Оксана.
> А ще?
< Більше ніхто.
```

```text
Ivan has a dog. Kate reads every day and has a dog. Tom does not have a dog.
> Does Ivan have a dog?
< Yes.
> Who else?
< Kate.
> Anyone else?
< Nobody else.
```

**Wording.** In `followup`:

| Key | Ukrainian | English |
|---|---|---|
| `and` | «А {name}?» | "And {name}?", "What about {name}?" |
| `else` | «А хто ще?», «Хто ще?» | "Who else?" |
| `again` | «А ще?» | "Anyone else?" |
| `nobody_else` | «Більше ніхто.» | "Nobody else." |

Names follow the rules the records use now: the full name first, a
short one after it.

**Validator.**

- It reads an elided question as the question before it, with the new
  name.
- It reads "who else" as everyone of whom the text says the predicate,
  minus the names already answered.
- It answers again from the facts.

**Size.** 240 records per shape per language, as now: 720 `followup`
records instead of 240.

## 3. Arithmetic in digits (a question form of `arithmetic`)

**What is asked.** Every operation of `arithmetic` except `add_n`
(counted things) is said once more, in digits, the way people type it.
The frames go in the grammar's `arithmetic.digits`:

| Frame | Ukrainian | English |
|---|---|---|
| bare | «17 + 25», «17+25=», «17 + 25 = ?» | the same |
| worded | «Скільки буде 17 + 25?», «17 + 25 — це скільки?» | "What is 17 + 25?", "How much is 17 + 25?" |
| one number | «Половина числа 54 — це скільки?», «25 — парне чи непарне число?» | "What is half of 54?", "Is 25 an even or an odd number?" |

**The signs are the language's own.** They are written as its schools
write them:

| Sign | Ukrainian | English |
|---|---|---|
| times | «·», «*», «×» | «×», «*», «x» |
| divided by | «:», «/» | «÷», «/» |
| plus, minus | «+», «-», «−» | the same |

Spaces around a sign appear in half of the records and are dropped in
the rest.

**The answer is in digits.** Its form is decision D2. Proposed:

- **Direct.** One-digit numbers, the times table and its divisions,
  halves, quarters, even or odd, and which is greater get a direct
  answer: «42.», «25.», «Непарне.».
- **A trace.** Two-digit sums and differences get the column trace that
  `symbolic` writes, which ends with the result:
  «17+25=10+20=30 ; 7+5=12 ; 17+25=42.». The code calls `symbolic`'s
  own trace and keeps no copy of it.

The table in §1 is why: at S and M, the trace forms train about twice
as well as a direct answer past ten. A direct answer everywhere is the
simpler alternative, and the chat experiment can compare the two.

*Proposed*:

```text
> 17 + 25
< 17+25=10+20=30 ; 7+5=12 ; 17+25=42.

> 6·7=
< 42.

> Скільки буде 56 : 8?
< 7.
```

```text
> What is 1 + 5?
< 6.

> 63-21=
< 63-21=60-20=40 ; 3-1=2 ; 63-21=42.
```

**Validator.** It reads the numbers and the sign back from the
question and computes the result. It checks the answer, and a trace
with `symbolic`'s own checker.

**Size.** Each operation once: about 1,250 records per language,
beside `arithmetic`'s 1,925, which says most operations in two
templates. That is about 3% more records in the corpus.

## 4. Openings with no text

**What is honest here.** With no text, the world of the record is
empty: there is nothing to answer from. Three replies can still be
computed. A greeting can be returned. A question about a person can be
answered «невідомо». A request for a story can be met, since the
generator tells stories.

### 4.1 A greeting, and what the model does (`hello`, a new chat kind)

**The user's turn.** One of:

- a greeting: «Привіт!», «Добрий день!», "Hello!";
- a greeting with small talk: «Привіт! Як справи?», "Hi! How are you?";
- a question about the assistant: «Хто ти?», «Що ти вмієш?», "Who are
  you?", "What can you do?".

**The reply.** A greeting back, where the user greeted: `talk`'s
`hello_back`, without a name. Then one line that says what the model
does, from a new `chat.about` wording. It claims no feeling and no
persona: «Як справи?» gets no «Добре», since no state holds a feeling
of the assistant.

**What follows.** In half of the records, the user then gives facts and
a question in the shape the chat kinds use, and the answer follows. A
model learns that the text comes after the greeting.

*Proposed*:

```text
> Привіт! Як справи?
< Привіт! Я відповідаю на запитання про текст. Напиши текст і запитання до нього.
> Оксана має собаку. Тарас не встає рано. Хто має собаку?
< Оксана.
```

```text
> Hello! Who are you?
< Hello! I answer questions about a text. Write a text and a question about it.
```

**Validator.**

- The reply opens with a greeting exactly when the user's turn greets.
- The line after the greeting is a `chat.about` wording.
- The rest is checked as `followup` is.

The wording of the reply is decision D3.

### 4.2 A question with no text (`unknown`, one more case)

**The change.** The questions `unknown` asks now, «Де живе X?» and the
yes-no questions of `logic`, are asked with no facts at all. The answer
is «Невідомо.».

*Proposed*:

```text
> Чи має Тарас собаку?
< Невідомо.
```

```text
> Where does Kate live?
< We don't know.
```

**Why "no text" alone is no cue for "unknown".** Questions that need no
text (arithmetic, the clock, geography) are still answered. The cue is
a person whom no text names.

**Validator.** It checks that no line comes before the question.

### 4.3 A story on request (`tell`, a new record type)

**The change.** «Розкажи історію про кота.» is answered with a story
from the scenes in which the thing or animal asked for takes part. The
request may name nothing: «Розкажи історію.». In half of the records,
the scene's own questions follow.

*Proposed*. The stories are real output of `feed_cat`:

```text
> Розкажи історію про кота.
< У Романа Мацака був кіт. Кіт був голодний, тому нявкав. Роман дав йому рибу. Кіт з'їв її.
> Чому кіт нявкав?
< Бо кіт був голодний.
```

```text
> Tell me a story about a cat.
< Floria had a cat. It was hungry, so it meowed. Floria gave some fish to the cat. The cat ate it.
```

**Validator.** The story passes the story checks, and the word asked
for names one of its participants.

**The cost.** The story has no single right text, so answer accuracy
cannot compare it with an expected string. Either the evaluation leaves
these answers out, or it scores them with the checker (D4). This is the
largest of the changes, so it comes last.

## 5. Order of work

**One code PR per record type or question form.** Each one:

- shows Ukrainian and English records copied from real output, and the
  same record before and after where one changes;
- passes `NSM_RELEASE_PENDING=1 python -m nsm.check --fast`.

The PRs, in order:

1. **`talk`:** a bare «Чому?» (§2.1).
2. **`followup`:** the shapes `and` and `else` (§2.2).
3. **`arithmetic`:** the questions in digits (§3).
4. **`unknown`:** with no text (§4.2).
5. **`hello`:** a new chat kind (§4.1).
6. **`tell`:** a new record type (§4.3), if D4 says so.
7. **Stories:** a bare «Чому?» after "how does X feel" (§2.1), if D1
   says so.

**Datasets.** The release follows in a separate datasets PR, after the
code PRs it carries: a minor version in `datasets/CHANGELOG.md`, then
`python -m nsm.release`.

## 6. Decisions

The owner's rule: choose so that the dataset is at once as diverse and
as good as it can be, to get a model that talks adequately on general
topics as fast as possible. So nothing is staged for later.

| | Question | Proposed | Decided |
|---|---|---|---|
| D1 | Bare «Чому?» in talks only, or in stories too | talks first; stories in a later PR | everywhere a text states a cause: talks, stories, episodes (plans, fallbacks). Other elliptical follow-ups too, wherever a generator answers them from the state: «А чому?», «Навіщо?» for a plan's purpose, «А потім?» / «Що було далі?» for the next event, «А де?» / «А коли?» after a fact. The full forms stay beside the bare ones |
| D2 | The answer to a two-digit sum or difference in digits: a direct «42.» or `symbolic`'s trace | the trace past ten, a direct answer otherwise | a direct answer everywhere; half of the two-digit sums and differences are then asked for their steps, answered with `symbolic`'s trace (#308) |
| D3 | The reply to a greeting, small talk or "who are you" | a greeting back, then «Я відповідаю на запитання про текст. Напиши текст і запитання до нього.»; no «Добре», no persona | the whole range of social turns, several wordings each: greetings, «Як справи?», «Хто ти?», «Що ти вмієш?», thanks, sorry, «Добре», goodbye. The reply to «Що ти вмієш?» and to a greeting names what the corpus teaches: questions about a text, counting and arithmetic, the time and the days, what words mean, capitals, stories. No persona, no feelings. Greetings and thanks also open and close ordinary chats, so a greeting never derails a conversation |
| D4 | `tell` now or later, and how its answers are scored | later, after 1–5; scored by the checker | now, as the `told` form of stories (#311), scored by a checker in the evaluation |
| D5 | Names: `hello` and `tell` as new kinds, while `followup`, `unknown`, `talk` and `arithmetic` gain new forms | as listed | as listed, with `tell` a form |

Two more pieces, from the same rule:

- **Topic switches.** Conversations that change topic mid-chat — a
  question about a text, then a sum, then what a word means — so a
  model learns to follow the newest turn.
- **Questions with no text that the corpus answers.** Definitions,
  geography and the calendar asked in chat form, with no text; one
  outside what the corpus knows gets an honest «Не знаю.».

**Built** (datasets 0.12.0):

| Piece | PR |
|---|---|
| a bare «Чому?» in talks | #306 |
| «А Мар'ям?», «А хто ще?», «теж» | #307 |
| arithmetic in digits, steps on «Покажи кроки» | #308 |
| `unknown` with no text | #309 |
| `hello`, then the whole range of social turns | #310, #314 |
| stories told on request, the `told` form (not a type: every story check still holds the story to its scene) | #311 |
| a bare «Чому?» in stories, with the cause a talk tells (`talk.ending`): the pack's declared `because` of a final feeling gave wrong reasons | #312 |
| `known`: questions with no text, «Не знаю.» | #316 |
| `conversation`: topic switches, greetings and thanks around a chat | #317 |
| «А потім?», «А коли?», «А яблуко?», «А чому?» in stories | #318 |
| «Чому?» and «Навіщо?» in episodes | #319 |
| told stories scored by a checker in the bench, counted apart in the evaluation | #320 |
