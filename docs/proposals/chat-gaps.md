# Proposal: what the 0.13.0 chat models still get wrong

Status: **accepted** (2026-12-18, PR #383): the owner took every
decision of §8 as proposed. They follow the rule of [chat
turns](chat-turns.md) §6: the most diverse, high-quality dataset at
once, for a model that talks adequately on general topics as soon as
possible. The work follows §8, one PR each, the bench first. Built in
datasets 0.16.0 and 0.17.0: §4's questions after a text in #408, and
`about` in conversations in #409.
S and M with variant C on 0.17.0 pass 201 and 233 of the bench's 455
questions in the chat template, against 166 and 178 on 0.13.0, and 60
and 74 of the 120 `chat` ones, against 38 and 41
([training/README](../../training/README.md)).

The best chat model so far is M on datasets 0.13.0
(`2026-12-17_qwen3-m-c_d0.13.0_s0`, 17.3M parameters). Asked in the chat
template, greedily, with each turn a real turn, it gives these replies.
S on fresh records (`…qwen3-s-c-fresh…`) fails the same turns or more.

| Turn | M's reply |
|---|---|
| «Яка столиця Франції?» | «Пекін.» (but «яка столиця франції» → «Париж.») |
| «Столиця Франції — Рим?» | «В Європі.» |
| «Що ти знаєш про котів?» | «Я програма, у мене немає ні вподобань, ні почуттів. А ти?» |
| «Розкажи щось цікаве.» | «Половина половини чогось.» |
| «Як тебе звати?» | «Усе гаразд, дякую. Про що хочеш запитати?» |
| «Чому небо синє?» | «Бо покм print: «Руфіна» чи «свято»?» |
| «хто такий лікар» | «Дай мені текст, і я відповім на запитання про нього. …» |
| «яка столиця полщі» | «Великої Британії.» |
| «Тарас загубив м'яч, тому засмутився.» / «чому тарас сумний» | «Бо всі інші люди м'яч, а він цієї м'ячі, що його Isidд.» |
| «Скільки буде 6 * 7?» / «42.» / «А що я спитав перед цим?» | «Сім.» |
| «2+2*2», «10-2*3» | «4.», «6.» |
| «сорок вісім плюс тридцять один» | «Вісімдесят три.» |
| "Tell me something about dogs." | "Some dogs." |
| "what is the captial of poland" | "One of the parts of an hour, a short time. …" |
| "Olivia has a dog, but Peter doesn't." / "who has a dog" | "Yes." |
| "What is the capital of Poland?" / "Warsaw." / "What did I ask?" | "You asked: “What are you?”" |
| "What is 6 * 7?" / "42." / "repeat that" | "27." |

It gets some right: «Яка столиця Польщі?» / «Варшава.» / «Що я спитав?»
→ «Ти спитав: «Яка столиця Польщі?»», «3*4+5» → «17.», "Is Rome the
capital of France?" → "No.".

This proposal adds records for five gaps (§2–§6) and fixes how the
bench measures chats (§7). It keeps the rules of
[PRINCIPLES](../../PRINCIPLES.md) and [Extending](../extending.md):
every answer is computed from the world state and answered again by
`nsm.validate` from the text alone; every phrase lives in
`nsm/langs/<code>/*.yaml`; a new record type is registered in
`nsm/core/kinds.py`.

Records marked *now* are copied from `datasets/` (0.15.0). Records
marked *proposed* are written by hand in the shape the code would
produce; the PRs will show real ones. Counts are of the Ukrainian train
split of 0.15.0; the other languages are close.

## 1. Why the models fail these turns

**A fact is known in some wordings only.** `known` asks each fact in
five wordings, but it holds 334 records in all: France comes up in 13
of them in Ukrainian and in 8 in English. No record checks a fact with
a yes-no question, «Столиця Франції — Рим?» (0 records). The world has
14 countries. *Now*:

```text
> Яке місто — столиця Франції?
< Париж.

> Столицею якої країни є Париж?
< Франції.
```

**Nothing is asked about a thing or the world with no text.** 619
concept cards have an explication, and `meaning` says it when a word is
asked about. *Now*:

```text
> Що означає слово «кіт»?
< Тварина одного виду. Тварини цього виду малі. Багато людей живуть із твариною цього виду у своєму домі.
```

But «Що ти знаєш про котів?», «Розкажи про собак.» and «Розкажи щось
цікаве.» occur in no record. The `science` (122) and `explain` (40)
records always state their premises in a text first, so «Чому вночі
темно?» is never asked bare. «Ти любиш котів?» is in `hello`, and M
answers «Що ти знаєш про котів?» the way that record answers. «Як тебе
звати?» occurs nowhere.

**Typed input is in three types.** Lower case with no mark is in 240
records outside arithmetic: `hello` 89, `known` 77, `conversation` 74.
The chat facts (`form`, `followup`, `unknown`) are always typed
properly. No record has a typo. A missed letter («полщі»), swapped
letters ("captial") or a missing question mark after a text is enough
to derail M.

**Questions about the chat come in four kinds.** Of 480 `conversation`
records, 175 ask one: what I asked, what I asked first, what we talked
about, or «Повтори». Each wording is in about 15 records. The question
before the last, the last answer and the number of questions are never
asked. M answers «Що я спитав?» in Ukrainian and fails it in English,
and in English it repeats «42.» as "27.".

**Arithmetic: two operations and words.** The 186 `arithmetic` records
with two operations answer with the number alone. A sum said in words is
answered in words alone. *Now*:

```text
> 6 + 5 * 2 =?
< 16.
```

Two releases already add steps: 0.14.0 «Крок за кроком: 2*4+4, спершу
множення.» (`symbolic`), and 0.15.0 column sums said in words on «по
розрядах». No model has trained on them yet.

**Off-shape input turns into noise from other languages.** «print:»,
«Isidд». The replies in Polish or Spanish that training/README.md notes
are most likely the same. More input shapes (§2–§5) are the fix, not a rule of its own.

**The bench understates chats.** `training.bench --chat` sends a case
written as turns («> …», «< …») as one user message, with the marks in
it. In real turns M answers «Що я спитав?» right; in the bench it fails.
Many `chat` cases are worded as the records are, so they measure recall
more than reading.

## 2. Facts in every shape (`known`)

**Every fact in every wording.** Each fact is asked in each of its
wordings, and each once more typed as people type it: about 50 records
a country instead of about 13.

**Yes-no checks.** A fact is checked with a true candidate or a wrong
one from the same relation, half each. A wrong one gets the right
answer after «Ні». *Proposed*:

```text
> Столиця Франції — Рим?
< Ні, Париж.

> Чи Варшава — столиця Польщі?
< Так.
```

```text
> Is Rome the capital of France?
< No, Paris is.
```

**Follow-ups on facts**, the way `followup` asks of people. *Proposed*:

```text
> Яка столиця Франції?
< Париж.
> А Італії?
< Рим.
> А на якому континенті Італія?
< В Європі.
```

**A larger world** (D1). The 14 countries become about 50, on every
continent, with their capitals, continents, languages and the rivers
through the capitals where the world has them. A country's names and
case forms («Франція», «Франції», «у Франції») go in each language's
data.

**Validator.** It reads the relation, the country and the candidate back
from the question, and answers from the world.

## 3. Things and the world with no text (`about`, a new chat kind)

**«What do you know about X».** The user asks about a thing, an animal,
a person's job or a place: «Що ти знаєш про котів?», «Розкажи про
собак.», «Хто такий лікар?», "What do you know about cats?", "Tell me
about dogs.". The reply is two to four sentences, computed from what
the corpus holds about it (D2):

- the card's explication, as `meaning` says it;
- facts of the worlds: alive or not, what every living thing does, the
  material and what it does, a country's capital and continent.

*Proposed*:

```text
> Що ти знаєш про котів?
< Кіт — тварина одного виду. Тварини цього виду малі. Багато людей живуть із котом у своєму домі. Кіт живий: він росте й потребує води.
```

```text
> What do you know about cats?
< A cat is an animal of one kind. Animals of this kind are small. Many people live with a cat in their home. A cat is alive: it grows and needs water.
```

**«Tell me something interesting».** «Розкажи щось цікаве.», "Tell me a
fact." get one card or one fact, drawn.

**«Why» with no text.** The reasons that `explain` and `science` give
after a text are asked bare, and answered from the same facts:

```text
> Чому вночі погано видно?
< Бо вночі темно, а коли темно, погано видно.
```

A question the worlds cannot answer, «Чому небо синє?», "Why is the sky
blue?", gets «Не знаю.» in the grammar's wordings, as `known` does for
«now».

**About the assistant.** «Як тебе звати?», «Ти людина?», "What's your
name?" join `hello`, with one plain answer (D6). *Proposed*:

```text
> Як тебе звати?
< У мене немає імені: я програма. Я відповідаю на запитання про текст, рахую, пояснюю слова й розповідаю історії.
```

**Validator.** Each sentence of the reply is one the card or the world
gives for the thing named; «Не знаю.» only where neither holds an
answer.

## 4. Typed input in every chat kind

**Lower case, no mark.** A quarter of the user turns of every chat kind
are typed as people type them (`realize.casual`), not only in `known`,
`hello` and `conversation`: the chat facts (`form`, `followup`,
`unknown`), `about`, and the questions after a text in talks and
stories. The text the user gives stays as written (D7).

**Typos.** In a share of the typed turns (D3), one word of the question's
own frame has one slip: two letters swapped, one dropped or one doubled.
Names, numbers and the words an answer quotes stay as they are. The
answer does not change. *Proposed*:

```text
> яка столиця полщі
< Варшава.
```

```text
> waht is the captial of poland
< Warsaw.
```

**Validator.** It reads a typed frame by matching each word to the
grammar's wording, a slip of one letter allowed in frame words only,
then answers as now.

## 5. The chat's own turns (`conversation`)

**More of them.** More conversations, and more of them asking about the
chat: now 175 of 480 do (D4).

**New questions, each answered from the turns:**

| Key | Ukrainian | English | Answer |
|---|---|---|---|
| `before` | «А що я спитав перед цим?» | "And what did I ask before that?" | the question before the last, quoted |
| `said` | «Що ти відповів?», «Що ти сказав?» | "What did you say?" | the last answer, quoted |
| `count` | «Скільки запитань я поставив?» | "How many questions did I ask?" | the number |
| `repeat` | «Повтори число.», «Ще раз, яка відповідь?» | "Say the number again." | the last answer, word for word: more wordings of a kind that exists |

*Proposed*:

```text
> Скільки буде 6 * 7?
< 42.
> Яка столиця Польщі?
< Варшава.
> А що я спитав перед цим?
< Ти спитав: «Скільки буде 6 * 7?»
> Скільки запитань я поставив?
< Три.
```

The kinds that exist (`asked`, `first`, `talked`, `repeat`) get more
wordings each. **The same in all four languages**, in the same numbers.

## 6. Arithmetic left after 0.14.0 and 0.15.0 (`arithmetic`)

**Two operations, with short steps.** A typed expression with two
operations is answered as #327 answers a two-digit sum: the steps
first, then the result (D5). *Proposed*:

```text
> 2+2*2
< 2 * 2 = 4, 2 + 4 = 6. Отже, 6.
```

**A sum said in words, with steps in words.** A two-digit sum or
difference said in words, asked bare, is answered with its steps in
words, as 0.15.0's column kinds answer on «по розрядах». *Proposed*:

```text
> сорок вісім плюс тридцять один
< Сорок плюс тридцять — сімдесят, вісім плюс один — дев'ять. Отже, сімдесят дев'ять.
```

**Validator.** It computes the result and checks each step, as it does
for #327.

## 7. Measuring chats (`bench`, `training.bench`)

**Real turns.** With `--chat`, a case written as turns is asked as those
turns: each «> …» a user turn, each «< …» an assistant turn, a text
before the first «>» part of the first user turn. Then the 0.12.0 and
0.13.0 chat runs are benched again from their checkpoints, which are
not committed.

**More `chat` cases, worded unlike the records.** From 12 to about 30
per language, covering §2–§6, written before the records so that they
measure reading, not recall. The turns of the table above are among
them.

## 8. Order of work and decisions

**One PR each**, each showing Ukrainian and English records from real
output and passing `NSM_RELEASE_PENDING=1 python -m nsm.check --fast`:

1. `training.bench --chat`: real turns, and the chat runs benched again
   (§7).
2. The new `chat` cases (§7).
3. `known`: every wording, yes-no checks, follow-ups, a larger world
   (§2).
4. `about`, and «Як тебе звати?» in `hello` (§3).
5. Typed input and typos in every chat kind (§4).
6. `conversation`: the new questions about the chat (§5).
7. `arithmetic`: two operations and sums in words with steps (§6).

Then the datasets PR (0.16.0), and S and M with variant C trained on it,
about $0.30 on rented GPUs, compared with 0.13.0 on the new chat bench.

| | Question | Decided (as proposed) |
|---|---|---|
| D1 | How large the geography world grows | about 50 countries, on every continent, chosen by how often people speak of them |
| D2 | What an `about` reply holds | two to four sentences: the card's explication, then the worlds' facts about the thing; the thing named as the question named it |
| D3 | How often a typed turn has a typo, and what kinds | one typed turn in five; one slip (two letters swapped, one dropped, one doubled) in one frame word |
| D4 | How many conversations, and how many ask about the chat | 480 → 1,200 a language; half ask about the chat, every kind equally |
| D5 | Two operations: steps first or the number alone | steps first, then «Отже, N.», as #327 decided for sums; «Лише результат» keeps the number alone |
| D6 | The answer to «Як тебе звати?» | «У мене немає імені: я програма.», then what the corpus teaches, as `hello.does` says it; no persona |
| D7 | Typos in the text the user gives, not only in the question | not now: a text with a slip in a name makes its answer ambiguous |
