# Rendering

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · **Rendering** · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

How a language-neutral scene becomes text: templates, agreement,
pronouns, the discourse layer, numbers, places and the forms a story is
laid out in. The data each language gives is in [Languages and the
dictionary](languages.md).

## Templates and agreement

`nsm/core/realize.py` turns a scene into text using the language's
`grammar.yaml`: a template per predicate (a list means variants; a
question about a fact reuses the variant the story told it with, in
question order where the language has one: "Why didn't Grace find
it?", «¿Cuándo volvió Andrés?» — `ask` in the grammar; an answer that
tells an event again names what the text named first in it as the text
did, unless the question has named it: "Because John did not give any
bread to Sophia", "Sarah gave some fish to the cat"), gender and case
agreement, subject drop where the language allows it, and
pronoun rules — one pronoun per sentence, preferably the object; a
pronoun in one sentence stays bound to its hero in the next; a subject
that goes on competes only with its last sentence, and nobody who could
not do what the verb says («Він зрадів» is no key) is a rival; a person is
named before being referred to (principles 8, 12 and 13 in [PRINCIPLES.md](../PRINCIPLES.md)).

Last come each language's `euphony` rules, regular expressions over the
finished text. They choose a form the templates cannot know: Ukrainian
«у» or «в» by the sound before («Уранці», «Тарас уранці», «Оля
вранці»), «й» after a vowel, «із» before a sibilant; English "an";
Spanish «e», «u», «del», «al». They also apply each language's
punctuation of quotes: English keeps a quoted sentence's stop and a
comma inside (“Feed the dog.”, «says “no,” it means “no.”»), and a
question that ends in a quoted «!» or «?» takes no second mark («At
what time of day did Henry say, “Happy New Year!”»); Spanish puts the stop after the closing guillemet
even after «?» («¿Dónde está?».); Ukrainian and Polish put no stop after
a quote that ends in «?» or «!». The comma where two conjunctions meet
is set there as well: «Чи правда, що, коли тепло, лід тане?».

### Questions in sequence

Stories and dialogues draw each question as usual. If two successive
questions start with the same optional phrase in `ask.openings`, the
second full wh-question uses its first wording. Keep that wording
direct. For example, “Can you say where the cup is?” becomes “Where
is the cup?” by rendering the whole question again. The answer stays
as drawn. Bare follow-ups and yes-no questions keep their wording.
Only the preceding question in the same record matters, before layout.

For a count question, including a short correction, the wording is
drawn with the quantity hidden. The original quantity still determines
the answer and its inflection.

When translating a quoted question (`translate`, shape `say`), use
the first full wording on both sides. Otherwise one language can add
“Remind me” to a direct question in the other. A translation of a
whole story keeps the usual choice of follow-up wording.

### Verb-second order

German puts the finite verb second in a main clause, first in a yes-no
question and last in a subordinate clause, and the rest of the verb at
the clause's end. A grammar with `word_order: v2` gets this before the
euphony, from three marks in the data:

- a verb form puts what follows `~` at the end of its clause: «hatte
  ~versteckt» says «Er hatte den Ball versteckt»; `~+` is a particle
  glued to the verb when the verb goes last: «hob ~+auf» says «Er hob
  den Ball auf» and «…, weil er den Ball aufhob»;
- `⇄` before a connective's `{s}` puts the verb before the subject:
  «dann ⇄{s}» says «Dann hob er den Ball auf», «⇄{s}?» says «Hatte er
  den Ball versteckt?»;
- `⇥` before `{s}` puts the verb last: «, weil ⇥{s}», «, dass ⇥{s}».

A template names the subject first and the verb right after it; the
engine marks both while it fills the template and moves them once the
connective is known (`Language._ordered`). The marks work where the
story engine fills a template; the plain format strings of the other
record types are written in their final order.

## The discourse layer

On top of that sits a small discourse layer ([principles](../PRINCIPLES.md) 14–16). The
`link` a proposition carries decides how it meets the previous one:

| Device | Grammar key | Ukrainian | English |
|---|---|---|---|
| same subject, subject left out | `join_and` | «залишив його вдома й пішов» | "left it at home and went away" |
| contrast | `join_but` | «шукав його там, але не знайшов» | "looked for it there, but did not find it" |
| consequence, cause | `join_so`, `join_because` | «…, тому не бачив його» | "…, so he could not see it" |
| brief event first | `when` | «Коли Тарас повернувся, він думав…» | "When Taras came back, he thought…" |
| about the noun just said | `rel_<pred>`, `join_rel` | «був м'яч, який хотів Данило» | "had a ball that Danylo wanted" |
| what a wanted thing is for | `want_thing_<use>`, `rel_want_thing_<use>` | «дуже хотіла почитати книжку» | "really wanted to read the book" |
| what the scene knows of a thing | `detail_<kind>`, `join_rel` | «Я знайшла чашку, яку так довго шукала» | "I did not give you the plum that you really wanted to eat" |
| opening a sentence | `link_<x>`, `link_<x>_state` | «Потім…», «Тепер…», «Нарешті…» | "Then…", "Now…", "Finally…" |

The last two rows add no facts: they say ones the scene already holds
(`core/details.py`). An object's `use` in `core/objects.yaml` (a book is
read, a pear eaten, juice drunk, a ball played with) lets a want say what
for, in about a third of the wants of such a thing and once a thing:
«Ірина дуже хотіла почитати книжку». The question about it asks with
the same words. A detail is a fact that held before the clause, or
during it for a want: a search before the find, a want before the gift.
Every scene keeps such facts with the moment each began (`Scene.since`).
The detail is said as a relative clause right after the thing's own word,
in half the places it fits and once a text: «Мама дала мені грушу, яку
я так хотіла з'їсти». It is said only where one reading is possible.
The thing is not counted, not plural and not called by its kind
elsewhere in the text. In English and Spanish it has been named before
("the plum that…"). Whoever wanted or searched is the clause's subject,
with no one of the same gender beside it, or «я», «ти» where the words
show which. Spanish «quería» does not show which, so a Spanish talk
says no detail. No detail says what the text already says, «з'їла
грушу, яку так хотіла з'їсти» is not said, and a question never asks
about a detail. A dictionary example says neither, as its level is the
words it shows.

A consequence marked `obvious` in a pack is said in one text of four,
and never joined to its own action by "and" ("She took the pear. Now
she had it", not "She took the pear and had it"); a sentence says a noun
once ("Peter took the key. He put the key on the shelf", not "took the
key and put the key on the shelf"), while the same verb twice is said
once: "had five cucumbers and five carrots"; a relative clause takes a
variant that does not repeat a word of its main clause: «дуже хотів
ключ, який хотіла Оксана», not «…, який дуже хотіла Оксана», and any
template's variant does the same with the sentence before, which comes
before variety: «Він дуже зрадів, але не дав Оксані груші. Оксана
розсердилася на нього», not «Оксана дуже розсердилася»; nor does a
variant say what another predicate's last variant said, where two
share one: «Він засмутився» for `feel_bad`, then «Він розчарувався»
for `feel_disappointed`, not «Він засмутився» twice; an `opt` object is left out of a joined clause; a place word with a
`there` form becomes «там» on its second mention. Spanish clitics
(«se la dio») are pronoun cases `cl*` with their own slot before the
verb; a pronoun after a preposition is the case `objp` («розсердилася
на неї», «rozzłościła się na nią»); an English or Spanish first
mention in a negative clause (`{patient:obj:not}`) takes the noun's
`first_not`: "did not give me any bread", not "some bread", «no me dio
nada de pan», not «algo de pan»; one with `new`
(`{patient:obj:new}`) is new to the scene even where the word comes
definite, as the room's chair does: "brought a chair", "asked a
neighbor" (a person called by a word has its own `first` form); a
Polish weak pronoun that would end a clause moves before its verb by an
`order` rewrite of the finished text: «Michał go nie widział», «długo go
szukał», «wziął z nią ślub», and one «się» serves two verbs unless the
first is negated: «zdziwił się i zasmucił», but «jeszcze się nie
nauczyła, a już się zmęczyła». Three flags tune subjects per language: `prodrop`
(whether a subject that goes on may be left out: not in English),
`subject_pronouns` (Spanish and Polish drop the subject rather than say
«él», «on») and `when_pronoun` (whether the main clause after «when»
names the subject with a pronoun).

## Composition

How the clauses of a story or a talk are put together is a set of
choices, each drawn on its own from data in the language's `compose`
section, so they combine freely and one scene reads in thousands of
ways (`nsm/core/compose.py`):

| Choice | Grammar key | Ukrainian | English |
|---|---|---|---|
| the text's rhythm: how often clauses join, 2–4 clauses and 12–20 words to a sentence | `compose.Style` (code) | short plain sentences in one text, long joined ones in the next | |
| more connectives of each relation | `more.link_<x>`, `more.join_<x>` | «через це», «проте», «однак», «та», «зрештою», «невдовзі» | "that is why", "however", "yet", "at last" |
| a cause after its effect | `join_because`, `more.join_because` | «Остап не бачив його, тому що Кевін сховав його» | "Ken did not see it, because Leonard hid it" |
| a contrast after what it goes against, the same person | `more.join_though` | «Він не знайшов її, хоча довго шукав» | "He did not find it, although he looked for it" |
| a subordinate clause first | `when`, `more.when`, `more.since`, `more.since_state`, `more.although` | «Щойно…», «Оскільки Оля сховала її, Тарас не бачив її», «Хоча він довго вправлявся, він ще не навчився» | "As soon as…", "Because Olga hid it, …", "Since the cat was hungry, …", "Although he practised…, …" |
| words only a contrast that concedes takes | `more.<key>_conceded` | «Попри це він не знайшов її» | "Still, …", "…, yet …" |
| a time word after the subject | `after_subject` | «Оля потім повернулася», «Харита ввечері довго бігала» | "Corrie finally found it" |
| what someone said, reported | `reported.<pred>` | «Рустам попросив у Теодори книжку», «сказав їй, що нічого поганого не станеться» | "asked Tom where the key was" |

A clause goes after its effect only where it is that effect's cause
(`compose.caused`): its declared cause, or what the same step brought
about. So «чому» is still answered by the clause after «бо», and «що
було потім» by the next event. A contrast concedes (`compose.concessive`:
«хоча», "still", "yet") only where one of the two says what did not
happen and the second is about someone who takes part in the first:
«Хоча він шукав її, він не знайшов її», «Хоча Ліза попросила в неї
яблуко, Мелісса не дала їй його», never "Mom was nearby, yet Boris
could not reach it". Nothing joins after a «бо» or «хоча» clause, which
would draw the next clause into it. A clause told first is no direct speech,
and the sentence stays within the rhythm's length; a time word does not
go before an auxiliary ("Olga was now…", never "Olga now was"). Each
choice is tried on the state: if the clause would not join, would
repeat a word or say direct speech, it is taken back and the two are
told plainly. A question asks a proposition with the words the text
said, in whatever order the text said it. German, a verb-second
language, puts no word between the subject and the verb, so it has no
`after_subject`; French, whose stories are in the passé simple, tells a
cause first only where it is how someone was (`since_state`):
« Comme Rafaël ne savait pas écrire, … »; English says "since" only of
such a cause too, as before an event it reads as a time.

```yaml
  compose:
    more:
      join_though: [", хоча {s}", ", хоч {s}"]
      since: ["оскільки {sub}, {main}", "через те що {sub}, {main}"]
      although: ["хоча {sub}, {main}", "попри те що {sub}, {main}"]
    after_subject:
      finally: [нарешті, зрештою]
    reported:
      ask_where: "{agent:nom} {V:ask:agent} {addressee:obj}, де {theme:nom:full}"
```

None of this reaches a dictionary's example, which keeps to the words
it shows (`_State.composed` is set by a story with details and by a
talk), nor a retelling in one sentence, which joins all it can, nor a
line of a list, which keeps its event first. A text told in two
languages (`core/translate.py`) makes the same choices in both: each
is drawn by what it is about (`_State.draw`).

## Numbers

Numbers are grammar too. `numerals` gives 1–10 in every gender and case
a language has («одна / одну / одне», «jeden / jedną / jedno», «un /
una»), and `counted` says which form of the noun a number takes: in
Ukrainian and Polish the slot's own case for 1, `pl` from 2, `genpl`
from 5 («одна груша, дві груші, п'ять груш»). Slot modifiers say a
prop's count: `num` («дві груші»), `more` («ще дві груші», "two more
pears", «dos peras más») and `kind` — the noun alone, for «Скільки
груш…?». None of them ever becomes a pronoun.

A number said on its own, past ten, comes from `arithmetic.words`
(`core/number_words.py`): the teens, the tens and a language's
`compound` to a hundred («двадцять три», "twenty-three", «treinta y
uno»), then the hundreds and a thousand, whose form follows its count by
a `plural` rule written as data («дві тисячі», «п'ять тисяч»,
«dwadzieścia jeden tysięcy»), to 999 999. Ukrainian and Polish give the
genitive too (`cases.gen`: «від сорока», «od trzydziestu siedmiu»), and
`number_words.read` finds the numbers a text says in the same words.

## Places

Prepositions of place are grammar as well. `spots` gives a frame per
relation: `at` for where a thing is, `to` for where it goes, each naming
the case its noun takes — «під {ins}» and «під {obj}» in Ukrainian
(«під ліжком», «під ліжко»), «do {gen}» in Polish («do pudełka»),
"into {obj}" in English. A slot `{place:at}` says the place with the
preposition of the prop's relation; a template may also have a version
for one relation (`put_spot_in`: Polish «włożyła do pudełka», but
«położyła na półce»).

One false-belief scene from an early version, before and after this
layer was added (kept for comparison; the generator has changed since):

```
Яблуко було в Олі. Ганна хотіла його. Оля поклала яблуко вдома. Оля
пішла звідси. Ганна узяла яблуко. Після цього Оля повернулась. Оля
думала, що яблуко вдома. Шукала яблуко вдома. Тому не знайшла яблука.

Яблуко було в Олі. Ганна дуже хотіла його. Оля залишила його вдома й
кудись пішла. Ганна взяла яблуко. Згодом Оля повернулася й думала, що
яблуко досі вдома. Шукала його там, але не знайшла.
```

The same scenario in today's datasets, where the story also ends in the
feelings the scene brings:

```text
В Ельжбети була слива, яку хотіла Ніка Дідович. Ельжбета залишила її
вдома й кудись пішла. Ніка взяла сливу. Коли Ельжбета повернулася, вона
думала, що слива досі вдома. Хоча Ельжбета шукала її там, вона не
знайшла її й дуже здивувалася. Де ж була слива? Ельжбета сумувала.
```

## Presentation forms

The same story is said in more ways than one (`nsm/core/forms.py`).
Six records in ten are plain: the text, then its questions. About one
in seven has a title line first. As many ask one of their questions
before the text, with a frame after it, and answer it right after the
text. One in ten tells what happened as a numbered list. Where the
opening says who has what, or what lies where, two times or more, about
a third of the stories say it as a table instead. A plain story whose
shape allows it may be retold: half of those its two people can say
are a dialogue, and half of the rest that one sentence can retell get
a summary after the text. A fifth of the plain stories left are told as
the answer to a request for a story, as a chat asks for one. About one
record in thirty has a summary, one in sixty is a dialogue, and one
story in nine is told on request. No form adds a fact.

A title names what the story is about: its main thing, the one its
opening names and the story comes back to («Телефон», "The phone"), the
main person and that thing («Ганна й телефон»), the two people the
story says most about («Ганна й Назар»), or its one person. A thing
counted out, one of a pair or called by its kind is never a title:
«Дві чашки» would need a numeral, «Біла чашка» would give away which
one, and «Фрукт» is what the text keeps back. Each language gives the
word that joins two names and the frames after a question asked first:

```yaml
  forms:
    and: "{a} і {b}"
    asked_first: [Прочитай оповідання й дай відповідь., Прочитай текст і відповідай.]
    table:
      lead: "На початку:"
      has: [Хто, Що]
      where: [Що, Де]
    summary:
      ask: ["Перекажи коротко, що сталося.", "Перекажи текст одним реченням."]
      join: ", а {s}"
    dialogue:
      feeling: "{s}!"
      call: "{addressee:voc}, {s}"
      back: "А я {s}"
```

A list (`Language.listed`) tells the opening as prose on its first
line, then one step a line, numbered, in the order things happened: an
event, with what came of it on the same line — «4. Олег шукав
парасольку на ліжку, але не знайшов її й здивувався.» So «what
happened after that» is always the next line: a step starts at an
event that question counts (`story.stepping`), «could not reach»
included, but not at a state such as «could reach» or «thought». An event the prose tells back («Before that he had
gotten dressed») takes its own place in the list. A line starts with no
«so» or «then», as the order is the list's own; a time of day, «now»,
«again», «finally» and «soon» stay, and each line names who acts. A scene with
fewer than two steps, such as a room told as where things are, stays
plain.

```text
У Раїси був телефон.
1. Уранці пані Батенко сказала їй: «Дай мені, будь ласка, телефон».
2. Раїса дала пані Батенко телефон. Пані Батенко дуже зраділа.
3. Увечері Раїса попросила її повернути телефон.
4. Пані Батенко віддала Раїсі телефон. Раїса зраділа.
...
> Чому пані Батенко віддала Раїсі телефон?
< Бо Раїса попросила пані Батенко повернути телефон.
...
> О якій порі дня Раїса попросила пані Батенко повернути телефон?
< Увечері.
```

A table (`forms.table`) says the opening's facts of one kind, a row
each: who has what (`be_at`, `have_n`: «Ірина | Шість чашок») or what
lies where (`be_spot`: «Квітка | У кошику»). A line before it says
this is how things were at the beginning, so a later «Тепер у неї…» does
not contradict it. The rest of the story follows as text, its first
sentence naming who acts; the text knows what the table said, so it
says «the pencil», not «a pencil». An opening that also says what no
row says («had a pear and a carrot», «a pencil near him») gets no
table, as the table would seem to say all there was. A room where
nothing happens may be a table and nothing else.

```text
At the beginning:
| Who | What |
|---|---|
| Malcolm | Nine books |
| Wei Albarran | Five books |
Malcolm gave her two more books. Now she had seven books.
> Can you say who gave Wei two more books?
< Malcolm.
> Do you know how many books Malcolm has?
< Seven books.
> How many books does Wei have?
< Seven books.
> Who has more books, Malcolm or Wei?
< They have the same number.
```

A summary (`forms.summary`) keeps the text as it is and asks for a
retelling right after it: «Перекажи коротко, що сталося», "Say briefly
what happened". The answer is one sentence with the story's main
events (`forms.retold`): the last two people who act, each with the
steps they took in a row, two at most, about the story's main thing
where it has one. A step and what failed of it stay together («шукав
його там, але не знайшов»); what someone said in direct speech is left
out, as a retelling says what was done. Each one's steps make one
clause, joined as tightly as the language allows (`_State.brief`), and
the two clauses are joined by the language's `summary.join`. A step
the language can say in more than one way is said as the story said it
(`_State.echo`): «Софію звільнили», not «Софію покарали: її звільнили»,
after a story that said the first. A story
of fewer than three steps has nothing to leave out and gets no summary;
nor does a story of one who acts alone, whose last two steps are not
what it is about, nor one where the summary would keep one of two alike
steps, such as the second of two gifts. A retelling that would name a
thing twice, or take more than 24 words, is not made.

```text
Пані Гуревич хотіла квітку. Біля Анатолії лежала квітка. Анатолія взяла її й сховала. Через це пані Гуревич не бачила її й не знала, де була квітка. Довго шукала її. Зрештою вона знайшла її. Зітхнула з полегшенням.
> Перекажи текст одним реченням.
< Анатолія взяла квітку й сховала, а пані Гуревич довго шукала її й нарешті знайшла.
> Чому пані Гуревич не бачила квітки?
< Бо Анатолія сховала квітку.
> Хто ж узяв квітку?
< Анатолія.
> Підкажи, як почувається пані Гуревич.
< Їй полегшало.
> Чому пані Гуревич почувається добре?
< Бо пані Гуревич знайшла квітку.
```

A dialogue (`forms.dialogue`) is the story as its two people say it,
in two to four lines of direct speech and with no narrator. It is
made of a search: one hid, took or moved a thing and the other looked
for it (`forms.turns`). The one who searched speaks first, to the
other, then the other answers, and the one who searched may answer
back with how it ended. Each says only what they did, in the first
person: «я сховав», «la escondí», «schowałem». The first line of each
names the one it is said to (`dialogue.call`), so a reader knows who
speaks; a later line names its speaker in the frame instead
(`dialogue.back`: «А я…», "And I…"). The one who searched says it with
feeling (`dialogue.feeling`). The questions are the story's own that
ask only what the lines say, and «who did it» of the steps the lines
tell.

```text
— Милано, я довго шукав морквину!
— Лавріне, я сховала її.
— А я знайшов її!
> Хто довго шукав морквину?
< Лаврін.
> Хто саме сховав морквину?
< Милана Горблянська.
> Цікаво, хто знайшов морквину?
< Лаврін.

“Alfonzo, I looked for the key for a long time!”
“Booker, I hid it.”
“And I finally found it!”
> Who looked for the key for a long time?
< Booker.
> Do you know who hid the key?
< Alfonzo.
> Who found the key?
< Booker.
```

A story told on request (`forms.told`) is the answer to «Розкажи
історію про кота.», "Tell me a story about a cat.": the scene's main
thing, the one a title would name, in the case the language says it in
after the preposition (`told.case`: «про кота», «o kocie»), or, in a
quarter of them and where the scene has no main thing, any story:
«Розкажи історію.» The story is the answer, on its own line, and the
questions follow as the user asks them:

```text
> Розкажи мені історію про книжку.
< У пана Горотака була книжка. Він був добрий. Віринея була далеко та хотіла книжку. Пішла до пана Горотака. Сказала йому: «Дай мені, будь ласка, книжку». Тож пан Горотак дав їй книжку. Вона раділа.
> Де книжка?
< У Віринеї.
> Цікаво, чому пан Горотак дав Віринеї книжку?
< Бо пан Горотак був добрий.
> Хто пішов до пана Горотака?
< Віринея.
> Підкажи, чи правда, що спочатку у Віринеї була книжка.
< Ні.
```

Only plain stories are retold or told on request, each by the scene's
own draw (`forms.RETOLD`, `forms.TOLD`), so no story laid out another way
changes its form.

The form, the title and the question asked first are the scene's own
draws, so a form never moves the scenes drawn after it, and the same
scene is laid out the same way in every run. `nsm.validate` reads every
form of every sampled scene back: the same story and the same questions
and answers as the plain text, and a title whose words are the scene's
people and things. A list is read back as an opening and items numbered
1, 2, 3…, each a whole sentence with no pronoun before a name, and with
the plain text's questions: as many, and the same yes, no or
«unknown». A table is read back as its line, its two heads and a row a
fact, cells saying only words of the plain text or of the scene's
people and things, and the same questions as the plain text. A summary
is read back as the plain story, the retelling asked first in one of
the language's frames, and the plain text's questions after it; the
retelling is one sentence shorter than the story, says only words the
scene's templates, verbs, people and things give, names no one outside
the story and no thing twice. A dialogue is read back as two to four
lines in the language's dash or quotes, each whole sentences: the first
line of each speaker names the other, nobody names themselves, each
says only steps they took, with «I» or a verb's first person; and
every answer is the plain text's, one of the two speakers, or worded by
the lines.

### Language devices

Within the text, three devices say the same facts with more art
(`devices` in each grammar.yaml, used by `core/realize.py`):

- a long act said twice for emphasis, three times in ten: «Олена думала
  й думала», "Matthew ran and ran", «Kamil myślał i myślał» for «довго
  думала»;
- a question the story asks itself after a search that failed, at most
  once a text: «…, але не знайшла й здивувалася. Де ж був олівець?
  Марічка дуже засмутилася.» The sentence after it names whom it is
  about, as a pronoun could now point to the thing;
- a fact said short after its opposite, joined by contrast (`contrast`,
  a predicate's short form; no language has one at the moment).

```yaml
  devices:
    repeat:
      think_again: "{agent:nom} {V:think:agent} і {V:think:agent}"
    wonder:
      not_find: "де ж {V:be:patient} {patient:nom}?"
```

A question about such a sentence keeps the plain words — "Who thought
for a long time?" — as `told` records the plain template, and the
answer to «why» is told in full.
