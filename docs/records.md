# Record types

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · [Datasets](datasets.md) · **Record types** · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

Every kind of record beyond the stories, with an example from the
datasets. The overview table is in the
[README](../README.md#5-record-types). A record can also carry
[marks](#marks): what the generator knows of its text that the text
does not say, kept outside it for training.

## Grouped release records

The six languages share seven additional types. The adapters replay
answers from the visible text and preserve the original family split.
Look up `group:` in a record's tags to collect all the related questions.

### Dialogue

Later turns refer back to a quantity, event or rule. The last question
here changes the size of the original gift. Daniel would have 30 + 25
tickets. The [adapter](../nsm/transfer_release.py) replays each answer
from the turns so far.

```text
Alice had 26 tickets and Daniel had 30. Alice gave 20 of them to Daniel.
> How many changed hands?
< 20.
> How many did Alice end up with?
< 6.
> How many did Daniel end up with?
< 50.
> Make it 25 instead. How many then?
< 55.
```

### Branch

The [object swaps](../nsm/branch_release.py) pair two stories with the
same words. In this one Serhii takes the cup. In its partner he takes
the flower. The four questions stay the same and each answer changes.

```text
Михайло мав чашку й квітку.
1. Михайло залишив чашку вдома.
2. Михайло залишив квітку там.
3. Михайло кудись пішов.
4. Людмила взяла квітку.
5. Сергій узяв чашку.
> Чи правда, що в Сергія є квітка?
< Ні.
```

### Contrast

[Contrast families](contrast.md) vary the facts, order, rule or roles
and include questions whose answers stay the same. In this example,
the previous round shows that the last move wins. The current round
uses different players and expresses order in words.

```text
In this game, either the first move always wins or the last one always wins. Last round, the move at 08:58 lost to the one at 10:55.
This round, Anna puts down a card after Laura.
> Which player wins this time?
< Anna.
```

### Roles

The [role adapter](../nsm/role_release.py) pairs a question whose answer
changes with one whose answer stays fixed. Here the time each person
stays can change without affecting who entered first. The 20 interventions
cover transfers, beliefs, rules, causal chains, games and shift rosters.
Some affect inflection or wording. All keep both questions identical.

```text
Richard came into the room at 15:36 and Natalie at 15:46. Richard stayed for 28 minutes and Natalie for 77.
> Who came in first?
< Richard.
```

### Guided

The [guided questions](../nsm/guided_release.py) use the same two object
assignments as [branch](#branch). Each turn is also a standalone record.
The yes/no question comes from the original branch set. The hypothetical
comes last so earlier questions always refer to the displayed events.

```text
Henry had a cup and a flower.
1. Henry left the cup at home.
2. Henry left the flower there.
3. Henry went out.
4. Alice took the cup.
5. Charles took the flower.
> Who has the cup now?
< Alice.
> What does Alice have now?
< The cup.
> So Alice has the cup?
< Yes.
> If the two people who took the items traded them, who would have the cup?
< Charles.
```

### Composed

The [continuation planner](../nsm/composed_release.py) starts from two
pickups. It uses action preconditions to find legal orders of requests
and gifts. Each initial assignment has four outcomes. Questions ask who
first took an object or who has it now. An independent reader applies
only transfers that appear in the text. All three adapters use the same
split for an unordered object pair.

```text
Михайло мав чашку й квітку.
1. Михайло залишив чашку вдома.
2. Михайло залишив квітку там.
3. Михайло кудись пішов.
4. Людмила взяла чашку.
5. Сергій узяв квітку.
6. Сергій сказав Людмилі: «Дай мені, будь ласка, чашку».
7. Людмила сказала Сергієві: «Дай мені, будь ласка, квітку».
8. Людмила дала Сергієві чашку.
> Хто тепер має чашку?
< Сергій.
```

#### Waiting lists

The [booking planner](../nsm/booking.py) builds a second set of
`composed` records. A group can request places, ask for fewer or
withdraw. Organizers can open up extra places. After each event,
confirmed groups keep their bookings and the queue runs again. Under
one policy a group that cannot fit blocks everyone behind it. Under
the other, smaller groups can pass it.

Each pair varies one policy, the order of two requests, one decision
or one party size. The planner retains a pair only if one applicant's
status changes and an independent question has the same answer.
The [reader](../nsm/booking_text.py) reconstructs the list from the
displayed text and checks both answers. Each question is published
separately. The following two requests would trade places in the
partner story, putting Elizabeth on the waiting list.

```text
There are six spots left on the observatory tour.
Bookings cover whole groups. Staff check the waiting list in order after every change. Once a group has a booking, only that group can give up its spots. If the first group in line cannot fit, everyone behind it waits.
The first request came from Elizabeth for five spots, the second from Kate for three spots.
Kate reduced the request to two spots.
A request for four spots came in from Henry.
> Does Elizabeth's group now have a confirmed booking?
< Yes.
```

The generator keeps 320 pairs, 80 per intervention, and rejects repeated
event sequences with the same actor roles. Within each sequence it tries
different capacities and group sizes, favoring questions where ignoring
the queue rule gives a wrong answer. Controls include counts of free
places and balance yes and no within each split. For the split, it removes
actor identities, counts and policy, and treats reducing a request and
withdrawing it as the same kind of change. This keeps whole patterns of
events together, including across languages and seeds. The six settings
share a single waiting-list model.

#### Cancellations

[Short pairs](../nsm/cancellation_release.py) isolate one step in a
waiting list. All places are taken. A group of four cancels. Its
booking frees four places. If the group was still waiting for the
same four places, its withdrawal frees none. Only the statement of
the group's status changes between the two records.

The standard release draws one pair per person and group size in each
language. A hash of those two values assigns the split across languages
and seeds. Within these pairs the event settings are also disjoint by
split. For example, the first aid course only occurs in probe. The
booking simulator computes each answer. A second check reads the
visible status, size and withdrawal from the two chats.

### Lesson

[Lessons](../nsm/lesson_release.py) ask whether a group or a load will
fit, or when an event will start after a schedule change. Each story
uses a single setting. A pair changes one quantity and keeps the final
question fixed. Each question appears alone and after an intermediate
step. Within this type, validation reserves the workshop and cinema,
and probes reserve the ferry and weather forecast. The two principles
recur in different settings across the dataset.

```text
The morning tour takes up to 15 people. The evening tour has the same limit. So far, 7 people have booked the evening tour.
> How many places are still available in the evening?
< 8.
> Is there room for a group of 8 on the evening tour?
< Yes.
```

## Dictionary records (Ukrainian)

```text
> Слово «боятися» означає думати, що може статися щось погане, і відчувати щось погане.
> Скажи щось зі словом «боятися».
< Маленький Тарас боявся великого пса.
```

(*"The word 'to fear' means to think that something bad can happen and
to feel something bad. — Say something with the word 'to fear'. — Little
Taras was afraid of a big dog."*) The dictionary types exist only in
Ukrainian so far, because only the Ukrainian dictionary has molecules
(18 of them). There are four:

| Type | What it is |
|---|---|
| `defrule` | a molecule's definition as a rule, then a case and its conclusion; drawn for the four words whose action has a consequence (дати, знайти, сховати, їсти) |
| `define` | `> Що означає «X»?` and the definition, with an example from a scene |
| `name` | the definition said, and the word as the answer |
| `newword` | the definition, then one to three things said with the word (above) |

`define`, `name` and `newword` are one record per word in each pass
over the dictionary, so `--n` does not apply to them. The release takes
20,000 `defrule` draws and 1,000 passes over the dictionary, and keeps
at most 300 records of a type about one word. A record that uses a word
outside its layer is dropped.

The definition keeps to the dictionary; an example may also name the
world's objects and the family, words the stories teach by use: «Мама
дала Тарасові яблуко», not «річ» every time. Such a record is then no
lower a level than the pear or the mother it names. The examples of
one answer differ in who tells them — by names, by a word of the family,
as «я», or to «ти» («Ти брехав мені») — and in the thing they name, and
only one of them goes on to what follows, so «Вона зраділа» is not said
twice (`nsm/lexicon/examples.py`).

## Arithmetic

`arithmetic` is the counting of the stories with the things taken away.
Within ten it says every sum, difference and comparison, and the sums
twice more, each with a different thing, where the noun's form follows
the number. Past ten, to a hundred, it says 150 sums, 150 differences,
150 "which is greater" and 150 "which is smaller", the whole times table to ten by ten and every division in
it, the half of every even number, the quarter of every fourth, and
whether each number is even or odd. An operation with two templates is
said in both, so «і» and «плюс» stand on the same numbers. Then each
operation but counted things is written once more in digits, as people
type it (below). That is 1,925 records in words and 1,245 in digits per
language, in one pass; the numbers past ten and the things are drawn by
the seed:

```text
> Скільки буде шість мінус два?
< Чотири.

> Одна груша й сім груш — це скільки груш?
< Вісім груш.

> Скільки буде п'ятдесят вісім плюс двадцять сім?
< Вісімдесят п'ять.

> Шістдесят три поділити на сім — це скільки?
< Дев'ять.

> Половина числа п'ятдесят чотири — це скільки?
< Двадцять сім.

> Двадцять п'ять — парне чи непарне число?
< Непарне.
```

No answer is zero or above a hundred. Things are counted within ten
only: past it the noun's form follows rules of its own in each language
(«двадцять дві груші», «dwadzieścia jeden gruszek»). The templates are
the grammar's `arithmetic` section. A number past ten is said from its
`words`: a teen, a ten, or a ten and a unit in the language's
`compound` («двадцять три», "twenty-three", «treinta y uno»);
`numbers` says any number otherwise (Spanish «uno», not «un»;
«veintitrés» in one word). `past_ten` asks an operation otherwise past
ten: Spanish adds with «más» there, since «ochenta y seis y diez» reads
as one number joined to another by the compound's «y».

**In digits.** A chat asks «17 + 25» or «1+5=», not «сімнадцять плюс
двадцять п'ять». So every sum, difference, product, division,
comparison, half, quarter and even-or-odd is also written in digits and
answered in digits: once each, a product of the times table six times
and a division three times, each time in another wording. A drill
follows (`drill`): every sum of two one-digit numbers and its
differences, then 1,500 sums and 1,500 differences with a number of two
digits, past ten carried or not, a ten borrowed or not, a quarter of
them with a one-digit number; a sum stops below two hundred. A third of
the signed ones are the bare expression, «17 + 25» or «17 + 25 =»; the
rest are worded: «Скільки буде 17 + 25?», "What is 17 + 25?". The signs
are each language's own, spaced or not (`digits.signs`): «·», «*» and
«×» for times and «:» and «/» for division in Ukrainian and Polish,
«×», «*», «x», «÷» and «/» in English.

A sum or difference with a number past nine is answered with its short
steps first, and then what they give: one of six closers of the
language (`digits.so`), drawn by the question apart from its wording.
A sum typed in digits alone, whose language nothing tells, closes one
time in three in «⇒ 93.», a closer of no language that every language
shares, so its likeliest closer is the same in all of them; a sum said
in words closes in its language's words. Two numbers of two
digits go by columns, units and tens apart and then together, or the
tens of the second number on and then its units; one digit added past
a ten or taken below it goes through the ten. A sum that would take one
step only, «40 + 7», is answered at once:

```text
> 59 + 34
< 9 + 4 = 13, 50 + 30 = 80, 80 + 13 = 93. Отже, 93.

> Скільки це — 93-27?
< 93 - 20 = 73, 73 - 7 = 66. Виходить 66.

> 5*1=
< 5.

> What's 57+9?
< 57 + 3 = 60, 60 + 6 = 66. So the answer is 66.
```

**As people type them.** A chat also writes «1+1=?», «скільки 7 на 8»,
«два плюс два», lower case and with no final mark. So the grammar has
wordings as people type them (`typed`), said lower case and never
capitalized: four more ways to ask a sum in digits («{expr}=?»,
«скільки буде {expr}», «скільки {expr}», «порахуй {expr}»; "whats
{expr}"), a word for times («7 на 8», "7 times 8", «7 por 8», «7 razy
8»), and two more ways to ask each sum, difference, product and division
in words («два плюс два», «скільки буде сім на вісім»). A sum or
difference past nine typed in words is answered with the same short
steps, said in words (`steps`), then what they give. Two operations in
one expression (`mixed`, 420 a language) are answered with their two
steps, the product first and brackets before it, then the number:

```text
> скільки 8 + 6
< 14.

> скільки буде три мінус два
< Один.

> скільки буде одинадцять плюс вісімдесят вісім
< Один плюс вісім — дев'ять, десять плюс вісімдесят — дев'яносто, дев'яносто плюс дев'ять — дев'яносто дев'ять. Тож маємо дев'яносто дев'ять.

> 26 - 2 × 5
< 2 × 5 = 10, 26 - 10 = 16. ⇒ 16.

> whats (2+7)*8
< 2 + 7 = 9, 9 * 8 = 72. The answer is 72.
```

`nsm.validate` reads the numbers and the sign back from the question
alone, or the wording of a comparison, a half or even or odd, works the
answer out again, and checks every step: steps only for a sum or
difference past nine, each one true, the last giving the answer; steps
in words are read back by the grammar's `steps` and checked the same
way. An expression of two operations is read back and worked out again
by Python's own grammar of `+`, `-` and `*`, and its two steps must be
true, the product or the brackets first, the last giving the answer.

## Clock

`clock` (`nsm/core/clock.py`) reads a twelve-hour dial in full hours
and halves: what time it will be or was one to twenty-three hours
later or earlier from any full or half hour, what it will be in half
an hour, and how many hours — one to eleven — lie between two full
hours. Eleven and three hours is two; the hour after twelve is one;
thirteen hours on from ten is eleven. A move of two to eleven hours is
also asked counted: one hour at a time, each step starting at the time
the step before gave, and then the whole move, whose answer is the last
hour counted to. A move of a full hour past the dial is also asked
around it: twelve hours, which come back to the same time, then the
hours left, then the whole move. That is 2,004 records per language,
one pass:

```text
> Зараз одинадцята. Котра година буде через три години?
< Друга.

> Зараз пів на восьму. Котра година буде через пів години?
< Восьма.

> Скільки годин від дванадцятої до шостої?
< Шість годин.

> Зараз десята. Котра година буде через годину?
< Одинадцята.
> Зараз одинадцята. Котра година буде через годину?
< Дванадцята.
> Зараз дванадцята. Котра година буде через годину?
< Перша.
> Зараз десята. Котра година буде через три години?
< Перша.
```

The grammar's `clock` section names the hours 1–12 in each case a
question needs («третя», «третю», «третьої»), says a full hour and a
half (`full`, `half`: «пів на четверту» names the next hour, "half past
three" and «las tres y media» the hour itself, «wpół do czwartej» the
next one again) and counts hours with the numerals («дві години», «za
pięć godzin»); `one` says a single hour where a language drops the
numeral («через годину», "in an hour").

## Calendar

`calendar` (`nsm/core/calendar.py`) asks about the week and the year:
the day after or before a day, tomorrow and yesterday, the day two to
twenty-one days on; the month after or before a month, the season of a month,
the months of a season, the season after or before one; and how many
days, months and seasons there are. The seasons are those of the north
of the Earth, where Ukraine, Poland and Spain lie: December, January
and February are winter. A move of two to six days is also asked
counted: tomorrow again and again from the day the step before gave,
then the whole move, whose answer is the last day counted to. A move
past whole weeks is also asked around them: the weeks, which come back
to the same day, then the days left, then the whole move («через
дев'ять днів» is two days after «через сім днів»). How many
days, months or seasons there are is also asked again with a follow-up
in each of three wordings, «Які це?», «Які саме?», «Назви їх.», and the
answer names them all in order. That is 347 records per language, one
pass:

```text
> Сьогодні п'ятниця. Який день буде через два дні?
< Неділя.

> Яка пора року у вересні?
< Осінь.

> Які місяці зимові?
< Грудень, січень і лютий.

> Скільки днів у тижні?
< Сім.
> Які це?
< Понеділок, вівторок, середа, четвер, п'ятниця, субота й неділя.

> Сьогодні п'ятниця. Який день буде завтра?
< Субота.
> Сьогодні субота. Який день буде завтра?
< Неділя.
> Сьогодні неділя. Який день буде завтра?
< Понеділок.
> Сьогодні п'ятниця. Який день буде через три дні?
< Понеділок.
```

The grammar's `calendar` section names the days, the months and the
seasons in each case a question needs («після понеділка», «перед
середою», «we wrześniu»), a season's adjective for its months
(«зимові», "winter months"), counts days with the numerals («через п'ять
днів», «za pięć dni»), lists three months, and joins a whole list
with `and` after one of the `which` follow-ups; `answers` puts an answer
in another case than the nominative (Spanish «¿Qué día viene después
del lunes? — El martes»). `nsm.audit` checks that each case form is
closest to its own nominative, so a list out of order shows.

## Explanations

`explain` (`nsm/core/explain.py`) says how the world goes in general,
in the present, and asks why. No one acts: a time brings a state
(winter brings cold, night brings dark) and a state brings an effect
(cold turns water into ice, dark lets you see the stars). A record says
a chain from a time to a state to an effect and a contrast — another
time with the opposite state, and an effect of that — and asks three
questions: why the effect comes at its time (two rules, one after the
other), whether a state or an effect comes at one of the two times (as
true or as false by the record's own draw, read from the rules and the
opposites: cold and warm, dark and light), and when the contrast's
effect comes. That is 40 records per language, one pass:

```text
Взимку холодно. Влітку тепло. Коли холодно, вода стає льодом. Коли
тепло, лід тане.
> Чому взимку вода стає льодом?
< Бо взимку холодно, а коли холодно, вода стає льодом.
> Чи влітку вода стає льодом?
< Ні.
> Коли лід тане?
< Коли тепло.
```

The grammar's `explain` section says each time and state as the start
of a sentence («взимку», «коли холодно»), each state and effect as a
clause, in question order where the language needs it ("Why does water
turn into ice in winter?", «¿Cuándo se derrite el hielo?»), and the
frames of a rule, the three questions and "because". `nsm.validate`
reads the rules back from the sentences and answers every question from
them alone.

## Science

`science` (`nsm/core/science.py`) is built the same way, for what
things are. One kind of record says that a cat, a dog, a bird or a
flower is alive and a ball, a cup, a book, a key, a chair or a pencil
is not, and that living
things grow and need water, while things that are not alive do not. It
asks why the living one grows or needs water, and whether one of the
two does. The other kind says what two things are made of — wood,
metal or glass — and what the material does: wood floats, metal sinks,
glass breaks easily. It asks what one is made of, why the other does
what it does, and whether one of them floats or sinks. "Is it true" is
answered by a rule or its opposite (what floats does not sink), as yes
or as no by the record's own draw. A thing whose material the rules
say nothing more about is never asked about. A yes-no never repeats
the why. That is 122 records per language, one pass:

```text
Банка зроблена зі скла. Ключ зроблений із металу. Скло легко б'ється.
Метал тоне.
> З чого зроблений ключ?
< З металу.
> Чому банка легко б'ється?
< Бо банка зроблена зі скла, а скло легко б'ється.
> Чи плаває ключ?
< Ні.
```

The grammar's `science` section shapes a thing as a subject (`article`
by gender: "a pencil", «el lápiz») with the words that agree with it
(«живий», «зроблена», «żywa»). It says each fact, and each rule with
the `clause` and `ask` a question takes for one thing. `nsm.validate`
reads the facts back from the sentences and answers every question from
them alone.

## Measure

`measure` (`nsm/core/measure.py`) compares and counts. A comparison
says two facts about three things, each heavier or lighter, longer or
shorter than the next; two facts about one thing share a sentence, the
thing named once («Стілець важчий за книжку, але легший за ліжко»,
`nsm/core/together.py`). It then asks which of the two never compared is
heavier, which of the three is the heaviest or the lightest, and
whether one is heavier than another (as yes or as no by the record's
own draw, and never a fact the text says word for word). The answers
follow by going on from one comparison to the next. The things stand
in the order they have in life — a bed, a table, a chair, a book, a
pencil by weight; a bed, a table, a pencil, a key by length — so the
text is never wrong about the world, and `nsm.validate` checks that
too. A shapes record says that a circle has no corners, a triangle
three sides and three corners, a square four sides of the same length
and four corners, and asks how many corners one has, which shape has
three or four, and whether one has corners at all. That is 107 records
per language, one pass:

```text
A table is heavier than a pencil but lighter than a bed.
> Which is heavier: a bed or a pencil?
< A bed.
> Which of the three is the heaviest?
< A bed.
> Is it true that a pencil is lighter than a bed?
< Yes.
```

The grammar's `measure` section gives the comparatives by gender
(«важчий», «довша», «cięższe»), the case of the thing compared with
(«за стілець», «od krzesła»), the dimension words of a question
("heaviest", «pesa menos», «najdłuższe»), and the shapes said whole.

## Geography

`geography` (`nsm/core/geography.py`) says facts about real places
and asks what follows from them. There are three kinds of record:

- **Countries.** Two capitals, whose capitals they are, the continent of
  each country and the language spoken there. It asks the continent of
  one city and the language of the other, both through its country, and
  whether a city lies on a continent (its own or the other's, as yes or
  no by draw).
- **Directions.** Three capitals in a row, each lying north or east of
  the next, said either way round («Каїр лежить на південь від Рима»);
  two from one city in one sentence («Рим лежить на північ від Сеула й
  на південь від Лондона»).
  It asks which of the two ends lies farther one way, and whether one
  lies north (south, east, west) of the other. Neither is a sentence of
  the text; both follow by going from one city to the next.
- **Rivers.** Two rivers, the capital each flows through and where it
  flows into, and whose capital the first one's city is. It asks which
  country the first flows through (not for the Nile), what the second
  flows into, and
  which river flows through the second's city.

Every fact is so in the world. Capitals, continents, languages and
rivers are in `nsm/core/facts/geography.yaml`. A city lies north or east of another only if its
latitude or longitude is 4 degrees greater. East and west are only said
within 100 degrees of longitude, so going the other way round the Earth
never makes the opposite true. There are 50 countries on six
continents, Oceania among them. Each has one language and one capital,
so every question has one answer; Canada, India and Switzerland, with
more than one language, are left out. Eleven rivers flow through
capitals: the Dnipro, the Vistula, the Thames, the Seine, the Tiber, the
Nile, the Danube, the Tagus, the Chao Phraya, the Han and the Potomac.
Of the 962 pairs of countries on two continents 400 are drawn, and
every two rivers make a record each way round: 606 records per
language.

No fact is tied to one sentence. Each kind of fact has three to five
forms in the grammar, each its own construction, and a record draws one
for each fact, two of a kind in two forms: «Варшава — столиця Польщі»,
«Столицею Польщі є Варшава», «У Польщі столиця — Варшава»; «Польща лежить
в Європі», «В Європі є країна Польща»; «Польською говорять у Польщі»;
«Варшава лежить північніше за Київ», «На північ від Києва лежить
Варшава»; «Варшава стоїть на Віслі, що впадає в Балтійське море». The
facts of a country record come by kind, by country or shuffled. Most
records list them; one in five tells the first as what is known or read
(«Відомо, що…», «У довіднику написано, що…», «Тарас знає, що…»), and
one in five gives them to two people, a line each («Оля: …»). The
questions are in forms of their own too, and ask any slot of a fact: a
country's capital, the country of a capital, a city's continent or
language, outright («Ліма лежить на якому континенті?», «Скажи, якою
мовою говорять у Лімі.»), as a choice of two («Ліма лежить в Азії чи в
Південній Америці?») or as a follow-up of the city the question before
asked of, the city left out («А якою мовою там говорять?»). Two
countries of one language are named in one sentence (the grammar's
`places`):

```text
Столиця Коста-Рики — Сан-Хосе. У Північній Америці лежить Коста-Рика. Іспанською говорять у Коста-Риці та в Чилі. Сантьяго є столицею Чилі. У Південній Америці є країна Чилі.
> Якою мовою розмовляють у Сантьяго?
< Іспанською.
> А це на якому континенті?
< У Південній Америці.
> Це правда, що Сан-Хосе лежить у Північній Америці?
< Так.

Na południe od Sztokholmu leży Londyn. Luanda znajduje się na południe od Londynu.
> Które miasto leży dalej na północ: Luanda czy Sztokholm?
< Sztokholm.
> Luanda leży na południe od Sztokholmu czy nie?
< Tak.
```

The grammar's `geography` section gives the sentences and questions.
In them, {city} is a place in the nominative and {city:gen} in another
form, `in` with its preposition («у Варшаві», "w Warszawie" —
Ukrainian «у»/«в» and Polish «w»/«we» are left to the euphony). It also
gives each place in the forms the templates ask, which `nsm.audit`
checks. `nsm.validate` reads every fact back from its sentence and
checks it against the world. It then answers each question from the
facts alone.

## History

`history` (`nsm/core/history.py`) says dated events and asks what
follows from their years. There are two kinds of record:

- **Events.** Three events with their years, in no order. It asks which
  of two came first, how many years passed from the earlier of two to
  the later, and which of the three came last.
- **A life.** The year someone was born (one of the language's names,
  1930–1995) and three events: one before the birth, one after it, and
  a third on either side. It asks which of two came before the birth,
  how many years passed from the birth to the later event, and whether
  the third happened before the birth (yes or no by draw).

The events are 17, from 1492 (Columbus reaches America) to 2002 (euro
cash): inventions (the first telephone call, Benz's patent, the Wright
brothers' flight, the first mobile phone call, the first website), the
ends of the two world wars, independence and constitutions (the United
States, Poland, Spain, Ukraine), penicillin, the first human flight into
space, the Moon landing, the fall of the Berlin Wall. Every year is the
year the event was. Two events of one year (1918, 1991) are never in
one record. Of every three events of three different years, 160 are
drawn, and three lives for each of the 50 names: 310 records per
language.

An event is said in two to four forms, a record's events each in
another where the language has as many: «У 1989 році впав Берлінський
мур», «1989 року впав Берлінський мур», «1989 рік — це рік, коли впав
Берлінський мур», «Коли впав Берлінський мур, був 1989 рік»; "The
Berlin Wall fell in 1989"; a birth «Оля народилася 1985 року» or «Рік
народження Олі — 1985». The questions have forms of their own («Яка
подія сталася раніше…?», «Що з цього сталося останнім?»).

```text
1991 рік — це рік, коли Тім Бернерс-Лі запустив перший вебсайт. Слободан Лобко народився у 1936 році. Коли Александер Белл здійснив перший телефонний дзвінок, був 1876 рік. 1989 року впав Берлінський мур.
> Що сталося до народження Слободана: падіння Берлінського муру чи перший телефонний дзвінок?
< Перший телефонний дзвінок.
> Скільки років минуло від народження Слободана до падіння Берлінського муру?
< 53 роки.
> Чи Тім Бернерс-Лі запустив перший вебсайт до народження Слободана?
< Ні.
```

The grammar's `history` section gives the sentences and the questions.
An event has three phrases: `said`, the clause after the year («упав
Берлінський мур») and in a yes/no question where the language asks so
(«Czy upadł mur berliński przed urodzeniem Jana?»); `noun`, its name in a question or an answer
(«падіння Берлінського муру»); and `gen`, the form after «від» and «до»
in Ukrainian and «od» and «do» in Polish. The word for years follows
the number by its plural category: «53 роки», «411 років», «21 рік»;
«22 lata», «21 lat». `nsm.audit` checks that every event and category
is there. `nsm.validate` reads every sentence back as an event in any
year from 1000 to 2030 or a birth, and checks each event's year. It
then reads each question back among all the grammar can ask of these
facts and answers it from the years alone.

## Grid

`grid` (`nsm/core/grid.py`) puts three points, A, B and C, on a grid
of six by six and asks what follows from where they are. A point's
first number is how many steps it lies to the right of zero, its
second how many steps up; half of the records say so. There are two
kinds of record, 120 of each per language:

- **Numbers.** The points are said with their coordinates in one
  sentence: «A(5; 4), B(3; 3) і C(3; 5)», "A(5, 4)", «A = (5, 4)» in
  Polish. It asks which of two points lies farther right, left, higher
  or lower; how many steps it is from one point to another in the same
  row or column (or a second comparison where no two share one); and
  where a point ends up when it is moved so many steps one way or two.
- **A drawing.** The points are drawn on the grid, row by row from the
  top, each row with its number on the left and the numbers of the
  columns below; an empty place is a dot. It asks a point's
  coordinates, which point is at a place, and one comparison.
  Half of the drawings are maps. A legend names the three places,
  and the questions use compass directions. Each of the 18 places
  appears on ten maps.

A comparison is asked only of two points that differ that way, a
distance only of two in one row or column, a move only if the point
stays on the grid. Every answer is computed from the points:

```text
На карті північ угорі, схід праворуч.
A — крамниця, B — школа, C — майстерня з ремонту взуття.
5 . C . . . .
4 . . . . A .
3 . . . . . .
2 . . . . . .
1 . . . . . .
0 . . B . . .
  0 1 2 3 4 5
> Які координати має майстерня з ремонту взуття?
< (1; 5).
> Що розташоване в точці (2; 0)?
< Школа.
> Що розташоване далі на захід — крамниця чи майстерня з ремонту взуття?
< Майстерня з ремонту взуття.
```

The grammar's `grid` section gives the sentences and the questions:
`xy` writes a place («(1; 4)» in Ukrainian, as its schools write it,
"(1, 4)" elsewhere), `point` a point with its letter, `rule` what the
numbers mean, `move_part` and `dirs` a move, and `steps` the word for
steps by the number's plural category («1 крок», «2 кроки», «5
кроків»). Ukrainian «угору» and «униз» alternate with «вгору» and
«вниз» as «уранці» does. `nsm.audit` checks every template, slot,
direction and category. `nsm.validate` reads the points back from the
drawing or from the numbers, checks that the text is what the grammar
says of them, and answers each question from those points alone.

## Shapes

`shape` (`nsm/core/shape.py`) draws on a grid of 64, 80 or 100 cells a
side, row by row from the top: an empty cell is a dot, a line `#`, a
point its letter. There are two kinds of record, 60 in all per
language, 20 of each size:

- **A figure.** A triangle, a square, a rectangle or a circle, its
  sides at any slope, and a point P inside it or outside. The corners
  are lettered A, B, C, D in order around it; a circle has its centre
  O. It asks which figure it is, how many sides or corners it has (none
  for a circle), whether a corner is right, acute or obtuse, and whether
  P lies inside. The triangles are right, obtuse and acute in turn.
- **Angles.** Two rays from O, to A and B, and a point P; or three, to
  A, B and C, each turning the same way. It asks each angle's kind, and
  whether P lies inside the angle AOB or which of AOB and BOC is bigger.

The corners have whole numbers, so a right angle is exactly right: the
dot product of its sides is zero. Any other angle asked about lies at
least 15° from a right one, two angles compared differ by at least
15°, and P lies at least three cells from every line, so the drawing
shows each answer plainly. That is why the grid is this big: at 16 to
24 cells a side an angle is a few cells of a stepped line, and two
angles 15° apart differ by a cell or two (tried in #224 and closed). A
record, its drawing (64 rows of dots, `#` and letters) left out:

```text
На малюнку фігура й точка P:
…
> Яка це фігура?
< Трикутник.
> Скільки в неї кутів?
< Три.
> Кут A прямий, гострий чи тупий?
< Прямий.
> Точка P лежить усередині фігури чи поза нею?
< Поза нею.
```

The grammar's `shape` section gives the opening sentences, the names
of the figures, the questions and the answers: `none` for a circle's
corners («жодного», "none"), `kinds` for an angle («прямий»,
"acute"), and what `inside` and `inside_angle` answer («поза нею» of a
figure, «поза ним» of an angle). `nsm.audit` checks every template,
slot, name and kind. `nsm.validate` reads the letters back from the
drawing and tells from them what is drawn: rays from O, a circle round
O, or corners in order, which must make a triangle, a square or a
rectangle. It draws that again, checks that it is the drawing, and
answers each question from those letters alone.

## Numbers

`numbers` (`nsm/core/numbers.py`) asks three questions of one kind,
and half of the records first say the rule they follow. There are
seven kinds, 60 records of each per language:

- **Powers.** A square, a cube, a power of two, three, five or ten
  («2⁷», «10⁶»); the square or the cube of a number; how many zeros a
  power of ten has; which of two powers near one another is greater
  («3⁴» or «4³», «2¹⁰» or «10³»).
- **Roots.** A square or a cube root that is whole («√256», «∛343»);
  between which two consecutive whole numbers one that is not lies
  («√50»: between 7 and 8); which is greater, a root or a whole number.
- **Fractions.** A fraction as a decimal (only a fraction whose decimal
  ends: 3/8 is 0.375), a decimal as a fraction in lowest terms, a
  fraction reduced, which is greater, a fraction or a decimal.
- **The number line.** Two or three points on a line drawn one
  character a tenth, a mark `|` at each whole number with the number
  below it, the letters above: which number a point marks, which of two
  marks the greater number, which lies closer to zero, how far apart
  two lie.
- **Pythagoras.** The hypotenuse from the two legs, the other leg from
  the hypotenuse and one leg, the diagonal of a rectangle from its
  sides, and whether three sides, in any order, make a right triangle
  (yes or no, half each: a side one off makes none). Half of the sides
  come from a right triangle with whole sides, picked among the
  primitive ones first, so 3, 4, 5 and its multiples are not most of
  them; the other half give the root of a number no square divides
  («√13», never «√8», which a school writes 2√2).
- **Trigonometry.** A right triangle ABC, the right angle at C, its
  three sides whole: the sine, cosine or tangent of A or of B, a
  fraction in lowest terms («AC = 6, BC = 8, AB = 10»: sin A is 4/5).
- **Common angles.** The sine, cosine or tangent of 0°, 30°, 45°, 60°
  or 90° (no tangent of 90°: there is none), which of two such is greater,
  which acute angle a value belongs to («cos x = √3/2»: 30°).

Each language names the functions as its schools do: sin, cos, tan in
English, sen, cos, tan in Spanish, sin, cos, tg in Polish and
Ukrainian.

Numbers are written in digits, as a school of the language writes them:
its decimal mark («0,75», "0.75"), its grouping of thousands («1 000
000» from five digits on, "1,000,000" from four), the minus sign «−».
Spanish says «u» for «o» before a number said with an /o/: «¿Cuál es
mayor, √61 u 8?». Every answer is exact, computed with fractions and
whole roots; a comparison is asked only of two that differ by at least
a hundredth, and a record asks no number twice. A line, a right
triangle and its sides:

```text
На числовій прямій позначено точки A, B і C:
  B          C              A
|---------|---------|---------|---------|
−2        −1        0         1         2
> Яке число позначає точка A?
< 0,8.
> Яка точка ближча до нуля: B чи A?
< A.
> Яка точка позначає більше число: B чи A?
< A.

У трикутнику ABC кут C прямий, AC = 10, BC = 24, AB = 26.
> Чому дорівнює cos B?
< 12/13.
> Чому дорівнює sin B?
< 5/13.
> Чому дорівнює tg A?
< 12/5.

> Катети прямокутного трикутника дорівнюють 1 і 9. Чому дорівнює гіпотенуза?
< √82.
> Чи є прямокутним трикутник зі сторонами 51, 14 і 48?
< Ні.
> Сторони прямокутника дорівнюють 18 і 24. Чому дорівнює його діагональ?
< 30.
```

The grammar's `numbers` section gives the rules, the questions and how
numbers are written: `decimal`, `group`, `functions`, a `<kind>_rule`
for each kind, `between_answer` for the two whole numbers, `triangle`
for a triangle's sides. `nsm.audit` checks every template, slot, rule
and function name. `nsm.validate` reads the numbers of every question
back from the slots of its template (a function's name, an angle's
letter, a side, a value such as «√2/2»), the points of a line from the
drawing (a letter's column on the line, the whole numbers under the
marks), the sides of a triangle from its sentence, and answers each
question from what it read alone.

## Logic

`logic` (`nsm/core/logic.py`) says one or two statements about people
who are one thing, a fact about each of two or three named people, and
asks three questions of what follows: of a person («Чи має Мирослава
собаку?») or of everyone («Чи правда, що кожен, хто…?»). The answer is
yes, no, or that it is not known («Невідомо.», "We don't know.", «No se
sabe.», «Nie wiadomo.») where what is said decides neither; half of the
records first say so. There are four kinds, 240 records of each per
language:

- **Everyone.** Everyone who p q; three people, a fact each: p gives q,
  not q gives not p, q or not p decide nothing.
- **Nobody.** Nobody who p q; two people, and a question of everyone:
  the same the other way round, everyone who p q, some who q p.
- **Chain.** Everyone who p q, and everyone or nobody who q r: of
  everyone who p, r or not (the syllogisms), and of a person.
- **Some.** Some of those who p q, and everyone or nobody who q r: then
  some of those who p r, or some do not; and of a person.

The predicates are eight, said in the present: goes to a music school,
plays on a football team, sings in a choir, has a dog, reads every day,
speaks French, lives by the sea, gets up early. Each is said in two to
four forms (the grammar's `logic.forms`), drawn for each fact,
statement and question apart, so a question often asks in other words
than the fact it asks of: another verb («мешкає біля моря», «тримає
собаку», "attends a music school"), another construction ("is an early
riser", "can speak French", «madruga»), or a sentence of its own,
possessive or with the place first («У Івана є собака», «Біля моря
живе Оксана», «Chez Anne, il y a un chien»). A statement about
everyone says there is someone it speaks of: «nobody who p q» answers
«everyone who p q?» with no. «Some» is not asked where «all» is true,
as a reader may take «some» to mean «not all». The answers are even:
of each kind, a question of a person and one of everyone each get yes,
no and «not known» as often as the statements let them; of everyone,
mostly the conclusion from the first statement's start to the last
one's end. An answer is found exactly: a person is the set of
predicates true of them, a statement about everyone allows some sets
only, and a question gets yes where every set the record allows says
yes; a test searches every world the record allows and gets the same.
A chain, and a record that first says what «not known» means:

```text
Кожен, хто тримає собаку, рано встає. Кожен, хто встає рано-вранці, читає кожного дня. Едвард має собаку. Ірина Баранецька встає рано-вранці.
> Чи рано встає Едвард?
< Так.
> Чи правда, що кожен, хто щодня читає, тримає собаку?
< Невідомо.
> Чи читає Ірина кожного дня?
< Так.

Відповідай лише на підставі сказаного: якщо з нього не випливає ні «так», ні «ні», відповідь — «невідомо».
Ніхто з тих, хто тримає собаку, не ходить на хор. У Самуїла є собака. Пан Єфіменко не співає в хорі.
> Чи правда, що кожен, хто має собаку, співає в хорі?
< Ні.
> Чи має пан Єфіменко собаку?
< Невідомо.
> Чи ходить Самуїл на хор?
< Ні.
```

The grammar's `logic` section gives `rule`, the statements `all`,
`none`, `some`, `some_not`, the facts `is`, `is_not`, the question of
everyone `everyone`, and the predicates in the forms the templates take
(`sg`, `pl`, `neg`, `negpl`, `ask`). `nsm.audit` checks every template,
slot and form. `nsm.validate` reads each sentence back among every
statement and fact the grammar can say of the predicates and names, each
question among every one it can ask, checks the text is what the grammar
says of what it read and that it can be so, and answers again.

## Chat kinds: unknown, follow-ups, forms, hello

`unknown`, `followup`, `form` and `hello` (`nsm/core/chatfacts.py`) share one
shape — facts about two people in the logic sentences, a person's two
facts in one sentence («Харитон читає щодня, але не встає рано») — and
ask what a chat adds. Half the `unknown` and `followup` records open with a system
line drawn from the grammar's `chat` wordings (answer from the text,
answer briefly, say you do not know); half have none.

**Unknown.** A third ask where someone lives, of a person in the text
(not one who lives by the sea) or of one not there at all, in five
wordings («Де мешкає…?», «У якому місті живе…?», «Скажи, де живе…»); a
third a yes-no of what is not said of a person; a third who does what
is said of no one. Nothing says it, so it is not known, and the answer
says so in one of the grammar's `unknown.answers`, as the system line
asks: «Невідомо.» or «Невідомо, де живе Іван.» where it asks to say it
is not known, «Не знаю.» or «Я не знаю, хто співає в хорі.» where it
asks to say you do not know, «Невідомо.» alone where it asks to be
brief, any of them with no such line («Про це нічого не сказано.»,
«Тут не сказано, чи Оля співає в хорі.»):

```text
Де текст не каже, відповідай, що невідомо.
Мілена Матійко не встає рано. Дарина Митрахович навчається в музичній школі.
> Де мешкає Мілена?
< Невідомо, де живе Мілена.
```

As many again have no text at all, as a chat may open with a question
about someone no one has told of: where they live, a yes-no about them,
or who does something, a third each. Nothing is said, so the answer is
«невідомо». A question that needs no text, such as arithmetic or the
clock, is still answered, so the cue is a person no text names:

```text
> Чи говорить Варфоломій Сичук французькою?
< Мені невідомо, чи Сичук говорить французькою.

> Who plays on a football team?
< We don't know.
```

**Follow-up.** Who has what is asked and answered with a name; the
next question refers back with that person's pronoun, as only a
conversation can, and is answered from their facts:

```text
Мечислав не ходить на хор, але має собаку. Альба не має собаки.
> Хто з них тримає собаку?
< Мечислав.
> Чи ходить він на хор?
< Ні.
```

Two more shapes ask what a chat asks after an answer, with the rest
of the question left out. **And:** the same question of the other
person, by the name alone, answered yes, no, or «невідомо» where
nothing is said of them and that, a third each. **Who else:** three
people, and of each it is said whether they have it; «А хто ще?» is
answered with the one more who has it, or «Більше ніхто», half each,
and after a name half of them ask «А ще?»:

```text
Емілі Кикошенко розмовляє французькою. Полель не розмовляє французькою.
> Чи розмовляє Емілі французькою?
< Так.
> А Полель?
< Ні.
```

```text
Kent cannot speak French. Kourtney can speak French. Kristle cannot speak French either.
> Does Kourtney know French?
< Yes.
> And who else?
< Nobody else.
```

A fact said of someone a sentence before already said it of is said
with «теж», "too", "either", «también», «tampoco», «też»: «Володислав
Жиздюк теж говорить французькою», not the same words twice. Each shape has 240 records per
language.

Two shapes keep a thread a turn longer (lever L4 of the
[dialogue proposal](proposals/dialogue.md)). **Correct:** drawn as
*and*, but the user corrects whom they asked of, «Ні, я про Філомену.»,
«Вибач, я хотів дізнатися про Магдалину.», and the same question is
answered of the other person. **Back:** who has it, then a yes-no of
the other person by name, then a question with the first person's
pronoun. The two are of different genders, so the pronoun reaches two
turns back to one person only:

```text
Філомена рано встає. Марін грає за футбольну команду.
> Чи грає Марін у футбольній команді?
< Так.
> Ні, я про Філомену.
< Невідомо.
```

```text
Отар Крутенко має собаку й щодня читає. Аня не має собаки, але співає в хорі.
> Хто з них має собаку?
< Отар.
> Чи співає Аня в хорі?
< Так.
> Чи читає він кожного дня?
< Так.
```

**Form.** An instruction about the answer's form opens the record —
the system's part — and the question is asked in that form: one word,
a full sentence, or так чи ні:

```text
Відповідай одним словом.
Демянів Олівія не говорить французькою. Корній розмовляє французькою.
> Хто говорить французькою?
< Корній.
```

**Hello.** The social turns of a chat. The user greets, asks how things
are, who this is or what it can do; the reply greets back with the same
words where greeted. To how things are it says all is well, as people
say it, «Усе гаразд, дякую.» (`fine`); to who this is or what it can do,
and only then, it says what the corpus teaches — questions about a
text, counting, the time and the days, what words mean, capitals,
stories (`does`); then it invites a question. Asked what it likes or
feels — «Ти любиш тепло?», «Що тобі подобається?», «Ти сумуєш?» — it
gives one plain, honest answer in several wordings and asks back
(`likes`, `no_likes`): «Я програма, у мене немає ні вподобань, ні
почуттів. А ти?». Asked its name or whether it is a person — «Як твоє
ім'я?», «Ти людина?» — it says it has no name, or is none, being a
program (`name`, `no_name`; `human`, `not_human`), then what the corpus
teaches and the invitation: «У мене немає імені: я програма.». Asked
which languages it speaks — «Якими мовами ти говориш?» — it names every
language of the corpus, as `tongues` names them after `speaks`, its own
first, then the invitation: «Я говорю українською, англійською,
іспанською, польською, німецькою й французькою.». The
wordings leave out the bench's own («Як тебе звати?»), which asks it
unseen.
Three openings in ten are typed as people type them, lower case and
with no final mark: «привіт, як справи», «hi, who are you». The user
may also thank, say sorry, say «Добре»
or goodbye, and gets a short reply, a goodbye the same words. A record
is an opening, a closer, or a short chat: an opening, the user's facts
and question, the answer, and thanks, «добре» or goodbye. 480 drawn per
language, from the grammar's `hello` section; a release keeps each
text once:

```text
> Що ти можеш?
< Я можу відповісти на запитання про текст, порахувати, сказати, котра година чи який день тижня, пояснити слово, назвати столицю країни або розповісти історію. Про що хочеш запитати?
Олег Чехович грає за футбольну команду. Сусанна рано встає.
> Сусанна встає рано-вранці?
< Так.
> Дякую.
< Нема за що!

> What can you do?
< I answer questions about a text, count, tell the time and the day, say what words mean, know the capitals of countries and tell stories. What would you like to know?

> Як справи?
< Добре, дякую. Питай!
…

> Як твоє ім'я?
< У мене немає імені: я програма. Я відповідаю на запитання про текст, рахую, кажу, котра година і який день, пояснюю, що означають слова, знаю столиці країн і розповідаю історії. Що тебе цікавить?

> Are you a real person?
< No, I'm not a person, I'm a program. I can answer questions about a text, do sums, tell the time or the day of the week, say what a word means, name the capital of a country or tell a story. Ask me something.
```

`nsm.audit` checks the `chat`, `unknown`, `followup`, `form` and `hello`
templates. `nsm.validate` reads the facts, the instruction and each
question back among everything the grammar can say, checks the text is
what the grammar says of what it read, that the follow-up's pronoun is
the answered person's own and that person alone could be meant, that
«а хто ще» is asked only where the facts say it of everyone, and
answers again from the facts.

## Questions with no text

`known` (`nsm/core/known.py`) asks what a chat may ask with no text at
all, and answers it from what the corpus knows: the geography records'
world, a country's capital and the country of a capital, a capital's
continent and language, the river through it. A country the world does
not hold, and «now» — the time, the day of the week, the date, the
season — which no text gives, are answered in one of five forms of «I
don't know» (`known.dont_know`): «Не знаю.», «Я цього не знаю.», «Не
можу сказати.», "I can't say.", «Eso no lo sé.», «Tego nie wiem.». Other questions with no text keep their own
types: the calendar and the clock from a day or an hour given, what a
word means. Each fact is asked in each of its five wordings
(`known.capital`, `capital_of`, `continent`, `language`, `river`), and
each once more typed as people type it, lower case and with no mark:
«яка столиця польщі». So a chat meets a fact however it is put; what is
not known is asked in two wordings, written and typed. One typed
question in five also has one slip in a word of its wording — two
letters swapped, one dropped or one doubled — never in a place's name
and never in a word the euphony may change (`nsm/core/typos.py`): «скажи,
яка столииця анголи». The answer stays what it was. `about`, the
openings of `hello` and the first question of `unknown`, `followup`
and `form`, a quarter of whose records now type it, slip the same way,
and the validators read a slipped question back as the one the grammar
asks. A story's or a talk's questions are typed too, one record in four,
every question of it, the text as written: «чому Тарас засмутився». A
slip there keeps the word's first and last letters, as the names put in
after it make the euphony choose again next to them («попросив у
Павла», never «попросви в Павла»).

A capital, a continent or a language is also offered for a yes or no
(`known.check`, three wordings): the world's own or another of the same
relation, half each. A wrong one is answered no and the right one
(`known.check_no`). And a fact is followed up the way `followup` asks of
people: the same fact of another place by its name alone (`known.follow`:
«А Італії?», "And in Madrid?"), and half the time one more question of
that place with the place left out (`known.then`: «А якою мовою там
говорять?»). A quarter of the checks and follow-ups are typed (`TYPED`).
3,030 records per language:

```text
> Яка столиця США?
< Вашингтон.

> скажи, яка столииця анголи
< Луанда.

> which cty is the capital of bangladesh
< Dhaka.

> Яка столиця Фінляндії?
< Не знаю.

> Який сьогодні день тижня?
< Не знаю.

> Which country is Buenos Aires the capital of?
< Argentina.

> Якою мовою говорять у Буенос-Айресі?
< Іспанською.

> Скажи, якою мовою говорять у Буенос-Айресі.
< Іспанською.

> Це правда, що Бразиліа — столиця Аргентини?
< Ні, Буенос-Айрес.

> Is Italian spoken in London?
< No, English.

> Яка столиця Чехії?
< Прага.
> А Австралії?
< Канберра.
> А якою мовою там говорять?
< Англійською.

> ¿De qué país es capital Brasilia?
< De Brasil.
> ¿Y El Cairo?
< De Egipto.
> ¿Y qué idioma se habla allí?
< Árabe.
```

`nsm.audit` checks the `known` templates and the forms of every country
the world does not hold. `nsm.validate` reads each question back by its
kind and the country or city it names, a check by the value it offers,
and a follow-up by the place it names alone and what it asks after, and
answers each again from the world; a country it does not hold, and now,
must be answered with one of the `dont_know` forms.

## What it knows of a thing

`about` (`nsm/core/about.py`) is asked what the corpus knows of a
thing, an animal, a person or a country, with no text: «Розкажи про
котів.», "Tell me about Poland." (`about.ask`, three wordings, not the
bench's own «Що ти знаєш про котів?», which asks it unseen). The
reply is what the corpus holds about it, two to four sentences: a
concept card's explication, as `meaning` says it, then the one sentence
the worlds give of its thing — what it is made of and what that material
does, else whether it is alive and what every living thing does; for a
country, its continent, capital and language. «Розкажи щось цікаве.»,
"Tell me a fact." (`about.fact`) gets one fact of the worlds, every fact
once: a capital, a continent, a language, a river, a thing alive or made
of something, a rule of the explanations. A card is named by its
`about` form in each language's definitions («котів», "cats", «los
gatos», «kotach»); 250 cards have one in all four languages, and those
are asked. A quarter of the questions are typed as people type them.
«Why» with no text is asked of what the explanations and the science
records answer after a text — a time's effect through its state, a
living thing's trait, what a thing's material does — written and typed,
and answered as they answer it. Eight «why» questions no world answers
(`about.why_unknown`: «Чому трава зелена?», "Why do cats purr?") get one of
the five forms with which `known` answers what it does not hold («Не
знаю.», «Не можу сказати.»); the bench's own («Чому
сніг білий?») is left out, so it asks one unseen. 1,151 records per
language:

```text
> Розкажи про котів.
< Тварина одного виду. Тварини цього виду малі. Багато людей живуть із твариною цього виду у своєму домі. Кіт живий: він росте й потребує води.

> Tell me about Poland.
< Poland is a country in Europe. Its capital is Warsaw, and people there speak Polish.

> Dime un dato.
< El tarro es de vidrio y el vidrio se rompe fácilmente.

> Opowiedz mi o ołówkach.
< Długa mała rzecz jakiegoś rodzaju. Ludzie nią piszą, ludzie nią rysują. Ołówek jest zrobiony z drewna, a drewno pływa.

> Чому вночі погано видно?
< Бо вночі темно, а коли темно, погано видно.

> Чому Місяць не падає на Землю?
< Не знаю.

> Why does a key sink?
< Because a key is made of metal, and metal sinks.
```

`nsm.audit` checks the `about` templates and the form every country
takes in a question. `nsm.validate` finds each question among every one
the grammar can ask of every card and country, written and typed, and
checks the reply is what the card and the worlds give; a fact must be
one the worlds hold. A «why» is answered as the explanations and the
science records answer it, and one no world answers must get «I don't
know».

## Conversations

`conversation` (`nsm/core/conversation.py`) is a chat that changes topic,
as people's chats do: two or three topics, each the whole of a record of
another type. At most one is a text with its questions (`followup`,
`unknown` or `geography`; two texts could say two things of one name),
and the rest are questions with no text: a sum in digits or in words,
what a word means, the calendar, the clock, a question of `known` or,
half the time in its place, one of `about`: what the corpus knows of a
thing, a country or the world. Two topics in a row are never of one
type, so a reader learns to follow the newest turn. Most open with a
greeting and its reply and half close with thanks, «добре» or goodbye,
`hello`'s own lines, so a greeting never derails a chat. 2,400 drawn
per language:

```text
> Добрий день! Що ти вмієш?
< Добрий день! Я відповідаю на запитання про текст, рахую, кажу, котра година і який день, пояснюю, що означають слова, знаю столиці країн і розповідаю історії. Про що хочеш запитати?
> Зараз пів на десяту. Котра година була вісімнадцять годин тому?
< Пів на четверту.
> скільки 8 · (9 + 5)
< 9 + 5 = 14, 8 · 14 = 112. Отже, 112.
> назви столицю японії
< Токіо.
> До зустрічі!
< До зустрічі!
```

Half end, before the closer, with a question about the chat itself
(`RECALLS`), every kind as often, answered from the turns before it:
what the user asked last, «Що я спитав?», quoted as it was written,
with its own quotes turned inner ones («Що означає „лід“?»); the
question before it, «А що я спитав перед цим?»; the last answer again,
on «Повтори.», or quoted, on «Що ти відповів?»; what the user asked
first; the first and the last question, on «Про що ми говорили?»; and
how many questions there were, «Скільки запитань я поставив?» — «Три.»,
counted in the topics, so a chat that asks it greets with no question.
The wordings are the grammar's `conversation` section, the same number
of each kind in every language (`WORDINGS`):

```text
> На якому континенті лежить Софія?
< В Європі.
> Що означає слово «усміхатися»?
< Чийсь рот рухається одним способом, і люди можуть бачити, що ця людина відчуває щось добре.
> А що я спитав перед цим?
< Перед цим ти спитав: «На якому континенті лежить Софія?»

> Що можеш розповісти про випадковості?
< Щось стається, і ніхто не зробив нічого, бо хотів, щоб це сталося. Люди не могли знати раніше, що це станеться.
> Сьогодні понеділок. Який день буде завтра?
< Вівторок.
> Скільки запитань я поставив?
< Два.

> Hey!
< Hey! What do you want to ask?
> Which continent is Copenhagen on?
< In Europe.
> Today is Tuesday. What day will it be in seventeen days?
< Friday.
> Someone moves a door or something like it. After this, nothing can move into a place or out of it. Name the word that means this.
< To close.
> What did you say?
< I said: “To close.”
> Bye!
< Bye!
```

Longer chats keep a thread (lever L4). Three in ten have a topic more,
up to four. Where a text of people's facts has two topics or more after
it, half go back to it at the end, a fact of that text asked again by
name: «А чи тримає пан Яцинич собаку?». And some chats whose `known` topic
names two capitals (three in ten of them) ask which came first or last,
«Яку столицю ти назвав першою?» — «Ліму.». A chat's text is a story of
the scenarios four times in ten — of twenty scenarios: things and
places, giving and asking, counts that change in two or three steps, a
thing lent, moved or taken while someone is away — its text and questions as a story record asks them, and where two
topics or more come after it, most ask one of its questions again at the
end, in the question's first wording, and not with the story:

```text
Феодора Оссолінська мала шість чашок. Дала Мордехаєві Запотоцькому п'ять чашок. Мордехай потім віддав їй дві чашки.
> Хто ж дав Мордехаєві п'ять чашок?
< Феодора.
> Скільки чашок у Феодори?
< Три чашки.
> У кого більше чашок: у Феодори чи в Мордехая?
< Порівну.
> Скільки буде 96 + 38?
< 6 + 8 = 14, 90 + 30 = 120, 120 + 14 = 134. У результаті 134.
> Що можеш розповісти про сумки?
< Річ одного виду. Люди кладуть речі всередину неї. Коли хтось рухається з нею, речі всередині неї рухаються із цією людиною.
> А скільки чашок у Мордехая?
< Три чашки.
> Дякую!
< Будь ласка!
```

A chat's text of people's facts:

```text
Каленик не встає рано. Роберто Яцинич не має собаки.
> Чи живе Каленик біля моря?
< Невідомо.
> Яка пора року в серпні?
< Літо.
> Що тобі відомо про ворогів?
< Хтось, хто хоче робити погані речі комусь іншому. Можливо, вони б'ються на війні.
> Зараз пів на п'яту. Котра година була дві години тому?
< Пів на третю.
> А чи тримає пан Яцинич собаку?
< Ні.
> А що я щойно спитав?
< Ти щойно спитав: «А чи тримає пан Яцинич собаку?»
> До побачення!
< До побачення!
```

`nsm.validate` splits a conversation back into its greeting, its parts
and its closer, finds each part whole among the records of its type —
which their own checks read back — and checks that the topics switch;
a question about the chat it answers again from the lines before it.

One chat in ten goes on in another language from its second or third
topic ([translation](proposals/translation.md)): the user asks in it,
each reply follows the language asked, and a question about the chat
and the closer are in it too. Half of those first ask for the switch in
the chat's own language, and the reply agrees in the other. The topics
after the switch are the other language's own records, told of its own
people, and a question about the chat quotes each earlier question in
the language it was asked in:

```text
Валеріан Сипало має собаку й щодня читає. Барбара Позаяк не має собаки, але співає в хорі.
> Хто з них має собаку?
< Валеріан.
> Чи співає Барбара в хорі?
< Так.
> Чи читає він кожного дня?
< Так.
> Відповідай далі іспанською, будь ласка.
< De acuerdo.
> 98-55, ¿cuánto es?
< 8 - 5 = 3, 90 - 50 = 40, 40 + 3 = 43. Por lo tanto, 43.
> ¿Cuál fue mi pregunta anterior?
< Tu pregunta anterior fue: «Чи читає він кожного дня?».
```

`nsm.validate` finds the request and its reply where the chat asks for
the switch, reads the other language's topics with that language's
slots' own names among its records, and answers the question about the
chat again in the language the chat ends in.

## Translation

`translate` (`nsm/core/translate.py`) is a scene told in one language,
then again in another ([translation](proposals/translation.md)). The
scene is drawn once and each language tells it with its own packs and
grammar from the same draws, so the two texts have the same events,
things and questions in the same order; neither is the other word for
word. The people are the same in both: each is given a first name both
languages list alike, in each language's own forms
([languages](languages.md#people-and-their-names)).

A record is in the file of the language its request is in, and goes
both ways: from that language into each of the other three, and from
each of them into it, the six as often. The request comes before the
text, on a line of its own, or after it:

```text
> Переклади цей текст польською.
Увечері Рената з'їла грушу на вечерю та почистила зуби. Потім вона лягла спати.
< Wieczorem Renata zjadła gruszkę na kolację i umyła zęby. Następnie poszła spać.
> А потім?
< Рената лягла спати.
```

```text
A flower was up high. Fidel wanted it, but he could not reach it. He was sad.
> Translate that into Polish.
< Kwiat był wysoko. Fidel go chciał, ale nie mógł dosięgnąć. Zasmucił się.
```

Half the translated texts are then asked one of the scene's questions
in the record's own language, answered in it, whichever language the
text was in, as above. A third shape asks of one question or answer of
the scene in quotes, which is translated and not answered:

```text
> Переклади «Because Monika could not reach the key.» українською.
< Бо Моніка не могла дістати ключа.
```

Each language names the others in its grammar's `translate:
languages` («англійською», "into Polish", «al inglés», «na
angielski»), and says the requests in `ask`, `after` and `say`. A told
text is one paragraph, so its translation is one answer line; a
sentence with quotes in it is not asked in quotes, nor one of fewer
than three words. `nsm.validate` tells the scene again from the
record's draws and finds the two tellings whole in the record's shape,
the request among the grammar's, naming the language translated into
and no other, and a question after the text among the scene's in the
record's own language, answered as that telling answers it.

Then records with no text: a card's word into another language,
answered with the word that language gives the card; a word of another
language explained, with this language's word and then the card's
explication; and the language a sentence of a scene is in. A word two
cards of a language share is asked in neither way, nor one in another
script than the language's own («ASCII»). Each language names its own money (the card `currency` is
«гривня» in one and "dollar" in another), so a scene that names money
is never translated nor asked in two languages, and the card's word is
not asked across languages.

```text
> Explain the Spanish word “tubería”.
< Pipe. A long tube of one kind.
```

```text
> W jakim języku jest to zdanie: „Ivey has it”?
< Po angielsku.
```

One story or talk in ten of the other types is asked in two languages
(`translate.crossed`): its text in its file's language and its questions
and answers in another, or its text in another and its questions and
answers in its own, or its questions in its own, the first asking to be
answered in another, and every answer in that one. The two tellings
take the same draws and the same people, and each asks the scene's
questions one by one in their order, which `nsm.validate` holds for
every story and talk, so each answer is the other telling's answer to
the same question:

```text
Еміліо вранці прокинувся. Він умився й з'їв сливу на сніданок. Перед цим він одягнувся.
> Еміліо прокинувся. Що було потім? Відповідь дай англійською.
< Emilio washed his face.
> Якого кольору слива?
< We don't know.
```

## Pretend

`pretend` (`nsm/core/pretend.py`) holds two sources in one record, lever
L2 of the [dialogue proposal](proposals/dialogue.md). The text says a
fact of the geography records otherwise, in a game or a tale: a
country's capital, a city's continent, or the language spoken in it.
The question about the text is answered from the text. Then «А
насправді?» is answered from the world, as `known` answers the bare
question:

```text
У грі, яку вигадали діти, столиця Анголи — Багдад.
> Яке місто — столиця Анголи в цій грі?
< Багдад.
> А насправді?
< Луанда.
```

The value the text gives is another the world holds for the same fact,
so it is never the world's own. Each fact of each place is told twice,
in frames and wordings drawn by the fact.

Two more families take the two sources beyond geography. The science
records' world turned around: a thing that is not alive is alive, grows
or needs water; a living one does not grow or need water; a thing does
the opposite of what its material does. The question about the text is
a yes or no, of the fact told or of its opposite (what floats does not
sink), and the world answers it as the science records' world says:

```text
У казці, яку розповіла бабуся, стіл тоне.
> Чи плаває стіл у цій казці?
< Ні.
> А насправді?
< Так, стіл плаває.
```

Each such fact is told four times, and once of the four as the world
says it («стіл не тоне»), so the world's answer is not merely the
text's turned over. And a pet named as a capital is where the text puts it,
while the city is where the world does:

```text
Кота звуть Каїр. Зараз Каїр лежить на ліжку.
> Де зараз Каїр?
< На ліжку.
> А де місто Каїр?
< В Африці.
```

Each capital names a pet twice. The bench's grounding probe names a pet
and people after Tokyo, Sofia, Kingston and Santiago, and makes a metal
key float or live in a story; those stay out of the records, so the
probe asks what no record shows. The grammar's `pretend` section says
the stories, the facts, the questions and the turns to the world, and
its `science` and `named` the two families; a language with none has
no such records, and one without a family has none of that family.
`nsm.validate` finds the family, the fact and the place or thing by the
question, what the text tells by the frame, and both answers again.

## Instructions

`instruct` (`nsm/core/instruct.py`) is instruction following in a chat:
a list or a short text, then turns that each change it as the user
asks, every answer the whole result, every turn on the result of the
one before. Four kinds, two hundred records or more each:

- `list`: a list of things or of numbers, then three to five turns:
  sort it (by the language's own alphabet, or by size either way),
  reverse it, remove the n-th, the last or a named item, add one at the
  start, the end, before or after another, replace one, keep or drop
  the words that start with a letter or the even, odd, greater or
  smaller numbers; undo the last change, and the one before; ask how
  many there are now, what the list was at the start, which item is
  first or last, whether one is there. The things are the language's
  own words for some two hundred kinds of things — animals, food,
  tools, furniture, materials, places — not a list shared by the
  languages. An edit the list cannot take (an item it lacks, a place
  past its end, an undo with nothing to undo) is refused, and the
  answer says why:

```text
Мій список чисел: 58, 47, 8, 75.
> Прибери число 71.
< У списку немає числа 71.
> Поверни, як було перед цим.
< Нема чого скасовувати: список ще не змінювався.
> Викресли число 80.
< У списку немає числа 80.
```

- `text`: two to four sentences of a story the corpus tells (one of
  45 scenarios that every language tells plainly), its people called
  by their first names, then edits answered with the whole text on one
  line: a name replaced by another of the same gender in every form the
  text says it in, a sentence deleted, two swapped, only the first ones
  kept, a sentence added at the start or the end, a name or a thing
  written in capitals, the sentences numbered; or how many sentences or
  words there are (now, once something has been edited):

```text
Ось текст: Ната мала три квітки. Знайшла ще дві квітки.
> Заміни ім'я «Ната» на «Міріам».
< Міріам мала три квітки. Знайшла ще дві квітки.
> Напиши слово «Міріам» великими літерами.
< МІРІАМ мала три квітки. Знайшла ще дві квітки.
```

- `branch`: turns of more than one step — a condition with both its
  branches, as often true as false (an item in the list or not, more
  than so many items, the first number greater than the last); two or
  three edits in a row; an edit, then only the number of items, only
  the first or the last; a yes-no to be answered yes or no, «still»
  only of an item the list held; an undo of a whole turn:

```text
Ось числа: 32, 60, 88, 74, 81.
> Додай на початок списку число 63, а тоді заміни в списку число 60 на 6.
< 63, 32, 6, 88, 74, 81.
> Скасуй останню зміну.
< 32, 60, 88, 74, 81.
```

- `keep`: a rule about the answers given once, before the list —
  capitals, numbered items, semicolons, the count at the end, one word
  — kept by every answer after it: edits, undos, questions about the
  list and its start. A turn drops the rule or puts another in its
  place, and a rule dropped may be given again later. Under one word an
  edit is answered «Готово.», and a question with the bare item; a
  rule about how the list is written leaves other answers as they are;
  the count ends every answer:

```text
Відтепер закінчуй відповідь кількістю пунктів.
Візьми ці числа: 39, 86, 9, 94, 44, 23, 21.
> Переверни список.
< 21, 23, 44, 94, 9, 86, 39. Усього: 7.
> Чи є в списку число 16?
< Ні, немає. Усього: 7.
> Більше так не треба. Відтепер нумеруй пункти списку. Яким був список спочатку?
< 1) 39, 2) 86, 3) 9, 4) 94, 5) 44, 6) 23, 7) 21.
> Прибери всі числа, більші за 23.
< 1) 21, 2) 23, 3) 9.
```

A list's edits are drawn on the list as the language has it, so after a
sort by its alphabet the third item is that language's third; what an
edit of a text picks (a sentence, a word, a person) is found in the
told text. The grammar's `instruct` section says every turn, an item in
each place an instruction names it (`after_to`, `before_to` after a
verb of putting: German «setz die 79 vor die 14» but «füge sie vor der
14 ein») and every refusal; `nsm.audit` holds each language's wordings
to the slots of the English ones, and `nsm.validate` reads the list or
text and every turn back and works each answer out again.

## Relations

`relation` (`nsm/core/relation.py`) says a few facts about named people
and asks what two or more of them tell together, never what one fact
says. There are two kinds, 150 records of each per language, and each
kind also short (120 of each) — three people and two facts, every
question decided:

- **Born.** Four people, three facts of who was born before or after
  whom («Оля народилася раніше, ніж Петро.»), joining all four; or, in
  a fifth of the records, two facts of two pairs that nothing joins
  («Іван народився раніше, ніж Ганна.»), so every question across them
  is «Невідомо.». Then who
  of two that no fact compares was born earlier, who of them was born
  first or last, and whether one was born before another, of another
  two, so that no order is asked twice: by going on from one to the
  next, or «Невідомо.» where nothing joins them that way. Half of the
  records first say so.
- **Kin.** Four or five people of one family, three or four facts of
  who is whose mother or father, brother or sister («Ганна — мама Олі.
  Петро — брат Олі.»). Then twice how one is related to another
  («Ким Ганна доводиться Іванові?» «Бабусею.»), and once whether one
  is another's grandmother, uncle, cousin… (yes or no).
- **Short.** Three people, two facts: a chain of births across a
  middle one, a grandparent chain, or a parent with two children —
  the same joins with nobody else in the record to keep track of, and
  the same questions, all of them decided.

The facts about one person share a sentence, the person named once
(`nsm/core/together.py`): those of one kind list the others, and two
kinds are joined — «Йоганна народилася пізніше, ніж Валер'ян, але
раніше, ніж Зінаїда й Мартіна», «Леонард — тато Гаріка й Якоба та брат Фотинії».

A fact and a question come in several forms, each its own construction,
drawn apart from what the record says and asks: «Оля старша за Петра»,
«Оля народилася раніше за Петра»; «Ганна є мамою Олі», «Ганна
доводиться Олі мамою», «Мама Олі — Ганна», and the other way round,
«Оля — донька Ганни» (not for a brother or a sister, whose other way
round is the same fact of the other one). A person's facts share one
form, so the sentence that joins them stays whole: «Сергій молодший за
Олега й Федора». The questions: «Хто старший: Оля чи Петро?», «Хто з них
наймолодший?», «Хто народився першим?», «Хто Ганна для Івана?» —
«Бабуся.»

A brother and a sister have the same mother and the same father, as the
cards say: a parent of one is a parent of the other, a parent's parent
a grandparent, a parent's brother an uncle, the child of a parent's
sister a cousin. Two with the same mother alone are not called brother
and sister: they may have different fathers. Each record is drawn from
a whole first: an order of four births, a family of three generations.
It says part of it, no fact that the others already tell, and every
answer it gives is true of the whole. In the full records the answers are
even: who was born earlier is known as often as not, and so is who was
first or last;
yes, no and «not known» come alike to whether one was born before
another; each of the eight relations is asked about as often as the
others, and yes as often as no. Births, and a family:

```text
Марічка старша за Сальму. Сальма молодша за Жозефіну. Ференц народився
раніше, ніж Марічка.
> Хто з них наймолодший?
< Сальма.
> Чи старша Сальма за Ференца?
< Ні.
> Скажи, хто народився раніше: Ференц чи Жозефіна.
< Невідомо.

Томаш — брат Квіткослави. Квіткослава є мамою П'єра. Сестра П'єра — Лілія. Сюзанна — мама Томаша.
> Чи є Томаш дядьком П'єра?
< Так.
> Ким є Сюзанна для Лілії?
< Бабусею.
> Хто Квіткослава для Лілії?
< Мама.
```

The grammar's `relation` section gives `rule`, `born` (the verb by
gender), `before`, `after` and the questions `earlier`, `first`,
`last`, `was_before`; `kin_is`, `kin_ask`, `kin_answer`, `kin_yesno`,
and `kin`: each relation by gender in the forms the templates take, and
where a language tells them apart, by the gender of the one between
(Polish «bratanica», a brother's daughter, «siostrzenica», a sister's).
A person is a name in its forms; names alternate by gender in
`names.yaml`, so a record draws its people by gender in any language.
The text then names them from thousands of names, and a relation names
nobody by surname: a family shares one
([People and their names](languages.md#people-and-their-names)).
`nsm.audit` checks every template, slot and form, and that the names
alternate. `nsm.validate` reads each fact back among every fact the
grammar can say of the people the record names, each question among
every one it can ask of them, checks the text is what the grammar says
of what it read and that it can be so, that no question asks what one
fact says, and answers again. Cards for son, daughter, grandson,
granddaughter, uncle, aunt and cousin are explicated.

## Sequences

`sequence` (`nsm/core/sequence.py`) shows a few cases of one rule and
asks for the rule and what it gives next: induction, from cases to a
rule. There are four kinds: 240 records of numbers and of breaks per
language, 120 of patterns and 60 of letters, as many as an alphabet
gives by a step:

- **Numbers.** Five numbers by one rule. Then what comes next, the
  number at the seventh or eighth place or before the first, and the
  rule in words («Кожне наступне число на 4 більше за попереднє.»).
- **Breaks.** Six numbers that should follow one rule, one of them off
  by one to three. Then which number breaks the rule, what it should
  be, and the rule.
- **Letters.** Five letters of the language's own alphabet, each one,
  two or three places after or before the one before (Spanish «K, L,
  M, N, Ñ»). Then what comes next and before the first, and the rule.
- **Pattern.** Symbols (○ ● △ ▲ □ ■) repeating in a group of two to
  four, shown twice over and some more. Then what comes next, what
  stands at a place up to the thirtieth, and the group.

A rule of numbers is one of eight families: adding or taking away the
same number, doubling, tripling, adding one more each time, the squares
of numbers in a row, each the sum of the two before, adding two numbers
in turn. Every number a record says is below 1,000, so no language
groups its digits. The rule is found, not assumed: of every rule of the
eight families over bounded numbers, the records keep the lists exactly
one rule gives; a broken list, where exactly one rule gives all its
numbers but one and none gives them all. A test finds each rule again
by algebra with no bounds, so no rule of any size gives the numbers
too. The families, the places broken, the letter steps and the group
sizes are drawn in turn; tripling gives only two lists of five below
1,000 that a record can ask more of. Squares, a doubling with one number
off, and letters:

```text
Числа йдуть за одним правилом: 64, 81, 100, 121, 144.
> Яке число буде наступним?
< 169.
> Яке число буде на 8-му місці?
< 225.
> За яким правилом ідуть ці числа?
< Це квадрати чисел, що йдуть підряд: 8², 9², 10² і так далі.

Ці числа мали йти за одним правилом, але одне з них записане неправильно: 12, 22, 44, 88, 176, 352.
> Яке число не відповідає правилу?
< 12.
> Яким мало бути це число?
< 11.

Літери йдуть за одним правилом: С, Т, У, Ф, Х.
> Яка літера буде наступною?
< Ц.
> Яка літера стояла б перед першою?
< Р.
```

The grammar's `sequence` section gives the openings (`numbers`,
`breaks`, `letters`, `signs`), the questions, a rule for each family
(`rules`), each letter step (`letter_rules`: `after2` is two places
after) and a pattern's `groups`; the letters are the grammar's
`words.alphabet`. `nsm.audit` checks every template and slot.
`nsm.validate` reads the kind from the opening and the numbers, letters
or symbols from its list, checks that one rule gives them and that the
text is what the grammar says, and answers each question again.

## Minds

`mind` (`nsm/core/mind.py`) tells what happens in a room and asks who
knows what: the box task and past it. Every record first says the rule
that makes the answers exact: whoever is in the room sees everything
that happens there, whoever has left sees nothing, everyone believes
what they are told and thinks the one who tells them believes it too.
There are two kinds, 240 records of each per language:

- **Moved.** Two or three people; one puts a thing (a ball, a book, a
  phone, a wallet, a map, a cup, an umbrella or a hat) in a drawer, a
  basket, a bag, a box, a cupboard, a backpack, a suitcase or a chest.
  Then three to five events: someone leaves, comes back, moves the
  thing elsewhere, or tells another where it is. Then where the thing
  is, where someone will look for it, whether someone knows where it
  is (now and then the one who will look, so the belief and the world
  are asked side by side of one person), and where one thinks another
  will look.
- **Contents.** Two or three people and a box from under candies,
  pencils, matches or cookies that holds something else: buttons,
  stones, coins, shells, nails. Someone opens it, alone or before
  whoever is in the room, and closes it again. Then what is really in
  it, what someone thinks is in it, whether they know, and what one
  thinks another would answer if asked.

A telling happens only between the only two in the room, to one who
does not know, and never says what that one believes already. Half the
records of each kind have one: half of those say what the teller
believes, half a lie. Each one believes what the last thing they saw or
were told says; what one thinks another believes is what the last thing
both of them saw (or one told the other) says. `minds` follows the
events one by one, and a test finds every belief again from the last
event that reached its holder. Someone always ends with a false belief;
whether the one asked about believes what is so, whether the one asked
knows, and whether one is right about another's belief each come out
yes as often as no. No record has a key: train never shows a false
belief about one (`HELD_SCENES` in `nsm/release.py`).

About half the records of each kind (every other four, so with each
telling alike) end with one in the room looking: searching for the
thing («Заза повернувся в кімнату й почав шукати книжку», a last event
that changes no belief: one searches where one believes it is), or
opening the box they have not opened yet. Never the one who did the
last thing, except one who has just come back to search. Then a
question applies the deeper definition of the card `surprised`
(something happened that one expected otherwise): «Чому Заза
здивувався, коли шукав книжку?» — «Бо він думав, що книжка в кошику»;
or «Чи здивувався Гіоргі, коли відкрив коробку?» — «Ні: він знав, що
там монети», where they saw it or were told the truth. One was
surprised exactly where what they believed just before they looked was
not so; why is asked only then, and yes as often as no. The question
maps to `ask:surprised`, so these records are no lower than the
definition's level. A thing moved, and a box (its rule left out) with
a telling:

```text
Хто є в кімнаті, бачить усе, що там відбувається; хто вийшов, не бачить нічого. Кожен вірить тому, що йому кажуть, і думає, що той, хто каже, теж у це вірить.
Юліка Євдоченко, Паула Циплюк і Савелій Барвіненко в кімнаті. Євдоченко поклала гаманець у рюкзак. Савелій вийшов із кімнати. Паула вийшла з кімнати. Євдоченко переклала гаманець у коробку. Паула повернулася в кімнату. Євдоченко сказала Паулі, що гаманець у коробці.
> Де зараз гаманець?
< У коробці.
> Де Савелій шукатиме гаманець?
< У рюкзаку.
> Чи знає Савелій, де гаманець?
< Ні.
> Де, на думку Паули, Євдоченко шукатиме гаманець?
< У коробці.

…
Сусанна й Зиновія в кімнаті. На столі стоїть коробка з-під олівців. Сусанна сказала Зиновії, що в коробці ґудзики. Зиновія вийшла з кімнати. Сусанна відкрила коробку, побачила, що в ній цвяхи, і знову закрила її.
> Що насправді лежить у коробці?
< Цвяхи.
> Що, на думку Сусанни, лежить у коробці?
< Цвяхи.
> Чи знає Зиновія, що лежить у коробці?
< Ні.
> Що, на думку Сусанни, відповість Зиновія на запитання, що лежить у коробці?
< Ґудзики.
```

The grammar's `mind` section gives `rule`, `and`, `together` (who is
in the room), `box`; each event by the gender of the one who acts
(`put`, `leave`, `back`, `move`, `tell`, `open`, `show` for a box
opened before others, `tell_box`, `search`, and `back_search` for one
who comes back and searches); the questions (`where`, `look`,
`knows`, `thinks`, `surprised`, `was_surprised`, and `real`,
`believes`, `knows_box`, `thinks_box`, `surprised_box`,
`was_surprised_box` for a box; those of surprise one string or by
gender); what one `thought` or `knew` was there (`thought_box`,
`knew_box`), by gender, in the answers `because`, `yes_because`,
`no_because`; `things`, `places` (`into`, `in`), `labels` and `inside`
in the forms the templates take. `nsm.audit` checks every template,
slot and form, and that the names alternate by gender. `nsm.validate`
reads the people and the box from the first sentences, each event among
every one the grammar can say of them, each question among every one it
can ask; checks the events keep the rule and the text is what the
grammar says of them, that a question of surprise asks of one the text
tells look once (and why only of one who was surprised), and answers
again. The card for room is explicated.

## Episodes

`episode` (`nsm/core/episode.py`) is a story of another shape than the
scenes of the packs: a person with a goal and a plan, the world that
breaks part of the plan, and what would have happened otherwise. The
plan is said in the person's own words, thought or written to someone,
and has one fallback or two: «Куплю яйця в крамниці. Якщо крамниця буде
зачинена, попрошу в сусідки. А якщо сусідки не буде вдома, піду на
ринок». The ways are tried in order until one works, or all fail and
the goal is given up. There are six errands (eggs for a pie, a way to
the lake, a novel for the book club, a way into a locked flat, a drill
for a new shelf, a way to the station for a morning train), each with
three ways; every third round of the errands the plan keeps only the
first two. There are two kinds, 144 records of each per language:

- **Detour.** One way fails, or more, or all. Told in the order it
  happened, or the outcome first and then how it came to be; the plan
  thought, or written to a second person.
- **Irony.** Someone else has already solved it (bought the eggs, has
  the novel, found the keys, drives to the lake, left a drill in the
  wardrobe, knows that the train leaves an hour late) and the person,
  who was sure of the opposite, does not know: the reader is told at
  once, right after the need, by the sentence that brings the other one
  in («А його сусід по квартирі Едвін купив цей самий роман ще місяць
  тому…»), or only at the end, when the other one is first named and
  says so. Then the plan is never written to that other one.

The questions differ from story to story, four or five of: why the
person took a later way (because the one before failed); what would
have happened had one way gone otherwise; what the person meant to do
if a way failed, whether or not it did; how it ended; of a detour,
whether the person gave up when a way failed; and of an irony, whether
there was an easier way or whether the person knew of it, and why the
other one's words surprised them. Then, as a chat asks on: half of the
records that ask how it ended ask why that way right after it, bare
(«Де Аліна зрештою дістала яйця? — На ринку. — Чому? — Бо сусідки не
було вдома»), in place of its full «why»; and half of all ask what a
way was for: what the person did first and then «Навіщо?», or a way
tried in full, «Навіщо Аліна пішла до крамниці? — Щоб дістати яйця».

A counterfactual asks either whether the person would have taken a
later way («Якби крамниця була відчинена, чи пішла б Оля до сусідки?»
— «Ні: вона купила б яйця в крамниці») or whether they would have
reached the goal («Якби сусідки теж не було вдома, чи спекла б Оля
пиріг?»). A failed way imagined working ends the search there: no to
the later way, yes to the goal. The way that worked imagined failing
sends the person on to the next way, or, where it was the last of a
detour's plan, leaves them with nothing more: «Ні: іншого плану в неї
не було». (In an irony the other one would have solved it all the same,
so that is not asked.) Yes and no are asked as often as each other in
each kind, and a plan of two ways, which is asked nothing of a third,
is asked a counterfactual nearly every time.

Two questions are answered by applying a concept card's deeper
definition to the story, not by finding a sentence that says it:

- **Gave up** (`give_up`: someone did something because they wanted
  something to happen, could not do it, thinks it cannot happen, and
  stops). «Чи здалася Оля, коли крамниця була зачинена?» — «Ні: тоді
  вона пішла до сусідки»: a way that failed with another after it in
  the plan; «Так: інших способів у неї вже не було»: the plan's last
  way failed. Asked of detours only, yes and no as often as each
  other.
- **Surprised** (`surprised`: something happened; before, someone
  expected something else). Every irony says what the person was sure
  of («вона була певна, що вдома не лишилося жодного яйця»), and the
  other one says the opposite at the end, so «Чому Оля здивувалася
  словам Сергія?» — «Бо вона була певна, що вдома не лишилося жодного
  яйця». Asked as "why" only: every irony is a yes, and no story has a
  decidable no.

The record names the card in its concepts, so its level is never below
the deeper definition's, and every language has a word for each card.

Every answer follows from the plan and the tries together: a test runs
the plan against the world, once as it was and once with one way
imagined otherwise, and finds each answer again.

Of a detour with a plan of two ways, told outcome first, and of an
irony told at once:

```text
У неділю Алексіс так і не встиг на ранковий потяг до батьків. А вокзал був на іншому кінці міста, і потяг відходив о восьмій. Алексіс написав Олексі: «Поїду автобусом. Якщо автобус не прийде, візьму таксі». Алексіс пішов на зупинку, але автобус так і не прийшов. Тоді він викликав таксі, але вільних машин не було.
> Що Алексіс збирався зробити, якщо автобус не прийде?
< Узяти таксі.
> Чи здався Алексіс, коли вільного таксі не було?
< Так: інших способів у нього вже не було.
> Якби було вільне таксі, чи встиг би Алексіс на ранковий потяг?
< Так: він поїхав би на таксі.
…

Ronny's book club was meeting on Friday to talk about a new novel, and he had not read it yet. He did not even have a copy and was sure no one in the flat had one. But his flatmate Gino Cameron had bought that very novel a month before and put it on the shelf without ever mentioning it. Ronny thought, “I'll get it from the library. If all the library's copies are out, I'll borrow it from a friend. And if my friend has lent it to someone, I'll buy it at the bookshop.” He went to the library, but all its copies were out. Then he called a friend who had the book and went round to borrow it. At home Cameron saw the book and said, “But I have that novel! It's been on my shelf for a month.” Ronny could only shake his head. By Friday he had read the novel all the same.
…
> Did Ronny really have to look for the book?
< No: Cameron had it on his shelf.
…
> Why was Ronny surprised by what Cameron said?
< Because he had been sure no one in the flat had the novel.
```

(*"On Sunday Alexis missed the morning train to his parents'. And the station was on the other side of town, and the train left at eight. Alexis texted Oleksa: 'I'll take the bus. If the bus doesn't come, I'll take a taxi.' … — Did Alexis give up when there was no taxi free? — Yes: there was nothing else he could do. — If a taxi had been free, would Alexis have caught the morning train? — Yes: he would have taken a taxi."*)

The grammar's `episode` section gives the plan's frames (`thought`,
`said`, `if`, `and_if`), the joins of the tries (`first`, `then`,
`after`, `and`, `and_clause`, `but`), the questions and answers (`why`,
`because`, `would`, `yes`, `no`, `yes_would`, `no_plan`, `plan_if`,
`gave_up`, `gave_up_yes`, `gave_up_no`, `surprised`) and per errand its
sentences (`goal`, `need`, `need_then`, `need_think`, `setup`,
`reveal`, `reveal_late`, `irony_end`, `end_ok`, `end_fail`, `first_ok`,
`first_fail`, the questions `how_q`, `done_q`, `easier_q`, `knew_q`,
`would_done` and the answer `surprised_a`)
and its three ways: what one says one will do (`will`), the failure as
the plan names it (`if_fail`, `fail_q`) and as it happens (`fail`,
`because`), the way taken (`go`, `go_q`, `get`), the counterfactuals
(`cf_ok`, `cf_fail`, `would_go`, `would`) and the short answers (`do`,
`how`). A value is a string or a pair `m`, `f` by the gender of the one
who acts; `setup`, `reveal`, `reveal_late` and `easier_a` go by the
gender of the other one, who is introduced with the planner's own
pronoun (`pos`: «його», «її»). `nsm.audit` checks that every sentence
is there with the slots the English one fills; `nsm.validate` reads the
story back as the one errand, plan, plan length and tries the grammar
tells so, and answers again from the plan and the tries alone.

## Predictions

`predict` (`nsm/core/predict.py`) sets up a scene and the rule it runs
by, then asks what it comes to. Every answer is found by running the
scene step by step, the way it would go, and a test finds each one
again another way, without running. There are four kinds: 240 records
of dominoes per language, 120 of gears and of lamps, and 60 of snails,
as many walls as a snail climbs within ten in two days or more:

- **Dominoes.** Six to nine dominoes stand in a row of ten to fourteen
  cells, drawn as letters with a dot for an empty cell; a falling
  domino knocks over the one in the next cell, and a fall does not pass
  an empty cell. Someone pushes one to the right or to the left. Then
  how many fall (or stay standing), whether one of them falls, and
  which falls last. At least two fall and at least one stays standing;
  whether the one asked about falls is yes as often as no.
- **Gears.** Four to six gears, each meshed with another, and someone
  tries to turn one clockwise or the other way; two meshed gears turn
  in opposite directions, and if one would have to turn both ways at
  once they jam. Half the records close a ring of an odd number of
  gears and jam. Then which way a gear turns, whether two turn the
  same way, whether the gears turn at all. The letters do not follow
  the order the gears were joined in.
- **Climb.** A snail climbs a wall by day and slides down by night,
  and once at the top it stays there. Then how many days it needs, how
  high it is after so many days and nights, whether it gets there in
  so many days. In 49 walls of 60, the height divided by what the
  snail gains in a day and a night, rounded up, is the wrong number of
  days: on its last day it gets to the top before the night.
- **Cycle.** A lamp shines two to four colours in turn, each for one
  to four minutes, then starts again; one colour has just come on.
  Then the colour in so many minutes, whether it is a given colour
  then, and in how many minutes another colour first comes on. A
  question never asks of the moment the lamp changes.

Every number stays within ten. The test finds the dominoes that fall
as the run of them side by side with the pushed one, the gears' ways
by trying every way for every gear, the snail's days and heights and
the lamp's colours by arithmetic. All 240 texts in each language are
different. Dominoes, jammed gears (their rule left out), a snail that
division would get wrong, and a lamp:

```text
Доміно стоять у ряд, кожне у своїй клітинці; крапка — порожня клітинка. Доміно, що падає, збиває доміно в сусідній клітинці в той бік, куди падає; через порожню клітинку падіння не переходить.
A B . . C D E . . . F G H
Мальва штовхнула доміно E ліворуч.
> Скільки доміно залишиться стояти?
< П'ять.
> Чи впаде доміно C?
< Так.
> Яке доміно впаде останнім?
< Доміно C.

…
Шестерня B зачеплена із шестернею D. Шестерня B зачеплена із шестернею A. Шестерня D зачеплена із шестернею A. Шестерня D зачеплена із шестернею C. Дмітрій Мільченко пробує повернути шестерню A проти годинникової стрілки.
> Як крутитиметься шестерня C?
< Ніяк: шестерні застрягнуть.
> Чи крутитимуться шестерні?
< Ні.

Равлик повзе вгору по стіні заввишки дев'ять метрів. Щодня він піднімається на три метри, а щоночі сповзає вниз на два метри. Він почав уранці від самого низу; коли він доповзе до верху, то там і залишиться.
> Скільки днів знадобиться равликові, щоб доповзти до верху?
< Сім днів.
> На скільки метрів від низу буде равлик через п'ять днів і п'ять ночей?
< На п'ять метрів.
> Чи доповзе равлик до верху за шість днів?
< Ні.

Лампа світить зеленим одну хвилину, потім жовтим чотири хвилини, потім червоним чотири хвилини, а тоді все починається знову. Щойно вона засвітилася жовтим.
> Яким кольором світитиме лампа через дві хвилини?
< Жовтим.
> Чи світитиме лампа жовтим через п'ять хвилин?
< Ні.
> Через скільки хвилин лампа вперше засвітиться зеленим?
< Через вісім хвилин.
```

The grammar's `predict` section has a part for each kind: the `rule`
or `scene`, `push` and `turn` by the gender of the one who acts,
`mesh`, `ways` (right and left, clockwise and back), `first`, `then`,
`again` and `start` for the lamp and its `colors`, the questions and
their answers; `nouns` (meter, day, night, minute) in every form a
numeral counts them in, the case a slot takes written in it:
`{h:nom}`, `{t:obj}`. `nsm.audit` checks every template, slot and
form. `nsm.validate` reads the scene back from the text, each sentence
among every one the grammar can say, checks the text is what the
grammar says of that scene, that the gears are one machine and that no
question asks of the moment the lamp changes, and answers each
question again by running the scene. The cards for push, gear and
minute are explicated.

## Steps

`steps` (`nsm/core/steps.py`) takes a job and its steps: soup, a
birdhouse, a tree, breakfast, a letter, a shelf, a gift, pancakes. Each
step can need others done before it, and some steps take a tool: a
knife to cut, a shovel to dig, a pen to write. There are four kinds,
60 records of each per language:

- **Plan.** The rule that a step can start only when all it needs is
  done, the job's steps in a shuffled order (not necessarily the order
  to do them in), then what each step needs first. Then where one can
  start, or what can be done now when some steps are done already;
  what has to be done before a step, all of it, not only what the
  step needs at once; whether one step can come before another.
  Whether it can is yes as often as no. Answers list steps in the
  order the job does them, not the shuffled order.
- **Tools.** Someone wants a job done and has to do its steps; they
  have every tool the job takes and one or two others, from other
  kinds of work and none that could do a step too (scissors where a
  knife cuts). Then which tool a step takes, what one of their tools
  is for, and whether they will need a tool, yes as often as no.
- **Team.** Two share a job: what each has to do, in order, and how
  many minutes each step takes, within what it takes in life (boiling
  water five to ten minutes, a stamp a minute or two). Each does their
  steps one after another, both start at once, and a step waits until
  what it needs is done, whoever does it. Then in how many minutes all
  is done, whether one of them will have to wait (yes as often as no),
  who finishes their part first, or how long one would take alone.
- **Check.** Two were to do a job, each their part. The text tells
  what was done in the job's order (a sentence for each run of one
  person's steps, so no step comes before what it needs), that nothing
  else is, and then that a third checks the work at the end. What is
  done keeps the rule, and something is always left. Then
  what is left to do, whether one did all of their part (yes as often
  as no), and who was to do a step that is left.

The jobs go in turn; no two plans give the steps in the same order,
no one gets the same job twice, and no job is shared or checked twice
the same way. The test finds every order the steps can be done in, by
trying them all, and checks each answer against those orders: one step
has to come before another if it does in every order, and one can
start with a step if some order does. It runs a team's work again
minute by minute, and finds when all is done, who waits and when each
finishes. All 240 texts in each language are different.

A plan, the tools, a team, and a check at the end:

```text
Кожну справу можна починати лише тоді, коли зроблено все, що треба
зробити перед нею.
Щоб посадити дерево, треба поставити саджанець у яму, засипати яму
землею, викопати яму й полити саджанець (не обов'язково в такому
порядку).
Перш ніж поставити саджанець у яму, треба її викопати. Перш ніж
засипати яму землею, треба поставити саджанець у яму. Перш ніж полити
саджанець, треба поставити саджанець у яму.
> З чого можна почати?
< Викопати яму.
> Що треба зробити, перш ніж засипати яму землею?
< Викопати яму й поставити саджанець у яму.
> Чи можна спершу полити саджанець, а потім викопати яму?
< Ні.

Ликера Катеринюк хоче зварити суп. Для цього Ликері треба помити овочі,
налити воду в каструлю, порізати овочі, закип'ятити воду, покласти овочі
у воду й помішати суп.
У Ликери є ложка, драбина й ніж.
> Що знадобиться Ликері, щоб помішати суп?
< Ложка.
> Для чого Ликері ніж?
< Щоб порізати овочі.
> Чи знадобиться Ликері драбина?
< Ні.

Кожну справу можна починати лише тоді, коли зроблено все, що треба
зробити перед нею.
Каленик і Осипа хочуть разом повісити полицю й починають одночасно.
Кожен робить свої справи одну за одною, у тому порядку, в якому їх
названо.
Каленик має просвердлити дірки в стіні (4 хвилини) і поставити книжки на
полицю (3 хвилини). Осипа має відпиляти дошку (4 хвилини) і прикрутити
полицю до стіни (9 хвилин).
Перш ніж прикрутити полицю до стіни, треба відпиляти дошку й
просвердлити дірки в стіні. Перш ніж поставити книжки на полицю, треба
прикрутити полицю до стіни.
> Через скільки хвилин усе буде зроблено?
< Через 16 хвилин.
> Чи доведеться Осипі чекати?
< Ні.
> Хто першим закінчить свою частину роботи?
< Осипа.

Марсело й Карп Гай мали разом посадити дерево. Марсело мав поставити
саджанець у яму, засипати яму землею й полити саджанець. Карп мав
викопати яму.
Карп викопав яму. Марсело поставив саджанець у яму й полив саджанець.
Більше нічого не зроблено. Наприкінці Альбертина Білецька перевірила
роботу.
> Що ще треба зробити?
< Засипати яму землею.
> Чи зробив Марсело все, що мав зробити?
< Ні.
> Хто мав засипати яму землею?
< Марсело.
```

The grammar's `steps` section has the `rule`, `goal`, `needs`,
`wants`, `has`, the questions and their answers; each job's `goal`
and its steps, each step as a thing to do (`do`) and as done
(`done`, by the gender of the one who did it); the tools in the forms
the record uses them in (`tool_forms`: after `has`, as an answer, in
a question); `minutes` by case and by the number's plural category
(«1 хвилина», «22 хвилини», «Через 21 хвилину»); a template by the
gender of the one it names where the language says it so («Czy Ola
będzie musiała czekać?»). `nsm.audit` checks every template, slot and
form. `nsm.validate` reads the job back from the opening, the people,
their tools, who does which step, its minutes and what is done back
from the text, checks the text is what the grammar says of them, and
answers each question again from the job. The cards for tool, plan,
wait and check are explicated.

## Estimate

`estimate` (`nsm/core/estimate.py`) rounds numbers and works with the
round ones. Every estimate says the arithmetic it stands for («40 + 10
+ 150 = 200»), and the exact value is set against it. There are five
kinds, 60 records of each per language:

- **Round.** A number rounded to tens, hundreds or thousands; which of
  the two round numbers around it is nearer. Half of the records first
  say the rule: the nearest number that ends in one, two or three
  zeros, a number halfway rounded up. Those alone ask the least or the
  greatest whole number that rounds to a round one (345 and 354 for
  350), and in them a number to round is halfway one time in three.
- **Calc.** Three numbers added, two added, one taken from another or
  two multiplied, each rounded to tens or hundreds: the estimate worked
  out; whether someone's result can be right, yes as often as no (the
  exact value, or one ten times more or less: the estimate tells them
  apart); the exact value and how far the estimate is from it. The
  exact value is never the estimate, nor more than a third away.
- **Shop.** Someone picks three things in a shop. The record does not
  say what they are, so no price is too low or too high in any money:
  hryvnias, złoty, euros, dollars, the same numbers in each. About
  what they cost together; whether the money one has is enough (yes as
  often as no; the estimate and the exact cost agree, with a rounding
  unit of room at least) or about how much change one gets; the exact
  cost and how far the estimate is from it.
- **Time.** A trip to a grandmother in three parts: on foot, by bus or
  by train, on foot. About how long it takes, about when one who sets
  out at a given time gets there, how long it takes exactly and how far
  the estimate is from it.
- **Magnitude.** Which of four numbers, each ten times the one before,
  is nearest to a number, to a product (each factor rounded to its
  first digit: 600 · 50 = 30 000), or to how many seconds, minutes or
  hours an hour, a day, a week or a year has (24 · 60 · 60 = 86 400).
  The answer stands at each of the four places about as often.

Numbers are written in digits, grouped as the number records group
them («30 000», "30,000"); in English the choices are apart by
semicolons, since a comma groups the digits. Money and minutes take the
word the number's plural category asks («22 гривні», «21 хвилину»,
«22 złote»); a time of day is «9:20», with «об» before 11 in
Ukrainian. No number is halfway outside a record that says the rule.
The test rounds every number again with decimal half-up, finds the
nearest choice by trying each, counts the minutes of a day, and works
out every equation an answer says from the text. All 300 texts in each
language are different.

A rounding with the rule, an estimated sum, a shop, a trip and an
order of magnitude:

```text
Округлити число до десятків — це замінити його найближчим числом, яке
закінчується нулем; до сотень — двома нулями, до тисяч — трьома. Число,
що лежить рівно посередині, округлюють у більший бік: 45 до десятків —
це 50.
> Округли 9850 до сотень.
< 9900.
> Число 409 ближче до 400 чи до 410?
< До 410.
> Яке найменше ціле число при округленні до тисяч дає 48 000?
< 47 500.

> Округли кожне число до сотень і оціни 652 + 127.
< 700 + 100 = 800.
> Пан Доценко порахував, що 652 + 127 = 779. Чи може це бути правильно?
< Так: 700 + 100 = 800, і 779 близько до цього.
> Обчисли 652 + 127 точно. На скільки результат відрізняється від
оцінки?
< 779: на 21 менше за оцінку.

Едмунд Рабинович вибрав у магазині три речі. Вони коштують 46, 67 і 38 гривень.
> Округли ціни до десятків. Скільки приблизно коштують усі три речі разом?
< Приблизно 160 гривень: 50 + 70 + 40 = 160.
> Рабинович дає продавцеві 200 гривень. Скільки приблизно решти він отримає?
< Приблизно 40 гривень: 200 − 160 = 40.
> Скільки точно коштують усі три речі? На скільки це відрізняється від оцінки?
< 151 гривню: на 9 гривень менше за оцінку.

Дорога Степана до бабусі складається з трьох частин: 7 хвилин пішки, 43 хвилини потягом і 19 хвилин пішки.
> Округли кожну частину до десятків хвилин. Скільки приблизно триває вся дорога?
< Приблизно 70 хвилин: 10 + 40 + 20 = 70.
> Степан вирушає о 8:00. Приблизно о котрій він буде в бабусі?
< Приблизно о 9:10.
> Скільки точно триває дорога? На скільки це відрізняється від оцінки?
< 69 хвилин: на 1 хвилину менше за оцінку.

> Яке із цих чисел найближче до 57 700: 60, 600, 6000 чи 60 000?
< 60 000.
> Скільки приблизно буде 493 · 83: 400, 4000, 40 000 чи 400 000?
< 40 000: 500 · 80 = 40 000.
> Скільки приблизно годин у році: 9, 90, 900 чи 9000?
< 9000: 365 · 24 = 8760.
```

The grammar's `estimate` section has the `rule`, the `units` a
question names, `times` (the sign of a product: «·», "×"), `and` and
`or`, the questions and their answers; `ways` and `far` (more or less:
of a difference, of a result far off); `money` and `minutes` by case
and plural category; the `parts` of a trip; `at` a time of day, by the
hour where the language says one hour otherwise; `facts`, each a
question of how many units a span has; `apart` where a comma groups
digits; a template by the gender of the one it names where the
language says it so. `nsm.audit` checks every template, slot and form.
`nsm.validate` reads the numbers back from the opening and the
questions, with who picks or sets out and what a number is rounded to;
checks the text is what the grammar says of them, every equation an
answer says holds and rounds the record's own numbers (by the
remainder, apart from the generator), no number is halfway without the
rule, the money is not too close to the cost, the choices go up ten
times each; and answers each question again. The cards for round,
estimate, second, bus and train are explicated, and so are hundred and
thousand, which the records now say.

## People

`people` (`nsm/core/people.py`) says who a few adults are and asks
what follows from it. There are seven kinds, 180 records of each per
language:

- **Person.** Three people, each with their work and age, in one line
  («Леся — лікарка, їй 26 років»): a doctor, a teacher, a cook, a
  driver or a shopkeeper, 22 to 64 years old, no two closer than two
  years. Who of them is the oldest or the youngest (the answer at each
  place as often); who of two is older and by how many years (the
  older named first as often as second), or how old one was when
  another was born; how old one will be in so many years or was so
  many years ago; who of them does what a work does («лікує хворих»,
  «продає речі в магазині»), each work asked as often, or what one's
  work is («Лікаркою.»).
- **Speak.** Four people and the languages each speaks, one to three
  of Ukrainian, Polish, Spanish, English, German and French. Whether
  two can talk to each other, yes as often as no, and in which
  language; who can help two who have no language in common (the only
  one who speaks a language of each); who speaks a language.
- **Place.** Four people and three facts of where two of them live,
  each fact the smallest place the two share: one building, one street
  but different buildings, one town but different streets, one country
  but different towns, or different countries; the facts join all four,
  each kind said about as often. Whether two that no fact joins live
  in one building, on one street, in one town or in one country: yes,
  no, or «Невідомо.» where the facts leave both open, each about as
  often. Half of the records first say how places lie in each other
  («Кожен будинок стоїть на одній вулиці, кожна вулиця — в одному
  місті…») and that what the facts do not tell is unknown.
- **Group.** One person and three groups they are in: their town and
  two of a company, a choir and a team, each pair as often. For each,
  how many years they have been in it, how old it is and how many
  people it has («Хорові 17 років, у ньому 20 людей»). Where there are
  more people, of the two that are not the town (each group the answer
  as often); how many there are besides the person; what they started
  doing first (the town as often as not); how old a group was when
  they joined it, or whether they have been in it from the start (yes
  as often as no).
- **Boss.** Six people at one company, each but one managed directly
  by one of them (at most three by one, in chains of at most three),
  said one who manages at a time and in any order («Марта керує
  Миколою, Юрієм і Галиною»). Who manages someone directly, or whom
  someone does; who manages someone directly or through others, the
  nearest first, or who manages everyone; whether one manages another
  that way, yes as often as no and a yes always through someone
  between; whether one person manages two directly, yes as often as
  no. Half of the records first say that whoever manages a person
  manages through them those that person manages.
- **Couple.** A man and a woman, either named first, the ages they met
  at (19 to 38, never the same), and how many years after meeting they
  married and a son or a daughter was born («Через 3 роки після
  знайомства вони одружилися»). In half of the records the birth is
  told from the wedding («Через 2 роки після весілля»), and the record
  asks how many years passed from meeting to the birth; in the other
  half both are told from the meeting, the birth said first as often as
  second and the child born before the wedding as often as after, and
  it asks how many years passed between the two and which came first.
  Who is older and by how many years (the man as often as the woman);
  how old one was at the wedding or at the birth (a record told from
  the wedding asks it of both). What the facts say is never asked.
- **Character.** Three people of one axis, truth (honest, dishonest)
  or sharing (fair, greedy), in turn: two of one trait and one of the
  other. Each is told by a habit, one of two for each trait, and never
  by the word («Оксана завжди каже правду, навіть коли це їй шкодить»;
  «Коли люди щось ділять, Павло стежить, щоб кожен отримав
  однаково»). Two of one trait are told by different habits. Who of
  them is of a trait (each trait as often); who will do what the other
  trait does («Хто з них може тобі збрехати?»), so the two answers
  name all three; what one of them is like, of the two (the answer
  named first as often as second); and whether another is of a trait
  (yes as often as no). One axis a record: of a greedy one, the text
  would not tell whether they lie.

In the person records each kind of question is in half of the records,
and every mix of them is in some. The test finds the oldest by sorting
the ages, the languages two share by what each speaks, and the helper
by trying everyone else; whether two live in one place it finds by the
validator's rules and by trying every way four people can live, for
every three facts that join them; who manages someone through others
by going down from each. All 420 texts in each language are different.

A record of each kind: three people's works and ages, the languages
four people speak, where four people live, one person's groups, who
manages whom, a couple's years, and three people's character:

```text
Йоссі — водій, йому 34 роки. Мстислава — лікарка, їй 26 років. Олена
Видиборець — учителька, їй 47 років.
> Ким працює Мстислава?
< Лікаркою.
> Скільки років було Видиборець 12 років тому?
< 35 років.
> Хто з них наймолодший?
< Мстислава.
> Хто старший: Йоссі чи Мстислава? На скільки років?
< Йоссі, на 8 років.

Фатіма Штефанко говорить лише французькою. Таїса Церковнюк говорить
англійською й французькою. Пані Коренчук говорить українською й
англійською. Оскольд говорить іспанською й французькою.
> Хто з них може допомогти Штефанко поговорити з пані Коренчук?
< Таїса.
> Хто з них говорить французькою?
< Штефанко, Таїса й Оскольд.
> Чи можуть пані Коренчук і Оскольд поговорити між собою?
< Ні: у них немає спільної мови.

Кожен будинок стоїть на одній вулиці, кожна вулиця — в одному місті,
кожне місто — в одній країні. Відповідай лише на підставі сказаного:
якщо з нього відповідь не випливає, відповідь — «невідомо».
Теодозій і Володимир живуть в одному будинку. Володимир і Ісак Кугай
живуть у різних країнах. Володимир і Інна Осташко живуть у різних
країнах.
> Чи живуть Кугай і Теодозій в одній країні?
< Ні.
> Чи живуть Теодозій і Інна на одній вулиці?
< Ні.
> Чи живуть Інна й Кугай в одній країні?
< Невідомо.

Леля вже 19 років живе в місті. Місту 608 років, у ньому 28 000 людей.
Вона вже 13 років співає в хорі. Хорові 17 років, у ньому 20 людей. Вона
вже 12 років грає в команді. Команді 21 рік, у ній 25 людей.
> Чи грає Леля в команді від самого початку?
< Ні.
> Де більше людей: у хорі чи в команді?
< У команді.
> Скільки людей у хорі, крім Лелі?
< 19 людей.
> Що Леля почала робити раніше: співати в хорі чи грати в команді?
< Співати в хорі.

Хто керує людиною, той через неї керує й тими, ким керує вона.
Шестеро людей працюють на одній фірмі. Ілларіон Гуцало керує Арсенієм,
Анжелікою й Віленою Абраменко. Арсеній керує Ніколаєм Луговським.
Абраменко керує Танею Лонською.
> Ким безпосередньо керує Арсеній?
< Ніколаєм.
> Чи в Лонської й Анжеліки той самий безпосередній керівник?
< Ні.
> Чи керує Ніколай Ілларіоном (прямо чи через когось)?
< Ні.
> Хто керує Лонською — безпосередньо чи через інших?
< Абраменко і Ілларіон.

Аполлінарія й Вишата Шпитяк познайомилися, коли їй було 22 роки, а йому
— 30. Через 2 роки після знайомства вони одружилися. Через рік після
знайомства в них народився син.
> Хто старший: Аполлінарія чи Вишата? На скільки років?
< Вишата, на 8 років.
> Скільки років було Аполлінарії, коли в них народився син?
< 23 роки.
> Що було раніше: весілля чи народження сина?
< Народження сина.
> Скільки років минуло між весіллям і народженням сина?
< 1 рік.

Келлі часто бреше, навіть коли в цьому немає потреби. Венедикт Лушник
часто каже неправду, тому люди йому не вірять. Корнилій Дем'янюк ніколи
не бреше, і люди йому вірять.
> Чи чесний Лушник?
< Ні.
> Хто з них чесний?
< Дем'янюк.
> Яка Келлі: нечесна чи чесна?
< Нечесна.
> Хто з них може тобі збрехати?
< Келлі й Лушник.
```

The grammar's `people` section has the works by gender in the forms
the templates take (`works`: «лікарка», «лікаркою»), what each work
does (`doing`), the `languages`, `years` by the number's plural
category («22 роки», «25 років»; Polish «22 lata», «25 lat»), the
questions and their answers, and `by_gender`: the words that agree
with one person, with two or with the group («йому», «їй»; «miał»,
«miała»; «Котра з них найстарша?» where all are women). For places it
has `nested`, a sentence for each place two can share (`ties`) and
each place asked of (`places`); for groups, each group's sentences
(`groups`: how long one has been in it, how old and how big it is,
where it is and what one does in it), `persons` by plural category
(«57 людей», «22 osoby») and `years_since` where years after «od» take
the genitive (Polish «od 12 lat», «od 1 roku»). Polish and Spanish
name the person again by the verb alone («Śpiewa w chórze od 6 lat»),
Ukrainian and English by a pronoun. Who manages whom takes a name after
the verb in the form `managed` names («керує Миколою», «kieruje
Markiem», «dirige a Andrés», "manages Andrew"). A couple's sentences
are in `couple`: how they met, the first one's age with its word and
the second one's number alone («коли йому було 26 років, а їй — 24»),
the wedding and the birth told from the meeting or the wedding, the
child by gender in the forms the questions take («народження доньки»,
«narodziny córki», "their daughter"), and the answers to which came
first. A character is in `character`: each trait by gender
(«чесний», «чесна»), its two habits, what someone of it will do
(`acts`), and the questions who is of a trait, what one is like and
whether one is of a trait. `nsm.audit` checks
every template, slot and form, for every gender. `nsm.validate` reads
the people back
from the text, each sentence among all the grammar can say of the
people it names; checks the text is what the grammar says of them, the
ages are apart and the works different, the facts of where people live
join all four once each, the groups are a town and two others of
sizes and ages they can have, one person manages everyone and each
other is managed by one, a couple is a man and a woman of different
ages whose wedding and child come after they met, in different years,
and three people have both traits of one axis, no two told alike;
that no question asks how old one was
when someone older was born, or what a fact already says, and help is
asked only for two who cannot talk and whom one alone can help; and
answers each question again from what was read: whether two live in
one place by its own rules (facts that each share the place join them;
one that parts them, with the rest sharing more, keeps them apart;
otherwise it is unknown). Who manages whom it reads by the names each
sentence says, in any form. A trait it knows on its own axis only: what
one is like, or whether one is greedy, asked of someone told only to
lie, has no answer. The cards for young and age are
explicated, and so are building, street, company, choir and manage.

## Proper names

`propername` (`nsm/core/propername.py`) is about a person's name itself,
not about what the person does. There are four kinds, 128 records of
each in every language that has the kind:

- **Parts.** A name as a list writes it, first name first or surname
  first («Тащук Євген», "Luster, Hyman", «Pombo Aceituno, Tadeo»).
  Then which word is the first name, which the surname (in Spanish, the
  first and the second), whether it is a man or a woman, and how to
  write it in the other order.
- **Family.** A parent and a son and a daughter called by first names
  alone. Then each child's surname, in the form of the child's gender:
  Богачевський → Богачевська, Centkowski → Centkowska, Ткаченко and
  Tharpe stay as they are. In Spanish both parents are named, and a
  child has the father's first surname and the mother's first
  («Gardiazabal Albar»).
- **Case.** Someone helps another, who then does three of four things
  to them, said with pronouns: thanks them, talks with them for a long
  time, takes their phone number, invites them for tea. Then whom each
  was done to: the name in the case the verb takes. The helper is named
  in one of four ways, «Рудольф Ходаківський», «пан Левківський»,
  «пан Рудольф» or «Рудольф», so a title is declined too («Панові
  Семанюку», «з пані Черевко»). Only Polish and Ukrainian have this
  kind, as only they decline a name.
- **Address.** Someone has a neighbour and a friend, each named in
  full. Then how they greet each: the neighbour politely, by the title
  and the surname (Polish: the first name), the friend by the first
  name, both in the vocative: «Добрий день, пані Недопако!», «Привіт,
  Данку!», «Dzień dobry, panie Zbigniewie!», "Good morning, Ms.
  Feldman!".

```text
У списку записано: «Тащук Євген».
> Яке тут ім'я?
< Євген.
> Це чоловік чи жінка?
< Чоловік.
> Яке тут прізвище?
< Тащук.
> Як записати це, почавши з імені?
< Євген Тащук.

Отто Богачевський має доньку Альбертину й сина Курта.
> Яке прізвище в Альбертини?
< Богачевська.
> Яке прізвище в Курта?
< Богачевський.

Пан Семанюк допоміг Францішкові. Францішек подякував йому, узяв у нього номер телефону й запросив його на чай.
> Кого Францішек запросив на чай?
< Пана Семанюка.
> Кому подякував Францішек?
< Панові Семанюку.
> У кого Францішек узяв номер телефону?
< У пана Семанюка.

У Василя є сусідка Єпистима Недопако й друг Данко Бучак.
> Як Василь привітається з Данком?
< Привіт, Данку!
> Як Василь привітається з Єпистимою?
< Добрий день, пані Недопако!

Carlton has a neighbor, Shavonda Feldman, and a friend, Omar Orth.
> How does Carlton greet Shavonda?
< Good morning, Ms. Feldman!
> How does Carlton greet Omar?
< Hi, Omar!
```

The people are drawn from `first_names.yaml` and `surnames.yaml` on
their ring, as every record's people are ([People and their
names](languages.md#people-and-their-names)), with no marker in the
text: the record names them itself. A name is drawn only if a reader
can tell it: a first name of one gender, a family whose surnames are no
other family's, and no name whose form in a case the kind says is
another name's of that gender (Polish «Roberta» is Robert's and
Roberto's). A list never shows a pair that reads both ways, a first
name that is also a surname next to a surname that is also a first
name. The genders, the orders, the styles and the roles come in turn,
so each is as common as the others.

The grammar's `propername` section has the kinds: `parts` (`orders`,
`say`, `asks`, `genders`, `swap`), `family` (`parent`, `surname`,
`say`, `ask`), `case` (`styles`, `say`, `then`, the `frames` of what is
done, each said, asked and answered, and `by_gender`, the words that
agree with the helper) and `address` (`roles`, `styles`, `greet`,
`ask`). The titles and the rare names come from `naming`.
`nsm.audit` renders every kind and checks every slot. `nsm.validate`
reads each record back from its first line: the people it names, found
by the words of the lists of names in any of their forms, and each way
the kind can name them; a reading must fit the record's questions, and
every reading that does must give the record's answers. The card
surname is explicated.

## Figures

`figure` (`nsm/core/figure.py`) says a figure of speech in a sentence
or two, then asks four questions. First, what kind of figure is in the
text: the question does not quote it, and the answer names the kind,
quotes the words and gives the sign that tells the kind. Then what the
figure means in plain words, why the image fits, and a yes-no question
about what it means. The text says the figure; the answers say what is
meant. There are five kinds, 192 records per language:

- **As.** Something of someone's is as heavy or as hard as a stone, as
  cold as ice, as hot as fire, as white as snow or as black as night.
  Each of these six pairs of a property and an image is said of two to
  four things (a bag, bread, soup, a cat). The meaning is «very» and
  the property. The why is what the image is like («камінь дуже
  важкий», "night is very dark"). The yes-no asks the property or its
  opposite. 76 records.
- **Like.** Someone swam like a fish, sang like a bird or ran like the
  wind. The meaning is that they did it very well or very fast. The
  yes-no asks that, or badly, or slowly. 24 records.
- **Metaphor.** Someone looks around and sees a mountain of books,
  toys, apples, cups or candies on the table, or a sea of flowers in
  the field or of toys on the floor. The meaning is «very many». The
  why says that a mountain is very big and high, a sea very big and
  wide. The yes-no asks whether there were many or few. The metaphor
  is said in the case the question quotes it in. 28 records.
- **Person.** The kettle sang, the sun smiled, the house slept, the
  wind whispered, the flame danced: a thing does what people do. Each
  scene has its own plain meaning (the water in the kettle was boiling,
  and one could hear a long sound), its own why and its own yes-no (was
  the water hot, was it quiet in the house, did the flame move). 40
  records.
- **Exaggerate.** Someone comes late again, and another says «Я тобі
  тисячу разів казала!» or "I have waited for you a hundred years!".
  Or someone is asked if they are hungry and says «Я така голодна, що
  з'їла б слона!», "I'm so hungry I could eat a horse!" (each language
  its own animal). The meaning is «very many times», «a very long
  time» or that they were very hungry. The why says that the speaker
  wanted the other to know it. The yes-no asks whether it was many
  times or only once, a long time or not, very hungry or full. 24
  records.

The kind is asked first, as «Що в цьому тексті: порівняння, метафора,
уособлення чи перебільшення?», so the reader finds the figure in the
text: a question that quoted it («"Біг як вітер" — це…?») would carry
its own answer in the «як». The kind answer quotes the words and gives
the sign: «Порівняння: «біг як вітер». У ньому є слово «як».» A
comparison has the word «як», «jak»,
«como», "like" or "as … as" in it. A metaphor calls one thing by another's name;
«гора цукерок», "a sea of flowers" also say there were more than there
were, so the answer names the exaggeration too. A
personification lets a thing do what people do. An exaggeration says
more than there really was. These are the lines of the area
figurative's cards. The people are drawn from the first 50 names, and
the one spoken to is of the other gender, so «він» and «вона» tell them
apart. Each figure with each thing is drawn four times. A figure with
no thing (like, person, exaggerate) is drawn eight times. Half of the
draws ask the yes-no one way and half the other, so «так» is no better
a guess than «ні». All 192 texts in each language are different.

A comparison with «як», another, a metaphor, a personification and an
exaggeration:

```text
Кіт Жанетт Домницької був чорний як ніч.
> Що в цьому тексті: порівняння, метафора, уособлення чи перебільшення?
< Порівняння: «чорний як ніч». У ньому є слово «як».
> Що означає «чорний як ніч»?
< Дуже чорний.
> Чому кота Домницької порівнюють із ніччю?
< Бо вночі дуже темно.
> Чи був кіт Домницької чорний?
< Так.

Ланселот Лемак плавав як риба.
> Що в цьому тексті: порівняння, метафора, уособлення чи перебільшення?
< Порівняння: «плавав як риба». У ньому є слово «як».
> Що означає «плавав як риба»?
< Плавав дуже добре.
…

Зіновій подивився навколо. На столі була гора цукерок.
> Що в цьому тексті: порівняння, метафора, уособлення чи перебільшення?
< Метафора, а водночас і перебільшення: «гора цукерок». Цукерки названо горою.
> Що означає «гора цукерок»?
< Дуже багато цукерок.
> Чому цукерки названо горою?
< Бо гора дуже велика й висока, а цукерок було дуже багато.
> Чи було на столі мало цукерок?
< Ні.

Янош повернувся додому пізно вночі. Дім спав.
> Що в цьому тексті: порівняння, метафора, уособлення чи перебільшення?
< Уособлення: «дім спав». Дім робить те, що роблять люди.
> Що означає «дім спав»?
< Усі в домі спали, і було тихо.
…

Сулейман Салімонович знову прийшов пізно. Сенді сказала: «Я тобі тисячу
разів казала!»
> Що в цьому тексті: порівняння, метафора, уособлення чи перебільшення?
< Перебільшення: «тисячу разів». Сенді сказала більше, ніж було
насправді.
> Що означає «тисячу разів»?
< Дуже багато разів.
> Чому Сенді сказала «тисячу разів»?
< Бо хотіла, щоб Сулейман знав, що вона казала йому це дуже багато
разів.
> Чи казала Сенді це Сулейманові лише один раз?
< Ні.
```

The grammar's `figure` section has the frames `meaning_ask`,
`kind_ask`, `kind_answer` and `because`, and `gendered`, the words that agree with a
person (`{a:said}`) or a thing. It names the figures: `props` by the
thing's gender and `be`, how a property is said (Spanish «estaba» for
how hot, cold, hard or soft a thing is, «era» otherwise); `images` and their
`fits`; `doers` and `manners`; `heaps`, `places` and `amounts`; the
`scenes` and `sayings`, each with its own templates and the `answers`
its yes-no asks with (by the speaker's gender where they agree with
them: «сита», «ситий»). Each kind has `said`, `quote`, `meaning`, `why`,
`because`, `yesno` and `kind`, the kind's name and its sign apart at
the first «: ». `nsm.audit` renders every figure with
people of both genders and checks every slot. `nsm.validate` reads each
text back to the one figure and people that say it, finds the quote in
the text, checks the yes-no is one of its two forms, answers each
question again and keeps yes as often as no in each kind. The cards
for compare, comparison, metaphor, personification, image and
exaggerate are explicated (step 26a), and so is mountain.

## Games

`game` (`nsm/core/game.py`) shows a position of tic-tac-toe and asks
what follows from it. The board is drawn as the grid records draw
theirs: rows numbered from below, columns from the left, a dot for an
empty square. Every position is one a game reaches: X moves first, the
two take turns, and a game stops at three in a row or on a full board.
Of the 5,478 such boards, those with three marks or more are drawn:

- **In play**, 160 per language, half of them with a win at hand. It
  asks whose turn it is, and whether that player can win with the next
  move. Then, where there is exactly one such square, where to put the
  mark to win at once; with no win at hand, where to put it so that the
  other does not win next. Otherwise, how many moves were made.
- **Over**, 80 per language: all 16 draws and 64 games won. It asks who
  won (nobody, on a full board without a row) and how many moves were
  made.

Half of the records say the rules first: two take turns, X then O, and
whoever first puts three marks in a row, across, down or diagonally,
wins. A record that answers with a square says how a square is named:
like a point on the grid, column first, then row, so «(3; 1)» is the
bottom right corner:

```text
A square is named like a point on a grid: first its column, then its row. This is the board now:
3 X X .
2 . . O
1 . . O
  1 2 3
> Whose turn is it: X or O?
< X.
> Can X win with the next move?
< Yes.
> Where must X put a mark to win at once?
< (3, 3).
```

The grammar's `game` section gives the rules, the questions and the
answer for a draw; a square is written as the grid's `xy`. `nsm.audit`
checks every template and slot. `nsm.validate` reads the board back
from the drawing, checks that a game reaches it, and solves it again
for every answer.

The other game is the city chain (`nsm/core/chain.py`): two people
take turns naming a city that starts with the letter the one before
ends with, and no city may be named twice. The cities are the
language's own list (`game.chain.cities`, in its spelling), and a
letter is compared as the word records compare it: in Spanish a vowel
with an accent is the same vowel, so «Bogotá» is followed by an «A»;
Ukrainian passes over a final «ь», so «Тернопіль» is followed by an
«Л». A record names three to five cities:

- **Kept**, 80 per language. It asks whether the rules were kept, the
  letter the next city starts with, and which of three cities can come
  next: one starts with that letter; where the chain has a city that
  does too, it is offered as well, named already.
- **Broken**, 80 per language, once: 40 by a city from another letter,
  40 by a city named again. The chain goes on by the rules from there.
  It asks whether the rules were kept and which city broke them.

Here «Відень» and «Неаполь» end with «ь», so the next city starts with
the letter before it:

```text
Двоє грають у міста. Вони назвали такі міста, одне за одним: Відень, Неаполь, Луцьк.
> Чи всі міста назвали за правилами?
< Так.
> З якої літери має починатися наступне місто?
< К.
> Яке місто можна назвати наступним: Канів, Житомир чи Харків?
< Канів.
```

Half of the records say the rules first; in English and Spanish,
where the game is not known, every record says them (the grammar has
no `play` line). `nsm.audit` checks the
templates and that every city is named once and spelled with the
alphabet's letters. `nsm.validate` reads the cities back from the text,
each one the game knows, and solves the chain again for every answer;
a chain broken twice gives no answer to which city broke the rules.

The third game is a strategy (`nsm/core/pebbles.py`): two people of the
language's names take turns taking one, two or three pebbles from a
table, and whoever takes the last one wins. A search over every move
finds whether the one to move wins however the other plays, and with
which move; what it finds is the known rule, to leave the other a
multiple of four, though the rule is never said. A record tells the
pebbles at the start (5 to 40) and who starts, then the moves made:

- **Before the first move**, 40 per language, and **in play**, 140, after
  one to five moves. It asks how many pebbles are left and who moves
  (when moves were told), whether that one can win whatever the other
  does (yes for half of the records), and then how many to take to win,
  or, where no move wins, who wins if nobody makes a mistake.
- **Over**, 60 per language: a game of 5 to 12 pebbles told to its end,
  each player winning half. It asks who won.

Who wins follows from the rules alone, so a game before its first move
or over always says them. A game in play says them in half of the
records; without them it asks only how many pebbles are left and who
moves.

Here Matvii and Nazar have taken four pebbles between them, so 34 are
left; Nazar wins by taking 2, which leaves 32, a multiple of four:

```text
Мокієнко Андріс і Кай грають у камінці: по черзі беруть зі столу один,
два або три камінці. Виграє той, хто візьме останній камінець. На столі
лежить 38 камінців. Починає Кай. Кай бере 2 камінці. Андріс бере 1
камінець. Кай бере 1 камінець.
> Скільки камінців лишилося на столі?
< 34.
> Хто ходить тепер?
< Андріс.
> Чи може Андріс виграти, хай що робитиме Кай?
< Так.
> Скільки камінців має взяти Андріс, щоб виграти?
< 2.
```

Numbers are written as digits; the word for a pebble takes the form of
the number's plural category («2 камінці», «5 камінців»). The grammar's
`game.pebbles` gives the sentences and questions, `pile` and `takes`
one form per category, which `nsm.audit` checks for every number said.
`nsm.validate` reads the players, who starts, the pebbles and every
move back from the text, checks that each move takes one to three of
the pebbles there are, and searches again for every answer.

## Programs

`program` (`nsm/core/program.py`) writes a short Python program and
asks what it does. Python keywords stay English; the names and the
strings are the record's language, as Python allows («ціна»,
«precio_rebajado», «dni_robocze»). A program is a shape and a domain
from adult life:

- two values and an operation: a price times a quantity, a wage, a
  distance, what is left of a budget, a bill split evenly, eggs left
  over after filling boxes (`%`);
- a value changed step by step: savings, a warehouse's stock, a bank
  balance;
- a branch: a speeding fine, a pass mark, an age limit, enough funds
  for a payment, a hot day. Now and then the value is the limit itself,
  so the answer turns on "not greater";
- a loop that sums a list of payments, stages or shifts;
- a loop over a range: hours to minutes, days to hours, weeks to days;
- a list from the calendar read by its index: the workdays, a quarter's
  months, the seasons;
- a function called once or twice: the area or the perimeter of a
  rectangle, a price after a discount;
- the length of a word, and whether a number is even.

Every answer is what the program does. It is run with its lines and
calls traced, and the answer is:
- what it printed, how many lines, the last line;
- how many times the loop body ran, or how many times the function was
  called;
- at which index the list holds a word;
- why the branch was taken, by the values the condition compared.

A program that computes something from life is also asked what it
computes, answered from its domain. That is about 500 records per
language, the same programs in each:

```text
saldo = 170
precio = 180
if saldo < precio:
    print("saldo insuficiente")
else:
    print("pago aceptado")
> ¿Qué imprime el programa?
< saldo insuficiente
> ¿Por qué el programa imprime «saldo insuficiente»?
< Porque 170 es menor que 180.
```

The grammar's `program` section gives:
- the questions and the `because` frames;
- `names` for the variables and functions, each a valid Python name;
- `says` for the strings printed, and `tasks` for what a domain
  computes;
- `words` whose length is counted.

`nsm.validate` reads each program back from the text, runs it again
and checks every answer against the run.

## Words

`words` (`nsm/core/words.py`) asks about the language itself, from
its own data:
- the first and the last letter of each object's word, and how many
  letters it has;
- one and many: «Одна груша, а п'ять? — П'ять груш»;
- whether a word names a thing or an action, for the verbs that have
  an `inf` and the nouns of things one handles: a toy, clothes,
  furniture — not people, animals or food, which no one calls «річ»,
  and not «річ» itself, which would answer its own question;
- how many words a sentence of a story has;
- whether a sentence or a story's question is a question;
- the alphabet: the letter after or before a letter, whether a letter
  is a vowel or a consonant, how many letters the alphabet has;
- each object's word spelled letter by letter, and the word a spelling
  makes; how many vowels the word has; which of two words comes first
  in a dictionary;
- a name that says what a thing is for: what «цукорниця» is for («Для
  цукру»), and what a vessel for sugar is called («Цукорниця»)
- which of four expressions fits a short context (`fit`). Each entry in
  [the sets of four](../nsm/core/facts/word_choice.yaml) has its own
  clue under `words.clues`. The choices come from the language's
  headwords and the local forms of primitives and aliases. Each is the
  answer once. [Applications](#applications) also ask in the reverse
  direction. Both directions of a clue stay in the same split.

So the records differ in number from language to language, about
1,000 each:

```text
> Яка остання літера в слові «лялька»?
< А.

> Один олівець, а два?
< Два олівці.

> Слово «сховати» називає річ чи дію?
< Дію.

> Скільки слів у реченні «У Павлини Кривошапко був кіт»?
< П'ять.
```

A letter is what `str.isalpha` says it is: the apostrophe of «м'яч» is
none, so it has three. A word of a sentence is what stands between
spaces. The sentences are one scene of every scenario, drawn with seeds
of their own, the first plain sentence of three to ten words and the
first question without quotes inside.

```text
> Яка літера стоїть в абетці після «к»?
< Л.

> Назви по черзі літери слова «овоч».
< О-В-О-Ч.

> Яке слово пишеться так: П-О-Л-И-Ц-Я?
< Полиця.

> Which word comes first in alphabetical order: “box” or “pot”?
< Box.
```

The alphabet comes from the grammar's `words` section: `alphabet` in
order, `vowels`, and `neither`, the letters that are no vowel and no
consonant («ь») or both ("y"). Those are never asked whether they are
a vowel or a consonant, and a word with one has no vowel count. A spelling is capitals joined by hyphens,
«К-І-Т», the same in all four languages. A word with a sign the alphabet
lacks («м'яч») is neither spelled nor sorted. Two words go in a
dictionary's order, an accented letter sorted as the plain one `same`
names: Spanish «árbol» as «arbol». A count of letters agrees with the
word for a letter: «дві», «dwie», «una».

The names that say what a thing is for are each language's own list,
`named_for`, seven to nine of them: what the thing is, what it is for,
said as the answer says it, and the word its name is made from.
`nsm.audit` finds that word's first three letters in the name, accents
aside: «сільниця» from «сіль», «jabonera» from «jabón», "teapot" from
"tea". The first record answers with `for`, the second with the name:

```yaml
    for_what: "Для чого {word}?"
    called: "Як називається {what} {for}?"
    named_for:
      - {word: цукорниця, what: посудина, for: для цукру, base: цукор}
      - {word: un azucarero, name: azucarero, what: el recipiente, for: para el azúcar, base: azúcar}
```

In the datasets:

```text
> Як називається посудина для цукерок?
< Цукерниця.

> What is a flowerpot for?
< For flowers.

> ¿Para qué sirve una tetera?
< Para el té.

> Na co jest pieprzniczka?
< Na pieprz.
```

## Spelling

`spelling` (`nsm/core/spelling.py`) asks about a word as it is written,
not about what it means. A model reads a word as a token or two and
never sees its letters; these records tie the word to them:
- a word spelled letter by letter, and the word a spelling makes;
- its first and its last letter, the letter at a place, how many
  letters it has and how many times one letter comes in it;
- the word in capitals, in small letters, and with a capital first;
- letters of two alphabets that look alike, Ukrainian «а», «о», «р»,
  «с» and Latin "a", "o", "p", "c": which letter looks like which;
- in Spanish and Polish, whether a word is written in ASCII alone,
  which letters of it carry a mark, and the word without them.

The words are the language's own first names and surnames and the
words of its lexicon, written as they are written: no record shows a
name or a word with a letter of another alphabet in it. About 1,700
records in English and Ukrainian, 2,300 in Spanish and Polish:

```text
> Продиктуй по літерах прізвище «Федорчук».
< Ф-е-д-о-р-ч-у-к.

> Яке прізвище пишеться так: В-о-р-о-н-о-в-с-ь-к-а?
< Вороновська.

> Скільки літер «о» в прізвищі «Задорожний»?
< Дві.

> What is the sixth letter of the surname “Charpentier”?
< The sixth letter is “e”.

> Write the surname “adamo” with a capital letter.
< Adamo.
```

A spelling keeps each letter as it is written, «Ф-е-д-о-р-ч-у-к»: a
name's capital is part of how it is written (`words` spells a noun in
capitals, «К-І-Т»). Each operation asks a hundred to two hundred and
fifty names, the first by a hash of the operation and the name, so a
name more or less in a list changes a record or two. Every word of the
lexicon is asked too in capitals and in small letters, and without its
marks. The places go as far as the grammar's `ordinals`, fifteen. Every
other `count` asks a letter that comes twice or more, where the word
has one.

The look-alikes are the grammar's `twins`: each letter of the language's
own alphabet that looks like a letter of the other, «р» and "p", "B"
and «В». Polish has no "x" in its alphabet, so it leaves that pair out.
A record says which letter looks like which, a fact about two letters
alone, each pair asked both ways:

```text
> Яка латинська літера схожа на українську «В»?
< Латинська «B».

> Which Cyrillic letter looks like the Latin “p”?
< The Cyrillic “р”.
```

`ascii` and `marked` ask as many words of one answer as of the other,
so "no" is never the safe guess, and a language where every word has
the same answer asks neither: a Ukrainian word is never in ASCII, an
English one always is. A language whose letters carry marks says which
in `plain`, each marked letter and the letter without its mark: Spanish
«á» → «a», Polish «ł» → «l».

```text
> ¿Tiene el apellido «Menéndez» solo caracteres ASCII?
< No: la cuarta letra, la «é», no es ASCII.

> Czy nazwisko „Podkalicka” ma tylko znaki ASCII?
< Tak.

> ¿Qué letra del apellido «Alcázar» lleva tilde?
< La «á».

> Jak napisać nazwisko „Mrożek” bez polskich znaków?
< Mrozek.
```

A held-out name is asked about like any other, and its record goes to
`probe`.

## Symbolic

`symbolic` (`nsm/core/symbolic/`) asks about symbols as written, in
one short task per record: the 79 skills of the symbolic-foundations
catalogue, in four categories, levels L0 to L4, and fifteen of their
problems in words. *Sequences*: copy digits,
letters or bytes spaced, with commas, dashes or arrows, or packed into
one number; mirror, reverse, sort; count up, continue counting, the
next of a repeating group; the digit at a place, where a digit first
comes, how often it comes; insert, delete, replace or swap at a place,
insert after every target or between every pair; a walk on a ring, told
at once or a move a turn. *Calculations*: sums, differences, products,
quotients, remainders, powers and factorials with the result alone, and
the same worked out in steps — columns, long division, a product a digit
at a time, an expression one operation at a time, a progression's terms,
a Collatz walk — one fixed skeleton a kind (`58-24=50-20=30 ; 8-4=4 ;
58-24=34`), the numbers change. *Number structure*: bases two, eight and
sixteen both ways, a power of two, the primes up to a number, whether a
number is prime, the greatest common divisor, the bit length, a byte
shifted, the UTF-8 bytes of a character. *Brackets*: balanced or not,
how deep, the closing brackets an expression still needs, the one
flipped bracket, an expression worked out from its innermost brackets.
*Words*: counting, sums, differences, comparisons, products, divisions
with their remainders, digit sums, primes and progressions asked and
answered in words, or in words with the answer in digits, or in digits
with the answer in words; column addition and subtraction said step by
step. Each says the problems of a kind in digits, with the same
canonical key, so a skill meets the same problem in both notations.

```text
> Repeat exactly: The digits are 9 1 0 2.
< 9 1 0 2.

> Compute: Subtract step by step, tens then units: 27-15.
< 27-15=20-10=10 ; 7-5=2 ; 27-15=12.

> Write: value=21 in binary by repeated halving, showing each remainder.
< 21 r1 ; 10 r0 ; 5 r1 ; 2 r0 ; 1 r1 ; = 1 0 1 0 1.

> Повтори точно: Цифри такі: 9 1 0 2.
< 9 1 0 2.

> Порахуй: Відніми покроково, десятки, потім одиниці: 27-15.
< 27-15=20-10=10 ; 7-5=2 ; 27-15=12.

> Скільки буде сім помножити на сім?
< Сорок дев'ять.

> What is 5*9? Answer in words.
< Forty-five.
```

Each kind's wording is said two or three ways in every language
(`symbolic.clauses`, under a frame from `symbolic.asks`), and the
canonical data a question prints — a sequence, an expression,
`n=`/`ins=`/`target=`/`value=`/`char=`/`k=`/`pos=`/`moves=` — is the
same in all four. A record that shows its steps asks for them, and one
answered with the result alone where another kind writes steps asks for
the result alone. `nsm.validate` reads every question back and works the
answer out again, a number said in words in the language's own words.
Every kind with its level and an example, the step formats, the
numbers in words, the two skills left out, streaming fresh records for training,
format token costs, the trainability screen and the benchmarks are in
[Symbolic](symbolic.md).

## Applications

`application` (`nsm/core/application.py`) asks which of two to four
passages fits a concept. The first 57 concepts come from the words missing from
the English 0.6.0 training split in the category-balanced top 200 from
the book corpus. The first 15 and the remaining 42 are listed in
[`test_application.py`](../nsm/test_application.py). The layers follow
dependencies, independently of frequency rank. See
[book vocabulary](book-vocabulary.md) for all 200 targets and the coverage audit.

```text
A. Ми зняли з полиці дві книжки, а три залишили там.
B. Учора в кімнаті було чотири стільці, а сьогодні шість.
> Де кількість речей збільшилася?
< B.
```

Each family in [the facts](../nsm/core/facts/application.yaml) groups
roles with distinct questions. For each role the language supplies one
question and two situations in `grammar.yaml`. Crossing the situations
of each pair of roles gives four records. Each role is the answer once
in each position. The same two situations never reappear together,
even in reverse order. The layer covers the two roles and the family's
background concepts. As in other records, the definitions of that layer
come first. The usage audit credits the concept named by the question
and explicit mentions in the situations. Each question has its own
sample, as each operation does for the clock.

The other questions ask for the passage that best illustrates a
headword. The sources are `words.clues` (inverse word choice),
`words.practice` (extra practice for twelve terms) and `words.unseen`
(validation). The validator reads the options and the question from
the text alone. It checks the letter or the full passage as requested.
The fit of each authored example to its role requires editorial review
in each language.

```text
A. We timed the same pendulum twice, changing only the length of the string.
B. Plate tectonics explains why continents drift and mountains rise.
> Which passage best illustrates “an experiment”? Copy the chosen passage.
< We timed the same pendulum twice, changing only the length of the string.
```

## Vocabulary

`vocabulary` (`nsm/core/vocabulary.py`) says a fact of a [book
sense](book-vocabulary.md#the-book-senses) in a plain sentence and asks
about it. A sense that the network defines by its genus and relations,
not in lines of NSM, gives one record for its genus and one for each
relation. The question takes the word in another form: the plural, a case,
a preposition.

```text
A jaw is a part of a head.
> What is a jaw a part of?
< A head.

Copper is a red metal.
> Is copper a gas or a metal?
< A metal.
```

The other option a genus question offers is another kind at the
genus's own level ([siblings.yaml](../nsm/lexicon/siblings.yaml)): a
whale is an animal or a plant, a ship a boat or a carriage. It is
neither the sense's own genus nor one above or below it, so the
statement alone tells the answer. An adjective that says a very great
degree or the opposite of another is asked for by it. A language's own
word that means what a word it defines means is said to mean it, from
`same.yaml` of the language:

```text
“Upon” means the same as “on.”
> What does “upon” mean?
< The same as “on.”
```

The validator renders every fact of the network, and checks each
statement against them. It must say exactly one fact, the answer must
be the one that fact gives, and a genus question must offer the answer
and an option the sense does not have. A synonym must mean a word of
the language's NSM or of one of its cards.

## Access

`access` asks short questions about the concepts and facts available in each
language. A count can lead to a comparison, a multiplication, a reverse
question or a truth check. A definition can lead to recognition or
restoring a missing form in context. Lists accept different correct sets.
The release selects up to 4,096 prompts per language across all splits.
The full inventory can be generated separately with `--full`.
The [source inventory and coverage audit](access.md) track each operation
through generation, deduplication, release splitting and sampling.

## Transfer

`transfer` (`nsm/core/transfer.py`) teaches what holds in one situation
and not in another, and what carries over from one thing to another. It
has four kinds, each with its own families, in every language.

`context`: the same words or the same question in two situations, two
answers, and why. A note says «завтра» or «позавчора». The day it names
is found from the day the note was written, then from another day, and
the record asks why the answers differ. Or two cities lie in the two
halves of the Earth, which the text says, and the same month has two
seasons:

```text
Мапуту — у південній половині Землі, а Прага — у північній. У двох половинах Землі пори року навпаки: коли в одній літо, в іншій зима, а коли в одній осінь, в іншій весна.
> Яка пора року буває в Мапуту в липні?
< Зима.
> А в Празі?
< Літо.
> Чому в тому самому місяці там різні пори року?
< Бо Прага лежить у північній половині Землі, а Мапуту — у південній.
```

A month's season in the north is the calendar records' season, and the
south's is two seasons on. Only cities beyond 25° of latitude are
told, where the year has the four seasons.

`analogy`: two pairs of one relation of the world: a country and its
capital or the other way round, a thing and the kind it is, a thing and
what it is made of, a part and its whole, an animal and where it lives.
Besides capitals and the objects of the world, the pairs come from the
book senses (`nsm/lexicon/senses.yaml`: `is`, `from`, `of`, `lives`),
wherever every language has the word. The record asks for the missing term, bare or
among three options, and then for what links the pairs. The options are
the right term, the first pair's own term (the answer a copy of the
pattern gives) and another term of the same sort. For a capital that
other term is a capital of the same continent:

```text
Округ : країна = кора : ?
> Яке слово пропущено: країна, дерево чи гора?
< Дерево.
> Що пов'язує слова в кожній парі?
< Перше — частина другого.
```

No option stands above the right one: a minnow is a fish and so an
animal, a chisel is of steel and so of metal (`kinds_above` in
`nsm/core/facts/transfer.yaml`, and the senses' genus and material).
Where the first pair's own term fits the third too, the term is asked
among options only.

`transfer`: what is known of one thing carries over to another only
through what decides it. The text says what decides, tells it of one
thing, and names three more. One shares what decides. One shares only a
colour or a size. One shares the colour or the size but is of another
material, and does what that material does:

```text
Плаває річ чи тоне, залежить від того, із чого вона зроблена. Олівець маленький і зроблений із дерева. Він плаває. Кілочок теж зроблений із дерева. Болт маленький і зроблений із металу. Важіль теж маленький.
> Чи тоне болт?
< Так: болт із металу, а метал тоне.
> Чи тоне важіль?
< З цього не скажеш: розмір не вирішує, плаває річ чи тоне.
> Чи плаває кілочок?
< Так: кілочок теж із дерева, як і олівець.
```

The thing told of is of its own material in the science records' world
or in the book senses. The one that shares only a colour or a size is
one whose material the world leaves open (`may_be` in
`nsm/core/facts/transfer.yaml`), and only where those materials answer
the question both ways: a pole may be of wood or metal, so whether it
floats is not known, but a box of wood or metal breaks of neither. So
«can't tell» holds in the world too. Whether a thing floats or sinks is
asked only of a solid thing: a hollow cup floats by its shape, whatever
it is made of, and is asked only whether it breaks. A living
family says what being alive decides, and asks of a living thing and of
one that is not alive, the animals and plants of the book senses among
them. Over the kind yes and no come about equally often, «can't tell»
in nearly a third of the answers.

`general`: what a few cases say of the next one and of all. In a
sample, someone takes some things out of a basket. All are of one
colour, or one is of another colour. Are all in it so? Yes, if all were
seen. No, if one is not. We can't be sure, if the rest are unseen. A
thing is taken from what holds such things (`holds`): apples from a
basket, pencils from a box. And
what is the next one probably? In a rule, all or most of them are so,
and one is taken from this basket (the colour, or «probably» for most)
or from another one (not known). Each answer comes up in a third of the
records.

The language's `transfer.yaml` says the notes, the halves, the
analogies and the names of the relations, what decides what a thing
does, the containers and the answers. Things, materials, days, months,
seasons, cities and countries are the words the other records use.
`nsm.validate` finds each opening among every one the language can say
and checks that it tells what the world holds. Then it answers each
question again: the day moved by the note's word, the season by the
half the text gives, the one option the world pairs with the third
term, what the shared feature decides, and what the things seen say.

## Structured

`structured` (`nsm/core/structured/`) teaches data written in twelve
formats: a Markdown table, bullets, a numbered list and headings, CSV,
TSV, JSON, YAML, `key: value` lines, aligned plain text, an HTML table
and an HTML list ([the proposal](proposals/formats.md)). A record draws
a small world, rows of facts the corpus already says (names, cities,
things, colours, days, prices), writes it in a format and one of its
styles, and asks of it. Every answer is computed from the rows, and
`nsm.validate` parses the text with readers of its own
(`nsm/structured_read.py`) and answers again.

The schemas, their columns and the formats are data in
`nsm/core/structured/schemas.yaml`; each language's words are its
`structured.yaml`. JSON and YAML keys are always the English
identifiers (`name`, `age`), half of CSV and TSV too, and the human
formats name the columns in the record's language. A yes-no is `true`
or `false` in JSON, YAML, CSV and TSV and «так» or «ні» elsewhere.

The `read` family asks two to four questions of one table: a cell, a
count, the rows that meet a condition, a sum, the most or the least, a
yes-no about a cell. A question is one people ask of that column
(«Скільки стільців у кімнаті «передпокій»?», «Хто наймолодший?») or one
that names the column as the data does («Де в стовпці «chairs»
найбільше значення?»). The data may come after a lead or without one, bare or in a
fence, and the first question before it or after:

```text
Ось дані:
room,chairs
спальня,8
ванна,4
кухня,5
передпокій,2
дитяча,0
> Скільки стільців у кімнаті «передпокій»?
< 2.
> Скільки тут записів?
< П'ять.
> Де в стовпці «chairs» найбільше значення?
< Спальня: 8.
```

```text
Here is the data:
room,chairs
bedroom,8
bathroom,4
kitchen,5
hall,2
nursery,0
> How many chairs are there in the hall?
< 2.
> How many records are there?
< Five.
> Where is the highest value in the “chairs” column?
< Bedroom: 8.
```

A sum shows its steps:

```text
| Кличка | Тварина | Вік |
|:---|:---|---:|
| Жучок | кіт | 12 |
| Рябко | кіт | 1 |
| Димок | пес | 3 |
| Вусик | кіт | 15 |
> Яка тварина найстарша?
< Вусик, 15.
> Що за тварина Димок?
< Пес.
> Правда, що в рядку «Димок» у стовпці «Вік» стоїть «3»?
< Так.
> Яка сума чисел у стовпці «Вік»?
< 31: 12 + 1 + 3 + 15 = 31.
```

```text
Here is the data:
## Sunrise
- Members: 19
## Clear Spring
- Members: 25
## Blue River
- Members: 34
> How many members do all the choirs have together?
< 78: 19 + 25 + 34 = 78.
> How many members does the Sunrise choir have?
< 19.
```

One read record in thirteen tells its rows as text instead (§2.3 of the
proposal): people, in the sentences the `people` records say a work and
an age with, and where they live. It asks only what people ask of them,
never of a column the text has not:

```text
Азар живе в Празі. Лаврентій живе в Токіо. Святополк живе в Празі. Натан живе в Празі.
> Чи живе Натан у Токіо?
< Ні.
> У якому місті живе Лаврентій?
< У Токіо.
> Скільки людей живе в Токіо?
< Одна людина: Лаврентій.
```

A yes-no is yes about half the time, a filter's rows are not the first
row more often than chance, and no column's looked-up cell is one value
in most records (`nsm.test_structured`). One record in ten shows what
probe holds out: the schemas `plants` and `trips`, seven to nine rows
and six columns, a task in a format train never shows it in (a sum in
an HTML table, a filter in YAML, a count under headings), or the
held-out names; train shows none of these.

The `transform` family changes a table and answers with the changed
table in the same format, as a fenced block: rows sorted by a column (a
word by the language's alphabet, `words.alphabet`), the keys of JSON
and YAML sorted, a Markdown table or aligned text padded so its columns
line up, a column added (a price times a count, or a value the
sentences before the data give), one or two columns removed, a column
renamed, some columns kept in a given order, the rows a value or a
number finds kept. A request may chain two of them:

````text
```csv
Гравець;Ігри;Бали;Перемога
Макар;3;15;false
Радослава;8;16;true
Ольга;9;12;true
```
> Залиш тільки стовпці «Гравець», «Бали» і «Ігри». Перейменуй стовпець «Бали» на «Очки».
< ```csv
Гравець;Очки;Ігри
Макар;15;3
Радослава;16;8
Ольга;12;9
```
````

````text
Shelf  Books  Empty
1      18     no
2      1      no
3      5      no
4      8      no
5      14     no
> Align the columns with spaces, numbers to the right.
< ```text
Shelf  Books  Empty
    1     18  no
    2      1  no
    3      5  no
    4      8  no
    5     14  no
```
````

The validator (`nsm.structured_change`) reads the input and the answer,
finds the request among every one the language makes of that table, one
or two in a row, applies it with code of its own and compares names and
rows in order. Where the format has a renderer there (a Markdown table,
aligned text, JSON, CSV, TSV), the answer must also be written exactly
in the input's style, or in the aligned style it was asked for.

The `convert` family writes the same rows in another format, any of the
twelve into any other that holds the table's shape (a list value fits
JSON, YAML, headings and `key: value` lines, not a table). A conversion
keeps every name as it is, so its columns are the English identifiers in
every format, tables included (D5 of the proposal). The target takes its
default style unless the request names another; a list whose lines name
no column comes with a request that names them:

````text
Ось дані:
```json
{"name": "Пушок", "animal": "папуга", "age": 2, "owner": "Леван"}
```
> Перепиши ці дані як YAML.
< ```yaml
name: Пушок
animal: папуга
age: 2
owner: Леван
```
````

````text
> Rewrite this as a table in Markdown; the field names: “name,” “animal” and “age.”
Pets:
```
* Smoky, parrot, 8
```
< ```markdown
| name | animal | age |
|---|---|---|
| Smoky | parrot | 8 |
```
````

The twelve held pairs of §7 (each format once as a source and once as a
target) come only in probe, at train sizes. Text is a source too, the
people of the read records told in sentences, and its request names the
columns:

````text
> Rewrite this as a table in Markdown; the field names: “name,” “age” and “work.”
Talia is a cook and is 52 years old. Chante is a cook and is 69 years old. Dewayne is a cook and is 37 years old. Modesto is a cook and is 59 years old.
< ```
| name | age | work |
|---|---|---|
| Talia | 52 | cook |
| Chante | 69 | cook |
| Dewayne | 37 | cook |
| Modesto | 59 | cook |
```
````

The `repair` family gives valid data or data broken by exactly one
mistake, half and half: a missing comma, a closing quote or bracket, a
trailing comma or single quotes in JSON; an indent of three spaces in
YAML or a nested list; no space after a colon in YAML or `key: value`
lines; a row without a value in CSV, TSV and tables, which a sentence
before the data gives; a value with a comma («українська, польська», the
languages someone speaks) not in quotes, or a quote opened and never
closed, in CSV; a missing row of dashes in a Markdown table; an
unclosed tag in HTML. It asks whether the data is valid, what is wrong,
or what a parser's message means, and then for the fix as a block. A
question whether it is valid is answered yes or no; a request to check
it, with a statement («Перевір цей JSON.» → «Тут є помилка: …», "Check
these records." → "Everything is right."). The
answer says where the mistake is in one of fourteen ways, each where it
fits: the text before it or around it, a line, a line and column as a
parser gives them, the record, its place, the field and its record, the line quoted or
marked with a caret, what should be there, a diff, an edge, none where
only one place can be meant, the parser's own message explained:

````text
```json
{"player": "Харитина", "games": 4, "won": false
```
> Python пише `JSONDecodeError: Expecting ',' delimiter: line 1 column 48 (char 47)`. Що не так?
< `Expecting ',' delimiter: line 1 column 48 (char 47)` означає, що у рядку 1 бракує закривної дужки.
> Напиши це правильно.
< ```json
{"player": "Харитина", "games": 4, "won": false}
```
````

````text
In the file flat.yaml:
room: study
 chairs: 2
window: true
> Is everything right here?
< No.
> Where is the mistake?
< ```
 chairs: 2
 ^ the indent has one space too many
```
> Fix the mistake.
< ```yaml
room: study
chairs: 2
window: true
```
````

The validator (`nsm.structured_repair`) finds the mistake from the two
texts alone: the broken data must not read, the fix must, and they
differ in one place. What the answer says must be what the validator
finds there.

## Definitions

`meaning` (`nsm/core/meaning.py`) says what a word means in the
language's own NSM. There are 641 concept cards with an explication
from level 0.5 to level 7, and 88 deeper explications (see [Concepts,
levels and areas](concepts.md)).
Each card is asked with its word quoted in each of the language's three
frames of `define`, and the definition answers; the definition said,
its word answers, once:

```text
> Поясни значення слова «лід».
< Щось тверде одного виду. Раніше це була вода, воно таке, бо було дуже холодно. Коли тепло, через якийсь час це вода, як раніше.

> Ludzie mówią takie słowa wielu ludziom. Ludzie muszą robić niektóre rzeczy, ludziom nie wolno robić niektórych innych rzeczy. Dużo ludzi zna te słowa. Dlatego dużo ludzi robi to, co mówią te słowa. Jakie słowo ma takie znaczenie?
< Zasada.
```

(*"Explain the meaning of the word 'ice'. — Something hard of one kind.
It was water before; it is like this because it was very cold. When it
is warm, after some time it is water, as before."* — *"... Which word
means this? — Rule."*)

A card that names a thing or a person (281 of them) is asked as a chat
asks it too, «Що таке хліб?», «Хто такий лікар?», "What is a door?",
with the language's own phrase for it in `definitions.yaml` (`what`,
`who`): the article English and Spanish need, "a door", «el pan»; and
its `form` where the wording agrees with it, «Хто така мати?», «Co to
są drzwi?». So a card is asked four or five times:

```text
> Розкажи, що таке хліб.
< Їжа одного виду. Люди її виготовляють. Люди їдять її з іншою їжею, багато разів.

> Розкажи, хто така мати.
< Жінка. До того, як хтось жив, ця людина якийсь час була всередині тіла цієї жінки. Після цього ця жінка довго хоче робити добрі речі для цієї людини.

> What's the sun?
< Something in the sky. When it is above a place, people in this place can see things because of it. It is very far.

> Who do we call a doctor?
< Someone. This someone knows much about people's bodies. When someone is sick, this someone can do things to this someone's body. Because of this, after some time, this body can feel good.
```

A word the stories say for the card besides its own (`also`: "Mom" for
"mother", «лікарка» for «лікар»; "relief" for "relieved", "an
exaggeration" for "to exaggerate", "obtuse" for "obtuse angle") is
asked a third way, and answered with the card's word and its
definition, so the word a story uses is the word a definition explains:

```text
> What is the meaning of “Mom”?
< Mother. A woman. Before someone lived, this someone was inside the body of this woman for some time. After this, this woman wants to do good things for this someone for a long time.
```

A definition names only cards of lower levels
(«вода», «холодно» for ice at level 2), so the record carries the card's
level as its layer, and a corpus read in layer order meets every word
before a definition uses it. English says the card's own lines; a
language says them in `langs/<code>/definitions.yaml` (see
[Languages](languages.md#definitions)). Each language has three frames
for each way of asking; a card is asked in every frame of `define`, and
in one of the others by a hash of its id, so a card is asked the same
way in every release. A speech line of a card («this
someone did something bad to me») is quoted, and the period stays
inside the closing quote in English and outside it in the other
languages.

A card with [deeper explications](concepts.md#deeper-explications) is
asked once more for each, at the deeper one's level: the question names
the words it adds, and the reverse record asks for the card's word.

```text
> What does “surprised” mean? Explain it using “suddenly” and “to expect”.
< Something happened suddenly. Before, someone expected something else. Because of this, this someone feels something for a short time.

> Що означає «здивований»? Поясни, вживши «раптом» і «очікувати».
< Щось сталося раптом. Раніше хтось очікував чогось іншого. Через це ця людина недовго щось відчуває.
```

The card's own record still says it in primes alone: "Before, someone
thought that something was like this. Now this someone knows that it is
not like this…"

In Ukrainian the dictionary records also define 12 of these words
(«боятися», «їсти», «друг»), from the lexicon and with an example; the
two answers say one meaning in two phrasings.

`nsm.audit` checks every language's definitions against the cards.
`nsm.validate` reads each record back: the card from the quoted word,
or from the definition before a frame; a definition says only the
language's NSM and the card's own molecules; and every card is asked
once each way (see [Verification](verification.md)).

## Talks

`talk` (`nsm/core/talk.py`) takes a scene that ends in a feeling and
does not tell it. A friend who was not there meets the one who felt;
they greet each other, the friend asks how they are and what happened,
and the cause comes in the teller's own words, in the first person,
which English contracts as people speak (`talk.spoken`): "I didn't get
the job". The friend is glad, or sorry and offers to help where the trouble allows.
An angry teller says with whom: «Я сердита на Олю!» — «Що сталося?» —
«Оля не дала мені морквини». The cause is one the teller can say:
a gift or a refusal, a search, a thing out of reach, a meal, a day
spent waiting in vain («Я марно чекав Тараса весь день»), a seed that
sprouted (`TOLD`). A cause that says nothing of the teller comes with
the step before it (`AFTER`): «Я посадила насінину в землю. Тож із
насінини виросла біла квітка», not the flower alone. Two
scenarios in three end in a gift or a refusal, so such a scene is kept
40% of the time, and the one scene out of reach half the time (`KEPT`):
«(не) дав мені» is 57% of the scene talks instead of 70%. Half the talks about a feeling bring a
grown-up's news instead, which no scene tells (`NEWS`): a driving test
passed or failed, a job got or not — «Я склала іспит з водіння», «Мене
не взяли на роботу». Each comes both ways, so a yes-no asks one or the
other. After good news the friend asks «А що сталося?», "Oh? What
happened?", not «Чому?». A release draws 4,000 talks per
language, in eight seeds of their own, and keeps each text once. The
questions ask it back in the third person:

```text
Реувен Марченко пішов до Любослава.
— Привіт, Реувене! — сказав Любослав.
— Привіт, Любославе! — сказав Реувен. — Як справи?
— Не дуже, — відповів Любослав.
— Що сталося?
— Я марно чекав Ратимира Феліпенка весь день.
— Мені шкода.
— Дякую! — сказав Любослав.
> Хто привітався першим?
< Любослав.
> Як почувається Любослав зараз?
< Погано.
> Чому Любослав почувається погано?
< Бо Любослав марно чекав Ратимира весь день.
```

(*"Reuven Marchenko went to Liuboslav. 'Hi, Reuven!' said Liuboslav.
'Hi, Liuboslav!' said Reuven. 'How are you?' 'Not so good,' Liuboslav
answered. 'What happened?' 'I waited all day for Ratymyr Felipenko in
vain.' 'I’m sorry.' 'Thank you!' said Liuboslav. — Who said hello first?
— Liuboslav. — How does Liuboslav feel now? — Bad. — Why does Liuboslav
feel bad? — Because Liuboslav waited all day for Ratymyr in vain."*)

A talk about a scene's feeling, half of those with a one-step
cause (`CAUSE`), is told instead as a short text of its own (`cause`):
the cause and the feeling in one sentence, joined by «бо» or «тому»
(«because», «so»), whichever order the language joins; where neither
joins, the cause comes first and «Тому…» starts the second. Then how
one feels, in the word the text said it with, why — bare half of the
time — and a yes-no of the cause. No one meets, so no one is greeted:

```text
Хосе Лазурко розчарувався, бо Арні не дав йому води.
> Підкажи, як почувається Хосе.
< Розчарований.
> А чому?
< Бо Арні не дав Хосе води.
> Чи можна сказати, що Арні не дав Хосе води?
< Так.

Erwin Cooksey ate some bread, so he felt happy.
> Tell me how Erwin feels.
< Happy.
> And why?
< Because Erwin ate some bread.
```

In half of the talks the "why" right after "how does she feel" is asked
as a short follow-up such as «Чому?», «А чому?», "Why?", "And why?",
«¿Por qué?» or «Dlaczego?». The answer stays the same.

```text
> How does Giselle feel?
< Happy.
> And why?
< Because Madelaine gave a book to Giselle.
```

The same talk comes in one of six layouts, drawn per record: a script
(`Данило: Що сталося?`), a play with the inner state as a stage
direction (`Оля (сумно): Не дуже.`), prose with dashes as above (quotes
in English), quotations after «сказала:», reported speech («Леся
відповіла, що не дуже. Він запитав, що сталося, і Леся пояснила, що
довго шукала грушу, але не знайшла її»; English and Spanish put it in
the pluperfect), and a chat log with times (`[16:16] Оля: Я
довго шукала чашку, але не знайшла її.`) in the part of the day the
scene ended in. Each language says
how in the `talk` part of its `grammar.yaml`; the code is shared.
Words after a question answer it («відповіла»), a cause asked for is
explained («пояснила»), and where the two differ in gender, the line
after one that names who speaks says «він» or «вона» instead: a
dialogue that names both every time reads as a list.

Two more kinds of talk take the same scenes, and a fourth needs none
(`KINDS`: a feeling two fifths of the time, an apology, a request and
a group a fifth each). In an **apology**
the one who did the wrong a scene ends in comes and says sorry, the
wrong in the first person and the other in the second; the other
forgives, or not:

```text
Тіна: Привіт, Йоно!
Йона Сторчак: Привіт!
Тіна: Вибач мені, будь ласка. Я не дала тобі огірка, який ти так хотів з'їсти.
Йона: Ні. Я тебе не прощаю.
Тіна: Мені дуже шкода.
> Хто привітався першим?
< Тіна.
> Хто ж попросив вибачення в Йони?
< Тіна.
> Чому Тіна попросила вибачення в Йони?
< Бо Тіна не дала Йоні огірка.
> Підкажи, чи правда, що Йона пробачив Тіні.
< Ні.
```

In a **request** one asks, with «будь ласка», for what the other has
(a scene's `ask_for`), and gets it — «Добре. Ось вона» — or hears «Ні.
Я не хочу», which is where DON'T WANT comes into the texts:

```text
Барбара пішла до Порфирія.
— Привіт, Порфирію! — сказала Барбара. — Можна мені грушу, будь ласка?
— Привіт! — відповів Порфирій. — Ні, не хочу.
— Шкода.
> Хто привітався першим?
< Барбара.
> Підкажи, хто попросив у Порфирія грушу.
< Барбара.
> Порфирій не дав Барбарі груші. Чому?
< Бо Порфирій не хотів.
> Чи дав Порфирій Барбарі грушу?
< Ні.
```

In a **group** talk (`nsm/core/group.py`) three or four children come
out to play and choose a game: ball, dolls or hide-and-seek. One
proposes, half the time after another asked «У що будемо грати?», and
each line moves the group. All agree; or one does not
want that game and offers another, then gives in when all the others
want the first — or goes home; or someone proposes both, one after the
other; or the group sees a child standing alone and calls them in:

```text
Йоланта Заборовська, Стів і Порфир вийшли погратися.
— А давайте грати в м'яч! — сказала Йоланта.
— Добре! — сказав Порфир.
— Я не хочу грати в м'яч, — сказав Стів. — Краще граймо в хованки!
— Але ми хочемо грати в м'яч, — сказав Порфир.
— Добре, я теж буду грати в м'яч, — сказав Стів.
> Хто ж запропонував грати в м'яч?
< Йоланта.
> Цікаво, хто не хотів грати в м'яч?
< Стів.
> Стів передумав. Чому?
< Бо всі інші хотіли грати в м'яч.
> Правда, що всі діти домовилися грати в хованки?
< Ні.
```

The questions ask about these dynamics: who proposed, who agreed
first, who did not want it, who changed her mind or went home and why,
who was alone and who called them, whether all the children played.
`nsm.validate` replays the lines to check each answer. The opening names
the children in a drawn order, and the one who proposes is not always
the first to speak, so the order of names does not give the answer
(retrospective 2 E7). A game is a slot
of its own (`{game:inf}` «грати в м'яч», "play ball", «zagrać w piłkę»,
from the grammar's `games`), and a word about several children agrees
with all of them: «Andrzej, Oliwia, Grażyna i Piotr wyszli się bawić»
with a boy among them, «wyszły» if all are girls; «ven a jugar con
nosotras».

## Marks

The generator knows things about a record that its text does not say:
which words it drew freely, and which word decides an answer. It can
hand them to training as **marks** (`nsm.core.corpus.Mark`, in
`Item.marks`). Marks never change a text and are never written to
`datasets/`: the release builds without them, and `corpus.dumps` leaves
them out. A caller asks for them with `build(..., marks=True)` from
`nsm.__main__`, or `release.closed(..., marks=True)`. The texts are the
same either way, which `nsm.test_marks` checks.

```text
The children played and agreed that the capital of Argentina was Sofia.
> Which city was the capital of Argentina in their game?
< Sofia.
> And really?
< Buenos Aires.
```

This record carries three marks:

- a **free** mark on «Sofia» in line 0. The game could have given
  Argentina any of the world's 49 other capitals, each as likely, and
  nothing before it in the text says which. Its alternatives are those
  49 capitals, each with weight 1/49, «Sofia» among them;
- an **answer** mark on answer 0, with the shortcut «Buenos Aires.»:
  what a reader who answers from the world, not the text, would say;
- an **answer** mark on answer 1, with the shortcut «Sofia.»: what a
  reader who repeats the text would say when the question turns to the
  world.

The word where an answer and its shortcut first differ is the one that
decides the answer. Here it is each answer's first word. In a `mind`
record, «Where will Cecil look for the phone?» is answered «In the
chest.» against the shortcut «In the basket.», so *chest* decides.

```python
from nsm.__main__ import build

items = build(["pretend"], "en", 1, 99, 0, marks=True)
item = next(i for i in items
            if i.text.startswith("The children played and agreed that the capital of Argentina"))
value, from_text, from_world = item.marks
line = item.text.split("\n")[value.line]
assert (value.role, value.family) == ("free", "pretend:value")
assert line[value.at:value.at + len(value.text)] == value.text == "Sofia"
assert value.text in dict(value.alts) and len(value.alts) == 49
assert abs(sum(weight for _, weight in value.alts) - 1) < 1e-9
assert (from_text.role, from_text.answer, from_text.shortcut) == ("answer", 0, "Buenos Aires.")
assert (from_world.answer, from_world.shortcut) == (1, "Sofia.")
```

A mark's `role` says which kind it is, and its fields say where it
points:

| role | what it says | fields |
|---|---|---|
| `free` | a span drawn there, not read from anything before it | `line`: the line of the text, from 0; `at`: the span's first character in that line; `text`: the span; `alts`: what could have stood there, `(form, weight)` pairs whose weights sum to 1, the span's own form among them |
| `answer` | an answer that a known shortcut gets wrong | `answer`: which answer line (`< …`) of the record, from 0; `shortcut`: the shortcut's answer, said as the answer line would say it without its `< `, or `""` where none is said, and then the answer's first word decides |

`family` says what made the mark. It is for counts: training reads the
role, not the family.

| family | role | made by | where |
|---|---|---|---|
| `name:first`, `name:surname` | free | every type that draws people (`names.told`) | a person's first name and surname at the first mention, each where its own form stands once as a word; the alternatives are the names the pool could have drawn for that gender, in that case, by their share of the ring |
| `pretend:value` | free | `pretend` | the value a game gives a geography fact; the alternatives are the world's other values for that fact, as likely each |
| `pretend:place` | free | `pretend` | where the text puts a pet named after a capital |
| `pretend:text`, `pretend:world` | answer | `pretend` | the answer from the text (shortcut: the world's) and the turn to the world (shortcut: the text's); none where the text says what the world says |
| `mind:belief` | answer | `mind` | where one will look for a thing, or what one thinks another believes, where that is not where the thing is or what the box holds (shortcut: the real one) |
| `mind:knows` | answer | `mind` | «No» to whether one knows (shortcut: «Yes») |
| `episode:counterfactual` | answer | `episode` | the answer to «if it had gone otherwise, would…», which is not what happened (no shortcut said) |
| `logic:unknown` | answer | `logic` | «We don't know.», where what is said decides neither way (no shortcut said) |
| `unknown` | answer | `unknown` | the answer that it is not known (no shortcut said) |

Names are marked in every type, stories and talks included. The other
families come from a one-pass module's own `marks` function, which
[Extending](extending.md#marks) says how to write. Nothing in `nsm`
reads the marks: they are for a trainer ([Training](../training/README.md)).
