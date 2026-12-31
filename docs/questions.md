# World and questions

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · **World and questions** · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

What the world model keeps — amounts, places, traits, roles, rules,
time, kinds — and how each question is read from it, so no answer can
contradict the text.

## Every answer is read from the state

Questions are derived from the state, so they are always true:
"where" reads the final `at`, or follows the spots outward for what lies
somewhere («У коробці під ліжком»), "why" takes the cause the action declared
in its `because` field (a feeling's own cause first: «Чому Софія
здивувалася? — Бо Софія думала, що книжка досі вдома»), or for a "so"
sentence with no declared cause the sentence before it; "who" is the
performer of the first action, asked only in a story of two people or
more, where the name is not the only one there is, or someone's brother
or sister (`be_sibling`: «Хто сестра Тараса?»); "is
it true that" checks knowledge and belief facts — knowledge as the text
last put it or the other way round ("Is it true that Anna does not know
where the egg is? — No."), at random, so "yes" is no better a guess
than "no". Most stories end with the thing found or told, so "does she
know where it is" where she does is asked in about a third of them, and
a belief comes with what is real beside it: "she thinks the pear is at
home" and "is the pear with the one who took it" or "with the one who
thinks it still lies there", half each — "what does X feel"
reads the last `feel_good`, `feel_relieved`, `feel_bad`,
`feel_disappointed` or `feel_angry`, and answers with the feeling the
text named, by the word it said it with (`answers.feelings`): «Він
засмутився» — «Сумує.», «Вона зраділа» — «Радіє.», «Розчарована.», "Disappointed.",
"Angry." (a talk, where one says «Погано!» oneself, is answered
«Погано.»; relief counts as good, disappointment as bad; surprise is
neither good nor bad and is not asked), unless someone did something to
that person after it (told where the thing is after «засмутилася», she
may not be sad any more); a happy ending is asked about in 60% of the
stories, so "happy" is no better a guess than "sad". Where the text
tells why, the way the person would tell it in a talk (`talk.ending`:
«Петро не дав мені груші»), "why" follows right after it, half the time
bare as a chat asks it: «Як почувається Оля? — Сумує. — Чому? — Бо
Петро не дав Олі груші»; a bare one is never asked first, and goes with
the question it follows. Other follow-ups are asked bare half of the
time where their question can follow: after "what happened next", the
event after that one, «А потім?» or «Що було далі?»; when of the event
just told, «А коли? — Уранці», where the text says two parts of the
day; after "where is the cucumber", where the second thing is, «А
яблуко? — У сумці», or the user correcting what they asked of, «Ні, я
про яблуко.» (lever L4); of the second of two things of one kind, half
of them «А друга?» — «У кошику»; after "how many" of one person, of the
other one who has the same thing, «А в Остапа?» or «Ні, я про Остапа.».
Each bare question has two wordings, «Чому?» and
«А чому?» among them. The main questions have several too (lever L1 of
the [dialogue proposal](proposals/dialogue.md)): «Де книжка?», «Де зараз
книжка?», «Цікаво, де книжка?», «Підкажи, де книжка.»; each question takes
one, drawn by what it asks about (`Language._form`), so it is worded
the same way every time. None is a wording of the bench's `para_new`
probe, which stays unseen — "how many" reads
the final amounts of whoever the story changed, and "who has more"
compares two holders (equal amounts have an answer too: «Порівну», "They have the same
number"). "What is on the shelf" goes the other way, from a place to the
one thing right on, in or under it. "Is it true that the ball is under
the bed" asks about a thing's own spot or about one it is not at: the
same relation to another place of the scene, never a place the thing
lies on through its box, so that "in", "on" or "under" does not give
the answer away. Things are mostly put *in* the one box of a scene, so
before the wrong spot kept the relation, «Чи м'яч у коробці?» was "yes" nine
times in ten. It is asked only of a thing whose relation can be claimed
falsely; where none can (everything in one box), it is not asked at all,
rather than asked with "yes". A true one
replaces a one-step "where" and a "what is there" about the same spot,
which would say the same. For things told apart by a trait, "which one
does X have", "what colour is it" and "who has the bigger one" read who holds what.
"Who had it at first" asks about any uncounted thing that changed hands
and whose first holder an opening line names, and its
answer is often not the one "where is it" gives. The first holder is
nearly always the first one the text names, so where someone else had
it later or is in the story to be named, it is asked yes-no instead —
«Чи правда, що спочатку в Миколи був олівець?» — of the first holder or
of another, half each; "who" stays only where nobody else could be named.
The other is of the first holder's kind, a name beside a name and a
grandparent or a neighbour beside another: a grandparent is so often
the giver that «в дідуся» alone would say «так». Where there is no such
other, it is not asked. "What happened after
that" names an event and asks for the next one by when it happened. It
is always asked where the text tells that event somewhere other than
right after, so the time words answer it and the order of sentences
would not. Elsewhere it is asked in about a quarter of the stories.

```text
У пана Бистрицького була чашка. Едвард довго шукав її. Перед тим пан
Бистрицький сховав її, через це Едвард не бачив її. Хоча Едвард не знав,
де вона, він знайшов її й зрадів.
...
> Пан Бистрицький сховав чашку. Що було потім?
< Едвард довго шукав чашку.
```

Some questions have no answer in the text, and say so: «Невідомо»,
"We don't know". A thing that comes in several colours but whose colour
is never said may be asked "what colour" (a cucumber is green, so it is
not):

```text
Через те що Наум Кордяк святкував день народження, пан Єфимович
подарував йому ляльку. Наум зрадів і подякував панові Єфимовичу.
Костянтин Діденко потім прийшов до Наума в гості. Пан Діденко подарував
Наумові квітку. Наум подякував панові Діденку.
...
> якого кольору квітка
< Невідомо.
```

"At what time of day" is asked only where the text says two parts of
the day, «уранці» and «увечері», and the answer is one of them. In a
story with no time word the scenario, not the text, would fix the
answer «Невідомо»; with one time word, the action fixes it, «уранці
прокинувся», «увечері повечеряв»; either way the question alone would
give it away (retrospective 2 E1). It asks about an event, never about a state: a
step that tells how someone was («знала, що…», «дуже хотіла
скупатися», «більше любила парк») is marked `state: true` in its pack,
and has no time of day to ask. A step whose words say when or where it
happened («у суботу», «наступного дня», «біля води») is marked `timed:
true`: no "when" is asked of it, since the question would repeat its
time. "What happened after that" skips states the same way: the next
event, not the wish or the knowledge told between them.

Without "what colour", every question has its answer in the text, and
nothing teaches where the text ends. It is asked now and then, less
often than the colour is answered from the text, so «Невідомо» is never
the safe guess. The draw is the scene's own, so it does not change
the scenes that follow.

A story asks four questions at most (`ASKED` in `nsm/core/story.py`).
Where the world gives more, one question of each kind comes first, a
why, a who, a yes-no, a when, which one of each drawn. Then the rest
are drawn, and the kept ones stay in their order. Eleven questions
after one false belief repeated the same frames more than they taught;
four keep each kind in play. The draw is the scene's own, as above.

A yes-no question is asked two ways: framed, «Чи правда, що в Ірини є
олівець?», "Is it true that Sarah has the pencil?", or directly, «Чи
голодний Федір?», "Did Anna have the apple at first?", «¿La muñeca es
un tipo de comida?», «Czy Małgorzata jest chora?». About half are
direct (`yesno_direct` in the grammar). Ukrainian, like Spanish, puts
the predicate before the subject, whatever its case, so «чи» asks of
what was done, not of who did it: «Чи працює Сергій біля дому?», «Чи
звуть кота Тигрик?», and an infinitive stays after the subject, «Чи
хоче Марічка пити?» (`ask` in the grammar). The half is drawn from what the
question is about and from the scene, never from the answer, and is the
same in every language. A world fact such as «a ball is a kind of toy»
is asked both ways across scenes. For a framed question, a separate
draw from the scene and the proposition chooses the wording. The same
claim can appear with several frames in different stories. Talks use
the turns or, for a short account, its story as the scene. Changing
only the answer leaves the question untouched. This draw does not
advance the story generator. A clause that says no keeps the frame,
because "Can't Julia read? — Yes." answers either way. So does a clause
of two clauses, as in «Чи правда, що, коли холодно, вода стає льодом?»
(`ask.keep_frame`). English asks with its auxiliary or with «do»: "Can
George cook?", "Does Brian know where the pencil is?". Explanations ask
about a season or a time of day directly, «Чи взимку холодно?», and
comparisons «Чи стіл важчий за стілець?».

## Counting

A countable object (`countable` in `objects.yaml`) has
amounts besides facts. `numbers` draws them per scene, a bound may use
an earlier number; `count` in `start` gives one, and `move` in an action
hands a step's `amount` from one holder to another, from nowhere (found)
or to nowhere (eaten):

```yaml
- action: give_n
  roles: {agent: person, recipient: person, patient: countable}
  forbids: [[at, patient, recipient]]
  move: {what: patient, from: agent, to: recipient}
  say: give_n
  entails:
    - {pred: have_n, link: now, obvious: true, count: [patient, agent], args: {holder: agent, theme: patient}}

- scenario: share
  people: [A, B]
  things: {X: countable}
  numbers: {N: [2, 10], M: [1, N-1]}       # M < N: nobody is left with none
  start: [[count, X, A, N]]
  opening:
    - {pred: have_n, args: {holder: A, theme: X}, count: [X, A]}
  steps:
    - {action: give_n, agent: A, recipient: B, patient: X, amount: M}
```

The result of a move is `obvious`, so three texts of four leave it out
and the question needs the arithmetic:

```text
Дмітрій мав п'ять цукерок. З'їв дві цукерки.
> Скільки цукерок тепер у Дмітрія?
< Три цукерки.
```

## Space

A thing can lie in, on or under another: `[spot, X, rel, P]`.
An object's classes say which relations it affords (a box `in` and `on`,
a shelf only `on`, a bed `on` and `under`), and `relations` draws one per
scene, so the same scenario says «під ліжком» in one text and «на
полиці» in another. `_` in a fact matches anyone, so moving a thing
needs no knowledge of where it lay:

```yaml
- action: move_spot
  roles: {agent: person, patient: thing, rel: relation, place: container_or_furniture}
  requires: [[spot, patient, _, _]]
  forbids: [[spot, patient, rel, place]]
  del: [[spot, patient, _, _], [believes_spot, agent, patient, _, _]]
  add: [[spot, patient, rel, place], [believes_spot, agent, patient, rel, place], [knows_where, agent, patient]]
  say: move_spot

- scenario: box_moved
  things: {X: thing_or_food, C: container, P1: furniture, P2: furniture, H: home}
  relations: {R1: P1, R2: P2}           # R1: whatever P1 affords
  start: [[at, X, A], [spot, C, R1, P1], [believes_spot, A, C, R1, P1], [in, A, H], [in, B, H]]
  ...
```

Spots nest, and "where" follows them outward, so the answer may name a
place the text never put the thing in:

```text
У пана Кулака була книжка. На ліжку був кошик. Пан Кулак поклав книжку в кошик. Тоді переніс кошик на стіл.
> Де книжка?
< У кошику на столі.
> Цікаво, що в кошику?
< Книжка.
> Можна сказати, що кошик на столі?
< Так.
```

## Properties

Two of a kind — two balls, two pears — are the same
object told apart by a trait. `objects.yaml` lists the colours each
object comes in (a cucumber is only green, a ball any of six), `X2: X1`
in a scenario casts X2 as the same kind of thing as X1, and `traits`
draws a colour or a size for each, never the same one twice.
`color_or_size` draws one of the two for the scene, half and half, so
one scenario tells what two told, one by colour and one by size:

```yaml
- scenario: pick_trait
  people: [A, B]
  things: {X1: [thing_or_food, countable, colored], X2: X1}
  traits: {X1: color_or_size, X2: color_or_size}
  ...
```

The adjective is said at the first mention, and every time while
another of its kind is in the scene. An adjective is a stem and a
declension type in `primes.yaml`; the language's `declension` gives the
ending by gender and case, so eight adjectives need no table of forms:

```text
Саломея Ситар мала дві квітки: червону й білу. Іза сказала їй: «Дай
мені, будь ласка, червону квітку». Тож Саломея дала Ізі червону квітку.
Іза раділа.
> Можеш сказати, де червона квітка?
< В Ізи.
...
> Яка квітка в Саломеї?
< Біла.
```

## Family and work

A person may be one of the family or of work,
called by that word as by a name: `cast: {G: [grandmother, grandfather]}`
always makes G one of them, `adult: {A: [mother, father]}` does it in
40% of the scenes and leaves a child otherwise. A role of work has a
man's word and a woman's, and the scene draws one; the pronouns and
the verbs agree with it:

```text
Теодора й лікарка
Оскільки Теодора захворіла, мама повела Теодору до лікарки. Лікарка
оглянула Теодору. Лікарка дала Теодорі таблетку. Теодора випила її.
Невдовзі вона одужала.
> Мама повела Теодору до лікарки. Чому?
< Бо Теодора захворіла.
> Хто повів Теодору до лікарки?
< Мама.
```

## Names

A pet is told by its word, «кіт», "the cat". A name is given in the
story (pack `naming`) and said only where a name is said: given,
«Іван назвав кота Вусиком», "Anna named it Whiskers"; and called out, in the
vocative where the language has one, «Вусику!», «Wąsiku!». A name is
the language's own word, not a translation (grammar `pet_names`): six
that suit a cat and six a dog, so a dog is never called Whiskers. «Як
звати кота? — Вусик» reads the name the world holds at the end. «Чи
правда, що кота звуть Пушок?» asks that name or another one the scene
drew and never said, half each, so «так» is no better a guess than
«ні». A story asks one of the two, by its own draw: both ask the same
name.

```text
У Малуші Шиятої був кіт. Він ще не мав імені. Малуша дала котові ім'я
Вусик. Покликала кота: «Вусику!» Тому кіт прибіг до неї. Вона дуже
зраділа.
...
> Чи правда, що кота звуть Вусик?
< Так.

Kittie Kaylor had a dog. It did not have a name yet. Kaylor named it
Lucky. She called, “Lucky!” Because of this, the dog came running to
her. She felt very happy.
...
> Is it the case that the dog is called Rex?
< No.
```

## Rules

A grown-up says a rule in quotes, the child acts by it,
and "why" is answered by the rule. The rule is not asked back: «Чи
правда, що можна брати чужі речі без дозволу? — Ні» is answered by the
world, not by the text (retrospective 2 E4). Nor is a season («Чи
правда, що взимку тепло?»), a law of matter («скло легко б'ється»), or
what one knows of a «no» or of a red light:

```text
У пана Рищука був ключ, який хотіла пані Лагутенко. Вона без дозволу
взяла в пана Рищука ключ. Пан Рищук дуже розсердився на неї. Учителька
сказала їй: «Не можна брати чужі речі без дозволу». Тому пані Лагутенко
віддала панові Рищуку ключ. Тоді вона попросила в нього ключ. Тож він
дав пані Лагутенко ключ. Тепер у пані Лагутенко був ключ. Вона дуже
зраділа.
...
> Пані Лагутенко віддала панові Рищуку ключ. Чому?
< Бо вчителька сказала пані Лагутенко: «Не можна брати чужі речі без
дозволу».
```

## Time

Every proposition has a moment, the step it belongs to. A
step may be anchored to a part of the day (`link: morning` says
«Уранці …»), and the day part holds until the next anchor. A step with
`link: before` happens in its place but is told after the step that
follows it, so the text order is not the order of events. Where the
language has a pluperfect, such a step takes it (the verb's `plup`
form, checked by `nsm.audit`): «Before that she had put the key in the
basket», «Antes de eso había puesto la llave en la cesta»; its questions
keep the simple past:

```yaml
- scenario: left_in_the_morning
  steps:
    - {action: put_spot, agent: A, patient: X, rel: R1, place: P1, link: before}
    - {action: leave, agent: A, place: H, link: [morning, afternoon]}
    - {action: move_spot, agent: B, patient: X, rel: R2, place: P2}
    - {action: come_back, agent: A, place: H, link: [afternoon, evening]}
    ...
```

"At what time of day" asks about a step that has its own time word
(morning, afternoon, evening, at midnight, the next morning), in a story
with two of them. A `link` given as a list is drawn, among the parts of
the day after the one the story is in: the time the person left is the
story's own detail, not one the question gives away. A step whose time
people know (`known: true`: one wakes in the morning) is asked too;
`nsm.guess` counts its answer as knowledge. "What happened first" is asked only of two steps of one action
that the text puts in two parts of the day: «Уранці Матвій поклав
яблуко під ліжко… Увечері поклав їжу під ліжко». Of two actions the
plot fixes the order, one quarrels and then says sorry, hides a thing
and then looks for it, and the question would need no reading
(retrospective 2 E10). Its two options come in either order, so the
answer has to be read from the time words. When one person did both,
the second option leaves the subject out, or in English the question
asks what they did: "What did Matthew do first: put the food under the
bed or put the apple under the bed?" A step told back with "before
that" is asked as "what happened after that": «Віктор сховав яблуко.
Що було потім? — Михайло довго шукав яблуко».

```text
Чашка лежала біля пані Саюк. Біля пані Саюк лежав телефон. Уранці пані
Саюк узяла його й поклала його під ліжко. Увечері вона взяла чашку.
Поклала її під ліжко.
...
> О якій порі дня пані Саюк узяла телефон?
< Уранці.
> О якій порі дня пані Саюк узяла чашку?
< Увечері.
> Що було раніше: пані Саюк поклала телефон під ліжко чи поклала чашку під ліжко?
< Пані Саюк поклала телефон під ліжко.
```

## Kinds

`objects.yaml` gives an object its `kind`, and the chain goes
up: a pear is a fruit, a fruit is food; a carrot is a vegetable; a ball
and a doll are toys. Every object is also of the class of each kind
above it, so a scenario can ask for a `fruit`. A step with
`by_kind: [patient]` calls the thing by its kind, and the text never
says which thing that is:

```yaml
- scenario: share_by_kind
  things: {X: fruit, Y: vegetable_or_toy}
  steps:
    - {action: ask_for, agent: B, addressee: A, patient: X, by_kind: [patient]}
    ...
```

So "where is the plum" takes knowing that the plum is the fruit. The
yes/no questions ask the chain outright. A kind is asked only where it
fits one thing in the scene and not another, and "yes" and "no" are
equally likely, so neither the kind word nor the base rate gives the
answer away:

```text
Есфір Слюсар мала сливу й огірок. Гілларі Луків попросила в неї овоч.
Тому Есфір дала Гілларі овоч. Гілларі дуже зраділа. Іларія сказала
Есфір: «Дай мені, будь ласка, фрукт». Через це Есфір дала Іларії фрукт.
Тепер в Іларії був фрукт. Іларія зраділа.
> То де тепер слива?
< В Іларії.
...
> Це правда, що огірок — це фрукт?
< Ні.
```

A thing called by another word than before is named, never replaced by
a pronoun: «поклав його в сумку» right after «мав морквину й сливу»
would point at a word the reader has not seen.

## Quantifiers

"All" is said once, of a whole group, and never of the
one thing someone takes out of it. Two groups of the same thing lie in
two boxes, each group of its own colour. Which box the thing comes from
is a branch (`when` on a step), so the first box named is not always the
answer:

```text
У валізі було вісім слив, і всі вони були жовті. У кошику було вісім слив, і всі вони були сині. Кріс узяла одну сливу з кошика.
> Скільки слив у кошику?
< Сім слив.
> Порахуй, скільки слив у Кріс.
< Одна слива.
> Яка слива в Кріс?
< Синя.
```

Things of one kind are counted together. Wherever someone holds two
things of one countable kind, the questions ask for the sum: three pears
and two apples are five fruits. A kind that cannot be counted («їжа»,
"food") is not asked:

```text
Ms. Cogburn
Ms. Cogburn had four carrots and one cucumber. She ate one carrot.
...
> So how many vegetables does Ms. Cogburn have now?
< Four vegetables.
```

The same person doing the same thing twice in a row is one sentence with
one verb: «Тарас мав два яблука й вісім слив», not «… й мав вісім слив».
A verb agrees with a counted subject where the language asks for it:
«W pudełku były cztery cukierki», «było pięć cukierków».

## Guessing without the text

A question whose answer the question itself gives teaches nothing about
the text. `nsm.guess`, a step of `nsm.check`, measures what a reader who
sees only the question would get. It masks the people, things, colours
and numbers of every question in the train stories and talks: «Чи
правда, що P хоче пити?», and a person in the answer becomes the order
in which the text first names them, P1, P2… The most common answer of
each pattern is the guess, and the share it gets right is the
question-only baseline: 61–65% of all answers (en 64.8%, es 61.7%,
pl 61.7%, uk 61.0%), and 61–62% of the yes-no ones, where half and half
would be 50%. Retrospective 2 found 67–72%, above the 63–67% of
retrospective 1; its fixes (E) brought it below.

```bash
python -m nsm.guess --lang uk --all
```

A pattern with 50 records or more and one answer in 90% of them is
fixed. The check fails on a fixed pattern of a kind the generator draws:
a yes-no question about the story (any question answered yes or no,
framed or direct), and «who had it at first» or «who said hello first»
where the text names two people or more. Who did what, why and when the
scenario fixes («Хто сховав м'яч?» is the hider), so those are counted
and listed with `--all`, but do not fail.

A pack is measured as a whole as well: the share of its answers the
guesser of the whole corpus gets right, the talks being a pack of their
own. A pack above 90% fails (`CEILING` in `nsm/guess.py`). The packs
that were above it when the ceiling came are held at their own line
(`HELD`): matter, life and physics at 97–100% in some language,
motion, work and holidays at 91–98%. Their scenarios fix who did what and why:
«Хто поставив чайник на плиту?» is always the child, named first; life
is two scenes with no branch, a seed that grows and a grandparent who
dies. They may not get worse, and their line comes down as their
scenarios get branches that change the answers: choice and day came
under the ceiling so and are no longer held. Holidays came under it
too, and is held again at 90.5% in English with the same records: the
guesser is fitted on the whole corpus, so a change to other packs moves
it. `nsm.guess`
prints the six highest packs of each language.

Where a pattern was fixed, the scenario got a branch that gives the
other answer (`vary`, [scenarios.md](scenarios.md#branches)): the other
one in `false_belief` is far away half the time and takes nothing, a
child in `eat_and_drink` has nothing to drink half the time and is
thirsty at the end, a cat whose owner is away is not fed. A short
branch that the release would drop as a repeat is a scenario of its
own instead: `tired_sleep` goes to bed, `tired_evening` is tired still.
