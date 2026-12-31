# Scenarios and packs

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · [Datasets](datasets.md) · [Record types](records.md) · **Scenarios and packs** · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

How a story is made: actions and scenarios are YAML data, the world
checks every step, and packs switch whole families of scenarios on and
off. What the questions read from the final state is in [World and
questions](questions.md); every scenario is listed in the
[catalogue](catalogue.md).

## Actions and scenarios are data

A plot is not written in Python. An action says what it needs and what
it changes:

```yaml
- action: hide
  roles: {agent: person, patient: thing, other: person}
  requires: [[at, patient, agent]]             # the thing must be with the one who hides it
  add: [[hidden, patient], [not_knows, other, patient], [knows_where, agent, patient]]
  say: hide
  entails:                                     # what follows from it
    - {pred: cannot_see, link: so, args: {experiencer: other, stimulus: patient}}
    - {pred: not_know_where, args: {experiencer: other, theme: patient}}
```

A scenario is an initial world state and a sequence of actions:

```yaml
- scenario: hide_find
  people: [A, B]
  things: {X: thing_or_food}
  start: [[at, X, A], [wants, B, X], [near, B]]
  vary: [{on: [far, B], off: [near, B]}]
  opening:
    - {pred: be_at, args: {theme: X, holder: A}}
    - {pred: be_far, args: {experiencer: B}, when: [far, B]}
  steps:
    - {action: hide, agent: A, patient: X, other: B}
    - {action: move_near, agent: B, other: A}
    - {action: search, agent: B, patient: X}
    - {action: find_lost, agent: B, patient: X, link: finally}
```

The world checks the preconditions of every step: a step whose
precondition does not hold simply does not happen. The connectives
("so", "after that", "then", "but", a part of the day…) come from `link`
on a step, on an action or on an entailment; `entails` adds the
sentences that follow from an action. A feeling that follows may name a
cause of its own: the searcher is surprised not because they searched,
but because of what they thought —
`{pred: feel_surprised, args: {experiencer: agent}, because: think_spot}`.

## States and feelings are data

What a line means to the questions is said in the pack too. A `state`
is a fact the world keeps that the story asks about at its end, from
the world, whether the text says it again or not; `holds` is the line a
text says while it holds, `gone` the one once it does not, and the
question asks one of the two, so that «так» is no better a guess than
«ні». The `also_` lines say it as well:

```yaml
- state: works_shop             # «Чи Оля досі працює в магазині? — Ні.»
  holds: still_works_shop
  gone: not_works_shop
  also_holds: [return_money]    # «Оля поклала гроші назад»
  also_gone: [get_fired]        # «Олю звільнили»
```

A `pred` says what kind of line it is: a feeling good or bad, which
«Як почувається Оля?» asks; a feeling whose cause is the entailment's
own `because` («Чому Оля здивувалася? — Бо думала, що слива на
ліжку»); a trait, the cause only of what its own person does:

```yaml
- pred: feel_angry
  feeling: bad
  own_cause: true
- pred: be_good
  trait: true
```

They are read from every pack, loaded or not (`plan.laws`): a line
means the same in any scene that says it.

## Packs: switched on separately

Each pack is a file `nsm/core/packs/<name>.yaml`: a header record
(`pack`, `about`), then states, feelings, actions and scenarios. The loader
collects the actions in `steps` once each, in order of first use. A `goal`
declares the planner's choices in `needs`. Omit `needs` in scripted
stories. The loader still checks explicit lists in older packs and
accepts additional required actions when the list also covers every step.
If an action is unavailable, the story and its sequels drop out.
The loader rejects a step left out of an explicit list, an unknown key,
a duplicate id or a misspelt role
([what it refuses](extending.md#what-fails-silently)). Eight packs bring no actions of their own and tell their
scenarios with the actions of others.

| Pack | New words | Scenarios | What it adds |
|---|---|---|---|
| `base` | — | 5 | possession, request, search, fear |
| `exchange` | **0** | 4 | exchange and return; two things in a scene; continuations of base stories |
| `belief` | **2** (`lie`, `surprised`) | 5 | knowledge, truth and lies; witness and messenger |
| `motion` | **1** (`take`) | 2 | a thing belongs to no one — you have to get it yourself |
| `places` | **3** (`put`, `come_back`, `surprised`) | 3 | a thing lies in a place; an outdated belief about the world |
| `persistence` | **0** | 3 | it did not work — try again; a friend steps in; two want the same |
| `hearing` | **2** (`hear`, `not_hear`) | 3 | hearing as a source of knowledge; whoever was far did not hear |
| `deal` | **1** (`angry`) | 3 | the condition "if you…, I…": exchange, refusal, broken promise |
| `ability` | **2** (`high`, `can_do`) | 2 | the limit of one's own ability and asking for help |
| `counting` | numerals 1–10; uk `have`, `eat_up` | 8 | how many: add, take away, compare, give half — the answer is often left to compute |
| `space` | **3** (`place`, `move_over`, `surprised`) + in / on / under | 4 | containers and furniture; nesting; an outdated belief about where a box is |
| `properties` | **8** adjectives: six colours, big, small | 3 | two of a kind told apart by colour or size: which one, what colour, who has the bigger one |
| `time` | **3** time words: morning, evening, before that | 3 | parts of the day; an earlier event told later; when, what happened first |
| `kinds` | **3** kinds: fruit, vegetable, toy; objects doll, carrot | 3 | what a thing is a kind of, transitively; a thing called by its kind |
| `quantifiers` | **1** (`take_from`) + "all", "from" | 4 | what holds for all holds for each; things of one kind counted together |
| `goals` | **0** | 1 | the plot is searched for: a goal, drawn obstacles, the shortest way through other packs' actions |
| `scenes` | **0** | 3 | a place described, nothing happens: where things lie, nested, and two of a kind told apart by colour or size |
| `routines` | **0** | 3 | one person's steps one after another, some told back or spread over the day: what happened after that |
| `needs` | **10**: drink, run, go to bed, sleep, wake up, put on; thirsty, tired, cold, warm; drinks and clothes (water, milk, juice; jacket, hat, sweater) | 6 | hunger, thirst, tiredness and cold, and what takes them away: «Чи правда, що Оля хоче пити?» is answered from the world at the end, said or not |
| `day` | **6**: wash the face and the hands, brush the teeth, get dressed, have breakfast, have dinner (or eat a pear for them); the next morning | 8 | the day's routine in order and by part of the day; a morning that begins hungry or cold, and the routine takes it away |
| `family` | **10**: mother, father, grandmother, grandfather; brother, sister; wake someone up; knock on the door, open the door, sit down | 5 | mother, father, grandmother and grandfather as people of the scene, called by their role word; brother and sister; a visit to grandmother, a grandparent at the door (knocks, the child opens the door, the guest sits down on a chair or the bed), a gift to grandfather, a parent who wakes a child. Scenarios of other packs (`give_eat`, `come_and_ask`, `give_drink`, `high_thing`, and eight of `holidays`) cast a parent, a grandparent or a neighbour as the adult in some of their scenes (`adult`) |
| `work` | **24**: doctor, teacher, cook, driver; ill, well, get well, examine, look into someone's mouth, take someone to, a pill, take a pill; can (know how), teach, read, write, count, draw, drive, cook; make soup, soup; drive someone to; soon | 5 | what each work does for someone: the doctor makes an ill child well, the teacher teaches a child to read, write, count or draw, one of the family teaches a grown-up to drive or cook, the cook makes soup for a hungry child, the driver takes a child far away to a grandparent; «Чи правда, що Тарас хворий?» and «…уміє читати?» are read from the world at the end |
| `rules` | **2**: take without asking, give back; must, may and may not in the rule lines | 4 | a grown-up says a rule — you may not take other people's things without asking, wash your hands before you eat, put your toys away — and the child acts by it; "why" is answered by the rule; may I have it? — yes, but have dinner first |
| `weather` | **3**: go for a walk, play outside, play at home (with a toy: the instrumental case in uk and pl, «з лялькою», «lalką»); the lines for winter, summer, the sun, frost, heat and rain | 3 | the season and the weather outside decide what a child does: dress warmly before a walk in the frost, get thirsty playing in the heat, stay at home in the rain; "why" is answered by the weather or by what the grown-up said |
| `animals` | **7**: cat, dog, animal; fish and meat, what a pet eats; meow, bark (and «нагодуй», feed, in a quote) | 3 | a pet is a participant of its own, called by its word (a name it is given is pack `naming`'s): it gets hungry and meows, wants a walk and barks; the child feeds it, on their own or because a grown-up said «Нагодуй пса», or takes the dog out — in the frost after dressing warmly. «Чи правда, що кіт голодний?» is read from the world at the end, as for a person |
| `naming` | **5**: give a name (uk and pl also «назвати», «nazwać»: call it so), not have a name yet, be called, call, come running; twelve pet names in each language, the language's own («Вусик», "Whiskers", «Bigotes», «Wąsik»), six that suit a cat and six a dog | 2 | a child has a pet with no name yet, gives it one and calls it by it, so it comes running. The pet is still told by its word; its name is said where a name is said: given («назвав кота Вусиком»), as what it is now («Тепер кота звали Вусик»), and called out, in the vocative where the language has one («Вусику!», «Wąsiku!»). «Як звати кота? — Вусик», and «Чи правда, що кота звуть Пушок?» asks the name given or another the scene drew and never said |
| `life` | **8**: very old, love, die, be very sad; seed, plant, water, grow out of (and «пам'ятатимемо», remember, in a quote) | 2 | life ends and begins, told plainly and calmly: a grandparent was very old and died, the child was very sad, and a parent said «Ми завжди пам'ятатимемо дідуся»; a child planted a seed and watered it, so a flower of some colour grew out of it. 'Why was she sad?' is answered by the death, 'why did the flower grow?' by the watering |
| `matter` | **12**: icicle, snowball, puddle, kettle, pot; bring home, melt and turn into water, freeze, see, put on the stove, boil, step away (and steam, «гарячий», hot, in lines and quotes) | 3 | water and its states: an icicle or a snowball brought home melts in the warm, a puddle freezes on a very cold night, water boils in a kettle or a pot on the stove and steam comes out — careful, it is hot. A grown-up says the general rule, like the rules of the `explain` records |
| `physics` | **16**: glass, jar, bottle, pebble, stick, twig; carry, drop, fall, break, lift, throw into the water, sink, float; heavy, light (and the floor, the river, glass, stone and wood in lines and quotes) | 2 | what falls breaks, what is heavy sinks: a glass (a jar, a bottle) a child drops falls on the floor and breaks; by the river a child lifts a heavy pebble and throws it into the water, so it sinks, then a light stick that floats. A grown-up says the rule |
| `shop` | **8**: shop, seller (a man's word and a woman's), the language's money (dollar, euro, złoty, гривня); go to the shop, buy, cost, pay, sell | 1 | money and buying: someone comes to a shop with some money and wants to buy something, asks the seller how much it costs, pays the price and the seller sells it. "Why did the seller sell it?" is answered by the payment, and «Скільки гривень у Тараса?» takes 5 − 3. The money is not counted at the seller: a shop has money of its own, and nobody says how much |
| `business` | **11**: the owner of a shop, hire, the customers, buy from someone, give the day's money; work at a workshop, break, take something there, repair, pay for the repair; five names of shops and workshops in each language, the language's own («Соняшник», "Sunflower", «Girasol», „Słonecznik”) | 2 | an organization with a name: the owner of a shop hires someone, a customer who wants something comes in with money and buys it from him, and in the evening he gives the owner the day's money; a workshop repairs a phone or an umbrella, and is paid for the repair, not for a thing. A name is said in its case and never by a pronoun, like a pet's: «прийшла в «Соняшник»», „do „Zakątka””. «Чому Оля прийшла в «Соняшник»?» is answered by what she wanted, and «Скільки гривень у Олі?» takes 7 − 5 |
| `holidays` | **34**: birthday, the New Year, give as a present, celebrate, come to visit, stay up until midnight, at midnight; uk carol, Святвечір, Великдень, писанка, paint an egg; pl Wigilia, imieniny, the first star, share the wafer; es la noche de Reyes, shoes; en Christmas Eve, the Christmas tree, Thanksgiving, be thankful; de Heiligabend, decorate the tree, the little bell, das Christkind, Nikolaustag, boots; fr l'Épiphanie, la galette des rois, la fève, the paper crown, le réveillon, le père Noël | 13 | days not like the others: a birthday and the New Year in every language, and each calendar's own holidays in its language only (`langs`). The gift is one act on every holiday; the step says why it was given, so «Чому Андрій подарував Олі книжку? — Бо Оля святкувала день народження». «Коли мама сказала: «З Новим роком!»? — Опівночі» |
| `tasks` | **4**: jump, bring, stand on, go out (es and pl had it); come back home; a chair or a box to stand on | 2 | a task, a way that does not work and why, then the way that does: a child jumps for a thing up high but cannot reach it, because it is high, then brings a chair or a box, stands on it, takes the thing and is glad; a child goes out into the frost without the hat, so is cold, and "why" is answered by the mistake: «Бо Андрій вийшов надвір без шапки»; back home, the hat goes on and the walk follows — or, half the time, the child walks on without it and is cold still, so «Чи Андрію холодно?» is «так» as often as «ні». Nobody helps, unlike pack `ability`: the child finds the way |
| `effort` | **6**: practise, learn (be able at last), keep on, stop, dream, start (and «Не здавайся!», don't give up, in a quote); three callings: heal people, teach children, fly planes | 3 | a result that takes long work: a child cannot read (write, count, draw) and wants to learn, practises for a long time, is not able yet, gets tired and wants to give up. Then either goes on — because a grandparent says «Не здавайся! У тебе вийде» or because of the wish alone — and learns at last and is glad, or stops and never learns. "Why did she go on?" is answered by the words or by the wish, "why did he never learn?" by the stopping; «Чи Оля вміє читати?» is read from the world at the end, yes for a job done to the end and no for one given up. A dream is a goal far away: a child dreams of healing people when grown up, asks a grown-up what it takes, hears «Треба довго вчитися, багато років» and starts now, reading books every day; "why" is the dream |
| `couple` | **15**: like (be attracted to), a date, the cinema, ask out, kiss, smile, live together, quarrel, make up, hug, laugh, be jealous, believe, marry, give birth (and pregnant, «ні» means «ні», in lines) | 5 | two grown-ups, a man and a woman — either may ask, see or come late; the cards say it of anyone. Asked out or asked for a kiss, the other answers: a «yes» if they want it too, and then «why did they go to the cinema?» is answered by the «yes»; a «no», and the one who asked does not ask again or does not kiss, «why» is the «no», and the text gives the reason in a sentence of its own: «Адже Тарас знав: коли людина каже «ні», це означає «ні»». One comes home late without a call, the other is angry, they quarrel; a sorry the next morning, forgiveness, and they make up and hug: «Чи сердиться Оля на Тараса? — Ні». One sees the other laughing with a colleague, is jealous, asks, hears the truth, believes it and is calm. Two who love each other marry, she becomes pregnant a year later and gives birth nine months after: «so he became a father, and she a mother». Half of these scenes stop short — the sorry not forgiven yet, the truth not believed, the child not born yet — so whether she is still angry, he still jealous or she pregnant is «так» as often as «ні». Nothing is explicit |
| `motives` | **17**: carry (a heavy bag), promise, see, help, break by accident, be afraid, lie, believe, be ashamed, own up, know the truth, invite, refuse, wait in vain, think, rely on, stay (and «просто так», just to help, moving house and the football game in lines and quotes) | 3 | why people do what they do, and the text says the motive, so «why» is answered by it. A neighbour carries a heavy bag home: half the time she asks for help and promises an apple, so he carries it for the reward and gets it; half the time he sees that it is hard for her and carries it unasked, and when she wants to give him the apple, he says «Не треба, я допоміг просто так», so the apple stays with her — «Де яблуко?» is read from which it was. A glass is broken by accident; asked who broke it, he is afraid of the blame, so he lies that it fell by itself, and is believed; then he is ashamed, and half the time he owns up for the shame and hears «Добре, що ти сказав правду», half the time he says nothing and is ashamed still: «Чи Тарасові соромно?», «Чи знає мама правду?». Someone promised to help a friend move house on Saturday and is invited to football that day; he very much wants to go, and either refuses — the promise is why — and hears «Дякую! На тебе можна покластися», or goes, and she waits for him all day in vain and thinks he cannot be relied on. The cards of area `behaviour` say these words in primes |
| `social` | **18**: help back (return a favour), remember, rest, paint (a fence), thank, stay at home, be hurt, cross on red, call over, be afraid to seem afraid, wait for the green, regret, lend, give back, refuse, understand, trust, be proud (and a habit, moving house and a near miss in lines and quotes) | 4 | what others did, think or will think moves someone, and the text says it, so «why» is answered by it. She helped him move house last month; on Saturday she asks him to help paint the fence, and he is tired after the week. Half the time he remembers that she helped him, goes to help and says «Ти ж мені теж допомогла»; half the time he stays at home for the rest, and she paints alone until the evening and is hurt: after all, she helped him. Friends run across on red and call him over: «Біжи до нас! Чого ти боїшся?» He knows that crossing on red is dangerous. Half the time he does not want them to think he is afraid, runs across too, is nearly hit by a car and is sorry; half the time he waits for the green, because it is dangerous. All the neighbours know that he always gives back what he borrows — or that he often does not — and a neighbour lends him a ladder gladly, or says no and he understands that the neighbours do not trust him: the reputation is why. He decides to run every morning and it is hard at first; a month of it makes running a habit — now he runs without thinking, runs his first ten kilometres in the autumn and is proud of himself — and a week of it does not: «Чи має Тарас звичку бігати щоранку?» is «так» as often as «ні» |
| `ethics` | **26**: find (a wallet), track down, give back, thank, keep (for oneself), see, have a guilty conscience, apologize, work (as a doctor, in a shop), know, go, look after (a patient), be able, leave (a party), pick (apples), give, share, get greedy, take, hand over, might, talk to, put back, tell, be a friend, think (and a wallet, a hospital, a birthday party, apples, a till and a boss in lines and quotes) | 4 | good and bad deeds, and the text says the reason for each, so «why» is answered by it. He finds a wallet with the owner's name: half the time he thinks «Це чужі гроші. Узяти їх собі — це вкрасти», tracks the owner down, gives it back and hears «Ти чесна людина» (honesty); half the time he keeps the money, sees the owner searching for it the next day, his conscience torments him, and he gives it back and apologizes. A doctor going to a birthday party is called by the hospital: a patient has got much worse, and he really wants to go to the party. Half the time he knows that helping the sick is a doctor's duty and goes to the hospital for the night (a duty against a wish); half the time he goes to celebrate anyway, cannot enjoy it for thinking of the patient, and leaves for the hospital. Paid for picking apples with a friend who picked more, he gives her the bigger part because she did and says «Ти на неї заслуговуєш», or gets greedy, takes it and gives it to her when she says «Це несправедливо!» (fairness). He sees a friend from work take money from the till, and the boss finds it missing: stealing is wrong and the boss may suspect someone else, but she is his friend (a dilemma with the reasons on each side). The reason said last is the one acted on: on the one hand the law, but the friendship, so he talks to her first, «Поверни гроші, або я все розповім», and she puts the money back; or the friendship, but the law, so he tells the boss and she is fired. «Чи Оля досі працює в магазині?» is «так» as often as «ні». The cards of area `ethics` but cheating say these words in primes |
| `choice` | **20**: be free, can (go to the park or the cinema), like more (prefer), see the rain, choose, watch (a comedy), order (the boss's «you must»), not want, be afraid of being fired, go in to work, call, promise, say no (disobey), get angry, obey (a sign), think, swim, get into the water anyway, understand, look for a job (and a boss, a «no swimming» sign, a current, two job offers and a daughter in lines and quotes) | 4 | being free, being told and made to do a thing, a rule obeyed or not, and a choice between two things — and the text says the reason, so «why» is answered by it. On Saturday she is free: she does not have to go to work, and nobody tells her what to do; she can go to the park or to the cinema and likes the park more. Half the time she sees that it is raining and chooses the cinema; half the time she chooses the park for the liking. He is going to visit his parents on Saturday, and on Friday the boss — a man or a woman, called by the word — tells him «У суботу ти мусиш вийти на роботу»; he does not want to. Half the time he is afraid of being fired, so he goes in to work (made to) and calls his parents in the evening; half the time he has already promised his parents, so he says «Ні, у суботу я не вийду» (disobeys), the boss is angry with him, and he goes to his parents. A sign by a lake says «Купатися заборонено» and he really wants to swim: half the time he thinks it must be dangerous and goes to another beach (obeys); half the time he gets into the water anyway, the current carries him off, he barely swims back and now understands why swimming there is forbidden. Of two jobs, one in the centre that pays more and one near home, he takes the one near home to be closer to his little daughter, or the one in the centre to save up for a car: «Чи працює Тарас біля дому?» is «так» as often as «ні». The cards of area `choice` say these words in primes |

```bash
python -m nsm --packs base,belief --n 100     # two packs only
python -m nsm --n 100                         # all of them
```

## One calendar's scenario

`langs: [pl]` tells a scenario in those
languages only: Wigilia is a Polish evening, Thanksgiving an American
dinner, Nikolaustag a German morning, the galette des rois a French
cake. Elsewhere it is not drawn, and the audit does not ask other
languages for its words.

`children: true` says a scenario's people are children when no parent
is among them to show it (the shoes of la noche de Reyes, the boots of
Nikolaustag, le réveillon): their names are never said in an adult way,
with a title or a bare surname (`core/names.py`, `context`).

## A man and a woman

`genders` gives the people of a scenario a gender: `m`, `f`, or another
person's key for the other gender than theirs. The `couple` pack writes
`genders: {B: A}`, so a couple is a man and a woman whichever of them
asks. A name's gender comes from its place in `names.yaml` (an even
index is a man's), which `nsm.audit` checks.

## A step's own cause

`because:` on a step overrides the action's: the
same gift answers «Чому?» with the birthday in one scenario and with the
name day in another.

## A deed as the cause

Without a declared `because`, "why" a consequence (`link: so`) holds
is the sentence before it. Pack `tasks` uses this to make the mistake
the answer: she went out without the jacket, so was cold.

```text
Була зима. Надворі було холодно. У Мілени була куртка. Вона хотіла
погуляти й вийшла надвір без куртки, тож їй було холодно. Але вона
гуляла далі без куртки.
> Можеш пояснити, чому Мілені було холодно?
< Бо Мілена вийшла надвір без куртки.
> Підкажи, чи правда, що Мілені тепло.
< Ні.
```

## Composition

A scenario may declare `after: <other scenario>`: the
end of that one becomes the start of this one, the participants are
shared, and an opening that has already been said is not repeated.
Existing parts give longer stories without a single new word.

## A third participant

Roles in a scenario are arbitrary, so
`people: [A, B, C]` opens up a witness, a messenger, and someone to turn
to after a refusal.

## Belief versus reality

A scenario with a false belief gets its own
question: the text says "Olena thought the thing was in this house", and
the question checks whether that was really so — "Is it true that the
thing is in this house? — No." This pair is what separates tracking the
state of the world from tracking someone's belief about it. Where
someone took it, a second question asks who has it: the one who took it
or, half the time, the one who thinks it still lies there, the two
questions in either order, so neither the place they thought of nor the
first question gives the answer away. "Where is it" is not asked when a
"yes" has said the same. A story keeps four questions at most, one of
each kind first, so the two yes-no questions rarely stay together:

```text
Cory had a phone that Kurtis Hoekstra really wanted. Cory left it at
home. He went away. Kurtis took the phone. After Cory came back, he
thought that the phone was still at home. He looked for it there, but he
did not find it. He was very surprised and sad. Kurtis told him where
the phone was. Cory now knew where it was.
> Can you say where the phone is?
< Kurtis has it.
...
> Is it really true that the phone is at home?
< No.
```

## False belief

The `places` pack gives what the corpus is built for:
a person puts a thing down and leaves, another takes it, the first comes
back and looks where they left it. The model has to track not only the
world but also **whose picture of it is outdated** — without any lie,
by the order of events alone. "Leave" needs no word of its own: it is a
motion verb plus "from here".

## Branches

`vary` switches a fact on at random, or several at once
(`on: [[wants, B, Y], [wants, C, X]]`: who wants what swaps as a whole),
or only off (`off: [recovers, A]`), and a step whose precondition then
fails does not happen. A step, like an opening line, may also name the
fact it needs (`when: [from, C1]`). One scenario gives several
different texts without new words.

Two branches are still only two plots, and a pack scene with fixed
things, a wallet or a ladder, says little else. A line the grammar
tells in two ways (a list of templates) adds a plot without a new
step: the lake or the river, «Ти чесна людина» or «Таких людей, як ти,
мало», the conscience or the shame. The answers tell a line as the text
did (`_told_as`): «Чому Марічка віддала гаманець? — Бо Марічці стало дуже
соромно». A variant that repeats a word of the line before is never
drawn (`template_for`), so «Тож дочекався зеленого світла. На зелене…»
can't happen. With names and pronouns folded, `peer_pressure` gives 16
English texts in 100 records instead of 2.

A branch also keeps the answers from being guessed: in `false_belief`
the other one is far away half the time and takes nothing, so «Is it
true that the pear is at home?» is «yes» as often as «no», and only the
sentence that says who took it tells them apart. A need of the body
stays where nothing takes it away: a child with nothing to drink is
thirsty at the end, one who took a pill is not yet well
(`nsm.guess`, [questions.md](questions.md#guessing-without-the-text)).

Each branch asks "why" of its own step, so that question alone tells
the branch and its answer: «Чому Оля віддала гаманець із грошима й
попросила вибачення?» is always answered by her conscience. `asks:` names
a step one branch takes, and every branch asks whether it was taken:
«Чи залишила Оля гроші собі?» is «так» where she kept the money and
«ні» where she gave the wallet back at once. The step is chosen so that
«ні» is true in the other branch: `swim_sign` asks whether he went to
another beach, not whether he got into the water anyway. Eleven
scenarios of `choice`, `couple`, `ethics` and `social` have it; the
others there ask a state the branches leave apart: «Чи сердиться Оля на
Тараса?».

## Goals

A scenario may give a `goal` instead of `steps`: facts the
story must end with (`goal: [[at, X, B]]`, B has the thing). `one_of`
draws one of several starts (the thing is with A, or it lies up high),
`vary` adds obstacles (B is far away, A is not kind, A has a friend),
and `nsm/core/goals.py` searches the actions named in `needs`
breadth-first for the shortest plot from that start to the goal.
Equally short plots come out in turn, so a refusal is followed by «Віктор думав і
думав» one time and by a friend's «Дай йому…» another. The
opening says only what the plot turns on: no «Анастасія була добра»
when nobody asks Anastasiia for anything. `get_it` gives 12 plot
shapes, from two steps (asked, given) to eight; this one has six:

```text
Книжка була високо. Реймонд не був добрий. Він був близько. Велі дуже
хотів книжку, однак не міг дістати її. Він сумував. Сказав Реймондові:
«Дай мені, будь ласка, книжку». Реймонд міг дістати її. Хоча Реймонд
узяв її, він не дав Велі книжки. Велі засмутився. Потім Реймонд довго
думав, через це дав Велі книжку. Велі радів.
```

The search knows facts, not amounts, so counting scenarios keep their
fixed steps. `nsm.validate` checks that every start a goal scenario can
draw has a plot, and that no plot has a dead step.

## Needs of the body

Hungry, thirsty, tired and cold are facts of
the world like `wants`; each is a `state` record of its pack, as are
the other states asked this way (ill, unable, a pet hungry, angry at someone, jealous,
pregnant, ashamed, not knowing the truth, relying on someone, having a habit). An opening line says one, an
action brings it (ran for a long time → tired) or takes it away
(drank, slept, put on a sweater). «Is it true that she is thirsty»
asks about a need the text has said and is answered from the world at
the end, so the answer holds when the text leaves «now she was not
thirsty» unsaid. The `day` pack puts the same needs into the day's
routine:

```text
У Рудольфа був светр. Уранці він прокинувся. Оскільки йому було холодно,
він одягнув светр. Тепер йому було тепло. Потім він поснідав.
...
> З якої причини Рудольф одягнув светр?
< Бо Рудольфові було холодно.
> Правда, що Рудольфові холодно?
< Ні.
```

A need is also a motive. A step may name its own cause (`because:` in
the scenario), so a gift to someone hungry is given for the hunger —
«Чому дідусь дав Оксані грушу? — Бо Оксана була голодна» — and a refusal
for the owner's own need or wish, said by a line that echoes the
other's: «Тарас теж був голодний», «Оксані теж було холодно», «Тарас
теж хотів його». The trait «(не) був добрий» is left to the stories
with nothing else behind the act: a trade, a loan, a broken promise.
