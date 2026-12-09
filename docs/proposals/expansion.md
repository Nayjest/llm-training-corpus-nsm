# Proposal: leveled, cross-linked circles around the NSM core

Status: **accepted** (decisions in §10). It describes how to grow the
corpus past the current scene world without losing two properties:
every text is closed over the words below it, and every word is used
densely. Work goes in the steps of §9, one pull request each.

## 1. Where we are

| | now |
|---|---|
| packs / scenarios | 19 / 64: possession, search, belief, hearing, space, time of day, counting, kinds, colour and size |
| things | 29 objects in 5 classes (thing, food, container, furniture, home) |
| uk lexicon | 93 primes, 18 molecules (layers 1–2), 83 function words, 13 names |
| word forms in a release | en 235, es 229, pl 338, uk 420 |
| primes the uk release never says | KIND, THE SAME, SOME, DON'T WANT, THERE IS, (IS) MINE, DIE, A SHORT TIME, FOR SOME TIME, MOMENT, ABOVE, SIDE, MAYBE; MUCH, TOUCH, PART, MOVE, LIVE, LITTLE under 10 uses each |

The scene world is dense but small. People own, give, hide, look for
and count a few things at home. There is no body, weather, calendar or
family. Talk goes no further than requests, and there are only two
feelings: good and bad.

## 2. The unit: a concept card

Every meaning beyond the primes gets one card in
`nsm/concepts/<area>.yaml`; the file is its area. The card is
language-neutral; the words for it live with each language, as objects
and molecules do now. `world.yaml` says which primes and cards each
world id (predicate, object, trait, link, question) puts into a text.
Implemented in step 1: [docs/concepts.md](../concepts.md).

```yaml
- id: food
  lexicon: [їжа]
  explication:            # NSM English; {id} marks a molecule, a card of its own
    - something of one kind
    - people {eat} it
    - if someone does not {eat} for a long time, this someone cannot live
```

**The explication is the dependency list.** The molecules in braces are
what the concept needs. Every other word must be an English exponent of
a prime or a function word, so the explication is checked the way the
Ukrainian closure check reads a text. There is no hand-written `needs`
list that could drift from the definition.

**The level is computed, never written by hand.** A prime is level 0. A
concept is one more than the highest level among its molecules. A tool
builds the graph from the cards, assigns the levels, and fails on a
cycle, on a molecule without a card, or on a word outside the primes.
Packs and records declare no level either: a scenario's level is the
highest level of what its scenes say. So:
- a scenario about snowmen cannot ship before `snow`;
- `snow` cannot come before `water` and `cold`;
- adding a molecule to an explication can move a whole branch up a
  level, and the audit shows it.

The Ukrainian lexicon (`nsm/lexicon`) sets its 18 molecule layers by
hand. A card that names its Ukrainian lemma (`lexicon: їжа`) is checked
against it: the computed level must equal the lexicon's layer.

A card may give a draft list of molecules (`needs`) instead of an
explication; it is then *planned*. That is enough to place the plan on
the picture (§5). The explication comes with the scenarios that use the
concept: a test fails when the scenes say a concept that has only a
draft.

## 3. Levels and areas

Two separate dimensions organise the cards:
- the **level** is how deep a meaning sits: computed, as above;
- the **area** is what it is about: body, food, family, the sky.

An area spans several levels. *Hungry* sits low and *a cook* high, but
both belong to food. A circle in the plan below is a target: the basic
subset of each area first, the advanced one later. The levels its
concepts actually get come out of the graph.

| Circle | Areas (basic subset) |
|---|---|
| **0** | primes, function words, names — exists |
| **1** scene | the 29 things, home, possession, search, request, good / bad feeling — exists |
| **2** the person | the body and its parts; needs: hungry, thirsty, tired, cold, warm, ill; daily acts: wake, wash, eat, drink, dress, sleep; named feelings: glad, sad, angry, afraid, surprised, bored; greetings and small talk; day and night, sun, rain, snow; pets |
| **3** the people around | family roles, friends, a group of children, roles in a group; basic professions (teacher, doctor, cook, seller, driver) and what each does for others; the day's routine and the week; turns, sharing, fairness; must / may / not allowed; promise (exists as `deal`), help, thank, sorry |
| **4** cycles and the world | week, month, year, seasons; the life cycle of plants, animals and people (born, grow, old, die); the sky at 3rd-grade level (the sun gives light and warmth, the Earth turns — day and night; the Moon; stars); water, ice, steam (melt, freeze, boil); money, buying, work; holidays |
| **5** school basics | each subject at the lowest level its needs allow, §3.1: language and mathematics need little beyond words and counting, history and computers need the calendar and the wider world |
| **6** adult life | love and partnership (step 22): attraction, a date, a quarrel and making up, trust and jealousy, consent, marrying, pregnancy and sex, said plainly; behaviour, choice and morality follow (steps 23–25) |

### 3.1 School basics, at their lowest level

Each subject gets the smallest subset that still says something true,
and each is tied to the everyday areas it grows from. Everyday language
is not a subject of its own: it belongs to circle 2, with greetings.

| Subject | Basic subset | Tied to |
|---|---|---|
| everyday language (circle 2) | yes / no, please, thank you, sorry, hello / bye, let's, OK; asking for things and help; refusing politely | greetings, requests, group talk |
| language | sound, letter, word, sentence, question; a word names a thing or says what someone does; one and many (`pl` forms we already have); a rhyme | definitions (they are about words), names, the four languages |
| mathematics | numbers to 100, then 1000; add and take away beyond 10; times and divide as equal groups; half and a quarter (PART); more / less / the same; even and odd; circle, square, triangle; long, heavy; the clock | counting, sharing, shopping, the calendar, the body (two hands, ten fingers) |
| physics, to 3rd grade | things fall down; heavy and light; push and pull make things move; hot and cold; light and shadow; sound comes from things that move; some things float, some sink | water and its states, the sky, play, the body (hear, see, touch) |
| science | living and not living; what plants and animals need (water, food, light, air); the senses; materials (wood, stone, metal, glass, paper) and what they are good for | life cycle, animals, food, the body, physics |
| geography | home, street, village, town, country, the Earth; sea, river, lake, mountain, forest, field; a map; north, south, east, west; countries speak languages (the four of the corpus) | the sky (the Earth), seasons, holidays, the languages |
| history | long ago and now; grandparents' childhood; people once lived without electric light, cars, phones; old things tell how people lived; one's country has a long past | the life cycle, family, the calendar (years), computers (what is new) |
| computer, internet, Python | a computer does what a program says; a program is words of a special kind, read one after another; the internet lets computers far apart send words and pictures; Python basics: `print`, numbers and text, a variable, `if`, `for`, a function | language (words, sentences), mathematics, the clock, history |

Python records are checked by running them: the generator writes a
short program and a question about what it prints, and the answer is
the real output. Keywords stay English; names, strings and comments are
in the record's language, as Python allows:

```text
кошики = 3
груші = 4
print(кошики * груші)
> Що надрукує програма?
< 12
```

**Choosing words inside an area.**
- Candidates come from the A1 list «1001 слово» (Бородін, Туркевич;
  48 topics). A TSV copy exists in the `tiny_ua` project.
- They are ranked by frequency in a local copy of the UberText 2.0
  corpus.
- Then they are trimmed by use. An area's scenarios are written first;
  a concept they say fewer than *k* times (k ≈ 50 renders) is dropped,
  and so is one that a lower-level paraphrase can replace.

The ranking is made once, for Ukrainian. Concepts are language-neutral,
so en, es and pl take the same set.

## 4. Coupling: no islands

Each circle must be tied to its neighbours, not form a vocabulary
island. Two rules, checked by an audit:

- **Every concept is said by scenarios of at least two packs.** `snow`
  must appear in a weather scenario and in a play, clothes or feelings
  one.
- **Every area shares scenarios with at least two other areas that
  enter at the same or a lower level.** An area enters the graph at the
  level of its lowest concept, so it is held from below, not only by
  areas that come after it.

The audit prints an area × area matrix of shared scenarios and flags
empty rows. A new scenario is judged by how many cells it fills.
Two examples:
- *cold morning*: season → weather → clothes → feeling → routine;
- *the cat is hungry*: animal → need → food → duty → feeling.

The same audit counts records per level. A level with few records or a
concept said rarely is a gap to fill, not a reason to add more on top.

## 5. Pictures in the documentation

The circles are drawn from the cards by a script, not by hand, and a
test fails when a drawing is out of date:
- **levels × areas** — rings are levels, sectors are areas, a dot is a
  concept; filled if scenarios say it, hollow if planned;
- **coupling** — the area × area matrix as a heat map, so islands show
  as empty rows;
- **tables** of areas with their level ranges, cards and scenes per
  level, and the foundation gaps. A graph of area dependencies was
  tried and dropped: areas need each other both ways (food needs
  plants, a garden needs a home, a kitchen needs food), so at the area
  level it is a tangle of 99 edges; the dependencies are a DAG only
  between cards, which the rings show.

## 6. What the world model needs

- **Inner state as facts.** The world already has `wants`, `knows`,
  `believes` and two feelings. Add named moods and bodily states
  (`tired`, `hungry`, `cold`), each with causes: actions and rules that
  add and remove them. "Why is Ola sad?" then has an answer read from
  the state, as "why" questions do now.
- **Rules.** A small set of general facts the simulator applies and the
  explanation texts state: winter → cold; cold + water → ice; night →
  dark → sleep; hungry + eat → not hungry. "Why" can then follow a chain
  ("Why is there ice? — Because it is cold. — Why is it cold? — Because
  it is winter.").
- **Time beyond morning and evening.** Parts of the day already anchor
  steps (`link: morning`). Extend this to days of the week and seasons as
  scene context, and to routines: an ordered list of steps with time
  anchors, reused by many scenarios.
- **Groups.** Facts about a set of people: who is in the game, who
  agrees with a proposal, the group's mood. Utterances change them.

## 7. New record forms

**Dialogue.** Every utterance is an action with preconditions and
effects, like any step: `greet`, `ask_how`, `tell_state`, `ask_why`,
`explain`, `comfort`, `invite`, `propose`, `agree`, `object`,
`take_side`, `apologize`, `forgive`, `thank`. One scene is told in one
of the classic layouts, drawn per record:

| Layout | uk example |
|---|---|
| script lines | Оля: Привіт, Тарасе! Як справи? |
| play, with a stage direction for the inner state | Тарас (сумно): Погано. |
| dashes inside narration (uk, pl, es) | — Погано, — сказав Тарас. — Я загубив м'яч. |
| quotation marks inside narration | «Де ти його залишив?» — спитала Оля. |
| reported speech | Оля спитала, де він його залишив. |
| chat log | [08:15] Оля: Ходімо шукати разом. |

Punctuation follows each language: en "…," said Ola; es «—Hola —dijo
Olia.»; pl „…" – powiedziała Ola. Questions read the state, as now:

```text
Оля: Привіт, Тарасе! Як справи?
Тарас: Погано. Я загубив м'яч.
Оля: Де ти його залишив?
Тарас: Під лавкою. Але там його немає.
Оля: Ходімо шукати разом.
> Чому Тарасові погано?
< Бо він загубив м'яч.
```

Implemented in step 2 as the `talk` record (`nsm/core/talk.py`, README
§5), in all six layouts and four languages. It is simpler than the
above: the acts (`hello`, `how_are_you`, `sorry`, `thanks`…) follow a
fixed order over a scene that ends in a feeling, and only the cause
comes from the world model. Acts with preconditions and effects were
to come with the group dialogues of step 5; they came simpler there too.

**Group dialogue.** Three or four children and one proposal ("let's
play ball"). Each line moves the group state:
- one agrees, one objects, a third takes a side;
- someone left out is invited back;
- a compromise is reached, or a child leaves.

The questions ask about the dynamics: "Who agreed first?", "Who changed
their mind, and why?", "Why did Marta leave?".

Implemented in step 5 as a fourth kind of talk (`nsm/core/group.py`):
five shapes, each a fixed order of acts with the children and the games
drawn, rather than acts with preconditions and effects. The questions
read who said what, and `nsm.validate` replays the lines to check them.

**Explanation.** Short generic texts in the present tense, generated
from the rules of §6, not written by hand:

```text
Взимку холодно. Коли холодно, вода стає льодом. Навесні тепло, і лід тане.
> Чому взимку на річці лід?
< Бо взимку холодно, і вода стає льодом.
```

Implemented in step 7 as the `explain` record (`nsm/core/explain.py`):
twelve rules (winter, spring, summer, night and day to cold, warm, dark and
light; those to water turning into ice, ice melting, warm clothes,
plants growing, seeing well or badly, the stars), a chain and a
contrast per record. The simulator does not apply the rules yet.

**Definition.** For each concept: its explication plus one scenario that
shows it. This exists for Ukrainian (`defrule`, `define`) and extends to
all four languages through the cards.

## 8. The missing primes, placed

| Prime | Where it becomes natural |
|---|---|
| SOME, MUCH, LITTLE | food and drink amounts in routines; "some of the children agreed" |
| THE SAME | routines ("the same as yesterday"), "the same ball" in group play |
| MAYBE | dialogues: «Може, він удома?» |
| DON'T WANT | dialogue refusals and group objections |
| (IS) MINE | «Це мій м'яч» — ownership disputes in groups |
| MOMENT, A SHORT TIME, FOR SOME TIME | routines and waiting: «за мить», «недовго», «якийсь час» |
| ABOVE, SIDE | sky («сонце над нами»), places («збоку від дому») |
| LIVE, DIE | the life cycle: plants, animals, people |
| KIND | definitions: «зима — це така частина року», «кіт — це така тварина» |
| THERE IS, TOUCH, PART, MOVE | sky and nature; the body and its parts; halves and quarters in mathematics; push and pull in physics; play |

## 9. Order of work

Each step is one PR with the usual checks:
- `nsm.validate` matrix, `nsm.audit`, `closure`, `defrule`, explorer tests;
- a render comparison and a release diff, now local since #34 and #36.

The steps:

1. **Tooling.** Concept cards for what exists and planned cards for the
   circles above. Computed levels, the coupling audit, the pictures of
   §5. No new texts.
2. **Greetings, everyday language and inner state.** "Hi — how are
   you — what happened" dialogues in all the layouts of §7, named
   feelings with causes. *Done:* the `talk` record; glad, sad, angry (a
   broken promise) and surprised (every false-belief search) with their
   causes, in the stories and the talks; apologies (apologize, forgive)
   and requests (please, agree, disagree with DON'T WANT) as two more
   kinds of talk.
3. **Language and mathematics basics.** They need little beyond words
   and counting, so they come early and give later areas numbers,
   halves and the clock. *Done:* numbers to 100 in the
   `arithmetic` records — add and take away past ten, more and less,
   the times table and its divisions, a half and a quarter, even and
   odd — with cards for each, and `share_half` in the counting pack,
   which ties halves to possession and food; the `clock` record (hours
   later and earlier on a twelve-hour dial, half an hour on, hours
   between), with cards for `hour` and `clock`; the `words` record
   (letters, one and many, thing or action, the words of a sentence, a
   question or not), with cards for `letter`, `sentence` and
   `question`.
4. **Body, needs, the day's routine.** *Done:* the `needs` pack —
   hunger, thirst, tiredness and cold as facts of the world, what
   brings them (running) and what takes them away (eating up,
   drinking, sleeping, putting on warm clothes), with drinks and
   clothes as new things; «is it true that she is thirsty» is read
   from the world at the end, said or not. The `day` pack — the
   morning and the evening in order, a morning that begins hungry
   or cold; «the next morning» as the part of the day after the
   evening. Cards for thirsty, tired, run, juice, breakfast, dinner
   and the clothes. Left for later: the routine on the clock («о
   сьомій»), which would tie the `clock` record to the day.
5. **Group dialogues** with group dynamics. *Done:* the group talk, a
   fourth kind of `talk` (`nsm/core/group.py`): three or four children
   choose a game — ball, dolls, hide-and-seek — in five shapes. All
   agree; one does not want the game and gives in when all the others
   want it; one goes home instead; someone proposes both, one after
   the other, when one or two want the other game; or the group sees
   a child standing alone and calls them in. The questions ask who
   proposed, who agreed first, who did not want it, who also wanted
   the other game, who proposed both, who was alone and who called
   them, why she changed her mind, why he went home, whether all the
   children played; `nsm.validate` replays the lines to check each
   answer. A word about several children agrees with all of them
   (`{A:key:group}`: «wyszli», «wyszły»; «nosotros», «nosotras»).
   Cards for game, hide-and-seek, invite and change_mind; play,
   together and invite are said now. Left for later: SOME («some of
   the children agreed») and (IS) MINE in a dispute over a ball.
6. **Family, friends, professions, duties, rules.** *Done:*
   the `family` pack. Mother, father, grandmother and grandfather
   are people of the scene called by their role word as a name
   («Бабуся дала Софії хліб», "Grandpa thanked Anna"), in every
   case a name has; brother and sister as a stated relation
   («Оксана — сестра Софії») with a "who is her sister" question.
   Four scenarios — a visit to a grandparent, a gift to one, two
   sisters sharing what a parent gave, a parent waking a child — and
   four scenarios of other packs cast a parent or a grandparent as
   the adult in some of their scenes. Cards for mother, father,
   brother, sister, grandmother and grandfather. The `work` pack: a
   doctor, a teacher, a cook and a driver, each with a man's and a
   woman's word, and what each does for someone — the doctor makes an
   ill child well («Скоро він одужав»), the teacher teaches a child to
   read, write, count or draw, the cook makes soup for a hungry child,
   the driver takes a child to a grandparent. Being ill and being able
   to read are states read from the world at the end, like a need
   («Чи правда, що Софія вміє писати? — Так»). Cards for the four
   kinds of work, ill, examine, pill, get well, teach, cook, soup, car
   and drive. The seller came with money (step 8). The `rules` pack: a
   grown-up says a rule in quotes — you may not take other people's
   things without asking, wash your hands before you eat, put your
   toys away — and the child acts by it; "why" is answered by the
   rule, and the rule is asked as a rule, as said or the other way
   round («Чи правда, що можна брати чужі речі без дозволу? — Ні»).
   One may ask whether one may: «Можна мені сливу?» — «Можна, але
   спочатку повечеряй». Cards for must, allowed, rule and give back.
   Left for later: turns («по черзі») and fairness.
7. **Week, month, year, seasons, weather, sky**, with explanation texts.
   *Done:* the `calendar` record (`nsm/core/calendar.py`), one
   pass like the clock, in all four languages: the day after, before,
   tomorrow, yesterday and two to six days on; the month after and
   before; the season of a month, the months of a season, the season
   after and before; how many days, months and seasons. Cards for
   week, month, year, season, the four seasons, today, yesterday and
   tomorrow; each season by its own weather, so they all sit one level
   above `season`. The `explain` record (`nsm/core/explain.py`):
   general rules in the present — a time brings a state, a state an
   effect («Взимку холодно. Коли холодно, вода стає льодом») — with a
   two-rule "why", an "is it true" read from the rules and the
   opposites, and a "when". Cards for ice, freeze, melt, light and
   star. The `weather` pack: the season and the weather in the
   opening lines, and what they make a child do — dress warmly for a
   walk in the frost, get thirsty playing in the heat, stay at home in
   the rain; "why" is answered by the weather or by the grown-up's
   words, and the season is asked as a law («Чи правда, що взимку
   тепло? — Ні»). Cards for rain and hot. Left for later: the sun
   and clouds in stories, and the simulator applying the `explain`
   rules to them.
8. **The life cycle, water and its states, animals and care; physics
   and science basics**; holidays.
   *Done so far:* the `animals` pack. A pet is an object of the class
   `animal` (cat, dog) in a role of its own, `animal`, so no person's
   role is ever filled by it; it eats food of its own class, `feed`
   (fish, meat). It gets hungry and meows, wants a walk and barks;
   the child feeds it, unasked or told to by a grown-up, or takes the
   dog out, dressing warmly first in the frost (the `weather`
   lines). Its hunger is asked at the end like a person's need. Cards
   for cat, dog, fish, meat, feed and sound.
   The `life` pack: a grandparent who was very old dies, the child
   is very sad, and a parent says «Ми завжди пам'ятатимемо дідуся»
   (decision 4); a child plants a seed (an object of its own class,
   `seed`) and waters it, so a flower of some colour grows out of
   it. Cards for old, love, remember and seed are explicated.
   The `matter` pack, water and its states: an icicle or a snowball
   brought home melts in the warm, a puddle freezes on a very cold
   night, water boils in a kettle or a pot and steam comes out. A
   grown-up says the rule — «Коли тепло, лід і сніг тануть», «Коли
   холодно, вода стає льодом», «Обережно, чайник гарячий!» — and it
   is asked as a law, as in the `rules` pack. Cards for boil and
   steam are explicated.
   The `physics` pack: a glass (a jar, a bottle) a child drops falls
   on the floor and breaks; by the river a child lifts a heavy pebble,
   throws it into the water and it sinks, then a light stick or twig
   that floats. The grown-up's rule — «Скло легко б'ється», «Камінь
   тоне, а дерево плаває» — is asked as a law. Cards for break, fall,
   float, sink, heavy, glass, stone, wood, river and floor are
   explicated.
   Science basics are a record type, `science` (`core/science.py`),
   built like the explanation records. It says what is alive (a cat, a
   dog, a flower) and what is not (a ball, a cup, a key), with the rules
   that living things grow and need water. It also says what things are
   made of (wood, metal, glass) and what the material does: wood floats,
   metal sinks, glass breaks easily. It asks why, is it true, and what
   it is made of, and every answer follows from the text. The card for
   metal is explicated.
   Long and heavy, and the shapes, are a record type too, `measure`
   (`core/measure.py`). Three things are compared two facts at a time
   («Стіл важчий за стілець. Книжка легша за стілець»), in the order
   they have in life, and the answers go on from one comparison to the
   next: which is heavier of the two never compared, which is the
   lightest, is it true. A circle, a triangle and a square are said
   with their sides and corners. Cards for corner, circle, triangle
   and square are explicated; SIDE and THE SAME are said.
   The `shop` pack, money and buying: a child comes to a shop with
   some coins (an object of a class of its own, `money`) and wants to
   buy something, asks the seller how much it costs («Продавчиня
   сказала, що груша коштує три монети»), pays and the seller sells
   it. The price is the step's amount, below what the child has, so
   «Скільки монет у Тараса?» takes 5 − 3; "why did the seller sell
   it" is answered by the payment. The seller is a fifth kind of
   work, with a man's and a woman's word. Cards for money, coin, buy,
   sell, pay, price, shop and seller are explicated.
   Holidays are the pack `holidays` (decision 5). A birthday and the
   New Year are told in all four languages; each calendar's own are
   scenarios with `langs`, told in their language only: uk Святвечір
   (carols, and a sweet for them) and Великдень (a painted egg given
   to someone); pl Wigilia (the first star, then the wafer) and
   imieniny; es la noche de Reyes (a gift by the shoes in the
   morning); en Christmas (a present under the tree) and
   Thanksgiving. A step may name its own cause (`because`), so one
   gift is explained by the birthday or by the name day; midnight is a
   part of the day like the evening («Коли…? — Опівночі»). Whoever
   gives or greets is one of the family in some of the scenes only. Cards for
   holiday, gift, birthday, the New Year, Christmas, Easter, name
   day, Thanksgiving, the Three Kings, sing, song, carol, paint, shoe,
   midnight and share are explicated.
9. **Geography, history, computers and Python.** Split in three, the
   adult register first: the owner asked to drop the childish bias
   where simplicity does not serve the meaning.
   Computers and Python come first, as the `program` record
   (`core/program.py`): a short program, its names and strings in the
   record's language, from adult life — a price times a quantity, a
   bank balance, a speeding fine, a pass mark, a bill split evenly, the
   area of two rectangles, a list of a quarter's months. It is run with
   its lines and calls traced, and every answer is the run's: what it
   prints, why a branch is taken, how many times a line runs or a
   function is called, at which index a list holds a word. What it
   computes is answered from its domain. `nsm.validate` runs each
   program again from the text. Cards for computer, program, Python,
   variable, loop, function, list and work are explicated.
   Geography follows as the `geography` record (`core/geography.py`).
   It says real facts and asks what follows from them:
   - a city's continent and language, through whose capital it is;
   - which of three capitals lies farther north or east, from real
     coordinates, by going from one to the next;
   - which country a river flows through, through the capital on it,
     and where it flows into.

   It covers 14 countries on five continents and six rivers.
   `nsm.validate` checks every fact against the world and every answer
   against the facts. Cards for town, country, capital, sea, continent,
   the four directions and language are explicated.
   History follows as the `history` record (`core/history.py`). It says
   dated events and asks what follows from their years:
   - which of two events came first, how many years passed from one to
     another, which of three came last;
   - which of two events came before someone was born, how many years
     passed from the birth to a later event, whether a third came
     before it.

   It covers 17 events from 1492 to 2002: inventions, the ends of the
   world wars, independence and constitutions, the Moon landing, the
   fall of the Berlin Wall, euro cash. The word for years follows the
   CLDR plural category («53 роки», «21 lat»). `nsm.validate` checks
   every event's year and every answer against the years. Cards for
   history, war, independence, law, invent, airplane, medicine, space,
   wall, phone, internet, the Moon and being born are explicated.
10. **Documentation.** README as an overview, with cross-linked pages in
   `docs/`: datasets, scenario catalogue, rendering, questions, concepts
   and levels, languages, verification. Every example in the docs is
   checked against the datasets by a test. *Done:* the README keeps the
   why, the quick start, the layout, the record-type table and the
   status; nine pages in `docs/` take the rest (datasets, record types,
   scenarios and packs, world and questions, the catalogue, rendering,
   languages and the dictionary, concepts, verification), each with the
   same navigation line. `nsm/test_docs.py` checks every `text` example
   against the datasets, every `yaml` line against the sources, every
   `python` example by running it, and every link and anchor. The
   release writes its size and coverage tables into `docs/datasets.md`.

The owner added six areas on 2026-12-07, to follow step 10. Each comes
in all four languages, with concept cards placed by their computed
levels, a validator that recomputes every answer, an audit of the
forms, and adult vocabulary wherever a simpler register does not serve
the meaning.

11. **Definitions in every language.** *Done:* the `meaning` record
   (`core/meaning.py`). Every explicated concept card, 268 of them on
   levels 1 to 8, is asked two ways in each language: its word quoted,
   the definition answers; the definition said, the word answers.
   English says the card's own lines. Ukrainian, Spanish and Polish say
   them in `langs/<code>/definitions.yaml`, line for line, with the same
   molecules in braces. Outside braces a line says only the exponents of
   the primes and the function words the file lists. A record's layer is
   its card's level, so a definition names only words met before it.
   `nsm.audit` checks each language against the cards: every card, line
   for line, the same molecules, lower levels only, only the language's
   NSM, no two cards alike. `nsm.validate` reads every record back. The
   Ukrainian dictionary records stay alongside them.

The owner added more areas on 2026-12-08, and two retrospectives. Two
rules hold for all of them:
- **Prerequisites first.** An area's lower levels are filled with what
  its higher cards need before those cards are written.
- **Levels are computed.** A card's level comes from its explication
  and is checked against what the scenes say first.

12. **Retrospective 1.** Fresh agents, with no part in the work, review
   the design, the principles and samples of every record type in all
   four languages. They look for unnatural or childish phrasing, answers
   a reader could not get from the text, monotony across records, and
   gaps in the lower levels. What they find is fixed or planned before
   step 13.
   *Done:* five reviewers, findings and the order of fixes in
   [retrospective-1.md](retrospective-1.md).
13. **Presentation forms.** The same content said in more ways: a
   question before the text, a list, a table, a short dialogue, a
   summary, a title; language devices such as a rhetorical question, a
   contrast, a repetition for emphasis. Each form is a layout the
   realizer chooses, not new facts.
   *Titles, a question before the text, a list and a table done*
   (`core/forms.py`, [rendering.md](../rendering.md#presentation-forms)):
   a story's form is the scene's own draw, and `nsm.validate` reads each
   form back against the plain text. A list tells one step a line, so
   «what happened after that» is the next line; a table says who has
   what or what lies where at the beginning. *Language devices done*
   ([rendering.md](../rendering.md#language-devices)): a long act said
   twice, a question the story asks itself after a failed search, a
   fact said short after its opposite. *A summary and a short dialogue
   done* ([rendering.md](../rendering.md#presentation-forms)): a plain
   story may be retold in one sentence after the text, or said by its
   two people in two to four lines of direct speech, each telling only
   what they did; both are read back against the plain text.
14. **Letters, spelling and naming.** The alphabet in order, which
   letter comes before or after, vowels and consonants, spelling a word
   letter by letter, building a word from its letters. Naming: what
   something is called, giving a name, a name that says what a thing is
   for. *Letters and spelling done* in the word records
   (`core/words.py`): each language's alphabet, vowels and dictionary
   order are grammar data, and the validator reads every answer back
   from them. *What something is called* is the definition records'
   `name` shape (step 11). *A name that says what a thing is for done*
   in the word records: each language's `named_for` («цукорниця», "a
   sugar bowl"), the name shown to be made from its word by `nsm.audit`;
   the card `name` is explicated. *Giving a name done* in the pack
   `naming`: a child gives a pet a name of the language's own (grammar
   `pet_names`) and calls it by it; the validator replays the name
   against every line and answer that says it.
15. **Games and coordinates.** What a game is: rules, turns, a win. A
   grid with Cartesian coordinates: a point's (x, y), a move by so many
   steps, which point lies to the right or above. Tic-tac-toe
   positions: whose turn, whether someone has won, the winning move.
   The city chain (Міста): each city starts with the last letter of the
   one before; is a chain valid, which city can come next. A solver
   gives every answer.
   *Coordinates done* in the `grid` record (`core/grid.py`): three
   points said as numbers or drawn on a six-by-six grid; a point's
   coordinates, which point is at a place, which lies farther right,
   left, higher or lower, the steps between two in one row or column,
   where a moved point ends up. The validator reads the points back from
   the text. Cards for step, right, left, point, grid and coordinate are
   explicated.
   *Tic-tac-toe done* in the `game` record (`core/game.py`): a position
   a game reaches, drawn as the grid is and its squares named as its
   points; whose turn, whether that player wins at once and where, where
   to block, who won, how many moves, all by a solver that the validator
   runs again on the board read back from the text. The cards turn and
   win are explicated.
   *The city chain done* in the `game` record (`core/chain.py`): three
   to five cities of the language's own list, each from the last letter
   of the one before (a Ukrainian «ь» passed over, a Spanish accent the
   same vowel); whether the rules were kept, which city broke them, the
   next letter, which of three cities can come next, each by a solver
   that the validator runs again on the cities read back from the text.
16. **Tasks, mistakes and strategies.** A task with a goal, an attempt
   that fails and why, the right decision; giving in when the others
   want something else; a winning strategy in a small game (take one to
   three of several tokens, the last one wins), the winning move found
   by search.
   *Giving in done* in step 5: a group talk where one child goes along
   with what the others want (`core/group.py`, shape `give_in`).
   *The strategy done* in the `game` record (`core/pebbles.py`): two
   players take one to three pebbles in turn, the last one wins; how
   many are left, who moves, whether that one wins whatever the other
   does, with how many, who wins if nobody makes a mistake, who won,
   each by a search the validator runs again on the moves read back
   from the text.
   *Tasks done* in the pack `tasks`: a child jumps for a thing up high
   and cannot reach it, because it is high, then brings a chair or a
   box and stands on it (`reach_by_chair`); a child goes out into the
   frost without the hat and is cold because of it, then comes back
   home and puts it on (`cold_walk`). "Why" is answered by the reason
   the first way failed. Cards for stand and jump are explicated.
17. **Geometry and number.** In three parts:
   - **a. Shapes and angles.** Shapes drawn as ASCII on grids of 64×64,
     80×80 and 100×100: which shape it is, how many sides and corners,
     a right, sharp or wide angle, which of two is bigger, where a point
     lies.
     *Done* in the `shape` record (`core/shape.py`): a triangle, a
     square, a rectangle or a circle at any slope, its corners lettered,
     and a point P; which figure it is, how many sides or corners, a
     corner right, acute or obtuse, whether P is inside. Two or three
     rays from one point: each angle's kind, whether P is inside, which
     of two is bigger. The validator reads the letters back and draws
     the figure again. Cards for rectangle and the right, acute and
     obtuse angle are explicated.
   - **b. Powers and real numbers.** Squares, cubes and powers of ten,
     square roots, fractions and decimals on a number line, which of two
     is bigger.
     *Done* in the `numbers` record (`core/numbers.py`): powers, square
     and cube roots and between which whole numbers a root lies,
     fractions as decimals and back, a number line drawn in characters
     with two or three points on it; numbers written as each language's
     school writes them, every answer exact. The validator reads the
     numbers back from the questions and the points from the drawing.
     Cards for power, square root, fraction, decimal and number line are
     explicated.
   - **c. Pythagoras and trigonometry.** The sides of a right triangle,
     sine, cosine and tangent of the common angles, each answer computed.
     *Done* as three more kinds of `numbers`: `pythagoras` (a hypotenuse,
     a leg, a rectangle's diagonal, whether three sides make a right
     triangle), `trig` (the sine, cosine and tangent of the acute angles
     of a right triangle with whole sides), `angles` (the values at 0°,
     30°, 45°, 60°, 90°, which is greater, which acute angle has one).
     Cards for length, right triangle, hypotenuse, diagonal, sine,
     cosine, tangent and degree are explicated.
18. **Reasoning.** Deduction (all X are Y, this is an X), induction (from
   cases to a rule, and a case that breaks it), prediction (what will
   happen next in a scene, checked by running it), theory of mind (what
   someone thinks, who knows what, false beliefs beyond the box task),
   and synthesis: two facts joined into a new one.
   *Deduction done* in the `logic` record (`core/logic.py`): «everyone
   who…», «nobody who…», «some of those who…» and a fact about each of
   two or three named people, then what follows of a person or of
   everyone: yes, no, or «we don't know» where what is said decides
   neither. Two statements joined by their middle are the first step of
   synthesis: the syllogisms (everyone who p q, everyone or nobody who q
   r: of p and r). Each answer is exact over every world the record
   allows, and the validator reads the statements, the facts and the
   questions back from the text. Cards for learn, school and team are
   explicated.
   *Synthesis done* in the `relation` record (`core/relation.py`): facts
   of who was born before whom, then who was born earlier, first or
   last; facts of who is whose mother, father, brother or sister, then
   how two are related (a grandmother, an uncle, a cousin), never what
   one fact says. Each record is part of a whole order of births or a
   whole family, and every answer is true of the whole; the test checks
   births against every order the facts allow. Cards for son, daughter,
   grandson, granddaughter, uncle, aunt and cousin are explicated.
   *Induction done* in the `sequence` record (`core/sequence.py`): five
   numbers by one rule, then what comes next, at a later place or before
   the first, and the rule in words; six numbers with one that breaks
   the rule, then which and what it should be; letters of each
   language's alphabet a step apart; symbols repeating in groups. A
   rule of numbers is found by a search over eight families, and the
   test finds it again by algebra with no bounds.
   *Theory of mind done* in the `mind` record (`core/mind.py`): two or
   three people in a room, a thing put away and moved while some are
   out, one told where it is (sincerely or a lie); or a box from under
   candies that holds buttons, opened while some are out. Then where
   the thing is, where someone will look for it, whether they know,
   and where one thinks another will look: a belief about a belief. The
   rule of who sees and who is told is said first, so every answer is
   exact; the test finds each belief again from the last event that
   reached its holder. The card for room is explicated.
   *Prediction done* in the `predict` record (`core/predict.py`): a row
   of dominoes and one pushed, gears meshed in a machine and one turned
   (a ring of an odd number jams), a snail that climbs by day and
   slides by night, a lamp that shines colours in turn. Then what the
   scene comes to: how many fall and which last, which way a gear
   turns, how many days the snail needs (division alone is wrong for 49
   walls of 60), the lamp's colour in so many minutes. Each answer
   is found by running the scene step by step; the test finds it again
   by arithmetic. The cards for push, gear and minute are explicated.
19. **Wanting, goals and work.** Desires, goals and dreams, near and far;
   planning: the steps toward a goal in order, what is needed first.
   Building, cooking and crafts: which tool does which job (a hammer and
   nails, a saw and wood), a recipe's steps in order. Managing a piece
   of work: a plan, who does which part, a check at the end. Someone
   wants a result and does the work it takes, physical or mental; what
   keeps them going; a job done to the end.
   *Steps done* in the `steps` record (`core/steps.py`): eight jobs
   (soup, a birdhouse, a tree, breakfast, a letter, a shelf, a gift,
   pancakes), each a set of steps and what each step needs first. The
   steps are given in a shuffled order with what must come before what;
   then where one can start, what has to be done before a step, whether
   one step can come before another, what can be done now that some are
   done. Or someone wants a job done and has some tools: which tool a
   step takes, what a tool is for, whether a tool is needed. Or two
   share a job, each step so many minutes: when all is done, whether
   one will wait, who finishes first, how long one would take alone.
   Or two were to do a job and a third checks it at the end: what is
   left, whether one did their part, who was to do a step. The test
   finds each answer again by trying every order the steps can be done
   in, and runs a team's work minute by minute. The cards for tool,
   plan, wait and check are explicated.
   *Effort done* in pack `effort`: a child who cannot read (write,
   count, draw) wants to learn and practises for a long time, is not
   able yet, gets tired and wants to give up. Either they go on, because
   a grandparent says «Не здавайся! У тебе вийде» or because of the wish
   alone, and learn at last and are glad; or they stop and never learn.
   "Why did she go on?" is answered by the words or the wish, "why did
   he never learn?" by the stopping, and «Чи Оля вміє читати?» at the
   end is yes for a job done to the end and no for one given up. A
   clause with «so» no longer joins a sentence that has one already.
   A dream is a goal far away: a child dreams of healing people,
   teaching children or flying planes when grown up, asks what it
   takes, hears it takes many years of study, and starts now; "why" is
   the dream. The cards for practice, give up and dream are explicated.
20. **Estimation.** Rounding, estimating a sum, a price or a time, an
   order of magnitude, an estimate compared with the exact value; each
   answer checked by the arithmetic it stands for.
   *Done* in the `estimate` record (`core/estimate.py`): a number
   rounded to tens, hundreds or thousands, which round number it is
   nearer, the edge of what rounds to one (where the rule is said); a
   sum, a difference or a product estimated, whether someone's result
   can be right (the exact one or one ten times off), how far the
   estimate is from the exact value; three things picked in a shop,
   whether the money is enough, the change; a trip in three parts, when
   one gets there; which of four numbers, each ten times the one
   before, is nearest to a number, a product, the seconds in a day.
   Every estimate says its arithmetic, and the test and the validator
   work each equation out again from the text. The cards for round,
   estimate, second, bus and train are explicated, and so are hundred
   and thousand, which the records now say.
21. **People and communities.** A person's properties (age, work,
   skills, character); groups from a family and a team to a town and a
   country, their sizes and how long they last; hierarchies at work:
   who reports to whom, and who is above whom by going up the chain.
   *Started* in the `people` record (`core/people.py`): three people's
   works and ages, then who is the oldest, who is older and by how
   much, how old one will be or was, who does what a work does; four
   people and the languages they speak (a skill), then whether two
   can talk, who can help two who cannot; four people and where two
   of them live (one building, street, town or country), then whether
   two others live in one place, yes, no or unknown; one person in a
   town and two other groups, how long in each, how old and how big
   each is, then where there are more people, what they joined first,
   how old a group was then; six people at one company and who
   manages whom, then who manages someone directly or through others,
   who manages everyone, whether two have the same boss. Character is
   left to step 23, where behaviour shows it. The cards for young,
   age, building, street, company, choir and manage are explicated.
22. **Relationships, intimacy and sex.** Adult and educational, never
   explicit: liking someone, flirting, dating, love and partnership,
   consent, a quarrel and making up, trust and jealousy, the body and
   reproduction in plain terms, a family formed.
   *Done* with the area `couple`, circle 6: the cards for being
   attracted to someone, flirting, a date, a hug and a kiss, jealousy
   and trust, a quarrel and making up, consent, marrying, husband and
   wife, being pregnant and sex are explicated, each as plainly as a
   grown-up would tell a grown-up. Consent says that one does it only
   on a «yes», never on a «no» or on silence, and that a «yes» given
   before does not hold once the other no longer wants it. The pack
   `couple` tells five scenes of a man and a woman (either may ask):
   asking out and asking for a kiss, where a «no» is why one does not
   and the rule «no means no» is said and asked as a law; a quarrel
   over coming home late, a sorry and making up; jealousy that goes
   once one believes; a marriage, a pregnancy and a birth. Half of
   these stop short: the sorry not forgiven yet, the truth not
   believed, the child not born yet, so the state asked at the end is
   «yes» as often as «no». A sixth
   kind of people record, `couple`, gives a couple's years: the ages
   they met at, how many years later they married and had a child,
   then how old one was then, how many years passed between the two
   and which came first.
23. **Behaviour and its motives.** Scenes of more complex behaviour where
   the text gives the motive: helping for a reward or out of kindness,
   lying to avoid blame, keeping a promise at a cost. Social and
   psychological constructs said in NSM: fairness, reputation, shame and
   pride, habit, peer pressure, reciprocity.
   *Done* with the area `behaviour`, circle 6: the cards for a
   reward, kindness, blaming, punishing and praising, being ashamed and
   proud, a habit, a reputation, peer pressure, returning a favour and
   owning up are explicated, and so are the drafts promise and fair.
   The pack `motives` adds three scenes where «why» is answered by the
   motive: a heavy bag carried for a promised apple or out of kindness
   (and the apple then refused), a broken glass lied about for fear of
   the blame and then owned up to for the shame or kept silent, and a
   promise to help kept at the cost of a football game or broken for it.
   The states they end in (ashamed, knows the truth, can rely on) are
   asked back «так» as often as «ні».
   The pack `social` adds four scenes where what others did, think or
   will think moves someone: a favour returned because she once helped
   him move house, or refused for the tiredness, and then she is hurt;
   friends calling him across on red, and he runs for fear of seeming
   afraid or waits because it is dangerous (asked back as a law); a
   ladder lent to one known to give things back and refused to one known
   not to; a month of morning runs that makes a habit and a pride, or a
   week that does not. Lend, rest and understand, which the scenes say,
   are explicated.
24. **Freedom, obedience and choice.** Being free to do something,
   obeying a rule or a person and why, being made to do something,
   choosing between options and the reasons for a choice.
   *Done* with the area `choice`, circle 6: the cards for being free,
   ordering, obeying and disobeying, forcing someone, choosing,
   preferring and a reason are explicated. Obeying and disobeying stand
   on the card `rule`, being free and ordering on `must`.
   The pack `choice` adds four scenes that say these words: a free
   Saturday that ends at the cinema because it rains or in the park
   because she likes it more; a boss — a new role, a man or a woman,
   with its card — ordering Saturday work, and he goes in for fear of
   being fired or says no because he promised his parents, and the boss
   is angry; a «no swimming» sign obeyed because it must be dangerous,
   or not because he wants to swim, until the current teaches him why;
   two jobs, near home for a little daughter or in the centre to save up
   for a car, and «does he work near home?» asked back «так» as often
   as «ні». The boss, the parents and a lake, which the scenes say, are
   explicated.
25. **Morality and ethics.** Good and bad deeds and why people call them
   so, a duty against a wish, honesty, harm, fairness between people, a
   dilemma with the reasons on each side.
   *Done* with the area `ethics`, circle 6: the cards for being
   honest, stealing, cheating, doing harm, conscience, deserving, being
   greedy and a dilemma are explicated. A duty against a wish stands on
   the card `duty` of `rules`, planned until now and explicated here;
   fairness between people on `fair` of `group`.
   The pack `ethics` adds four scenes that say these words: a found
   wallet given back because keeping it would be stealing, or kept
   until the conscience speaks and then given back with an apology; a
   doctor called to the hospital on a party evening, who goes because
   helping the sick is a doctor's duty, or to the party because he
   wants to and leaves it for the hospital; the pay for picking apples
   shared fairly with the friend who picked more, or taken greedily and
   given back after «Це несправедливо!»; and a friend seen taking money
   from the till — a dilemma with the reasons on each side, where the
   reason said last is the one acted on: he talks to her first, or tells
   the boss and she is fired, and «does she still work at the shop?» is
   asked back «так» as often as «ні». English questions now put every
   verb joined to the asked one by «and» in its base form: «Why did Tom
   track down Anna and return the wallet to her?», not «and returned».
26. **Figurative language.** Comparison (as … as, like), imagery,
   metaphor and personification, said and then explained in plain
   words: what the image means, and why the comparison fits.
   *Done* with the area `figurative`, circle 5: the cards for comparing, a
   comparison, a metaphor, a personification, an image and exaggerating
   are explicated, and so is the mountain, planned until now. A
   comparison and a metaphor stand on comparing; a metaphor is a
   comparison without the word «як». A word named in a definition, «the
   word “like”», keeps its small letter: only a quote that opens speech
   starts with a capital.
   The record type `figure` says a figure of speech and asks what it
   means in plain words, why the image fits, a yes-no about what it
   means (asked the other way as often) and what kind of figure it is,
   with the sign: a thing as heavy as a stone or as black as night;
   someone who swam like a fish; a mountain of books on the table and
   a sea of flowers in the field; the kettle that sang, the sun that
   smiled, the house that slept; and «Я тобі тисячу разів казала!»,
   an exaggeration. The mountain is said by the metaphor, not by "as
   high as a mountain": a comparison by height would need a high thing
   in every scene. The records also say soft and field, explicated
   here.
27. **Retrospective 2.** Like step 12, over everything since: the new
   areas, their levels and the coupling between them.
   *Done:* five reviewers, findings and the order of fixes in
   [retrospective-2.md](retrospective-2.md).

## 10. Decisions

1. **All four languages** for every new area. es and pl still lack a
   native review; the open question in the README stays.
2. **Dialogue layouts: as many classic ones as possible.** The six of
   §7, each with the punctuation of its language.
3. **Explanation texts are a record type** of their own.
4. **Death in the life cycle includes people.** Plants, animals and
   grandparents, told plainly and calmly: «Дідусь був дуже старий. Він
   помер. Усі сумували. Люди пам'ятають його.»
5. **Holidays: yes.** Birthday and New Year are shared by all four
   languages; the others are per-language data in one optional pack
   (uk: Різдво, Великдень; pl: Wigilia, imieniny; es: Reyes Magos;
   en: Christmas, Thanksgiving).
6. **School basics at their lowest level** (§3.1): everyday language,
   language, mathematics, physics to 3rd grade, science, geography,
   history, computers with the internet and Python.
