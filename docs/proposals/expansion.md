# Proposal: leveled, cross-linked circles around the NSM core

Status: **draft for review**. Nothing here is implemented yet. It
proposes how to grow the corpus past the current scene world without
losing its two properties: every text is closed over the words below it,
and every word is used densely.

## 1. Where we are

| | now |
|---|---|
| packs / scenarios | 19 / 64 — possession, search, belief, hearing, space, time of day, counting, kinds, colour and size |
| things | 29 objects in 5 classes (thing, food, container, furniture, home) |
| uk lexicon | 93 primes, 18 molecules (layers 1–2), 83 function words, 13 names |
| word forms in a release | en 235, es 229, pl 338, uk 420 |
| primes the uk release never says | KIND, THE SAME, SOME, DON'T WANT, THERE IS, (IS) MINE, DIE, A SHORT TIME, FOR SOME TIME, MOMENT, ABOVE, SIDE, MAYBE; MUCH, TOUCH, PART, MOVE, LIVE, LITTLE under 10 uses each |

The scene world is dense but small: people own, give, hide, look for and
count a few things at home. There is no body, no weather, no calendar,
no family, no talk beyond requests, and only two feelings (good, bad).

## 2. The unit: a concept card

Every new meaning gets one card, language-neutral, in
`nsm/concepts/<area>.yaml`. The words for it live with the language, as
objects and molecules do now.

```yaml
- id: winter
  area: time.seasons
  needs: [year, part, cold, snow]      # concepts its explication uses
  explication: [part_of_year, cold_then, snow_falls]   # keys of NSM-style lines
  rules: [winter_cold, cold_water_ice] # world rules it takes part in (§5)
```

**The level is computed, never written by hand.** A prime is level 0; a
concept is one more than the highest level among its `needs`. A tool
builds the graph from the cards, assigns levels, and fails on a cycle or
on a missing card. A pack declares no level either: its level is the
highest level of the concepts its scenarios say. So a scenario about
snowmen cannot ship before `snow`, `snow` cannot come before `water`
and `cold`, and adding a word to an explication can move a whole
branch up a level — visibly, in the audit, not silently.

The uk lexicon (`nsm/lexicon`) already does this for 18 molecules with
hand-set layers. The cards generalise it to all four languages and make
the layer a consequence of the definitions.

## 3. Target circles

The levels come out of the graph; the circles are what we aim for, the
basic subset of each area first, the advanced one later.

| Circle | Areas (basic subset) |
|---|---|
| **0** | primes, function words, names — exists |
| **1** scene | the 29 things, home, possession, search, request, good / bad feeling — exists |
| **2** the person | body and its parts; needs: hungry, thirsty, tired, cold, warm, ill; daily acts: wake, wash, eat, drink, dress, sleep; named feelings: glad, sad, angry, afraid, surprised, bored; greetings and small talk; day and night, sun, rain, snow; pets |
| **3** the people around | family roles, friends, a group of children, roles in a group; basic professions (teacher, doctor, cook, seller, driver) and what each does for others; the day's routine and the week; turns, sharing, fairness; must / may / not allowed; promise (exists as `deal`), help, thank, sorry |
| **4** cycles and the world | week, month, year, seasons; the life cycle (born, grow, old, die) of people, animals, plants; sky at 3rd-grade level (sun gives light and warmth, the Earth turns — day and night; the Moon; stars); water, ice, steam — melt, freeze, boil; money, buying, work; holidays (per language, optional pack) |

Word choice inside an area: candidates from the A1 list «1001 слово»
(Бородін, Туркевич; 48 topics; a TSV copy exists in the `tiny_ua`
project). They are ranked by frequency in a local copy of the
UberText 2.0 corpus and then trimmed by use. An area's scenarios are written first. A concept they
use fewer than *k* times (k ≈ 50 renders), or that a lower-level
paraphrase can replace, is dropped. The ranking is made once, for
Ukrainian. Concepts are language-neutral, so en/es/pl take the same set.

## 4. Coupling: no islands

The user's key requirement is that each circle is tied to its
neighbours, not a vocabulary island. Two rules, checked by an audit:

- **Every concept is used in at least two areas.** `snow` must appear in
  a weather scenario and in a play, clothes or feelings one.
- **Every area shares scenarios with at least two other areas of the
  same or a lower level.**

The audit prints an area × area matrix of shared scenarios and flags
empty rows. A new scenario is judged by how many cells it fills. Two
examples:
- *cold morning*: season → weather → clothes → feeling → routine;
- *the cat is hungry*: animal → need → food → duty → feeling.

## 5. What the world model needs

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

## 6. New record forms

**Dialogue** — speakers by name, one line each. Every utterance is an
action with preconditions and effects, like any step: `greet`, `ask_how`,
`tell_state`, `ask_why`, `explain`, `comfort`, `invite`, `propose`,
`agree`, `object`, `take_side`, `apologize`, `forgive`, `thank`.

```text
Оля: Привіт, Тарасе! Як справи?
Тарас: Погано. Я загубив м'яч.
Оля: Де ти його залишив?
Тарас: Під лавкою. Але там його немає.
Оля: Ходімо шукати разом.
> Чому Тарасові погано?
< Бо він загубив м'яч.
```

**Group dialogue** — three or four children and one proposal ("let's
play ball"). Each line moves the group state:
- one agrees, one objects, a third takes a side;
- someone left out is invited back;
- a compromise is reached, or a child leaves.

The questions ask about the dynamics: "Who agreed first?", "Who changed
their mind, and why?", "Why did Marta leave?".

**Explanation** — short generic texts in the present tense, generated
from the rules of §5, not written by hand:

```text
Взимку холодно. Коли холодно, вода стає льодом. Навесні тепло, і лід тане.
> Чому взимку на річці лід?
< Бо взимку холодно, і вода стає льодом.
```

**Definition** — for each concept, its explication plus one scenario
that shows it. This already exists for Ukrainian (`defrule`, `define`);
it extends to all languages through the cards.

## 7. The missing primes, placed

| Prime | Where it becomes natural |
|---|---|
| SOME, MUCH, LITTLE | food and drink amounts in routines; "some of the children agreed" |
| THE SAME | routines ("the same as yesterday"), "the same ball" in group play |
| MAYBE | dialogues: «Може, він удома?» |
| DON'T WANT | dialogue refusals and group objections |
| (IS) MINE | «Це мій м'яч» — ownership disputes in groups |
| MOMENT, A SHORT TIME, FOR SOME TIME | routines and waiting: «за мить», «недовго», «якийсь час» |
| ABOVE, SIDE | sky («сонце над нами»), places («збоку від дому») |
| LIVE, DIE | life cycle: plants and animals first |
| KIND | definitions: «зима — це така частина року», «кіт — це така тварина» |
| THERE IS, TOUCH, PART, MOVE | sky and nature, the body and its parts, play |

## 8. Order of work

Each step is one PR with the usual checks:
- `nsm.validate` matrix, `nsm.audit`, `closure`, `defrule`, explorer tests;
- a render comparison and a release diff, now local since #34 and #36.

The steps:

1. **Tooling.** Concept cards for what exists, computed levels, the
   coupling audit. No new texts; the current packs must come out at
   circle 1.
2. **Greetings and inner state.** "Hi — how are you — what happened"
   dialogues, named feelings with causes. Circle 2.
3. **Body, needs, the day's routine.** Circle 2.
4. **Group dialogues** with group dynamics. Circle 3.
5. **Family, friends, professions, duties, rules.** Circle 3.
6. **Week, month, year, seasons, weather, sky.** Circle 4, with
   explanation texts.
7. **Life cycle, water and its states, animals and care.** Circle 4.
8. **Documentation.** README as an overview, with cross-linked pages in
   `docs/`: datasets, scenario catalogue, rendering, questions, lexicon
   and levels, languages, verification. Every example in the docs is
   checked against the datasets by a test.

## 9. Questions for the owner

1. All four languages for the new areas, or Ukrainian first? es and pl
   still lack a native review.
2. Dialogue layout: «Оля: …» script lines (above), or dashes «— Привіт!»
   inside narration?
3. Are generic explanation texts (not stories) welcome as a record type?
4. Death in the life cycle: plants and animals only, or grandparents too?
5. Holidays and traditions: one optional pack per language, or none?
