# Concepts, levels and areas

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · **Concepts, levels and areas** · [Verification](verification.md)

Every meaning the corpus says beyond the NSM primes has a **concept
card** in [`nsm/concepts/`](../nsm/concepts/). The cards decide two
things:
- **the level** of a concept: how much it stands on above the primes;
- **the area**: what it is about.

From the levels follows the order in which a learner can meet the words.
From the areas follows whether the corpus is one connected world or a
set of vocabulary islands. The plan these cards serve is in
[proposals/expansion.md](proposals/expansion.md).

```bash
python -m nsm.concepts            # check the cards; cards and scenes per level
python -m nsm.concepts --audit    # coupling of areas, one-pack concepts, gaps
python -m nsm.concepts --draw     # rewrite the pictures and the tables below
```

## A card

```yaml
- id: food
  lexicon: [їжа]
  explication:
    - something of one kind
    - people {eat} it
    - if someone does not {eat} for a long time, this someone cannot live
```

- **`explication`** — NSM English. A molecule is written in braces,
  `{eat}`, or `{trees:tree}` when the word in the line differs from the
  card id. Every other word must be an English exponent of a prime or a
  function word, listed in
  [`english.yaml`](../nsm/concepts/english.yaml). So `people {eat} it`
  passes, and `people eat it` fails: «eat» is not a prime. A line that
  someone says or thinks is in quotes, “I see you…”. Every language
  says the explication in its own NSM, and the corpus asks it as a
  [definition record](records.md#definitions).
- **`lexicon`** — the Ukrainian lemmas of the layered dictionary
  ([`nsm/lexicon`](../nsm/lexicon/)) this card matches. Their layer must
  equal the computed level, and every molecule of the dictionary must
  have a card.
- **`needs`** — only on a card that has no explication yet: a draft list
  of the molecules it will need. Such a card is *planned*, and no
  explication may name it: a definition record says its molecules as
  words the reader already has, and «a {woman}» explains nothing while
  "woman" is a draft (`test_a_definition_names_only_defined_cards`).

The file a card is in is its area; [`areas.yaml`](../nsm/concepts/areas.yaml)
lists the areas in the order of the picture, each with its target
circle.

## Levels are computed

A prime is level 0. The levels are never written by hand: a level
measures **how much a card stands on**. The size of a card is the
number of prime words in its own lines and in the lines of every card it
stands on, all the way down, each card counted once. A size band gives
the level:

| Size | ≤ 33 | ≤ 59 | ≤ 88 | ≤ 124 | ≤ 188 | ≤ 250 | more |
|---|---|---|---|---|---|---|---|
| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 |

A card is never below a card it stands on; it may share that card's
level. Within a level the deeper card comes later (`depth`, the
longest chain of cards below it), and so does its definition record.
The bands are the midpoints between the median sizes the levels had
when a level was still the length of the longest chain
([proposals/l0.5.md §10](proposals/l0.5.md)).

`eat` is explicated in primes alone, 20 words: level 1. `food` adds 14
words to `eat`: 34, level 2. `fruit` stands on `food` and `plant`, 78:
level 3; `apple` adds `tree`, 101: level 4. A short card in primes
alone stays low however adult it is (`reputation` is level 1), and a
card with long lines climbs even when its chain is short (`conscience`
and `consent` are level 2). One card can lift a whole pack: `currency`
stands on `country`, so every shop story is on level 6 or 7.

**Level 0.5** holds the basic frames of thought: the operators in
[`frames.yaml`](../nsm/concepts/frames.yaml) — change, cause, having,
kinds and parts, time, space, knowing and wanting, quantity and the
connectives. A frame whose size is at most 23 (the median level-1 card)
and which stands only on other basic frames is level 0.5; a larger frame
takes its level from the bands like any card (`expect` 2, `intend` 3,
`try` 5, `norm` 7). Definitions name these operators in braces —
«someone {believes:believe} that …» — so a card says what it means with
the frames a reader already has.

A card may also list in **`frames:`** operators it is built on without
naming them, e.g. `possible` under `believe`. They count towards the
size and the level like molecules. A frame must be a card of the frames
area, and a card does not list what it names.

A cycle, a molecule without a card, a word that is not a prime, a wrong
frame and a level that disagrees with the Ukrainian dictionary each fail
`python -m nsm.concepts`. A definition record may name the cards of its
own level, but none above it.

## Deeper explications

A card keeps its first explication, which gives its level, and may have
**deeper** ones after it: the same concept said again with cards a
reader meets later, when they say it better. `surprised` is level 2 in
primes alone; once `expect` and `suddenly` are known, it is said again
with them:

```yaml
- id: surprised
  explication:
    - before, someone thought that something was like this
    - now this someone knows that it is not like this
    - this someone did not think that it could be like this
    - because of this, this someone feels something for a short time
- deeper: surprised
  explication:
    - something happened {suddenly}
    - before, someone {expected:expect} something else
    - because of this, this someone feels something for a short time
```

A `deeper:` record follows its card in the area's file. It names at
least one card, never the card itself or a card that stands on it, and
says something other than the card and its other deeper explications.
It comes at the level of the highest of the card and the cards it
names, after all of them in that level, so the corpus meets the simple
definition first and the layered one where the reader has its words.
Each language says it in its `definitions.yaml`, matched by order, and
the record asks it with the words it adds (see [definition
records](records.md#definitions)). A deeper explication does not change
the card's size or level, and no card stands on it.

## What the scenes say

[`world.yaml`](../nsm/concepts/world.yaml) lists, for each id a scene
can contain, the primes and concepts a text says when it tells it:
- predicates: `give_n` says `give`; `be_at` says only BE (SOMEWHERE);
- objects, colours and parts of the day;
- relations (`in`, `on`, `under`) and counts;
- what people say in a talk: `hello` says `greet`, `thanks` says `thank`;
- question kinds.

An id that is a card id says that concept by itself. The check draws 40
scenes of every scenario, and 40 talks of every kind, and fails on an id that nothing
accounts for, so a new predicate cannot slip in unclassified. A talk
counts as one more scenario, «talk», of a pack «talk»: what it says is
the talk, not the scene its feeling comes from.

An id says a card only if its text does. A card that only templates
say must be said in English by one of them (`SaidWords` in
`nsm/concepts/test_concepts.py`): `like_park` counted prefer while it
said "liked the park more", and `go_work` counted force and obey for
"went in to work". Such a template gets a variant that says the word —
"preferred the park to the cinema", "felt forced to obey", "out of
kindness, not for a reward" — or the id stops claiming the card: the
figure records no longer count image. A card said by the word of the
one in a role ("the boss", "a seed") is named in the test.

The same sample gives:
- how many scenes say each concept, and in which packs;
- the **level of a scene**: the highest level of what it says
  (`level_of`); the release gives every record its level the same way
  and ships the records in level order (see
  [Datasets](datasets.md#levels));
- the **area × area coupling**: how many scenarios say concepts of both
  areas.

For [access](access.md), the scene sample counts direct uses of world
facts. Quoting a word in a list or reusing its dictionary entry gives
no additional scene. The release layer also covers the terms in these
questions and answers. The separate access audit counts every such
exercise before and after the training draw.

## The circles

![Concepts by level and area](img/levels.svg)

Rings are levels; sectors are areas, grouped under arcs by their target
circle. A filled dot is said by the scenes. A ring dot is explained but
not said yet. A small grey dot is planned. Hover a dot in the opened SVG
to see its card.

The picture shows where the corpus stands. The scenes now say concepts
of every level, from the hand and the ground to the
couple's cards on circle 6. What no scene says yet is listed under
[Foundation gaps](#foundation-gaps).

<!-- begin:levels -->
| Level | Cards | Said | Sampled scenes at this level |
|---|---|---|---|
| 0 | 65 primes | | 42 (0.4%) |
| 0.5 | 77 | 12 | 13 (0.1%) |
| 1 | 1039 | 130 | 320 (3.4%) |
| 2 | 527 | 142 | 1173 (12.4%) |
| 3 | 367 | 87 | 2114 (22.4%) |
| 4 | 314 | 80 | 3187 (33.7%) |
| 5 | 320 | 62 | 1264 (13.4%) |
| 6 | 167 | 28 | 485 (5.1%) |
| 7 | 412 | 45 | 855 (9.0%) |
<!-- end:levels -->

## Coupling

![Coupling of areas](img/coupling.svg)

A row with few filled cells is an island. The rules of the plan:
- every concept is said by scenarios of at least two packs;
- every area shares scenarios with at least two areas that enter at
  the same or a lower level.

A row counts only scenarios outside its area's **home packs**: the
packs that say the most of its cards. A pack written for an area would
otherwise hold it to every area it names. The «figure» records alone
held figurative to 11 areas while no story said a figure of speech;
now two do, «I'm so hungry I could eat a horse!» and «…I could drink
a whole river!», each with what it means.

Both rules are ratchets in `nsm/concepts/test_concepts.py`. The cards
said by one pack (`ONE_PACK`, 86) and the areas held by fewer than
two (`ISLANDS`, now empty) may only shrink,
and a change that shrinks them lowers the number in the test.
`--audit` lists what breaks the rules, with each area's home packs. It
also lists the defined cards that fewer than k ≈ 50 en train records
say outside definitions ([expansion §3](proposals/expansion.md)). The
count is read from the release, by the card's word, its `also` and
their forms.

<!-- begin:notes -->
- **Said by one pack only:** adaptation (vocabulary), air (application), alternative (episode), ancestor (vocabulary), anger (vocabulary), arm (access), attracted (couple), aunt (relation), baby (couple), beat (vocabulary), brilliant (vocabulary), camp (vocabulary), capital_letter (spelling), carol (holidays), cave (about), change_mind (talk), check (steps), chisel (vocabulary), christmas (holidays), class (vocabulary), cock (vocabulary), comparison (figure), confine (vocabulary), conscience (ethics), consonant (words), coordinate (grid), corn (about), counterfactual (episode), cousin (relation), crystal (about), cure (vocabulary), customer (business), cyrillic (spelling), deep (vocabulary), defeat (vocabulary), degree (numbers), deserve (ethics), develop (vocabulary), diacritic (spelling), diagonal (numbers), disobey (choice), dream (effort), easter (holidays), enjoyment (vocabulary), estimate (estimate), examine (work), explore (vocabulary), farm (vocabulary), feed (animals), file (about), flirt (couple), forest (vocabulary), foundation (vocabulary), fraction (numbers), free (choice), function (program), garden (vocabulary), gear (predict), granddaughter (relation), grandson (relation), hammer (about), hard (figure), hide_and_seek (talk), husband (couple), independence (history), instinctive (vocabulary), insure (vocabulary), interpretation (vocabulary), invent (history), jealous (couple), join (vocabulary), kindness (motives), lens (about), list (program), listen (vocabulary), lock (about), lofty (vocabulary), log (vocabulary), loop (program), male (vocabulary), manage (people), medicine (history), metaphor (figure), midnight (holidays), mill (vocabulary), mirror (vocabulary), mouth (work), mud (vocabulary), name_day (holidays), needle (vocabulary), new_year (holidays), number_line (numbers), obtuse_angle (shape), official (vocabulary), oil (about), opposite (vocabulary), owner (business), park (vocabulary), pen (about), personification (figure), pollen (vocabulary), poor (vocabulary), powder (vocabulary), prefer (choice), pregnant (couple), privacy (about), product (about), public (vocabulary), push (predict), quarter (arithmetic), rear (vocabulary), reward (motives), right_angle (shape), right_triangle (numbers), root (numbers), round_off (estimate), second (estimate), sentence (words), shack (vocabulary), shallow (vocabulary), shoot (vocabulary), shrink (vocabulary), sine (numbers), sky (explain), slow (vocabulary), soft (figure), song (effort), sorry (talk), stationary (vocabulary), steam (matter), step (grid), support (vocabulary), thanksgiving (holidays), three_kings (holidays), today (calendar), tomorrow (calendar), tortoise (vocabulary), uncertain (vocabulary), uncle (relation), university (about), video (about), violent (vocabulary), vowel (words), weather (about), whip (about), wife (couple), win (game), yesterday (calendar).
- **Areas held from below by fewer than two areas:** frames.
<!-- end:notes -->

## Areas

<!-- begin:areas -->
| Area | Circle | Cards | Said | Explained | Planned | Levels |
|---|---|---|---|---|---|---|
| frames — frames of thought | 1 | 115 | 21 | 94 |  | 0.5–7 |
| people — people and friends | 1 | 61 | 10 | 51 |  | 1–7 |
| feelings — feelings | 1 | 95 | 13 | 80 | 2 | 1–5 |
| knowledge — knowing and telling | 1 | 192 | 31 | 161 |  | 1–7 |
| search — hiding and finding | 1 | 18 | 4 | 14 |  | 1–3 |
| possession — giving and taking | 1 | 82 | 12 | 70 |  | 1–7 |
| home — home and places | 1 | 111 | 28 | 83 |  | 1–7 |
| things — things and toys | 1 | 132 | 14 | 118 |  | 1–7 |
| food — food | 1 | 49 | 20 | 28 | 1 | 1–7 |
| looks — colours | 1 | 36 | 10 | 26 |  | 1–6 |
| quantity — counting | 1 | 100 | 5 | 95 |  | 1–7 |
| time — time of day | 1 | 149 | 22 | 127 |  | 1–6 |
| body — the body | 2 | 89 | 17 | 71 | 1 | 1–7 |
| needs — needs of the body | 2 | 32 | 11 | 21 |  | 1–5 |
| routine — the day's routine | 2 | 23 | 10 | 13 |  | 1–6 |
| talk — greetings and everyday talk | 2 | 75 | 11 | 63 | 1 | 1–7 |
| nature — sky, ground, water, weather | 2 | 54 | 16 | 38 |  | 1–7 |
| plants — plants | 2 | 41 | 7 | 34 |  | 1–7 |
| animals — animals | 2 | 66 | 9 | 57 |  | 1–7 |
| shape — shape and feel of things | 2 | 247 | 9 | 238 |  | 1–7 |
| group — play and the group | 3 | 41 | 11 | 30 |  | 1–7 |
| family — family | 3 | 20 | 15 | 5 |  | 1–6 |
| work — work and professions | 3 | 306 | 35 | 271 |  | 1–7 |
| rules — rules and duties | 3 | 55 | 8 | 47 |  | 1–7 |
| calendar — week, month, year, seasons | 4 | 11 | 8 | 2 | 1 | 3–6 |
| sky — the Earth and the sky | 4 | 15 | 4 | 11 |  | 1–7 |
| life — the life cycle | 4 | 29 | 5 | 23 | 1 | 1–7 |
| matter — water, ice, steam, materials | 4 | 71 | 14 | 57 |  | 1–7 |
| money — money and buying | 4 | 58 | 10 | 48 |  | 1–7 |
| organizations — organizations and business | 4 | 40 | 4 | 36 |  | 2–7 |
| holidays — holidays | 4 | 19 | 12 | 7 |  | 1–7 |
| language — language | 5 | 91 | 24 | 66 | 1 | 1–7 |
| figurative — figurative language | 5 | 10 | 5 | 5 |  | 1–5 |
| mathematics — mathematics | 5 | 85 | 40 | 45 |  | 1–7 |
| physics — physics | 5 | 134 | 15 | 119 |  | 1–7 |
| science — science | 5 | 75 | 11 | 63 | 1 | 1–7 |
| geography — geography | 5 | 107 | 23 | 84 |  | 1–7 |
| history — history | 5 | 54 | 6 | 47 | 1 | 1–7 |
| computers — computers and Python | 5 | 17 | 9 | 8 |  | 1–7 |
| couple — love and partnership | 6 | 20 | 14 | 6 |  | 1–7 |
| behaviour — behaviour and motives | 6 | 83 | 16 | 67 |  | 1–7 |
| choice — freedom, obedience and choice | 6 | 72 | 10 | 62 |  | 1–5 |
| ethics — morality and ethics | 6 | 43 | 7 | 36 |  | 1–7 |
<!-- end:areas -->

## Foundation gaps

Concepts no scene says yet, with the said concepts whose explications
stand on them. They are the first candidates for new scenarios.

<!-- begin:gaps -->
| Not said yet | Level | Said concepts that stand on it |
|---|---|---|
| flat | 1 | acute_angle, circle, coin, coordinate, corn, corner, cosine, crystal, degree, diagonal, grid, hypotenuse, map, mill, mirror, number_line, obtuse_angle, oil, picture, point, rectangle, right_angle, right_triangle, shelf, sine, square, table, tangent, triangle, video |
| have | 0.5 | cock, crystal, develop, farm, file, garden, gene, get, hold, house, keep, lock, male, method, mill, need, needle, oil, park, poor, problem, provide, scientific, shack, simple, support, weight |
| leg | 1 | arm, chair, coordinate, foot, foundation, jacket, jump, low, run, shoe, sit, stand, step, sweater |
| family | 5 | ancestor, carol, christmas, garden, house, husband, marry, park, shack, surname, thanksgiving, wife |
| thin | 1 | autumn, chisel, crystal, diagonal, file, line, log, needle, number_line, oil, thanksgiving |
| round | 1 | apple, ball, circle, coin, earth, gear, mill, moon, oil, space |
| organization | 5 | company, customer, hire, insure, official, school, seller, shop, university |
| computer | 5 | ascii, function, internet, list, loop, program, variable, video |
| expect | 2 | early, outcome, probability, science, scientific, test, theory |
| again | 0.5 | chisel, common, experience, file, method, produce |
| become | 0.5 | cell, gene, join, outcome, process, shrink |
| boy | 3 | brother, cousin, granddaughter, grandson, son, uncle |
| even_if | 0.5 | describe, fact, god, matter, natural, society |
| girl | 3 | aunt, cousin, daughter, granddaughter, grandson, sister |
| strength | 4 | beat, defeat, hammer, shoot, violent, whip |
| strong | 4 | beat, defeat, hammer, shoot, violent, whip |
| affect | 2 | diagram, gene, outcome, process, system |
| attend | 0.5 | important, interest, listen, study, university |
| cut | 2 | chisel, crystal, file, log, needle |
| edge | 0.5 | crystal, file, mill, needle, oil |
| first | 0.5 | causal, experiment, lead, method, problem |
| goal | 0.5 | defeat, method, problem, shoot, try |
| hit | 4 | beat, defeat, hammer, shoot, whip |
| holiday | 3 | carol, christmas, easter, new_year, thanksgiving |
| piece | 1 | crystal, lens, log, pollen, powder |
| surface | 0.5 | deep, earth, file, level, shallow |
| sign | 1 | diagram, gene, information, represent |
| stop | 0.5 | control, let, official, outcome |
| both | 0.5 | hold, support, weight |
| evidence | 2 | science, scientific, theory |
| grass | 2 | corn, green, mill |
| intend | 3 | defeat, shoot, try |
| often | 1 | chisel, common, file |
| only | 0.5 | case, exist, general |
| open_question | 1 | defeat, shoot, try |
| outside | 1 | camp, cock, farm |
| perceive | 0.5 | science, scientific, theory |
| sharp | 3 | crystal, file, needle |
| around | 0.5 | cave, tortoise |
| bottom | 1 | deep, shallow |
| dry | 1 | pollen, powder |
| empty | 0.5 | cave, matter |
| female | 6 | cock, male |
| fight | 7 | defeat, shoot |
| imagine | 2 | describe, exist |
| impossible | 0.5 | condition, probability |
| iron | 6 | chisel, file |
| leaf | 2 | autumn, thanksgiving |
| move_to | 0.5 | camp, remain |
| nose | 3 | face, mirror |
| sequence | 0.5 | outcome, process |
| shape | 5 | mill, oil |
| steel | 6 | chisel, file |
| stuff | 3 | crystal, matter |
| thick | 1 | log, oil |
| young | 2 | age, rear |
| accompany | 0.5 | follow |
| adapt | 5 | adaptation |
| amount | 0.5 | increase |
| between | 0.5 | lead |
| bright | 2 | brilliant |
| burn | 5 | oil |
| care | 1 | university |
| certain | 0.5 | probability |
| cover | 2 | tortoise |
| cow | 1 | milk |
| crush | 7 | mill |
| direction | 1 | lens |
| enclosure | 0.5 | camp |
| enjoy | 1 | enjoyment |
| fast | 0.5 | shoot |
| field | 3 | corn |
| finish | 1 | university |
| grain | 5 | mill |
| healthy | 1 | cure |
| heat | 2 | oil |
| hill | 2 | cave |
| hole | 1 | cave |
| instinct | 2 | instinctive |
| interpret | 2 | interpretation |
| kill | 1 | shoot |
| kind_of | 0.5 | type |
| liquid | 5 | oil |
| lose | 2 | mill |
| mix | 3 | oil |
| most | 0.5 | general |
| one_of | 0.5 | set |
| part_of | 0.5 | mind |
| press | 2 | mill |
| protect | 1 | rear |
| remove | 2 | file |
| research | 3 | university |
| rule_if | 0.5 | principle |
| salt | 7 | crystal |
| scrape | 5 | file |
| screen | 6 | video |
| shell | 4 | tortoise |
| simultaneous | 0.5 | simple |
| stay | 1 | camp |
| still | 0.5 | stationary |
| sure | 1 | uncertain |
| sweet | 2 | candy |
| weapon | 7 | shoot |
| wet | 1 | mud |
<!-- end:gaps -->

## Adding a concept

1. Put a card in the area's file. Write the explication from primes and
   molecules that already have cards. A missing molecule becomes a card
   of its own, planned if need be.
2. Run `python -m nsm.concepts`. It prints the level the concept got,
   or why it got none.
3. When a scenario starts saying it, map any new world ids in
   `world.yaml`. Then run `--draw` and commit the pictures with the
   change; the tests fail on stale ones.
4. Give the card its word and lines in every
   `nsm/langs/<code>/definitions.yaml` (English needs only the word),
   and in `also` any other word the stories call it by;
   `python -m nsm.audit` names what is missing.
