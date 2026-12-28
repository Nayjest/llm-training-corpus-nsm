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
| 0 | 65 primes | | 38 (0.4%) |
| 0.5 | 77 | 10 | 13 (0.1%) |
| 1 | 1035 | 130 | 323 (3.4%) |
| 2 | 536 | 141 | 1185 (12.6%) |
| 3 | 368 | 88 | 2104 (22.4%) |
| 4 | 313 | 82 | 3182 (33.8%) |
| 5 | 314 | 65 | 1226 (13.0%) |
| 6 | 169 | 25 | 487 (5.2%) |
| 7 | 412 | 45 | 855 (9.1%) |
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
- **Said by one pack only:** accuse (vocabulary), accuser (vocabulary), air (application), aircraft (vocabulary), alternative (episode), attracted (couple), aunt (relation), baby (couple), balloon (about), bath (vocabulary), bear (vocabulary), bottle (vocabulary), boy (about), building (people), cent (about), central (vocabulary), change_mind (talk), chase (vocabulary), check (steps), christmas (holidays), coat (about), cog (vocabulary), company (people), comparison (figure), conscience (ethics), consonant (words), constitute (vocabulary), contemporary (vocabulary), coordinate (grid), cosine (numbers), counterfactual (episode), cousin (relation), customer (business), cyrillic (spelling), deed (vocabulary), degree (numbers), description (vocabulary), deserve (ethics), diacritic (spelling), diagonal (numbers), disobey (choice), dream (effort), easter (holidays), encourage (vocabulary), estimate (estimate), ether (about), excuse (vocabulary), explanation (vocabulary), family (about), farm (about), farmer (about), feather (vocabulary), feed (animals), flash (vocabulary), flask (vocabulary), flirt (couple), fox (vocabulary), fraction (numbers), free (choice), frog (vocabulary), function (program), gale (vocabulary), goat (vocabulary), granddaughter (relation), grandson (relation), grass (vocabulary), grasshopper (vocabulary), gravity (vocabulary), hard (figure), hide_and_seek (talk), hinge (about), hub (vocabulary), humble (vocabulary), husband (couple), hypotenuse (numbers), immerse (vocabulary), implement (about), independence (history), inform (vocabulary), insect (vocabulary), invent (history), jealous (couple), kindness (motives), kitchen (about), knife (about), knob (vocabulary), list (program), loop (program), major (vocabulary), manage (people), marble (about), meat (animals), medicine (history), metaphor (figure), meteor (about), midnight (holidays), monkey (vocabulary), mountain (figure), name_day (holidays), nerve (about), new_year (holidays), north (geography), number_line (numbers), obtuse_angle (shape), owner (business), personification (figure), politics (vocabulary), pollen (vocabulary), powder (vocabulary), prefer (choice), pregnant (couple), privacy (about), push (predict), quarter (arithmetic), refine (vocabulary), revolve (vocabulary), reward (motives), right_angle (shape), right_triangle (numbers), road (about), root (numbers), round_off (estimate), screen (vocabulary), second (estimate), sentence (words), shoe (holidays), significant (vocabulary), sine (numbers), sky (explain), song (effort), sorry (talk), south (geography), stake (about), steam (matter), step (grid), strong (vocabulary), stuff (about), sudden (vocabulary), tangent (numbers), terrible (vocabulary), thanksgiving (holidays), three_kings (holidays), today (calendar), tomorrow (calendar), translate (vocabulary), tropical (vocabulary), tumbler (vocabulary), tyranny (about), uncle (relation), vehicle (vocabulary), vowel (words), wet (vocabulary), wife (couple), win (game), yesterday (calendar).
- **Areas held from below by fewer than two areas:** frames.
<!-- end:notes -->

## Areas

<!-- begin:areas -->
| Area | Circle | Cards | Said | Explained | Planned | Levels |
|---|---|---|---|---|---|---|
| frames — frames of thought | 1 | 115 | 20 | 95 |  | 0.5–7 |
| people — people and friends | 1 | 61 | 11 | 50 |  | 1–7 |
| feelings — feelings | 1 | 95 | 13 | 80 | 2 | 1–5 |
| knowledge — knowing and telling | 1 | 187 | 30 | 157 |  | 1–7 |
| search — hiding and finding | 1 | 18 | 4 | 14 |  | 1–3 |
| possession — giving and taking | 1 | 82 | 12 | 70 |  | 1–7 |
| home — home and places | 1 | 112 | 28 | 84 |  | 1–7 |
| things — things and toys | 1 | 126 | 16 | 110 |  | 1–7 |
| food — food | 1 | 49 | 20 | 28 | 1 | 1–7 |
| looks — colours | 1 | 36 | 9 | 27 |  | 1–6 |
| quantity — counting | 1 | 98 | 6 | 92 |  | 1–7 |
| time — time of day | 1 | 140 | 22 | 118 |  | 1–6 |
| body — the body | 2 | 89 | 18 | 70 | 1 | 1–7 |
| needs — needs of the body | 2 | 31 | 10 | 21 |  | 1–5 |
| routine — the day's routine | 2 | 24 | 12 | 12 |  | 1–6 |
| talk — greetings and everyday talk | 2 | 75 | 10 | 64 | 1 | 1–7 |
| nature — sky, ground, water, weather | 2 | 54 | 15 | 39 |  | 1–7 |
| plants — plants | 2 | 41 | 6 | 35 |  | 1–7 |
| animals — animals | 2 | 65 | 12 | 53 |  | 1–7 |
| shape — shape and feel of things | 2 | 261 | 11 | 250 |  | 1–7 |
| group — play and the group | 3 | 41 | 11 | 30 |  | 1–7 |
| family — family | 3 | 20 | 15 | 5 |  | 1–6 |
| work — work and professions | 3 | 312 | 30 | 282 |  | 1–7 |
| rules — rules and duties | 3 | 55 | 10 | 45 |  | 1–7 |
| calendar — week, month, year, seasons | 4 | 12 | 8 | 3 | 1 | 3–6 |
| sky — the Earth and the sky | 4 | 15 | 5 | 10 |  | 1–7 |
| life — the life cycle | 4 | 29 | 4 | 24 | 1 | 1–7 |
| matter — water, ice, steam, materials | 4 | 72 | 14 | 58 |  | 1–7 |
| money — money and buying | 4 | 58 | 9 | 49 |  | 1–7 |
| organizations — organizations and business | 4 | 40 | 3 | 37 |  | 2–7 |
| holidays — holidays | 4 | 19 | 12 | 7 |  | 1–7 |
| language — language | 5 | 91 | 26 | 64 | 1 | 1–7 |
| figurative — figurative language | 5 | 10 | 5 | 5 |  | 1–5 |
| mathematics — mathematics | 5 | 86 | 40 | 46 |  | 1–7 |
| physics — physics | 5 | 133 | 18 | 115 |  | 1–7 |
| science — science | 5 | 75 | 11 | 63 | 1 | 1–7 |
| geography — geography | 5 | 107 | 17 | 90 |  | 1–7 |
| history — history | 5 | 54 | 6 | 47 | 1 | 1–7 |
| computers — computers and Python | 5 | 17 | 9 | 8 |  | 1–7 |
| couple — love and partnership | 6 | 20 | 14 | 6 |  | 1–7 |
| behaviour — behaviour and motives | 6 | 83 | 16 | 67 |  | 1–7 |
| choice — freedom, obedience and choice | 6 | 73 | 11 | 62 |  | 1–5 |
| ethics — morality and ethics | 6 | 43 | 7 | 36 |  | 1–7 |
<!-- end:areas -->

## Foundation gaps

Concepts no scene says yet, with the said concepts whose explications
stand on them. They are the first candidates for new scenarios.

<!-- begin:gaps -->
| Not said yet | Level | Said concepts that stand on it |
|---|---|---|
| flat | 1 | acute_angle, bottle, cent, central, circle, coin, coordinate, corner, cosine, degree, diagonal, flask, grid, hub, hypotenuse, immerse, marble, number_line, obtuse_angle, picture, point, rectangle, revolve, right_angle, right_triangle, screen, shelf, sine, square, table, tangent, triangle, vehicle |
| have | 0.5 | bottle, coat, farm, flask, gene, get, goat, hold, house, immerse, keep, knife, knob, marble, method, need, problem, provide, scientific, simple, stake, weight |
| round | 1 | apple, ball, bottle, cent, circle, cog, coin, earth, ether, farmer, flask, gear, hub, immerse, knob, meteor, moon, revolve, space, vehicle |
| leg | 1 | bath, chair, chase, coat, coordinate, foot, frog, grasshopper, insect, jacket, jump, low, monkey, run, shoe, sit, stand, step, sweater |
| thin | 1 | autumn, diagonal, goat, knife, line, nerve, number_line, revolve, stake, thanksgiving |
| computer | 5 | ascii, function, internet, list, loop, program, screen, variable |
| even_if | 0.5 | describe, description, fact, god, matter, natural, society |
| expect | 2 | early, outcome, probability, science, scientific, test, theory |
| edge | 0.5 | bottle, flask, goat, immerse, knife, stake |
| girl | 3 | aunt, cousin, daughter, granddaughter, grandson, sister |
| organization | 5 | company, customer, hire, school, seller, shop |
| stop | 0.5 | bear, control, let, outcome, politics, tyranny |
| affect | 2 | diagram, gene, outcome, process, system |
| again | 0.5 | common, experience, method, produce, revolve |
| attend | 0.5 | important, interest, major, significant, study |
| first | 0.5 | causal, experiment, lead, method, problem |
| holiday | 3 | carol, christmas, easter, new_year, thanksgiving |
| become | 0.5 | cell, gene, outcome, process |
| fly | 3 | aircraft, balloon, grasshopper, insect |
| piece | 1 | meteor, pollen, powder, stake |
| sign | 1 | diagram, gene, information, represent |
| surface | 0.5 | earth, farmer, level, marble |
| around | 0.5 | hub, revolve, vehicle |
| both | 0.5 | hold, knob, weight |
| cut | 2 | goat, knife, stake |
| evidence | 2 | science, scientific, theory |
| goal | 0.5 | method, problem, try |
| imagine | 2 | describe, description, exist |
| liquid | 5 | bottle, flask, immerse |
| only | 0.5 | case, exist, general |
| perceive | 0.5 | science, scientific, theory |
| shape | 5 | bottle, flask, immerse |
| sharp | 3 | goat, knife, stake |
| centre | 2 | central, hub |
| cow | 1 | goat, milk |
| dry | 1 | pollen, powder |
| east | 3 | north, south |
| govern | 7 | politics, tyranny |
| impossible | 0.5 | condition, probability |
| leaf | 2 | autumn, thanksgiving |
| narrow | 1 | bottle, flask |
| outside | 1 | farm, goat |
| pair | 5 | grasshopper, insect |
| sequence | 0.5 | outcome, process |
| top | 1 | bottle, flask |
| west | 3 | north, south |
| wheel | 7 | hub, vehicle |
| accompany | 0.5 | follow |
| amount | 0.5 | increase |
| arm | 3 | coat |
| between | 0.5 | lead |
| brain | 2 | nerve |
| build | 7 | marble |
| burn | 5 | meteor |
| catch | 2 | chase |
| certain | 0.5 | probability |
| climb | 3 | monkey |
| cultivate | 7 | farmer |
| easily | 2 | marble |
| easy | 2 | marble |
| empty | 0.5 | matter |
| fill | 1 | bath |
| full | 0.5 | bath |
| government | 6 | politics |
| handle | 6 | knob |
| heat | 2 | meteor |
| horn | 6 | goat |
| intend | 3 | try |
| kind_of | 0.5 | type |
| land | 6 | farmer |
| most | 0.5 | general |
| move_to | 0.5 | remain |
| nose | 3 | face |
| often | 1 | common |
| one_of | 0.5 | set |
| open_question | 1 | try |
| part_of | 0.5 | mind |
| pond | 2 | frog |
| pure | 1 | refine |
| rule_if | 0.5 | principle |
| sheep | 7 | goat |
| simultaneous | 0.5 | simple |
| smooth | 4 | marble |
| stick | 4 | stake |
| sweet | 2 | candy |
| toward | 0.5 | gravity |
| wear | 3 | coat |
| wide | 1 | road |
| young | 2 | age |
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
