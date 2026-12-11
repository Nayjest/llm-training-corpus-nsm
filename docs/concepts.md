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
| 0 | 65 primes | | 2 (0.0%) |
| 0.5 | 77 | 2 |  |
| 1 | 134 | 98 | 152 (1.9%) |
| 2 | 135 | 109 | 957 (12.1%) |
| 3 | 73 | 59 | 1860 (23.5%) |
| 4 | 74 | 62 | 2944 (37.2%) |
| 5 | 50 | 39 | 1066 (13.5%) |
| 6 | 22 | 17 | 331 (4.2%) |
| 7 | 27 | 23 | 599 (7.6%) |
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
said by one pack (`ONE_PACK`, 144) and the areas held by fewer than
two (`ISLANDS`: history) may only shrink,
and a change that shrinks them lowers the number in the test.
`--audit` lists what breaks the rules, with each area's home packs. It
also lists the defined cards that fewer than k ≈ 50 en train records
say outside definitions ([expansion §3](proposals/expansion.md)). The
count is read from the release, by the card's word, its `also` and
their forms.

<!-- begin:notes -->
- **Said by one pack only:** alternative (episode), answer (talk), ascii (spelling), ashamed (motives), attracted (couple), aunt (relation), baby (couple), brush_teeth (day), building (people), capital (geography), capital_letter (spelling), change_mind (talk), check (steps), choose (choice), christmas (holidays), company (people), compare (figure), comparison (figure), conscience (ethics), consent (couple), consonant (words), coordinate (grid), cosine (numbers), counterfactual (episode), cousin (relation), customer (business), cyrillic (spelling), date (couple), decimal (numbers), degree (numbers), deserve (ethics), diacritic (spelling), diagonal (numbers), dilemma (ethics), disobey (choice), dream (effort), duty (ethics), east (geography), easter (holidays), estimate (estimate), feed (animals), flirt (couple), force (choice), fraction (numbers), free (choice), function (program), gear (predict), goodbye (talk), granddaughter (relation), grandson (relation), group (episode), habit (social), hard (figure), harm (ethics), hide_and_seek (talk), history (history), hug (couple), husband (couple), hypotenuse (numbers), independence (history), internet (history), invent (history), jealous (couple), jump (tasks), kindness (motives), kiss (couple), latin (spelling), law (history), length (numbers), list (program), loop (program), make_up (couple), man (propername), manage (people), meat (animals), medicine (history), metaphor (figure), midnight (holidays), moon (history), mountain (figure), name_day (holidays), need (science), new_year (holidays), north (geography), number_line (numbers), obtuse_angle (shape), order (choice), own_up (motives), owner (business), parents (choice), peer_pressure (social), personification (figure), plant (explain), practice (effort), praise (motives), prefer (choice), pregnant (couple), program (program), proud (social), punish (ethics), push (predict), quarrel (couple), quarter (arithmetic), reason (choice), rest (social), return_favour (social), reward (motives), right_angle (shape), right_triangle (numbers), room (mind), root (numbers), round_off (estimate), second (estimate), sentence (words), shoe (holidays), sine (numbers), sky (explain), soft (figure), song (effort), sorry (talk), south (geography), space (history), steal (ethics), steam (matter), step (grid), tangent (numbers), thanksgiving (holidays), three_kings (holidays), today (calendar), tomorrow (calendar), tool (steps), tooth (day), turn (game), uncle (relation), variable (program), vowel (words), war (history), west (geography), wife (couple), win (game), wind (figure), woman (propername), workshop (business), would (episode), yesterday (calendar).
- **Areas held from below by fewer than two areas:** frames, history.
<!-- end:notes -->

## Areas

<!-- begin:areas -->
| Area | Circle | Cards | Said | Explained | Planned | Levels |
|---|---|---|---|---|---|---|
| frames — frames of thought | 1 | 115 | 5 | 110 |  | 0.5–7 |
| people — people and friends | 1 | 9 | 7 | 2 |  | 1–4 |
| feelings — feelings | 1 | 13 | 10 |  | 3 | 1–2 |
| knowledge — knowing and telling | 1 | 9 | 7 |  | 2 | 1–2 |
| search — hiding and finding | 1 | 5 | 3 | 1 | 1 | 1 |
| possession — giving and taking | 1 | 8 | 7 |  | 1 | 1–3 |
| home — home and places | 1 | 23 | 21 |  | 2 | 1–5 |
| things — things and toys | 1 | 10 | 10 |  |  | 1–4 |
| food — food | 1 | 23 | 20 | 1 | 2 | 1–5 |
| looks — colours | 1 | 8 | 8 |  |  | 1–4 |
| quantity — counting | 1 | 2 | 2 |  |  | 1–2 |
| time — time of day | 1 | 13 | 13 |  |  | 1–5 |
| body — the body | 2 | 19 | 11 | 5 | 3 | 1–4 |
| needs — needs of the body | 2 | 11 | 10 |  | 1 | 1–4 |
| routine — the day's routine | 2 | 10 | 10 |  |  | 1–4 |
| talk — greetings and everyday talk | 2 | 11 | 10 |  | 1 | 1–2 |
| nature — sky, ground, water, weather | 2 | 13 | 11 |  | 2 | 1–5 |
| plants — plants | 2 | 7 | 4 | 2 | 1 | 1–4 |
| animals — animals | 2 | 9 | 6 | 1 | 2 | 1–2 |
| shape — shape and feel of things | 2 | 8 | 5 | 3 |  | 1–2 |
| group — play and the group | 3 | 9 | 9 |  |  | 1–5 |
| family — family | 3 | 15 | 14 | 1 |  | 2–5 |
| work — work and professions | 3 | 24 | 24 |  |  | 1–7 |
| rules — rules and duties | 3 | 5 | 5 |  |  | 1–5 |
| calendar — week, month, year, seasons | 4 | 9 | 8 |  | 1 | 3–6 |
| sky — the Earth and the sky | 4 | 5 | 3 |  | 2 | 1–5 |
| life — the life cycle | 4 | 6 | 3 | 2 | 1 | 1–7 |
| matter — water, ice, steam, materials | 4 | 10 | 9 |  | 1 | 2–5 |
| money — money and buying | 4 | 10 | 8 | 2 |  | 3–7 |
| organizations — organizations and business | 4 | 6 | 2 | 4 |  | 4–7 |
| holidays — holidays | 4 | 13 | 12 | 1 |  | 1–7 |
| language — language | 5 | 17 | 16 |  | 1 | 1–6 |
| figurative — figurative language | 5 | 6 | 5 | 1 |  | 1–3 |
| mathematics — mathematics | 5 | 36 | 36 |  |  | 1–7 |
| physics — physics | 5 | 10 | 8 |  | 2 | 1–7 |
| science — science | 5 | 5 |  | 1 | 4 | 1–3 |
| geography — geography | 5 | 17 | 13 | 1 | 3 | 1–7 |
| history — history | 5 | 8 | 5 |  | 3 | 2–7 |
| computers — computers and Python | 5 | 12 | 8 | 2 | 2 | 2–7 |
| couple — love and partnership | 6 | 15 | 14 | 1 |  | 2–7 |
| behaviour — behaviour and motives | 6 | 12 | 12 |  |  | 1–3 |
| choice — freedom, obedience and choice | 6 | 8 | 8 |  |  | 1–4 |
| ethics — morality and ethics | 6 | 8 | 7 | 1 |  | 2–7 |
<!-- end:areas -->

## Foundation gaps

Concepts no scene says yet, with the said concepts whose explications
stand on them. They are the first candidates for new scenarios.

<!-- begin:gaps -->
| Not said yet | Level | Said concepts that stand on it |
|---|---|---|
| flat | 1 | acute_angle, circle, coin, coordinate, corner, cosine, degree, diagonal, grid, hypotenuse, number_line, obtuse_angle, picture, point, rectangle, right_angle, right_triangle, shelf, sine, square, table, tangent, triangle |
| leg | 1 | chair, coordinate, jacket, jump, run, shoe, sit, stand, step, sweater |
| computer | 5 | ascii, function, internet, list, loop, program, variable |
| family | 5 | carol, christmas, husband, marry, surname, thanksgiving, wife |
| round | 1 | apple, ball, circle, coin, gear, moon, space |
| boy | 3 | brother, cousin, granddaughter, grandson, son, uncle |
| girl | 3 | aunt, cousin, daughter, granddaughter, grandson, sister |
| organization | 5 | company, customer, hire, school, seller, shop |
| holiday | 3 | carol, christmas, easter, new_year, thanksgiving |
| thin | 1 | autumn, diagonal, number_line, thanksgiving |
| life | 4 | husband, marry, wife |
| air | 1 | face, space |
| head | 1 | face, hat |
| leaf | 2 | autumn, thanksgiving |
| cow | 1 | milk |
| eye | 2 | face |
| foot | 2 | shoe |
| grass | 2 | green |
| have | 0.5 | need |
| look | 1 | flirt |
| nose | 3 | face |
| sweet | 2 | candy |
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
