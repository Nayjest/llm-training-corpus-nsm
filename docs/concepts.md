# Concepts, levels and areas

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · **Concepts, levels and areas** · [Verification](verification.md)

Every meaning the corpus says beyond the NSM primes has a **concept
card** in [`nsm/concepts/`](../nsm/concepts/). The cards decide two
things:
- **the level** of a concept: how deep it sits above the primes;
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

A prime is level 0. A concept is one more than the highest level among
the molecules it needs. The levels are never written by hand. A cycle,
a molecule without a card, a word that is not a prime and a level that
disagrees with the Ukrainian dictionary each fail
`python -m nsm.concepts`.

`food` needs `eat`. `eat` is explicated with primes alone, so `eat` is
level 1 and `food` level 2, as the Ukrainian dictionary has them. An
apple is a `fruit` that grows on a `tree`: `tree` needs `plant`, which
needs `grow` and `ground`, so the apple is level 4.

A level measures how deep a card's molecules go, not how hard the
concept is or how old a reader must be. A card explicated in primes
alone is level 1 however abstract or adult it is: `conscience`,
`consent`, `reputation` and `peer_pressure` sit there beside `eat`. And
one molecule can move a whole pack: `currency` needs `country`, so every
shop story is on level 6. The order of the release follows from this:
a reader meets a word's molecules before the word, not the easy scenes
before the hard ones.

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
of every level from 1 to 8, from the hand and the ground to the
couple's cards on circle 6. What no scene says yet is listed under
[Foundation gaps](#foundation-gaps).

<!-- begin:levels -->
| Level | Cards | Said | Sampled scenes at this level |
|---|---|---|---|
| 0 | 65 primes | | 2 (0.0%) |
| 1 | 112 | 98 | 73 (0.9%) |
| 2 | 119 | 90 | 811 (10.4%) |
| 3 | 92 | 82 | 2430 (31.1%) |
| 4 | 70 | 57 | 2698 (34.5%) |
| 5 | 46 | 39 | 1008 (12.9%) |
| 6 | 26 | 25 | 541 (6.9%) |
| 7 | 10 | 9 | 222 (2.8%) |
| 8 | 1 | 1 | 41 (0.5%) |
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
- **Said by one pack only:** age (people), answer (talk), ascii (spelling), ashamed (motives), attracted (couple), aunt (relation), baby (couple), building (people), capital (geography), capital_letter (spelling), change_mind (talk), check (steps), choose (choice), christmas (holidays), company (people), compare (figure), comparison (figure), conscience (ethics), consent (couple), consonant (words), coordinate (grid), cosine (numbers), cousin (relation), customer (business), cyrillic (spelling), date (couple), decimal (numbers), degree (numbers), deserve (ethics), diacritic (spelling), diagonal (numbers), dilemma (ethics), disobey (choice), dream (effort), duty (ethics), east (geography), easter (holidays), estimate (estimate), feed (animals), flirt (couple), force (choice), fraction (numbers), free (choice), function (program), gear (predict), give_up (effort), goodbye (talk), granddaughter (relation), grandson (relation), greet (talk), habit (social), hard (figure), harm (ethics), hide_and_seek (talk), hire (business), history (history), hug (couple), husband (couple), hypotenuse (numbers), independence (history), internet (history), invent (history), jealous (couple), jump (tasks), kindness (motives), kiss (couple), lake (choice), latin (spelling), law (history), lend (social), length (numbers), list (program), loop (program), make_up (couple), manage (people), medicine (history), metaphor (figure), midnight (holidays), moon (history), mountain (figure), name_day (holidays), new_year (holidays), north (geography), number_line (numbers), obtuse_angle (shape), order (choice), own_up (motives), owner (business), parents (choice), peer_pressure (social), personification (figure), plan (steps), plant (explain), practice (effort), praise (motives), prefer (choice), pregnant (couple), program (program), proud (social), punish (ethics), push (predict), quarrel (couple), quarter (arithmetic), reason (choice), rest (social), return_favour (social), reward (motives), right_angle (shape), right_triangle (numbers), room (mind), root (numbers), round_off (estimate), second (estimate), sentence (words), shoe (holidays), sine (numbers), sit (family), sky (explain), soft (figure), son (relation), song (effort), sorry (talk), south (geography), space (history), steal (ethics), steam (matter), step (grid), tangent (numbers), thanksgiving (holidays), three_kings (holidays), today (calendar), tomorrow (calendar), tool (steps), tooth (day), train (estimate), turn (game), uncle (relation), variable (program), vowel (words), war (history), west (geography), wife (couple), win (game), wind (figure), workshop (business), yesterday (calendar).
- **Areas held from below by fewer than two areas:** history, organizations.
<!-- end:notes -->

## Areas

<!-- begin:areas -->
| Area | Circle | Cards | Said | Explained | Planned | Levels |
|---|---|---|---|---|---|---|
| people — people and friends | 1 | 9 | 5 | 4 |  | 1–4 |
| feelings — feelings | 1 | 13 | 10 |  | 3 | 1–2 |
| knowledge — knowing and telling | 1 | 9 | 7 |  | 2 | 1–2 |
| search — hiding and finding | 1 | 5 | 3 | 1 | 1 | 1–2 |
| possession — giving and taking | 1 | 8 | 7 |  | 1 | 1–3 |
| home — home and places | 1 | 23 | 21 |  | 2 | 1–4 |
| things — things and toys | 1 | 10 | 10 |  |  | 2–3 |
| food — food | 1 | 23 | 20 | 1 | 2 | 1–5 |
| looks — colours | 1 | 8 | 8 |  |  | 1–4 |
| quantity — counting | 1 | 2 | 2 |  |  | 1–2 |
| time — time of day | 1 | 13 | 13 |  |  | 1–7 |
| body — the body | 2 | 19 | 11 | 5 | 3 | 1–4 |
| needs — needs of the body | 2 | 11 | 10 |  | 1 | 1–3 |
| routine — the day's routine | 2 | 10 | 10 |  |  | 2–4 |
| talk — greetings and everyday talk | 2 | 11 | 10 |  | 1 | 1 |
| nature — sky, ground, water, weather | 2 | 13 | 11 |  | 2 | 1–3 |
| plants — plants | 2 | 7 | 4 | 2 | 1 | 1–3 |
| animals — animals | 2 | 9 | 6 | 1 | 2 | 1–2 |
| shape — shape and feel of things | 2 | 8 | 5 | 3 |  | 1–2 |
| group — play and the group | 3 | 9 | 9 |  |  | 1–4 |
| family — family | 3 | 15 | 14 | 1 |  | 2–6 |
| work — work and professions | 3 | 24 | 24 |  |  | 1–6 |
| rules — rules and duties | 3 | 5 | 5 |  |  | 1–4 |
| calendar — week, month, year, seasons | 4 | 9 | 8 |  | 1 | 4–6 |
| sky — the Earth and the sky | 4 | 5 | 3 |  | 2 | 2–5 |
| life — the life cycle | 4 | 6 | 3 | 2 | 1 | 1–5 |
| matter — water, ice, steam, materials | 4 | 10 | 9 |  | 1 | 2–5 |
| money — money and buying | 4 | 10 | 8 | 2 |  | 2–6 |
| organizations — organizations and business | 4 | 6 | 2 | 4 |  | 3–4 |
| holidays — holidays | 4 | 13 | 12 | 1 |  | 1–8 |
| language — language | 5 | 16 | 15 |  | 1 | 1–6 |
| figurative — figurative language | 5 | 6 | 5 | 1 |  | 1–2 |
| mathematics — mathematics | 5 | 36 | 36 |  |  | 1–7 |
| physics — physics | 5 | 10 | 8 |  | 2 | 1–6 |
| science — science | 5 | 5 |  | 1 | 4 | 1–3 |
| geography — geography | 5 | 17 | 13 | 1 | 3 | 2–7 |
| history — history | 5 | 8 | 5 |  | 3 | 2–6 |
| computers — computers and Python | 5 | 12 | 8 | 2 | 2 | 2–6 |
| couple — love and partnership | 6 | 15 | 14 | 1 |  | 1–7 |
| behaviour — behaviour and motives | 6 | 12 | 12 |  |  | 1–4 |
| choice — freedom, obedience and choice | 6 | 8 | 8 |  |  | 1–3 |
| ethics — morality and ethics | 6 | 8 | 7 | 1 |  | 1–5 |
<!-- end:areas -->

## Foundation gaps

Concepts no scene says yet, with the said concepts whose explications
stand on them. They are the first candidates for new scenarios.

<!-- begin:gaps -->
| Not said yet | Level | Said concepts that stand on it |
|---|---|---|
| woman | 1 | age, aunt, baby, be_born, birthday, brother, carol, christmas, cousin, daughter, father, granddaughter, grandfather, grandmother, grandson, husband, marry, mother, name_day, parents, pregnant, sister, son, thanksgiving, uncle, wife |
| flat | 1 | acute_angle, circle, coin, coordinate, corner, cosine, degree, diagonal, grid, hypotenuse, number_line, obtuse_angle, picture, point, rectangle, right_angle, right_triangle, shelf, sine, square, table, tangent, triangle |
| man | 1 | aunt, brother, carol, christmas, cousin, daughter, father, granddaughter, grandfather, grandmother, grandson, husband, marry, parents, sister, son, thanksgiving, uncle, wife |
| leg | 1 | chair, coordinate, jacket, jump, run, shoe, sit, stand, step, sweater |
| computer | 3 | ascii, function, internet, list, loop, program, variable |
| round | 1 | apple, ball, circle, coin, gear, moon, space |
| boy | 2 | brother, cousin, granddaughter, grandson, son, uncle |
| family | 4 | carol, christmas, husband, marry, thanksgiving, wife |
| girl | 2 | aunt, cousin, daughter, granddaughter, grandson, sister |
| organization | 3 | company, customer, hire, school, seller, shop |
| holiday | 4 | carol, christmas, easter, new_year, thanksgiving |
| thin | 1 | autumn, diagonal, number_line, thanksgiving |
| life | 4 | husband, marry, wife |
| air | 1 | face, space |
| head | 1 | face, hat |
| leaf | 3 | autumn, thanksgiving |
| cow | 2 | milk |
| eye | 2 | face |
| foot | 2 | shoe |
| grass | 3 | green |
| look | 1 | flirt |
| nose | 2 | face |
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
