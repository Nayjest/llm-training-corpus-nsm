# Concepts, levels and areas

Every meaning the corpus says beyond the NSM primes has a **concept
card** in [`nsm/concepts/`](../nsm/concepts/). The cards decide two
things:
- **the level** of a concept: how deep it sits above the primes;
- **the area**: what it is about.

From the levels follows the order in which a learner can meet the words.
From the areas follows whether the corpus is one connected world or a
set of vocabulary islands. The plan these cards serve is in
[proposals/expansion.md](proposals/expansion.md).

```text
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
  passes, and `people eat it` fails: «eat» is not a prime.
- **`lexicon`** — the Ukrainian lemmas of the layered dictionary
  ([`nsm/lexicon`](../nsm/lexicon/)) this card matches. Their layer must
  equal the computed level, and every molecule of the dictionary must
  have a card.
- **`needs`** — only on a card that has no explication yet: a draft list
  of the molecules it will need. Such a card is *planned*.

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

## What the scenes say

[`world.yaml`](../nsm/concepts/world.yaml) lists, for each id a scene
can contain, the primes and concepts a text says when it tells it:
- predicates: `give_n` says `give`; `be_at` says only BE (SOMEWHERE);
- objects, colours and parts of the day;
- relations (`in`, `on`, `under`) and counts;
- what people say in a talk: `hello` says `greet`, `thanks` says `thank`;
- question kinds.

An id that is a card id says that concept by itself. The check draws 40
scenes of every scenario, and 40 talks, and fails on an id that nothing
accounts for, so a new predicate cannot slip in unclassified. A talk
counts as one more scenario, «talk», of a pack «talk»: what it says is
the talk, not the scene its feeling comes from.

The same sample gives:
- how many scenes say each concept, and in which packs;
- the **level of a scene**: the highest level of what it says;
- the **area × area coupling**: how many scenarios say concepts of both
  areas.

## The circles

![Concepts by level and area](img/levels.svg)

Rings are levels; sectors are areas, grouped under arcs by their target
circle. A filled dot is said by the scenes. A ring dot is explained but
not said yet. A small grey dot is planned. Hover a dot in the opened SVG
to see its card.

The picture shows where the corpus stands. The scenes speak in words
of levels 2–4: things, food, furniture, colours, the parts of the day.
Those words stand on foundation molecules that no scene says yet: the
hand, the ground, the sky, growing, a plant. The next circles fill that
foundation first.

<!-- begin:levels -->
| Level | Cards | Said | Sampled scenes at this level |
|---|---|---|---|
| 0 | 65 primes | | 42 (0.9%) |
| 1 | 82 | 50 | 46 (1.0%) |
| 2 | 104 | 27 | 408 (9.1%) |
| 3 | 71 | 41 | 1724 (38.2%) |
| 4 | 46 | 23 | 1797 (39.9%) |
| 5 | 20 | 8 | 467 (10.4%) |
| 6 | 6 | 4 | 24 (0.5%) |
| 7 | 3 |  |  |
<!-- end:levels -->

## Coupling

![Coupling of areas](img/coupling.svg)

A row with few filled cells is an island. The rules of the plan:
- every concept is said by scenarios of at least two packs;
- every area shares scenarios with at least two areas that enter at
  the same or a lower level.

`--audit` lists what breaks them.

<!-- begin:notes -->
- **Said by one pack only:** add (arithmetic), afraid (base), allowed (rules), apologize (talk), autumn (calendar), brother (family), change_mind (talk), clock (clock), cook (work), count (work), day (calendar), divide (arithmetic), doctor (work), draw (work), drive (work), driver (work), even (arithmetic), forgive (talk), game (talk), get_well (work), goodbye (talk), greet (talk), help (talk), hide_and_seek (talk), hour (clock), ill (work), invite (talk), leave (places), less (arithmetic), letter (words), month (calendar), multiply (arithmetic), must (rules), odd (arithmetic), play (talk), quarter (arithmetic), question (words), read (work), season (calendar), sentence (words), sister (family), sorry (talk), spring (calendar), subtract (arithmetic), summer (calendar), tired (needs), today (calendar), tomorrow (calendar), tooth (day), week (calendar), winter (calendar), write (work), year (calendar), yesterday (calendar).
- **Areas held from below by fewer than two areas:** none.
<!-- end:notes -->

## Areas

<!-- begin:areas -->
| Area | Circle | Cards | Said | Explained | Planned | Levels |
|---|---|---|---|---|---|---|
| people — people and friends | 1 | 9 | 2 | 1 | 6 | 1–2 |
| feelings — feelings | 1 | 10 | 6 |  | 4 | 1–2 |
| knowledge — knowing and telling | 1 | 9 | 3 |  | 6 | 1–2 |
| search — hiding and finding | 1 | 5 | 3 |  | 2 | 1–2 |
| possession — giving and taking | 1 | 7 | 5 |  | 2 | 1–3 |
| home — home and places | 1 | 21 | 16 | 1 | 4 | 1–4 |
| things — things and toys | 1 | 9 | 8 |  | 1 | 2–3 |
| food — food | 1 | 22 | 19 | 1 | 2 | 1–5 |
| looks — colours | 1 | 7 | 7 |  |  | 1–4 |
| quantity — counting | 1 | 2 | 2 |  |  | 1–2 |
| time — time of day | 1 | 10 | 8 | 1 | 1 | 3–5 |
| body — the body | 2 | 15 | 4 | 3 | 8 | 1–3 |
| needs — needs of the body | 2 | 10 | 8 |  | 2 | 1–3 |
| routine — the day's routine | 2 | 9 | 8 | 1 |  | 2–4 |
| talk — greetings and everyday talk | 2 | 11 | 10 |  | 1 | 1 |
| nature — sky, ground, water, weather | 2 | 13 | 3 | 5 | 5 | 1–3 |
| plants — plants | 2 | 7 |  | 4 | 3 | 1–3 |
| animals — animals | 2 | 9 |  | 2 | 7 | 1–2 |
| shape — shape and feel of things | 2 | 7 |  | 4 | 3 | 1–2 |
| group — play and the group | 3 | 9 | 4 |  | 5 | 1–3 |
| family — family | 3 | 8 | 6 |  | 2 | 2–4 |
| work — work and professions | 3 | 11 | 6 | 2 | 3 | 1–5 |
| rules — rules and duties | 3 | 5 | 2 | 1 | 2 | 1–2 |
| calendar — week, month, year, seasons | 4 | 9 | 8 |  | 1 | 4–6 |
| sky — the Earth and the sky | 4 | 4 |  |  | 4 | 2–4 |
| life — the life cycle | 4 | 6 |  |  | 6 | 1–5 |
| matter — water, ice, steam, materials | 4 | 10 |  |  | 10 | 2–4 |
| money — money and buying | 4 | 5 |  |  | 5 | 2–5 |
| holidays — holidays | 4 | 7 |  |  | 7 | 4–7 |
| language — language | 5 | 10 | 6 |  | 4 | 1–4 |
| mathematics — mathematics | 5 | 14 | 9 |  | 5 | 1–5 |
| physics — physics | 5 | 8 |  |  | 8 | 1–4 |
| science — science | 5 | 5 |  |  | 5 | 1–3 |
| geography — geography | 5 | 15 |  |  | 15 | 2–5 |
| history — history | 5 | 4 |  |  | 4 | 5–7 |
| computers — computers and Python | 5 | 10 |  |  | 10 | 2–4 |
<!-- end:areas -->

## Foundation gaps

Concepts no scene says yet, with the said concepts whose explications
stand on them. They are the first candidates for new scenarios.

<!-- begin:gaps -->
| Not said yet | Level | Said concepts that stand on it |
|---|---|---|
| sky | 1 | autumn, blue, breakfast, clock, day, dinner, egg, evening, hour, month, morning, season, spring, summer, today, tomorrow, week, white, winter, year, yellow, yesterday |
| sun | 2 | autumn, breakfast, clock, day, dinner, evening, hour, month, morning, season, spring, summer, today, tomorrow, week, winter, year, yellow, yesterday |
| ground | 1 | apple, autumn, carrot, cucumber, egg, flower, fruit, green, juice, pear, plum, spring, vegetable, white, winter |
| grow | 1 | apple, autumn, carrot, cucumber, flower, fruit, green, juice, pear, plum, spring, vegetable |
| plant | 2 | apple, autumn, carrot, cucumber, flower, fruit, green, juice, pear, plum, spring, vegetable |
| mouth | 1 | brush_teeth, candy, cup, drink, face, juice, milk, pill, thirsty, tooth |
| child | 1 | ball, brother, candy, doll, hide_and_seek, sister, teacher, toy |
| woman | 1 | brother, father, grandfather, grandmother, mother, sister |
| man | 1 | brother, father, grandfather, grandmother, sister |
| clothes | 2 | dress, hat, jacket, sweater |
| fire | 1 | cook, cook_food, red, soup |
| hard | 1 | brush_teeth, key, plum, tooth |
| leg | 1 | chair, jacket, run, sweater |
| make | 1 | bread, drive, driver, juice |
| night | 3 | breakfast, dinner, evening, morning |
| tree | 3 | apple, autumn, pear, plum |
| long | 1 | carrot, cucumber, pencil |
| animal | 1 | egg, milk |
| car | 2 | drive, driver |
| flat | 1 | shelf, table |
| head | 1 | face, hat |
| round | 1 | apple, ball |
| snow | 2 | white, winter |
| bird | 2 | egg |
| boy | 2 | brother |
| cow | 2 | milk |
| door | 2 | key |
| eye | 2 | face |
| girl | 2 | sister |
| grass | 3 | green |
| leaf | 3 | autumn |
| nose | 2 | face |
| sit | 2 | chair |
| sweet | 2 | candy |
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
