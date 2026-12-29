# Proposal: bench cases for the packs and records no case reached

Status: **proposed**. Benchmark v3.0.0 adds 809 checks in 270 cases
(en 67, uk 70, es 66, pl 67); the owner decides
whether to keep the version, the new case fields and the rule of
`--check` below.

## 1. What v2.0.0 does not reach

A case reaches a scenario or record type when its `related` names it.
Against datasets 0.33.0, per language:

| Language | Types | Reached by 2.0.0 | Records unreached | Reached by 3.0.0 | Records unreached |
|---|---:|---:|---:|---:|---:|
| English | 178 | 91 | 34.6% | 153 | 11.9% |
| Spanish | 177 | 73 | 41.0% | 138 | 15.1% |
| Polish | 178 | 74 | 41.4% | 139 | 14.9% |
| Ukrainian | 182 | 72 | 43.9% | 141 | 14.8% |

What 3.0.0 still does not reach is mostly daily routines (`evening`,
`cold_morning`, `hungry_morning`), `about`, `shape`, and `translate`,
which the translate cases name only as `words` and `meaning`.

Packs no 2.0.0 case reached (3.0.0 reaches all of them but goals):

| Pack | Scenarios | en records |
|---|---|---:|
| choice | day_off, made_to_work, swim_sign, choose_job | 817 |
| social | return_favour, peer_pressure, good_name, morning_run | 727 |
| persistence | asked_twice, friend_persuades, rivalry | 600 |
| properties | pick_trait, swap_colors, sort_colors | 570 |
| scenes | room, on_and_under, traits_apart | 556 |
| hearing | overheard, heard_lie, did_not_hear | 538 |
| business | own_shop, repair_thing | 363 |
| goals | get_it | 195 |

Packs 2.0.0 mostly left unreached: belief (only `lying` of five scenarios), day
(2 of 8), holidays (4 of 13), ethics (1 of 4), effort (1 of 3), needs
(3 of 6), exchange (2 of 4), couple (3 of 5).

Record types with no case: `translate` (4,388 en records; the translate
cases name `words` and `meaning`), `access` (4,096), `about` (1,844),
`spelling` (1,688), `vocabulary` (1,447), `application`, `pretend`,
`numbers`, `propername`, `history`, `estimate`, `grid`, `steps`, `shape`,
and Ukrainian's `define`, `defrule`, `newword` and `name`. `meaning` has
14,675 records and 8 checks; `arithmetic` 8,346 and 9, none of them its
most common question ("Which number is less, 45 or 75?").

## 2. Skill, not recall

A new case must show that the model learned what the pack teaches, not
that it remembers train. Before the port, an audit of the English drafts
against train found three ways a case passes without the skill:

- **Recall.** Train holds the question with its answer: «What category
  does “carrot” belong to?», «What does “to lie” mean?», the city chain
  «Rome, Exeter, Riga…», a pebble game with 12 pebbles (train has 5 to
  40, each many times).
- **The usual answer of a form.** «Who told Paul to come in to work on
  Saturday?» → «The boss» is 94% of train's answers to that form; «Who
  gave Paul the money for the work?» → «The neighbor», 94%; «Why did …
  ask “What are you thankful for?”» → «Because it was Thanksgiving»,
  100%; «Who died?» → «Grandpa».
- **A constant yes or no.** Cases whose yes/no questions all want the
  same answer.

Each was changed: the twist makes the usual answer wrong (Grandpa pays,
Grandma dies, the witness keeps silent, an even ring of gears turns),
the range goes beyond train's (46 pebbles, a 12-metre wall, a surname
train never spells), or the question asks what the scenario never asks.
`--check` now keeps the rule for every case with `generalizes` (see
[bench/README](../../bench/README.md#skill-not-recall)). The case says
which of `transfer`, `twist`, `beyond` and `compose` it is, and the
score is summed by it.

The same rule, applied to v2.0.0's cases, finds nine questions that the
usual answer of their form passes: en `new_thing`, `up_high`,
`lend_back`, `alive`, «How does Tom/Daniel feel?» → «Happy» in
`para_1` and `para_10`, uk `para_3` and `para_6` («Радіє»), es
`para_3` («Contento»). They are left as they are: changing them changes
v2.0.0's checks, which is the owner's decision.

## 3. Decisions for the owner

1. Keep the new cases as benchmark v3.0.0 (a new major: the denominator
   changes), or keep them as a separate probe.
2. Keep the fields `subskill`, `form`, `generalizes`, and the score by
   `generalizes`.
3. Fix the nine v2 questions above in a later version, or leave them.
