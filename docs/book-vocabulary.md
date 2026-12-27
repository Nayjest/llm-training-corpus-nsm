# From books to the NSM curriculum

Run `python -m nsm.book_coverage > coverage.csv` from the repository root.
It reads the vocabulary, renders the records in every available language
and applies the release split. Its 1,200 rows give each English lemma,
local headword, selected sense, definition count, deeper levels and
the number of times the target is actually asked. The situation count
collapses the two directions of the same task and repeated distractors.
After a build, `python -m nsm.book_coverage --datasets datasets > released.csv`
also checks that the generated questions and the targeted definition
records occur in the expected files and in no other split.

## Selection

The 200 `book:` entries in [world.yaml](../nsm/concepts/world.yaml)
before the four support terms are the frozen ranking. The source analysis
grouped files by title, preferred English where available and mapped
other languages to English lemmas. Each of eight categories has weight
1/8. Within a category a title's weight is proportional to one plus the
number of distinct selection lists recommending it. Each of 106 titles
contributes its 200 most frequent content words. Rank *r* receives
(201 − *r*) / 20,100 of the title's weight. The separate Simple English
Wikipedia collection was excluded from the vote. The generator needs
neither the source books nor a network connection.

The reference split for the initial 57 gaps was English 0.6.0. By
0.19.0, 152 of the 200 lemmas had a surface match. A match can be
incidental. For instance, leading zeros do not teach what one event
can lead to. Every selected sense therefore gets a question and a
positive example, even where an English token was already frequent.

## What counts as a meaning

Each language teaches 170 ranked entries through 167 distinct cards.
Three pairs share a card, `start/begin`, `return/back` and
`result/outcome`. The two sides of each pair have separate contexts.
The remaining 30 map to exponents of NSM primitives. They get examples
without circular definitions. Some are approximate lexical realizations
of the same primitive, such as `person` and `human` for SOMEONE. The
coverage report keeps these decisions visible.

A rank denotes one selected reading. Examples include mathematical
`power`, the spatial adjective `right`, the verb `form`, `present`
as a gift and `order` as a command. An alternative meaning of any one
of these needs its own examples. The `book:` prefix keeps card identities
separate from scene actions such as `put` or `leave`.

## Teaching order

| Level | 0 | 0.5 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ranked entries introduced | 30 | 10 | 47 | 44 | 27 | 16 | 14 | 7 | 5 |
| Application training records | 0 | 0 | 12 | 28 | 83 | 115 | 115 | 80 | 135 |

The level of a choice includes the other options. A question about
the next train to York, for instance, also has to wait for the word
“train”. The `context:` entries in [world.yaml](../nsm/concepts/world.yaml)
list the extra vocabulary that raises a question or a passage above
the level of its choices. These bounds are conservative for homographs.
The [English layer audit](../nsm/test_levels.py) checks the rendered
text, including the distractors. The release puts
definitions first at each level, in dependency order. The 90 new cards
use primitives and strictly earlier cards. The 20 new explanations
revisit a card after higher-level vocabulary becomes available. The
24 ranked entries with an alternative explanation include three existing
ones at the same level (`look`, `understand`, `force`). The order
implements prerequisite constraints. Whether a different sampling
distribution increases transfer requires a training experiment.

## Practice and validation

The two [record types](records.md#applications) add the following
records in each of the six languages.

| What the learner does | Train | Valid | Distinct passages |
| --- | ---: | ---: | ---: |
| Match a word and a situation in both directions, including four support words | 408 | 0 | 204 |
| Distinguish the original 57 targets in pairs | 352 | 0 | 114 |
| Interpret an additional situation for a seldom practised term | 12 | 0 | 12 |
| Apply a concept to independently written situations | 0 | 57 | 57 |

The twelve terms are `case`, `form`, `life`, `cause`, `possible`,
`law`, `object`, `action`, `variable`, `history`, `self` and `eye`.
Each had fewer than ten English training records in 0.19.0 outside
meaning, words, spelling and translation. The count was based on
lemmatized tokens excluding likely names. The new audit counts targets
directly.

Question wording, the number of options and the answer format vary.
The answer is a word, a letter or a quoted passage. Each term in a
word bank wins once, and each position wins once. Repeating a passage
against a different distractor adds no new situation to the coverage
count. For 131 ranked entries the extension adds one distinct training
situation, for twelve it adds two, and for 57 it adds three.

All renderings of a validation passage stay outside training, including
its uses as a distractor. The evaluator selects a passage by its
role and checks the requested answer using the visible text alone.
The [tests](../nsm/test_application.py) also corrupt answers and check
the separation of the two splits. A disjoint set of passages cannot
on its own rule out shortcuts or demonstrate generalization.
