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

## The book senses

The top 200 above are taught one by one, with written clues and passages.
The next few thousand words of the books come through
a network instead: each word is one record of
[`nsm/lexicon/senses.yaml`](../nsm/lexicon/senses.yaml), the same in
every language, and becomes a concept card defined through words defined
before it.

### Selection

`python -m nsm.lexicon.books --lang en` ranks the lemmas of the training
manifest's works (never the held ones) by their share of a work's
tokens. Every work weighs the same as any other of its category, and every
category the same as any other: a work's category is its title's
in `civilization_books/civilization_books.md`, or,
for a work the inventory does not list, what it is
([book_categories.tsv](../nsm/lexicon/sources/book_categories.tsv)). The
ranking is English: its works fall in seven of the eight categories, while
the Ukrainian ones are nearly all 19th-century literature, and the
two Ukrainian works of category 6 would weigh half of a Ukrainian ranking.
The 3,000 most frequent English content lemmas that are no card, no
prime and no function word were the candidates. The agents that wrote the network (below) kept 2,780 of them
and dropped 220 as no lemma of their own: inflected forms whose lemma is a
card ("used", "greater"), spellings of another candidate ("colour",
"favor"), function words ("upon", "thus"), names and abbreviations. A
merge dropped 205 more: what named nothing defined, a circle, a record the
same as another's, a relation that named a sense of the wrong part of
speech. 2,572 senses are left: 1,360 nouns, 586 verbs, 483 adjectives and
143 adverbs.

### The network

A record says what a sense is, in one of a few shapes:

```yaml
- {id: page, pos: noun, gloss: one side of a sheet of paper in a book, area: things, is: part, of: book, from: paper}
```

- a genus (`is`: a card, a sense, or a head: someone, something, place,
  part, time), a trait, and up to two relations: where its kind lives
  (`lives`) or is found (`in`), what it is a part of or a group of (`of`),
  what it is made from (`from`), what people do with it (`for`), what one
  of its kind does (`does`), what people do in such a place (`where`), a
  part it has (`has`);
- for a noun with no better genus, what happens when something or someone
  does what a verb says (`event`, `act`), or how much it is what an
  adjective says (`quality`);
- for a verb, a genus verb and how it is done (`how`) or to what (`what`);
  doing something so that it is as an adjective says (`make`), becoming
  so (`become`), or the same as a simpler verb (`same`);
- for an adjective, a very great degree of another (`very`), its opposite
  (`not`), or the same as another (`same`); for an adverb, the way of an
  adjective (`like`) or the same as another (`same`);
- or one to three lines of NSM English, with what they name in braces.

Each language's grammar says each shape in its own NSM (`senses` in
`grammar.yaml`), with the slot's form: «{X:sg.loc}» is the locative,
«{A:@G.sg.nom}» the trait agreeing with the genus. So a structured sense
needs nothing of a language but its word and forms. Lines of NSM English
are said in each language by hand. Of the 2,572, 1,913 are said in NSM lines
and 659 by the network: 268 by a genus, the others by a shape. Their
cards stand on the hand-written cards and on one another, from level 1
(907) to level 7 (381); a sense whose id was a draft card explicates it.

A verb takes its object as its language says it. Where a verb cannot go
without one, or takes another than "something", its source record says
it (`obj`): «комусь» of «допомагати», "someone" of "help", «con alguien»
of «casarse», «an etwas» of «sich erinnern». A template puts it where its
language puts an object (`{X:obj}`), and `act` says "something" where the
verb names none: «коли хтось комусь допомагає», "someone who uses
something", «Jemand nimmt plötzlich etwas». Next to its verb the object
goes after a word the grammar names a clitic («sich an etwas erinnert»,
«się czymś cieszy») and before the separated part of a German verb
(«stellt sich jemandem entgegen»). A quality or a `make` verb said of
people says so in the network (`who: someone`): "how brave someone is".

### Each language's words

`python -m nsm.lexicon.forms` writes `nsm/langs/<code>/senses.yaml`: every
sense's word, and every card's and prime's that a sense or a template
names, with the forms the templates take. They come from
`nsm/lexicon/sources/senses/<code>/` (the lemma, and the lines of a sense
said in NSM lines), from VESUM for Ukrainian, from the source records for
the forms of a Polish, German, Spanish or French noun, and from rules for
English, a Polish adjective's cases and a German adjective's endings. A
sense a language has no word of its own for is left out of that language
and nowhere else. `python -m nsm.lexicon.forms --lang pl --check <part>`
checks a source part, writing nothing: a word with no forms, a line that
names other cards than the English one, a word outside the language's
NSM, a word two cards share. Every sense, its word, its definition and its
forms were then read one by one in each language, as a native speaker reads
them, and fixed or left out where they failed. Each language has a word of its own for most of
the senses:

| | en | uk | pl | es | fr | de |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| senses defined | 2,572 | 2,347 | 2,428 | 2,377 | 2,398 | 2,408 |

A language leaves a sense out when its only word is a prime's exponent
(Ukrainian «великий» for "great"), a card's word or a more frequent
sense's (two senses never share a word), or when it has no distinct word
(German «laut» is both "loud" and "loudly"); and so a sense that names one
it left out. An adverb said as the way of an adjective ("quickly": in a
{quick} way) is said only where the two words share a stem: «повільно» is
«повільним способом», but «раніше» is no «попереднім способом» and goes
unsaid in Ukrainian. Only an adverb of manner is the way of an adjective:
one of frequency, degree, time or stance has lines of its own ("rarely":
not often, only very few times; "considerably": much, more than a little),
since «рідко» is no «рідкісним способом». A person known by what they do
is said in one line ("a reader": someone who reads), and a vocabulary
record does not ask what someone does where the answer is the word's own
stem ("An operator operates").

### Records

Each sense is a card like any other. `nsm.concepts` gives it its level
from what it names, so its definition comes after those of its words.
The meaning records ask it in each frame of `define`, and as a thing or a
person, and name it back; translation and conversation records draw it.
A structured sense also gets [vocabulary records](records.md#vocabulary):
its genus and each relation as a fact in a plain sentence, asked about in
another form of the word. A genus question offers beside the genus another
kind at its level ([siblings.yaml](../nsm/lexicon/siblings.yaml)): a
whale is an animal or a plant, a ship a boat or a car; a sense whose genus
has no kind beside it, "a piece", "a group", is not asked its genus.
A place is said where people do what its `for` says, not as a tool they
do it with: «У сараї можна щось запасати», «In einem Schuppen kann man
etwas aufbewahren», not «Сараєм», «mit einem Schuppen»; a place is a sense
whose genus is a place, a building, a house, a room, a boat or a vehicle,
or a kind of one. A word that says where one of it is with a preposition
of its own gives it in its source record (`at`): «на кухні», «по мосту»,
«na targu», "auf einem Markt", «sur un marché». Every sense is also
asked for its forms, which
its definition says only some of: a Ukrainian noun's fourteen from VESUM,
a Polish noun's twelve, a German noun's eight with its articles, a verb's
persons, an adjective's genders. And each language has a short list of
its own words that mean what a word it defines means
(`nsm/langs/<code>/same.yaml`): an older form or a function word the
definitions do not use, «знов» for «знову», "thus" for "so".

### Coverage

The share of the word tokens, lower case, whose form the train text of a
language has: of the training works, and of Belebele's passages and
questions (FLORES-200; the evaluation's text is never read to choose a
word).

| | train words before | added | training works before → after | Belebele before → after |
| --- | ---: | ---: | --- | --- |
| en | 3,172,181 | 210,759 (+6.6%) | 76.4% → 86.3% | 72.2% → 81.3% |
| uk | 2,624,061 | 186,849 (+7.1%) | 56.9% → 64.5% | 51.8% → 64.7% |
| pl | 2,649,035 | 199,039 (+7.5%) | 59.4% → 67.7% | 52.8% → 64.8% |
| es | 3,207,303 | 210,268 (+6.6%) | 72.6% → 79.0% | 70.0% → 79.6% |
| fr | 3,338,599 | 221,729 (+6.6%) | 74.0% → 81.1% | |
| de | 2,984,082 | 223,404 (+7.5%) | 71.8% → 77.4% | |

"Before" is the train text of datasets 0.25.0. The words added are those of the new records' training split, before
the release that makes them (`python -m nsm.book_coverage --senses`
counts the records). Where it stops short of 90%:

- **Words that are no content lemma.** Names (Valjean, Wokulski, Castorp),
  function words beyond the synonym lists ("such", "however", «аж»,
  «lecz»), and in the Ukrainian works the spelling of 19th-century
  editions («ј», «шчо») are no sense to define.
- **Forms the records do not say.** English, Spanish, French and German
  verbs are said in the infinitive and the present; their past forms are
  not. A Polish or a German adjective takes the cases its rules give, a
  Polish verb only three forms.
- **Senses chosen in English.** A Ukrainian or Polish word of the books
  with no English sense in the 3,000 is not taught: the Ukrainian works,
  19th-century literature, use «хата», «пан», «дід» far more than English
  books use "hut", "master" or "grandfather".
