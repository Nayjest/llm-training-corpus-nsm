# Changelog of the datasets

The newest version comes first. `python -m nsm.release` takes it from
here and writes it into `stats.json` and `README.md`, with the sha256 of
every file. A pull request that changes `datasets/` adds a version here
before it runs the release, and CI checks the step
(`python -m nsm.version --since <base>`):

- **major** when the format changes: the files, how a record is laid
  out, the splits;
- **minor** when a record changes: any file of a language's folder;
- **patch** when only the metadata changes: `stats.json`, `README.md`.

Each version is tagged `datasets-v<version>` in git.

## 0.40.0 - 2027-01-02

`shape` draws on grids of 20, 28 and 36 cells a side instead of 64, 80
and 100. A cell is about a token, so a record is now 500 to 1,500 tokens
and a run reads it in a row of 2,048 (`[books] records`). Before, every
`shape` record was 4,000 to 10,000 tokens and no row took it. The point P
keeps a margin from the lines that grows with the grid.

A typed question's slip that would make the euphony change the word
next to it is drawn again. In French this gives «est-ce qu'Emilie va dans
une école de musiquee» where 0.39.0 had «est-ce que Emilie va dans une
école de umsique». A few records of each language change.

## 0.39.0 - 2027-01-02

Each language gains 320 pairs of waiting-list stories in `composed`.
Changing the priority rule, order of requests, size of a group or a
decision to withdraw affects one answer and leaves another unchanged.
Each story states what happens to confirmed places. Questions are
published separately and a whole event pattern stays in one split.
The six languages gain 5,760 training records, 1,080 validation records
and 840 probes. All 684,604 earlier records remain in their original splits.

## 0.38.0 - 2027-01-01

All six languages gain four grouped types. `roles` changes one fact and
checks both an affected and an unaffected answer. `guided` pairs dialogues
with standalone questions. `composed` continues a pickup with requests and
gifts. `lesson` asks about capacity and timetable changes in twelve settings.
Validation reserves the workshop and cinema within this type. Probes reserve
the ferry and weather forecast. All four types enter standard training.

## 0.37.0 - 2027-01-01

All six languages gain multi-turn dialogues, paired stories with swapped
objects and a fixed sample of contrast families. Each group stays in one
split. The `group:` tags link its records in `records.yaml`. The standard
trainer uses live contrast in place of the fixed training sample.
French table definitions now distinguish a data table and its rows.

## 0.36.0 - 2026-12-31

`records.yaml` gains a `tags` field. Every record
whose item has tags lists them, sorted, in every type. Tags say what a
record shows, for example a structured record's family, format and
schema, so a report can count results by them. Nothing else of the
layout changes.

A new record type, `structured`, teaches data formats
([proposal](https://github.com/Nayjest/llm-training-corpus-nsm/blob/main/docs/proposals/formats.md),
[#560](https://github.com/Nayjest/llm-training-corpus-nsm/pull/560),
[#572](https://github.com/Nayjest/llm-training-corpus-nsm/pull/572),
[#574](https://github.com/Nayjest/llm-training-corpus-nsm/pull/574)–[#578](https://github.com/Nayjest/llm-training-corpus-nsm/pull/578),
[#580](https://github.com/Nayjest/llm-training-corpus-nsm/pull/580),
[#581](https://github.com/Nayjest/llm-training-corpus-nsm/pull/581)).
Its formats are Markdown tables, lists and headings, CSV, TSV, JSON,
YAML, `key: value` lines, aligned text, and HTML tables and lists.
People described in sentences serve as a source too. A record has one
of four tasks:

- read: look up a cell, filter, count, sort or answer yes or no;
- transform: select, filter, sort or add a column, in the same format;
- convert: write the same rows in another format, names kept as they
  are;
- repair: say whether the data is valid, where a mistake is, and give
  the fixed text.

JSON and YAML keys are English in every language, while tables use the
record's language. Answers that are data come in a fenced block. The
`probe.txt` file gains the structured records that show a hold-out of
`nsm/core/structured/schemas.yaml`, tagged `structured:held`.

A check of the data gets a statement as its answer, and the wordings
of repair records agree with their nouns in every language
([#589](https://github.com/Nayjest/llm-training-corpus-nsm/pull/589)).

The stories gain more causes, and either partner can now be named
first in a couple's opening line
([#573](https://github.com/Nayjest/llm-training-corpus-nsm/pull/573)).
An opening may now be left out, and a new line, "X lived next door
to Y", names either person first. Because of that, the opening no
longer gives away who invites, asks or helps
([#588](https://github.com/Nayjest/llm-training-corpus-nsm/pull/588)).
A parent who tells a child what to do, and the neighbour with the
ladder, are no longer always named second: a story may open with "Grandma
was at home with Rod" or "The neighbor had a ladder"
([#593](https://github.com/Nayjest/llm-training-corpus-nsm/pull/593)).
A time of day everyone knows is marked as common sense, while the
time of an arbitrary detail is drawn from the part of the day that
fits ([#587](https://github.com/Nayjest/llm-training-corpus-nsm/pull/587)).
Two questions in a row no longer start with the same opening phrase,
and a count question no longer reveals its answer through the
wording chosen for it
([#584](https://github.com/Nayjest/llm-training-corpus-nsm/pull/584)).
The question alone now answers fewer story records.

## 0.35.0 - 2026-12-31

Two new stories about pairs of objects in all six languages
([#552](https://github.com/Nayjest/llm-training-corpus-nsm/pull/552)).
In `took_one_of_two` someone takes one of the items the owner left at
home and goes out with it. In `moved_one_of_two` someone moves one
item to another spot. The owner can be thinking of either item. The
question about its original location survives the question limit.

Two more stories give familiar animal sounds another cause
([#549](https://github.com/Nayjest/llm-training-corpus-nsm/pull/549)).
A cat can meow to go out (`let_cat_out`) and a dog can bark for food
(`hungry_dog_barks`). The order in which the opening names people
varies. Questions with the same meaning draw from the same wordings
across scenarios, and stories ask less often about needs already met.

The expanded pool changes the seeded draw of stories. Retellings also
distinguish articles and location adverbs from repeated nouns.

Hiding an object clears the other person's old knowledge. After
finding it, a person can no longer be told where it is on the
grounds that they do not know. A person taking an object is nearby
when the next part of the story begins
([#541](https://github.com/Nayjest/llm-training-corpus-nsm/pull/541)).

Framed yes-no questions draw their wording from both the scene and
the proposition. Identical claims can use different frames across
stories and talks. Rewording a record can change its hash-based split.
In `fetch` and `wash_rule` the story can end before the meal, and in
`eat_and_drink` someone who has just a drink remains hungry
([#553](https://github.com/Nayjest/llm-training-corpus-nsm/pull/553)).
If a meal leaves only one question to ask, the story keeps it even
when the need was met
([#562](https://github.com/Nayjest/llm-training-corpus-nsm/pull/562)).

Ukrainian descriptions of moving an object into a backpack or chest
now choose the preposition from the preceding sound
([#550](https://github.com/Nayjest/llm-training-corpus-nsm/pull/550)).
The new return-order pairs and grouped visit descriptions
([#551](https://github.com/Nayjest/llm-training-corpus-nsm/pull/551))
are generated during training and are separate from these file counts.
Standard training recipes now use these contrast families by default
([#540](https://github.com/Nayjest/llm-training-corpus-nsm/pull/540)).

## 0.34.0 - 2026-12-30

Generators past their old limits, two new record types and more
wordings, from the weak spots of the L 0.33.0 model
([#535](https://github.com/Nayjest/llm-training-corpus-nsm/pull/535),
[#537](https://github.com/Nayjest/llm-training-corpus-nsm/pull/537),
[#538](https://github.com/Nayjest/llm-training-corpus-nsm/pull/538),
[#539](https://github.com/Nayjest/llm-training-corpus-nsm/pull/539)):

- `clock` moves up to twenty-three hours and `calendar` up to three
  weeks, a move past the dial or whole weeks also asked around them;
  a worked record goes to `valid` with any of its pairs.
- Counting stories in two or three steps, by one person or several,
  a gift given back said so; two opening lines told alike come in
  either order.
- `relation` tells two pairs nothing joins in a fifth of its born
  records; `mind` moves eight things among eight places and asks
  «knows» of the one who will look; gcd draws its divisor first.
- mind, logic, sequence, predict, relation, episode and people have two
  to four times their records.
- New `transfer` records: the same words in two situations, analogies,
  what carries over through a feature that matters and what does not,
  how far a generalization from examples goes.
- New `instruct` records: lists and texts edited turn by turn,
  conditions, several steps in one turn, rules kept across turns,
  impossible instructions refused.
- Sums typed in digits close in six closers of their language or in
  «⇒ n.», drawn apart from the wording; conversations are twice as many,
  their stories of twenty scenarios, and carry the tags of the story
  they tell.
- Story questions in more wordings: requests, the thing first, lead-ins,
  tags, a statement then «why»; German and French ask each in three to
  five. The bench's `para_new` asks other wordings since v4.0.0
  ([#536](https://github.com/Nayjest/llm-training-corpus-nsm/pull/536)).

## 0.33.1 - 2026-12-29

This tag pins the first [contrast family exports](../docs/contrast.md)
([#530](https://github.com/Nayjest/llm-training-corpus-nsm/pull/530)).
The six language folders, access rotation inventories and book manifests
are unchanged from 0.33.0. The optional chats use part of the existing
chat budget in `qwen3-l-families`. The default recipes stay the same.

To reproduce the three JSONL files from this tag, run these commands
from the repository root in the training environment on CPU.

```bash
python -m nsm.contrast --split valid --seed 7 --each 32 --pairs --out nsm/out/family-valid
python -m nsm.contrast --split probe --seed 7 --each 32 --pairs --out nsm/out/family-probe
python -m training.contrast --seed 0 --chats nsm/out/family-train.jsonl --out nsm/out/family-cost.json
```

| File under `nsm/out/` | Contents across six languages | SHA-256 |
|---|---|---|
| `family-train.jsonl` | 72,788 chats, including 63,044 standalone questions | `4b22d0d77a06fa1140409f566e3c87083e866b331eb30109b0380eeeadf7aff3` |
| `family-valid/pairs.jsonl` | 11,946 pairs | `75ba5c905dffb4b41a8dcc2146a2e7de8e30036eec5d4bd3ec170f26bd3bbfed` |
| `family-probe/pairs.jsonl` | 12,016 pairs | `76f758b614dd195eacdca56f32ed3ac722153f34487a4296aece1c71e34d4b45` |

## 0.33.0 - 2026-12-29

Standalone questions about concepts and their connections
([#521](https://github.com/Nayjest/llm-training-corpus-nsm/pull/521)).
Each language gets 4,096 new records across the three splits. Together
they add 23,694 training, 667 validation and 215 probe records.

The release also pins the complete access inventory for
[training rotation](https://github.com/Nayjest/llm-training-corpus-nsm/pull/525).
Over ten epochs, the trainer rotates eligible questions within the
original token budget and replays the basic operations. The rotation
leaves validation and probe unchanged.

Two Ukrainian `known` questions have different simulated typos. The
Tiber question stays in training. The Baghdad question moves from
validation to training. Both answers are unchanged.

## 0.32.0 - 2026-12-29

The book senses say a place where it is, and read right in their slots
([#518](https://github.com/Nayjest/llm-training-corpus-nsm/pull/518)).

- **A place is where people do something, not a tool.** «У сараї можна
  щось запасати», «W szopie można coś przechowywać», «In einem Schuppen
  kann man etwas aufbewahren», no longer «Сараєм», «Szopą», «Mit einem
  Schuppen». A word says where one of it is as its language does: «На
  кухні можна готувати», «По мосту можна щось перетинати», «На фабриці
  люди щось виробляють», «Na targu jest dużo sprzedawców», «Auf einem
  Markt…», «Sur un siège, les gens sont assis».
- **Ukrainian locatives of things are no datives**: «у сараї», «на
  ринку», «у будинку», no longer «у сараєві», «на ринкові».
- **Words that read wrong in a slot are replaced.** Ships, vans and
  horses transport, a shed stores: «На кораблі можна щось перевозити»,
  "People use a shed to store something". «Гальмом можна щось
  зупиняти», «Mit einer Bremse kann man anhalten», «Un frein sert à
  s'arrêter». «Художник малює фарбами», «Ein Künstler malt». A nut is
  «твердий плід», «un fruto duro»; a beetle has «pancerze», «Panzer»,
  «carapaces»; a trip is "a short journey". Rely is "to depend on
  something", «залежати від чогось».
- **Senses no word says right are left out**: Ukrainian and Polish
  resolve and gaze, Spanish and French whisper. Senses said: en 2,572,
  uk 2,347, pl 2,428, es 2,377, fr 2,398, de 2,408.

## 0.31.1 - 2026-12-29

The default book mix gains [Spanish and Ukrainian readings](../civilization_books/READINGS.md)
([#513](https://github.com/Nayjest/llm-training-corpus-nsm/pull/513)).
The release pins both extra training manifests in `stats.json`, the
constitutions' and the readings'. 0.31.0 was built before #513 and pins
only the constitutions. Generated records are unchanged.

## 0.31.0 - 2026-12-29

The book senses say the object each verb takes
([#514](https://github.com/Nayjest/llm-training-corpus-nsm/pull/514)).

- **A verb takes its object as its language says it.** Assistance is
  «Це те, що відбувається, коли хтось комусь допомагає», no longer
  «…коли хтось щось допомагає». A student is «Той, хто щось вивчає», a
  user "Someone who uses something". «Un caballo sirve para llevar
  algo», «Jemand nimmt plötzlich etwas», «kiedy ktoś się czymś cieszy».
- **Qualities of people are said of someone**: "How brave someone is",
  «Наскільки хтось сміливий». Tiring, frightening and curing are done to
  someone else.
- **Extension has a definition of its own** in every language. It was
  the act of stretching.
- **Ukrainian present slots say the present**: «карає», «вибирає»,
  «народжується», no longer the future «покарає»; «віддає перевагу», no
  longer «віддавати перевагу».

## 0.30.0 - 2026-12-29

The book vocabulary of 0.26.0, reviewed
([#504](https://github.com/Nayjest/llm-training-corpus-nsm/pull/504), [#508](https://github.com/Nayjest/llm-training-corpus-nsm/pull/508)).

- **Every sense read one by one in every language.** Its word was
  checked against its sense, its definition for truth and native
  phrasing, and its forms. 172 English senses changed, and between 225
  and 559 source records in each other language. More senses are said in
  every language: en 2,572, uk 2,349, pl 2,430, es 2,378, fr 2,399, de
  2,408.
- **Adverbs that are no adverbs of manner** have definitions of their
  own. «Рідко» is «Не часто, тільки дуже мало разів», no longer
  «Рідкісним способом».
- **Genus questions offer a kind at the genus's own level**: «Кит — це
  рослина чи тварина?», not «тварина чи кіт».
- **Plainer definitions and facts in every language.** A maker is «той,
  хто виготовляє». Pigs live «на фермах», sugar is made «з рослин»,
  trickling is something that flows slowly.

## 0.29.0 - 2026-12-29

The default book mix gains [constitutions and constitutional acts](../civilization_books/CONSTITUTIONS.md)
in all six languages. The release pins the extra training manifest in
`stats.json`. Earlier releases retain their original selection. Generated
records, evaluation texts, reading questions and sampling limits are unchanged.

## 0.28.0 - 2026-12-28

The second round of lever L4: the moves of a conversation the first
records did not teach
([#494](https://github.com/Nayjest/llm-training-corpus-nsm/pull/494)).

- **«А в Остапа?» in stories.** After how many one person has, how many
  the other person has of the same thing, asked bare or as the user
  correcting it («Ні, я про Остапа.»).
- **«А друга?» in stories.** Half the bare follow-ups about the second
  of two things of one kind call it «друга», "the other one".
- **Stories in chats.** Four in ten chats with a text tell a story of
  the scenarios. Most of those with two topics after it ask one of its
  questions again at the end, «А чому тато дав Ірині огірок?», and not
  with the story.

## 0.27.0 - 2026-12-28

[Maps and containers](https://github.com/Nayjest/llm-training-corpus-nsm/pull/463)
in all six languages. Of the 120 grid pictures per language, 60 now
give a legend of three named places. Each of the 18 places appears ten
times. Stories can put things in backpacks and suitcases. In the belief
stories a person can also move a map. The validator reads the legend,
the coordinates and the events back from the text.

## 0.26.0 - 2026-12-28

The words of the training books, each defined through simpler words:
path 3 of the plan against the wording gap of F33
([#473](https://github.com/Nayjest/llm-training-corpus-nsm/pull/473)).

- **About 2,400 book senses a language** (2,571 in English, 2,273 in
  Ukrainian), ranked from the training works only, never the held
  ones. Each is defined through words defined before it, so it takes a
  level after them, and the definitions come through `meaning`, so
  translation and conversation records draw them too.
- **A new record type, `vocabulary`.** A fact of a sense in a plain
  sentence and a question about it («Сокири роблять з металу. — З чого
  роблять сокири?»), its forms («Як відмінюється слово «бджола»?»), and
  for an older or function word the books use, the word it means
  («знов» is «знову», "upon" is "on").
- **Coverage.** The share of word tokens of the training books whose
  form the train text has rises by 5.6–9.9 points (English 76.4% →
  86.3%, Ukrainian 56.9% → 64.5%); of Belebele, by 9.1–12.9 points.
  The corpus grows by about 7% in words.

## 0.25.0 - 2026-12-28

Longer conversations that keep a thread, lever L4 of
docs/proposals/dialogue.md
([#478](https://github.com/Nayjest/llm-training-corpus-nsm/pull/478)).

- **Corrections.** The user corrects what or whom they asked of: half
  of a story's follow-ups about the second thing ask «Ні, я про ключ.»
  instead of «А ключ?». A new follow-up shape asks the same question of
  the other person, «Вибач, я хотів дізнатися про Уляну.».
- **A pronoun two turns back.** Another new shape asks who has it,
  then the other person by name, then the first by their pronoun.
- **Longer chats.** Three in ten conversations have one topic more, up
  to four. Some go back to their text at the end, two topics on, and
  some ask which capital came first or last.

## 0.24.0 - 2026-12-28

Each fact in many forms, and stories put together from independent
choices: two of the three paths against the wording gap of F33, where
a fact asked as the records ask it is answered 40–44% of the time and
asked another way 28–32%.

- **Each fact and question in many forms**
  ([#466](https://github.com/Nayjest/llm-training-corpus-nsm/pull/466)).
  In `geography`, `about`, `known`, `logic` and the chat kinds built on
  its predicates (`unknown`, `followup`, `form`, `hello`), `relation`
  and `history`, a fact is said in one of several forms: another verb
  («мешкає», "attends"), another construction, both directions of a
  relation, a fact told in a two-person dialogue. A question asks any
  slot, a choice of two, a follow-up with the place left out, or an
  indirect request. Of 800 `unknown` records, 398 ended with «Де живе
  X? — Невідомо.»; now 16 do.
- **Sentences from independent choices**
  ([#465](https://github.com/Nayjest/llm-training-corpus-nsm/pull/465)).
  Stories and talks draw their rhythm, connectives, clause order, word
  order and reported speech from a new `compose` section of each
  `grammar.yaml`. Told 400 times, one scene gives three to five times
  as many distinct texts as before.

## 0.23.0 - 2026-12-28

Pretend records beyond geography, and a chat that says which languages
it speaks and which days a week has.

- **Pretend beyond geography**
  ([#457](https://github.com/Nayjest/llm-training-corpus-nsm/pull/457)).
  This adds 206 records a language in uk, en, es and pl: 212 drawn, six
  of them the same as another. In 120 drawn, a thing of the science
  world is turned around in a game or a tale: a ball is alive, a flower
  needs no water, a table sinks. The text answers a yes
  or no, and «А насправді?» the science world. In 92, a pet is named as
  a capital: «Де зараз Каїр?» is answered from the text and «А де місто
  Каїр?» from the world. The grounding probe's names (Tokyo, Sofia,
  Kingston, Santiago) and its metal key stay out.
- **Which languages, and which days**
  ([#451](https://github.com/Nayjest/llm-training-corpus-nsm/pull/451)).
  «Які мови ти знаєш?» is answered with the languages the corpus
  speaks, and «Які це?» after how many days, months or seasons with
  their names, in all six languages; de and fr grow by 20 and 24
  records.

## 0.22.0 - 2026-12-28

Levers L1 and L2 of docs/proposals/dialogue.md: questions worded more
than one way, and records that hold a game's fact and the world's
([#450](https://github.com/Nayjest/llm-training-corpus-nsm/pull/450)).

- **Several wordings of the main questions.** Where, who, why, a yes or
  no, how one feels, how many and what is there are each asked in four
  to seven wordings in uk, en, es and pl («Де книжка?», «Де зараз
  книжка?», «Цікаво, де книжка?», «Підкажи, де книжка.»). A question
  keeps one wording, drawn by what it asks. None is a wording of the
  bench's unseen `para_new` probe. Dictionary records keep the first
  wording.
- **Pretend.** A new type, 300 records a language in uk, en, es and pl:
  a geography fact turned around in a game or a tale, asked of the text,
  then «А насправді?» answered from the world.

## 0.21.0 - 2026-12-27

Book vocabulary in English, Ukrainian, Spanish, Polish, German and French
([#437](https://github.com/Nayjest/llm-training-corpus-nsm/pull/437)).

- Teach 90 additional concepts and 20 further explanations of concepts
  already introduced. Order explanations by the concepts they use.
- Match words and passages in both directions. Keep 57 independently
  written passages per language for validation, including as distractors.
- Keep German WANT and French MOUTH available to definitions while
  holding out names and the forms of the French word for a loop.

## 0.20.0 - 2026-12-27

The probe's held-out facts kept out of train in every form, and German
and French brought level with the other languages.

- **Held-out facts, in steps too**
  ([#432](https://github.com/Nayjest/llm-training-corpus-nsm/pull/432)).
  A record goes to `probe` when its text shows 3 + 4, 2 + 6 or 6 × 7
  anywhere: in a step («4+3=7» in a ring, «7 - 4 = 3» in an answer),
  said in words («сім мінус три»), or as a symbolic record's own problem
  in any form («Помнож шість на сім»). About 160 records a language
  move from `train` and `valid` to `probe`; no record's text changes.
- **German questions in the Perfekt**
  ([#429](https://github.com/Nayjest/llm-training-corpus-nsm/pull/429)).
  Questions about a story, and answers that retell an event, are in the
  Perfekt, the narration stays in the Präteritum; «kein» for a first
  mention in a negative clause, and a title in the dative after «mit».
  Other languages change only in their records that ask or answer in
  German.
- **German and French, level with the others**
  ([#435](https://github.com/Nayjest/llm-training-corpus-nsm/pull/435)).
  Their own holidays (Heiligabend, Nikolaustag; l'Épiphanie, le
  réveillon), so de and fr tell 137 scenarios like en, pl and uk; German
  and French surnames grow from about 1,700 to 6,000 and first names to
  820 a gender; German reported speech in the Konjunktiv; a question
  quoted later in a chat is that turn character for character, in every
  language. A scenario of children alone (`children: true`) never names
  them as adults. en, es, pl and uk change only in their records with
  two languages and in chat quotes.

## 0.19.0 - 2026-12-27

German and French.

- **Two more languages**
  ([#423](https://github.com/Nayjest/llm-training-corpus-nsm/pull/423)).
  `datasets/de` and `datasets/fr` hold every record type the other
  languages have: stories (135 of the 142 scenarios: German and French
  keep no holiday of their own yet), talks, every one-pass type,
  definitions, the chat types and the records with two languages.
- **Every language gains German and French** in its records with two
  languages: translations to and from them, questions asked in them, chats
  that go on in them, their words and sentences named.

## 0.18.0 - 2026-12-27

Records with two languages, and numbers in words that carry a skill
from digits to words.

- **Translation**
  ([#416](https://github.com/Nayjest/llm-training-corpus-nsm/pull/416),
  [#417](https://github.com/Nayjest/llm-training-corpus-nsm/pull/417)).
  A new type, `translate`: a scene told in one language, then again in
  another, 2,400 records a language, in three shapes (the request then
  the text, the text then the request, one line in quotes). The people
  are named from pairs both languages list.
- **Questions and chats in two languages, words across languages**
  ([#419](https://github.com/Nayjest/llm-training-corpus-nsm/pull/419)).
  One story or talk in ten is asked in two languages: its text in one
  and its questions in the other, or its first question asking to be
  answered in another language. One chat in ten goes on in another
  language, half of them asking for it first. `translate` gains 2,000
  records with no text a language: a card's word into another language,
  a word of another language explained, and the language a sentence is
  in. The two tellings of a scene make the same choices of what to say,
  and pack wordings that said other things in one language are fixed
  («karta z imieniem», "melted and turned into water", «можна liczyć»,
  and others).
- **Numbers in words**
  ([#418](https://github.com/Nayjest/llm-training-corpus-nsm/pull/418)).
  Ten more symbolic kinds in words, 25 in all, 104 symbolic kinds:
  chains of sums and differences, expressions with a product of the
  table, powers, factorials, gcd, primes, products of digits and sums of
  ones. A fourth form, `via`, for the 17 kinds in words whose problem is
  an expression: asked in words, worked in digits first, answered in
  words («Помнож десять на чотири. Спершу запиши цифрами.» →
  «10*4=40, тобто сорок.»). Records of the other kinds in words keep
  their problems; some are drawn in another form.

## 0.17.0 - 2026-12-21

The rest of the chat gaps of docs/proposals/chat-gaps.md: the questions
after a story or a talk typed as people type them, and conversations
that ask what the corpus knows of a thing.

- **Typed questions after a text**
  ([#408](https://github.com/Nayjest/llm-training-corpus-nsm/pull/408)).
  One story or talk record in four has every question typed: lower
  case, no final mark, and one typed question in five with a slip
  («хто попрросив в Алевтини телефон»). The text and the answers stay
  as written.
- **What it knows of a thing, in a conversation**
  ([#409](https://github.com/Nayjest/llm-training-corpus-nsm/pull/409)).
  Half the time, a question of `known` in a conversation is one of
  `about` instead: 211 of the 1,200 chats a language. `about` no longer
  asks about Python and ASCII, names of code in another script.

## 0.16.0 - 2026-12-21

The chat gaps of docs/proposals/chat-gaps.md: facts asked in every
shape, a world of 50 countries, what the model knows of a thing with no
text, typed questions with typos, longer conversations about the chat
itself, and arithmetic with its steps. About 4,900 more records a
language, 8% more records and 5% more text: `known` 334 → 3,030,
`geography` 287 → 606, `about` 1,151 new, `conversation` 480 → 1,200.

- **Facts in every shape**
  ([#394](https://github.com/Nayjest/llm-training-corpus-nsm/pull/394)).
  `known` asks every fact in every wording, written and typed, offers a
  fact for a yes or no («Столиця Франції — Рим?» — «Ні, Париж.») and
  follows one up («А Італії?», «А якою мовою там говорять?»).
- **50 countries**
  ([#397](https://github.com/Nayjest/llm-training-corpus-nsm/pull/397)).
  The world has 50 countries on six continents and eleven rivers through
  capitals. `geography` draws 400 pairs of countries, and two countries
  of one language are named in one sentence («В Іспанії та в Аргентині
  говорять іспанською.»).
- **Its name**
  ([#398](https://github.com/Nayjest/llm-training-corpus-nsm/pull/398)).
  `hello` answers «Як твоє ім'я?» and «Ти людина?»: «У мене немає імені:
  я програма.»
- **What it knows of a thing**
  ([#399](https://github.com/Nayjest/llm-training-corpus-nsm/pull/399),
  [#400](https://github.com/Nayjest/llm-training-corpus-nsm/pull/400)).
  The new kind `about` covers three kinds of question. «Розкажи про
  котів.» gets the card's explication and what the worlds say of the
  thing; a country gets its continent, capital and language. «Розкажи
  щось цікаве.» gets one fact. A «why» with no text gets the answer the
  explanations give, or «Не знаю.» where no world answers it.
- **Typed questions and typos**
  ([#404](https://github.com/Nayjest/llm-training-corpus-nsm/pull/404)).
  A quarter of the chat records type their first question as people type
  it. One typed question in five has one slip in a word of its wording:
  «скажи, яка столииця анголи».
- **Conversations**
  ([#405](https://github.com/Nayjest/llm-training-corpus-nsm/pull/405)).
  There are 1,200 conversations a language, up from 480, and half ask
  about the chat itself. That includes the question before the last, the
  last answer quoted, and how many questions there were.
- **Arithmetic with its steps**
  ([#406](https://github.com/Nayjest/llm-training-corpus-nsm/pull/406)).
  Two operations are answered with their two steps: «2 × 5 = 10, 26 - 10
  = 16. Отже, 16.». A two-digit sum typed in words gets its steps in
  words.

## 0.15.0 - 2026-12-18

The symbolic records say fifteen of their skills in words too: 600 more
records a language, about 0.4% of the train tokens (symbolic 2.8% in
all) ([#377](https://github.com/Nayjest/llm-training-corpus-nsm/pull/377)).

- **15 kinds in words**, each the problems of a digit kind with the same
  canonical key: counting, the next number of a count, sums, differences,
  comparisons, the times table, products by tens and hundreds, divisions
  with their remainders, remainders, digit sums, primes, progressions,
  and column addition and subtraction said step by step, «Від сорока
  шести відніми двадцять один по розрядах…» — «Сорок мінус двадцять буде
  двадцять; шість мінус один буде п'ять; двадцять плюс п'ять буде
  двадцять п'ять.»
- **Three forms**: asked and answered in words, «Скільки буде сім
  помножити на сім?» — «Сорок дев'ять.»; asked in words with the answer
  in digits, «… Відповідь дай цифрами.» — «42.»; asked in digits with the
  answer in words, «Запиши словами добуток 8*7.» — «П'ятдесят шість.»
- **Numbers to 999 999 in words**, a thousand agreeing with its count
  («двадцять одна тисяча», «dwa tysiące», «veintiún mil»), and the
  genitive and accusative Ukrainian and Polish need («від сорока»,
  «od trzydziestu siedmiu», «на тисячу»). The `arithmetic` records say
  their numbers as before.

## 0.14.0 - 2026-12-18

The symbolic records take in the whole skill catalogue of the
symbolic-foundations research: 79 of its 81 skills, about 3,050 records
a language (1,030 before), about 2.4% of the train tokens (0.7%).

- **79 kinds** in place of 27, at the pilot's levels L0–L4: copies in
  every format (letters, bytes, commas, dashes, arrows, packed), edits by
  position and by target, sorting, a walk on a ring told at once or a
  move a turn; sums, differences, products, quotients, remainders,
  powers and factorials with the result alone, «Лише результат: 5+82.»,
  and worked out in steps, «Крок за кроком: 2*4+4, спершу множення.» —
  «2*4=8 ; 8+4=12 ; 2*4+4=12.»; bases eight and sixteen, primes, bit
  lengths, shifts in a byte; expressions from their innermost brackets.
  A record that shows its steps asks for them; one answered with the
  result alone where another kind writes steps asks for the result
  alone ([#356](https://github.com/Nayjest/llm-training-corpus-nsm/pull/356)).
- **Steps in the catalogue's trace formats**: `div_steps` is long
  division, «62//11=5 r7 ; 74//11=6 r8 ; 624//11=56 r8» (it guessed the
  quotient in its first line), over divisors 2–12 and quotients 3–60 so
  that every line recurs in other problems; `binary_dec` writes Horner's
  rule, «1 ; 1*2+0=2 ; 2*2+1=5 ; =5», where it gave the number alone.
- `copy_newline` and the newline-separated `count_up` are gone: their
  answers were lines of their own, which a record cannot hold. In
  English, «char=an in UTF-8» is «char=a in UTF-8» again.
- The records hold no problem of a trainer's test split
  (`nsm.core.symbolic.is_test`): about one in sixteen of the older ones
  is drawn again.

## 0.13.0 - 2026-12-17

Where the chat models of 0.12.0 fail (variant C, runs
`2026-12-17_qwen3-s-c_d0.12.0_s0` and `…-m-c_d0.12.0_s0`): sums in
digits, who has what, feelings the text names, definitions asked as a
chat asks them, «Як справи?», and what the owner typed in a chat. The owner's rule stands: the most
diverse dataset at once.

- **Arithmetic in digits** grows from about 1,250 to about 4,940
  records a language: every product of the times table six times and
  every division three times, each in another wording, and a drill of
  1,500 sums and 1,500 differences with a number of two digits; such a
  sum is answered with its short steps first, «7 + 5 = 12, 10 + 20 = 30,
  30 + 12 = 42. Отже, 42.» ([#327](https://github.com/Nayjest/llm-training-corpus-nsm/pull/327)).
- **Definitions** in every wording of the language, and a card that
  names a thing or a person asked as a chat asks it, «Що таке хліб?»,
  «Хто такий лікар?», "What is a door?"; each known fact (a capital, a
  continent, a language, a river) in five wordings
  ([#329](https://github.com/Nayjest/llm-training-corpus-nsm/pull/329)).
- **Chat facts** said as people put them, «Іван має собаку, а Оксана
  ні», «Ні Іван, ні Оксана не мають собаки»; who asked in several
  wordings, «Хто з них…?», «У кого є собака? — У Павла.», «Чий собака?
  — Павла.»; a yes-no with no «чи»; 400 records of each kind
  ([#330](https://github.com/Nayjest/llm-training-corpus-nsm/pull/330)).
- **Feelings named**: «Як почувається X?» after a story answers with the
  feeling its text said, «Сумний.», «Рада.», «Розчарований.»; a talk
  keeps «Погано.»; half the scene talks with a one-step cause are told
  as a short text, «Данило розчарувався, бо Ганна не дала йому
  куртки.», then how he feels and why ([#331](https://github.com/Nayjest/llm-training-corpus-nsm/pull/331)).
- **Social turns**: «Як справи?» — «Усе гаразд, дякую. Про що хочеш
  запитати?»; what the corpus teaches only after «Хто ти?» or «Що ти
  вмієш?» ([#332](https://github.com/Nayjest/llm-training-corpus-nsm/pull/332), [#336](https://github.com/Nayjest/llm-training-corpus-nsm/pull/336)).
- **What a person types**, from the owner's chat with the 0.12.0 model:
  arithmetic as typed, «1+1=?», «скільки 7 на 8», «два плюс два», and two
  operations in one expression, «2+2*2», answered with the number
  ([#335](https://github.com/Nayjest/llm-training-corpus-nsm/pull/335));
  questions about the chat itself, «Що я спитав?», «Повтори.», «Про що
  ми говорили?», answered from its turns ([#337](https://github.com/Nayjest/llm-training-corpus-nsm/pull/337));
  what the assistant likes or feels, «Ти любиш тепло?» — «Я програма, у
  мене немає ні вподобань, ні почуттів. А ти?» ([#338](https://github.com/Nayjest/llm-training-corpus-nsm/pull/338));
  a quarter of the `known` questions and three `hello` openings in ten
  typed lower case with no mark, «яка столиця польщі», and every chat
  record in its language's script ([#339](https://github.com/Nayjest/llm-training-corpus-nsm/pull/339)).
- The evaluation counts a `hello` reply right in any wording the grammar
  allows ([#334](https://github.com/Nayjest/llm-training-corpus-nsm/pull/334)); no record changes for it.

## 0.12.0 - 2026-12-17

Chat turns ([docs/proposals/chat-turns.md](../docs/proposals/chat-turns.md)):
what the chat-phase models of 0.11.0 could not answer, and the owner's
rule of §6: the most diverse dataset at once, for a model that talks
adequately as soon as possible.

- **Follow-ups asked bare**, beside the full forms: «Чому?» / «А чому?»
  after «Як почувається X?» in talks ([#306](https://github.com/Nayjest/llm-training-corpus-nsm/pull/306))
  and stories ([#312](https://github.com/Nayjest/llm-training-corpus-nsm/pull/312));
  «А потім?», «А коли?», «А яблуко?» in stories ([#318](https://github.com/Nayjest/llm-training-corpus-nsm/pull/318));
  «Чому?» after how an episode ended and «Навіщо?» for what a way was for
  ([#319](https://github.com/Nayjest/llm-training-corpus-nsm/pull/319)); «А Мар'ям?» and «А хто ще?» / «Більше ніхто.» in `followup`,
  a fact said again with «теж» ([#307](https://github.com/Nayjest/llm-training-corpus-nsm/pull/307)).
- **Arithmetic in digits**: every operation once more, «17 + 25», «6·7=»,
  «56 : 8», answered in digits, a two-digit sum's steps on «Покажи
  кроки.» ([#308](https://github.com/Nayjest/llm-training-corpus-nsm/pull/308)).
- **Questions with no text**: `unknown` asked of someone no one has told of,
  «Невідомо.» ([#309](https://github.com/Nayjest/llm-training-corpus-nsm/pull/309));
  `known`, a new type: capitals, continents, languages and rivers from the
  geography world, and «Не знаю.» for what it does not hold and for «now»
  ([#316](https://github.com/Nayjest/llm-training-corpus-nsm/pull/316)).
- **Social turns**: `hello`, a new type — greetings, «Як справи?», «Хто
  ти?», «Що ти вмієш?» answered with what the corpus teaches, thanks,
  sorry, «Добре», goodbye; no persona, no feelings
  ([#310](https://github.com/Nayjest/llm-training-corpus-nsm/pull/310), [#314](https://github.com/Nayjest/llm-training-corpus-nsm/pull/314)).
- **Conversations**: `conversation`, a new type — a chat that changes topic,
  opened with a greeting and closed with thanks or goodbye
  ([#317](https://github.com/Nayjest/llm-training-corpus-nsm/pull/317)).
- **Stories told on request**, a new form: «Розкажи історію про кота.»,
  the story as the answer, then its questions
  ([#311](https://github.com/Nayjest/llm-training-corpus-nsm/pull/311));
  the bench scores such a story by a checker ([#320](https://github.com/Nayjest/llm-training-corpus-nsm/pull/320)).

46,562 records in English, 47,157 in Spanish, 47,388 in Polish and
51,632 in Ukrainian. Per language: `arithmetic` 3,170 instead of 1,925,
`followup` 720 instead of 240, `unknown` about 408 instead of 240 (texts
that differ in their names alone are one), `hello` about 327, `known`
114, `conversation` 480; about one story in nine is told on request.


## 0.11.0 - 2026-12-13

Symbolic records ([#295](https://github.com/Nayjest/llm-training-corpus-nsm/pull/295)):
a new record type, `symbolic` — short dialogues about symbols as
written, adopted from the symbolic-foundations experiment: copying
and editing digit sequences (`sequences`), calculations worked out
in steps, column-wise and by halving (`calc`), binary reading,
powers of two, primality, greatest common divisor and the UTF-8
bytes of a character (`numbers`), and bracket depth, balance,
completion and repair (`brackets`). 27 kinds, 1,080 records per
language. Existing records are unchanged in wording; counts and
hashes change with the added type.

## 0.10.0 - 2026-12-12

Chat kinds ([#282](https://github.com/Nayjest/llm-training-corpus-nsm/pull/282)):
`unknown` (where someone lives, which nothing in the text says),
`followup` (a pronoun question about the person the last answer
named) and `form` (an instruction about the answer's form: one word,
a full sentence, or так чи ні), on facts about two people, answered
from those facts; half of the `unknown` and `followup` records open
with a system wording. Existing records are unchanged.

42,713 records in English, 43,314 in Spanish, 43,541 in Polish and
47,783 in Ukrainian.

## 0.9.0 - 2026-12-12

Episodes ask what a definition decides
([#290](https://github.com/Nayjest/llm-training-corpus-nsm/pull/290)):
why the other one's words surprised the person («Бо він був певен, що
потяг відійде рівно о восьмій»), whether the person gave up, and whether
the goal would have been reached had a way gone otherwise; every plan of
two ways now has a counterfactual. The 8 o'clock train has a new turn:
a neighbour on the same train knew it would leave an hour late. An
episode asks up to five questions (was four).

41,993 records in English, 42,594 in Spanish, 42,821 in Polish and
47,063 in Ukrainian.

## 0.8.0 — 2026-12-12

The short relation records of [#283](https://github.com/Nayjest/llm-training-corpus-nsm/pull/283):
each kind (births, kinship) also short — three people, two facts, every
question decided: a chain of births across a middle one, a grandparent
chain, or a parent with two children. 240 relation records per language
(was 120); the full records are unchanged.

## 0.7.0 — 2026-12-12

More varied episodes
([#286](https://github.com/Nayjest/llm-training-corpus-nsm/pull/286)).
Two new errands, a drill to put up a shelf and the 8 o'clock train,
and plans of two ways besides three: 144 episodes in each language,
not 120. When someone else had solved it already, that person comes in
with what they did, not in a sentence of their own («А його сусід по
квартирі Едвін купив цей самий роман…»).

41,873 records in English, 42,474 in Spanish, 42,701 in Polish and
46,943 in Ukrainian.

## 0.6.0 — 2026-12-11

Deeper definitions and episodes
([#277](https://github.com/Nayjest/llm-training-corpus-nsm/pull/277)).
The 25 cards said anew in 0.5.0 have their own definitions back; those
and 43 more are deeper definitions, asked at the level of the cards
they name and with the words they add («surprised», using "suddenly"
and "to expect"). A new record type, `episode`: a plan with two
fallbacks, the ways tried until one works, told in order or the outcome
first, or someone else had solved it already; then why the next way,
what would have happened otherwise, what was planned for a failure.
Days in calendar records are counted one day at a time
([#278](https://github.com/Nayjest/llm-training-corpus-nsm/pull/278)).
41,849 records in English, 42,450 in Spanish, 42,677 in Polish and
46,919 in Ukrainian.

## 0.5.0 — 2026-12-11

Level 0.5 and levels by size
([#273](https://github.com/Nayjest/llm-training-corpus-nsm/pull/273)).
115 frames of thought — to have, again, a part, whether, to expect, to
try — get definition records, and 77 of them stand on level 0.5, between
the primes and level 1: a record that says only those has `layer` 0.5.
A card's level is now how much it stands on, its prime words and those
of every card below it, so records move between levels, and the levels
end at 7. 25 definitions are said anew through the frames below them
(«surprised»: something happened suddenly; before, someone expected
something else). Within a level a definition comes after the cards it
names. 41,558 records in English, 42,159 in Spanish, 42,386 in Polish
and 46,628 in Ukrainian.

## 0.4.0 — 2026-12-11

The clock records of [#252](https://github.com/Nayjest/llm-training-corpus-nsm/pull/252):
every full and half hour moves one to eleven hours both ways, hours
between full hours count one to eleven, and a move of two to eleven
hours is also asked counted — one hour at a time, then whole. 1,164
clock records per language (was 240). A counted record takes the
split of the direct question it ends with, so the two do not fall in
different splits. This release also includes the records merged
since 0.3.0 without a datasets rebuild of their own: proper names
([#258](https://github.com/Nayjest/llm-training-corpus-nsm/pull/258)),
spelling ([#259](https://github.com/Nayjest/llm-training-corpus-nsm/pull/259))
and the organization scenarios ([#265](https://github.com/Nayjest/llm-training-corpus-nsm/pull/265)).

## 0.3.0 — 2026-12-11

A small change to a list of names now makes a small change here
([#253](https://github.com/Nayjest/llm-training-corpus-nsm/pull/253)). A
person's name is drawn from a ring of its list, not by its place in the
list: taking one Ukrainian name out of about 480 moved 59 records, not
10,371. Train and valid are split by the text with names.yaml's names,
so the people a record is told of do not move it between them. A text is
kept once even when two stories were told as one, and the second dative
of a name after ж, ч, ш, щ ends in «-у» («панові Ткачу», not «панові
Ткачю»). The people of nearly every record are drawn anew. 38,293
records in English, 38,307 in Spanish, 38,343 in Polish and 43,189 in
Ukrainian.

## 0.2.0 — 2026-12-11

The people of every record are named anew
([#247](https://github.com/Nayjest/llm-training-corpus-nsm/pull/247)):
from thousands of real first names and surnames of each language,
declined in every case, called by a first name alone, by a full name
and then a first name, a surname or a title and a surname. A first name
now stands in tens of train records, not about 1,000. One name and one
surname in 20 are held out; probe tells its name stories of people
named from those. 38,296 records in English, 38,307 in Spanish,
38,343 in Polish and 43,191 in Ukrainian.

## 0.1.0 — 2026-12-10

The first version: the datasets as they were after
[#239](https://github.com/Nayjest/llm-training-corpus-nsm/pull/239).
English, Spanish, Polish and Ukrainian, seed 0, up to 25,000 unique
stories per language from 38 packs, the other record kinds, and in
Ukrainian the dictionary records. 38,147 records in English, 38,150 in Spanish, 38,183
in Polish and 43,028 in Ukrainian, split into `train`, `valid` and
`probe`.
