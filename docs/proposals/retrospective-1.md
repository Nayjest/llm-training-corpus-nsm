# Retrospective 1

Step 12 of the [expansion plan](expansion.md). Five reviewers with no
part in the work read the corpus on 2026-12-08, at #77:
- four native-level editors, one per language, each with three random
  records of every record type and the train text for counts;
- one design reviewer, with the principles, the docs and the released
  data.

What follows merges their findings, deduplicated across languages. A
finding is listed once with the languages it holds in. Counts are
records of `train.txt` unless marked. The fix order is at the end.

## A. Wrong answers and broken logic

These teach the model to reason badly, so they come first.

| # | Where | What is wrong | Fix |
|---|---|---|---|
| A1 | `trade`, all | «Чому Андрій дав Софії книжку? — Бо Софія була добра.» The cause is the first `be_good` of the scene, whoever it is about: about half of all trade records (217–244 per language) | `story.py`: the cause must be about the action's agent |
| A2 | `return_thing`, `lend_for_a_day`, all | «І знову Марічка сказала…», but she had not asked before (`link: again`); an owner asks for her own thing with «Я хочу ключ» | a link that is true («згодом»); ask for it back: «Поверни мені…» |
| A3 | `summer_drink`, all | the text says «довго грався надворі, тому хотів пити»; the answer is «Бо надворі було спекотно» (`because: heat_outside`) | the cause the text gives |
| A4 | `hungry_morning`, all | «Чому Тарас з'їв огірок? — Бо хотів їсти й пити» | hunger alone |
| A5 | `give_then_hide`, all | the giver searches for what she has just given away | someone else searches, or the giver wants it back |
| A6 | `hide_find`, `take_and_hide`, `hidden_before`, all | «Де ключ? — У Данила» after someone else found it; «Where is X?» answers a person for a place 71% of the time | `find` gives the finder the thing, or the question is not asked |
| A7 | `morning_told_back`, all | «Grace washed her face. What happened after that? — Grace got dressed», though «before that» only puts dressing before breakfast | never ask «after» across a `before` step |
| A8 | stories, all | «When did Michael thank the cook? — We don't know», while the text places it after dinner (1,241 en) | ask the time of day: «At what time of day…?» |
| A9 | group talk, all | «Is it true that all the children played with dolls? — Yes»: they only agreed to | ask what they agreed on |
| A10 | `float_sink`, all | «threw it into the water, so it sank»; «But the twig floated» after «the twig was light» | the right links |
| A11 | `lying`, `heard_lie`, `truth_after_lie`, all | the lie has no content, so «Why was John surprised? — Because Thomas lied» explains nothing; «Later Grace heard what Thomas said»; uk, pl imperfective «брехав», «słyszała» for one event; in `heard_lie` the victim is never introduced | say what the lie was; perfective; the overhearing at the time |
| A12 | geography, all | «Which country does the Dnipro flow through? — Through Ukraine.» Several rivers cross many countries | ask only what is unique, without «Through» |
| A13 | explain, es | «En primavera hace calor»: spring is mild | its own wording |
| A14 | counting, pl | «Ile śliwek ma Anna? — Jedna śliwka.»: «ma» takes the accusative, «Jedną» (674) | the answer in the case of the question's verb |
| A15 | `did_not_hear`, uk | «Сказала Софії: «Де слива?»»: a question is asked, not said (119) | «Запитала» |
| A16 | `ask_first`, uk | «…який хотіла Леся. Без дозволу взяла…»: the subject dropped after a relative clause (122) | no pro-drop when the subject was only in a relative clause |
| A17 | stories, pl, es | «Andrzej miał chleb. Nie był dobry.» reads as "the bread was not good" | name the person, or join with «i» |
| A18 | small ones | `more_here` gives half a cause; `easter_egg` «Коли? — Невідомо» after «Був Великдень»; `high_thing` answers «what happened next» with a state; `wigilia` cause; talk «Чому Лусія зраділа?» when she only said she was well | case by case |
| A19 | `meaning`, uk, pl | «Яке слово це значить?», «Jakie słowo to znaczy?» ask the wrong way round | «Яке слово має таке значення?», «Jakie słowo ma takie znaczenie?» |

## B. Punctuation and spelling

| # | Lang | What | Fix |
|---|---|---|---|
| B1 | en | «“Feed the dog”.»: a quoted full sentence ends inside the quote in both US and UK usage (6,869) | the stop inside: `stopped()` by language |
| B2 | es | «¿Dónde está la taza?» closing a sentence takes a stop after the closing guillemet (RAE) (~1,500) | likewise |
| B3 | uk | «Чи правда, що коли холодно, …» lacks the comma between two conjunctions (272 lines) | «що, коли холодно, …» |
| B4 | uk | «не правда» for «неправда» in the dictionary records (831 lines) | one word |
| B5 | uk | sentence-initial «Вранці», «Вчитель», «Взимку» against «Удома», «Увечері» | sentence-initial euphony |

## C. Answers guessable without the text

A question-only baseline gets 71.5% of story answers in en (59–68%
elsewhere). One third of yes/no answers sit in question patterns with
a single fixed answer: «is thirsty?» is always No, uk «не знає, де
річ?» is Так 99% of the time. «Who had X at first?» is in 41% of
stories and is the first-named person 99% of the time. «Who said hello
first?» is in 68% of talks.

Fix: the validator fails on a question pattern with 50 or more records
that has one answer 90% of the time. Polarity and target are drawn
so each pattern lands near half and half. Who is named first varies.

*Done:* `nsm.guess`, a step of `nsm.check` after the release, fails on
a fixed pattern of a kind the generator draws (a yes-no question about
the story, «who had it at first» with two people named); none is left.
«Who had X at first» with someone else to name is asked yes-no; «does
she know where» where she does is asked in a third of the stories; a
belief comes with the real place of either person; needs, a pill and a
fed pet have a branch with the other answer. The question-only
baseline is now 66.7% en, 63.2% es, 63.3% pl, 62.8% uk, and 59–61% of
the yes-no answers. Left as they are: who did what, why and when, which
the scenario fixes; «who said hello first» in talks, 84% the first one
named, since the one who comes says it. uk «не вміє читати» in
`learn_skill`, always «ні» below the threshold, got its other answer
with G: a lesson may end before the skill is learnt.

## D. Splits and leakage

- One probe record per language is identical to a train record: the
  word record «Is "Where is the cup?" a question?».
- 88% of valid lines and 75% of valid question–answer pairs occur
  verbatim in train.
- No word is held out, so the planned evaluation of definitions on
  unseen words cannot run.

Fix: probe membership from the rendered text; duplicates across splits
removed before the split; held-out groups (a card, a scenario × object,
a few names).

## E. Layers in the shipped data

Only `meaning` and the uk dictionary records carry a layer. `train.txt`
is in hash order: 200 of the 209 card words used outside definitions
occur before their definition. The closure check covers the uk
dictionary records only.

Fix: every record gets a layer (a scene's from the concepts its ids
say), and the release ships train in layer order or one file per
layer, the definitions of a level before its scenes.

*Done* (#108): every record has a level, the highest level of the
concepts it says (`nsm.concepts.level_of`, the audit's own measure),
and train, valid and probe come in level order, a level's definitions
first. On the English train set, card words met before their
definition went from 210 of 217 to 3 — homographs of a card word:
"o'clock", "cook" the verb, "South America" — and definitions whose
molecules are all defined earlier from 48% to 93%; the rest need a
planned or held-out card. Records per level are a table in
[datasets.md](../datasets.md#levels). Left for later: a closure check
of every record against its level, in every language, which needs
a dictionary like the Ukrainian one per language.

## F. Definitions apart from the stories

- The cards define one word while the stories use another: "glad" is
  defined, "happy" is used 11,094 times; "mother" against "Mom".
- About 59 of the 268 card words never occur outside their definition
  (sun, hand, mouth, door, fire).
- The uk dictionary records take 13.2% of the uk characters; 73% of
  `defrule` is about «сховати» («Слово «сховати» значить…» 3,021 times).

Fix: a card names the forms the stories say; `defrule` cycles through
its words with a cap per word; scenes use the foundation words.

The cap came early, with H (#106): at most 300 records of a type about
one word.

*Done* (#110, #111): a card names the word the stories say. English
cards take the stories' words ("happy" for "glad", "city", "present",
"sick", "to get better", "to look for"), and `also` gives a card a
second word, asked a third way and answered with the card's word and
its definition: "Mom", "Dad", "Grandma", "Grandpa" and "shopkeeper" in
English, «мама», «тато» and the women's words of work in the other
three languages, so 557–561 definition records per language instead of
552. `meaning.unnamed` fails a role name that is neither the word of
its card nor one of its `also`. Molecules say a card's adjective where
the stories said a phrase: «був голодний», «tenía hambre», «był
spragniony». Five foundation words that no scene said are said now:
the sun (`summer_drink`), a door and sitting down (`guest`, a new
family scenario), a mouth (the doctor looks into it, one of the two
tellings of `examine`) and a bird (science). English card words never
said outside definitions went from 59 of 268 to 37 of 276, counting a
card as said where one of its `also` is. Many of the 37 are said in
other words ("plus" for "to add", "said hello" for "to greet"). Still
unsaid are fire, flat, round, grass, leg, song, sweet and computer,
and the holiday words of other countries (carol, name day, the Three
Kings, Easter); they are candidates for the steps that follow. The uk
dictionary records are 5.8% of the uk characters, down from 13.2%.

## G. Register: a children's reader

All four editors say the same: the grammar is mostly sound, but the
world is a nursery. Adults with dolls (8.6% of en records), candy for
breakfast, «монети» for money, mum and dad, a teacher who teaches
adults to count, «(не) був добрий» as the only motive for giving
(3,693 answers), requests as «Я хочу X» (12–16% of stories), «дуже
зрадів» in a third of stories, «Тепер у X був Y» after every gift.

Fix, by data more than by code:
- adult objects (a phone, an umbrella, a mug, keys, a scarf) and
  people (a neighbour, a colleague);
- motives from needs and goals («їй було холодно», «він пообіцяв»)
  instead of a stated trait;
- requests as requests («Дай мені, будь ласка…», «Можна…?»);
- feelings beyond glad and sad;
- «Тепер» far less often;
- breakfast foods kept apart from sweets; money in the language's
  currency.

*Done:* G1–G6 (#94–#99). Requests are «Дай мені, будь ласка…» and
"Please give me…" in every language; an obvious consequence is left out
three times in four; a motive comes from a need («вона теж хотіла
їсти») more often than from a trait; a phone, an umbrella and money in
the language's own currency («гривня», "dollar") come in, a ball and a doll
are toys, no longer any thing a grown-up wants, and breakfast is a meal,
not sweets; a refusal ends in disappointment, a lost thing found in
relief; a neighbour stands beside the family, and grown-up skills
(driving, cooking) are learnt from the family, with lessons that may
end unfinished. On the training sets, before → after:

| | en | uk | es | pl |
|---|---|---|---|---|
| stories with «Тепер» / "Now" | 28.9% → 16.2% | 24.2% → 14.4% | 28.6% → 16.1% | 28.7% → 16.6% |
| uk «Тепер у X був Y» | | 10.5% → 6.0% | | |
| uk «дуже зрадів» | | 14.1% → 9.7% | | |
| en “I want” as a request | 13.1% → 0.8% | | | |
| a trait as the motive, in the text | 16.6% → 6.1% | 12.7% → 4.7% | | |
| «because … was (not) kind» answers | 3,852 → 1,582 | 3,631 → 1,545 | | |
| records with dolls | 8.5% → 5.2% | 6.9% → 4.0% | 8.7% → 5.4% | 8.7% → 5.2% |
| records with coins | 341 → 64 | 330 → 65 | 321 → 62 | 339 → 64 |
| stories with a phone / an umbrella | 0.2% / 0 → 4.6% / 4.4% | 0.2% / 0 → 3.5% / 3.3% | | |
| disappointed / relieved | 0 → 3.6% / 1.8% | 0 → 2.6% / 1.4% | 0 → 3.4% / 1.7% | 0 → 3.3% / 1.8% |
| a neighbour | 0 → 0.4% | 0 → 0.3% | 0 → 0.4% | 0 → 0.4% |

The coins left are history records (euro banknotes and coins). Left
for later: a colleague, who needs scenes at work (the communities
step); a mug or a scarf, each a card the primes cannot yet say well;
candy, still in 5% of en stories as a thing one wants, not a meal.

## H. Monotony

- «Is it true that…» is about half of all questions.
- 121,843 en narration sentences reduce to 1,350 skeletons; the top 200
  cover 69.5%.
- 12 personal names per language make 13–16% of word tokens.
- Some scenarios are near-duplicates (`colors_apart` / `sizes_apart`
  share 0.89 of their sentences).

Fix: direct questions beside «is it true that»; 50 or more names; fewer
questions per story; near-duplicate scenarios become variants.

*Done:* H1–H5 (#101–#105) and the release after them (#106). Each
language has 50 names, 25 of each gender, beside the held-out pair. About
half the yes-no questions are asked directly («Чи влітку вода стає
льодом?», "Is the phone at home?"); the framed form stays where a
negation, «коли» or a second clause would not read well in the direct
one. A story asks four questions at most, one of each kind first.
`colors_apart` and `sizes_apart` are one scenario, `traits_apart`, and
`pick_color` and `pick_size` are `pick_trait`. The fifty names gave the
uk dictionary records far fewer repeats, so the release now keeps at
most 300 records of a type about one word (the cap of F), and it tells
4,000 stories with the held-out names so the probe keeps about 120
records of each. On the training sets, before → after:

| | en | uk | es | pl |
|---|---|---|---|---|
| framed yes-no («Is it true that…»), share of yes-no | 97.7% → 62.2% | 97.9% → 58.6% | 98.0% → 59.8% | 97.7% → 58.3% |
| framed yes-no, share of all questions | 20.0% → 11.0% | 19.2% → 9.8% | 20.1% → 10.6% | 20.0% → 10.3% |
| questions per story (max) | 4.66 (12) → 3.59 (4) | 4.61 (12) → 3.59 (4) | 4.63 (12) → 3.59 (4) | 4.59 (12) → 3.57 (4) |
| questions and answers, share of story characters | 57.3% → 50.8% | 55.2% → 49.0% | 57.2% → 50.6% | 55.7% → 49.3% |
| most frequent name, share of word tokens | 1.07% → 0.27% | 1.32% → 0.34% | 1.13% → 0.28% | 1.39% → 0.35% |
| story types | 110 → 108 | 110 → 108 | 109 → 107 | 110 → 108 |

All names together are still 13–16% of the word tokens: a story names
its people as often as before, only now 50 of them. In English
narration, 119,754 sentences reduce to 1,457 skeletons (was 1,350), the
top 200 covering 66.7% (was 69.5%); 32 pairs of scenarios overlap by
half or more (was 43). The closest pairs left are sequels kept on
purpose — `false_belief` and `false_belief_resolved` (0.86),
`moved_while_away` and `moved_resolved` (0.83), `lying` and
`truth_after_lie` (0.81) — the same opening with another ending, which
is the point of the pair. Left for later: more ways to open a story
(«N had a O.» is still the most common sentence).

## I. Language-specific phrasing

Each item is one template or data line; the editors' reports name
them. Examples:
- es: «tomó» → «cogió», «se enfermó» → «se puso enfermo/a», «lo dejó
  caer» → «se le cayó», «durante mucho tiempo» for minutes → «un buen
  rato», «una comida» → «un plato de comida».
- pl: the reflexive «się» and weak pronouns are left at the end of the
  clause («Kto obudził się?»); «u Michała był sweter» → «Michał miał
  sweter»; «Wtedy» used for "next"; «jednego rodzaju» → «rodzaj…».
- en: «and now was warm» → «and was now warm»; «What happened first: Anna
  went to bed or…» → «What did Anna do first: go to bed or…».
- uk: «Светр був у Тараса» as an opener → «У Тараса був светр»; «Що
  значить» → «Що означає».

*Done:* a PR per language (#89 en, #90 es, #91 pl, #92 uk), each
leaving the other three byte for byte. Counted in the datasets before
and after:
- en: «and now was» 633 → 0, «Why did X not» 4,113 → 0 («Why didn't
  X»), «surprised and was sad» 216 → 0, «said, "No"» 243 → 0; «What
  happened first» 1,960 → 527, the rest with two people.
- es: «¿Dónde? — Con X» 8,856 → 0 («La tiene X»), «Quiero el/la» 3,353
  → 0 («Dame X, por favor»), «Entonces» 2,657 → 112 (in talk), «tomó»
  2,468 → 181 (the pill), «durante mucho tiempo» 1,746 → 26 (in
  definitions), «una comida» / «un pan» 1,748 → 0 («algo de»), «de un
  tipo» 140 → 0.
- pl: «U X był» 6,424 → 0 («X miał»), «Wtedy» 2,470 → 0, «się» left at
  the end of a clause 2,638 → 0, «Teraz u» 2,251 → 0, «Chcę X» 657 → 0
  («Daj mi, proszę»), «jednego rodzaju» 135 → 0.
- uk: the opener «X був у Y» 3,974 → 0, «значить» 8,087 → 0, «Я хочу
  X» 5,152 → 2 (a definition quotes it), «1991 року» as an opener 273
  → 0, «Давайте грати в» 530 → 0.

Left for G and H: «Тепер у…» after every change of hands, «дуже
зрадів», «X був далеко й пішов до Y» with no place to be far from, and
the same «Чи правда, що» questions. Left as they are: uk «їв її» for a
whole plum (aspect; «з'їв» is outside the lexicon layer), pl «Teraz je
miała i je zjadła».

## J. Risks for steps 13–27

- ASCII grids of 64×64 to 100×100 are 4,000–10,000 characters a
  picture. Use 16×16 or smaller, or coordinates.
- Letters, the city chain, rhymes and idioms depend on the language.
  They need per-language generators and validators, as the word records
  now have.
- Code size: `validate.py` 1,583 lines, `realize.py` 1,271,
  `story.py` 1,057. A generic fact-record engine (facts in YAML,
  question templates, a solver) should come before fifteen more record
  types.
- Behaviour, ethics, relationships and freedom need goals, costs, norms
  and said content in the world state, not a "kind" trait and a lie
  without words.
- Figurative language needs a layer for what is meant apart from what
  is said.
- Levels 7 and 8 have 5 and 1 cards. The foundation (sun, hand, mouth,
  woman, man) is said by no scene.

## What to keep

The reviewers agree on these:
- answers derived from the world state and replayed by the validator;
- computed levels with closure and cycle checks;
- the deterministic release;
- morphology in uk and pl (numerals, genitive of negation, vocatives);
- es clitics and subjunctive;
- the arithmetic, clock, calendar, measure, program, history and
  word records;
- the six dialogue layouts;
- the false-belief logic;
- rare «we don't know» answers.

## Order of fixes

1. **A and B**: wrong answers and punctuation, a PR per group of
   causes. *Done:* A1–A19 and B1–B5, with the datasets after them.
2. **D**: splits, a small change to `release.py`. *Done:* probe by the
   rendered text, each text in one split, held-out words, scenes and
   names.
3. **C**: the guessability check, then question choice. *Done:* see C.
4. **G, H and I**: register, monotony and phrasing, mostly data, a
   PR per language or per pack family. *Done:* I, G, H.
5. **E and F**: layers in the release, and definitions joined to the
   stories. *Done:* E, F.
6. **J** shapes steps 13–27. Before step 17 the grids shrink; before
   steps 21–25 the world model gains goals and said content; the fact
   engine comes before the next run of record types.

Step 13 starts after 1–3. Items 4 and 5 run alongside it.
