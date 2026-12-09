# Retrospective 2

Step 27 of the [expansion plan](expansion.md). Five reviewers with no
part in the work read the corpus on 2026-12-08 at #175 (`be2663b`). They
compared it with step 12 (#80, [retrospective 1](retrospective-1.md)):
- four native-level editors, one per language, each with three records
  of every record type and story scenario added since step 12 (five for
  talk, game and people), and the train text for counts;
- one design reviewer, with the principles, the docs, the concept cards
  and the released data.

Their reports are merged here and deduplicated across languages. A
finding is listed once, with the languages it holds in and the count in
each. Counts are records of `train.txt` unless marked; "new scenarios"
are the 27 story scenarios of the packs naming, tasks, effort, couple,
motives, social, choice and ethics. The order of fixes is at the end.

In short: the reasoning records are right. Every answer the editors
worked out by hand came out correct: grid, shape, numbers, logic,
relation, mind, predict, steps, estimate, people, games. The failures
sit where retrospective 1 found them:
- stories whose questions are built without regard to what the sentence
  says;
- the register sliding back to a children's reader;
- new areas that their own packs say and nothing else does.

## A. Wrong answers and broken logic

These teach the model to reason badly, so they come first.

| # | Where | What is wrong | Fix | Count |
|---|---|---|---|---|
| A1 | `game` pebbles, all | «James and Richard play with pebbles. There are 12 pebbles… > Can James win, whatever Richard does? < No.» No rules are given (how many may be taken, whether the last pebble wins), so who wins cannot follow from the text | always state the rules, or without them ask only how many are left and whose turn it is | en 122 of 233, es 124 of 231 |
| A2 | `game` city chain, en, es | «Two people play the city game. They named… Dublin, Beijing, Geneva. > Were all the cities named by the rules? < No.» The game is not known to English or Spanish readers, and the rule is not stated | always state the rule in en and es | en 90 of 154, es 84 of 153 |
| A3 | `cold_walk`, en, es, pl | «…but he went on walking without the jacket. > Where is the jacket? < Steven has it.» He never went back for it; it is at home. Retrospective A6 again | «At home.» in the stay-out branch | en 65, es 72, pl 82 |
| A4 | `ask_out`, all | «Mary was happy, so she went to the cinema with Charles»; «Микола засмутився, тому більше не кликав Соломію в кіно». The feeling is made the cause, while the answer and the moral give the reply as the cause | join the action to the reply; the feeling stands alone | en 172, es 169, pl 161, uk 35 |
| A5 | new scenarios, all | «> Біля води Марічка побачила табличку… Що було потім? < Марічка дуже хотіла скупатися.»; «> Paul did not kiss Olivia. What happened after that? < After all, Paul knew: …» A state, a motive or an «Адже / After all» comment is taken as the next event. Retrospective A18 again | the step of «what happened next» from event to event only | en 88, es 110, pl 22, uk 232 |
| A6 | time of day, new scenarios, all | «О якій порі дня Ірина більше любила парк, ніж кіно?»; «О якій порі дня Адже Мирослава знала…?»; «¿En qué momento del día El sábado Juan invitó…?»; «О якій порі дня ввечері сусідка дала… < Невідомо.» The time is asked of a state, a preference or a piece of knowledge; the sentence's opener or its own time phrase is pasted into the question; «Невідомо» is answered when the time is in the text | ask the time of an event only; strip the openers and adverbials; answer from the sentence's own time phrase | states: en 27, es 32, pl ≥51, uk 42. Openers: es 38, pl 13, uk 54 (+19 numbered «4. Адже»). Wrong «unknown»: es 3, pl 15, uk 8 |
| A7 | `found_wallet`, all | «Його мучило сумління, тому він віддав Ірині гаманець і попросив вибачення.» The money he kept never goes back | «віддав гаманець разом із грошима» | en 96, uk 86, pl 95 |
| A8 | `friend_stole`, all | «Julia was her friend, and she did not want to harm her»: with two women or two men, «she» reads as the friend | name the one who does not want to harm | en 102, pl 93, es likewise |
| A9 | `friend_stole` (talk branch), es | «¿Es verdad que María ya no trabaja en la tienda? — No.» The branch never says she kept the job | say it, or answer «No se sabe» | es 96 |
| A10 | `morning_run`, all | «At first it was hard for him, but he stopped running after a week»: «but» promises a contrast | «and» / «so»; keep «but» for the branch where he goes on | en 31, es 51, pl 29, uk 55 |
| A11 | `good_name`, pl | «Stanisław poprosił sąsiadkę o drabinę. Dlatego sąsiadka chętnie pożyczyła…» The cause is the request, not his good name | «…bo wiedziała, że Stanisław zawsze oddaje rzeczy» | pl 63 |
| A12 | `broken_glass`, uk | «Тоді Михайлові стало соромно… Михайло зрадів. > Чи правда, що Михайлові не соромно? < Так.» Nothing says the shame passed | say it, or do not ask | uk 18 |
| A13 | `quarrel_make_up`, es | «¿Qué pasó primero: David se peleó con Isabel o Isabel no perdonó a David?» A non-event offered as an event | an event: «le dijo que no lo perdonaba» | es 78 |
| A14 | `figure`, all | «Is "a mountain of books" a comparison, a metaphor, a personification or an exaggeration? < A metaphor.» «A mountain of», «море квітів» are the textbook hyperbole too, and "exaggeration" is an option | metaphors that do not exaggerate, or accept both | 27 in each |
| A15 | `estimate`, en | «How far is the estimate from the exact value? < 114: 6 less than the estimate.» The answer measures the other way | «How far is that from the estimate?», as trip and shop ask | en 60 |
| A16 | `people`, uk | «Чи керує Людмила Михайлом — безпосередньо чи через інших? < Так.» An either-or question answered yes | «(прямо чи через когось)», or ask «Як…» | uk 60 |
| A17 | `steps` team check, all | «Наприкінці Дарина перевірила роботу. Злата поставила саджанець у яму. Василь викопав яму.» The check comes first, and the work is listed in an order that cannot have happened; en «Each of them…» before anyone is named | the done work in dependency order, after the check is introduced | uk 8 impossible of 58, pl ≥3 of 57, en 57 «them» |
| A18 | `talk`, uk | «Юрій: Тоді я піду додому. > Чому Юрій пішов додому?» He only said so; «Чи діти домовилися грати в ляльки? < Так.» when one refused | narrate the going, or ask why he said it; ask who agreed | uk 104; 88 |
| A19 | `sequence`, uk | «2, 10, 10, 18, 28, 46. > Яке число не відповідає правилу? < 10.» The wrong value also stands in its right place | never corrupt a term into another term's value | uk 3 of 55 |
| A20 | feelings, en | «Chloe stopped being jealous and sighed with relief. > How does Chloe feel? < Happy.» The text says relieved or disappointed, the answer says Happy or Sad: «How does X feel?» has three answers in all of train | answer with the feeling the text names | en 367 disappointed → Sad, 213 relief → Happy |

## B. Grammar

| # | Lang | What | Fix | Count |
|---|---|---|---|---|
| B1 | uk | «Чи Сергій працює біля дому?», «Чи кота звуть Пушок?» The subject right after «чи» puts the focus on the person | the predicate first: «Чи працює Сергій…», «Чи звуть кота…» | 2,347; 204; 49 with an infinitive |
| B2 | uk | «з» before a sibilant («зачеплена з шестернею», «пішла з Сергієм») and between consonants («разом з Христиною», «вийшов з кімнати») | «із» (§24 of the spelling rules), in the euphony rule of `grammar.yaml` | 544; 618 |
| B3 | uk, es | «Якщо якась шестерня мусила б крутитися…, шестерні застрягають»; «Si un engranaje tuviera…, se atascan» | one mood: «Якщо… мусить…, застрягають»; «Si… tiene…, se atascan» | uk 57, es 56 |
| B4 | uk, pl | «знав, що… начальник міг подумати на когось іншого»; «że szefowa mogła podejrzewać» reads as already past | «може подумати», «może podejrzewać» | uk 194, pl 194 |
| B5 | en, es, pl | «What can you start with? < Cut the paper…»; «¿Por dónde se puede empezar? < Escribir…»; «Od czego można zacząć? — Napisać…» | «What can you do first?» in each language | en 28, es 27, pl 27 |
| B6 | en, es | «brought the chair», «trajo la silla»: no chair was mentioned | «a chair», «una silla» | en 96, es 90 |
| B7 | uk | «31 хвилину потягом» in a nominative list; «Назар вчиться», «Тарас встає» | «31 хвилина»; «учиться», «устає» | 11; 22 |
| B8 | pl | «Ale jeszcze się nie nauczyła i zmęczyła»; «Wkrótce wziął ślub z nią»; «nikt nie mówił jej» | «…a już się zmęczyła»; «wzięli ślub»; «nikt jej nie mówił» | 92; 171; 122 |
| B9 | es | present and preterite mixed in `mind` (114 of 114); the earlier event told as later in `fair_pay` (187) and `return_favour` (207); «no me dio algo de comida» (64); «Ahora comprendió» (55); «Cuando se cansó, quería rendirse» (198); dominoes «empujó… ¿Cuántas quedarán?» (58) | one tense per narrative; pluperfect; «nada de»; «Entonces»; «quiso»; one tense | as listed |
| B10 | en | the answer turns the text's «a / some / any X» into «the X» (talk 990, help_neighbour 73); «That's Mary» after she left (185); «the neighbor» at first mention (323); «the friends» after «with friends» (83); «after the long week» (188); «a card with Helen's name» (181); «and now could reach» (146); «Because Julia promised» for an earlier promise (91); British forms in an American corpus: move house 381, till 198, got much worse 173, a crossing 83, in the team 36 | the text's determiner and a pronoun; «That was Mary»; «a neighbor»; «his friends»; «a long week»; «…name on it»; «could now»; «had promised»; «move», «register», «gotten», «crosswalk», «on the team» | as listed |

## C. Punctuation

| # | Lang | What | Fix | Count |
|---|---|---|---|---|
| C1 | en | «when someone says “no”, it means “no.”»: the comma outside the quote, the stop inside | the comma inside, as talk already has | 336 |
| C2 | en | «At what time of day did Chloe say, “Yes, I'd love to!”?»: two end marks | drop the question (A6), or rephrase | 184 |
| C3 | en | «Ryan said: “…”» against «said, “…”» everywhere else | the comma | 15 |
| C4 | uk | «Светр був білий, як сніг»: a set comparison takes no comma | «білий як сніг» | 119 of 162 `figure` |
| C5 | pl | «Tomasz zapytał, co się stało i Kacper wyjaśnił»: the embedded question is not closed | «…co się stało, i Kacper…» | 110 |
| C6 | pl | two dash characters: «a ona — mamą» against « – » | the spaced en dash everywhere | em dash 221, en dash 1,045 |
| C7 | pl | «Czy „biegł jak wiatr” to porównanie, metafora, personifikacja czy przesada?» | «…personifikacja, czy przesada?», as for two items | figure 158, shape 42 |
| C8 | es | «Mamá dijo: «Qué bien que me hayas dicho la verdad».» | «¡Qué bien…!» | 78 |

## D. Register and phrasing

### The children's reader is back

Retrospective G moved the stories to adult life. The packs since then,
and talk, which G did not touch, slid back:

| Where | What | Count |
|---|---|---|
| talk | adults whose day is made or ruined by being given a carrot, a candy or juice; a third of the uk talks are playground games, a fifth about dolls | en 582 of 3,791; uk 1,256 games, 768 dolls, 217 candy apologies; pl 637 |
| `help_neighbour` | a grown-up paid one candy or one plum for carrying a bag, and «дуже зрадів» at it | en 151, uk 162, pl 90, es 83 («el caramelo se quedó con el vecino», which also says the candy kept the neighbour) |
| `reach_by_chair` | adults jumping for an egg, a cucumber or "food", then sad | en 158, uk 29 food, pl 174 |
| `give_up_learning`, `learn_alone` | grown-ups learning to count, read and write, encouraged by mum | en 119, uk 275 of 372 |
| `made_to_work` | the boss says «ти» to an employee | uk 163 |

Fix: adult news in talk (a new job, a guest, a lost phone found, a test
passed); thanks, tea or pay for a favour; a key on a high shelf; skills
an adult may really lack (driving, swimming, the guitar, a language);
«ви» at work.

### Phrasing in more than one language

| What | Fix | Count |
|---|---|---|
| «Very good! — Why?», «¡Bien! — ¿Por qué?», «Bardzo dobrze! — Dlaczego?»: "why" after good news sounds like a challenge | «Oh? What happened?», «¿Y eso?», «A co się stało?» | en 322, es 510, pl 538 |
| «Natalie first talked to Susan: “Put the money back…”»: «talk to», «hablar con», «porozmawiać z», «поговорити з» cannot introduce speech | «said to» | en 86, es 101, pl 94, uk 37 |
| «On the one hand…», «Por un lado», «Z jednej strony», «З одного боку» with no other hand | the other hand, or neither | en 86, es 101, pl 98, uk 90 |
| `family_formed`: «Скоро одружився з нею», «se casó con ella», «wziął ślub z nią» right after a mutual sentence | «вони одружилися», «se casaron», «wzięli ślub» | uk 158, es 148, pl 171 |
| `dream_far`: «dreamed of flying planes one day», «soñaba con curar a la gente de mayor», «Хто запитав бабусю: «…?»?» | «of one day flying», «De mayor…», an indirect question | en 155, es 170, uk 197 |
| «Now it was called Whiskers», «Teraz pies miał na imię Reks» after the naming | drop it | en 113, pl 97 |

### Phrasing in one language

- **en:** «Peter went to Natalie» (868, "went over to"); «Very good!» as a
  reply to "how are you" (430); uncontracted «did not» in chat (976);
  «could not draw yet» after long practice (562, "still"); «has it» for a
  garment worn (572, "is wearing it"); «quarreled with him» for the one at
  fault (171); «In the evening, he planned» (173); «never told Mom
  anything» (88); «helped the neighbor pick apples together with Sophia»,
  «the bigger part» (193); «barely swam back» (49); «walked there» (50);
  «very many books» (34); «named by the rules» (154); «has 8 people»
  (55); «two such numbers» (25); «a fall does not pass an empty cell»
  (58); «one could hear a long sound» (7); the estimate ellipsis (30).
- **es:** «quería tener la taza» (1,107, "quería la taza"); «la dejó caer
  sin querer» (170, retrospective I named it, «se le cayó»); «Quería mucho
  aprender» (184, «tenía muchas ganas»); «¿Qué te pasó?» for now (260);
  «Y es que sabía:» (184); «brillar en rojo», «¿En qué color?» (54); the
  people pro-drop after the city (58, retrospective A17 again); «Antes de
  clavar las tablas, hay que serrar las tablas» (172, «serrarlas»); «lo
  hizo más grande» (16, «exageró»); «una verdura» as a gift (13).
- **pl:** «On powiedział: „…”» before every line (240); «Następnie» in
  narrative (2,204); «Trzeba było zadzwonić» as an apology (169,
  «Powinienem był»); «Dobrze. Wybaczam ci» (114); «Zasługujesz na nią»
  for a raise (85, «Należy ci się»); «Dlatego też przebiegła» (34); «karta
  z imieniem» (172, «dowód osobisty»); «liczba punktu» (128,
  «współrzędna»); «jedność» (29); «iloczyn dwóch takich liczb» (27);
  «Wujkiem» for the father's brother (6, «Stryjem»).
- **uk:** «став батьком, а вона — мамою» (95); «Чи керує Максимом і
  Віктором безпосередньо та сама людина?» (60); «Через 1 рік» (44); «в цій
  команді» never introduced (173); «замісити тісто» for batter (25);
  «сказала, що не хоче» with no object (23); «Чи недовго», «море квіток»
  (8).

## E. Answers guessable without the text

The question-only baseline of `nsm.guess` went from 66.7% en, 63.2% es,
63.3% pl and 62.8% uk at retrospective 1 to 71.6%, 68.2%, 68.1% and
67.2%. On en train stories, the older packs are at 71.2%, the new ones
at 81.8%: tasks 97.4%, couple 89.8%, choice 87.5%, ethics and social
86.6%. `nsm.guess` checks yes-no and «who had it first» patterns, so it
does not see most of what follows.

| # | What | Count |
|---|---|---|
| E1 | The time-of-day question (fix A8 of retrospective 1) is filler in the new scenarios: the scenario fixes the answer. 25 of the 27 always answer "We don't know"; `quarrel_make_up` and `good_name` always answer the same time | en 411 in the new scenarios; es 560 in 48 types; uk 249 «Невідомо» of 474, 225 of 231 fixed; pl 992 «Nie wiadomo» of 3,417 |
| E2 | «Як почувається X?» has one answer per scenario: it is asked in one ending only | uk 629, pl 649 of 800 |
| E3 | «Who…?» in a story that names one person | uk 2,164 of 4,539 new-scenario records; pl 1,895 of 4,003 questions |
| E4 | Maxims and world facts asked as questions: «“no” can mean “yes”? — No», «crossing on red is safe? — No». `law` answers are 100% one way | en 1,823 `law` answers; uk 184 + 67 + 77; pl 101, 94 |
| E5 | Each branch asks its own "why", fixed by the question: «Why did P return the wallet and apologize? — A guilty conscience» (88 of 88) | the new packs |
| E6 | Few plots: with names and pronouns folded, peer_pressure has 4 distinct texts in 83 records, choose_job 6 in 88, family_formed 5 in 170; 78% of new stories turn on «тож/тому», «dlatego/więc» | en 1,248 in 10 scenarios; uk 3,575; pl 3,434 |
| E7 | The group talk: who proposes is always the first named, who agrees first always the second | pl 1,259 of 1,259; 251 of 251 |
| E8 | Talk feelings turn on «(не) дав мені X» 77% of the time | es 985 of 1,275 |
| E9 | name_cat and name_dog always end happy, and ask the name twice | en 377 of 377; es 242 of 364 ask both |
| E10 | «What happened first: hugged or quarrelled?» is always the quarrel | es 139 of 139 |
| E11 | relation asks the same pair's birth order twice | pl 37 of 58 |
| E12 | `figure`: the class follows a surface cue («як» = comparison, «гора» = metaphor); 30 expressions in 162 records | uk 162 |
| E13 | The temptation is always «tener muchas ganas» | es 422 answers |

Fix: `nsm.guess` per scenario and pattern for every answer kind
(feelings, who, when, why), with a ceiling per pack; ask the questions
the branches share, with answers that differ; ask "who" only where two
could be the answer; ask the time only where the story states one; keep
the norm in the text and ask what the person did.

## F. Levels in the shipped data

The release is in level order, a level's definitions first, with 0
violations. Retrospective 1 E holds per record, but no longer per word:
- **Card words met before their definitions: 3 → 22.** One-pass records
  get their layer from a hand-kept `*_ids` per type, which misses the
  words the grammar section adds:
  - `figure` «In the morning… The sun smiled» says morning (level 4) on
    layer 3;
  - `mind` coins in a candy box;
  - `logic` «sings in a choir»;
  - `numbers` «divided into 10 equal parts»;
  - `predict` left and right;
  - the `named_for` words;
  - arithmetic's "one hundred";
  - the question-first form's "question".

  299 en train records say a card word above their layer.
- **Talks on level 8.** 27 talks per language sit on level 8, and none
  says carol or Christmas. `talk._feeling` draws its hidden source from
  every scenario, including the uk-only `christmas_carols`, and the
  source's ids set the layer.
- **A card with no train definition.** Both definitions of `fair` fell
  into valid, while 103 train records say «That's not fair!».
- **A level is depth, not difficulty.** 28 new cards are explicated in
  primes alone and sit on level 1 beside `eat`: conscience, consent,
  reputation, peer_pressure. The first couple story is train record 632.
  One molecule moves a pack: `currency` needs `country`, so all 210 shop
  stories are on level 6.

Fix: a test that renders every one-pass record and fails when it says
an unambiguous card word above its layer, then the `*_ids` it names;
talk sources from the scenarios the language tells, with the layer of
what the talk says; both definitions of a card in one split, never
valid for a card train says; the docs say that a level is depth.

## G. Said words and coupling

- **The new areas are islands.** Of the 125 cards added or explicated
  since step 12 that a scene says, 94 (75%) are said by one pack, against
  20% of the older ones. The audit's one-pack list went from 98 to 147.
  Figurative, choice and ethics are said by their own records and
  nothing else. No story uses a figure of speech, and no record type asks
  about a choice or a motive.
- **The coupling checks cannot fail.** An area counts as held by another
  when one scenario says a card of each, and a record type counts as one
  scenario. Through `figure` alone, figurative is held by 11 areas.
  Rule 1 (two packs per concept) is printed and enforced by nothing.
- **`world.yaml` says words the text never says.** `like_park → prefer`
  is told as «liked the park more than the cinema», and `go_work →
  force, obey` as «went in to work». 16 cards that the audit counts as
  said have a word that en train never says outside definitions:
  - attracted, blame, consent, dilemma;
  - disobey, force, obey, peer_pressure;
  - praise, prefer, reason, reputation;
  - return_favour, reward, kindness, image.

  This is retrospective F again.
- **Defined, never said.** No scene says punish, flirt, husband, wife,
  sex or cheat. `family_formed` marries the couple without "husband" or
  "wife".
- **Drafts under the new cards.** These are still drafts:
  - man and woman, under 24 and 17 said cards;
  - boy, girl, family, life;
  - flat, under 15 mathematics cards;
  - leg, thin, round, song.

  22 of 398 definitions name a molecule not defined before them. The
  text says drafts the check does not see: «felt hurt» (mapped to
  feeling bad), «Living things grow», «answer», «paper», «wind».
- **Said too rarely.** 89 explicated cards (22%) are said in fewer than
  50 en train records outside definitions; 43 of them came since step
  12. The kinship words are said only by `relation`, "room" only by
  `mind`.

Fix: the word in the templates that already show it («out of
kindness», «she preferred», «he obeyed the sign», «returned the
favour», «his good reputation»); `also` for relief, exaggeration and
obtuse; husband, wife, punish and flirt where a scene shows them; the
foundation cards; a check that an id maps only to a card its template
says; rule 1 as a ratchet at 147 and rule 2 counted outside an area's
home packs; the k ≈ 50 count per card in `--audit`; then the new words
in older packs (fair and greedy in exchange, honest and blame in the
lying scenes, obey in rules, figures inside stories, character in
`people`).

## H. Machinery

- **Scripts instead of a world.** The eight new packs define 174 actions
  for 27 scenarios; 167 are used by one scenario only. Retrospective 1 J
  asked for goals, costs and norms in the world state; the packs got
  one-off flags. `story.BODY` grew from 7 to 16 states, among them
  "works near home" and "still works at the shop". 17 of the 22 pack
  commits also changed `story.py`.
- **A record type in seven places.** `figure` (#173) touched
  `__main__`, `audit`, `check`, `concepts`, `realize`, `release` and
  `validate`. `validate.py` went from 1,583 to 3,455 lines; 25 of 56
  modules are over 250 lines.
- **Copies.** `PEOPLE = 50` in 10 modules; `capital()` four times beside
  `realize.capitalized`; "a, b and c" five times; `person(lang, i)` twice
  with two variants; the gender of a name by index parity in seven
  places; plural rules in `history.plural`, branching on uk and pl, used
  by five record types. `mind.py` keeps its own model of belief beside
  the world's.
- **The fact engine** that retrospective 1 J asked for before the next
  run of record types was not built; thirteen came after.
- **Shape pictures** of 64 to 100 cells take 6.0% en, 5.5% pl and 5.7%
  uk of the train characters in 54–58 records. Retrospective 1 J asked
  for 16×16.
- **Stale and open.** The README's docs table says "1–22 done"; module
  sizes in the docs disagree with each other. Character in `people`
  (deferred from step 21 to 23) is not done. *Done since:* the summary
  and dialogue forms of step 13
  ([rendering.md](../rendering.md#presentation-forms)).

## What to keep

The reviewers agree on these:
- **Answers worked out by a solver or by the world state**, and read back
  by `nsm.validate` for every new record type. The editors checked all
  230 uk grid records by program and the samples of every reasoning
  type by hand, and found no wrong answer.
- **A unit test for each new record type and pack.** No new record
  module branches on a language code.
- **The release in level order with definitions first**, deterministic,
  with `nsm.diff` on every pull request.
- **Yes-no balance in the one-pass records**: mind 51/49, predict 50/50,
  figure 50/50.
- **The fixes of retrospective 1 hold**: en «and now was» 0, «Why did X
  not» 0; uk «Я хочу» as a request 0, «значить» 0, «не правда» 0; the
  stop outside a closing quote.
- **Morphology.**
  - uk and pl: numerals, vocatives, the genitive of negation, feminine
    job nouns, virile agreement.
  - es: clitics, the subjunctive, «e/u».
  - all four: typography.
- **The adult scenes of circle 6.** The found wallet, a friend stealing
  at work, the boss and the Saturday, consent before a kiss: real
  conflicts, said in idiomatic prose («мучило сумління», «se dejó llevar
  por la codicia», «sumienie ją gryzło», "owned up").
- **Figure records** that explain their figures, and the six talk
  layouts.

## Order of fixes

1. **A: wrong answers**, a PR per cause, each with the datasets after
   it:
   - the time-of-day question (A6, with E1);
   - "what happened next" (A5);
   - the story causes and places (A3, A4, A7–A13);
   - the games' rules (A1, A2);
   - the one-pass records (A14–A19);
   - feelings (A20).
2. **B and C: grammar and punctuation**, a PR per language.
3. **F: levels.** The test for card words above a record's layer, talk
   sources, definitions in one split.
4. **D: register and phrasing.** Talk news, the neighbour's reward, the
   high shelf, adult skills and «ви». Then the phrasing, a PR per
   language.
5. **E: guessability.** `nsm.guess` for every answer kind with a ceiling
   per pack, then shared questions across branches. The aim is the
   baseline of retrospective 1, 66.7% en.
6. **G: said words.** Templates that say the circle-6 words, then the
   foundation cards and the coupling ratchets, then the new words in
   older packs.
7. **Shape pictures** of 16–24 cells.
8. **H: machinery**, before any new record type or area: a registry of
   record types, pack states and laws as pack data, plural and gender in
   `Language`, shared helpers, then the fact engine.

Items 1–3 come first. Items 4–7 can run alongside each other. Item 8
comes before step 28 or any new area.
