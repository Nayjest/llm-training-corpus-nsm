# Development principles

The rules that keep this package small. Each one appeared after a
specific mistake, so none of them is abstract. Ukrainian examples are
quoted as the generator produced them, with an English gloss.

Not every rule is kept equally well. Some are enforced by a check,
some only by review, and four hold only in part:

| # | Rule | Kept by | Holds today |
|---|---|---|---|
| 1 | Data describes, code executes | review | for scenarios, actions, states and feelings, words, templates, and the facts and rules of four record types; not for the facts of the other record types (Python tables) |
| 2 | One subject, one place | review | except where code branches on a language code: `history.py`, `meaning.py`, `release.py`, `__main__.py` |
| 3 | Extension without edits | `needs`, `Language.supports`, `--packs` | for scenarios, actions and packs; a record type is still listed in seven modules, and some languages would need code |
| 4 | Truth comes from the state | `nsm.validate` replays the text | yes |
| 5 | Checks instead of conventions | `nsm.check` and everything it runs | yes |
| 6 | Minimum words, maximum schemes | review, `coverage` | yes |
| 7 | Small files, direct names | review | no: 24 of the 54 modules (tests aside) are over 250 lines |
| 8 | Meaninglessness is caught by a rule | `nsm.validate` | yes |
| 9 | A pattern is composed of patterns | review | yes |
| 10–13 | Words and pronouns in a sentence | `realize.py`; `validate` (`repeat`, `early-pronoun`, `same-sentence`) | yes |
| 14–16 | Joins, what goes unsaid, typography | `realize.py`, `grammar.yaml` | yes |

The places where rules 1–3 and 7 are broken, and what that costs, are
in [Architecture](docs/architecture.md#where-the-boundaries-leak).

## 1. Data describes, code executes

Scenarios, actions, words and templates are YAML. Python only executes
them. Sign of a violation: adding a story required writing a function.

Before: every scenario was a 30-line function. Now: a record in
`nsm/core/packs/*.yaml`. When there were thirty-one scenarios they took
less code than four did before; today 140 scenarios and their 334
actions are 5,630 lines of YAML in 38 packs.

Where it does not hold yet: the facts of most record types — dated
events, a job's steps — are Python tables in their modules. Geography,
science, measure and relation keep their facts and rules in
`nsm/core/facts/*.yaml`, and `core/infer.py` derives what follows.

## 2. One subject, one place

`core` knows no language. `langs/<code>` holds only words. `lexicon`
knows nothing about scenes. If a module has to change when a language
is added, the boundary is in the wrong place.

The exceptions today: the plural rules of uk and pl in `history.py`,
English reading the NSM explication itself in `meaning.py`, and the
uk-only dictionary types in `release.py` and `__main__.py`.

## 3. Extension without edits

A new action, scenario, pack or language is added as a file. Therefore:

* a scenario needs the actions in its steps or the list it gives the
  goal planner in `needs`. It drops out if those actions are missing.
* a language is checked by `Language.supports` — a scenario whose words
  are missing is simply unavailable in that language;
* a pack is switched off by not naming it.

Consequence: there are no incompatible states — and no error either.
A scenario that drops out and a language that cannot tell it are
silent, so a quiet run proves nothing: `nsm.audit` lists what each
language cannot tell. A mistake in a pack is not silent: the loader
refuses a key it does not read, a duplicate id, a step its explicit `needs`
leave out and a pack name misspelt in `--packs`.

Two kinds of piece are not added as a file yet. A record type is a
module, but it is also listed by hand in seven others; a language is
five data files, plus code where its plural or its words differ from
those already known. [Extending](docs/extending.md) lists every file
each piece touches.

## 4. Truth comes from the state, not from the text

Questions are derived from the facts of the world after the scenario has
run, so they cannot contradict the text. An action declares its own
cause (`because`) — otherwise "why" would point at the previous sentence
rather than at the real cause.

Numbers follow the same rule, and are checked both ways: the world
counts the amounts and answers "how many", while `nsm.validate` replays
the moves from the propositions alone and holds every number the text
states, and every answer, to the result. Places too: the world follows
the spots outward to answer «У коробці під ліжком», and the validator
replays where the text put things to check that answer, every «досі
там» ("still there") and every failed search. Time as well: a story may
tell an earlier event later («Перед тим вона поклала м'яч під ліжко»),
so "what happened first" is answered from the moments of the events,
and the validator rebuilds that order from the time words alone.

What the text does not say is an answer too: «Невідомо». "When" in a
story with no time word, "what colour" of a thing whose colour is never
said. The state knows it does not know, and the validator checks the
text agrees: no time word holds for that event, no colour of that thing
is said. Such questions stay rarer than the answered ones, so not
knowing is never the safe guess.

## 5. Checks instead of conventions

What a machine can check, a machine checks:

* `python -m nsm.audit` — does every language have every form the
  templates ask for (derived from the roles, not "everything for
  everyone");
* `python -m nsm.lexicon.closure` — does a text of a layer use only
  allowed words, by exact form match;
* `python -m nsm.validate` — the rules against meaningless text
  (principle 8), and a checker for each record type that works its
  answers out again from the text;
* `python -m nsm.guess` — the questions a reader could answer without
  reading the text;
* `python -m unittest nsm.test_docs` — every example in the docs is a
  record of the datasets.

`python -m nsm.check` runs them all, with the tests, before a merge.
Every one of them found real defects that were invisible to the eye.
The full list is in [Verification](docs/verification.md).

## 6. Minimum words, maximum schemes

A new word is taken only when it opens several scenarios. The `exchange`
pack adds no words and gives two scenarios; `belief` adds one (`lie`) and
gives three. Variety grows through branches (`vary`) and combinations of
participants, not through the vocabulary.

A word that inflects is a stem and a rule, not a table: the eight
adjectives of `properties` are stems with a declension type, and one
`declension` per language gives every ending — «червоний м'яч»,
«червону книжку», «червоною» — for any object that comes along later.

## 7. Small files, direct names

A module stays under ~250 lines, a function fits on a screen. This is
the rule kept worst: 24 of the 54 modules (tests aside) are over it,
the largest being `validate.py` (3,455 lines), `realize.py` (1,612),
`audit.py` (1,479) and `story.py` (1,271).
Identifiers, slot names, constants, comments and documentation are in
English; the language data is in its own language. A comment explains
*why*, not *what*.

## 8. Meaninglessness is caught by a rule, not by eye

`python -m nsm.validate` checks what I twice missed by reading:

* **dead-step** — a step in the middle of a scenario whose effects no
  one needs later. This is what produced «Він рухався. Після цього був
  близько» ("He moved. After this was near"): the action was inserted,
  but the world never asks about it. The last step is the resolution —
  nobody has to read its effects; a step with no effects at all is pure
  narration, also allowed.
* **dead-fact** — an opening fact that no one reads and no one says.
* **short-sentence** — a sentence of one word. Almost always a dropped
  subject where the sentence is empty without it: «Пішла» ("Went"),
  while «Тарас зрадів» ("Taras was glad") is a sentence.
* **unfilled-slot** — a template slot stayed empty. This is how «Після
  цього в була ця їжа» ("After this at had this food") was found: with
  inverted word order the first slot was taken for the subject, and
  subject drop swallowed the owner.
* **same-sentence**, **repeat** — the same thing twice.
* **early-pronoun** — a person appears as a pronoun before being named.
* **goal** — a goal scenario's start from which no plot reaches the
  goal, or a plot with a dead step.
* **held** — an action that takes a thing from someone who need not
  have it. The planner found «не могла дістати його… сказала: «Я хочу
  ключ»… тож та дала їй ключ» about a key still up on the shelf:
  `give` had never asked whether the giver held the thing.

Every rule appeared after a specific flaw in the output, and none is
about style: all of them check structure. Those above were the first;
there are 23 rules for stories now (counts, places, time, traits,
needs, family, laws, knowledge, kinds and the presentation forms among
them), and a checker for each of the 27 record types. They are all in
[Verification](docs/verification.md).

## 9. A pattern is composed of patterns

The dictionary pattern states the meaning once and asks the scene
machinery — the same one that builds stories — for examples. So an
example does not freeze in the data: different names every time, hence
a different verb gender, a different object case and, where the aspect
allows, a different tense.

Sign of a violation: a module grows its own copy of the machinery. That
was `defrule` — 197 lines with its own Actor and Referent and a table of
two rules. After moving to the shared scenes 71 lines were left, and the
pattern now works for any molecule whose action has a consequence.

Plots go the same way. A goal scenario writes down no steps: the
shortest way through its actions is the plot. Every hole in an action's
preconditions then shows at once, as a plot that slips past the obstacle
it was drawn with. Fixed scenarios never stepped into those holes,
because their author did not.

## 10. A sentence does not repeat a word

«Данило сховав м'яч, тому Микола не міг бачити м'яча» ("Danylo hid the
ball, so Mykola could not see the ball") — within one sentence a word is
not used twice. If a pronoun would be ambiguous here (because another
person of the same gender is nearby), two sentences are better than a
repetition.

A pronoun is ambiguous when someone else would be referred to by **the
same word**, not merely by the same gender: «його» serves both masculine
and neuter. But the subject of a sentence cannot also be its object, so
«Іван не міг його бачити» ("Ivan could not see it") is unambiguous.

## 11. Every simplification is confirmed by the output

After a change: a run, and reading the text by eye, in every language.
This is how «другом його», "u go", "a friend of Thomas's", a false
conclusion about time and a pronoun for a character not yet named were
found.

## 12. One pronoun per sentence, the object rather than the subject

«Він сказав їй» ("He told her") hides both heroes at once, and the
reader has to recall who is who. A name in the subject keeps the story
anchored, a pronoun in the object keeps it from sounding like a police
report — so the first object gets the right to a pronoun, and the
subject only when the object has not taken it.

Hence no «дала йому його» ("gave him it"), «дав Олі його»: a second
pronoun in a sentence reads as yet another person. One form holds one
referent per sentence: «його» for the ball and «його» for Taras do not
meet in one sentence. The same referent may repeat its pronoun across
joined clauses — «сховала його, тож Тарас не бачив його» ("hid it, so
Taras did not see it") reads better than going back to the noun — and
where the clause before already has that very form, the second one may
go: «узяла його й сховала» (slot modifier `opt`).

## 13. Across adjacent sentences a pronoun holds one hero

«Тарас узяв його. Після цього в нього було яблуко» ("Taras took it.
After this he had the apple") — «його» and «нього» are different
referents here, and the reader stumbles on the second. So the pronoun of
the previous sentence stays bound to its hero: anyone else gets a name.

What makes a pronoun unclear is the sentences before it, not its own.
«He gave two eggs to Peter» cannot mean Peter, so the object of a clause
does not stop its subject from being «he»: «Thomas had four eggs. He
gave two eggs to Peter», not «Thomas … Thomas gave two eggs to Peter».
Peter named in the sentence before would still keep «Thomas».

A subject that goes on from its last sentence competes only with those
named in that sentence: «Helen took the bread. Then Mary came back and
thought that it was at home. She looked for it there» is Mary, as any
reader takes it; Helen, two sentences back, no longer blocks «she».

Nor is anyone a rival who could not do what the sentence says: «Тепер
ключ був у нього. Він зрадів» — a key is never glad. This holds where
the verb gives a role only to persons (who goes, says, is glad), but not
for a trait — «вона була добра» may be the food — nor for «де він»,
which may be a person whatever the world of the scene allows.

A thing called by another word than before is named again: after «мав
морквину й сливу», «поклав фрукт у сумку», not «поклав його в сумку».
The pronoun would agree with a word the reader has not yet met.

Together with principle 10 this means pronouns appear less often than
feels natural while writing the code, and that is exactly why the text
reads naturally. There is one check for it — principle 11.

## 14. The relation between events decides the shape of the sentence

One proposition per sentence reads like a list: «Тарас повернувся. Після
цього Тарас думав, що м'яч удома. Тарас шукав м'яч удома» ("Taras came
back. After this Taras thought the ball was at home. Taras looked for
the ball at home"). The scene already knows how its events relate — the
`link` of a proposition — so the realizer joins them the way a person
would:

| Relation | Shape | Example |
|---|---|---|
| the same person acts again | coordination, subject left out | «залишив його вдома й пішов» |
| the same person does the same again | one verb for both | «мав два яблука й вісім слив» |
| contrast (`but`) | always joined | «шукав його там, але не знайшов» |
| consequence, cause | joined most of the time | «…, тому не бачив його» |
| a brief event before the next one | subordinate «коли / when» | «Коли Тарас повернувся, він думав…» |
| the next sentence is about the noun just said | relative clause | «був м'яч, який хотів Данило» |

Limits keep the joins readable: two to four clauses and twelve to
twenty words to a sentence, by the rhythm a text draws (`compose.Style`),
direct speech never joined, a join that would
repeat a word (principle 10) not made; a relative clause takes its
variant without the repeated word instead («дуже хотів ключ, який
хотіла Оксана»). Not every allowed join is made
either — some sentences stay short, or the text gets a rhythm of its own.

The order of two related clauses is a choice too: a cause may follow its
effect («Тарас не бачив її, бо Оля сховала її»), a concession what it
concedes («Він не знайшов її, хоча довго шукав»), or a clause go first
as the subordinate one («Оскільки…, …», «Хоча…, …»). Every choice is
drawn on its own, from the language's data, so no shape of text recurs
often enough to be learnt as the shape ([Rendering](docs/rendering.md#composition)).

## 15. What the reader infers goes unsaid

«Іван дав Ользі яблуко. Тепер яблуко було в Ольги» ("Ivan gave Olha the
apple. Now Olha had the apple") states the obvious. A consequence that
any reader draws from the action is marked `obvious` in the pack and is
said in one text of four: the state still changes, the questions still ask
about it, but the text does not insist. The same goes for an object the
sentence has just named — «знайшов» rather than «знайшов його» in a
joined clause (slot modifier `opt`) — and for a place: «шукав його там»
rather than repeating «удома».

For a number, leaving it out is the point. «Оля мала сім груш. Дала
Марічці три груші» is followed by «Тепер мала чотири груші» in one
text of four; otherwise «Скільки груш в Олі?» takes 7 − 3 to answer.

What follows from "all" is not said either. «У коробці було чотири
цукерки, і всі вони були червоні. Марічка взяла одну цукерку з коробки»
never calls her candy red: «Яка цукерка в Марічки?» takes reading it
back from «всі».

## 16. Typography and euphony belong to the language

Quotation marks, the comma before a conjunction, the alternation
«і / й», «в / у», «y / e», «a / an», «w / we» are rules of one language,
not of the scene. They live in `grammar.yaml` — euphony as regexes over
the finished sentence, quotation marks written into the templates
(«…» in Ukrainian and Spanish, “…” in English, „…” in Polish) — and a
text in one language never borrows the typography of another.
