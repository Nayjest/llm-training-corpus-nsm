# Development principles

The rules that keep this package small. Each one appeared after a
specific mistake, so none of them is abstract. Ukrainian examples are
quoted as the generator produced them, with an English gloss.

## 1. Data describes, code executes

Scenarios, actions, words and templates are YAML. Python only executes
them. Sign of a violation: adding a story required writing a function.

Before: every scenario was a 30-line function. Now: a record in
`nsm/core/packs/*.yaml`. Thirty-one scenarios take less code than four
did before.

## 2. One subject, one place

`core` knows no language. `langs/<code>` holds only words. `lexicon`
knows nothing about scenes. If a module has to change when a language
is added, the boundary is in the wrong place.

## 3. Extension without edits

A new action, scenario, pack or language is added as a file. Therefore:

* a scenario declares `needs` — without those actions it silently drops
  out;
* a language is checked by `Language.supports` — a scenario whose words
  are missing is simply unavailable in that language;
* a pack is switched off by not naming it.

Consequence: there are no incompatible states, and there is not a
single `if lang == "uk"`.

## 4. Truth comes from the state, not from the text

Questions are derived from the facts of the world after the scenario has
run, so they cannot contradict the text. An action declares its own
cause (`because`) — otherwise "why" would point at the previous sentence
rather than at the real cause.

## 5. Checks instead of conventions

What a machine can check, a machine checks:

* `python -m nsm.audit` — does every language have every form the
  templates ask for (derived from the roles, not "everything for
  everyone");
* `python -m nsm.lexicon.closure` — does a text of a layer use only
  allowed words, by exact form match.

Both checks found real defects that were invisible to the eye.

## 6. Minimum words, maximum schemes

A new word is taken only when it opens several scenarios. The `exchange`
pack adds no words and gives two scenarios; `belief` adds one (`lie`) and
gives three. Variety grows through branches (`vary`) and combinations of
participants, not through the vocabulary.

## 7. Small files, direct names

A module stays under ~250 lines, a function fits on a screen.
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
* **short-sentence** — a two-word sentence. Almost always a dropped
  subject where the sentence is empty without it: «Був далеко» ("Was
  far"), «Сховав її» ("Hid it").
* **unfilled-slot** — a template slot stayed empty. This is how «Після
  цього в була ця їжа» ("After this at had this food") was found: with
  inverted word order the first slot was taken for the subject, and
  subject drop swallowed the owner.
* **same-sentence**, **repeat** — the same thing twice.
* **early-pronoun** — a person appears as a pronoun before being named.

Every rule appeared after a specific flaw in the output, and none is
about style: all of them check structure.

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
pronoun in a sentence reads as yet another person. The same form is not
used twice in a sentence either — «сховала його, тому не бачила його»
("hid it, so did not see it") turns the second one back into the word.

## 13. Across adjacent sentences a pronoun holds one hero

«Тарас узяв його. Після цього в нього було яблуко» ("Taras took it.
After this he had the apple") — «його» and «нього» are different
referents here, and the reader stumbles on the second. So the pronoun of
the previous sentence stays bound to its hero: anyone else gets a name.

Together with principle 10 this means pronouns appear less often than
feels natural while writing the code, and that is exactly why the text
reads naturally. There is one check for it — principle 11.
