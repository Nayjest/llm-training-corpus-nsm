# Rendering

[README](../README.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · **Rendering** · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

How a language-neutral scene becomes text: templates, agreement,
pronouns, the discourse layer, numbers and places. The data each
language gives is in [Languages and the dictionary](languages.md).

## Templates and agreement

`nsm/core/realize.py` turns a scene into text using the language's
`grammar.yaml`: a template per predicate (a list means variants; a
question about a fact reuses the variant the story told it with, in
question order where the language has one: "Why did Grace not find
it?", «¿Cuándo volvió Andrés?» — `ask` in the grammar), gender and case
agreement, subject drop where the language allows it, and
pronoun rules — one pronoun per sentence, preferably the object; a
pronoun in one sentence stays bound to its hero in the next; a subject
that goes on competes only with its last sentence, and nobody who could
not do what the verb says («Він зрадів» is no key) is a rival; a person is
named before being referred to (principles 10–13 in [PRINCIPLES.md](../PRINCIPLES.md)).

Last come each language's `euphony` rules, regular expressions over the
finished text. They choose a form the templates cannot know: Ukrainian
«у» or «в» by the sound before («Уранці», «Тарас уранці», «Оля
вранці»), «й» after a vowel, «із» before a sibilant; English "an";
Spanish «e», «u», «del», «al». They also apply each language's
punctuation of quotes: English keeps a quoted sentence's stop inside
(“Feed the dog.”); Spanish puts the stop after the closing guillemet
even after «?» («¿Dónde está?».); Ukrainian and Polish put no stop after
a quote that ends in «?» or «!». The comma where two conjunctions meet
is set there as well: «Чи правда, що, коли тепло, лід тане?».

## The discourse layer

On top of that sits a small discourse layer ([principles](../PRINCIPLES.md) 14–16). The
`link` a proposition carries decides how it meets the previous one:

| Device | Grammar key | Ukrainian | English |
|---|---|---|---|
| same subject, subject left out | `join_and` | «залишив його вдома й пішов» | "left it at home and went away" |
| contrast | `join_but` | «шукав його там, але не знайшов» | "looked for it there, but did not find it" |
| consequence, cause | `join_so`, `join_because` | «…, тому не бачив його» | "…, so he could not see it" |
| brief event first | `when` | «Коли Тарас повернувся, він думав…» | "When Taras came back, he thought…" |
| about the noun just said | `rel_<pred>`, `join_rel` | «був м'яч, який хотів Данило» | "had a ball that Danylo wanted" |
| opening a sentence | `link_<x>`, `link_<x>_state` | «Потім…», «Тепер…», «Нарешті…» | "Then…", "Now…", "Finally…" |

A consequence marked `obvious` in a pack is said only half of the time,
and never joined to its own action by "and" ("She took the pear. Now
she had it", not "She took the pear and had it"); a sentence says a noun
once ("Peter took the key. He put the key on the shelf", not "took the
key and put the key on the shelf"), while the same verb twice is said
once: "had five cucumbers and five carrots"; a relative clause takes a
variant that does not repeat a word of its main clause: «дуже хотів
ключ, який хотіла Оксана», not «…, який дуже хотіла Оксана», and any
template's variant does the same with the sentence before, which comes
before variety: «Він дуже зрадів, але не дав Оксані груші. Оксана
розсердилася на нього», not «Оксана дуже розсердилася»; an `opt` object is left out of a joined clause; a place word with a
`there` form becomes «там» on its second mention. Spanish clitics
(«se la dio») are pronoun cases `cl*` with their own slot before the
verb; a pronoun after a preposition is the case `objp` («розсердилася
на неї», «rozzłościła się na nią»); an English first mention in a
negative clause (`{patient:obj:not}`) takes the noun's `first_not`:
"did not give me any bread", not "some bread"; a Polish weak pronoun that would end a clause moves before its
verb by an `order` rewrite of the finished text: «Michał go nie widział»,
«długo go szukał». Two flags tune subjects per language: `subject_pronouns` (Spanish
and Polish drop the subject rather than say «él», «on») and
`when_pronoun` (whether the main clause after «when» names the subject
with a pronoun).

## Numbers

Numbers are grammar too. `numerals` gives 1–10 in every gender and case
a language has («одна / одну / одне», «jeden / jedną / jedno», «un /
una»), and `counted` says which form of the noun a number takes: in
Ukrainian and Polish the slot's own case for 1, `pl` from 2, `genpl`
from 5 («одна груша, дві груші, п'ять груш»). Slot modifiers say a
prop's count: `num` («дві груші»), `more` («ще дві груші», "two more
pears", «dos peras más») and `kind` — the noun alone, for «Скільки
груш…?». None of them ever becomes a pronoun.

## Places

Prepositions of place are grammar as well. `spots` gives a frame per
relation: `at` for where a thing is, `to` for where it goes, each naming
the case its noun takes — «під {ins}» and «під {obj}» in Ukrainian
(«під ліжком», «під ліжко»), «do {gen}» in Polish («do pudełka»),
"into {obj}" in English. A slot `{place:at}` says the place with the
preposition of the prop's relation; a template may also have a version
for one relation (`put_spot_in`: Polish «włożyła do pudełka», but
«położyła na półce»).

One false-belief scene from an early version, before and after this
layer was added (kept for comparison; the generator has changed since):

```
Яблуко було в Олі. Ганна хотіла його. Оля поклала яблуко вдома. Оля
пішла звідси. Ганна узяла яблуко. Після цього Оля повернулась. Оля
думала, що яблуко вдома. Шукала яблуко вдома. Тому не знайшла яблука.

Яблуко було в Олі. Ганна дуже хотіла його. Оля залишила його вдома й
кудись пішла. Ганна взяла яблуко. Згодом Оля повернулася й думала, що
яблуко досі вдома. Шукала його там, але не знайшла.
```

The same scenario in today's datasets, where the story also ends in the
feelings the scene brings:

```text
Яблуко було в Лесі. Оксана дуже хотіла його. Леся залишила його вдома й
пішла. Оксана взяла яблуко. Коли Леся повернулася, вона думала, що яблуко
досі вдома. Шукала його там, але не знайшла й дуже здивувалася. Вона
засмутилася.
```
