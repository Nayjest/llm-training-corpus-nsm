# Languages and the dictionary

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · **Languages and the dictionary** · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

What a language is made of, and the Ukrainian layered dictionary that
checks lexical closure. How the words become text is in
[Rendering](rendering.md).

## A language is five files

Six languages are told: English, Spanish, Polish, Ukrainian, German and French (`nsm/langs/<code>/`: `en`, `es`, `pl`, `uk`, `de`, `fr`). Each language keeps its words separated by kind:

| File | Content |
|---|---|
| `primes.yaml` | base vocabulary: a word for every object of `nsm/core/objects.yaml` (`object: ball`), grouped by semantic class (`thing`, `food`, `drink`, `dish`, `medicine`, `clothes`, `home`, `people`, `container`, `furniture`; `color` and `size` adjectives), with forms for the templates |
| `molecules.yaml` | action and state words **with usage metadata**: which action they realize (`action`) and which participants they combine with (`combines`) |
| `names.yaml` | 50 people's names with their forms, a man's and a woman's in turn, the same place in the list in every language, and two more `held_out` for the probe (see [Valid and probe](datasets.md#valid-and-probe)); then mother, father, grandmother and grandfather, a doctor, a teacher, a cook, a driver and a seller, and a neighbour (`role:`), called by their role word as a name: «мама», "Mom", «la abuela»; a role of work and the neighbour have a man's word and a woman's, «лікар» and «лікарка», «сусід» and «сусідка» |
| `grammar.yaml` | pronouns, templates, connectors, questions and answers, the templates of every record type, the alphabet, euphony and layouts; the few words that belong to no object: games, skills, pet names, places; and how people are named (`naming`, see [People and their names](#people-and-their-names)) |
| `definitions.yaml` | every concept card said in the language's NSM, for the [definition records](records.md#definitions): the exponents of the primes, then a word and lines per card |
| `first_names.yaml`, `surnames.yaml` | the names and surnames the people of a record are named by, thousands of each, with their forms; written by `tools/names/export.py` from public lists (`tools/names/SOURCES.md`); the German and French lists are written by hand for now |
| `structured.yaml` | the words of the [structured records](proposals/formats.md): the name of each column in the human formats («Ім'я», «Вік»), the words of the values a column draws from (jobs, colours, places, rooms), a schema's file name and title, the lines before the data, and how a request names a format. JSON and YAML keys are the English identifiers of `nsm/core/structured/schemas.yaml`, never these words; `nsm.audit` lists what the file lacks |

```yaml
- key: hide
  action: hide                                     # which action it realizes
  combines: "agent: person, patient: thing|food"   # what it combines with
  forms:
    inf: сховати
    past:
      m: сховав
      f: сховала
```

This is how the generator knows that one can hide a thing or food, but
eat only food.

### Definitions

`definitions.yaml` first lists the words a definition may say outside
braces: each prime a definition says, with its exponents in the forms the definitions need,
then the function words. Then each card has the word a record quotes
and its lines, one for each line of the card. A molecule stays in braces
with its card, so «{землею:ground}» says «землею» and names the card
`ground`. `also` lists the words the stories call the card by besides
its own word: the family and the people at work are called by a word,
as by a name («мама», «лікарка»), and `nsm.audit` fails on such a word
no card's `word` or `also` gives. A card that names a thing has `what`,
the phrase «Що таке …?» takes ("a door", «el pan»), and a person `who`;
`form` picks the wording that agrees with it where the grammar's
`meaning.what` or `meaning.who` is keyed by form (Ukrainian «f» for «Хто
така мати?», Polish «pl» for «Co to są drzwi?»):

```yaml
- prime: KIND
  words: [вид, види, виду, видів, видом]
- prime: BEFORE
  words: [раніше, перед, до, тому, перш]

- id: mother
  word: мати
  who: мати
  form: f
  also: [мама]
  …

- id: ice
  word: лід
  lines:
    - щось {тверде:hard} одного виду
    - раніше це була {вода:water}, воно таке, бо було дуже {холодно:cold}
    - коли {тепло:warm}, через якийсь час це {вода:water}, як раніше
```

A line names the same molecules as the card's line, and only cards of
lower levels; outside braces it says only the listed words. "This
someone" is «ця людина», «esta persona», «ta osoba». A word that is a
card of its own stays in braces: "make" is «виготовляти», «fabricar»,
«wytwarzać», never the prime DO, which these languages also say «робити»,
«hacer», «robić». Two cards never share a word: Polish says the north
«północ» and midnight «dwunasta w nocy»; Ukrainian tells the Moon
«Місяць» from the month «місяць» by the capital. English has only `id`,
`word` and, for a few cards, `also`: its lines are the card's own. `nsm.audit` checks all of it.

## People and their names

A record is written with a marker where a person's name goes, one per
person and case (`core/names.py`). Then each person of the record is
drawn a name of their gender from `first_names.yaml`, and a style from
`naming.styles` in `grammar.yaml` says how the text calls them: the
first time (`first`) and after (`later`). So one story says «Іван
Ткаченко» and then «Іван», another «Ткаченко Іван» and then «Іван»,
another «пані Рак» all along, and most say a first name alone:

```yaml
    - {first: "{first} {surname}", later: "{first}", weight: 5}
    - {first: "{surname} {first}", later: "{first}", weight: 1}
```

A style marked `adult` is not drawn where a child is told of (a story
with a family role, a talk, a dictionary example) or for a person
called by name in a quote: nobody says «пане Ткаченку» to a child. A
`family` record (relations) names nobody by surname. A surname is
declined as the name is, a woman's apart from a man's («Олени
Пустової», «pani Kowalskiej»); `forms` wraps the whole phrase where a
language marks the case on it once ("John Smith's", «a don Juan»);
`rewrite` makes the phrase as one says it («Іванові Ткаченку», not
«Іванові Ткаченкові»). A form that starts small («пані») takes a
capital where a sentence starts, and the euphony chooses again next to
the new name («Оля й Тарас», «Оля і Ярослав»).

The checks read the record with the names of `names.yaml` in the
markers instead, so what they check is the text the realizer writes,
and two records that differ in their names alone are one record. No two
people of a record share a form. One name and one surname in
`HELD_EVERY` (by a hash, with every name that shares a form with them:
Олександр with Олександра) never reach train; the probe's stories are
told of people named from those. Ukrainian draws a name no Ukrainian
list attests, but Wikidata knows as a given name (Аманда, Джошуа), for
one person in five (`naming.rare`).

A record with two languages ([translation](proposals/translation.md))
tells of the same people in both: each person is drawn a first name
that both languages' lists write alike, said in each language's own
forms («Адамові», "Adam"), and no surname or title (`names.same_names`,
`names.told_both`). A name is found in the other list by its letters
with the accents left out; a language in another script says how its
names are written in Latin letters in `translate: latin` (Ukrainian, by
the passport rules of 2010), so «Ілона» meets "Ilona" and «Інес» meets
«Inés». Neither name of a pair is held out. Each pair of languages
shares 34–423 names of each gender, and `nsm.audit` wants at least
`CAST` of each.

The `propername` records are about the names themselves: which word
is the first name, a child's surname, a name in each case, a greeting
in the vocative ([Record types](records.md#proper-names)).

## The Ukrainian layered dictionary

`nsm/lexicon/words.yaml` holds one block per word with its kind
(`prime` / `molecule` / `function` / `name`), layer, semantic
classes, definition and full paradigm. It is built from
`nsm/lexicon/sources/` and the VESUM morphological dictionary by
`python -m nsm.lexicon.build`.

```yaml
- lemma: людина
  kind: prime
  prime: PEOPLE
  classes: [person]
  forms:
    f.nom: людина
    f.gen: людини
    f.dat: людині
```

```python
from nsm.lexicon.model import Lexicon
lex = Lexicon.load()
lex.check("Хтось хоче щось зробити.", layer=0)   # [] — closed
lex["людина"].form("dat")                        # «людині» — gender is known
lex["робити"].agree("f", "past")                 # «робила»
lex.of_class("thing")                            # words for things one can hold
```

`Lexicon` keeps a form → lemmas index, so the closure check needs no
lemmatizer. Current content: 94 prime exponents, 18 molecules in two
layers (17 on layer 1, one on layer 2), 84 function words, 50 names,
and 7 multi-word phrases read from `sources/primes.tsv` — 2,575 word
forms in total (`python -m nsm.lexicon.closure --stats`).

## Usage examples come from the same machinery

A molecule that names an action of the world (column `action` in
`molecules.tsv`) keeps no ready-made example. Instead the generator
builds a throw-away scenario seeded with exactly that action's
preconditions, runs it and shows the result. Each call draws other
names, so the verb's gender changes; different actions put the object
in different cases; where the aspect allows, the tense changes too,
and the questions follow it («Хто їсть грушу?»). The action's
consequences are added only sometimes, as an optional continuation. The
definition keeps to the lexicon it teaches; an example may also name the
world's objects and the family, which the stories teach by use («Мама
дала Тарасові яблуко», not «річ» every time), and the examples of one
answer are told by different voices: names, a family word, «я», «ти».

So the dictionary pattern is **composed of another pattern**: it states
the meaning once and asks the scenes for as many examples as it wants.

```text
> Слово «брехати» означає казати щось і знати, що це неправда.
> Скажи ще щось зі словом «брехати».
< Я брехала Борисові. Лукія Скринник брехала Любославові.
```

The same move turned `defrule` into data: it used to carry its own copy
of the machinery and a table of two rules; now it works for any
molecule whose action has a consequence.
