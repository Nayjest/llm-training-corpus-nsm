# Languages and the dictionary

[README](../README.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · [Scenario catalogue](catalogue.md) · [Rendering](rendering.md) · **Languages and the dictionary** · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

What a language is made of, and the Ukrainian layered dictionary that
checks lexical closure. How the words become text is in
[Rendering](rendering.md).

## A language is four files

Each language keeps its words separated by kind:

| File | Content |
|---|---|
| `primes.yaml` | base vocabulary: a word for every object of `nsm/core/objects.yaml` (`object: ball`), grouped by semantic class (`thing`, `food`, `home`, `container`, `furniture`), with forms for the templates |
| `molecules.yaml` | action and state words **with usage metadata**: which action they realize (`action`) and which participants they combine with (`combines`) |
| `names.yaml` | people's names with their forms; then mother, father, grandmother and grandfather, and a doctor, a teacher, a cook, a driver and a seller (`role:`), called by their role word as a name: «мама», "Mom", «la abuela»; a role of work has a man's word and a woman's, «лікар» and «лікарка» |
| `grammar.yaml` | pronouns, templates, connectors, questions and answers — no content words |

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

## The Ukrainian layered dictionary

`nsm/lexicon/words.yaml` holds one block per word with its kind
(`prime` / `molecule` / `function` / `name` / `phrase`), layer, semantic
classes, definition and full paradigm. It is built from
`nsm/lexicon/sources/` and the VESUM morphological dictionary by
`python -m nsm.lexicon.build`.

```yaml
- lemma: людина
  kind: prime
  prime: SOMEONE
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
lemmatizer. Current content: 92 prime exponents (the 65 primes with
their allolexes), 18 molecules in two layers, 83 function words, 13
names, 7 phrases — 2,023 word forms in total (`python -m nsm.lexicon.closure --stats`).

## Usage examples come from the same machinery

A molecule that names an action of the world (column `action` in
`molecules.tsv`) keeps no ready-made example. Instead the generator
builds a throw-away scenario seeded with exactly that action's
preconditions, runs it and shows the result. Each call draws other
names, so the verb's gender changes; different actions put the object
in different cases; where the aspect allows, the tense changes too,
and the questions follow it («Хто їсть їжу?»). The action's consequences
are added only sometimes, as an optional continuation. An example keeps
to the objects the dictionary can name — «річ», «їжа» rather than
«м'яч» — so the record stays inside the lexicon it teaches.

So the dictionary pattern is **composed of another pattern**: it states
the meaning once and asks the scenes for as many examples as it wants.

```text
> Слово «брехати» значить казати щось і знати, що це не правда.
> Скажи ще щось зі словом «брехати».
< Ганна брехала Олі. Іван брехав Олі.
```

The same move turned `defrule` into data: it used to carry its own copy
of the machinery and a table of two rules; now it works for any
molecule whose action has a consequence.
