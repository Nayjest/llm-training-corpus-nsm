# A fact engine: proposal

The last item of retrospective 2 H, asked for by retrospective 1 J: "a
generic fact-record engine (facts in YAML, question templates, a
solver) should come before fifteen more record types". This page
measures what such an engine would replace and lists the decisions it
needs. Nothing here is built yet. The first parts of H are merged:
- shared helpers (#226);
- one list of record types (#227);
- story states and feelings as pack data (#228).

## What there is now

There are 21 one-pass record types (`nsm/core/kinds.py`). Each one is
a module with the same four parts:
- facts or rules in Python tables (`geography.CAPITAL`,
  `history.EVENTS`, `science.MADE_OF`, `measure.ORDERS`);
- a `Record` with its questions;
- a function that answers a question from the facts;
- a renderer from the grammar section of its type.

`nsm.validate` reads each text back with the same templates and answers
again.

They fall into two groups.

**Facts and what follows from them.** science (210 lines), measure
(213), geography (348), history (187), relation (453) and logic (311):
1,722 lines of modules. Their checkers in `validate.py` are small (35
to 61 lines each). A record says facts, and a question asks one of them
or one that follows by a fixed rule:
- a city's continent from its country;
- north of north is north;
- a river through a capital runs through its country;
- a grandmother is a parent's mother;
- a syllogism.

`people` (969 lines, a 215-line checker) is partly of this kind: who
manages whom, what is inside what, ages.

**Computation and pictures.** These are no facts to look up, and an
engine of facts would not help them:
- clock, calendar, numbers, estimate (arithmetic and rounding);
- grid, shape (pictures);
- sequence, predict, steps (a rule or a process run forward);
- mind (beliefs);
- game, program (play and code);
- figure (figures of speech).

Not all of the first group fits one engine, though:
- `logic` answers yes, no or «невідомо». It reasons backwards («Петро
  не грає… — Чи ходить Петро…? — Ні») and with «деякі». A forward
  chainer does neither.
- `history` asks how many years lie between two events: arithmetic on
  years.

So the engine would replace geography, science, measure and relation,
and the fact part of `people` if wanted: about 1,200 lines of modules,
200 lines of checkers, and the tests, which today check each type's
solver by hand. That is less than retrospective 1 expected,
because the checkers are small. The real cost today is elsewhere:
- world knowledge sits in Python tables that only code can extend;
- each new fact type is a new module with its own record shape,
  renderer, reader and audit function.

## What the engine would be

1. **Facts as data.** `nsm/core/facts/<domain>.yaml` holds typed
   relations, `capital_of: {kyiv: ukraine}` and `flows_through: {dnipro:
   [kyiv]}`, and the words stay in each language's grammar, as now.
2. **A few rule forms**, not a general logic:
   - transitive (north of);
   - inverse (south of);
   - inherited through a relation (a capital's continent is its
     country's);
   - composed (a parent's mother is a grandmother).

   The solver chains them forward and keeps, for each derived fact, the
   facts it came from. That proof is what a record must say, so that
   the answer follows from the text and not from memory (the
   guessability rule of retrospective 2 E).
3. **Record specs as data.** A type says which relations to draw, how
   many facts a record states, and which questions it asks:
   - a relation with one end open;
   - yes or no on a derived fact, with no as often as yes;
   - which of two.

   A generic renderer says the facts and questions with the grammar's
   per-relation templates. A generic reader in `validate.py` matches
   the same templates, rebuilds the facts, solves again and compares.
   One audit function checks every relation's templates in every
   language.

## How it would go

Each step is a PR whose output `python -m nsm.diff` shows as the same,
before any change to the texts:

1. The fact format, the solver and the generic renderer and reader,
   with `geography` ported. Its module and checker go; `nsm.diff` shows
   the output is the same.
2. `science` and `measure` ported the same way.
3. `relation`, which needs composed rules. `logic` and `history` stay
   modules.
4. From then on, a new fact domain is a YAML file and grammar
   templates, with no new module. A record type that computes stays a
   module.

## Decisions for the owner

1. **Scope.** Only the fact group above, or also the stories' world?
   Retrospective 1 J asked for goals, costs and norms in the world
   state too. `plan.laws` (#228) is a first step there, and the same
   rule forms could give the stories derived states («works near home»
   from «took the job near home»). That is a larger change to
   `story.py`.
2. **Identical output first.** A byte-identical port is slower but
   safe. Letting the generic renderer change some wordings is faster,
   but every change must then be read in four languages.
3. **Rule forms.** The four above, or general Horn clauses? The four
   cover the rules of geography, science, measure and relation as they
   are read now. Logic's backward and three-valued answers would need
   more. A general form would invite rules no reader can follow in one
   step.
4. **Worth it now?** The saving is about 1,400 lines and one module per
   future fact domain. The expansion plan has no new fact domain queued
   after step 27. If none is planned, the engine can wait until one is,
   and the next work can go to the open findings of retrospective 2
   instead.

The recommendation: decide 4 first. If a new fact domain is coming,
build step 1 with the four rule forms and identical output, and keep
the stories' world out of it.
