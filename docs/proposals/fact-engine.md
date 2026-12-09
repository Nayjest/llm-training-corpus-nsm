# Fact engine

The last item of retrospective 2 H, asked for by retrospective 1 J:
facts and rules as data, and one solver for the record types that say
facts.

## What it is

- `nsm/core/infer.py` derives what follows from facts. A fact is a
  triple `(relation, a, b)`; `not R` is its negation. A rule takes one
  of four forms:
  - inverse: R(a, b) gives S(b, a);
  - transitive: R(a, b) and R(b, c) give R(a, c);
  - compose: R(a, b) and S(b, c) give T(a, c);
  - exclude: an asymmetric R(a, b) gives not R(b, a), and one of two
    opposite values gives not the other.
- `nsm/core/facts/<domain>.yaml` holds the facts of the world and the
  rules of geography, science, measure and relation.
- These four types read their tables from there and answer through
  `infer.closure`. Their records are the same, byte for byte, in every
  language.
- `validate.read_back` reads a story's sentences back into facts for
  the explain, science, measure, geography and history checkers.

## What it is not

The proposal also planned a generic renderer and record specs as data.
They were not built:
- each type says its facts in its own grammar: science agrees words
  with a thing and joins two facts in a "because" answer, measure says
  numerals, geography puts places in cases;
- logic answers three ways and reasons backwards, and history counts
  years.

So a new fact domain still needs a module that draws its records and
says them. Its facts and rules go in a YAML file, and `infer` solves
them.

The code is not smaller: the four modules lost 24 lines, and the engine
and its data add 270. What changed is where the knowledge lives. The
world's facts and the rules of kinship, directions and comparisons are
data, and one closure replaces four hand-written solvers.
