# NSM concept cards → semantic graph

Turns the concept cards of [`nsm/concepts/`](../nsm/concepts) (460 cards:
419 with an explication, 41 drafts) into one typed, weighted graph for
cheap reasoning: spreading activation with lenses, pattern matching and
rule firing.

This folder is outside the corpus generator: it reads the cards through
`nsm.concepts` and never changes them. Only the statements layer needs an
LLM, and only once, offline.

## Two layers

| Layer | Made by | What it holds |
|---|---|---|
| skeleton | `build.py export`, no LLM | 65 primes (with Ukrainian exponents), 41 areas, 460 concepts with level and area; `USES`/`NEEDS` edges to the molecules a card builds on; `SAYS` edges to the primes an explication says, weighted by frequency |
| statements | an LLM with [`prompt.md`](prompt.md), then `build.py merge` | each explication line as reified statements (`pred` + roles + modifiers + lens tags + salience), links between statements (`BECAUSE`, `IF`, `AFTER`, `OR`…), `recognize` rules (situation → concept) and `infer` rules (cause → effect) |

## Run

```bash
python graph/build.py export               # out/cards.jsonl, out/skeleton/
python graph/build.py batches --size 10    # out/batches/batch_NNN.txt (42 prompts)
# send every batch_NNN.txt to an LLM; save its answer as out/results/batch_NNN.json
python graph/build.py validate             # lists every problem, per card
python graph/build.py merge                # out/graph/nodes.jsonl, edges.jsonl, stats.json
```

`validate` checks what can be checked without judging meaning: valid
JSON, every card of the batch present, predicates and heads only primes
or the card's own molecules, every reference resolving, every
explication line covered, every molecule used, no `content` cycles,
exactly the allowed relation names, and weights in range. `merge` takes
only the cards that pass. Re-send a failing batch, or only its failing
cards, until `validate` is clean.

## Node and edge types in out/graph

- nodes: `prime:*`, `area:*`, `concept:*`, `stmt:<card>#sN`,
  `ent:<card>#X`, `rule:<card>#rN`
- skeleton edges: `IN_AREA`, `USES`, `NEEDS`, `SAYS`
- statement edges: `DEFINED_BY` (concept → statement, weight = salience),
  `PRED`, `ARG:subj|obj|content|to|with|place|about`,
  `MOD:modality|degree|time|duration|place_rel|polarity`,
  `HEAD`, `MOD`, `QUANT`, `OF`, `COUNT`, `SAME_AS`
- links and rules: `BECAUSE`, `IF`, `WHEN`, `BEFORE`, `AFTER`, `OR`,
  `LIKE`, `THE SAME`, `PART`; rule `RULE_IF`/`RULE_THEN`; concept `KIND_OF`,
  `PART_OF`, `OPPOSITE`, `SIMILAR`

Frame variables are local to a card (`ent:angry#X` is not
`ent:sad#X`); what connects cards is shared `prime:*` and `concept:*`
nodes.
