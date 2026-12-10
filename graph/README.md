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

## The converted graph

All 419 explicated cards are converted (`out/results/`, 42 batches) and
pass `validate` with no problems: 249 thing cards and 170 scene cards, 2,185
statements, 2,328 entities, 726 rules. Merged with the skeleton:
5,805 nodes and 23,465 edges. 364 cards list something in `issues` (a
"than", "from" or "on" with no slot, an "as if", a reciprocal "one
another"). These are the converter's notes on what it could not encode
exactly, and the first place to look when improving the schema.

## Reasoning: engine.py

`engine.py` reasons over `out/graph` without an LLM:

| Step | What it does |
|---|---|
| `spread` | lens-weighted activation from the situation's primes and concepts over the cards (tf-idf on the statements' predicates and heads, ×3 for statements carrying the lens, one hop along `USES`): which cards to attend to |
| `recognize` | for each card, the best binding of its `recognize` pattern to the situation (backtracking over statements, variables bound consistently and to different people, heads matched up the `KIND_OF`/genus taxonomy, links counted); a graded score, so partial matches show |
| `infer` | forward chaining with the `infer` rules of the cards in focus (the recognized ones and the `attend` most activated), each new statement with its confidence (rule strength × match × premises) and the statements it came from |
| `expand` | top-down: a card's statements instantiated on given participants |
| `think` | spread → recognize → infer, repeated until a round adds nothing; a card can be recognized only after inference completes it (`angry` needs the bad feeling) |

Situations are small text files in the cards' vocabulary
([`scenarios/`](scenarios)):

```text
mary = SOMEONE name=Mary
john = SOMEONE name=John
insult = SOMETHING BAD
s1: DO subj=mary obj=insult to=john time=BEFORE
s2: KNOW subj=john content=s1
s3: THINK subj=john about=s1 content=s4
s4: DO subj=mary obj=insult to=john time=BEFORE quoted
s5: DONT_WANT subj=john content=s4 time=BEFORE quoted
```

```bash
python graph/engine.py run graph/scenarios/insult.txt                 # recognize + infer
python graph/engine.py run graph/scenarios/insult.txt --lens motive   # only what the motive lens selects
python graph/engine.py expand angry Y=john X=mary                     # what «angry» says about them
python graph/engine.py card promise                                   # a card's statements and rules
```

```text
recognized:
  0.93 angry  (Y is angry with X; X=Mary, Y=John)  <- after inference
inferred:
  i1: John feels something bad [n1]   (conf 1.0; rule:angry#r2 because of s3, s1, s4; lens emotion)
  i3: John wants this: John does something [n2]   (conf 0.7; rule:angry#r3 because of s2, s1; lens motive,time_future)
```

Choices that keep it from over-generating, each of them a lesson from the tests:

- A statement held only as content of another (a thought, a want, a quote) is
  not a fact: "John wants to do something" does not assert "John does something".
  `quoted` / `embedded` mark such statements in a situation; KNOW/SEE/HEAR
  content counts as fact.
- A rule fires only with a match ≥ 0.95, and only if every person in its
  conclusion is bound, either by its premises or by recognition of its card
  (`promise` knows who Y is when only "X did not do it" is stated).
- Only the cards in focus fire their rules: a generic rule ("something
  happens → something moves" of `wind`) stays out of a scene about people.
- Links between statements count for recognition (`tomorrow` vs `yesterday`
  differ only in AFTER/BEFORE) but not for firing rules: situations seldom say
  "because" about their own statements.

### Tests

```bash
python -m unittest graph.test_engine -v      # 13 tests
python graph/test_engine.py --report         # per-card details
```

| Test | Result |
|---|---|
| every card, expanded on named people, is recognized as itself (top-1, score ≥ 0.95) | 406 / 419 |
| every infer rule, given only its premises, derives its conclusion | 251 / 255 |
| dropping a card's most salient statement lowers its score | ≥ 80 % of cards (the rest: one branch of an OR) |
| scenarios: insult → angry, apology, blame, lie, broken promise | pass |
| `think()` on a scenario, 419 cards, one CPU core | median ≈ 28 ms |

The misses are mostly cards whose own statements conflict (`old`: "lived more
than many other people" has no slot for "than") or near-duplicates
(`sweater`/`jacket`, `thousand`/`hundred`, which differ in words the schema
does not keep).

## Numbers: compute.py

Matching patterns does not count, so `compute.py` attaches procedures to
the math cards (*procedural attachment*): `add`, `subtract`, `multiply`,
`divide`, `half`, `less`, `even`, `odd` and the prime MORE. A statement
whose predicate has a procedure and whose numbers are known gets its result
as a new number, with the procedure as its source. `even` is computed the
way its card defines it: n things go into two places, as many in one as in
the other.

Sequences are induction: `induce` tries rule shapes built from those
procedures, simplest first (a step, a whole-number ratio, a step growing by
one, squares, the sum of the two before, two steps in turn, a repeating
group), keeps the first whose parameters fit every element (or all but
one, to find a wrong element), then runs the rule forwards or backwards.
A sequence no shape fits gets "No rule found.", never a guess. Rules are
said with the corpus's own templates (`nsm/langs/en/grammar.yaml`).

```bash
python graph/compute.py ask "What is seventy-four minus seven?"
python graph/compute.py eval                 # all arithmetic and sequence records of datasets/en
python -m unittest graph.test_compute -v
```

| Test | Result |
|---|---|
| corpus: 1,925 arithmetic records (10 question kinds) and 240 sequence records (numbers, letters, symbols, one wrong element), 2,645 answers including the rule in words | 2,645 / 2,645 |
| beyond the corpus: zero, fractions, ×5 ratios, new steps and starts, a wrong element in new numbers, position 100 | pass |
| no shape fits (cubes, primes, digits of π): "No rule found." | pass |

The rule shapes were chosen knowing which families the corpus generator
uses, so the corpus score shows the reader and the rules are right, not
that the shapes were discovered. Cubes, primes or any rule outside the
shapes are not found: the hypothesis space is fixed and hand-written.
