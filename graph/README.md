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

`compute.py` puts the knowledge into Python: a new skill means new code.
The next section replaces it for arithmetic.

## Capabilities as data: kg.py

`kg.py` is a generic rule engine (Datalog with stratified negation and
node creation). It knows how to:

- hold facts;
- match a rule's conditions, with variables, `not` and `same`/`differ`;
- add the rule's conclusions, creating new nodes (`new ?x`);
- read a question through a template, turning each part into a row of tokens;
- say the parts of an answer in order.

It has no arithmetic, alphabet or mirror images. Every capability is a
`.kg` file of facts and rules in [`knowledge/`](knowledge):

| File | Holds | Derives |
|---|---|---|
| `numbers.kg` | the order of the ten digits, "after 9 comes 0, carry 1", the order of the places | the addition table, a column with a carry, subtraction (addition read backwards), even/odd digits; column-wise sums and differences of any numbers up to 9,999 |
| `english_numbers.kg` | English number words | reading words into digits ("a hundred and five"), saying digits as words (up to 999) |
| `arithmetic.kg` | 16 question templates | add, subtract (no answer below zero), compare (by the borrow of a subtraction), even/odd, multiply (repeated adding), divide (repeated taking away; no answer when it does not come out even) |
| `rows.kg` | — | rewriting a row of symbols through a glyph map, in order or backwards; an unknown symbol leaves the row unfinished, which is no answer |
| `reflect.kg` | mirror images of letters, digits and brackets, plus 3 templates | horizontal reflection: `box` → `xod`, `2023` → `ƐƧ0Ƨ` |

```bash
python graph/kg.py ask "What is four hundred and twelve minus three hundred and eighty-nine?"   # Twenty-three.
python graph/kg.py ask "Reflect box horizontally."                                               # xod
python graph/kg.py ask "What is seventy-four plus nineteen?" --why     # the rules behind the answer
python graph/kg.py ask "Turn hello upside down." --with graph/knowledge_more/upside_down.kg
python graph/kg.py eval
python graph/test_kg.py
```

New capabilities were added afterwards as files in
[`knowledge_more/`](knowledge_more), with no change to `kg.py`:

| File | Adds | Example |
|---|---|---|
| `backwards.kg` | a template and one rule (every symbol maps to itself) | `Write hello backwards.` → `olleh` |
| `upside_down.kg` | half-turn images (b↔q, 6↔9, a↔ɐ…) | `Turn hello upside down.` → `ollǝɥ` |
| `vertical.kg` | images in water (b↔p, M↔W…), in order | `Reflect bow vertically.` → `pom` |
| `mirror_four.kg` | one fact: `4` ↔ `ᔨ` | `Reflect 1481 horizontally.` goes from no answer to `18ᔨ1` |
| `alphabet.kg` | the letter order and two rules | `What letter comes after q?` → `r`; after `z`: no answer |
| `counting.kg` | two templates that reuse addition and subtraction | `What number comes after ninety-nine?` → `One hundred.` |

| Test (`test_kg.py`) | Result |
|---|---|
| corpus: 1,925 arithmetic questions of datasets/en, 10 kinds | 1,925 / 1,925, about 4 ms each |
| beyond the corpus: three-digit numbers, 12 × 12, 144 ÷ 12 | pass |
| no answer below zero, for an uneven division, ÷ 0, past 999, for unknown words or symbols | pass |
| each `knowledge_more` file: its questions get no answer without the file and the right answer with it; all files together leave the old answers unchanged | pass |

Limits: number words stop at 999, and a thousand needs more words and
rules. Words are split only at spaces and hyphens, so lists such as
"2, 4, 6" cannot be read yet, and sequences are still in `compute.py`.
Negation is checked once per question: knowledge added later cannot take
back a conclusion. Repeated adding is fine for small numbers but slow for
large ones, and a faster method would be another rule file.

## One kernel: the cards run as data on kg.py

`engine.py` holds its matching, attention and inference in Python.
`nsm_kg.py compile` turns the 419 converted cards into
[`knowledge/cards.kg`](knowledge/cards.kg) (generated, ~50k lines). The
`kg.py` kernel runs them with no card-specific code. Each card gives up to
four rules:

| Rule | What it does |
|---|---|
| `attend:CARD` | a soft rule over the card's distinctive features (tf-idf weights); when 45% of them are in the scene, the card is in focus (`gate`: the score decides, the weight stays 1) |
| `recognize:CARD#rN` | a soft rule: each pattern statement is a part weighted by its salience; a frame `frame ?f CARD`, `plays ?f X ?x` is made, weighted by the score |
| `infer:CARD#rN` | a soft rule (score ≥ 0.95) that fires only when the card is in focus; a recognized frame binds its people first (`prefer`); the conclusions are new statements, unless the same statement is already there (`reuse`) |
| `expand:CARD` | the whole card put on given participants |

How close an entity or modifier is to what a card asks for was a set of
constants in `engine.py`. It is now knowledge in
[`knowledge/situations.kg`](knowledge/situations.kg): "someone" fits a named
person at 0.95, a missing time at 0.9, `CAN` for a plain statement at 0.7,
and so on.

The kernel gained three primitives for this, each tested on toy knowledge
in `test_kg.py`:

- **Weights.** A fact is believed at 0–1. A conclusion gets the rule's weight × what it used; the best derivation wins.
- **Soft rules.** These do graded pattern matching. Parts are matched or missing, and the score is the share of part weight found. `maybe` blocks are optional, but if their first condition is there the rest must fit. Also `prefer`, `reuse`, `need`, `gate` and `part … bound`.
- **Contexts.** Every fact holds in a context; rules hold in every context. `context ?c ?parent` makes a supposition see everything the parent holds, now and later, and nothing flows back.

```bash
python graph/nsm_kg.py compile                     # after the cards change
python graph/nsm_kg.py run graph/scenarios/insult.txt
python graph/nsm_kg.py run graph/scenarios/demo/8_told.txt \
    --suppose "s2: KNOW subj=tom content=s3" --suppose "s3: TRUE subj=story not embedded"
python graph/test_nsm_kg.py
```

The suppositions matter in `8_told.txt`. Tom told Anna something and wants her
to believe it; the scene does not say what he knows. It is not a lie in the
world. It is a lie in the supposition "he knows it is false", and not one in
"he knows it is true".

| Test (`test_nsm_kg.py`, same checks as `test_engine.py`) | `engine.py` (Python) | kernel + cards.kg (data) |
|---|---|---|
| self-recognition: each card, expanded on named people, recognized top-1 at ≥ 0.95 | 406 / 419 | 417 / 419 |
| infer rules derive their conclusion from their premises | 251 / 255 | 251 / 255 |
| scenarios (apology, blame, insult→anger, lie, broken promise), no repeated conclusions | pass | pass |
| one-fact controls (thank/bad deed, lie/truth, steal/own umbrella…) | pass | pass |
| suppositions: lie only where he knows it is false; inference inside a supposition, none outside | — | pass |
| time per scene (median) | ~30 ms | ~80 ms |

Still in Python: reading the scene format, rendering English, and the
compiler (it reads the cards through `engine.py`). Attention is a fixed
threshold rather than engine.py's top-20 ranking, so a scene sees slightly
different cards: in `blame.txt`, `afraid` is just below the threshold and
`sad`/`afraid` are not recognized.

## Time, change and revision as data

A story is heard sentence by sentence (`KG.hear`). Each statement is a new
moment `?t`, linked by `step ?t0 ?t`. `read "…" => …` templates in
[`knowledge/english_stories.kg`](knowledge/english_stories.kg) say what a
sentence states (`move $t x v p`, `handle $t x v o`, …); `[a|b|]` in a
template is one of these words, or none; `{x:name}` reads several words as one
node ("box of chocolates" → `box-of-chocolates`). Questions are `ask` templates,
answered as of the latest moment.

| File | What it holds |
|---|---|
| [`time.kg`](knowledge/time.kg) | an event calculus: `at`, `holds`, `may-be`, `away` after each moment; inertia ("what nothing changed stays") as `not moved`, `not lost`; carried things go with the carrier; "the latest of several" (`hit`, `shadow`); the things someone has, in the order they got them |
| [`space.kg`](knowledge/space.kg) | relations and their converses (north/south, left/right, bigger/smaller); positions and sizes as orders along an axis, with "above" also meaning "level on the other axis"; ways between neighbouring places |
| [`stories.kg`](knowledge/stories.kg) | language-neutral: a pronoun refers to whom the sentence before was about; verbs → events; answers to where / where-before / yes-no-maybe / how many / what / who gave / deduction over kinds / induction of a colour / motives |
| [`english_stories.kg`](knowledge/english_stories.kg) | English: sentence and question templates, verb synonyms, pronouns, plurals, colours, motives |
| [`knowledge_more/defaults.kg`](knowledge_more/defaults.kg) | defaults with exceptions: a bird flies unless it is a penguin, an ostrich, dead… |

The kernel gained revision. A `not` that held because a fact was absent is
remembered. When that fact is told later, everything told is thought over
again and what no longer follows is withdrawn; `store.revised` lists it with
the rule that had concluded it. `KG.withdraw` takes a told fact back the same
way:

```
Tweety is a bird.    Can Tweety fly?  yes
Tweety is a penguin.                  revised: can tweety fly  (rule default)
Can Tweety fly?      no
withdraw "Tweety is dead"  ->  Can Tweety fly?  yes again
Mary went to the kitchen. Mary went to the garden.  withdraw the second  ->  Where is Mary?  kitchen
```

```bash
python graph/babi.py graph/scenarios/babi_format     # stories in the bAbI format, written by hand
python graph/babi.py tasks_1-20_v1-2/en               # the bAbI tasks, once downloaded
python graph/test_stories.py
```

`test_stories.py` checks defaults and revision. It also runs 20 random
stories of 60 sentences (moving, taking, dropping, giving) and compares over
1000 answers to "where is …" and "where was … before …" with a direct Python
simulation. All of them agree. A 300-sentence story is heard in ~0.1 s, and a
question takes a few ms.

### Scored on bAbI (tasks_1-20_v1-2, en, 1000 questions per task)

The original download (`dl.fbaipublicfiles.com`) returns AccessDenied, so
the files were taken from two GitHub projects that carry copies
(bgavran/DNC and ethancaballero/Improved-Dynamic-Memory-Networks-DMN-plus).
The 40 files are identical in both. The data is not committed.

The knowledge was first written from the task descriptions, before any bAbI
file was seen ("before"). It was then completed by looking only at the
**train** files. The **test** files were scored once, at the end.

| Task | before (test) | train | test |
|---|---|---|---|
| 1 single fact, 2 two facts, 3 three facts | 100, 100, 100 | 100 | 100 |
| 4 two-arg relations | 0 (no knowledge) | 100 | 100 |
| 5 three-arg relations | 99.8 | 99.8 | 99.8 |
| 6 yes/no, 7 counting | 100, 100 | 100 | 100 |
| 8 lists | 99.6 | 100 | 100 |
| 9 negation, 10 indefinite, 11–13 coreference, conjunction | 100 | 100 | 100 |
| 14 time of day | 0 (no knowledge) | 100 | 100 |
| 15 deduction | 100 | 100 | 100 |
| 16 induction | 99.5 | 100 | 100 |
| 17 positions, 18 sizes, 19 paths | 0 (no knowledge) | 100 | 100 |
| 20 motivations | 100 | 100 | 100 |
| **all** | **74.9** | **99.99** | **99.99** (19,998 / 20,000) |

The whole test set (20,000 questions) runs in ~20 s on one core, with no
training. What the train files taught:

- **Lists (8)** are in the order each thing was *first* had, even if it was put down and taken again.
- **Induction (16)**: for an entity of a known kind, answer with the colour of the member of that kind met *last*. Two guesses fitted to failing stories were wrong (977/1000); the convention was read off the supporting facts of all 1000 questions, and it then held on test.
- **Tasks 4, 14, 17, 18 and 19** needed new knowledge: `space.kg`, the times of day in `time.kg`, and English templates. The kernel only gained the `{x:name}` slot.

The two task 5 misses (in train and test alike) answer "What did X give to
Y?" with an earlier giving, although the story has a later one. In 11 other
such questions the dataset answers with the latest, so no rule fits both.

Limits:

- bAbI's language is templated. Every sentence of the test set is read, but other phrasings are not.
- "Paths" covers one and two steps: every bAbI path is two steps long; a general search is not written yet.
- Answers use a closed world: what is not known to hold gets "no".

```bash
BABI=path/to/tasks_1-20_v1-2/en python graph/test_stories.py   # asserts the test-set scores
```

Without the dataset, `test_stories.py` runs the hand-written stories in
`scenarios/babi_format/` (one small file per task type, all 20).

## Other minds as data

[`knowledge/minds.kg`](knowledge/minds.kg) makes each person's mind a
context. It holds what they saw: they were in the room just before or after
an event, or they came in and looked around. `time.kg` runs inside every
mind unchanged. The same rules, running inside a mind, build that person's
picture of the others' minds, so second-order beliefs need no extra rules.
Minds are made only for people a question asks about.

The kernel gained one thing for this. A conclusion put into another context
is held to the end of the reasoning round and thought over in the next one,
so negation inside minds stays sound (`KG._stratify`, `KG._run`).

ToMi, released test split: 100% on reality, memory, first-order and
second-order false-belief questions; 92.3% overall. Running ToMi's own
generator shows the misses come from its labels:
- published generator: 96.1%;
- the same stories with actions executed in story order: 99.2%.

See [REPORT.md](REPORT.md) for the approach, the features and the checks.

```bash
python graph/tomi.py path/to/tomi_balanced_story_types --split test
python graph/test_minds.py
```

## Rules told in sentences, as data

[`knowledge/english_theories.kg`](knowledge/english_theories.kg) is a small
grammar: `phrase` templates read nested sentences ("If something is big and
it chases the cat then it is red.") into phrase nodes.
[`knowledge/logic.kg`](knowledge/logic.kg) turns those nodes into facts that
describe a rule (`law`, `law-if`, `law-then`, `atom`, `arg`, `var`, `no`). The
kernel turns described rules into real rules (`KG.laws`). So a theory's
rules run like the rules in the `.kg` files, and every answer has a proof
made of the told sentences. "Not" is either told (`assume open`: True,
False or Unknown) or the kernel's negation as failure (closed world).

Abduction works backward over the described rules, in data, to find
candidate facts. The kernel then tries each one in a throwaway copy of the
store (`trial`, `trial-holds`). The kernel now orders negation by what a
rule's conclusions can match, not by predicate name, so a theory's rules can
negate one another's conclusions through the single predicate `so`.

ProofWriter (V2020.12.3), text only:

| Set | Score |
|---|---|
| depth-5 test, closed world (20,058 questions) | 100% |
| depth-5 test, open world (20,030 questions, incl. Unknown) | 100% |
| abduction test (7,181 sets of missing facts) | 100% exact |
| birds-electricity, CWA and OWA (5,270 each) | 100% |
| NatLang (crowd paraphrases) | not read |

See [REPORT.md](REPORT.md) (Part 3) for the approach and the checks.

```bash
python graph/proofwriter.py path/to/OWA/depth-5/meta-dev.jsonl --proofs
python graph/proofwriter.py path/to/OWA/depth-5/meta-abduct-dev.jsonl
python graph/test_theories.py
```
