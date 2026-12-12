# graph/: a reasoning engine whose abilities are data

This folder turns the NSM concept cards of [`nsm/concepts/`](../nsm/concepts)
into a graph and reasons over it **without an LLM**. An LLM was used once,
offline, to convert the cards into statements and rules. At run time there
is only a small rule engine, [`kg.py`](kg.py), and knowledge files (`.kg`)
that say everything it knows: arithmetic, mirror images, what "angry"
means, how a story changes the world, what other people believe, and how to
read a rule told in English.

The design rule: **a new ability is a new `.kg` file, not new code.** The
kernel knows how to match rules against facts. It knows nothing about
numbers, rooms or anger.

There is one optional exception to "no LLM at run time": with `--llm`, an
LLM *reads* a question in free English into a meaning graph of primes and
concepts. It never answers; the kernel does
([Questions in free English](#questions-in-free-english-llm-reader)).

The folder is outside the corpus generator. It reads the cards through
`nsm.concepts` and never changes them.

Contents:
[What it can do](#what-it-can-do) ·
[Questions in free English](#questions-in-free-english-llm-reader) ·
[Results](#results) ·
[How it works](#how-it-works) ·
[Files](#files) ·
[Tests](#tests) ·
[The cards → graph pipeline](#the-cards--graph-pipeline) ·
[The Python predecessors](#the-python-predecessors-enginepy-and-computepy)

Further reading:
- [KG.md](KG.md): the `.kg` language, with examples, and how to add an ability.
- [MEANING.md](MEANING.md): questions in free English, read by an LLM into a
  meaning graph that the kernel answers.
- [REPORT.md](REPORT.md): stories, minds and theories. Each feature is
  explained by its approach and effect, with how it was checked.

## What it can do

Every example below is real output (commands run from the repository root).

**Arithmetic in words**, as rules about digits and columns
([`numbers.kg`](knowledge/numbers.kg), [`arithmetic.kg`](knowledge/arithmetic.kg)):

```
$ python graph/kg.py ask "What is four hundred and twelve minus three hundred and eighty-nine?"
Twenty-three.
```

**A new ability as a file.** Without [`upside_down.kg`](knowledge_more/upside_down.kg)
there is no answer; with it:

```
$ python graph/kg.py ask "Reflect box horizontally."
xod
$ python graph/kg.py ask "Turn hello upside down." --with graph/knowledge_more/upside_down.kg
ollǝɥ
```

**Recognizing a situation** from the concept cards
([`cards.kg`](knowledge/cards.kg), generated from the cards): Mary said
something bad to John, and John knows it and did not want it.

```
$ python graph/nsm_kg.py run graph/scenarios/insult.txt
== world
recognized:
  0.93 angry  (X=Mary, Y=John)
inferred:
  n1: John feels something bad [n2]   (conf 1.0; rule:angry#r2; lens emotion)
  n3: John wants this: John does something [n5]   (conf 0.7; rule:angry#r3; lens motive,time_future)
  ...
```

**Following a story** through time ([`time.kg`](knowledge/time.kg),
[`stories.kg`](knowledge/stories.kg)). Things carried move with the carrier,
and what nothing changed stays as it was:

```
$ python graph/kg.py story "Mary went to the kitchen. Mary picked up the milk. Mary went to the garden. Where is the milk?"
Where is the milk?  ->  garden
```

**Changing its mind.** A default holds until a later fact contradicts it
([`defaults.kg`](knowledge_more/defaults.kg)):

```
$ python graph/kg.py story "Tweety is a bird. Can Tweety fly? Tweety is a penguin. Can Tweety fly?" \
      --with graph/knowledge_more/defaults.kg
Can Tweety fly?  ->  yes
Can Tweety fly?  ->  no
```

**What others believe**, from who was in the room
([`minds.kg`](knowledge/minds.kg)). This is the Sally–Anne test:

```
$ python graph/kg.py story "Sally entered the kitchen. Anne entered the kitchen. The marble is in the basket. \
      Sally exited the kitchen. Anne moved the marble to the box." \
      "Where will Sally look for the marble?" "Where is the marble really?" \
      "Where does Anne think that Sally searches for the marble?"
Where will Sally look for the marble?  ->  basket
Where is the marble really?  ->  box
Where does Anne think that Sally searches for the marble?  ->  basket
```

**Family relations along a chain** ([`kinship.kg`](knowledge/kinship.kg)).
Two links make a third ("a child's aunt is one's sister"), so a chain of any
length is followed link by link:

```
$ python graph/kg.py story "Valerie is Kevin's daughter. Melissa is Valerie's sister. Scott is Melissa's son. \
      Joy is Scott's aunt. Who is Joy to Kevin? Who is Scott to Joy?"
Who is Joy to Kevin?  ->  daughter
Who is Scott to Joy?  ->  nephew
```

**Rules told in English, used as rules, with a proof**
([`english_theories.kg`](knowledge/english_theories.kg), [`logic.kg`](knowledge/logic.kg)).
With `--open`, what does not follow is Unknown rather than False:

```
$ python graph/proofwriter.py --open --theory "The cat likes the bald eagle. The cat chases the mouse. \
      If something likes the bald eagle then it is blue. If something is blue then it chases the tiger. \
      If something chases the mouse then it visits the cat. \
      If something visits the cat and the cat chases the tiger then the tiger likes the bald eagle." \
      --ask "The tiger likes the bald eagle." --ask "The bald eagle visits the cat."
The tiger likes the bald eagle.  ->  True
    tiger like bald-eagle   <- If something visits the cat and the cat chases the tiger then the tiger likes the bald eagle.
      cat visit cat   <- If something chases the mouse then it visits the cat.
        cat chase mouse   (told)
      cat chase tiger   <- If something is blue then it chases the tiger.
        cat is blue   <- If something likes the bald eagle then it is blue.
          cat like bald-eagle   (told)
The bald eagle visits the cat.  ->  Unknown
```

**Abduction: the missing fact.** Which one fact would make a statement true?

```
$ python graph/proofwriter.py --open --theory "Fiona is round. Smart, round things are nice. \
      Red things are nice. If something is red and nice then it is cold." \
      --ask "What one fact would make it true that Fiona is cold?"
What one fact would make it true that Fiona is cold?  ->  so fiona is red
```

**A plan from actions told in English** ([`planning.kg`](knowledge/planning.kg),
[`english_planning.kg`](knowledge/english_planning.kg)). The actions are told
as what each needs, adds and drops; the kernel searches for the shortest
sequence of steps that reaches the goal:

```
$ python graph/kg.py story "$(cat graph/scenarios/planbench_format/blocksworld_domain.txt) As initial conditions I have that, \
      the red block is clear, the yellow block is clear, the hand is empty, the red block is on top of the blue block, \
      the yellow block is on top of the orange block, the blue block is on the table and the orange block is on the table. \
      My goal is to have that the orange block is on top of the red block. What is my plan?"
What is my plan?  ->  unstack yellow orange, put-down yellow, pick-up orange, stack orange red
```

**Rules learnt from examples** ([`kinship.kg`](knowledge/kinship.kg)'s
metarule, `KG.learn`). With the family table forgotten, the kernel learns it
from stories with their answers. Rules propose what would answer an example,
and the examples decide what to keep. The result is a `.kg` text:

```
$ python graph/kg.py learn graph/scenarios/learning/two_links.txt --forget compose
fact compose child child grandchild   # proposed by 2, answers 4 more, 0 fewer
fact compose sibling child nephew   # proposed by 2, answers 2 more, 0 fewer
```

Any answer can show the facts and rules behind it. Use `--why` with
`kg.py ask` or `kg.py story`, or the **Graph** tab of the explorer
(`python -m explorer`): the proof as a tree, why a question has no answer,
minds as contexts, every rule and predicate linked to who makes and uses it.

## Questions in free English (LLM reader)

A template reads one fixed sentence: "What is one plus one?" is answered,
"1 + 1 =" and "One plus one equal" are not. With `--llm`, an LLM reads the
question and writes **what it means**: a graph of NSM primes and card
concepts, the vocabulary of the `nsm_kg.py` situations. The graph is
checked against that closed vocabulary and told to the kernel as facts.
Bridge rules ([`meaning.kg`](knowledge/meaning.kg)) join its statements to
the abilities that compute them. The LLM never answers.

```
$ python graph/kg.py ask --llm "(2 + 3) * 4"
read as (llm:gpt-6-luna):
  s1: [add] obj 2, to 3, result number [c]
  s2: [multiply] obj number [c], by 4, result ? (number)
Twenty.
$ python graph/kg.py ask --llm "List few names"
read as (llm:gpt-6-luna):
  s1: [SAY] subj you [you], obj ? (name), to i [me]
(no answer: the knowledge has no rules for what the question asks)
```

The LLM is called through [ai-microcore](https://pypi.org/project/ai-microcore/),
with its settings in the `.env` file at the repository root. Readings are
cached in [`meaning_cache.json`](meaning_cache.json), so the examples and
tests run without a network. The readings in it come from a model
(`gpt-6-luna`); each entry says which. Bridges exist for arithmetic, for
"where" questions about stories (`time.kg`, `minds.kg`), and for theories of
qualities with yes/no questions (`logic.kg`; `meaning.py --given THEORY`).

On 350 free phrasings of corpus arithmetic questions (digits, notation,
word problems, casual speech, Ukrainian, Spanish, Polish), all 350 are
answered correctly; the templates read 1.4% of them
([`meaning_eval.py`](meaning_eval.py), [REPORT, Part 7](REPORT.md#part-7-free-questions-read-by-an-llm)).
On bAbI and ToMi stories retold in other words, 96.3% of 324 are answered
correctly, where the templates read none; the misses are ToMi's known label
bugs and three readings that place the question outside the story's time
line ([`meaning_stories.py`](meaning_stories.py)). On ProofWriter's NatLang
theories, written by people in their own words, 88.3% of 8,008 questions
are answered correctly in each world, where the templates read almost
nothing (50.3%, the default answer). Every answer is right on the theories
read exactly; the misses come from the reading, mostly qualities written in
other words. "May be" and "can be" now count as facts, as ProofWriter means
them: chosen after the test, and measured on 200 held-out theories, 92.1%
→ 92.6% ([`meaning_theories.py`](meaning_theories.py)).

**[MEANING.md](MEANING.md)** describes the approach in full: why the LLM
only reads, why this graph is the target, the graph format, bridges and how
to add one, the checks, setup, limits and next steps.

## Results

| Check | Data | Score | Details |
|---|---|---|---|
| arithmetic questions of the corpus | `datasets/en`, 1,925 questions | 100% | `test_kg.py` |
| each card recognized as itself | 419 cards | 417 / 419 | `test_nsm_kg.py` |
| bAbI, 20 tasks | test, 20,000 questions | **99.99%** | [REPORT](REPORT.md#part-1-stories-time-and-change-babi) |
| ToMi, beliefs | released test, 5,994 questions | 92.3% (all first-order, reality and memory: 100%) | [REPORT](REPORT.md#part-2-what-other-people-believe-tomi) |
| ProofWriter depth-5, closed and open world | test, 40,088 questions | **100%** | [REPORT](REPORT.md#part-3-rules-told-in-sentences-proofwriter) |
| ProofWriter abduction | test, 7,181 answer sets | **100%** exact | same |
| ProofWriter birds-electricity | 10,540 questions | 100% | same |
| CLUTRR, family relations (graph version) | the 6 released test sets, 3,977 questions | 94.2%; **100%** of the 3,745 the links decide | [REPORT](REPORT.md#part-4-family-relations-clutrr) |
| CLUTRR, the family table learnt instead of given | each set's train stories (200 are enough); its test sets, 3,977 questions | the same as with the given table: 94.2%; **100%** of those the links decide | [REPORT](REPORT.md#part-6-rules-learnt-from-examples-clutrrs-table) |
| PlanBench, writing a plan (task 1) | Blocksworld and Mystery Blocksworld, 4 sets, 1,200 problems | **100%**, each as short as PlanBench's plan | [REPORT](REPORT.md#part-5-plans-planbench) |
| PlanBench, larger problems (task 5) | Blocksworld, 3–12 blocks, 500 problems | 51.8%: all 259 with up to 7 blocks, none with 8 or more (the search stops at 200,000 states); none wrong | same |

No training and no GPU; each benchmark runs in seconds to minutes on one
CPU core. The datasets are not in the repository. [REPORT.md](REPORT.md)
says where each came from, what was used for development, and what was
scored only once at the end. It also says what these scores do *not* show.
For example, bAbI and ProofWriter sentences come from fixed patterns, and
free paraphrase is read only by the LLM reader
([above](#questions-in-free-english-llm-reader)).

## How it works

A `.kg` file holds facts and rules. The kernel adds what the rules conclude
until nothing new follows, then reads the answer off the facts.

```
facts parent: tom anna | anna ben | anna eve           # facts

rule grandparent:                                       # a rule
  if   parent ?x ?y
       parent ?y ?z
  then grandparent ?x ?z

rule answer-grandparent:                                # what to say to a question
  if   grandparent-of ?q ?z
       grandparent ?x ?z
  then say ?q 1 ?x

ask "Who is a grandparent of {z:id}?" => grandparent-of z      # a question pattern
```

```
$ python graph/kg.py ask "Who is a grandparent of ben?" --with family.kg
Tom.
```

The kernel's whole vocabulary, each part with an example in [KG.md](KG.md):

| Part | What it gives the knowledge |
|---|---|
| rules with `not`, `same`, `differ`, new nodes (`new ?x`) | Datalog with stratified negation: "what nothing moved stays where it was" |
| weights and soft rules | graded matching: a card is recognized from most of its pattern ("angry" above scores 0.93) |
| contexts | a supposition, a dream, or a person's mind, which sees what its parent holds |
| `read` / `ask` templates | sentences into facts, questions into goals; `{x:name}` reads "bald eagle" as one thing |
| `phrase` templates | a small grammar: nested sentences such as "if A and B then C" |
| revision | a conclusion that rested on something being absent is withdrawn when it turns up |
| laws | facts that *describe* a rule become a rule, so rules can be told in sentences |
| trials | "suppose this; would that follow?", tried in a throwaway copy |
| plans | actions described by what they need, add and drop; a breadth-first search for the shortest steps to a goal |
| induction | metarules propose facts or laws where an example is not answered; a hypothesis is kept if more examples get their answer with it than lose it |

None of these knows a domain. Time, minds, logic and arithmetic are all
rules on top of them.

## Files

| File | What it is |
|---|---|
| [`kg.py`](kg.py) | the kernel: parsing `.kg`, matching, strata, contexts, templates, grammar, laws, trials, plans, induction; CLI `ask`, `story`, `learn`, `eval`, `stats` |
| [`meaning.py`](meaning.py), [`meaning_prompt.md`](meaning_prompt.md), [`meaning_cache.json`](meaning_cache.json) | the LLM reader: free English into a meaning graph, checked and answered by the kernel (`kg.py ask --llm`); see [MEANING.md](MEANING.md) |
| [`meaning_eval.py`](meaning_eval.py), [`meaning_eval.jsonl`](meaning_eval.jsonl) | the LLM reader scored on 500 free phrasings of corpus arithmetic questions and 33 hand-written probes, from the cache |
| [`meaning_stories.py`](meaning_stories.py) | the LLM reader scored on bAbI and ToMi stories, as given and retold; the stories and their readings stay in `out/` (they come from the datasets) |
| [`meaning_theories.py`](meaning_theories.py) | the LLM reader scored on ProofWriter's NatLang theories (written by people in their own words), closed and open world; the theories and their readings stay in `out/` |
| [`knowledge/`](knowledge) | what is loaded by default (table below) |
| [`knowledge_more/`](knowledge_more) | abilities added later as files only (`--with`): backwards, upside down, vertical mirror, alphabet, counting, defaults |
| [`babi.py`](babi.py), [`tomi.py`](tomi.py), [`proofwriter.py`](proofwriter.py), [`clutrr.py`](clutrr.py), [`planbench.py`](planbench.py) | benchmark runners; also try your own story or theory |
| [`nsm_kg.py`](nsm_kg.py) | compiles the converted cards into `knowledge/cards.kg`; runs a situation |
| [`build.py`](build.py), [`prompt.md`](prompt.md) | cards → graph, with an LLM, once (see below) |
| [`engine.py`](engine.py), [`compute.py`](compute.py) | the first engines, in Python (see below) |
| [`scenarios/`](scenarios) | situations for the cards; hand-written stories in the bAbI and ToMi formats; Blocksworld's actions, told; examples to learn from |
| `test_*.py` | the tests (below) |

| Knowledge file | What it knows |
|---|---|
| [`numbers.kg`](knowledge/numbers.kg), [`english_numbers.kg`](knowledge/english_numbers.kg), [`arithmetic.kg`](knowledge/arithmetic.kg) | digits, columns and carries; number words; add, subtract, compare, multiply, divide |
| [`digits.kg`](knowledge/digits.kg) | a row of digit symbols as a number ("412") |
| [`meaning.kg`](knowledge/meaning.kg) | bridges from a meaning graph's statements (`[add]`, `[go]`, `[THINK]`, IF links …) to the abilities that compute them: arithmetic, time, minds, laws |
| [`rows.kg`](knowledge/rows.kg), [`reflect.kg`](knowledge/reflect.kg) | rewriting a row of symbols; mirror images |
| [`cards.kg`](knowledge/cards.kg), [`situations.kg`](knowledge/situations.kg) | the 419 cards as soft rules (generated); how closely a scene fits a card |
| [`time.kg`](knowledge/time.kg) | an event calculus: where things are after each moment, carrying, "the latest", order of getting |
| [`space.kg`](knowledge/space.kg) | directions, sizes and positions as orders; ways between places |
| [`stories.kg`](knowledge/stories.kg), [`english_stories.kg`](knowledge/english_stories.kg) | what story sentences mean (no English), and the English for it |
| [`minds.kg`](knowledge/minds.kg) | minds as contexts: who saw what, and beliefs about beliefs |
| [`logic.kg`](knowledge/logic.kg), [`english_theories.kg`](knowledge/english_theories.kg) | theories: rules from sentences, open and closed worlds, abduction; the English grammar for them |
| [`kinship.kg`](knowledge/kinship.kg), [`english_kinship.kg`](knowledge/english_kinship.kg) | family relations: how two links make a third, and a metarule that learns how; the English words for them |
| [`planning.kg`](knowledge/planning.kg), [`english_planning.kg`](knowledge/english_planning.kg) | actions told in sentences, what holds and the goal, for the kernel's search; the English for them |

## Tests

```bash
cd graph && for t in test_*.py; do python $t; done
```

| Test | Checks | Time |
|---|---|---|
| `test_kg.py` | the kernel on toy knowledge (weights, soft rules, contexts); 1,925 corpus arithmetic questions; each `knowledge_more` file adds its ability and changes nothing else | ~20 s |
| `test_nsm_kg.py` | cards on the kernel: self-recognition, inference, scenarios, one-fact controls, suppositions | ~65 s |
| `test_engine.py`, `test_compute.py` | the Python predecessors | ~10 s |
| `test_stories.py` | defaults and revision; 20 random stories against a Python simulation; hand-written stories for all 20 bAbI task types | ~5 s |
| `test_minds.py` | false beliefs, second-order beliefs, revision inside minds | ~1 s |
| `test_theories.py` | rules from sentences, open and closed worlds, a rule of `not`s alone, a contradiction refused, proofs, abduction | ~10 s |
| `test_family.py` | family relations along a chain, both ways, in-laws; no answer where gender or the relation is open | <1 s |
| `test_meaning.py` | the LLM reader from the cache: every reading valid, the answers, what is read but not known, the checks that refuse a bad reading, the LLM never answering, story readings reaching `time.kg` and `minds.kg`, theory readings reaching `logic.kg` (closed and open world), the prompt's examples; one live test with `NSM_MEANING_LIVE=1` | ~25 s |
| `test_planning.py` | plans from actions told in sentences: steps in order, shortest, impossible goals, Blocksworld | ~1 s |
| `test_learning.py` | induction: a law learnt, a law refused, the expectation never answers; family links learnt from four stories | ~1 s |

With the datasets downloaded, the same tests also score them:
`BABI=…/tasks_1-20_v1-2/en`, `TOMI=…/tomi_balanced_story_types`,
`PROOFWRITER=…/proofwriter-dataset-V2020.12.3`, `CLUTRR=…/clutrr-emnlp`,
`PLANBENCH=…/LLMs-Planning/plan-bench`.

## The cards → graph pipeline

The cards of `nsm/concepts/` (460 cards: 419 with an explication, 41 drafts)
become a typed, weighted graph in two layers:

| Layer | Made by | What it holds |
|---|---|---|
| skeleton | `build.py export`, no LLM | 65 primes (with Ukrainian exponents), 41 areas, 460 concepts with level and area; `USES`/`NEEDS` edges to the molecules a card builds on; `SAYS` edges to the primes an explication says, weighted by frequency |
| statements | an LLM with [`prompt.md`](prompt.md), then `build.py merge` | each explication line as reified statements (`pred` + roles + modifiers + lens tags + salience), links between statements (`BECAUSE`, `IF`, `AFTER`, `OR`…), `recognize` rules (situation → concept) and `infer` rules (cause → effect) |

```bash
python graph/build.py export               # out/cards.jsonl, out/skeleton/
python graph/build.py batches --size 10    # out/batches/batch_NNN.txt (42 prompts)
# send every batch_NNN.txt to an LLM; save its answer as out/results/batch_NNN.json
python graph/build.py validate             # lists every problem, per card
python graph/build.py merge                # out/graph/nodes.jsonl, edges.jsonl, stats.json
python graph/nsm_kg.py compile             # out/graph -> knowledge/cards.kg
```

`validate` checks everything that can be checked without judging meaning:
- valid JSON, and every card of the batch present;
- predicates and heads are only primes or the card's own molecules;
- every reference resolves, every explication line is covered, and every
  molecule is used;
- no `content` cycles, only the allowed relation names, and weights in range.

`merge` takes only the cards that pass.

All 419 explicated cards are converted and pass `validate`:
- 249 thing cards and 170 scene cards;
- 2,185 statements, 2,328 entities and 726 rules;
- 5,805 nodes and 23,465 edges with the skeleton.

364 cards list something in `issues` (a "than" with no slot, an "as if", a
reciprocal "one another"). These are the converter's notes on what it could
not encode exactly.

Nodes are `prime:*`, `area:*`, `concept:*`, `stmt:<card>#sN`,
`ent:<card>#X` and `rule:<card>#rN`. Edges:
- skeleton: `IN_AREA`, `USES`, `NEEDS`, `SAYS`;
- statements: `DEFINED_BY`, `PRED`, `ARG:*`, `MOD:*`, `HEAD`, `QUANT`, `OF`, `COUNT`, `SAME_AS`;
- links and rules: `BECAUSE`, `IF`, `WHEN`, `BEFORE`, `AFTER`, `OR`, `LIKE`, `PART`, `RULE_IF`/`RULE_THEN`, `KIND_OF`, `PART_OF`, `OPPOSITE`, `SIMILAR`.

Frame variables are local to a card: `ent:angry#X` is not `ent:sad#X`.
Cards connect only through shared `prime:*` and `concept:*` nodes.

### Cards on the kernel

`nsm_kg.py compile` turns each card into up to four rules of
`knowledge/cards.kg`:

| Rule | What it does |
|---|---|
| `attend:CARD` | a soft rule over the card's distinctive features; when 45% are in the scene, the card is in focus |
| `recognize:CARD#rN` | a soft rule: each pattern statement is a part weighted by its salience; makes a frame `frame ?f CARD`, `plays ?f X ?x`, weighted by the score |
| `infer:CARD#rN` | fires (score ≥ 0.95) only for a card in focus; a recognized frame binds its people first; an existing statement is reused, not repeated |
| `expand:CARD` | the whole card put on given participants |

How closely an entity or modifier fits what a card asks for is knowledge
too ([`situations.kg`](knowledge/situations.kg)). For example, "someone"
fits a named person at 0.95.

Situations can be supposed. In
[`scenarios/demo/8_told.txt`](scenarios/demo/8_told.txt), Tom told Anna
something, and it is a lie only in the supposition "he knows it is false":

```bash
python graph/nsm_kg.py run graph/scenarios/demo/8_told.txt \
    --suppose "s2: KNOW subj=tom content=s3" --suppose "s3: TRUE subj=story not embedded"
```

| Check | `engine.py` (Python) | kernel + `cards.kg` (data) |
|---|---|---|
| each card, expanded on named people, recognized top-1 at ≥ 0.95 | 406 / 419 | 417 / 419 |
| infer rules derive their conclusion from their premises | 251 / 255 | 251 / 255 |
| scenarios (apology, blame, insult → anger, lie, broken promise) and one-fact controls | pass | pass |
| time per scene (median) | ~30 ms | ~80 ms |

## The Python predecessors: engine.py and compute.py

Before the kernel, the same work was done in Python. Both programs still
run and are tested, and they show why the kernel exists.

**`engine.py`** reasons over `out/graph` directly, in these steps:
1. `spread`: lens-weighted activation picks the cards to attend to.
2. `recognize`: the best binding of each card's pattern to the situation.
3. `infer`: forward chaining with the cards in focus.
4. `think`: repeats the steps above until nothing new comes.

It taught the choices the kernel's card rules keep:
- what is only thought, wanted or quoted is not a fact;
- a rule fires only at a match of 0.95 or more, with every person in its
  conclusion bound;
- only cards in focus fire.

```bash
python graph/engine.py run graph/scenarios/insult.txt --lens motive
python graph/engine.py expand angry Y=john X=mary
```

**`compute.py`** attaches procedures to the math cards (`add`, `half`,
`even`…). It finds sequence rules by trying shapes, simplest first, and
answers "No rule found." rather than guessing. It answers all 2,645
arithmetic and sequence answers of the corpus. But a new skill there means
new code. `kg.py` replaced it for arithmetic with
[`numbers.kg`](knowledge/numbers.kg) and
[`arithmetic.kg`](knowledge/arithmetic.kg). Sequences are still in
`compute.py`.

Known limits of the knowledge so far:
- number words stop at 999;
- planning (a sequence of actions towards a goal) is not written yet;
- free paraphrase is read only with `--llm`, and only arithmetic and
  "where" questions about stories have bridges; without it, every reader is
  a set of patterns.
