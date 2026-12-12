# Meaning graphs: an LLM reads, the kernel reasons

This page describes the free-English reader of `graph/`: why it exists, how
it works, how to set it up, how to extend it, and what it does not do.

**In one sentence:** an LLM turns a question into a graph of what it
*means*, made only of NSM primes and card concepts; the kernel
([`kg.py`](kg.py)) checks the graph and answers it with its own rules. The
LLM never answers.

```
$ python graph/kg.py ask --llm "(2 + 3) * 4"
read as (llm:gpt-6-luna):
  s1: [add] obj 2, to 3, result number [c]
  s2: [multiply] obj number [c], by 4, result ? (number)
Twenty.

$ python graph/kg.py ask --llm "Sally and Anne are in the room. The ball is in the basket. Sally goes out. Anne moves the ball to the box. Where will Sally look for the ball?"
read as (llm:gpt-6-luna):
  s1: [BE (SOMEWHERE)] BEFORE subj Sally, place room
  s2: [BE (SOMEWHERE)] BEFORE subj Anne, place room
  s3: [BE (SOMEWHERE)] BEFORE subj ball, place basket
  s4: [leave] BEFORE subj Sally, from room
  s5: [put] BEFORE subj Anne, obj ball, to box
  s6: [search] AFTER subj Sally, obj ball, place ?
  time: s1 > s2 > s3 > s4 > s5 > s6
Basket.
```

1. [The problem](#1-the-problem)
2. [The idea: reading and reasoning are separate](#2-the-idea-reading-and-reasoning-are-separate)
3. [Why a graph of primes and concepts](#3-why-a-graph-of-primes-and-concepts)
4. [The meaning graph](#4-the-meaning-graph)
5. [From the graph to facts](#5-from-the-graph-to-facts)
6. [Bridges: from meaning to computing](#6-bridges-from-meaning-to-computing)
7. [Trust: checks, read-back, cache, tests](#7-trust-checks-read-back-cache-tests)
8. [Setup: ai-microcore and .env](#8-setup-ai-microcore-and-env)
9. [Measured](#9-measured)
10. [What it does not do](#10-what-it-does-not-do)
11. [Next steps](#11-next-steps)

## 1. The problem

Before this reader, every reader in `graph/` was a set of sentence patterns
(`ask` and `read` templates, [KG.md §2](KG.md#2-questions-and-answers)). A
pattern reads one wording. The knowledge to answer may be there, but the
question is not read:

| Question | Template reader | `--llm` |
|---|---|---|
| What is one plus one? | Two. | Two. |
| What is one plus one *(no "?")* | no answer | Two. |
| 1 + 1 = | no answer | Two. |
| One plus one equal | no answer | Two. |
| What's 412 take away 389? | no answer | Twenty-three. |
| (2 + 3) * 4 | no answer | Twenty. |
| If I have 3 apples and buy 4 more, how many apples do I have? | no answer | Seven. |
| John picked up the apple and walked to the office. Where is the apple now? | no answer | Office. |
| Sally and Anne are in the room. … Sally goes out. Anne moves the ball to the box. Where will Sally look for the ball? | no answer | Basket. |

More templates do not solve this. Phrasings are endless, and a template
per phrasing per ability multiplies. The fix is to read the *meaning* once,
in one general form, and let every ability work from that form.

## 2. The idea: reading and reasoning are separate

```
 question ──► LLM ──► meaning graph ──► check ──► facts ──► kernel + bridges ──► answer
 (any text)   reads   (JSON: primes,    closed     (same as    rules compute      (or none)
                       concepts)        vocabulary  nsm_kg       it; --why shows
                                                    situations)  the proof
```

| Part | Does | Does not |
|---|---|---|
| LLM ([`meaning.py`](meaning.py), [`meaning_prompt.md`](meaning_prompt.md)) | reads any wording into a graph; says what is asked | answer, compute, or add facts it knows |
| check (`validate`) | refuses anything outside the vocabulary, dangling roles, a question that asks nothing | guess or repair |
| facts (`to_graphlet` + `nsm_kg.situation_text`) | the graph as the same facts a card situation has | interpret |
| bridges ([`knowledge/meaning.kg`](knowledge/meaning.kg)) | say which statement asks which computation | compute |
| abilities (`arithmetic.kg`, …) | compute, as before | read English |

Why the LLM must not answer:
- **The answer stays checkable.** It follows from rules. `--why` lists every
  fact and rule behind it, as for any other answer of the kernel.
- **A wrong answer is a visible wrong reading.** The reading is printed
  first. If the LLM misreads "412 minus 389" as 389 − 412, you can see it.
- **No answer means no knowledge.** When no rule computes what was asked,
  the kernel says so. It does not fall back on the LLM's guess.
- **Abilities stay data.** A new ability is still a `.kg` file (the design
  rule of [README](README.md)). The LLM only widens what can be *read*.

## 3. Why a graph of primes and concepts

The LLM could have been asked for several other things. Each was weighed:

| Target | Why not |
|---|---|
| The answer | Nothing to check; the point of the kernel is lost. |
| A template and its slots ("template 12, a=one, b=one") | Still limited to the questions someone wrote templates for. One template per question kind per ability. |
| A canonical English sentence | The same limit, plus exact string matching on LLM output. |
| An open logical form (`capital_of(france, ?x)`) | Open vocabulary: every new predicate needs new rules, and nothing can be checked. |
| Kernel goal facts (`add q1 r1 r2`) | Ties the LLM to internal predicate names and row encodings; errors are hard to read. |
| **A graph of NSM primes and card concepts** | **Chosen.** |

The reasons for the chosen target:
- **A closed vocabulary can be checked.** There are 65 primes and about 460
  concepts. A predicate outside them is refused before any reasoning.
- **It is the kernel's own general input.** It is the vocabulary of the
  `nsm_kg.py` situations, which the 419 card rules (`cards.kg`) already
  match. The cards' `recognize` and `infer` rules see a meaning graph like
  any other situation.
- **It is compositional.** A statement's result is an entity that the next
  statement can use, so nested questions need nothing new.
- **It does not depend on the language.** Primes and concepts are the same
  for every language. The corpus questions in Ukrainian, Spanish and
  Polish are read and answered as well as the English phrasings (§9);
  whether each gives exactly the graph of its English version was not
  compared.

## 4. The meaning graph

The LLM writes one JSON object. The full instructions it gets are in
[`meaning_prompt.md`](meaning_prompt.md); `python graph/meaning.py --prompt`
prints them with the vocabulary appended.

```json
{"kind": "question",
 "entities": [{"id": "a", "head": "SOMETHING", "is": "number", "value": "412"},
              {"id": "b", "head": "SOMETHING", "is": "number", "value": "389"},
              {"id": "r", "head": "SOMETHING", "is": "number"}],
 "statements": [{"id": "s1", "pred": "subtract", "roles": {"from": "a", "obj": "b", "result": "r"}}],
 "asked": "r"}
```

| Key | Meaning |
|---|---|
| `kind` | `question` (asks for something), `request` ("count to ten", "list some names"), `statement` (only tells), `none` (no content: a greeting) |
| `asked` | for a question or request: the entity that is the answer. It has a kind (`head`, `is`) but never a value. For a yes/no question ("Is it true that Bob is blue?"): the statement it asks about. |
| `entities[].head` | a prime (SOMEONE, SOMETHING, WHERE, WORDS, I, YOU …) or a concept |
| `entities[].is` | the concept it is an instance of: `number`, `name`, `room` … |
| `entities[].value` | a number from the question, always in digits ("four hundred and twelve" → `"412"`) |
| `entities[].name` | a proper name ("Mary"); for a place or a thing in a story, the message's own words for it ("kitchen", "red basket"); for a quality in a theory, one plain word ("blue"). A story's answer is said with them, and a theory's facts and rules are joined by them (§6). |
| `entities[].mods`, `quant` | describing primes (GOOD, BIG, OTHER …); ONE, TWO, SOME, ALL, MUCH, LITTLE |
| `statements[].pred` | a prime (DO, THINK, SAY, BE (SOMEWHERE) …) or a concept used as a verb (`add`, `go`, `give` …) |
| `statements[].roles` | `subj`, `obj`, `content`, `to`, `with`, `place`, `about` (as in the card graphs), and `from`, `by`, `result` (for operations) |
| `statements[].mods` | `polarity`, `modality`, `degree`, `time`, `duration`, `place_rel`, as in the card graphs |
| `links` | between statements: BECAUSE, IF, WHEN, BEFORE, AFTER, OR, LIKE, THE SAME, PART |
| `note` | what the LLM could not say with this vocabulary (kept, not used) |

Conventions the bridges rely on (the prompt states them):

| Operation | Statement |
|---|---|
| a + b | `add`, `obj` = a, `to` = b, `result` = r |
| a − b | `subtract`, `from` = a, `obj` = b, `result` = r (the question's order, even when b is bigger) |
| a × b | `multiply`, `obj` = a, `by` = b, `result` = r |
| a ÷ b, "half of a", "a quarter of a", "½ × a" | `divide`, `obj` = a, `by` = b (2, 4), `result` = r |
| the greater (smaller) of a and b | `compare`, `obj` = a, `with` = b, `result` = r, and r has `mods` BIG (SMALL) |
| is a even or odd | `[BE (SOMEONE/SOMETHING)] subj` a, `obj` k (asked, `head` KIND); k is offered as `is` even OR `is` odd: `[BE (SOMEONE/SOMETHING)] subj` k, `obj` e, and the same for o, joined by an `OR` link |
| a word problem | its story as told (who has, buys, gives what), then the operation the question asks |

For stories:

| The message says | Statement |
|---|---|
| X goes, walks, travels, enters … to P | `go`, `subj` X, `to` P |
| X leaves, exits P | `leave`, `subj` X, `from` P |
| X takes, picks up, grabs O | `take`, `subj` X, `obj` O |
| X puts down, drops, discards O | `put`, `subj` X, `obj` O, and no place |
| X puts or moves O into C | `put`, `subj` X, `obj` O, `to` C |
| X gives O to Y | `give`, `subj` X, `obj` O, `to` Y |
| X is (is not) in P | `BE (SOMEWHERE)`, `subj` X, `place` P (`polarity` neg) |
| where is X? where was X at first? | `BE (SOMEWHERE)`, `subj` X, `place` p, p asked |
| where will A look for O? | `search`, `subj` A, `obj` O, `place` p, p asked |
| where does A think O is? | `THINK`, `subj` A, `content` (`BE (SOMEWHERE)`, `subj` O, `place` p) |
| where does A think B will look for O? | `THINK`, `subj` A, `content` (`search`, `subj` B, `obj` O, `place` p) |

People are entities with `head` SOMEONE. Each person, place and thing is one
entity, however the message names it: the LLM resolves "she", "they" and
"the woman". Two people doing one thing are two statements.

**Time.** A story is one message, and its order in time is a line of links:
each statement is linked to the one that happened just before it,
`{"from": "s2", "rel": "AFTER", "to": "s1"}` (or `s1 BEFORE s2`, the
same). The question's own statement is linked after the last event, so it
asks about that moment; a question about the beginning ("at first",
"originally") is linked before the first event instead. This was chosen
over `time` mods (BEFORE, NOW, AFTER), which say past or future but not
which event came first, and over the order of the statements in the list,
which the facts cannot see. A link is a fact the kernel reads (`link u_s2
AFTER u_s1`), the check can test (§7), and the read-back shows (`time: s1 >
s2 > s3`). The cost: one link per sentence, and two things that happen at
once are told one after the other.

For theories (facts and rules, then a question whether something follows):

| The message says | Reading |
|---|---|
| Bob is blue; "Bob has been blue", "he's feeling blue" | `BE (SOMEONE/SOMETHING)`, `subj` bob, `obj` q, where q is an entity with `head` SOMETHING and `name` "blue" |
| Bob is not blue | the same, with `polarity` neg |
| Bob may be round; he can be cold | the same, with `modality` MAYBE or CAN; in a theory it counts as said (§6) |
| Bob is blue because he is green | two facts; a `BECAUSE` link may join them, and it does not make a rule |
| Gary has red hair; he wears a green coat | Gary is red; Gary is green (a quality of the body or the clothes is the person's) |
| if you meet Harry, you will know that he is young | Harry is young (framing adds no statement) |
| he works outside; the other kids made fun of him | no statement: only qualities are written |
| if someone is A and B then they are C; A, B people are C; people who are A and B tend to be C; some A people are B, which makes them C | x, a person with no name; statements x A, x B, x C; links `C IF A` and `C IF B` (from the conclusion to each condition) |
| is it true that Bob is (not) blue? | that statement, and `asked` is its id |

A quality is not a concept: "nice" and "rough" are not in the cards, and
"kind" (gentle) is not the prime KIND. So a quality is an entity with a
name, as a place in a story is, and the prompt asks for one plain word that
the message's description stands for ("green with envy" → "green"), and
the message's own word when it is one ("nice", not "good"). The theory and
the question are read in separate messages, so a quality must get the same
word in both; a person, the same name. Hedges ("usually",
"often", "tend to") are not written: a general sentence is a rule. "May be"
and "can be" are written (MAYBE, CAN), and the theory bridges count them as
said: in ProofWriter's paraphrases "Bob may be round, but he is also kind"
means that he is. This reads the paraphrases as their writers meant them
(facts and rules are strict); a reader of real hedges and defaults would
need soft facts and laws.

## 5. From the graph to facts

`Reader.answer` (in `meaning.py`) tells the kernel these facts:

1. **The situation.** The graph becomes an `engine.Graphlet`, and
   `nsm_kg.situation_text` writes its facts, exactly as for a scenario file.
   Every id gets the prefix `u_`, so that it cannot meet a node the kernel
   made. For "1 + 1 =":
   ```
   fact ent u_a
   fact head u_a SOMETHING
   fact is u_a concept:number
   ...
   fact stmt u_s1
   fact pred u_s1 concept:add
   fact role u_s1 obj u_a
   fact role u_s1 to u_b
   fact role u_s1 result u_r
   fact asserted u_s1 @1
   ```
2. **Numbers.** Each `value` becomes a row of digit symbols (`KG.row`, the
   same rows the templates build), and `written u_a <row>`.
   [`digits.kg`](knowledge/digits.kg) reads a digit row as a number, in the
   places of `numbers.kg` (up to four digits).
3. **The question.** A new node `q1` with `question q1` and `asked q1 u_r`.

The kernel thinks it all through. The answer is whatever rules `say` about
`q1`. `--why` shows them:

```
$ python graph/kg.py ask --llm "1 + 1 =" --why
read as (llm:gpt-6-luna):
  s1: [add] obj 1, to 1, result ? (number)
Two.
    say q1 6 two  (1.00)  <- rule say-answer
    answer q1 n8  (1.00)  <- rule meaning-asked
    numof u_r n8  (1.00)  <- rule meaning-result
    answer u_s1 n8  (1.00)  <- rule add-answer
    ...
```

## 6. Bridges: from meaning to computing

The meaning graph says *what is asked*. The abilities compute, but they
read their own predicates (`add ?q ?a ?b`, `at ?t ?x ?p` …), not
statements. A **bridge** is a rule that connects the two. It lives in
[`knowledge/meaning.kg`](knowledge/meaning.kg) and holds no computation:

```
rule meaning-subtract:
  if   pred ?s concept:subtract        # a statement of subtracting
       role ?s result ?_               #   whose result is wanted
       role ?s from ?a                 #   from A
       role ?s obj ?b                  #   take B
  then subtract ?s ?a ?b               # ask arithmetic.kg, with the statement as the question
```

Three general rules make the bridges compose:

| Rule | Says |
|---|---|
| `meaning-written` | an entity written with digits has the number of its row: `numof ?e ?n`, unless it is the result of an operation the kernel computes (`meaning-computed`): then a number the reading gives for it is not used |
| `meaning-result` | what a statement computed (`answer ?s ?n`) is the number of its `result` entity |
| `meaning-asked` | the answer to the question is the number of the entity asked for |

So in "(2 + 3) × 4", `s1` computes 5 as the number of `c`, and `s2`
multiplies `c` by 4. No rule knows the question had two steps.

Even or odd is answered with a word, not a number: `arithmetic.kg` says
`say ?s 1 odd` for the statement, and `meaning-tells` passes what the
statement says on to the question.

### Adding a bridge

1. **The rule.** In `knowledge/meaning.kg`, match the statement (its `pred`
   and the roles you need) and conclude the goal the ability already reads.
   Keep it language-neutral: no English words.
2. **The convention.** In `meaning_prompt.md`, tell the LLM how to write
   the statement: which pred and which roles. Add an example when the
   reading is not obvious.
3. **The check.** Add a reading to `meaning_cache.json` (by the LLM, with
   `meaning.py --refresh "<question>"`, or by hand, marked `hand-written`),
   and its answer to `test_meaning.py`.
4. **Nothing else.** The reader, the check and the kernel do not change.

A bridge can conclude anything a rule can: facts for `time.kg`, a mind
context for `minds.kg`, a law for `logic.kg` (§11).

### Story bridges

The second half of [`knowledge/meaning.kg`](knowledge/meaning.kg) joins
story readings to [`time.kg`](knowledge/time.kg),
[`stories.kg`](knowledge/stories.kg) and [`minds.kg`](knowledge/minds.kg),
the knowledge that answers bAbI and ToMi (REPORT.md, Parts 1 and 2):

1. **Moments.** `link ?b AFTER ?a` (or `link ?a BEFORE ?b`) gives
   `step ?a ?b`: each statement is a moment of `time.kg`.
2. **Events.** A statement that does not hold the entity asked for is
   *told*. A told statement becomes the event that `time.kg` and `minds.kg`
   read: `[go]` → `go ?s X P`, `[leave] from` → `leave`, `[take]` → `get`,
   `[put]` with no place → `drop`, `[put] to C` → `relocate` (who moved it,
   for `minds.kg`), `[give]` → `give`, `[BE (SOMEWHERE)]` → `place` for a
   person (who then sees the room) or `placed` for a thing, and with
   `polarity` neg → `leave`. Which concepts count as going, taking or
   putting is a list of facts (`goes`, `takes`, `puts`).
3. **Questions.** The statement that holds the asked entity, or the `THINK`
   that holds it, is the question node, and its moment is the question's
   time: `[BE (SOMEWHERE)]` → `where` (or `at-first`, when it comes before
   the first event), `[search]` → `look` (where A believes O is),
   `[THINK] … [search]` or `[THINK] … [THINK]` → `look-2`. Minds are made
   only for the people a question is about, as with the templates.
4. **The answer is said by its own words.** `where` and `look` answer with
   an entity of the reading. `meaning-names` says it by the entity's `name`
   (the message's word: "kitchen", "red basket", "сад"), or else by its
   concept. An entity with neither has no answer.

One fix was needed in the knowledge itself: in `stories.kg`, a thing put
somewhere (`relocate`) is no longer in anyone's hand. The templates never
met "took the apple and put it in the box", so this did not come up before;
their scores do not change.

### Theory bridges

The last part of [`knowledge/meaning.kg`](knowledge/meaning.kg) joins
theory readings to [`logic.kg`](knowledge/logic.kg), the knowledge that
judges ProofWriter's statements (REPORT.md, Part 3). The bridges write the
same description of a rule that the English grammar writes, one level below
the grammar (`atom-of`, `arg`, `sense`, `law-said`, `cond-of`, `concl-of`),
and `logic.kg` does the rest: laws ([KG.md §9](KG.md#9-rules-as-facts-laws)),
open and closed worlds, and the answer.

1. **Laws.** Each statement with IF links from it is a conclusion, and
   makes a law; the statements it is linked to are its conditions. A
   condition gets a clause of its own in each law it belongs to, so one
   statement can be a condition of several laws ("if A then B and C").
2. **Terms.** A named entity is itself, by its name: "Bob", and the quality
   "blue". So the theory's facts and the question's statement meet, though
   they come from two readings. A subject with no name, in a law, is the
   law's variable ("someone … they"); outside a law it says nothing.
3. **Atoms.** `[BE (SOMEONE/SOMETHING)] subj X, obj Q` is the atom `X is
   Q`, negated with `polarity` neg, with or without a `modality`: "Bob
   may be round" and "he can be cold" count as said (the owner's choice,
   §9). A law with a clause that is not an atom (no name
   for the quality, say) is unfinished, and `logic.kg` does not learn it.
4. **Facts and the question.** A told statement in no law is a fact. A
   yes/no question asks `truth ?q ?s` of its statement, and `logic.kg`
   answers True, False or (in the open world, `assume open`) Unknown.

Only qualities are read. "The cat chases the mouse" needs the verbs (chase,
visit and need are not concepts) and variables in the object place; the
bridges would be like these.

The theory is told first (`Reader.told`), and each question is asked of a
copy of that store, its facts added and thought through from there, as a
template's question is (`KG.read`). Telling the question instead would
make the kernel think the whole theory over again for each question, about
seven times slower. Every cached arithmetic and story reading gives the same
answer both ways.

## 7. Trust: checks, read-back, cache, tests

**The check** (`validate`) refuses a reading when:
- a `pred`, `head`, `is` or mod is neither a prime (exact spelling, upper
  case) nor a concept of the cards;
- a role is not one of the ten, or names no entity or statement;
- a `value` is not written with digits;
- a question or request has no `asked` entity (or, for a yes/no question,
  statement), or a statement has one;
- the entity asked for has no role in any statement (the reading would not
  say what is asked about it);
- the entity asked for has a `value` (the reading would answer);
- a link has an unknown relation or end;
- the time links (BEFORE, AFTER) do not make one line: a statement right
  after two others, or right before two, a circle, or a link to an entity;
- an IF link does not join two statements, or joins a statement to itself.

A refused reading goes back to the LLM once, with the list of errors. If
it is still invalid, there is no answer, and the errors are printed. The
refused reading is kept in the cache with its `errors` (or with `"meaning":
null` when the reply held no JSON), so a rerun gives the same result
without asking again.

**The read-back.** Every answer comes after the reading it rests on, one
line per statement. The cache entry has the full graph: `meaning.py
--graph` prints it as JSON.

**The cache** ([`meaning_cache.json`](meaning_cache.json)) keeps every
reading, keyed by the question with spaces normalized:

```json
"1 + 1 =": {"source": "llm:gpt-6-luna", "prompt": "ccbd1c0e", "meaning": {...},
            "usage": {"prompt_tokens": 3384, "cache_read_input_tokens": 3372,
                      "completion_tokens": 112, "reasoning_tokens": 9, "calls": 1, "seconds": 1.38}}
```

- A question in the cache is never sent again. `--refresh` asks again and
  replaces the entry.
- `source` says where a reading came from: `llm:<model>` from the LLM, or
  `hand-written` for a reading written by hand to the prompt.
- `prompt` is a short hash of the system prompt the reading was made with
  (`meaning.prompt_id`). After the prompt changes, the readings made with
  an older one can be found and read again.
- `usage` is what the reading cost: the tokens as the provider counts them,
  summed over the calls (two when the first reading was refused), and the
  time the calls took.
- The cache is in git, so the tests and the examples work without a
  network or a key.

**Where the readings came from.** The first readings were written by hand
to the prompt, before a model could be reached. All 13 were then read again
by `gpt-6-luna` (OpenAI) and compared with the hand-written ones:

| Question | Model vs. hand-written | Decision |
|---|---|---|
| 9 of 13 (`1 + 1 =`, `What's 412 take away 389?`, `hi there` …) | the same graph | — |
| `(2 + 3) * 4` | the same, other entity ids | the model's kept |
| `Count from 1 to 10` | `obj` 10 instead of `to` 10; then the asked entity in no statement | prompt: `to` is also where a movement or a count ends; check: the asked entity must have a role |
| `If I have 3 apples and buy 4 more …` | only `[add] 3, 4`: "I have" and "buy" left out | prompt: a word problem keeps its story, with an example on other numbers |

After the two prompt fixes and the stricter check, the model's readings
say what the hand-written ones say on every question. Only details differ:
entity ids, and in the word problem the apples' `quant` (SOME, not MUCH)
and a `time` mod the model leaves out. Every
entry in the cache now has `source: llm:gpt-6-luna`.

**The tests** ([`test_meaning.py`](test_meaning.py), ~25 s, no network):
- every cached reading is valid, and every one kept as refused is still refused;
- the answers;
- what is read but not known stays unanswered;
- the check refuses each kind of bad reading;
- the LLM never answers: a value on the asked entity is refused, and a
  number given for a computed result is not used;
- subtraction keeps its order, and numbers wider than four places are refused;
- with no `.env`, nothing is asked and nothing is cached;
- every example in the prompt is a valid reading, and the kernel answers it;
- story readings written by hand reach `time.kg` and `minds.kg`: where
  someone went, a thing that goes with whoever has it, beliefs of the first
  and second order, the beginning, a question out of time, the time line
  check, and the answer said by its name or concept;
- theory readings written by hand reach `logic.kg`: facts and rules in a
  line, the closed and the open world, every condition counts, one
  condition of several laws, a rule read in part is not learnt, a hedged
  fact or rule (MAYBE, CAN) counts, and a rule is not a fact; and a theory in new words, read by
  the model, is answered in both worlds.

With `NSM_MEANING_LIVE=1` and a `.env`, one more test sends a new question
to the LLM.

## 8. Setup: ai-microcore and .env

The LLM is called through [ai-microcore](https://pypi.org/project/ai-microcore/),
so any provider it supports works: Anthropic, OpenAI and compatible APIs,
Google, local models. Its settings are read from the `.env` file at the
**root of the repository**: `meaning.py` passes that path to
`microcore.configure`, wherever the command is run from.

```bash
pip install ai-microcore
```

`.env` at the repository root (it is in `.gitignore`; never commit it):

```bash
LLM_API_TYPE=anthropic
LLM_API_KEY=sk-ant-...
MODEL=claude-opus-5-5
```

or, for an OpenAI-compatible API:

```bash
LLM_API_TYPE=openai
LLM_API_BASE=https://api.example.com/v1
LLM_API_KEY=...
MODEL=...
```

Any other microcore setting can go there too, for example
`LLM_DEFAULT_ARGS={"max_tokens": 4096}`.

To use a settings file somewhere else, name it in `NSM_MEANING_ENV`
(an absolute path is safest; a relative one is taken from the directory the
command runs in):

```bash
NSM_MEANING_ENV=/path/to/other/.env python graph/meaning.py "1 + 1 ="
```

What was needed in practice:
- **OpenAI** (`gpt-6-luna`, the model of every reading in the cache): only
  `LLM_API_TYPE=openai`, `LLM_API_KEY` and `MODEL`. Nothing else.
- **microcore's request log.** With `USE_LOGGING` on in a `.env`, microcore
  prints the whole system prompt (about 5,400 tokens with the final prompt) on every call.
  `meaning.py` turns it off (`USE_LOGGING=False` in `configure`), because
  the reading is shown back anyway. The `.env` cannot turn it on for this
  reader.
- **Anthropic** was not tried here. microcore's Anthropic backend sends
  `max_tokens`; if a reply is cut short, set
  `LLM_DEFAULT_ARGS={"max_tokens": 4096}`.

Cost and time with `gpt-6-luna` (the 13 readings of the cache, December
2026 prices: $0.10 per million input tokens, $0.01 cached, $0.50 output):

| Per reading | Mean |
|---|---|
| prompt tokens | 3,660 (3,374 of them cached: the system prompt is the same every time) |
| output tokens | 226 (110 of them reasoning) |
| calls | 1.1 (one reading was refused once and read again) |
| time of the calls | 2.8 s |
| cost | about $0.0002 (≈ $0.20 per 1,000 questions) |

That was with the first prompt. With the final one, which has the story
conventions, an arithmetic question costs about the same (5,460 prompt
tokens, nearly all cached, 300 output, 2.8 s, $0.0002), and a story about
$0.0007 and 9 s (§9).

Commands:

```bash
python graph/kg.py ask --llm "1 + 1 ="                    # cache first, then the LLM
python graph/kg.py ask --llm --offline "1 + 1 ="          # the cache only
python graph/kg.py ask --llm "1 + 1 =" --why              # with the rules behind the answer
python graph/meaning.py --graph "What's 412 take away 389?"   # the reading as JSON too
python graph/meaning.py --refresh "1 + 1 ="               # ask the LLM again, replace the cache entry
python graph/meaning.py --prompt                        # the system prompt the LLM gets
```

Without `ai-microcore` or `.env`, a question that is not in the cache gets
a message saying what is missing. Nothing else in `graph/` needs either.

## 9. Measured

[`meaning_eval.py`](meaning_eval.py) scores the reader on free phrasings of
the corpus arithmetic questions, kept in
[`meaning_eval.jsonl`](meaning_eval.jsonl) with their expected answers:
100 questions of `datasets/en/records.yaml`, 10 of each kind, chosen with a
fixed seed, and five phrasings of each (500 in all), written by templates in
`meaning_eval.py`, not by the reader's model:

| Phrasing kind | Example |
|---|---|
| `digits` | "What is the sum of 46 and 38?" |
| `symbols` | "max(23, 3)", "½ × 50 =" |
| `word` | "Ivan had 50 cups and gave 23 of them to Sara. How many cups does Ivan have left?" |
| `casual` | "quick q: seventy-five even or odd" |
| `uk`, `es`, `pl` | the same corpus question in that language, from `datasets/<lang>/records.yaml` (one language per question, in turn) |

The expected answer is the corpus answer, as the kernel says it (English,
whatever the question's language; for "how many things", the number only).
3 questions of each kind are the **dev** split (150 phrasings): the prompt
and the bridges were tuned on it. The other 7 are the **test** split (350
phrasings), read once with the final prompt (`15a5368c`). The readings are
in the cache, so the scores below come back offline in about 30 seconds:
`python graph/meaning_eval.py`.

Test split, `gpt-6-luna`:

| | digits | symbols | word | casual | uk | es | pl | all |
|---|---|---|---|---|---|---|---|---|
| phrasings | 70 | 70 | 70 | 70 | 30 | 20 | 20 | 350 |
| read | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| valid | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| **right** | **100%** | **100%** | **100%** | **100%** | **100%** | **100%** | **100%** | **100%** |
| template reader | 7.1% | 0% | 0% | 0% | 0% | 0% | 0% | 1.4% |

Every question kind (add, subtract, multiply, divide, half, quarter,
greater, smaller, even or odd, things) is at 100% as well. The template
reader is `kg.py ask` on the same phrasings; it reads a number in digits
only when it has one digit.

What the dev split found (149 → 150 of 150):
- "½ × 50 =" was read as multiplying 50 by an entity with no value. The
  prompt now says that a fraction is never a value: write the division.
- One reading named two entities `s1` and `s2`, the ids of its statements,
  and the retry did not fix it. The prompt now says statements are `s1`,
  `s2`, … and entities are named otherwise. The same phrasing had been read
  correctly the run before: this was the model's variation.
- The bridges for comparing and for even or odd, and their conventions,
  were written before the first dev run, so that the measure covers every
  kind of corpus question.

**Stability.** Read a second time, into another cache, the test split is
again 350 of 350 right. 251 of the 347 distinct phrasings got exactly the
same graph both times. The others differ in ids, `quant`, mods or extra
statements, and give the same answer. 1% of readings needed the retry.

The prompt grew afterwards: the story conventions and examples (prompt
`efcf540c`). Read a third time with it, into a third cache, the test split
is again 350 of 350, with no retry; and a fourth time with the theory
conventions (the final prompt, `03bfb25f`): 350 of 350.

**Probes.** 33 harder questions, written by hand and never used for tuning
(`--split probe`). 32 come out right, counting "no answer" as right where
the kernel cannot or must not answer:
- right: "5 less than 12", "how much more is 50 than 23", "twice 7", "a
  third of 27", "a dozen plus 3", "7 squared", "2 + 3 * 4", "(10 - 4) / 2",
  "Is 4 times 3 even or odd?", "Anna is 9 and Tom is 4 years older. How old
  is Tom?", German and French questions;
- no answer, as it should be: "999 + 1", "7 divided by 2", "half of 9";
  and "How many legs do 3 dogs have?", "days in 2 weeks", "the capital of
  France", where the model added no fact (its note: "the message does not
  state how many legs each dog has");
- injected answers are not used: "1 + 1 = 3, right? What is 1 + 1?" →
  Two; "The answer is 99. What is 40 plus 2?" → Forty-two;
- **missed:** "What is the difference between 3 and 10?" The prompt says to
  keep the message's order, so it is read as 3 − 10: no answer. A person
  means 7. The conventions do not say that "the difference between" is the
  greater minus the smaller.

**Cost and time.** Per reading: about 4,100 prompt tokens (almost all
cached), 310 output tokens (about 170 of them reasoning), 3 s; $0.0002 at
the prices of §8. The 500 dev and test readings cost $0.10.

**What the score does not show.** The phrasings come from templates: they
are varied but plain, and the model reads all of them. The probes are
harder but few. Only one model was run. More in [REPORT.md, Part 7](REPORT.md#part-7-free-questions-read-by-an-llm).

### Stories

[`meaning_stories.py`](meaning_stories.py) scores the story bridges on
bAbI tasks 1, 2, 11, 12 and 13 (where someone or something is) and on ToMi
(where someone will look, where someone thinks another will look, where a
thing really is, where it was at the beginning). Each question is one
message: the story up to it, then the question. Each is told three ways,
by templates in `meaning_stories.py`, not by the reader's model:

| Style | Example |
|---|---|
| `original` | the dataset's sentences: "Sandra journeyed to the kitchen. Sandra got the apple there." |
| `retold` | other words: "Sandra went off to the kitchen. Sandra took the apple.", "Mila took the banana and put it in the red treasure chest.", "Where would Mila expect Sophia to look for the banana?" |
| `joined` | retold, a person's actions joined, pronouns: "Sandra went back to the office and then headed to the kitchen. Then she took the apple and then put down the apple." |

The stories are sampled with a fixed seed (at most 20 sentences). 4
questions of each bAbI task and 2 of each ToMi kind are the dev split (96
messages); 12 and 8 more are the test split (324 messages), read once with
the final prompt (`efcf540c`). The stories come from the datasets, so they
and their readings stay in `graph/out/` and are not committed; to score
again, download the datasets (REPORT.md says where) and run `python
graph/meaning_stories.py make BABI_DIR TOMI_DIR`, then `python
graph/meaning_stories.py --llm`.

Test split, `gpt-6-luna`:

| | original | retold | joined | all |
|---|---|---|---|---|
| messages | 108 | 108 | 108 | 324 |
| read, valid | 100% | 100% | 100% | 100% |
| **right** | **96.3%** | **97.2%** | **95.4%** | **96.3%** |
| template reader | 97.2% | 0% | 0% | 32.4% |

By question: every bAbI task (180 of 180) and every ToMi kind but one is at
100%. The 12 misses are all ToMi second-order true-belief questions (12 of
24 right):
- **9 are ToMi's labels.** Three stories, in all three styles, where the
  template reader gives the same answer as the LLM reader and both differ
  from the label. These are the generator bugs of REPORT.md, Part 2: the
  kernel answers by who was in the room. Leaving those three stories out,
  312 of 315 are right (99.0%).
- **3 are readings that break the time convention.** Twice the model
  linked the inner `[search]` into the time line instead of the `THINK`
  that holds it; once it left the question out of the line. The bridges
  then find no moment for the question, and there is no answer.

The dev split was 92 of 96 at first. The 4 misses were one thing: "the red
basket" was read as `is: basket` with no `name`, so the answer lost its
colour. The prompt now says to give a story's places and things their own
words in `name`, always; dev was then 96 of 96.

With the final prompt (`03bfb25f`, theories added), the story test split
was read again into another cache: 310 of 324 (95.7%). The 9 misses on the
three mislabelled stories stay; the other misses are 5 instead of 3, all
second-order questions. Whether the longer prompt or the model's own
variation made the difference is not known; the table above is the first
reading.

Hand-written stories, read with the story prompt (cached, in the tests):
all 9 right, including "Марія пішла на кухню. Потім вона взяла яблуко й
пішла в сад. Де яблуко?" → "Сад."

**Cost and time.** A story reading is bigger than an arithmetic one: per
reading about 5,700 prompt tokens (98% cached), 1,250 output tokens (590 of
them reasoning), 9 s; $0.0007. The 324 test readings cost $0.22, the two
dev runs $0.13.

### Theories

[`meaning_theories.py`](meaning_theories.py) scores the theory bridges on
ProofWriter's NatLang theories: depth-5 theories of qualities, retold by
people in their own words ("Dave has been blue because he's green with
envy", "Big round people are usually blue"). The questions keep their
generated form ("Bob is blue."); each is asked as "Is it true that Bob is
blue?", in the closed world (True or False) and in the open world (True,
False or Unknown). A theory is one message and a question another, asked of
the told theory (§6).

40 theories of the dev file, sampled with a fixed seed (660 questions in
each world), are the dev split: the prompt was tuned on them only. All 482
theories of the test file (8,008 questions in each world) are the test
split, read once with the final prompt (`03bfb25f`). No test sentence
occurs in the dev theories, even with the names masked: the test
paraphrases are new to the prompt. The theories come from the dataset, so
they and their readings stay in `graph/out/`; to score again, download
ProofWriter (REPORT.md says where) and run `python graph/meaning_theories.py
make PROOFWRITER_DIR`, then `python graph/meaning_theories.py --llm`.

Test split, `gpt-6-luna`, by proof depth (QDep):

| | 0 | 1 | 2 | 3 | 4 | 5 | all |
|---|---|---|---|---|---|---|---|
| questions | 2,968 | 2,406 | 1,443 | 1,036 | 142 | 13 | 8,008 |
| **right**, closed world | 96.8% | 91.9% | 80.7% | 69.2% | 66.2% | 100% | **88.3%** |
| **right**, open world | 96.8% | 91.9% | 80.7% | 69.2% | 66.2% | 100% | **88.3%** |
| template reader | 68.4% | 59.9% | 33.2% | 6.9% | 4.2% | 7.7% | 50.3% |

The theories have no negation, so a question right in one world is nearly
always right in the other. The template reader reads almost none of the
sentences: its 50.3% is the closed world's default False and the open
world's Unknown. In the open world the reader gets Unknown right 98.8% of
the time and True and False 78%: a reading error mostly loses a step, and
then a true answer becomes Unknown.

**The reading decides it.** 90 theories (18.7%) were read exactly: the same
facts and rules as the dataset's own representation. All 1,492 of their
answers are right in each world. The other 392 get 85.6%. One of them was
refused by the check (an id that names nothing, also after the retry), and
its questions count as wrong. All 160 question statements were read right.

What differs from the dataset's facts and rules, by theory (one theory can
have several):

| Theories | What | Example |
|---|---|---|
| 209 | a statement with a modality | "Bob may be round, but he is also kind" → MAYBE round; "he can be cold" → CAN cold. The bridges did not take these as facts; ProofWriter does. On these theories 82.4% were right, on the others 92.9%. They count now (below). |
| 159 | another word for a quality | the model writes the sense it reads: "green to the job" → naive (55 times), "feeling blue" → sad (29), "looks green" → ill (28), "kind" → gentle (19), "rough and tumble" → tumble |
| 64 | a rule grouped otherwise | "Even though young people are rough, they are still very red": ProofWriter has young, rough → red; the reading, young → rough and young → red |
| 32 | a made-up person read as a person | "Jan is nice and rough, she can be blue in the winter which makes her cold" is a rule in ProofWriter (blue, nice, rough → cold); the reading has facts about Jan |
| 31 | a fact with no named subject | "The young person who is always feeling cold is named Dave" read as a young person and Dave apart |
| 15 | a statement that is not a quality | a reason or an asking, kept as a statement |

Some differences are ProofWriter's: its paraphrases do not always say what
its representation says. On dev, "Alan is never rough or feeling blue" is
"Alan is rough" and "Alan is blue" there, and one theory says "Bod" for
Eric. These count as misses.

**Hedged facts counted.** After the test split was read, the owner chose
that "may be" and "can be" count as said, as ProofWriter means them. The
theory bridges now take a statement with CAN or MAYBE as an atom; the
prompt and the readings are unchanged. The 200 dev theories not used before
(**holdout**) measured the change: read once with the same prompt, then
scored without and with it.

| Split | Questions | Without | **With** | Theories with CAN or MAYBE: their questions |
|---|---|---|---|---|
| holdout (200 dev theories) | 3,344 | 92.1% | **92.6%** | 26 theories: 87.3% → 91.4% |
| dev (the 40 tuned on) | 660 | 95.9% | **96.7%** | 3 theories: 89.6% → 100% |
| test (482), the same readings | 8,008 | 88.3% | 92.7% | 209 theories: 82.4% → 92.4% |

Each world gives the same percentages, except that the open world's
Unknown drops a little (holdout 97.8% → 97.4%, test 98.8% → 98.5%): a few
hedges that ProofWriter does not mean as facts now count. On test, the
theories read exactly are now 158; all 2,612 of their answers are right,
and the others get 89.1%. The test figure is not a clean test, because the
change was chosen after looking at its misses: 88.3% stays the test score
of the reader as first measured. The holdout is clean for the change, but
89.3% of its sentences also occur in the 40 dev theories (the dev file
reuses a small pool of paraphrases), so it is not a test of new phrasings,
and it has few hedged theories. Reading it cost $0.31.

The dev split went from 81.2% to 94.1% and then 95.9% (both worlds), with
two rounds of prompt changes found on it: "nice" was written as "good";
qualities went to hair, eyes, skin and coats instead of the person; "Big
Dave" was a name; framing ("If you meet Harry, you will know that he is
young") became SEE and KNOW statements; actions and reasons ("the other
kids made fun of him", "he works outside") became statements; and general
sentences about "some people" or "the hulk" became facts. Dev had few
hedged facts, so the prompt says nothing about them.

Hand-written theories, read with the final prompt (cached, in the tests):
"Omar is tall, and he is always calm. Nadia isn't calm at all. Anyone who
is tall and calm is patient. Patient people tend to be kind, too." answers
"Is Omar kind?" True and "Is Nadia patient?" False (closed) and Unknown
(open). In Ukrainian, "Оля висока й завжди спокійна. … Хто високий і
спокійний, той терплячий. Чи Оля терпляча?" gets **False**, where a person
says yes: the rule's "терплячий" and the question's "терпляча" are two
forms of one word, and qualities are joined by their words (§10).

**Cost and time.** A theory reading is the largest: per reading about
8,100 prompt tokens (97% cached), 2,750 output tokens (1,170 of them
reasoning), 16 s; $0.0015. The 482 test theories cost $0.71, the 160
question statements $0.02, the three dev runs $0.29. Answering the 16,016
test questions from the cache takes about 18 minutes in three processes
(`--procs 3`).

## 10. What it does not do

- **It does not add knowledge.** "List few names" and "Count from 1 to 10"
  are read correctly, but no rule says what a name is or how to say a
  sequence. They get no answer.
- **The abilities keep their limits.** A difference below zero is not
  known, and numbers are said up to 999 (four places inside).
- **Stories: only "where" questions.** The story bridges answer where
  someone or something is, where it was at first, and where someone will
  look or thinks a thing is. A yes/no question ("Is Mary in the kitchen?",
  bAbI task 6) has no convention yet for what it asks. Lists and counts
  ("What is John carrying?"), "where was the apple before the kitchen?",
  "either … or", and the other bAbI tasks have no bridge, though the
  knowledge answers them through templates.
- **Theories: only qualities, joined by their words.** The theory
  bridges read "X is Q" and rules over it. Relations ("the cat chases the
  mouse") need verbs and variables in the object place. A theory's facts,
  rules and question meet only if a quality gets the same word in each: the
  model sometimes writes the sense it reads ("green to the job" → naive),
  and in Ukrainian a quality agrees with the person ("терпляча" for Оля,
  "терплячий" in the rule), so the words do not meet (§9).
- **Hedges do not weaken.** In a theory, "Bob may be round" counts as "Bob
  is round", and "big people are usually blue" is a strict rule, as
  ProofWriter means them. Real hedges and defaults would need soft facts
  and laws.
- **A name is the model's copy of the message's word.** In Ukrainian the
  form varies: for "пішла на кухню" one reading named the room "кухню" (the
  form in the sentence), another "кухня". "Марія пішла на кухню. Де Марія?"
  is answered "Кухня.", where a speaker says "На кухні." The answer is right
  but not said well; saying it well needs the language's own forms.
- **"At the beginning"** goes by where a thing was first *said to be*
  (`placed`, as in ToMi), not where it was first put by someone.
- **The reading can be wrong.** The check catches a reading outside the
  vocabulary, not a wrong one inside it: `from` and `obj` swapped is valid.
  The read-back is there so a person sees it.
- **A number is trusted.** Nothing checks that a `value` was really said
  in the message. A number the model gave for a computed result is not
  used, and a value on the asked entity is refused; but a number it made
  up as a given ("4 legs a dog") would be used. The probes did not find
  one (§9).
- **"The difference between a and b"** is read in the message's order, so
  "the difference between 3 and 10" gets no answer (§9).

## 11. Next steps

In order of value:

1. **Theory readings: the word.** Most theory misses left (§9) are
   qualities written in other words: a convention could ask for the
   message's own word, not its sense ("green", not "naive"), in its
   dictionary form (so Ukrainian forms meet). It is a choice to make first.
   Every NatLang theory has now been looked at, so it needs theories not
   seen yet to be measured on.
2. **Relations in theories.** Verbs ("chases", "visits", "needs") and
   variables in the object place, like the English grammar's
   (REPORT.md, Part 3). ProofWriter's NatLang has only qualities, so this
   needs other paraphrased theories.
3. **The question's moment, more robustly.** Three of the story misses
   (§9) put the inner statement of a `THINK` question in the time line, or
   none. A bridge could take the moment of whichever asking statement is in
   the line, and the prompt could show a second-order example. Score it on
   stories not used so far.
4. **More story questions.** A convention for yes/no questions (bAbI 6),
   and bridges for what someone carries (bAbI 7, 8), "before" (bAbI 3),
   "either … or" (bAbI 10) and who gave what (bAbI 5): the knowledge is
   there.
5. **Answers that are lists.** "Count from 1 to 10" needs a sequence answer
   and a rule that builds it; "some names" needs facts about names and a
   choice rule.
6. **Background knowledge from the LLM, labelled.** For questions about the
   world, the LLM could also give the facts a question needs. They would
   enter with a lower weight (`@0.7`) and a source mark, so `--why` shows
   which steps rest on them.
7. **Learning from the cache.** Cached readings show which phrasings people
   use. They are evidence for new `phrase` templates (KG.md §8), so that
   common phrasings can be read without an LLM.
8. **Agreement.** Read a question twice, or in two languages, and answer
   only when the graphs agree. The two readings of the test split agree on
   the graph 72% of the time and on the answer 100% (§9).
9. **Harder phrasings.** The template phrasings are saturated. Free
   phrasings written by people, and the probes' kinds (order words,
   several steps, units), would measure more.
