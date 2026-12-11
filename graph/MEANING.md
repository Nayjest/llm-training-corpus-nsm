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
| `asked` | for a question or request: the entity that is the answer. It has a kind (`head`, `is`) but never a value. |
| `entities[].head` | a prime (SOMEONE, SOMETHING, WHERE, WORDS, I, YOU …) or a concept |
| `entities[].is` | the concept it is an instance of: `number`, `name`, `room` … |
| `entities[].value` | a number from the question, always in digits ("four hundred and twelve" → `"412"`) |
| `entities[].name`, `mods`, `quant` | a proper name; describing primes (GOOD, BIG, OTHER …); ONE, TWO, SOME, ALL, MUCH, LITTLE |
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

## 7. Trust: checks, read-back, cache, tests

**The check** (`validate`) refuses a reading when:
- a `pred`, `head`, `is` or mod is neither a prime (exact spelling, upper
  case) nor a concept of the cards;
- a role is not one of the ten, or names no entity or statement;
- a `value` is not written with digits;
- a question or request has no `asked` entity, or a statement has one;
- the entity asked for has no role in any statement (the reading would not
  say what is asked about it);
- the entity asked for has a `value` (the reading would answer);
- a link has an unknown relation or end.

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

**The tests** ([`test_meaning.py`](test_meaning.py), ~4 s, no network):
- every cached reading is valid, and every one kept as refused is still refused;
- the answers;
- what is read but not known stays unanswered;
- the check refuses each kind of bad reading;
- the LLM never answers: a value on the asked entity is refused, and a
  number given for a computed result is not used;
- subtraction keeps its order, and numbers wider than four places are refused;
- with no `.env`, nothing is asked and nothing is cached.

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
  prints the whole system prompt (about 3,400 tokens) on every call.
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
harder but few. Only one model was run. More in [REPORT.md, Part 5](REPORT.md#part-5-free-questions-read-by-an-llm).

## 10. What it does not do

- **It does not add knowledge.** "List few names" and "Count from 1 to 10"
  are read correctly, but no rule says what a name is or how to say a
  sequence. They get no answer.
- **The abilities keep their limits.** A difference below zero is not
  known, and numbers are said up to 999 (four places inside).
- **Only arithmetic has bridges.** A story question is read into a graph
  ([`meaning_prompt.md`](meaning_prompt.md) has an example), but no bridge
  turns `[go]` into the moves of `time.kg` yet, so it gets no answer.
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

1. **Story bridges.** `[go] subj=X to=P` → `move`; `BE (SOMEWHERE)` with
   `asked` on the place → `where`; `THINK` / `KNOW` → the mind contexts of
   `minds.kg`. Score on paraphrased bAbI and ToMi stories.
2. **Theory bridges.** `IF` links between statements → laws
   ([KG.md §9](KG.md#9-rules-as-facts-laws)). The 2,486 ProofWriter NatLang
   paraphrases that the patterns do not read are a ready test set
   ([REPORT](REPORT.md)).
3. **Answers that are lists.** "Count from 1 to 10" needs a sequence answer
   and a rule that builds it; "some names" needs facts about names and a
   choice rule.
4. **Background knowledge from the LLM, labelled.** For questions about the
   world, the LLM could also give the facts a question needs. They would
   enter with a lower weight (`@0.7`) and a source mark, so `--why` shows
   which steps rest on them.
5. **Learning from the cache.** Cached readings show which phrasings people
   use. They are evidence for new `phrase` templates (KG.md §8), so that
   common phrasings can be read without an LLM.
6. **Agreement.** Read a question twice, or in two languages, and answer
   only when the graphs agree. The two readings of the test split agree on
   the graph 72% of the time and on the answer 100% (§9).
7. **Harder phrasings.** The template phrasings are saturated. Free
   phrasings written by people, and the probes' kinds (order words,
   several steps, units), would measure more.
