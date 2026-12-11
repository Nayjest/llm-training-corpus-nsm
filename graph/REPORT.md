# Report: reasoning about stories, time and change, without an LLM

## In one paragraph

`kg.py` is a small reasoning kernel. It knows nothing about any particular
task. Everything it can do comes from knowledge files (`.kg`): facts, rules
and sentence patterns. This step taught it to follow a story as it is told
(who went where, who has what, what changed), to drop a conclusion when a
later fact contradicts it, and to answer questions about all of this. The
result was checked on bAbI, a public set of 20 reasoning tasks
(20,000 test questions): **99.99% correct**, in about 20 seconds on one
CPU core, with no training and no neural network.

## The idea

A language model reasons by predicting text. This kernel reasons by
applying rules to facts until nothing new follows. A rule looks like this:

```
rule stay:                      # what nothing changed stays as it was
  if   step ?t0 ?t              # ?t is the moment after ?t0
       at ?t0 ?x ?p             # ?x was at ?p
       not moved ?t ?x          # and nothing moved ?x at ?t
  then at ?t ?x ?p              # so ?x is still at ?p
```

The kernel is generic. The rules above are data, so a new ability is a new
file, not a change to the program. Every answer can be explained: the kernel
keeps which rule produced each fact and from which facts.

## The features

### 1. A story is a line of moments

**Approach.** Each sentence of a story becomes a new point in time, linked
to the one before it (`step t1 t2`). A sentence pattern (in
`english_stories.kg`) turns the sentence into a fact at that moment:

```
read "{x:id} {v:id} [back |]to the {p:id}." => move $t x v p ; subj $t x
```

"Mary went back to the kitchen." becomes `move t7 mary went kitchen`. The
pattern language is small:
- `{x:id}` is one word.
- `{x:name}` is several words read as one thing ("box of chocolates").
- `[a|b|]` is one of a few words, or none.

**Effect.** The story's English is kept apart from its meaning. Verbs that
mean the same thing ("went", "journeyed", "travelled") are a table of facts,
not separate rules. Supporting another language means writing another
pattern file.

### 2. Change over time: what is true after each moment

**Approach.** `time.kg` is an *event calculus* written as rules. Events
(went, took, dropped, gave) happen at moments, and the rules say what is
true after each moment:

- where each person and thing is;
- what each person is carrying;
- where someone *may* be ("either in the school or the park");
- where someone is known *not* to be.

The key rule is inertia: a fact carries on to the next moment unless an
event of that moment ends it. A carried thing is wherever its carrier is,
and a dropped thing stays where it was dropped.

**Effect.** Questions about the present ("Where is the football?") and the
past ("Where was the football before the office?") are answered from the
same facts. This was checked against an independent Python simulation of
20 random stories, 60 sentences each: all of over 1000 answers agreed.

### 3. Changing its mind (belief revision)

**Approach.** Some conclusions rest on something *not* being known:
- "Birds fly" holds unless we know the bird is an exception.
- "Mary is still in the kitchen" holds unless we know she moved.

The kernel now remembers every such "not known" it relied on. If that fact
arrives later, it re-thinks the whole story and reports what it no longer
believes, and why it had believed it. A told fact can also be taken back
(`withdraw`), with the same effect.

```
Tweety is a bird.      Can Tweety fly?  yes
Tweety is a penguin.   → no longer held: "Tweety can fly" (rule: default)
Can Tweety fly?        no
```

**Effect.** Defaults with exceptions ("usually true, unless …") can be
written as plain rules (`knowledge_more/defaults.kg`). The kernel stays
correct when information arrives late or out of order, and every retraction
comes with its reason.

### 4. Pronouns and "they"

**Approach.** A name refers to itself. A pronoun ("he", "she", "they")
refers to whoever the previous sentence was about. This is two rules in
`stories.kg`.

**Effect.** "Mary and Daniel went to the kitchen. Then they went to the
office." moves both people. These are bAbI tasks 11 and 13, at 100%.

### 5. "The latest one" and "in order"

**Approach.** Many questions have several candidate answers across the
story, and the right one is the most recent: who last gave the milk, where
the football last came from. A small set of rules marks every moment
before a candidate as "shadowed". The unshadowed candidate is the latest.
The same trick puts carried things in order ("apple,football") and counts
them ("two").

**Effect.** Counting, lists and "most recent" are written once and reused
by several kinds of question. The kernel has no built-in counting or
sorting.

### 6. Space and size as orders

**Approach.** `space.kg` treats positions and sizes as orders along an
axis:
- "left of" and "right of" are along x;
- "above" and "below" are along y;
- "bigger" and "fits inside" are along size.

Every relation has a converse ("north of" / "south of"). Orders chain:
A > B and B > C give A > C. A path between rooms is a chain of compass
steps.

**Effect.** One file answers "Is the triangle to the right of the square?",
"Does the box fit in the chest?" and "How do you go from the kitchen to the
garden?" (bAbI tasks 4, 17, 18 and 19, at 100%).

### 7. Times of day

**Approach.** Some stories are told out of order ("This afternoon Julie
went to the park. Yesterday Julie was at school."). The times of day are
an ordered list in the language file. A rule finds the last place before a
given visit by that order, not by the order of the sentences.

**Effect.** bAbI task 14 is at 100%.

## How it was verified

| Stage | What was done | Test score |
|---|---|---|
| Before seeing any bAbI data | knowledge written from the task descriptions alone | 74.9% |
| Using the **train** files only | conventions read off the data; knowledge for the 5 missing task types | — |
| **Test** files, scored once at the end | | **99.99%** (19,998 / 20,000) |

Per task (test):

| Tasks | Score |
|---|---|
| 1–4, 6–20 | 100% each |
| 5 (who gave what to whom) | 99.8% |

The data came from two independent copies on GitHub, because the official
download is gone. The two copies are byte-identical. The data is not
stored in this repository.

Two things were learned from the train files and then held on the test
files:

- **Lists** are in the order each thing was *first* picked up.
- **Colour induction**: the answer is the colour of the member of the kind
  met *last*. Two guesses from failing examples were wrong. The rule was
  found by checking candidates against the supporting facts of all 1000 train
  questions.

The two misses (task 5) are questions where the dataset's answer is an
*earlier* giving between the same two people, although a later one exists.
In 11 similar questions the dataset answers with the latest. The data is
not consistent there, and no rule can match both.

## What this does and does not show

It shows that the kernel design works for this kind of reasoning. Time,
change, revision, coreference, counting, deduction, induction, space and
paths are all written as readable data, and they run fast and are
explainable.

It does not show general language understanding:
- bAbI's sentences come from a few fixed patterns, and other phrasings
  would not be read.
- Answers use a closed world: what is not known to hold gets "no".
- Paths cover one or two steps, which is all bAbI uses.
- bAbI has been solved by many systems. It is a check of the design, not a
  frontier result.

## Try it

```bash
python graph/babi.py graph/scenarios/babi_format          # hand-written stories, all 20 task types
python graph/babi.py path/to/tasks_1-20_v1-2/en            # the bAbI files
BABI=path/to/tasks_1-20_v1-2/en python graph/test_stories.py
```

Files: [`kg.py`](kg.py) (kernel), [`knowledge/time.kg`](knowledge/time.kg),
[`knowledge/stories.kg`](knowledge/stories.kg),
[`knowledge/space.kg`](knowledge/space.kg),
[`knowledge/english_stories.kg`](knowledge/english_stories.kg),
[`knowledge_more/defaults.kg`](knowledge_more/defaults.kg),
[`babi.py`](babi.py), [`test_stories.py`](test_stories.py).

## Next

Step 3: what other people believe. A person who left the room does not see
an object being moved, so they will look for it in the old place. This
will be checked on ToMi, a bAbI-style dataset of such stories.
