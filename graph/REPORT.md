# Report: reasoning about stories, change and other minds, without an LLM

## In one paragraph

`kg.py` is a small reasoning kernel. It knows nothing about any particular
task. Everything it can do comes from knowledge files (`.kg`): facts, rules
and sentence patterns. Two steps are covered here:
- **Part 1:** follow a story as it is told (who went where, who has what,
  what changed), drop a conclusion when a later fact contradicts it, and
  answer questions about it. On bAbI (20 reasoning tasks, 20,000 test
  questions) it is **99.99% correct**.
- **Part 2:** keep track of what each person believes, and what they
  believe others believe, from who was in the room to see what. On ToMi,
  every first-order belief, reality and memory question is answered
  correctly. The misses are second-order questions whose labels, as traced
  through ToMi's own generator, come from its bugs.

No training and no neural network are involved; both test sets run in under
a minute on one CPU core.

# Part 1: stories, time and change (bAbI)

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

# Part 2: what other people believe (ToMi)

ToMi stories are about false beliefs, like the classic Sally–Anne test:

```
Sally entered the kitchen.  Anne entered the kitchen.
The marble is in the basket.
Sally exited the kitchen.   Anne moved the marble to the box.
Where will Sally look for the marble?                        basket
Where does Anne think that Sally searches for the marble?    basket
```

## The features

### 1. A mind is a context

**Approach.** The kernel already had *contexts*: separate sets of facts
that the same rules run in. A person's mind is now one of them. It holds the
timeline and the events that person saw, and the event calculus of Part 1
runs inside it unchanged. "Where will Sally look?" is answered the way
"Where is the marble?" is, but inside Sally's mind.

**Effect.** No belief-specific reasoning had to be written. Inertia, objects
staying in containers and people moving all work inside a mind because they
are the same rules.

### 2. Seeing is being there

**Approach.** `minds.kg` says who sees what:
- An event in a room is seen by whoever is in that room just before or just
  after it.
- Coming into a room (or being said to be in one), one sees who is there,
  who is *not* there, and where the things in it are, and knows the others
  there see them too.
- A container is in the room where something was taken out of it or put
  into it, so a mind also learns which room each container is in.

**Effect.** First-order beliefs ("Where will Sally look?") are 100% correct
on every ToMi set. This includes people who come back and find things
moved, and people who were "already in the room".

### 3. Minds inside minds

**Approach.** The perception rules are not about one mind: they run in
every context. Inside Anne's mind, Sally is a person who was or was not in
the room, so the same rules build Sally's mind *as Anne pictures it*, from
what Anne saw Sally see. How deep minds may nest is a fact (`deeper 0 1 |
1 2`), not code.

**Effect.** Second-order beliefs ("Where does Anne think Sally searches?")
come from the same few rules. Every second-order *false-belief* question in
ToMi is answered correctly.

### 4. Thinking in rounds (a kernel change)

**Approach.** Copying what Sally saw into Sally's mind depends on where
Sally *was*, and that depends on inertia, which is a `not`. Ordinary
stratified negation sees that as a loop and refuses the rules. But the loop
is not real: information goes from the world into a mind, never back. The
kernel now treats a conclusion put *into another context* as a step
outward. It is held until the current round of reasoning ends, then
delivered all at once, and that context thinks it over in the next round. A
mind nested d deep is complete after d+1 rounds.

**Effect.** Each mind reasons with `not` safely: it only ever sees complete
input. This also fixed a subtle error found on the way: a mind had applied
inertia before the events it saw had arrived.

### 5. Minds only when needed

**Approach.** A mind is made only for a person someone needs to think of. A
question about what Sally believes makes the world think of Sally. A
question about what Anne believes Sally believes makes Anne's mind think of
Sally. This is a rule, like everything else.

**Effect.** bAbI stories do not ask about beliefs, so they build no minds
and stay as fast as before. ToMi runs 5 times faster than with a mind for
everyone (about 50 s for 6,000 questions).

### 6. Revision reaches into minds

**Approach.** Nothing new: belief revision from Part 1 also works across
contexts.

**Effect.** If the sentence "Sally exited the kitchen" is taken back, the
kernel re-thinks the story: Sally was there, saw the move, and now looks in
the box; Anne knows that she did.

## How it was verified

ToMi's released data (`tomi_balanced_story_types.zip` in the ToMi
repository) has train, validation and test splits of 5,994 questions each.
The knowledge was developed on train and validation. The test split was
scored once, at the end.

| Question type (released test split) | Score |
|---|---|
| reality ("Where is it really?") | 100% |
| memory ("Where was it at the beginning?") | 100% |
| first order, true and false belief | 100% |
| second order, false belief | 100% |
| second order, "true belief" | 68.0% |
| **all** | **92.3%** |

### Why the second-order "true belief" questions miss

All 464 misses on the test split are second-order questions where the label
says the person *knows* where the object really is, while, going by who was
in which room, they could not have seen it. To find out why, ToMi's
generator (published in the same repository) was read and run:

- The generator adds a third person's entry *after* the story is built, but
  computes it against the *final* state of the world. Because of a shared
  list, that entry also updates what the two main characters believe about
  each other. So people who had left "learn" the final location.
- When a person leaves, the generator removes them from the list of who sees
  *moves*, but not from the list of who sees *entries*.

The test: run the generator twice with the same seed:
1. as published;
2. changed only so that every action is executed at its place in the story,
   with the same observer lists the published code gives it.

The stories come out word for word the same. 3.8% of the answers change.

| Generated test set (5,994 questions) | Score |
|---|---|
| published generator | 96.1% |
| same stories, actions executed in story order | **99.2%** |

The remaining 46 misses were sampled and inspected. They are of the second
kind: a person who had already left still counts as watching. A second
pattern in the released data (the mover leaves, then the other person comes
back, and the label still says the mover knows) is not produced by the
published code at all. The released files seem to come from an earlier
version.

The kernel was not made to reproduce these bugs. Its answers follow from
who was in the room, and every rule says why.

Development notes, for honesty:
- The generator's code was read to learn the intended rules of the world
  (what entering shows you, who sees what).
- While developing, the first 1000 questions of the published generator's
  test split were looked at.
- Two of my own rules were found wrong on validation data and fixed:
  1. Minds were keyed so that "Logan's mind as Chloe pictures it" and
     "Logan's mind as Logan pictures it" became the same node.
  2. Nobody saw who was *missing* from a room.

## Try it

```bash
python graph/babi.py graph/scenarios/tomi_format            # hand-written Sally–Anne stories
python graph/tomi.py path/to/tomi_balanced_story_types       # scores by question and story type
TOMI=path/to/tomi_balanced_story_types python graph/test_minds.py
```

Files: [`knowledge/minds.kg`](knowledge/minds.kg), [`tomi.py`](tomi.py),
[`test_minds.py`](test_minds.py), and the kernel change in [`kg.py`](kg.py)
(`_stratify`, `_run`).

## Next

Step 4: goal-directed reasoning. Asking a question should drive the work
(backward chaining). That would allow explaining by best guess (abduction)
and planning a sequence of actions to reach a goal. The check would be on
CLUTRR (family relations) and ProofWriter (multi-step proofs).
