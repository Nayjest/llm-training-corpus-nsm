# Report: reasoning about stories, change, other minds, told rules, families and plans, and learning rules, without an LLM

## In one paragraph

`kg.py` is a small reasoning kernel. It knows nothing about any particular
task. Everything it can do comes from knowledge files (`.kg`): facts, rules
and sentence patterns. Six checks are covered here:
- **Part 1:** follow a story as it is told (who went where, who has what,
  what changed), drop a conclusion when a later fact contradicts it, and
  answer questions about it. On bAbI (20 reasoning tasks, 20,000 test
  questions) it is **99.99% correct**.
- **Part 2:** keep track of what each person believes, and what they
  believe others believe, from who was in the room to see what. On ToMi,
  every first-order belief, reality and memory question is answered
  correctly. The misses are second-order questions whose labels, as traced
  through ToMi's own generator, come from its bugs.
- **Part 3:** read a theory's rules from English and use them as rules,
  under an open or a closed world, with a proof for each answer, and find
  the missing fact that would make a statement true (abduction). On ProofWriter's
  depth-5 test sets (40,088 questions, up to five rules in a row) and its
  abduction test set, it is **100% correct**.
- **Part 4:** follow family relations along a chain of links ("Joy is
  Scott's aunt, Scott is Melissa's son…"), however long. On CLUTRR's six
  released test sets (graph version, 3,977 questions, chains of up to ten
  links), every question the links decide is answered correctly, which is
  94.2% of all questions. The remaining 5.8% are questions where CLUTRR's
  own rules allow two answers; the kernel then says nothing.
- **Part 5:** make a plan: read what each action needs and changes, what
  holds and what should, and search for the steps. On PlanBench's
  plan-writing task (1,200 problems in four sets), every plan is right and
  as short as the benchmark's own. This includes Mystery Blocksworld, where
  the actions have made-up names and are read from the prompt. The search
  has no guide, so on larger problems (task 5) it answers only up to 7
  blocks: 259 of 500, none wrong.
- **Part 6:** learn rules from examples instead of being given them. Rules
  propose what would answer an example, and the examples decide what to
  keep. With Part 4's table forgotten, the kernel learns one from 200 of
  CLUTRR's train stories, chains of two to four links. With it, it answers
  the test sets (chains of up to ten) exactly as with the given table.
- **Part 7:** the one place an LLM is used, and only to read. It turns a
  question in free language into a meaning graph of NSM primes and card
  concepts, and the kernel answers it with its own rules. On 350 free
  phrasings of 70 corpus arithmetic questions (digits, notation, word
  problems, casual speech, Ukrainian, Spanish and Polish), **all 350 are
  answered correctly**; the sentence patterns read 1.4% of them. Bridges
  to the story knowledge of Parts 1 and 2 answer bAbI and ToMi stories
  retold in other words: **96.3% of 324**, where the patterns read none.
  Bridges to the rules of Part 3 answer ProofWriter's NatLang theories,
  written by people in their own words: **88.3% of 8,008** in each world,
  and every answer on the theories read exactly; the patterns get 50.3%,
  the default answer. With "may be" counted as a fact (chosen after the
  test), 200 held-out theories go from 92.1% to 92.6%.

Apart from the LLM reader of Part 7, no training and no neural network are
involved. Everything runs on one CPU
core: the bAbI and ToMi test sets in under a minute each, and ProofWriter's
in a few minutes.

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

# Part 3: rules told in sentences (ProofWriter)

ProofWriter gives a theory in English (facts and rules), then statements
to judge:

```
The cat likes the bald eagle. The cat chases the mouse. The tiger visits the cat.
If something likes the bald eagle then it is blue.
If something is blue then it chases the tiger.
If something chases the mouse then it visits the cat.
If something visits the cat and the cat chases the tiger then the tiger likes the bald eagle.

The tiger likes the bald eagle.     True
The bald eagle visits the cat.      Unknown
```

The rules are different in every theory, so they cannot be written into the
knowledge in advance. They have to be *read*, and then used as rules. Some
questions need five rules applied one after another.

## The features

### 1. A small grammar, as data

**Approach.** Story sentences (Parts 1 and 2) were read by flat patterns.
Rule sentences are nested ("if A and B then C"; "all big, red things are
round"), so patterns can now contain *phrases*. A phrase is read by its own
patterns:

```
phrase qual    "not [a |an |]{w:id}" => quality $ w ; negated $
phrase qual    "[a |an |]{w:id}"     => quality $ w
phrase quals   "{i:qual}, {r:quals}" => item $ i ; rest $ r
phrase quals   "{i:qual} and {r:quals}" => item $ i ; rest $ r
phrase quals   "{i:qual}"           => item $ i
phrase clause  "{s:subj} [is|are] {q:quals}"   => clause $ ; subject $ s ; quals $ q
phrase clause  "{s:subj} {v:lemma} {o:subj}"   => clause $ ; subject $ s ; acts $ v ; object $ o
read "If {c:clauses} then {d:clauses}." => law-said $t ; law-when $t c ; law-so $t d
```

Each phrase becomes a node, and its pattern says what that node is. Patterns
of one kind are tried in file order, so particular ones come before general
ones. `{v:lemma}` reads only a word that the lexicon (`facts lemma: eats eat
| ...`) knows. That keeps "the bald" from being taken as a name with "eagle
sees" as its verb.

**Effect.** One 44-line English file reads every sentence shape of the
depth-5 sets (209 shapes), with no unread sentence. The meaning (`logic.kg`)
has no English in it.

### 2. A rule told in a sentence becomes a rule

**Approach.** The meaning of "If someone is kind and not tired then they are
happy" is first a set of facts. Together they describe a rule:

```
law l1           law-if l1 a1      atom a1 so    arg a1 1 v    arg a1 2 is    arg a1 3 kind
var v            law-if l1 a2      atom a2 so    no a2         ... tired
                 law-then l1 a3    atom a3 so    ... happy
```

The kernel turns any such description into a real rule (`KG.laws`). That
rule runs just like the rules in the `.kg` files: forward, to a fixpoint,
with stratified negation. The data decides when a description is complete
(every clause read), so a half-read sentence never becomes a wrong rule.

**Effect.** A theory's rules run at the speed of built-in rules. One rule
form covers many sentence forms ("All kind people are calm", "Kind people are
calm", "If someone is kind then they are calm"). The same mechanism lets
future knowledge *write* rules (learning, step 5): the kernel does not care
whether a rule description came from a sentence or from another rule.

### 3. Open and closed worlds

**Approach.** Everything said is one predicate, `so ?x ?r ?y` ("so tiger like
bald-eagle", "so anne is red"). What "not" means is a single fact:
- With `assume open`, "not" is a fact of its own (`not-so`). A statement is
  True if it follows, False if its opposite follows, and Unknown otherwise.
- Otherwise, "not" means "does not follow" (the kernel's `not`), and every
  statement is True or False.

**Effect.** The same theory can be judged both ways. Only the reading of
"not" and the answer rules depend on the assumption; the rest of `logic.kg`
is shared.

### 4. Negation ordered by pattern (a kernel change)

**Approach.** A rule that says `not p` must wait until everything that could
conclude `p` is done. The kernel used to decide this by predicate name.
Since every theory fact is `so ...`, a told rule like "if someone is red and
not blue then they are green" would then have to wait for itself, and the
kernel would refuse it. The kernel now orders rules by what their
conclusions can *match*: `not so ?x is blue` waits for rules concluding
`so ?y is blue` (or `so ?y is ?c`), not for those concluding `so ?y is green`.
A rule with only `not` conditions ("If Anne is not red and Anne is not green
then Anne is smart") is now looked at whenever its turn comes, since no new
fact would ever wake it.

**Effect.** Closed-world theories with negation work. A theory that really
contradicts itself ("if someone is kind and not red then they are red") is
still refused, with a clear error. Ordering by pattern is finer than by name,
and still sound. It changed none of the bAbI or ToMi answers.

### 5. Every answer has a proof

**Approach.** The kernel already records which rule produced each fact, and
from which facts. For a theory, the trail is printed as the sentences that
were used:

```
The tiger likes the bald eagle.  True
tiger like bald-eagle   <- If something visits the cat and the cat chases the tiger then the tiger likes the bald eagle.
  cat visit cat   <- If something chases the mouse then it visits the cat.
    cat chase mouse   (told)
  cat chase tiger   <- If something is blue then it chases the tiger.
    cat is blue   <- If something likes the bald eagle then it is blue.
      cat like bald-eagle   (told)
```

**Effect.** Every True and False answer that rests on a proof comes with
one. Its depth can be checked against the shortest proof ProofWriter records
(QDep):
- On dev, 99.9% of the proofs are as deep as QDep. The 11 others are deeper
  and none is shallower. Those 11 are valid proofs, just not the shortest:
  the kernel keeps the first proof it finds, and here a longer route came
  first.
- On test, 99.8% are as deep as QDep.

So the engine reasons the way the dataset was built, not just towards the
same labels.

### 6. Abduction: which missing fact would make it true?

ProofWriter also asks the reverse question. For a statement that does not
follow, which single fact, if added, would make it follow?

**Approach.** This is the first goal-driven reasoning in the system. It has
two parts:
- **Backward, as data.** From the goal, a rule whose conclusion fits it makes
  that rule's conditions wanted too. The rule's variable is bound by the fit,
  or ranges over every entity if the conclusion leaves it free. This repeats
  until nothing new is wanted. Each wanted fact that is not already known
  (and whose opposite is not known) is a candidate. Because the rules are
  described as facts, other rules can reason *about* them like this.
- **A trial, in the kernel.** Each candidate is a supposition: "suppose Fiona
  is red; does 'Fiona is nice' follow, without a clash?" The kernel thinks it
  through in a throwaway copy of the store and reports only the verdict
  (`trial-holds`). The supposition never touches what is believed.
  "Clash" (something both so and not so) is defined in the data.

```
Fiona is round. Smart, round things are nice. Red things are nice.
If something is red and nice then it is cold.

What one fact would make it true that Fiona is nice?   so fiona is red, so fiona is smart
What one fact would make it true that Fiona is cold?   so fiona is red
```

**Effect.** It finds the exact set of answers, including facts that work
several steps away from the goal ("Dave is quiet" makes "Dave is smart"
through three rules). The clash check matters: on the first dev sample, 12
of 226 answer sets were wrong without it. The extra candidates would have
made the theory contradict itself, and ProofWriter does not count those.

## How it was verified

The data is ProofWriter V2020.12.3, from the Allen Institute's download. It
is not stored in this repository. Only the text was read (`theory`,
`question`). The structured versions of the facts and rules in the files
were not used, except that the proof depth (QDep) was used for scoring.
Development used the **dev** files. The **test** files were scored once, at
the end.

| Set | Questions | Score |
|---|---|---|
| depth-5, closed world (CWA), dev | 10,158 | 100% |
| depth-5, open world (OWA), dev | 10,190 | 100% |
| abduction (OWA), dev | 3,572 answer sets | 100% exact |
| **depth-5, CWA, test** | 20,058 | **100%** |
| **depth-5, OWA, test** | 20,030 | **100%** |
| **abduction, test** | 7,181 answer sets | **100% exact** (precision and recall of facts 100%) |
| birds-electricity, CWA (test only) | 5,270 | 100% |
| birds-electricity, OWA (test only) | 5,270 | 100% |
| NatLang (crowd-written paraphrases), test | 8,008 per world | not read by the patterns: see below; 88.3% with the LLM reader of Part 7 |

Every depth is at 100%, including questions with no proof (Unknown), the
depth-6 and depth-7 ones. Proof depth on test: 11,794 of 11,820 proofs
(CWA) and 11,361 of 11,376 (OWA) are as deep as QDep. The rest are longer,
valid proofs (feature 5).

Running times on one core: each depth-5 test set takes about 4 minutes, and
the abduction test set takes about 4 minutes.

How the work went, for honesty:
- The sentence shapes of the depth-5 dev files were listed first, and the
  grammar was written for them.
- On the first 50 dev theories, two reading errors showed up. "The" was read
  as a name, and "the bald" was read as a name with "eagle sees" as the
  verb. Both were fixed in the reader, as described above, not by adding
  patterns. A rule made only of `not` conditions also never ran. That was
  fixed in the kernel (feature 4).
- After that, the full dev sets were right on the first run.
- **birds-electricity** is the set that tests rules unlike the training
  data. Its sentences use words the depth-5 sets do not ("includes", "has",
  "runs through", "a bird", "cannot fly"). Three verbs were added to the
  lexicon after its sentences were looked at; nothing else was changed for
  it. So that set checks the reasoning, not the reading.
- **NatLang** (crowd-written paraphrases, such as "Dave has been blue because
  he's green with envy") is not read. 97% of its dev sentences (2,423 of
  2,486) match no pattern, so the answers come out Unknown. Patterns cannot
  cover free paraphrase; that needs a different reader. The LLM reader of
  Part 7 is one: it answers 88.3% of the NatLang test questions, with this
  part's `logic.kg`.
- bAbI and ToMi were rerun after the kernel changes, and their scores did not
  change (99.99% and 92.3%).

## What this does and does not show

It shows three things:
- Rules can come in as language and become rules of the same engine, with a
  proof for every answer.
- Open- and closed-world negation are both handled.
- Abduction can be done by reasoning backward over rules described as data,
  then checking each candidate in a supposition.

It does not show:
- **Reading free language.** ProofWriter's sentences are generated from
  templates, and the grammar covers exactly those shapes. Once a theory is
  read correctly, exact logic is expected to be 100% right. The hard part
  for neural models (applying five rules in a row without drift) is the easy
  part here. The hard part here is reading.
- **General backward chaining.** Forward reasoning still computes everything
  that follows. The backward step is used only to find candidates for
  abduction. It assumes one variable per rule, as "someone ... they" gives.
- **Planning.** It was in the plan for this step and is not done yet.
  CLUTRR, the other check of this step, is Part 4.

## Try it

```bash
python graph/proofwriter.py --open --theory "Bob is big. Big things are red." \
      --ask "Bob is red." --ask "Bob is cold."                                 # a theory of one's own
python graph/proofwriter.py path/to/OWA/depth-5/meta-dev.jsonl --proofs        # True/False/Unknown, proof depths
python graph/proofwriter.py path/to/CWA/depth-5/meta-dev.jsonl
python graph/proofwriter.py path/to/OWA/depth-5/meta-abduct-dev.jsonl          # which missing fact?
python graph/test_theories.py
PROOFWRITER=path/to/proofwriter-dataset-V2020.12.3 python graph/test_theories.py
```

Files: [`knowledge/logic.kg`](knowledge/logic.kg),
[`knowledge/english_theories.kg`](knowledge/english_theories.kg),
[`proofwriter.py`](proofwriter.py), [`test_theories.py`](test_theories.py).
Kernel changes in [`kg.py`](kg.py): `phrase` templates and lexicon slots
(`_match`, `_cut`), laws (`laws`, `_law`, `settle`), trials (`_trials`),
ordering by pattern (`_stratify`), and rules with only `not` conditions
(`_index`, `_round`).

# Part 4: family relations (CLUTRR)

CLUTRR gives a short story about one family and asks how two of its people
are related. Each story is a chain of links from the first person to the
second, up to ten links long:

```
Valerie is Kevin's daughter. Melissa is Valerie's sister. Scott is Melissa's son.
Joy is Scott's aunt. Isabel is Joy's daughter. ...
Who is Ouida to Kevin?        granddaughter
```

Systems that learn are trained on chains of two to four links and tested on
chains of up to ten. The test is whether what was learnt holds for longer
chains.

## The features

### 1. Two links make a third, by a table of facts

**Approach.** [`kinship.kg`](knowledge/kinship.kg) states each way two
relations combine as a fact, and one rule applies them all:

```
facts compose: child child grandchild | parent sibling uncle | child uncle sibling | ...

rule kin-compose:
  if   kin ?a ?b ?r1                # ?b is ?a's ?r1
       kin ?b ?c ?r2                # ?c is ?b's ?r2
       compose ?r1 ?r2 ?r
       differ ?a ?c
  then kin ?a ?c ?r                 # so ?c is ?a's ?r
```

Every relation also has its inverse (a child's parent, a nephew's uncle), so
a chain can be followed from either end.

**Effect.** The length of the chain does not matter: a chain of ten links is
ten steps of the same rule. There is nothing to learn about long chains, and
nothing that wears off along them.

### 2. A word is a relation and a gender

**Approach.** The relations are without gender: child, parent, sibling,
uncle. The English words are facts in
[`english_kinship.kg`](knowledge/english_kinship.kg):
`kin-word aunt uncle female`. A told link ("Joy is Scott's aunt") gives the
relation and the gender of the person named. The answer is the word for the
relation and that person's gender.

**Effect.** Twenty words come from ten relations and two genders. The
question "Who is Donald to Michael?" after "Michael is Donald's father." has
no answer: nothing says whether Donald is a son or a daughter.

### 3. No answer when the story allows two

**Approach.** The table is CLUTRR's own (its `rules_store.yaml`). Some of its
rules are what is usual rather than what must be: a child's grandmother is
one's mother, and a spouse's child is one's own. So a story can allow two
relations:

```
Marian is Elliott's wife. John is Marian's son. Molly is John's grandmother.
Who is Molly to Elliott?
```

John is Elliott's son, so his grandmother is Elliott's mother. John is also
Marian's son, so his grandmother is Marian's mother: Elliott's
mother-in-law. Both follow from the table. The answer rule gives a word for
each relation it finds, and two different words at one place give no
answer.

**Effect.** The kernel never answers with one of two possibilities. CLUTRR's
expected answer comes from the family tree it sampled the story from, which
the story does not show. For the 232 test questions of this kind, its
answer is the parent 137 times and the parent-in-law 95 times.

## How it was verified

The data is the six data sets released with the CLUTRR paper (EMNLP 2019).
The original download is on Google Drive, which this environment cannot
reach. The same files are in the repository of CTP (Minervini et al., 2020),
`data/clutrr-emnlp/`, from which they were taken. They are not stored in this
repository.

The graph version was used: each story's links (`story_edges`,
`edge_types`) are told as sentences, "Valerie is Kevin's daughter.". The
`genders` column was not used; genders come from the words. `kinship.kg` was
written from CLUTRR's composition table before any data was run, and was not
changed after.

| Set | Questions | Right | Two relations allowed | Right, of those the links decide |
|---|---|---|---|---|
| `data_089907f8`: chains of 2–10, trained on 2–3 | 1,146 | 1,124 | 22 | **100%** |
| `data_db9b8f04`: chains of 2–10, trained on 2–4 | 1,048 | 1,013 | 35 | **100%** |
| `data_7c5b0e70`: robust reasoning, 1.x train | 447 | 447 | 0 | **100%** |
| `data_06b8f2a1`: robust reasoning, 2.x train | 447 | 388 | 59 | **100%** |
| `data_523348e6`: robust reasoning, 3.x train | 444 | 386 | 58 | **100%** |
| `data_d83ecc3e`: robust reasoning, 4.x train | 445 | 387 | 58 | **100%** |
| **all test sets** | **3,977** | **3,745 (94.2%)** | 232 | **100%** |

There were no wrong answers. Every miss is a question where the table allows
two relations. The train files of the first two sets were also run (25,177
questions): there too, every question the links decide is right.

Each data set runs in a few seconds on one core.

How the work went, for honesty: while the scoring script was being written,
the first 30 questions of each test file of `data_089907f8` were run. The
results did not lead to any change in the knowledge.

## What this does and does not show

It shows that a chain of relations of any length can be followed exactly,
with the way relations combine given as data, and that the kernel can tell
when a story leaves the answer open.

It does not show:
- **Learning the rules.** CLUTRR is meant to test *inducing* the rules from
  examples. Here they are given. Part 6 learns them from the train stories.
- **Reading the stories.** CLUTRR's stories are crowd-written ("Kevin's
  daughter, Valerie, made a dinner for her sister, Melissa."). The test
  stories are worded apart from the train ones: only 4.7% of the test
  sentences of `data_089907f8` have a shape that occurs in its train file.
  A sketch of local patterns ("X's sister Y", "his daughter, Y") found 80%
  of the links. A story needs every link on its chain, though, and only 31%
  of the stories had all of them. Reading free text is not done.
- **Noise.** The robust-reasoning sets add facts that are not on the chain
  to the story text. In the graph version these facts have no relation
  type, so only the chain is told, and those sets test the chain alone.

## Try it

```bash
python graph/kg.py story "Valerie is Kevin's daughter. Melissa is Valerie's sister. Scott is Melissa's son. \
      Joy is Scott's aunt. Who is Joy to Kevin? Who is Scott to Joy?"
python graph/clutrr.py path/to/clutrr-emnlp/data_089907f8               # the test files
python graph/clutrr.py path/to/clutrr-emnlp/data_089907f8 --split train
CLUTRR=path/to/clutrr-emnlp python graph/test_family.py
```

Files: [`knowledge/kinship.kg`](knowledge/kinship.kg),
[`knowledge/english_kinship.kg`](knowledge/english_kinship.kg),
[`clutrr.py`](clutrr.py), [`test_family.py`](test_family.py). No kernel
change was needed.

# Part 5: plans (PlanBench)

PlanBench gives a set of actions, what holds now and a goal, all in
English, and asks for a plan:

```
To perform Feast action, the following needs to be true: Object Craves other object, Province object, Harmony.
Once Feast action is performed the following will be true: Pain object, Province other object.
Once Feast action is performed the following will be false: Object Craves other object, Province object, Harmony.
... (Attack, Succumb, Overcome)
As initial conditions I have that, object a craves object b, object d craves object c, harmony,
planet object b, planet object c, province object a and province object d.
My goal is to have that object c craves object a.
                                       feast d c, succumb d, attack c, overcome c a
```

This is Mystery Blocksworld: Blocksworld with every action and fact renamed
to a word with no meaning. A system that knows what stacking blocks is gets
no help from it. The actions have to be read and used as they are told.

## The features

### 1. Actions as data, and a search in the kernel

**Approach.** An action is a node with facts about it: what it needs
(`act-needs`), what it adds (`act-adds`) and what it drops (`act-drops`).
The atoms are described as for laws (Part 3): `atom`, `arg`, `var`. A goal
is a node `plan ?p` with `plan-goal ?p ?atom`.

The kernel ([`kg.py`](kg.py), `_plans`) searches breadth-first from what
holds now. The state is the facts of the predicates that some action adds
or drops; other facts an action needs (a door between two rooms, say) are
looked up and never change. A state seen before is not searched again. The
first state where the goal holds gives the plan. The kernel describes each
step as an atom (the action and what it acts on) and adds `plan-found ?p`;
an answer that says ?p says its steps. If no state that can be reached has
the goal, it adds `plan-none ?p`.

**Effect.** The search knows nothing of any domain: blocks, objects that
crave, boxes and rooms are all actions described as data. A plan found is
a shortest one, since the search goes one step deeper at a time.

Like trials, plans come after everything else has been thought through, so
no `not` may rest on one. Searching is part of the kernel, as matching
rules is. What is searched, and what counts as reaching the goal, is data.

### 2. Actions read from sentences

**Approach.** [`planning.kg`](knowledge/planning.kg) turns sentences into
action descriptions, the way [`logic.kg`](knowledge/logic.kg) turns rules
told in English into laws. [`english_planning.kg`](knowledge/english_planning.kg)
holds the grammar: a list of conditions, and each condition as a predicate
and the things it is about ("Province other object": `province` of the
action's second object). An action gets one variable for each place its
conditions name. What holds now is told as laws with no conditions, so they
become facts.

**Effect.** The 12 sentences of the Mystery domain become four actions,
with no word of them known beforehand. The same grammar reads a domain of
one's own (`test_planning.py` has a light switch and a door).

## How it was verified

The data is PlanBench's task 1 (plan generation), from the authors'
repository (`LLMs-Planning/plan-bench`). It is not stored in this
repository.

For each problem, the kernel is told the domain, what holds and the goal,
and asked "What is my plan?". Then [`planbench.py`](planbench.py) checks the
plan apart from the kernel. It runs the plan on PlanBench's own PDDL files
(the domain and the problem) with a small simulator of its own: each step's
preconditions must hold, and the goal must hold at the end.

| Set | Problems | Plans right | As long as PlanBench's plan |
|---|---|---|---|
| Mystery Blocksworld | 500 | **500** | 500 |
| Blocksworld | 500 | **500** | 500 |
| Mystery Blocksworld, 3 objects | 100 | **100** | 100 |
| Blocksworld, 3 blocks | 100 | **100** | 100 |
| Blocksworld, larger problems (task 5) | 500 | **259** (51.8%), none wrong | 259; no answer for the other 241 |

Each 500-problem set of task 1 takes about two minutes on one core.

How the work went, for honesty:
- **Mystery Blocksworld:** everything is read from the prompt: the domain,
  what holds and the goal. The grammar was written from the domain's 12
  sentences and the shape of the statements, which are the same in every
  prompt.
- **Blocksworld:** the prompt describes the actions in prose ("I can only
  pick up a block if the block is on the table and the block is clear").
  That prose leaves out what an action undoes, such as that a block picked
  up is no longer on the table. So it is not read. The same four actions
  are told instead in the Mystery form, written from PlanBench's PDDL domain
  ([`scenarios/planbench_format/blocksworld_domain.txt`](scenarios/planbench_format/blocksworld_domain.txt)).
  What holds and the goal are read from the prompt.
- **Task 5** has 3 to 12 blocks. Breadth-first search with no guide visits
  every state up to the plan's length. The kernel gives up at 200,000
  states and says nothing. The line is sharp: every problem with 3 to 7 blocks is
  solved (259 of 259), and none with 8 to 12 (0 of 241). Each of those 241 stopped
  at the limit; none got a wrong plan. The 500 problems take about 20 minutes,
  most of it in the 241 searches that give up.

## What this does and does not show

It shows that actions told in language can be used to plan, with the search
in the kernel and every domain as data. It also shows that made-up names
make no difference: Mystery Blocksworld is as easy as Blocksworld. That is
the point of PlanBench's Mystery set: its authors use it to show that
language models plan far worse when the names do not match what they have
seen.

It does not show:
- **Planning on large problems.** The search has no guide (no heuristic),
  so problems with 8 or more blocks run out of states (task 5: 0 of 241). A heuristic,
  such as counting the goal facts not yet true, would be the next step. It
  could be a rule in the knowledge, with the kernel choosing the most
  promising state first.
- **Reading free descriptions.** The domain must be told in the "To
  perform …, the following facts need to be true: …" form. Blocksworld's
  prose is not read.
- **Classical planning research.** Planners such as Fast Downward solve
  these problems easily. The result here is that planning fits the same
  kernel and data as the other abilities, not that the search is new.

## Try it

```bash
python graph/kg.py story "$(cat graph/scenarios/planbench_format/blocksworld_domain.txt) As initial conditions I have that, \
      the red block is clear, the blue block is clear, the hand is empty, the red block is on the table \
      and the blue block is on the table. My goal is to have that the red block is on top of the blue block. \
      What is my plan?"
python graph/planbench.py path/to/LLMs-Planning/plan-bench --domain mystery_blocksworld
python graph/planbench.py path/to/LLMs-Planning/plan-bench --domain blocksworld --task generalization
PLANBENCH=path/to/LLMs-Planning/plan-bench python graph/test_planning.py
```

Files: [`knowledge/planning.kg`](knowledge/planning.kg),
[`knowledge/english_planning.kg`](knowledge/english_planning.kg),
[`scenarios/planbench_format/blocksworld_domain.txt`](scenarios/planbench_format/blocksworld_domain.txt),
[`planbench.py`](planbench.py), [`test_planning.py`](test_planning.py).
Kernel change in [`kg.py`](kg.py): plans (`_acts`, `_plans`, `_search`),
run from `settle` after the trials.

# Part 6: rules learnt from examples (CLUTRR's table)

Part 4 gave the kernel CLUTRR's table of how two family links combine. Part 6
takes the table away and lets the kernel learn it from the train stories,
each with the answer it should get. Then the test sets are run with what was
learnt.

## The features

### 1. A metarule proposes; the examples decide

**Approach.** An example is a story, a question and the expected answer.
While learning, the expected answer is told to the question as
`expect ?q ?x`. A rule that sees an unanswered example and the expectation
can propose a hypothesis (`hyp ?h`): a fact, or a law described as in
Part 3. Such a rule is a **metarule**. The one in
[`kinship.kg`](knowledge/kinship.kg) is the chain metarule of inductive
logic programming, P(a,c) ← Q(a,b), R(b,c), with the relations as data:

```
rule kin-propose:
  if   kin-q ?q ?a ?c                 # the question: who is ?c to ?a?
       expect ?q ?w                   # the answer it should get, a word
       kin-word ?w ?r ?g              # which names relation ?r
       kin ?a ?b ?r1                  # ?b is ?a's ?r1, by what is known so far
       kin ?b ?c ?r2                  # ?c is ?b's ?r2
       differ ?a ?c
       not composes ?r1 ?r2           # and how ?r1 and ?r2 combine is not known
  then new ?h
       hyp ?h                         # propose: ?a's ?r1's ?r2 is ?a's ?r
       atom ?h compose
       arg ?h 1 ?r1
       arg ?h 2 ?r2
       arg ?h 3 ?r
```

The kernel's `KG.learn` works in rounds. It runs every example and counts
how many of the unanswered ones propose each hypothesis. It takes the one
proposed most often and tries it on all the examples. If more examples get
their answer with it than lose it, it is kept; if not, it is refused. Then
the next round starts. Answers are always checked without the expectation,
so no rule can answer from it.

**Effect.** Nothing in the kernel knows families. The metarule says *where
to look* for a hypothesis; whether one is right is decided by the examples
alone. The result is a `.kg` text, which can be read and loaded like any
knowledge:

```
fact compose sibling sibling sibling   # proposed by 23, answers 31 more, 0 fewer
fact compose sibling parent parent   # proposed by 30, answers 57 more, 0 fewer
...
fact compose spouse child child   # proposed by 22, answers 39 more, 4 fewer
# refused: fact compose nephew grandparent parent-in-law   # proposed by 4, answers 0 more, 20 fewer
```

### 2. Longer examples become useful as the table grows

**Approach.** A story of two links proposes a fact directly. A story of
three links proposes nothing at first: no two of its links reach the
person asked about. Once a fact is kept, the kernel can join two of those
links, and the story then proposes how the rest combines.

**Effect.** The order in which facts are learnt follows from the data, short
chains first. Nothing tells the learner which examples are easy.

### 3. What the links already give is not learnt again

**Approach.** The kernel already knows each relation's inverse (a child's
parent). A fact is proposed only where the question is not answered yet.

**Effect.** The learnt tables have 11 facts, where the given one has 16. The
other five follow by turning a chain around. For example, a child's sibling
is one's child because the sibling's parent is oneself. Each of the six data
sets learnt a slightly different set of 11, all from the given table, and
each answers exactly as the given table does.

### 4. A hypothesis that breaks examples is refused

**Approach.** Some stories allow two relations (Part 4, feature 3). In those
the metarule proposes facts that are not in CLUTRR's table, such as "a
nephew's grandparent is one's parent-in-law". Tried on all examples, such a
fact answers none of them and costs 20.

**Effect.** It is refused. But only what the examples rule out is refused.
With few examples, a fact that none of them contradicts can be kept: from
100 stories of `data_db9b8f04`, "a spouse's sibling is one's sibling". From
200 stories up, no run kept a fact outside CLUTRR's table (below).

## How it was verified

For each of CLUTRR's six data sets, the table in `kinship.kg` was dropped,
the kernel learnt one from that set's train file, and the set's test files
were scored with it (`clutrr.py DIR --learn N`). The train stories are the
graph version, as in Part 4. The N stories are spread evenly over the train
file.

| Set (train file) | Learnt from 2,000 stories | Test, learnt table | Test, given table (Part 4) |
|---|---|---|---|
| `data_089907f8` (1.2, 1.3: chains of 2–3) | 11 facts, 6 refused, 35 s | 1,124 / 1,146 | 1,124 / 1,146 |
| `data_db9b8f04` (1.2–1.4) | 11 facts, 6 refused, 43 s | 1,013 / 1,048 | 1,013 / 1,048 |
| `data_7c5b0e70` (1.2, 1.3) | 11 facts, 8 refused, 39 s | 447 / 447 | 447 / 447 |
| `data_06b8f2a1` (2.2, 2.3) | 11 facts, 8 refused, 40 s | 388 / 447 | 388 / 447 |
| `data_523348e6` (3.2, 3.3) | 11 facts, 6 refused, 36 s | 386 / 444 | 386 / 444 |
| `data_d83ecc3e` (4.2, 4.3) | 11 facts, 6 refused, 36 s | 387 / 445 | 387 / 445 |
| **all** | | **3,745 / 3,977** | **3,745 / 3,977** |

As in Part 4, every miss is a question where the table allows two
relations, and there are no wrong answers. The test files of chains of 4 to
10 links are answered with a table learnt from chains of 2 and 3.

How many stories are needed. Test questions answered right, with a table
learnt from N stories spread evenly over each train file:

| Set | 25 | 50 | 100 | 200 | Given table |
|---|---|---|---|---|---|
| `data_089907f8` | 296 | 807 | **1,124** | **1,124** | 1,124 |
| `data_db9b8f04` | 0 | 153 | 994 | **1,013** | 1,013 |
| `data_7c5b0e70` | 232 | **447** | **447** | **447** | 447 |
| `data_06b8f2a1` | 157 | 157 | **388** | **388** | 388 |
| `data_523348e6` | 318 | **386** | **386** | **386** | 386 |
| `data_d83ecc3e` | 175 | 313 | **387** | **387** | 387 |

With too few stories, part of the table is missing, and questions that
need it get no answer. Three runs also kept a fact outside CLUTRR's table,
which no example had contradicted:
- "an uncle's sibling is one's uncle" (25 stories of `data_089907f8`);
- "a sibling's nephew is one's nephew" (50 and 100 of `data_d83ecc3e`);
- "a spouse's sibling is one's sibling" (100 of `data_db9b8f04`).

None gave a wrong test answer. The third made 19 more questions allow two
relations, so they got no answer: 994 instead of 1,013. With 200, 500 and
2,000 stories, every set learnt 11 facts, all from CLUTRR's table.

How the work went, for honesty: the metarule was written once, before any
learning run, and the first run on `data_089907f8` gave the result above.
Nothing was changed after seeing test results. The learner never sees a
test file.

## What this does and does not show

It shows that the kernel can learn rules from examples, with what to propose
written as data and what to keep decided by the examples. It also shows that
what was learnt generalizes as the given rules do, to chains five times
longer than any it learnt from.

It does not show:
- **A hard induction problem.** CLUTRR's table is small, and a story of two
  links shows one of its facts almost directly. The hard part of CLUTRR for
  a learning system is longer chains. Here that comes from the rule that
  applies the table, which is given, not learnt. The metarule is given too:
  it says that relations combine two at a time. Learning a law with several
  conditions, or one with no metarule to suggest it, is not tested on real
  data. [`test_learning.py`](test_learning.py) learns a law only on a toy.
- **Learning from text.** As in Part 4, the stories are the graph version:
  the links are told in one fixed sentence form.
- **Noise.** Hypotheses are kept by a count of examples gained and lost. A
  few wrong examples would not change that count much, but no noisy labels
  were tried.
- **Caution.** A hypothesis is kept when the examples do not rule it out.
  With few examples, that lets a wrong one through (above). Nothing here
  prefers the more cautious of two hypotheses.

## Try it

```bash
python graph/kg.py learn graph/scenarios/learning/two_links.txt --forget compose
python graph/clutrr.py path/to/clutrr-emnlp/data_089907f8 --learn 200 --save learnt.kg
python graph/test_learning.py
CLUTRR=path/to/clutrr-emnlp python graph/test_learning.py
```

Files: [`knowledge/kinship.kg`](knowledge/kinship.kg) (the metarule),
[`scenarios/learning/two_links.txt`](scenarios/learning/two_links.txt),
[`clutrr.py`](clutrr.py) (`--learn`), [`test_learning.py`](test_learning.py).
Kernel change in [`kg.py`](kg.py): induction (`learn`, `_attempt`, `_hyps`,
`_told`, `kg_text`) and the CLI command `learn`.

# Part 7: free questions, read by an LLM

Every reader of Parts 1–6 is a set of sentence patterns. A pattern reads one
wording. The reader of [MEANING.md](MEANING.md) is different: an LLM reads a
question in any wording or language into a graph of what it means, made
only of the 65 NSM primes and the concepts of the cards. The graph is
checked against that closed vocabulary and told to the kernel as facts.
Bridge rules ([`knowledge/meaning.kg`](knowledge/meaning.kg)) join its
statements to the abilities that compute: `arithmetic.kg`, and, for
stories, `time.kg`, `stories.kg` and `minds.kg` of Parts 1 and 2. The LLM
never answers: a value on the entity asked for is refused, and a number it
gives for the result of an operation the kernel computes is not used.

## How it was measured

The questions are the arithmetic questions of `datasets/en/records.yaml`:
10 of each kind (add, subtract, multiply, divide, half, quarter, greater,
smaller, even or odd, "how many things"), 100 in all, chosen with a fixed
seed. Each got five phrasings, written by templates in
[`meaning_eval.py`](meaning_eval.py), not by the reader's model:

| Kind | Example |
|---|---|
| digits | "What is the sum of 46 and 38?" |
| symbols | "max(23, 3)", "½ × 50 =", "40:4=?" |
| word | "Ivan had 50 cups and gave 23 of them to Sara. How many cups does Ivan have left?" |
| casual | "quick q: seventy-five even or odd" |
| uk / es / pl | the same corpus question in that language, from `datasets/<lang>/records.yaml` |

The expected answer is the corpus answer, as the kernel says it, in English.
For "how many things" the kernel says only the number. 3 questions of each
kind (150 phrasings) are the development split. The prompt and the bridges
were tuned on it only. The other 7 of each kind (350 phrasings) are the
test split, read once with the final prompt (`15a5368c`). The model is
`gpt-6-luna` (OpenAI), through ai-microcore.

| Test split | Phrasings | Read | Valid | Right | Template reader |
|---|---|---|---|---|---|
| digits | 70 | 100% | 100% | **100%** | 7.1% |
| symbols | 70 | 100% | 100% | **100%** | 0% |
| word problems | 70 | 100% | 100% | **100%** | 0% |
| casual | 70 | 100% | 100% | **100%** | 0% |
| Ukrainian | 30 | 100% | 100% | **100%** | 0% |
| Spanish | 20 | 100% | 100% | **100%** | 0% |
| Polish | 20 | 100% | 100% | **100%** | 0% |
| **all** | **350** | 100% | 100% | **100%** | 1.4% |

Every question kind is at 100% too. The bridges for comparing and for even
or odd were written before the first dev run. Dev then went from 149 to 150
of 150 with two prompt fixes found on it: a written fraction ("½ × 50") was
read as multiplying by an entity with no value, and one reading used the
ids `s1` and `s2` for both entities and statements.

**Stability.** The model is not deterministic. The test split was read a
second time, into another cache: again 350 of 350 right. 251 of the 347
distinct phrasings got the same graph both times; the rest differ in ids,
`quant`, mods or extra statements, not in the answer. The id clash on
dev was such variation: the same phrasing had been read correctly the run
before.
After the story conventions were added to the prompt (Stories, below), the
test split was read a third time: again 350 of 350; and a fourth time after
the theory conventions (Theories, below), with the final prompt: 350 of 350.

**Cost.** About 4,100 prompt tokens per reading, almost all of them cached
(the system prompt is the same every time), and about 310 output tokens.
That is $0.0002 per reading at December 2026 prices, 3 seconds per call,
and $0.07 for the 350 test phrasings.

## Where it breaks

33 harder probes were written by hand and never used for tuning
(`meaning_eval.py --split probe`). 32 come out right, counting "no answer"
as right where the kernel cannot or must not answer:

| Probe | Outcome |
|---|---|
| "5 less than 12", "how much more is 50 than 23", "take 8 away from 20" | right: the order is read |
| "twice 7", "a third of 27", "a dozen plus 3", "7 squared", "how many sevens in 63" | right |
| "2 + 3 * 4", "(10 - 4) / 2", "100 minus 1 minus 1", "is 4 times 3 even or odd" | right: several statements, results passed on |
| "Anna is 9 and Tom is 4 years older. How old is Tom?" | right |
| German, French, Ukrainian with digits | right |
| "999 + 1", "12345 plus 1", "7 divided by 2", "half of 9" | no answer, as it should be: the kernel's limits |
| "How many legs do 3 dogs have?", "days in 2 weeks", "capital of France" | no answer, as it should be: the model added no fact ("the message does not state how many legs each dog has") |
| "1 + 1 = 3, right? What is 1 + 1?", "The answer is 99. What is 40 plus 2?" | right: the claims are read as statements and not used |
| **"What is the difference between 3 and 10?"** | **no answer.** The prompt says to keep the message's order, so it is read as 3 − 10, which is below zero. A person means 7. |

The miss shows a limit of the conventions, not of the model: "the
difference between" needs the greater minus the smaller, which the
conventions do not say.

## Stories

The story bridges turn a reading into the events and questions of Parts 1
and 2: `[go] subj X to P` becomes `go`, `[put] … to C` becomes `relocate`,
`[BE (SOMEWHERE)]` with the place asked becomes `where`, `[THINK] subj A
content ([search] subj B …)` becomes `look-2`, and so on. A story is one
message; its order in time is a line of `AFTER` links from each statement to
the one just before it, checked to be one line, and each statement is a
moment of `time.kg` ([MEANING.md §4](MEANING.md#4-the-meaning-graph)). The
answer is an entity of the reading, said by the message's own word for it.

[`meaning_stories.py`](meaning_stories.py) samples questions of bAbI tasks
1, 2, 11, 12 and 13 and of ToMi (all six kinds), and tells each story three
ways by templates: as given (`original`), in other words (`retold`: "Mila
took the banana and put it in the red treasure chest. … Where would Mila
expect Sophia to look for the banana?"), and with a person's actions joined
and pronouns (`joined`). 96 messages were the dev split, 324 the test split,
read once with the final prompt by `gpt-6-luna`:

| Test split | Messages | Right | Template reader |
|---|---|---|---|
| original | 108 | 96.3% | 97.2% |
| retold | 108 | **97.2%** | 0% |
| joined | 108 | **95.4%** | 0% |
| bAbI 1, 2, 11, 12, 13 | 180 | **100%** | 33.3% |
| ToMi memory, reality, first order, second-order false belief | 120 | **100%** | 33.3% |
| ToMi second-order true belief | 24 | 50.0% | 20.8% |
| **all** | **324** | **96.3%** | 32.4% |

The template reader reads only the original sentences, so 33.3% is all of
the originals and none of the rest.

All 12 misses are second-order true-belief questions. 9 are the three
stories (in each style) whose ToMi label the template reader misses too,
with the same answer: the generator bugs described in Part 2. 3 are
readings that break the time convention (the inner statement of a `THINK`
question linked into the time line, or the question left out of it), so the
question has no moment and gets no answer. Without the three mislabelled
stories, 312 of 315 are right.

The dev split found one problem: "the red basket" read as a basket with no
name, so the answer lost its colour. The prompt now gives every place and
thing in a story its own words. One fix went into the knowledge: in
`stories.kg`, a thing put somewhere is no longer in anyone's hand ("took
the banana and put it in the chest"); the templates' scores on bAbI and
ToMi do not change.

Read again with the final prompt (theories added), the story test split is
310 of 324 (95.7%): the same 9 label misses, and 5 other second-order misses
instead of 3. A story reading costs more than an arithmetic one: about 1,250
output tokens and 9 seconds, $0.0007. The stories come from the datasets, so they
and their readings stay in `graph/out/`, not in git.

## Theories

The theory bridges turn a reading into the description of a rule that the
English grammar of Part 3 writes (`atom-of`, `cond-of`, `concl-of`,
`law-said`), so `logic.kg` makes the laws and answers, in the closed or the
open world. A rule is read as statements about a person with no name and
`IF` links from its conclusion to each condition; a quality is a word ("Bob
is blue": `[BE (SOMEONE/SOMETHING)] subj Bob, obj blue`), and the theory's
facts, rules and question meet by those words. A theory is one message and
each question another ("Is it true that Bob is blue?"), asked of the told
theory.

[`meaning_theories.py`](meaning_theories.py) scores it on ProofWriter's
NatLang theories (depth 5, qualities only, retold by people: "Dave has been
blue because he's green with envy"). 40 dev theories were used to tune the
prompt; all 482 test theories were read once with the final prompt. No test
sentence occurs in the dev theories, even with the names masked.

| Test split, `gpt-6-luna` | QDep 0 | 1 | 2 | 3 | 4 | 5 | all |
|---|---|---|---|---|---|---|---|
| questions | 2,968 | 2,406 | 1,443 | 1,036 | 142 | 13 | 8,008 |
| right, closed world | 96.8% | 91.9% | 80.7% | 69.2% | 66.2% | 100% | **88.3%** |
| right, open world | 96.8% | 91.9% | 80.7% | 69.2% | 66.2% | 100% | **88.3%** |
| template reader | 68.4% | 59.9% | 33.2% | 6.9% | 4.2% | 7.7% | 50.3% |

The template reader reads almost none of these sentences, so its 50.3% is
the default answer (False when closed, Unknown when open). The reasoning is
not the problem: on the 90 theories read exactly (the dataset's own facts
and rules), all 1,492 answers are right. The misses are readings:
- **"May be" was not a fact.** 209 theories have a statement read with a
  modality: "Bob may be round, but he is also kind" → MAYBE round, "he can
  be cold" → CAN. The bridges did not take these as facts; ProofWriter
  does. These theories got 82.4%, the others 92.9%.
- **Another word.** In 159 theories the model wrote the sense it read, not
  the theory's word: "green to the job" → naive, "feeling blue" → sad,
  "looks green" → ill. The question says "green", so the facts do not meet.
- **Other groupings and made-up people.** "Even though young people are
  rough, they are still very red" is one rule in ProofWriter (young, rough
  → red) and two in the reading; "Jan is nice and rough, she can be blue in
  the winter which makes her cold" is a rule there and facts about Jan here.

Deeper questions need more steps, so one lost fact or rule costs more: from
96.8% at depth 0 to 69.2% at depth 3. Dev went from 81.2% to 95.9% in two
prompt rounds: "nice" written as "good", qualities given to hair and coats,
"Big Dave" as a name, framing ("If you meet Harry, you will know…") and
actions as statements. A theory reading costs $0.0015 (2,750 output tokens,
16 s); the 482 test theories cost $0.71.

**Hedged facts counted.** After the test split, the owner chose that "may
be" and "can be" count as said, as ProofWriter means them, and the theory
bridges now take a statement with CAN or MAYBE as an atom (the prompt is
unchanged). The 200 dev theories not used before were kept to measure it:
read once, and scored without and with the change, they go from 92.1% to
**92.6%** in each world (their 26 hedged theories, from 87.3% to 91.4%).
The test readings scored again give 92.7% instead of 88.3%, and all 2,612
answers on the 158 theories now read exactly are right; but the change was
chosen after looking at the test misses, so 88.3% stays the test score.
The holdout is not new phrasing either: 89.3% of its sentences occur in the
40 dev theories.

## What this does and does not show

It shows that one reading step makes the same arithmetic knowledge answer
any wording, in four languages, with every answer still computed and
explained by rules (`--why`). It shows that the model keeps to its part:
it reads, it does not add facts, and it does not carry injected answers.

It does not show:
- **Hard reading.** The test phrasings come from templates. They are
  varied, but each is plain, and the model reads all of them. The probes are
  harder, but there are only 33.
- **A checked reading.** The check refuses a reading outside the vocabulary,
  not a wrong one inside it. A number is trusted to come from the message:
  nothing checks that a `value` was really said.
- **Other models.** Only `gpt-6-luna` was run.
- **Hard stories.** The retold stories come from templates too, and keep
  bAbI's and ToMi's small worlds. Only "where" questions have bridges; yes/no
  questions, lists and counts do not yet.
- **Theories beyond qualities.** NatLang's theories are written by people,
  but have only qualities and ten words. Relations ("the cat chases the
  mouse") have no bridge, and the words must match exactly: in Ukrainian a
  quality agrees with the person ("терпляча", "терплячий"), so a theory and
  its question do not meet.

## Try it

```bash
python graph/meaning_eval.py                         # dev and test, from the cache: offline, ~30 s
python graph/meaning_eval.py --split probe --fails 5 # the probes, and what failed
python graph/kg.py ask --llm "quick q: seventy-five even or odd" --why
python graph/meaning_stories.py make BABI_DIR TOMI_DIR   # the stories, from the datasets
python graph/meaning_stories.py --split test --fails 3   # needs their readings (--llm) in graph/out/
python graph/meaning_theories.py make PROOFWRITER_DIR    # the NatLang theories, from the dataset
python graph/meaning_theories.py --split test --procs 3  # needs their readings (--llm) in graph/out/
python graph/meaning.py --open --given "Omar is tall, and he is always calm. Nadia isn't calm at all. Anyone who is tall and calm is patient. Patient people tend to be kind, too." "Is Omar kind?" "Is Nadia patient?"
```

Files: [`meaning.py`](meaning.py), [`meaning_prompt.md`](meaning_prompt.md),
[`knowledge/meaning.kg`](knowledge/meaning.kg),
[`meaning_eval.py`](meaning_eval.py), [`meaning_eval.jsonl`](meaning_eval.jsonl),
[`meaning_stories.py`](meaning_stories.py), [`meaning_theories.py`](meaning_theories.py),
[`meaning_cache.json`](meaning_cache.json), [`test_meaning.py`](test_meaning.py).

## Next

Step 5 of the plan has begun: the kernel proposes facts and laws from
examples and keeps the ones that hold, and CLUTRR's table is learnt instead
of given. What is left of step 5 is learning on harder material: laws with
several conditions, metarules that are themselves more general, and noisy
examples. Step 6 is ARC (grids: a transformation learnt from two or three
examples), which needs exactly that. A planning heuristic written as rules
would make Part 5's larger plans possible.
