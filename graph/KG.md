# The .kg language

Everything [`kg.py`](kg.py) can do comes from `.kg` files: facts, rules and
sentence patterns. This page shows the language by examples. Each example
runs as shown: save it as a file and pass it with `--with`.

1. [Facts and rules](#1-facts-and-rules)
2. [Questions and answers](#2-questions-and-answers)
3. [Negation, and changing one's mind](#3-negation-and-changing-ones-mind)
4. [Stories: sentences in time](#4-stories-sentences-in-time)
5. [New nodes](#5-new-nodes)
6. [Weights and soft rules](#6-weights-and-soft-rules)
7. [Contexts](#7-contexts)
8. [A grammar: phrase templates](#8-a-grammar-phrase-templates)
9. [Rules as facts: laws](#9-rules-as-facts-laws)
10. [Trials: what if?](#10-trials-what-if)
11. [Plans: actions and a search](#11-plans-actions-and-a-search)
12. [Induction: learning from examples](#12-induction-learning-from-examples)
13. [Adding an ability](#13-adding-an-ability)
14. [Looking inside](#14-looking-inside)

## 1. Facts and rules

```
# family.kg: who is whose grandparent
facts parent: tom anna | anna ben | anna eve

rule grandparent:
  if   parent ?x ?y
       parent ?y ?z
  then grandparent ?x ?z
```

- `fact p a b` is one fact. `facts p: a b | c d` is several facts of one
  predicate. `chain next: 1 2 3` means `next 1 2` and `next 2 3`.
- A rule has conditions (`if`) and conclusions (`then`). `?x` is a
  variable, bound to the same thing wherever it appears in the rule.
- The kernel adds conclusions until nothing new follows (forward chaining
  to a fixpoint), and remembers which rule gave each fact and from which
  facts.
- `same ?a ?b` and `differ ?a ?b` compare two bound values.
- `#` starts a comment.

## 2. Questions and answers

A question is read by an `ask` template. It becomes a node (`?q`) with a
goal fact. The answer is whatever rules `say` about that node:

```
rule answer-grandparent:
  if   grandparent-of ?q ?z
       grandparent ?x ?z
  then say ?q 1 ?x

ask "Who is a grandparent of {z:id}?" => grandparent-of z
```

```
$ python graph/kg.py ask "Who is a grandparent of ben?" --with family.kg
Tom.
$ python graph/kg.py ask "Who is a grandparent of tom?" --with family.kg
(no answer: no template reads it, or the knowledge says nothing)
```

- `say ?q 1 ?x`, `say ?q 2 ?y`, … are the parts of the answer, in order.
  If two different things are said at one place, there is no answer: an
  unclear answer is not given.
- `| as-is` keeps the answer as it is. Otherwise its first letter is made
  upper case and a period is added.
- `| set` says every thing said at one place, sorted (used for "which facts
  would…" questions).

Placeholders in a template:

| Placeholder | Reads | Becomes |
|---|---|---|
| `{x:id}` | one word | a node: `ben` |
| `{x:name}` | several words as one thing | a node: "bald eagle" → `bald-eagle` |
| `{x:word}`, `{x:words}`, `{x:chars}` | a word, words, characters | a row of tokens (`first`, `next`, `last`, `sym`), for rules that work symbol by symbol |
| `{v:lemma}` | a word the knowledge lists, where `lemma` is any predicate with facts | a node; any other word does not match |
| `{c:clause}` | a phrase, where `clause` is a phrase category (§8) | a node, with what its pattern says of it |
| `[a\|b\|]` | one of these words, or none | — |

Templates are tried in file order, and files load in alphabetical order,
then `--with` files. The first template that reads a sentence wins. A file
loaded later cannot take a sentence that an earlier template already reads.
For example, "Felix is a cat." is read by `english_stories.kg` as a story
sentence.

## 3. Negation, and changing one's mind

`not p ...` holds when `p ...` does not follow. A rule with `not` waits until
everything that could conclude `p` has been concluded (stratified
negation), so the answer does not depend on the order of the rules.

```
# cats.kg: a cat that is not asleep is hungry
read "{x:id} purrs." => purrs $t x
read "{x:id} falls asleep." => sleeps $t x

rule hungry:
  if   purrs ?t ?x
       not asleep ?x
  then hungry ?x
rule asleep:
  if   sleeps ?t ?x
  then asleep ?x

rule answer-yes:
  if   hungry-q ?q ?x
       hungry ?x
  then say ?q 1 yes
rule answer-no:
  if   hungry-q ?q ?x
       not hungry ?x
  then say ?q 1 no

ask "Is {x:id} hungry?" => hungry-q x | as-is
```

```
$ python graph/kg.py story "Felix purrs. Is Felix hungry? Felix falls asleep. Is Felix hungry?" --with cats.kg
Is Felix hungry?  ->  yes
Is Felix hungry?  ->  no
```

"Felix is hungry" rested on "Felix is not asleep". When "Felix falls
asleep" is told, the kernel sees that a conclusion rested on the absence of
that fact. It thinks everything over again, and withdraws what no longer
follows (`store.revised` lists it, with the rule that had concluded it).

Whether a `not` must wait for a rule is decided by pattern, not by predicate
name. `not so ?x is blue` waits for rules that conclude `so ?y is blue` or
`so ?y is ?c`, not for those that conclude `so ?y is green`. A rule whose
conclusion rests on its own absence ("if X is not red then X is red") has no
reading, and the kernel refuses it.

## 4. Stories: sentences in time

`read` templates read the sentences of a story (`KG.hear`, or
`kg.py story`). Each sentence is a new moment, `$t`, linked to the one
before by `step ?t0 ?t`. Rules then say what is true after each moment.
This is the core of [`time.kg`](knowledge/time.kg):

```
rule stay:                      # what nothing changed stays as it was
  if   step ?t0 ?t
       at ?t0 ?x ?p
       not moved ?t ?x
  then at ?t ?x ?p
```

```
$ python graph/kg.py story "Mary went to the kitchen. Mary picked up the milk. Mary went to the garden. Where is the milk?"
Where is the milk?  ->  garden
```

A question in the story (a sentence ending in "?") is answered as of that
moment.

## 5. New nodes

`new ?m` in a conclusion makes a fresh node: one per distinct binding of the
conclusion's other variables.

```
facts met: ann bob | bob cid
rule meeting:
  if   met ?a ?b
  then new ?m
       meeting ?m ?a ?b
```

This gives two meetings, `meeting n1 bob cid` and `meeting n2 ann bob`.
Rules use new nodes for numbers being built, for minds, and for
hypotheses. `make p ?m ...` lines describe what a new node is; they are
skipped when the node already existed.

## 6. Weights and soft rules

A fact can be believed in part (`@0.8`), and a rule can be uncertain
(`(0.5)`). A conclusion gets the rule's weight times the weights of the
facts it used. When something follows in several ways, the best way wins.

```
fact cloudy today @0.8
rule rain (0.5):
  if   cloudy ?d
  then rain ?d                  # 0.4
rule wet:
  if   rain ?d
  then wet ?d @0.9              # 0.36: a conclusion's own factor
```

A **soft rule** (`min`) matches in part. Each `part` has a weight. The
score is the share of part weight found, and the rule concludes when the
score reaches `min`:

```
facts has: tweety feathers | tweety beak | tweety wings | robin feathers | robin wings | rex beak
facts thing: tweety | robin | rex
rule bird-like min 0.6:
  if   thing ?x
  part 2.0
       has ?x feathers
  part 1.0
       has ?x beak
  part 1.0
       has ?x wings
  then bird-like ?x
```

Results: tweety 1.0, robin 0.75, and nothing for rex (0.25). The concept
cards are soft rules of this kind (`cards.kg`). They also use these keywords:
- `maybe`: an optional block inside a part;
- `prefer`: binds a variable first, if it can;
- `reuse`: an existing node instead of a new one;
- `need`: a variable that must be bound;
- `gate`: the score decides *whether* the rule concludes, not how strongly.

The docstring of `kg.py` has each of them.

## 7. Contexts

Every fact holds in a context, by default `world`. Rules hold in every
context. A context can see its parent: `fact context dream world` makes
`dream` see everything the world holds, now and later. Nothing in `dream`
goes back to the world.

```
fact raining
fact context dream world
fact in dream flies tom
rule wet-if-rain:
  if   raining
  then wet
rule happy-if-flying:
  if   flies ?x
  then happy ?x
```

Here `wet` holds in both the world and the dream. `happy tom` holds only
in the dream.

- A condition or conclusion can name a context: `in ?m at ?t ?x ?p`. This
  is how [`minds.kg`](knowledge/minds.kg) puts what a person saw into that
  person's mind.
- A conclusion put into another context arrives at the end of the
  reasoning round. That context thinks it over in the next round.
- `same ?@ world` restricts a rule to one context (`?@` is the context the
  rule is applied in).

## 8. A grammar: phrase templates

Flat templates cannot read nested sentences ("If A and B then C", "big, red
and round things"). A `phrase` template reads a part of a sentence into a
node. `$` is that node, and a slot `{x:category}` is read by the templates
of that category:

```
phrase qual    "not [a |an |]{w:id}"      => quality $ w ; negated $
phrase qual    "[a |an |]{w:id}"          => quality $ w
phrase quals   "{i:qual}, {r:quals}"      => item $ i ; rest $ r
phrase quals   "{i:qual} and {r:quals}"   => item $ i ; rest $ r
phrase quals   "{i:qual}"                 => item $ i
phrase clause  "{s:subj} [is|are] {q:quals}"  => clause $ ; subject $ s ; quals $ q
read "If {c:clauses} then {d:clauses}." => law-said $t ; law-when $t c ; law-so $t d
```

How a phrase is read:
- The templates of a category are tried in file order, each at every cut
  of the text, shortest first.
- So particular templates go first (`"not …"` before a bare word), and a
  list goes before a single item.
- A slot such as `{v:lemma}` reads only words the lexicon lists. That keeps
  "the bald" from being read as a name with "eagle sees" as its verb.

[`english_theories.kg`](knowledge/english_theories.kg) is the full grammar
for ProofWriter's rules, in 44 lines.

## 9. Rules as facts: laws

A rule can itself be described by facts. When it is, the kernel turns the
description into a rule (`KG.laws`). This is how rules told in sentences
become rules: the grammar reads the sentence into phrase nodes, and
[`logic.kg`](knowledge/logic.kg) describes the rule they say.

```
# "every cat is an animal", as facts
fact law l1
fact law-if l1 a1
fact atom a1 cat
fact arg a1 1 v
fact law-then l1 a2
fact atom a2 animal
fact arg a2 1 v
fact var v
fact cat felix
```

| Fact | Says |
|---|---|
| `law ?l` | ?l is a rule, complete: learn it |
| `law-if ?l ?a`, `law-then ?l ?a` | ?a is a condition, a conclusion |
| `atom ?a ?pred`, `arg ?a ?i ?x` | what ?a says: `?pred` with ?x at place ?i (1, 2, …) |
| `no ?a` | the condition must not hold |
| `var ?x` | ?x stands for anything (the same thing throughout the rule) |

With this file loaded, `animal felix` follows, and its reason is the rule
`law:l1`. When the law came from a sentence, explanations quote the
sentence.

A law is learnt only when the data says it is complete (`law ?l`). It is
refused if a variable in a conclusion or in a `not` is bound by no positive
condition. `store.bad_laws` lists the refused ones. The kernel does not
care whether a description came from a sentence or from another rule. Rules
that write rules (learning) use the same path.

## 10. Trials: what if?

A trial asks: if this were so, would that follow? The kernel tries it in a
throwaway copy of the store, and reports only the verdict:

```
fact trial h1
fact trial-adds h1 cat rex          # suppose: cat rex
fact trial-asks h1 animal rex       # would animal rex follow?
```

`trial-holds h1` is then added. `animal rex` itself is not, because the
supposition is never believed. `trial-forbids ?h ...` adds a fact that must
*not* follow, such as a contradiction.

Trials run after everything else has been thought through, so no `not` may
rest on a verdict. Abduction in [`logic.kg`](knowledge/logic.kg) works this
way. It reasons backward over the laws to propose candidate facts, then
tries each one:

```
$ python graph/proofwriter.py --open --theory "Fiona is round. Smart, round things are nice. \
      Red things are nice. If something is red and nice then it is cold." \
      --ask "What one fact would make it true that Fiona is nice?"
What one fact would make it true that Fiona is nice?  ->  so fiona is red, so fiona is smart
```

## 11. Plans: actions and a search

An action is described by what it needs, what it adds and what it drops,
with atoms described as for laws. A plan asks for steps that make a goal
hold:

| Fact | Says |
|---|---|
| `act ?a` | ?a is an action; its name is said in a plan |
| `act-param ?a ?k ?v` | it acts on ?v (a `var` node), at place ?k |
| `act-needs ?a ?atom` | what must hold before (`no ?atom`: what must not) |
| `act-adds ?a ?atom`, `act-drops ?a ?atom` | what holds after, what holds no more |
| `plan ?p`, `plan-goal ?p ?atom` | ?p asks for a plan; what must hold at the end |

The state is the facts of the predicates that some action adds or drops.
The kernel searches breadth-first from the store's state, and never twice
from the same state, so the plan it finds is a shortest one. It adds
`plan-found ?p` and the steps, and an answer that says ?p says its steps.
If no reachable state has the goal, it adds `plan-none ?p` instead. Like
trials, plans come after everything else, so no `not` may rest on one.

[`planning.kg`](knowledge/planning.kg) reads actions told in sentences
into such descriptions ([`english_planning.kg`](knowledge/english_planning.kg)
has the English):

```
$ python graph/kg.py story "To perform Press action, the following facts need to be true: Dark, Switch object. \
      Once Press action is performed the following facts will be true: Light. \
      Once Press action is performed the following facts will be false: Dark. \
      To perform Open action, the following facts need to be true: Light, Shut object. \
      Once Open action is performed the following facts will be true: Open object. \
      Once Open action is performed the following facts will be false: Shut object. \
      As initial conditions I have that, dark, switch object w and shut object d. \
      My goal is to have that open object d. What is my plan?"
What is my plan?  ->  press w, open d
```

## 12. Induction: learning from examples

An example is a story, a question and the answer the question should get.
Learning finds facts or laws that make the examples answered. Rules propose
them, and the examples decide which to keep:

| Fact | Says |
|---|---|
| `expect ?q ?x` | question ?q should get the answer ?x (told only while learning) |
| `hyp ?h` | a hypothesis: ?h is described as an atom (a fact to add), or as a law (`law-if`, `law-then`, as in section 9, without `law ?h`) |

A rule that writes `hyp` is a **metarule**. It looks at an unanswered
example with the expected answer in view, and proposes what would answer
it. `KG.learn` (or `kg.py learn`) works in rounds:
1. It runs every example and collects the hypotheses the unanswered ones
   propose.
2. It takes the one proposed by the most examples (at least `--min`, 2 by
   default).
3. It tries that hypothesis on all the examples. If more get their answer
   with it than lose it, the hypothesis is kept; otherwise it is refused.
   Then the next round starts.

Answers are always checked without `expect`, so no rule can answer from
the expectation. An example can expect no answer (`=> -`). That is how a
hypothesis that would say too much gets refused.

[`kinship.kg`](knowledge/kinship.kg) has a metarule for how two family links
combine. With the table it is given forgotten, six stories are enough to
learn the part of the table they need:

```
$ cat graph/scenarios/learning/two_links.txt
Ann is Tom's daughter. Bob is Ann's son. Who is Bob to Tom? => grandson
Joe is Sue's son. Kim is Joe's daughter. Who is Kim to Sue? => granddaughter
...
$ python graph/kg.py learn graph/scenarios/learning/two_links.txt --forget compose
fact compose child child grandchild   # proposed by 2, answers 4 more, 0 fewer
fact compose sibling child nephew   # proposed by 2, answers 2 more, 0 fewer
```

Four stories get their answer from the first fact. Two of them are a
grandfather and a grandmother, reached by turning the links around
(`inverse`). The output is a `.kg` text, so what was learnt can be read,
saved and loaded like any knowledge. A metarule can also propose a law; then
the output is a rule. [`test_learning.py`](test_learning.py) learns "whatever
is red is nice" from three examples, and refuses a law that would break as
many examples as it mends.

## 13. Adding an ability

1. Write a `.kg` file with the facts, rules and templates.
2. Try it: `python graph/kg.py ask "…" --with my.kg`, or
   `python graph/kg.py story "…" "question" --with my.kg`.
3. Check it adds and does not break: `test_kg.py` asks each
   `knowledge_more` file's questions without it (no answer) and with it (the
   right answer). It also checks that all files together leave the old
   answers unchanged.
4. When it belongs to everything, move it to `knowledge/`.

For example, [`knowledge_more/backwards.kg`](knowledge_more/backwards.kg)
adds "Write hello backwards." → `olleh` with one template and one rule, on
top of the row rewriting in [`rows.kg`](knowledge/rows.kg).

Keep the language out of the meaning. Templates for English go in an
`english_*.kg` file, and the rules they feed are language-neutral (see
[`stories.kg`](knowledge/stories.kg) and
[`english_stories.kg`](knowledge/english_stories.kg)).

An ability can also be reached from questions in free English. An LLM reads
them into a meaning graph of primes and concepts, and a *bridge* rule in
[`meaning.kg`](knowledge/meaning.kg) joins the graph's statement to the
goal your rules read. See [MEANING.md §6](MEANING.md#6-bridges-from-meaning-to-computing).

## 14. Looking inside

```bash
python graph/kg.py ask "What is seventy-four plus nineteen?" --why     # the facts and rules behind it
python graph/kg.py story "Felix purrs. Is Felix hungry?" --with cats.kg --why
python graph/kg.py stats                                                # files, facts, rules, strata
```

From Python:

```python
import kg
k = kg.KG()                               # knowledge/*.kg, thought through
s = k.story()                             # a story of one's own
k.hear(s, "Mary went to the kitchen.")    # "" read; None not read; an answer for a question
k.ask("Where is Mary?", s)                # 'kitchen'
k.withdraw(s, "go", ...)                  # take a told fact back; returns what was withdrawn
s.why[("at", ("world", "time1", "mary", "kitchen"))]   # (rule, facts it used)
```
