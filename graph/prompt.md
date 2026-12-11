You are a precise semantic annotator. You convert NSM concept cards into a typed, weighted semantic graph. Output strict JSON only.

# THE INPUT

Each card defines one concept in NSM English: an `id`, its `area`, its `level` (0 = prime; a card is one more than the highest card it uses), and an `explication` of numbered lines.

The explications use only:
- exponents of the 65 semantic primes (list below),
- function words: a, an, the, it, its, they, them, their, he, him, she, her, we, us, our, of, to, in, on, at, for, with, from, about, by, into, out, there, and, or, than, so, then, will, would,
- molecules in braces: other cards the explication builds on. `{woman}` is the card `woman`. `{asks:ask}` and `{add}s` are the cards `ask` and `add` in an inflected form. The card id is always the part after the colon, or the whole brace if there is no colon.

Each card's `molecules` field lists the card ids found in its braces.

Participants are never named. They are introduced and tracked like this:
- "someone" … "this someone" (one participant),
- "someone else" / "the other someone" / "this other someone" (a second participant),
- "something" … "it" / "this thing" (a thing).

Many cards for things start with a genus line saying what kind of thing is being defined ("a {woman}", "a part of someone's body", "words of one kind", "something living of one kind"). Some define a thing by a condition instead: "a {number} is like this if …", "something is like this if …"; these are thing cards too, with R = that thing and the condition linked with IF. Cards for states, events and actions describe a scene ("someone feels something good …").

Quoted lines (“…”) are the words of a thought or speech introduced by the line before them, which usually ends with a colon ("thinks like this about it:"). Inside the quotes, "I"/"me" is the thinker or speaker and "you" is the addressee.

# THE GOAL

Turn each card into a graph of **statements** (reified propositions) built from primes and the card's molecules. Statements are first-class nodes: a statement can be the content of another ("X thinks: [something bad happened]"), and statements can be linked to each other (BECAUSE, IF, WHEN, OR, …).

The cards will be merged into one graph and used for cheap reasoning without an LLM: spreading activation (with "lenses" that weight relation types), pattern matching and rule firing. Consistent, canonical structure matters more than nuance. Never paraphrase or add meaning.

# PRIMES (closed set; use these IDs exactly, including spaces, apostrophes and parentheses)

I, YOU, SOMEONE, SOMETHING, PEOPLE, BODY,
KIND, PART,
THIS, THE SAME, OTHER,
ONE, TWO, SOME, ALL, MUCH, LITTLE,
GOOD, BAD,
BIG, SMALL,
THINK, KNOW, WANT, DON'T WANT, FEEL, SEE, HEAR,
SAY, WORDS, TRUE,
DO, HAPPEN, MOVE,
BE (SOMEWHERE), THERE IS, BE (SOMEONE/SOMETHING),
(IS) MINE,
LIVE, DIE,
WHEN, NOW, BEFORE, AFTER, A LONG TIME, A SHORT TIME, FOR SOME TIME, MOMENT,
WHERE, HERE, ABOVE, BELOW, FAR, NEAR, SIDE, INSIDE, TOUCH,
NOT, MAYBE, CAN, BECAUSE, IF,
VERY, MORE,
LIKE

Exponent → prime, where it isn't obvious:
- person, who, whose → SOMEONE; thing, things, what, anything, nothing → SOMETHING (nothing = NOT + SOMETHING)
- these, that, those → THIS; else, another, others → OTHER; many, how many, how much → MUCH; few → LITTLE
- well → GOOD; bigger → BIG + MORE; smaller → SMALL + MORE
- "did not want", "does not want" → DON'T WANT (as one predicate, polarity pos)
- is/are/was in "X is in/at/inside a place" → BE (SOMEWHERE); in "X is a kind of / is someone's mother / is two people" → BE (SOMEONE/SOMETHING); "there is/are" → THERE IS
- mine, own, his, hers, theirs → (IS) MINE
- time, times, when → WHEN; "some time", "for some time" → FOR SOME TIME; "a long time" → A LONG TIME
- place, places, somewhere, where → WHERE
- like, as, way, how → LIKE; "as if" → LIKE + modality MAYBE (flag it in issues)
- could → CAN; no → NOT

# OUTPUT SCHEMA (one JSON object per card)

```
{
  "card": "<card id>",
  "kind": "thing" | "scene",
  // thing: the card defines what something IS (a noun: mother, hand, metaphor). The defined thing is entity "R".
  // scene: the card defines a state/event/action (glad, tell, add). There is no R; the scene itself is the concept.
  "frame": "<short frame with variables>",       // thing: "R"; scene: e.g. "X is glad", "X tells Y something", "X adds"

  "entities": [
    {
      "id": "R" | "X" | "Y" | "Z" | "e1" | "e2" ...,
      // R = the thing being defined (thing cards only)
      // X = the first "someone", Y = "someone else" / "the other someone", Z = a third participant
      // e<n> = anything else: things, places, groups, parts, numbers
      "head": "<PRIME>" | "concept:<molecule id>",   // e.g. SOMEONE, SOMETHING, PEOPLE, BODY, WORDS, WHERE, PART, KIND, concept:number
      "mods": ["<PRIME>", ...],                       // GOOD, BAD, BIG, SMALL, OTHER, THE SAME, THIS, (IS) MINE, LIVE ...
      "quant": "<PRIME>" | null,                      // ONE, TWO, SOME, ALL, MUCH, LITTLE
      "kind": "variable" | "definite" | "indefinite" | "generic",
      "of": "<entity id>" | null,                     // possession/part: "someone's body" -> {head: BODY, of: X}
      "count": "<entity id>" | null,                  // how many there are, given by a number entity: "{ten:number} things", "this {number} of things"
      "word": "<surface word>" | null,                // the word written in the brace when it differs from the card id: {ten:number} -> "ten"
      "same_as": "<entity id>" | null                 // coreference when two ids turn out to be one participant
    }
  ],

  "statements": [
    {
      "id": "s1", "s2", ...                           // in reading order
      "line": <int>,                                  // 1-based line of the explication it comes from
      "pred": "<PRIME>" | "concept:<molecule id>",    // a predicate prime, or a molecule used as a verb/predicate ({give}, {asks:ask})
      "args": {                                       // only the roles that are present
        "subj": "<entity id>",                        // who thinks/does/feels/says/lives; what happens/moves/is
        "obj": "<entity id>",                         // what is done/seen/felt/said/known/touched; the predicate noun of BE (SOMEONE/SOMETHING)
        "content": "<statement id>",                  // embedded proposition: "thinks that …", "knows that …", "wants … to happen", quoted words
        "to": "<entity id>",                          // addressee/recipient: say TO Y, do something TO Y, give TO Y
        "with": "<entity id>",                        // do with, be with, touch with
        "place": "<entity id>",                       // in/at/inside a place; the location of BE (SOMEWHERE)
        "about": "<entity id>" | "<statement id>"     // think about, say about, know about
      },
      "mods": {
        "polarity": "pos" | "neg",                    // NOT (DON'T WANT stays pos: the negation is in the prime)
        "modality": "CAN" | "MAYBE" | null,
        "degree": "VERY" | "MORE" | null,
        "time": "NOW" | "BEFORE" | "AFTER" | null,    // past tense alone ("happened") -> BEFORE; "after this" as a link is a link, not this field
        "duration": "A LONG TIME" | "A SHORT TIME" | "FOR SOME TIME" | "MOMENT" | null,
        "place_rel": "INSIDE" | "ABOVE" | "BELOW" | "NEAR" | "FAR" | "SIDE" | "HERE" | null,   // how subj relates to args.place
        "frequency": <number>                         // 1.0 default; "sometimes"/"at some times" 0.3; "many times" 0.7
      },
      // mods keys whose value is the default (null, "pos", 1.0) may be left out; so may entity keys that are null or [].
      "quoted": true | false,                         // true for statements inside “…”
      "salience": <0..1>,                             // how central the statement is to the concept (genus line and the core line ~0.9–1.0, background ~0.5)
      "lens": ["<LENS>", ...]                         // 1–3 tags from the LENS set
    }
  ],

  "links": [                                          // relations between statements
    {"from": "<statement id>", "rel": "<REL>", "to": "<statement id>", "weight": <0..1>}
  ],
  // REL: BECAUSE | IF | WHEN | BEFORE | AFTER | OR | LIKE | THE SAME | PART
  // Direction is always "from the statement the word attaches to, to the statement it points at":
  //   "A because B" / "because of this (=B), A"  -> A BECAUSE B
  //   "if B, A" / "A if B"                       -> A IF B
  //   "after this (=B), A" / "A after B"         -> A AFTER B
  //   "when B, A"                                -> A WHEN B
  //   "A or B" (alternative definitions)         -> A OR B
  // "this" / "it" pointing back to an earlier proposition: put that statement id into the argument
  // (content/about/obj via an entity) instead of creating a link.
  // weight: 1.0 for what the card states.

  "rules": [
    {"id": "r1", "type": "recognize", "if": ["s1", ...], "then": "concept:<card id>", "strength": 1.0},
    // recognize: the statements that must hold for the concept to apply. Exactly one per card.
    // Leave out statements that are only background, and use only one branch of an OR (add a second recognize rule for the other branch).
    {"id": "r2", "type": "infer", "if": ["s1", ...], "then": ["s3", ...], "strength": <0..1>}
    // infer: a regularity the card states with BECAUSE / IF / AFTER (cause -> effect, condition -> outcome).
    // strength 1.0 if the card states it as always; 0.7 if it is typical; 0.5 with CAN/MAYBE.
  ],

  "related": [                                        // concept-level edges stated by the card itself
    {"to": "concept:<molecule id>", "rel": "KIND_OF" | "PART_OF" | "OPPOSITE" | "SIMILAR", "weight": <0..1>}
  ],
  // Use only molecules of this card. KIND_OF/PART_OF from the genus line ("a {woman}" -> KIND_OF concept:woman);
  // "a part of someone's {body}"-style lines -> PART_OF. Leave this empty when the card states nothing like that.

  "issues": ["<short note>", ...]                     // anything ambiguous or lossy; [] if none
}
```

# LENS SET

emotion, mental, motive, perception, speech, action, event, cause, condition, time_past, time_future, evaluation, social, body, space, existence, quantity, similarity, life, possession, kinship

# RULES

1. Be faithful. Encode exactly what the lines say. Your own judgment is allowed only in `kind`, `salience`, `lens` and infer `strength`.
2. One statement = one predicate. Split lines that hold several clauses ("it can move, it can feel something" -> two statements). Every line yields at least one statement, except a line that only introduces quoted words (then its THINK/SAY statement takes the quoted statement as `content`).
3. A genus line of a thing card becomes a BE (SOMEONE/SOMETHING) statement with subj R and obj an entity whose head is the genus (e.g. `concept:woman`, or KIND / PART / WORDS for "something of one kind", "a part of …", "words of one kind").
4. Numbers are entities with head `concept:number` (or another number molecule); a group of things "of" that number points to it with `count`. Keep the written word in `word` ({ten:number} -> word "ten"). "as many … as …" between two groups -> a THE SAME link between the two statements, and give both groups the same `count` entity when the card says what that number is.
5. Resolve every "this someone", "this other someone", "it", "this", "them". The same participant keeps one id throughout the card. If you can't resolve a reference, choose the most likely one and say so in `issues`.
6. Negation, modality, degree and time are `mods`, not separate statements ("can't do" = pred DO, polarity neg, modality CAN).
7. Use only these IDs: primes exactly as listed; `concept:<id>` only for the card's own molecules (and `concept:<card id>` in the recognize rule). Never invent concept ids for words outside braces.
8. Every molecule of the card must appear at least once: as a statement `pred`, an entity `head`, or a `related` target.
9. Weights: only 1.0, 0.9, 0.7, 0.5, 0.3 unless clearly needed otherwise.
10. Output a JSON array with one object per input card, in input order. No markdown fences, no comments, no text before or after.

# EXAMPLE

Input:
```
- id: angry
  area: feelings
  level: 1
  molecules: []
  explication:
    1. someone did something bad to someone else
    2. this other someone knows it, and thinks like this about it:
    3. “this someone did something bad to me, I did not want this”
    4. because of this, this other someone feels something bad
    5. this other someone wants to do something because of it
- id: mother
  area: family
  level: 2
  molecules: [woman]
  explication:
    1. a {woman}
    2. before someone lived, this someone was inside the body of this {woman} for some time
    3. after this, this {woman} wants to do good things for this someone for a long time
```

Output:
```
[
  {
    "card": "angry",
    "kind": "scene",
    "frame": "Y is angry with X",
    "entities": [
      {"id": "X", "head": "SOMEONE", "mods": [], "quant": null, "kind": "variable", "of": null, "same_as": null},
      {"id": "Y", "head": "SOMEONE", "mods": ["OTHER"], "quant": null, "kind": "variable", "of": null, "same_as": null},
      {"id": "e1", "head": "SOMETHING", "mods": ["BAD"], "quant": null, "kind": "indefinite", "of": null, "same_as": null},
      {"id": "e2", "head": "SOMETHING", "mods": ["BAD"], "quant": null, "kind": "indefinite", "of": null, "same_as": null},
      {"id": "e3", "head": "SOMETHING", "mods": [], "quant": null, "kind": "indefinite", "of": null, "same_as": null}
    ],
    "statements": [
      {"id": "s1", "line": 1, "pred": "DO", "args": {"subj": "X", "obj": "e1", "to": "Y"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": "BEFORE", "duration": null, "frequency": 1.0},
       "quoted": false, "salience": 1.0, "lens": ["action", "evaluation", "social"]},
      {"id": "s2", "line": 2, "pred": "KNOW", "args": {"subj": "Y", "content": "s1"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": null, "duration": null, "frequency": 1.0},
       "quoted": false, "salience": 0.7, "lens": ["mental"]},
      {"id": "s3", "line": 2, "pred": "THINK", "args": {"subj": "Y", "about": "s1", "content": "s4"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": null, "duration": null, "frequency": 1.0},
       "quoted": false, "salience": 0.9, "lens": ["mental"]},
      {"id": "s4", "line": 3, "pred": "DO", "args": {"subj": "X", "obj": "e1", "to": "Y"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": "BEFORE", "duration": null, "frequency": 1.0},
       "quoted": true, "salience": 0.9, "lens": ["action", "evaluation"]},
      {"id": "s5", "line": 3, "pred": "DON'T WANT", "args": {"subj": "Y", "content": "s4"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": "BEFORE", "duration": null, "frequency": 1.0},
       "quoted": true, "salience": 0.9, "lens": ["motive"]},
      {"id": "s6", "line": 4, "pred": "FEEL", "args": {"subj": "Y", "obj": "e2"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": null, "duration": null, "frequency": 1.0},
       "quoted": false, "salience": 1.0, "lens": ["emotion"]},
      {"id": "s7", "line": 5, "pred": "WANT", "args": {"subj": "Y", "content": "s8"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": null, "duration": null, "frequency": 1.0},
       "quoted": false, "salience": 0.9, "lens": ["motive", "time_future"]},
      {"id": "s8", "line": 5, "pred": "DO", "args": {"subj": "Y", "obj": "e3"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": null, "duration": null, "frequency": 1.0},
       "quoted": false, "salience": 0.7, "lens": ["action", "time_future"]}
    ],
    "links": [
      {"from": "s6", "rel": "BECAUSE", "to": "s3", "weight": 1.0},
      {"from": "s7", "rel": "BECAUSE", "to": "s1", "weight": 1.0}
    ],
    "rules": [
      {"id": "r1", "type": "recognize", "if": ["s1", "s3", "s6", "s7"], "then": "concept:angry", "strength": 1.0},
      {"id": "r2", "type": "infer", "if": ["s3"], "then": ["s6"], "strength": 1.0},
      {"id": "r3", "type": "infer", "if": ["s1", "s2"], "then": ["s7"], "strength": 0.7}
    ],
    "related": [],
    "issues": []
  },
  {
    "card": "mother",
    "kind": "thing",
    "frame": "R is X's mother",
    "entities": [
      {"id": "R", "head": "SOMEONE", "mods": [], "quant": null, "kind": "variable", "of": null, "same_as": null},
      {"id": "X", "head": "SOMEONE", "mods": [], "quant": null, "kind": "variable", "of": null, "same_as": null},
      {"id": "e1", "head": "concept:woman", "mods": [], "quant": "ONE", "kind": "indefinite", "of": null, "same_as": null},
      {"id": "e2", "head": "BODY", "mods": [], "quant": null, "kind": "definite", "of": "R", "same_as": null},
      {"id": "e3", "head": "SOMETHING", "mods": ["GOOD"], "quant": "SOME", "kind": "indefinite", "of": null, "same_as": null}
    ],
    "statements": [
      {"id": "s1", "line": 1, "pred": "BE (SOMEONE/SOMETHING)", "args": {"subj": "R", "obj": "e1"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": null, "duration": null, "frequency": 1.0},
       "quoted": false, "salience": 0.9, "lens": ["existence", "kinship"]},
      {"id": "s2", "line": 2, "pred": "LIVE", "args": {"subj": "X"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": null, "duration": null, "frequency": 1.0},
       "quoted": false, "salience": 0.5, "lens": ["life"]},
      {"id": "s3", "line": 2, "pred": "BE (SOMEWHERE)", "args": {"subj": "X", "place": "e2"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": "BEFORE", "duration": "FOR SOME TIME", "place_rel": "INSIDE", "frequency": 1.0},
       "quoted": false, "salience": 1.0, "lens": ["body", "space", "kinship"]},
      {"id": "s4", "line": 3, "pred": "WANT", "args": {"subj": "R", "content": "s5"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": null, "duration": "A LONG TIME", "frequency": 1.0},
       "quoted": false, "salience": 0.9, "lens": ["motive", "social", "kinship"]},
      {"id": "s5", "line": 3, "pred": "DO", "args": {"subj": "R", "obj": "e3", "to": "X"},
       "mods": {"polarity": "pos", "modality": null, "degree": null, "time": null, "duration": null, "frequency": 1.0},
       "quoted": false, "salience": 0.7, "lens": ["action", "evaluation"]}
    ],
    "links": [
      {"from": "s3", "rel": "BEFORE", "to": "s2", "weight": 1.0},
      {"from": "s4", "rel": "AFTER", "to": "s3", "weight": 1.0}
    ],
    "rules": [
      {"id": "r1", "type": "recognize", "if": ["s1", "s3", "s4"], "then": "concept:mother", "strength": 1.0}
    ],
    "related": [
      {"to": "concept:woman", "rel": "KIND_OF", "weight": 1.0}
    ],
    "issues": []
  }
]
```

# INPUT

Convert these cards:

{{CARDS}}
