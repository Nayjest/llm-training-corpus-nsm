# Proposal: the graph in the explorer

Status: **built**, all four steps in one pull request, waiting for the
owner's approval. The recommended choice was taken for each decision in
§9. The pages are in [`explorer/graph_pages.py`](../../explorer/graph_pages.py)
and [`explorer/graph_data.py`](../../explorer/graph_data.py).

[`graph/`](../../graph) has a reasoning engine ([`kg.py`](../../graph/kg.py))
whose abilities are `.kg` files, and a graph of the 419 explicated concept
cards. Today the only way to look inside it is the command line:
`kg.py ask --why`, `kg.py story`, `nsm_kg.py run`, `kg.py stats`. Each
prints a flat list. Three questions are hard to answer that way:

- **Why** is this the answer, and why is there **no** answer?
- **Where** does a fact come from: which sentence, which template, which
  rule in which file?
- **What if** this file were missing, this sentence withdrawn, or this
  fact supposed?

This proposal adds a **Graph** tab to the explorer. It is meant as a
research bench, not a showcase. Every page answers one such question,
explains its terms in plain words, and links each thing it shows to the
place it comes from.

## 1. What there is to show

| Source | What it holds | Cost |
|---|---|---|
| `kg.load()` + `KG()` | 14 knowledge files: 1,523 facts, 1,841 rules (1,547 soft), 92 question templates, 5 strata | ~1.4 s, once |
| `kg.story()` / `hear()` / `ask()` | a story's `Store`: facts per context, weights, `why` (rule and the facts it used), `said` (a moment's sentence), `revised`, `laws`, `trace` | ~0.1 s per short story |
| `knowledge_more/*.kg` | 7 abilities added only as files (`--with`) | — |
| `nsm_kg.NSM` + `scenarios/` | a situation's recognized cards with scores and bindings, inferred statements with rule and lens; suppositions | ~0.3 s per scene |
| `build.py export` + `merge` | the card graph: 5,811 nodes (prime, area, concept, entity, statement, rule), 23,573 edges | ~0.8 s; `out/` is not in git |
| `graph/scenarios/` | hand-written stories in bAbI and ToMi formats, card situations, demos | — |

The explorer already shows the cards' words and explications (Concepts
pages). The graph adds what the cards **do**: their statements, their
rules, and how they fire.

## 2. Principles of the design

1. **Explain in place.** Every page starts with two or three sentences:
   what you are looking at and what question it answers. A term of the
   kernel (stratum, soft rule, context, new node, law, trial, revision)
   is underlined. Hovering it gives one line, and clicking it opens the
   [KG.md](../../graph/KG.md) section about it.
2. **Everything is a link.** A fact links to its predicate. A rule links
   to its line in its `.kg` file. A told fact links to its sentence and the
   template that read it. A card links to its Concepts page, and back.
3. **Small things, readable.** Proofs are trees you can fold, not a
   23,000-edge hairball. A drawing is used only where it shows a
   structure better than a table: a proof, a timeline, contexts inside
   contexts, a neighbourhood of one or two steps.
4. **An experiment is a URL.** The whole input of a run (text, knowledge
   files, suppositions, withdrawals) is in the query string. A finding can
   be pasted into a PR or an issue, and opens again exactly.
5. **Numbers come with their data.** Every view has `?format=json` with
   the same content, for a notebook.
6. **The explorer reads; `graph/` computes.** As for the generator: the
   pages call `graph/`'s own functions, and no engine logic is copied.
   Where a page needs something the engine does not offer yet (§7), it
   is added to `graph/` as a small function, with a test.

## 3. Pages

```
Graph ─┬─ Overview            /graph
       ├─ Ask                 /graph/ask           ← the main bench
       ├─ Situations          /graph/situation
       ├─ Knowledge           /graph/kg/<file>      /graph/rule/<name>   /graph/pred/<name>
       ├─ Cards               /graph/card/<id>      (+ a section on /concepts/<id>)
       └─ Lab                 /graph/lab            (compare, coverage, lint, confusion)
```

### 3.1 Overview: the map

What the engine knows, on one screen:

- `kg.py stats` as a table, with each knowledge file's one-line
  description (from the README table) and its counts: facts, rules, soft
  rules, templates.
- **The strata**: the 5 layers the rules run in, in order. Each lists
  its predicates, grouped by the file that concludes them. One line says
  why there are layers: a rule that asks for something to be *absent*
  waits until everything that could make it present has run.
- The card graph's counts by node type and edge type, each linking to a
  filtered list.
- Five "try this" links, one per ability: arithmetic, mirror, a story,
  Sally–Anne, a theory with a proof. Each opens Ask with the README
  example filled in.

### 3.2 Ask: a story, a question, an answer and its reasons

The main bench. A text box, the knowledge files as checkboxes
(`knowledge/` on, `knowledge_more/` off), and a mode: *question*
(`kg.ask`), *story* (sentence by sentence, `kg.hear`), or *theory*
(ProofWriter, closed or open world).

The sketches on this page show the layout, not the final look.

```
┌ Story ───────────────────────────────────────────────────────────────┐
│ 1 Sally entered the kitchen.          read by  "{x:name} entered…"  │
│   + at time1 sally kitchen   + enter time1 sally kitchen            │
│ 2 Anne entered the kitchen.           …                              │
│ 5 Anne moved the marble to the box.   …          [withdraw]          │
│ 6 Where will Sally look for the marble?   →  basket   [why] [why not]│
└──────────────────────────────────────────────────────────────────────┘
```

For each sentence: whether it was read, **which template read it** and
what each slot bound to, and the facts it added at once. A sentence not
read is shown in red, with the templates that came closest (§7).

**Why** opens the proof as a tree, not the breadth-first list of
`explain()`. The facts below are real output of the Sally–Anne story; the
file and line numbers are only illustrative:

```
say q6 1 basket                        ← rule look            (minds.kg:41)
├─ mind sally n7                       ← rule mind
│  └─ think-of sally                   ← rule think-of-1
└─ in Sally's mind (n7): at time5 marble basket   ← rule stay  (nothing moved it)
   └─ in n7: at time4 marble basket    ← rule stay
      └─ in n7: be time3 marble basket ← rule see-be
         └─ told: "The marble is in the basket."  (sentence 3)
```

- Each line has the fact's weight. A rule shows its file and line.
- A leaf is either a told sentence or a fact from a `.kg` file.
- A fact that rests on something being **absent** (a `not`) is marked
  "assumed: no later move". This is where revision can come in later.
- Rows, digits and symbols (`first`, `next`, `sym`…) are folded by
  default, as `kg.why()` already skips them. One click shows them.

**Why not** is for a question with no answer. It shows the goal the
question became (`grandparent-of q1 tom`), the rules that could answer
it, and for each one how far it got: the conditions that matched, and the
first that did not. Usually this shows the missing fact at once. For
theories, the existing abduction ("what one fact would make it true?")
is one more button.

Other panels on the same page:

- **Timeline** (for stories): moments as columns, things and people as
  rows, the place in each cell (`at` facts in the world). A cell that
  changed is bold. The same table can be shown for any mind context.
- **Minds and suppositions**: the tree of contexts (world → Sally's mind
  → Anne's idea of Sally's mind). Each context shows only how it
  **differs** from its parent: "Sally: marble in basket; the world:
  marble in box". This is the false belief, shown in one line.
- **Revision**: after a sentence, what was withdrawn and why it had been
  held (`store.revised`). "Withdraw" on a sentence reruns the story
  without it (`kg.withdraw`).
- **Laws**: for a theory, each rule told in a sentence, the rule it
  became, and the sentences that could not become one (`bad_laws`).
- **Facts**: all facts, filtered by predicate and context, sorted by
  weight. A told fact links to its sentence; a concluded one opens its
  proof.

### 3.3 Situations: which card is this?

`nsm_kg.py run` with a page. Pick a file from `graph/scenarios/` or
write the lines (`s1: DO subj=mary obj=insult to=john`). Suppositions are
extra lines.

- **Recognized**: each card with its score and its people (`angry
  0.93, X=Mary, Y=John`). Opening a card shows **how the score was
  made**: the card's pattern statements, each with its salience, the
  situation statement it matched and how well (`someone` fits Mary at
  0.95), and the parts that matched nothing. 0.93 then reads as a sum.
- **Near misses**: cards that scored between 0.5 and the 0.95 they need,
  each with the missing parts. This is the one-fact control of
  `test_nsm_kg.py`, made interactive: add the missing line, and the card
  is recognized.
- **Inferred**: each statement with its rule, confidence and lens, and the
  card it came from.
- **Expand**: a card put on named people (`engine.py expand angry
  Y=john X=mary`), to see the whole of what a card says as a situation.

### 3.4 Knowledge: the `.kg` files as a web of rules

- **`/graph/kg/<file>`**: the file, highlighted. Each rule has an anchor
  and two small lists beside it: the predicates it **reads** and
  **writes**. Comments stay; they are the file's documentation.
- **`/graph/rule/<name>`**: one rule. Its text, stratum, whether it is
  soft (weights, minimum), and where it fired in the gallery (§3.6),
  with a link to each run.
- **`/graph/pred/<name>`**: the hub for research. For one predicate:
  - the rules that **conclude** it and the rules that **use** it, and
    those that use it under `not`;
  - its facts in the files, and its facts after thinking (`kg.py stats`
    counts "2,155 facts after saturation"), with examples;
  - the templates that read it from a sentence or ask for it in a
    question;
  - a small drawing of one step around it: the predicates it is made
    from, and the predicates made from it.

  This answers "who makes `at`, and who relies on it?". Today that takes
  a grep across 14 files.

### 3.5 Cards: the concept cards as statements and rules

`/graph/card/<id>`, and a short section "In the graph" on the existing
`/concepts/<id>` page that links to it.

- The explication, line by line, each line beside the **statements** made
  from it: predicate (a prime), roles (`subj`, `obj`, `to`), modifiers
  (`time=BEFORE`), lens tags and salience. The frame variables (`X`, `Y`,
  `e1`) have colours, so one sees that line 1's `Y` is line 3's `Y`.
- The links between statements (`BECAUSE`, `IF`, `AFTER`…), drawn as a
  small graph of this card only.
- Its rules: **recognize** (which statements, with which weights, make the
  card) and **infer** (what follows), and the four compiled rules in
  `cards.kg` (`attend`, `recognize`, `infer`, `expand`).
- The converter's `issues` for this card, quoted: what it could not
  encode exactly. 364 cards have them; this is where a reader sees them.
- Its neighbours: the cards it `USES` and `NEEDS`, and the cards that
  share the most primes with it by `SAYS` weight.

### 3.6 Lab: questions about the whole

Tools for questions that no single run answers.

- **Compare.** One input, two knowledge sets (for example with and
  without `defaults.kg`), side by side: the answers that differ, and for
  each the first fact where the proofs part. This is the "a new ability
  changes nothing else" check of `test_kg.py`, made visible.
- **Gallery and coverage.** All hand-written stories and scenarios
  (`graph/scenarios/`), run once and cached: expected answer, answer,
  and time. Over the whole gallery: how often each rule fired, and the
  rules that **never** fired. A rule that never fires is either dead or
  untested.
- **Lint.** Predicates concluded but never used; used but never
  concluded or given (a typo, or knowledge not written yet); templates
  whose predicate no rule answers. Computed from the parsed files,
  without running anything.
- **Self-recognition.** Each card expanded and recognized (as in
  `test_nsm_kg.py`, 417 / 419): the two that fail and the card that wins
  instead, then the closest pairs of cards (the second best scores within
  0.05 of the first). This is the confusion list of the card graph.
- **Cost.** For one run: rounds, facts per round, and the rules that
  added the most (`store.trace`). This shows where the time of a slow
  story goes.

## 4. Drawing

Most views are tables and folded trees, in the explorer's current style
(server-rendered HTML, no build step). Drawings are needed in four places:
the proof tree, the contexts tree, a predicate's or card's one-step
neighbourhood, and a card's statement links. All are small (under ~40
nodes).

Recommendation: draw them on the server as SVG with a simple layered
layout (a tree is layered by depth; a neighbourhood by "made from" /
"made into"). No JavaScript library and no network. If later research
needs a free graph of hundreds of nodes, a library can be added then,
for that one page.

## 5. Code layout

```
explorer/
  app.py              + include the router, + a "Graph" nav link
  graph_pages.py      new: an APIRouter with the /graph pages
  graph_view.py       new: Store → view data (proof tree, timeline, context diff, svg)
  templates/graph_*.html
  test_app.py         + one smoke test per page
graph/
  kg.py               + small read-only helpers (§7), each with a test
  build.py            + graph() returning (nodes, edges); merge() writes what it returns
```

- `graph/` is not a package; its modules import each other by name
  (`from kg import …`). `graph_pages.py` adds `graph/` to `sys.path` once
  and imports `kg`, `nsm_kg`, `build`.
- A `KG` is loaded once per set of knowledge files (`functools.lru_cache`,
  a few sets). Loading takes ~1.4 s.
- `KG` keeps `self.last` between calls, so a run is not thread-safe.
  FastAPI runs plain handlers in threads, so one lock guards the engine.
- The engine cannot be stopped in the middle of a run. Input is capped
  (for example 80 sentences, 6 extra files, 10 suppositions), so a page
  stays fast.
- The card graph is built in memory by `build.graph()`. Nothing is written
  to `graph/out/`, so the explorer stays read-only.
- The pages are in English. The graph reads English. The language switch
  applies only where the Concepts pages already use it: the words of a
  card and the exponents of a prime.

## 6. Steps

The order the pages were built in. They went into one pull request, since
each step builds on the one before it.

| Step | What | Why first |
|---|---|---|
| 1 | Overview + Ask: reading trace, proof tree, timeline, contexts diff, revision, permalinks, JSON | the question asked most is "why this answer?" |
| 2 | Knowledge: file, rule and predicate pages; Lint | makes the 14 files readable as one web; no engine changes |
| 3 | Cards and Situations: statements, score breakdown, near misses, expand; links from `/concepts` | joins the graph to the Concepts pages that exist |
| 4 | Why not, Compare, Gallery and coverage, Self-recognition, Cost | the research tools; they build on steps 1–3 |

## 7. What `graph/` needs to offer

Small, read-only functions. None changes what the engine concludes, and
the tests of `graph/` stay as they are.

| Function | For | Notes |
|---|---|---|
| a rule's source file and line | every rule link | the parser already knows the source; keep the line too |
| `proof(store, fact)` → tree | Why | `explain()` gives the same, flat; the tree keeps parent → child |
| the template and slot values that read a sentence | Ask | `read()` finds them, then forgets them |
| `near(kg, store, rule)` → conditions met, first failing | Why not; unread sentences | for templates: how much of the text matched |
| per-part score of a soft match | Situations | `best_match()` has the parts and the facts used; it returns only the sum |
| `build.graph()` → (nodes, edges) | Cards | `merge()` then writes what it returns; the files stay the same |

## 8. What this proposal does not do

- It does not change what the engine knows or concludes, and it changes
  no generated text.
- It does not run the benchmarks (bAbI, ToMi, ProofWriter). Their data is
  not in the repository. The hand-written stories in their formats are in
  the Gallery.
- It does not edit `.kg` files from the browser. The explorer stays
  read-only. Trying a rule is done by pasting it into Ask as an extra file
  (a text area, sent like `--with`).

## 9. Decisions for the owner

Taken as recommended; any of them can still be changed.


1. **The scope.** All four steps of §6 (taken), or Ask and Overview
   first?
2. **Drawing.** Server-side SVG with simple layouts (recommended), or a
   JavaScript graph library, which can draw large free graphs but is a
   new dependency.
3. **Helpers in `graph/`** (§7). Add them to `kg.py` and `build.py`
   (recommended: one place, tested with the engine), or have the explorer
   read the engine's internals itself.
4. **Navigation.** One "Graph" tab with its own sub-tabs (recommended),
   or several top-level tabs.
5. **Editing in Ask.** Is an extra `.kg` text area (rules not saved, only
   run) acceptable, or should Ask use only the files in the repository?
