# Symbolic foundations: pilot report

## 1. Question

Do small, checkable "foundation" exercises — copying and reversing symbol
sequences, counting ones, adding, multiplying, changing base, iterating
one step at a time — make a small language model learn the *next* skill
faster, and can the resulting prerequisite graph be trusted enough to
sequence a curriculum by it? A secondary question: does any of it help
the main corpus's text rules learn faster at equal training cost?

## 2. What was built

- 56 case families in five hypothesised levels L0–L4 (81 since the
  newline/dash/bullet/arrow formats (§3), bracket-balancing and
  sequence-edit families (§11), and P0 fix variants (§15) were added)
  (`cases.CASES`, graph in `img/dependency-graph.svg`), each rendered
  from one seed in 4 languages × 5 header shapes (Markdown, `#hashtag`,
  plain title, ALL-CAPS, chat template) with 2–3 clause formulations per
  language (`strings.yaml`).
- A validator that recomputes every answer from the rendered text alone
  (`cases.verify`); 6,720 sampled records (all cases × languages ×
  headers × splits) pass, and `test_cases.py` keeps it so.
- A tokenizer probe on the corpus's own BPE (`probe_tokenizer.py`,
  `results/probe_tokenizer.json`).
- A ~0.9M-parameter byte-level GPT (`train_tiny.py`, d=128, 4 layers):
  UTF-8 bytes are tokens, so a spaced digit is one token by
  construction. Runs take 45–135 s on one GPU. Evaluation:
  teacher-forced exact-answer accuracy and answer-token accuracy on
  held-out records (fresh seeds; held-out combinations for finite
  cases; longer scales reported separately), 12 records per case.
- An ablation matrix (`run_matrix.py`, `results/matrix.json`): shuffled
  control, staged-by-level, drop-all-L0, drop-copy-family, and
  direct-vs-scratchpad large multiplication.
- A transfer pilot (`transfer.py`, `results/transfer.json`): symbolic
  pretraining vs NSM-only at equal total steps on `datasets/en`
  number-shaped record types.

## 3. Tokenizer findings (question 1 of the brief)

The corpus encoding is UTF-8; the training tokenizer is byte-level BPE
over UTF-8. Under `bpe8k-d0.1.0`:

- Packed digits merge: `1234567890` → `12|45|6|7|8|9|0` (8 tokens);
  packed letters merge too (`abcdefghij` → 6 tokens). Position inside a
  number is then not one token per digit.
- Spaced digits are exactly 1 token per digit; comma-separated digits
  cost 2 tokens per symbol (digit + comma). A 512-token context holds
  ~512 spaced digits in one line, ~249 digits in a copy record (prompt
  plus repeated answer).
- Even byte *values* written as numbers merge (`104` → `10|4`), which is
  why `copy_bytes` uses comma lists and the byte cases are L0: the model
  must see the values as symbols before it can be asked about UTF-8.
- Other natural separators were measured the same way (tokens per
  element, digits 1–0): newline 1.9 (`1|\n|2|\n|…` — every element and
  every line break is its own token, so boundaries are perfectly clear
  at twice the space format's cost), inline dash 1.9 (`1| -| 2| …`),
  bullet lines 2.9 (`-| 1|\n| …`), numbered lines 3.9 (and ambiguous
  for digit data, since the counter is itself a digit), semicolon,
  pipe, tab, slash and dot all 1.9. **Space is the only 1.0 format**,
  because the BPE merges a space into the following digit token
  (`" 2"`); every other separator is a token of its own. Three formats
  were added as cases on that evidence — `copy_newline`,
  `copy_dash`, `copy_bullet` — with the comma kept as the
  conventional-but-wasteful baseline. `count_up` also gained the
  newline separator. The trade-off is now measurable per format:
  tokens-per-element against boundary clarity (newline/bullet make
  "one element per line/item" structural, which may matter more than
  the token cost for list-like text the corpus actually contains).
  Arrow formats measured the same way: there is no `->` token in this
  BPE (`-` and `>` stay separate, `--` merges), so tight `1->2->3`,
  spaced `1 -> 2 -> 3` and tight long `1-->2-->3` all cost 2.8
  tokens/element, while spaced long `1 --> 2` costs 3.7 (the spaces
  stop merging). Three arrow cases were added on that evidence
  (`copy_arrow`, `copy_arrow_tight`, `copy_arrow_long`): arrows are
  the natural written form of a transition or a step sequence, and
  their cost is format-dependent in a way the probe now records.

## 4. Matrix results (seed 0, pilot scale)

![results](img/results.svg)

| condition | steps | seconds | exact (mean over 56 cases) | token (mean) |
|---|---:|---:|---:|---:|
| shuffled_all | 900 | 90 | 0.068 | 0.473 |
| staged L0→L4 | 300/level (1500 total) | 134 | 0.112 | 0.496 |
| drop_L0 | 900 | 91 | 0.091 | 0.440 |
| drop_copy | 900 | 87 | 0.098 | 0.450 |
| mul_direct | 600 | 43 | 0.060 | 0.427 |
| mul_scratch | 600 | 52 | 0.068 | 0.431 |

Caveats that bound every conclusion below: one seed; 12 test records per
case (exact accuracies are granular to 1/12); staged received more total
steps than shuffled (1500 vs 900), so its lead is partly budget, not
order; answer-token accuracy includes trivially predictable separator
tokens, so its baseline is ~0.25–0.35 even for untrained levels. These
are pilot measurements of learning *speed*, not capability ceilings.

### 4.1 Staging vs shuffling

Staged training's advantage is small and confounded by its larger step
budget. The cleaner signal is per-step efficiency early: after only the
L0 stage (300 steps), L0 token accuracy is 0.49, essentially the
shuffled run's L0 value after 900 steps (0.50) — focused training on a
level is roughly 3× more step-efficient *for that level*, but by the end
of training the shuffled model has caught up almost everywhere
(by-level token: shuffled L3 0.397 vs staged 0.430; L4 0.523 vs 0.542).
Ordering by level is not harmful; at this scale it is not decisively
helpful either. Mastery gating (`--mastery`, REPORT §6) is the version
worth keeping, because it spends steps only where the test says the
skill is missing.

### 4.2 Are the hypothesised prerequisites load-bearing? Mostly no

Dropping all L0 cases collapses L0 itself (copy_digits token accuracy
0.54 → 0.10) but leaves most dependents standing at equal steps:

- `add_ones` 0.56 → 0.56, `add_ones_long` 0.61 → 0.61, `add_small`
  0.52 → 0.59, `mul_table` 0.44 → 0.58, `binary_enc` 0.64 → 0.73,
  `div_mod` 0.63 → 0.63 (token accuracy, shuffled vs drop_L0).
- The clearest dependent cost is `nth_symbol` (0.54 → 0.42), whose
  hypothesised prerequisites are exactly the dropped copying/counting
  cases; `count_up` and `continue_count` also depend on their own family
  being present, trivially.
- Dropping only the copy family (`drop_copy`) is similar: dependents are
  within noise of the control except the dropped cases themselves.

Interpretation: the arithmetic cases teach symbol-grounding implicitly
while teaching themselves; explicit L0 drills are not a bottleneck for
L1 at this budget. The level graph should therefore be read as a
*descriptive* ordering (what is hard for a reader), not as a proven
teaching prerequisite order. Two graph edges survive contact with the
data — "can copy/count" → `nth_symbol`, and each scale → its own longer
scale (§4.4) — and the rest need either larger budgets or per-edge
ablations (drop one case, measure its named dependents) before they can
be claimed.

### 4.3 Direct vs scratchpad large multiplication

At 600 steps, neither format is learned: exact accuracy 0.0 for
`mul_large` under both mul_direct and mul_scratch. Token accuracy on its
own format is 0.222 (direct) vs 0.370 (scratchpad partial products —
a longer, more redundant answer, so the numbers are not directly
comparable). Cross-format, the scratchpad-trained model answers direct
prompts *worse* (token 0.127) than the direct-trained model (0.222):
practising the decomposition did not, at this budget, teach the value.
This matches the literature's direction (RESEARCH.md §2) on format
difficulty while warning against expecting transfer between formats for
free. The honest "without thinking" boundary at minute scale is:
2-digit × 2-digit direct multiplication is not reached by either route;
the times table (L1) is reached only partially (token 0.44–0.58, exact
≤0.08 at this budget), and progressions/`paren_expr` are further away.

### 4.4 Length is the sharpest boundary found

Exact accuracy by scale shows the cliff repeatedly: `add_ones_long`
1.00 (small) / 0.67 (medium) / 0.00 (long) / 0.00 (extrapolate) under
shuffled training, despite long examples being present in training
(priming). Copy-family exact accuracy is 0 at every scale in the
multi-task runs while token accuracy sits near 0.5 — the model gets the
separators and some digits right but does not cleanly copy a fresh
sequence end-to-end. Length, not operation choice, is the first wall;
any level design that ignores scale (as a single "skill mastered" flag
would) will overstate mastery. Mastery tests must therefore be
per-scale, which the generated test splits already are.

## 5. Transfer to the main corpus (pilot)

Equal total steps (900), tiny byte model, 4,000 `datasets/en` train
records of types arithmetic/numbers/sequence/spelling/words, evaluated
on 222 held-out valid records (exact last-answer):

| run | steps | exact mean | arithmetic | sequence | spelling | words |
|---|---|---:|---:|---:|---:|---:|
| NSM only | 900 NSM | 0.203 | 0.164 | 0.067 | 0.205 | 0.432 |
| symbolic first | 300 symbolic + 600 NSM | 0.158 | 0.090 | 0.000 | 0.157 | 0.432 |

Symbolic pretraining did not help; at equal total cost it hurt, by
spending a third of the budget off-surface. The likely reason is
surface mismatch, anticipated in RESEARCH.md: the corpus verbalises
numbers ("ninety-seven"), the drills write digits, and a byte model at
this scale has no spare capacity to bridge them. This pilot cannot rule
out transfer in the full pipeline (BPE tokens shared between drills and
text, 10–100× more steps, drills interleaved rather than front-loaded),
but the burden of proof is now on the integration proposal, and §6
states the full-scale A/B that would be required.

## 6. Conclusions and recommended next steps

1. **Keep the generator and validator; demote the level graph to a
   hypothesis with two supported edges** (copy/count → nth-selection;
   scale → longer scale). Per-edge ablations at larger budgets are the
   way to promote or retire the other edges.
2. **Adopt mastery gating as the sequencing mechanism**, not fixed
   levels: advance per case family when its held-out test (per scale)
   passes a threshold; `--mastery` implements this. Fixed L0→L4 staging
   showed no decisive advantage over shuffling.
3. **Treat length as a first-class axis** in any integration: priming
   examples in train, per-scale mastery tests, and reported cliffs.
   Architecture variants (relative positions, Abacus-style digit
   positions) are the known lever here and are out of data-only scope.
4. **Do not integrate the drills into the main dataset on this
   evidence.** The transfer pilot is negative. The full-scale test
   required before integration: the main `training/` pipeline (BPE,
   512 context), two runs at equal tokens — corpus as-is vs corpus +
   symbolic records interleaved at a stated mixing rate — compared on
   `valid`/`probe` bits-per-character and on the arithmetic/numbers/
   sequence/spelling slices, ≥2 seeds. If that A/B is positive, the
   integration path is the standard one in `docs/extending.md`
   (one record type in `nsm/core/kinds.py`, grammar sections in all
   four languages, a checker in `nsm.validate`, concept cards, tests,
   then a datasets-only PR), with the cases here as the generator's
   specification. If it is negative again, the drills stay an
   experiment and the corpus keeps its current number records.
5. **Scratchpad formats need their own mastery criteria.** Direct and
   decomposition formats do not transfer to each other at pilot scale;
   a future dataset should pick one canonical answer format per skill
   (the corpus's `>`/`<` shape already does this implicitly) rather
   than assuming both.

## 7. Limitations

Single seed for the matrix; 12 test records per case; teacher-forced
evaluation (not free generation); token accuracy inflated by separator
tokens; staged run had a larger step budget than shuffled; the tiny
model is byte-level with absolute positions, unlike the main BPE
training; transfer pilot is English-only, subset-scale, and substitutes
the corpus's verbalised numbers for digit drills. Every number above is
in `results/*.json` for re-analysis, and every run is reproducible from
the commands in README.md.

## 8. Further ideas

- Per-edge ablations (drop exactly one prerequisite case, measure its
  named dependents) at 3–5× the pilot budget, 3 seeds — the graph
  question properly asked.
- Digit-token accuracy (excluding separators) as the primary metric,
  plus free-generation exact match on a subset.
- Header/language transfer matrices: train on one header shape, test on
  the other four — the generation design already supports it, and it
  answers whether header variety in the main corpus is teaching
  invariance or just diluting data.
- A scratchpad curriculum for `mul_large`: partial products first,
  then value-only answers, mastery-gated; and the same for column
  addition with carries.
- Ring-walker multi-turn records as the bridge case to the corpus's
  chat shape (`nsm/chat.py`): measured here as L4, not yet connected to
  story reasoning.
- Priming dose-response for length (Jelassi et al.): vary the fraction
  of long examples and find the cliff per case family.

## 9. Addendum: audit of v1 conditions, and learn-speed reruns (v2/v3)

The v1 numbers above were re-audited (`audit.py`, `results/audit.json`)
after the reviewer question "maybe the problem is the experimental
conditions". It was, in four places:

1. **Held-out combinations were broken.** `held_out()` returned False
   for every key in train split, so train draws accepted held-out
   combinations on the first try: test overlap was 400/400 for
   `mul_table`. A second bug hid inside it: the div cases computed their
   operands once and `draw()` re-asked the same lambda, so retries could
   never change the draw. Both fixed; overlap is now 0 for every finite
   case with enforcement (mul_table, div_floor/mod, add_small,
   sub_small, mul_as_add, powers_small, gcd_small). *All v1 finite-case
   test numbers are therefore optimistic and should be read as
   memorisation-inclusive.*
2. **The validator had two edge bugs** (generation was correct):
   `cyclic_next` with period 4 shown 5 symbols, and single-bit
   `binary_dec`. 36/5600 fresh-seed records failed verification. Fixed
   (extractor period search; binary values start at 2); now 5600/5600.
3. **Budgets were unequal** (staged 1500 steps vs shuffled 900) and the
   report's token-accuracy caveat was misstated: an untrained model's
   token accuracy is 0.004, not ~0.3. The contamination is real but
   arises *after* format learning: separator/EOS tokens become free
   once any case is trained, inflating token accuracy on untrained
   levels. Content-token accuracy (alphanumeric/operator answer bytes
   only) replaces it in v2+.
4. **The ablation design did not test the stated hypothesis.** Dropping
   L0 in a shuffled mixture measures end quality under joint training,
   not learning speed of a dependent case with vs without its
   prerequisite, and dependent cases carry their own grounding signal.

### What v1 actually measured

Parameters: teacher-forced exact-answer and (separator-contaminated)
answer-token accuracy, 12 held-out records/case, 1 seed, at 2–4
checkpoints, on a byte-level model with learned absolute positions;
plus per-scale exact accuracy at ~3 records per scale per case
(granularity too coarse to interpret). Not measured: learning curves,
steps-to-threshold at usable resolution, free generation, seed
variance, header/language strata, training-set memorisation,
prerequisite mastery at the moment of the ablation.

### v2: learn-speed with a scrambled control (`learnspeed.py`)

Pretrain (150 steps, fresh records per batch) → target training curve
(300 steps, checkpoints every 50), arms `none` / `semantic` /
`scrambled` (prerequisite answers permuted), 3 seeds, English
md/chat only, content-token + exact + free-generation metrics.
Results (`results/learnspeed.json`):

| target | metric (small) | none | semantic | scrambled |
|---|---|---:|---:|---:|
| nth_symbol | content AUC | 0.182±0.070 | 0.233±0.086 | 0.163±0.020 |
| mul_as_add | content AUC | 0.892±0.002 | 0.899±0.019 | 0.818±0.025 |
| mul_as_add | exact@300 | 0.73±0.08 | 0.38±0.16 | 0.40±0.25 |
| ring_direct | content AUC | 0.250±0.045 | 0.217±0.043 | 0.186±0.025 |

No arm separation exceeds seed noise. `mul_as_add` content saturates by
step 100 in every arm (the repeated operand is trivially predictable;
exact accuracy, which needs the repetition *count* and EOS, is where
arms differ — and pretraining hurts it, plausibly via answer-length
habits from `add_ones_long`). v2 also shared one RNG stream across
phases, so target data sequences differed between arms.

### v3: gated pretrain (`gated.py`)

For `nth_symbol` only, in the hypothesis's strong form: semantic
pretrain in chunks until prerequisite held-out content accuracy ≥ 0.7
(reached at 450 steps on all seeds), matched-scrambled control at
exactly those steps, separate RNG streams per phase.
`results/learnspeed_gated_nth.json`:

| arm | small content AUC | final |
|---|---:|---:|
| none | 0.188±0.035 | 0.229 |
| gated (semantic, mastered) | 0.238±0.014 | 0.281 |
| matched scrambled | 0.194±0.038 | 0.239 |

Directionally positive (+0.04–0.05 AUC over both controls) but within
seed noise at n=3, and it costs +450 pretrain steps (+112% budget) —
at equal *total* steps the `none` arm, trained longer on target, is
not beaten by any measurement taken here. **The prerequisite theory is
not confirmed**: at best a small effect exists that this scale cannot
resolve, and the length/position difficulty of the targets themselves
dominates everything else.

### Protocol v3 would require (for any future attempt)

1. Mastery-gated pretrain dose (measure prerequisite mastery, don't
   fix steps), matched-step scrambled control, separate RNG streams.
2. Primary metric: area under the target content-accuracy curve and
   steps-to-threshold, ≥5 seeds, report mean±sd and per-seed curves;
   exact and free-generation exact as secondary.
3. Budgets ≥10× v2's per target (fresh-record training starves the
   model; v1's fixed pools at least repeated), or fixed pools with
   held-out *combinations* to measure composition rather than copying.
4. An architecture control (relative positions / RoPE-only) beside the
   learned-absolute baseline, since nth/ring difficulty is positional.
5. Both equal-target-steps and equal-total-steps comparisons stated;
   a prerequisite that only helps when its cost is excluded is not a
   curriculum finding.
6. Per-edge ablations in the joint mixture only after (1)–(5) show a
   single edge effect worth chasing; `nth_symbol` is the one candidate.

## 10. Tokenizer patch point: stop digits sticking together

Separate from the curriculum question, the tokenizer itself is a
variable (`digit_patch.py`, `digit_patch_train.py`,
`results/tokenizer_patch*.json`, patched tokenizer in
`tokenizers/bpe8k-nodigitmerge/`). The patch deletes the 97 BPE merges
whose result would contain more than one ASCII digit; vocabulary, ids
and all other merges are unchanged, so `1234567890` encodes as ten
one-digit tokens instead of `12|45|6|7|8|9|0`, byte values stop merging
(`104` → `1|0|4`), and spaced digits are unaffected (`" 2"` stays one
token). Measured costs:

- NSM en train sample (2,000 records): **+0.39% tokens** — the corpus
  mostly verbalises numbers, so digits are rare in its text.
- Symbolic digit-heavy records: +4.46% tokens.
- Arrow formats are unaffected in kind: no `->` token exists in either
  tokenizer (`-`/`>` stay separate; `--` merges), tight and spaced
  arrows both 2.8 tokens/element.

Downstream pilot (identical 3XS-class Qwen3 models, same texts, equal
steps, one seed): mixed NSM+symbolic pool, 600 steps — symbolic token
accuracy 0.241 vs 0.260 patched, NSM per-byte NLL 0.7282 vs 0.7249
patched, exact answers ~0 in both arms. Symbolic-only pool, 800 steps —
0.341 vs 0.326 the other way. **No downstream benefit is demonstrated
at pilot scale**; per-case differences (mul_table token 0.00→0.15–0.17
patched in both runs, bytes_of_char up, copy_spaced down) are within
single-seed noise and separator-token contamination.

Numbers first (`results/tokenizer_patch*.json`):

| measure | original | patched | Δ |
|---|---:|---:|---:|
| merges producing multi-digit tokens | 97 of 7,935 present | 0 (removed) | — |
| `1234567890` tokens | 8 (`12\|45\|6\|…`) | 10 (one per digit) | digits unmerged |
| NSM en tokens (2,000-record sample) | baseline | +0.39% | cost ≈ 0 |
| symbolic-record tokens | baseline | +4.46% | cost on digit-heavy text |
| symbolic answer-token acc (mixed pool) | .241 | .260 | +.019 |
| symbolic answer-token acc (symbolic only) | .341 | .326 | −.015 |
| NSM valid per-byte NLL (mixed pool) | .7282 | .7249 | −0.45% |
| exact answers (both pools) | ≈0 | ≈0 | no difference |

![tokenizer patch: cost and downstream pilot](img/tokenizer_patch.svg)

**Verdict: helped nothing proven, hurt nothing proven.** The two
downstream deltas have opposite signs across pools and are inside
single-seed noise; exact answers stay ≈0 in both arms at this
budget. The certain effects are the tokenisation itself (digits
never merge) and its price (+0.39% NSM tokens, +4.46% on
digit-heavy text). Any stronger claim needs the full-scale A/B
below, not more pilot steps at this size.

The publication-grade claim is therefore narrower and still useful:
the patch is *nearly free on the main corpus* (+0.39%) and removes a
known confound (digit position inside a merged token) for any
digit-bearing data. Whether it *helps learning* is the full-scale A/B:
`training/` pipeline, bpe8k vs bpe8k-nodigitmerge, equal tokens (not
steps), ≥2 seeds, compared on valid/probe per-byte loss and the
arithmetic/numbers/sequence slices. If that A/B is neutral, the patch
is still worth adopting for digit data on interpretability grounds;
if it is negative on NSM text, the +0.39% is the price to beat.

## 11. Bracket balancing and sequence-edit families

Two blocks were added at reviewer request, with dependencies stated in
the graph (`img/dependency-graph.svg`, redrawn) rather than assumed:

**Bracket balancing in simple expressions** (extending `paren_balance`
and `paren_eval`): `paren_depth` (deepest nesting of a bracket
sequence; needs only balance-checking), `paren_expr_balance` (yes/no
for a full arithmetic expression, not just a bracket string),
`paren_complete` (append the closing brackets an expression prefix is
missing — needs depth tracking), and `paren_fix_position` (one bracket
flipped; name its position — generation brute-forces uniqueness, so
exactly one single-flip repair exists). `paren_eval` now also lists
`paren_depth` and `paren_expr` also lists `paren_complete` as
prerequisites, reflecting that evaluating inside brackets presupposes
tracking their depth.

**Primitive sequence edits**: `insert_at` (symbol at a given position),
`delete_at`, `replace_at`, `swap_at`, `duplicate_each` (L0; all need
position selection — `nth_symbol` — plus copying), then L1 composites
`insert_between_all` (between every pair), `insert_after_target`
(after every occurrence of a target symbol; needs `find_symbol`) and
`delete_all_target` (needs `delete_at` + `count_symbol`). These are
the edit operations a model needs before list-like text (the corpus's
own `listed` presentation form) can be anything but memorised surface.

All twelve families pass the text-alone validator
(`test_answers_recompute_from_text_alone`, all languages × headers);
the audit's fresh-seed pass covers them at the same 0-failure standard.
They are generator-complete but not yet training-measured: the v2/v3
learn-speed protocol (REPORT §9) is the way to test their graph edges,
with `insert_after_target` ← `find_symbol` the most promising candidate
edge, by analogy with `nth_symbol`.

## 12. What would actually prove the claims (protocol v4)

The pilot's null results do not separate "no effect" from "effect
below pilot resolution": seed variance (sd ≈ 0.04–0.09 AUC) exceeds
every observed arm difference, several targets sat at floor
(`nth_symbol` content ≈ 0.23) or ceiling (`mul_as_add` content ≈ 0.99)
where no curriculum can show an effect, the byte model with learned
absolute positions is weakest exactly on the positional tasks
(nth/insert/ring), and v3's gated arm was compared at equal *target*
steps while costing +112% total budget. The following protocol is
designed so that each claim can be confirmed *or falsified* cleanly.
Pre-register the primary metric and threshold before running.

### Claims and their decisive tests

| claim | decisive design | primary metric | proved if | killed if |
|---|---|---|---|---|
| C1 Prerequisites speed dependent learning | paired-seed gated dose-response (below) on 3 targets | AUC of target content-accuracy curve, paired Δ semantic−scrambled | Δ ≥ 0.08 with paired 95% CI excluding 0 on ≥2 of 3 targets, and monotone in measured prerequisite mastery | CI includes 0 at n=8 paired seeds, or dose-response flat |
| C2 Symbolic data helps NSM text learning | 2×2 factorial in main `training/` pipeline (below) | valid/probe per-byte loss + arithmetic-slice exact | sym arm beats control at equal tokens, ≥2 seeds, both tokenizers | difference < seed noise in both tokenizer arms |
| C3 No-digit-merge patch helps digit learning | tokenizer × format factorial, symbolic-only (below) | interaction: (packed gain) − (spaced gain) | interaction > 0 with CI excluding 0; spaced arm unchanged | no interaction, or spaced degrades equally |
| C4 Length priming buys extrapolation | priming dose-response on copy/count (§12.3) | extrapolate-scale exact vs priming count | monotone gain saturating (log-like, per Jelassi) | flat at 250 priming examples |
| C5 Header variety teaches invariance | train md-only vs all-headers, equal records; test all headers | cross-header exact gap | all-header training's cross-header gap < md-only's by ≥0.1 | gaps equal (variety is dilution, not invariance) |

### 12.1 C1: paired gated dose-response (the main rerun)

Targets chosen for headroom and a *necessary* prerequisite component,
calibrated first so target-only training reaches 30–70% content
accuracy (kills floor/ceiling excuses):

- `nth_symbol` ← copy_spaced+count_up (v3's weak positive, replicate);
- `insert_after_target` ← find_symbol+insert_at (scan-and-edit);
- `paren_complete` ← paren_depth (depth tracking → generation).

Arms per seed: `none`, `scrambled` (matched steps), `semantic` at
three measured doses — pretrain until prerequisite test content
accuracy crosses 0.5 / 0.7 / 0.9 (dose is *measured mastery*, not
steps). 8 paired seeds (same init and target stream across arms),
fresh records, checkpoints every 25 target steps, budgets calibrated
per target. Report per-seed curves, paired Δ with CI, and the
equal-total-steps frontier (accuracy vs pretrain+target steps):
a prerequisite that only wins at equal target steps but loses at
equal total steps is a scheduling curiosity, not a curriculum.
Estimated cost: ~30–45 GPU-minutes total. Architecture control: run
the same protocol on a NoPE/RoPE variant of the tiny model
(§12.4) — if the effect exists only under absolute positions, it is
an artifact of the pilot model, not of the data.

### 12.2 C2+C3: one 2×2 factorial in the main pipeline

Arms: tokenizer {bpe8k, bpe8k-nodigitmerge} × data {corpus,
corpus + symbolic interleaved at a stated mixing rate}, equal
*tokens*, 2 seeds, smallest existing config (qwen3-3xs/4xs).
This single matrix answers both integration questions at the scale
that matters and reuses `training/`'s valid/probe/`bench` machinery.
Cost ≈ 4 arms × 2 seeds × ~12 min ≈ 1.5 GPU-hours. Nothing at pilot
scale substitutes for it; §5's negative result is explicitly not
evidence at this scale.

### 12.3 C4: priming dose-response (cheap, likely positive)

`copy_digits`/`count_up`: train lengths ≤16, priming long (32–64)
examples at counts {0, 10, 50, 250}, test extrapolate (128) exact.
Replicates Jelassi et al. inside our generator and gives the corpus
a concrete long-example policy whatever C1's verdict is.

### 12.4 Architecture control

Replace the tiny model's learned absolute positions with RoPE (the
main pipeline's scheme) and rerun one v1 matrix cell plus §12.1's
nth arm. Positional tasks (nth, insert, ring) are where absolute
positions handicap the pilot most; if effects appear only there,
the publishable claim is about position encoding × data, which is
itself a useful result.

### 12.5 What is already publishable without C1 succeeding

Boundary results do not need the curriculum claim: the per-case ×
per-scale capability map (§4.4), format token-cost table (§3, DATA
§6), tokenizer patch cost (+0.39% NSM tokens, §10), and the audit's
held-out-combination methodology are reusable regardless of verdicts.
Frame the write-up around boundaries and costs, with C1 as an open
question the dose-response settles either way. Stop adding cases
(74 is enough); spend the budget on seeds, doses and CI width.

## 13. Learnability screen: what trains at all, at two sizes

Before testing prerequisite effects (§12), each case was trained
*alone* (en/md, fixed pool of 192 records, fresh held-out test at
medium scale, checkpoints at 10/30/90/270 repetitions) at two sizes:
S ≈ 0.9M and L ≈ 2.4M byte-level parameters (`learnable.py`,
`results/learnable.json`, 148 runs). Verdicts: learnable = held-out
content accuracy ≥ 0.8 at some checkpoint; partial ≥ 0.5;
not_at_budget otherwise. This is a screen at a stated budget
(270 epochs × 192 records), not an impossibility proof.

| level | S learnable/partial/not | L learnable/partial/not |
|---|---:|---:|
| L0 (25 cases) | 12 / 7 / 6 | 10 / 10 / 5 |
| L1 (18) | 7 / 3 / 8 | 6 / 4 / 8 |
| L2 (17) | 4 / 2 / 11 | 4 / 2 / 11 |
| L3 (10) | 1 / 3 / 6 | 1 / 3 / 6 |
| L4 (4) | 1 / 0 / 3 | 1 / 0 / 3 |

**Size barely matters.** 32 cases are not_at_budget at *both* sizes;
only `copy_arrow_long` flips partial→learnable with size (+0.24, the
single ≥0.15 improvement), while `copy_dash`, `copy_arrow`,
`paren_depth` and `ring_multiturn` drop by ≥0.15 at L (single-seed
threshold noise). A 2.7× parameter increase does not rescue the
failing families — the bottleneck is format/architecture, not
capacity at this scale. Optimal repetitions are unresolved at the
top: 36/74 S cases and 32/74 L cases are still improving at the
270-repetition cap; most others peak at 90. Any future dosage must
extend the axis (≥1000 repetitions or larger pools) before
"optimal" means more than "≥90".

**Failure modes, and the dataset improvements they demand** (push
hard here, in this order, before §12's hypothesis tests):

1. *Positional/indexing* (`nth_symbol` .25/.29, `find_symbol`,
   `insert_at`, `delete_all_target`, `insert_after_target`,
   `ring_direct` .08, `ring_multiturn`): the assumed L0 grounding is
   the hardest material for absolute-position models, at both sizes.
   Dataset fixes to try: index-scaffolded variants (positions printed
   in the prompt), two-step answers (mark the position, then edit),
   and the RoPE architecture control (§12.4) before declaring the
   *data* at fault.
2. *Direct big arithmetic* (`add_100`, `sub_small`, `mixed_addsub`,
   `div_floor/mod`, `hex/oct`, `powers_small`, `mul_large`,
   `precedence_expr`, `paren_expr`): mostly not_at_budget or
   memorisation (train−test gaps ≥0.87 for powers_small, sub_small,
   hex_enc) — while the decomposed sibling `add_column` is learnable
   at both sizes and `mul_large_scratch` reaches partial. Fix:
   scratchpad/column variants for subtraction and division, halving
   traces for binary/hex conversion, repeated-multiplication traces
   for powers; and fresh-stream (unbounded unique) pools so finite
   cases cannot be memorised.
3. *Conditional edits vs unconditional ones*: `insert_between_all`
   is learnable (.90/.93) while `insert_after_target` is not
   (.36/.32) at both sizes — the condition, not the edit, is the
   skill. Fix: two-stage answers (list target positions first, then
   the edited sequence), i.e. make the intermediate state explicit
   the way `add_column` does for carries.
4. *Set-valued outputs* (`partition` .13/.17, `sort_seq` .21,
   `digit_sum/prod`): long structured answers with no intermediate
   steps. Fix: stepwise traces (running total for digit_sum,
   pass-by-pass for sort) or accept these as evaluation-only probes.

### Complete trainability table (both sizes, per case)

Metrics from the screen curves (`results/learnable.json`): **best**
= highest held-out content accuracy over checkpoints; **opt-rep** =
earliest checkpoint within 0.02 of best, in repetitions (epochs over
the 192-record pool); **steps-to-0.8** is in the JSON. *Size needed*
summarises the size hypothesis: `S` = small model suffices, `L only`
= only the larger model reaches learnable, `neither` = not_at_budget
at both. The dataset column links each case to its card (example,
templates, build counts) in [CATALOGUE.md](CATALOGUE.md). Table
generated by `report_tables.py` — regenerate after any screen rerun.
Per-case learning curves (accuracy by repetitions, both sizes) are in
[CURVES.md](CURVES.md) / `img/curves/<case>.svg`, linked per row.

**Sets behind every accuracy below:** train pool 192 unique records
(en/md), test 24 held-out records (en/md, medium, fresh seeds) —
content accuracy pools all content answer tokens across those 24
records (hundreds of tokens; spaces/commas/EOS excluded), exact
accuracy is per-record (one record = 4.2 points). Full definitions
in DATA §7. The fixed small pool is a deliberate screen choice with
a known confound (memorisation, §13 gaps); the large-pool/fresh
protocol superseding it is §19.

**`not_at_budget`, precisely:** a case/size verdict meaning *best
held-out content accuracy < 0.5 at every checkpoint of this protocol*
— checkpoints at 10/30/90/270 repetitions over a 192-record pool
(≤51,840 samples seen, batch 128, 405 steps, seed 0, en/md).
`partial` = best in [0.5, 0.8), `learnable` = best ≥ 0.8. It is a
budget-relative label, not an impossibility claim: §17 shows cases
crossing thresholds when the budget grows to 810 repetitions.

**Why L is often below S — mostly budget and noise, not capacity.**
Mean best content accuracy is S .578 vs L .571; 59 of 81 cases are
within ±0.05 (test sets have 24 records, so ±0.04 is one record),
L trails by >0.05 on 14 and leads by >0.05 on 8 (worst drops:
`copy_arrow` −.31, `paren_depth` −.25, `ring_multiturn` −.21).
Both sizes share one LR schedule and step count, so the larger
model is comparatively undertrained at the cap: 40 (S) and 38 (L)
cases reach their best at the final checkpoint and 25/24 are still
rising by >0.05 in the last interval — the budget is insufficient
to settle optima, let alone rank sizes, for about a third of cases.
Read ±0.10 differences as ties; a size claim needs per-size step/LR
budgets and multiple seeds, which §12.1's protocol specifies.

**Corrected with seeds + extended budget (contested subset, 16 cases
where the sizes had disagreed):** paired Δ(L−S) over 3 seeds × 16
cases = mean −0.024, median 0.00; L ahead by >0.05 on 14 pairs, S
ahead on 14, within ±0.05 on 20 (`results/seeds_summary.md`, via
`analyze_seeds.py`). At equal steps the larger model is neither
better nor worse — single-seed rankings were noise (e.g.
`copy_spaced` L−S deltas −0.12/−0.66/−0.01 across seeds). At extended
budget (810 repetitions, seed 0; `results/learnable_Llong.json`), L
flips four copy cases from partial to learnable (`copy_arrow`,
`copy_dash`, `copy_letters`, `copy_spaced` — the exact cases that
looked "L worse"), i.e. the L deficit was a budget deficit, cured by
steps, not capacity. Remaining L-specific failures after extension
(`nth_indexed`, `ring_multiturn`, `paren_eval`) are also S failures —
they are data/format-bound (§15), not size-bound.

<!-- trainability:start -->
| case | level | dataset | curve | S best | S opt-rep | S verdict | L best | L opt-rep | L verdict | size needed |
|---|---|---|---|---:|---:|---|---:|---:|---|---|
| `copy_spaced` | L0 | [card](CATALOGUE.md#copy_spaced--copy-a-random-symbol-sequence-symbols-separated-by-spaces) | [curve](img/curves/copy_spaced.svg) | 0.66 | 270 | partial | 0.53 | 270 | partial | neither |
| `copy_comma` | L0 | [card](CATALOGUE.md#copy_comma--copy-a-digit-sequence-separated-by-commas) | [curve](img/curves/copy_comma.svg) | 0.96 | 270 | learnable | 0.96 | 270 | learnable | S |
| `copy_digits` | L0 | [card](CATALOGUE.md#copy_digits--copy-a-digit-sequence-separated-by-spaces) | [curve](img/curves/copy_digits.svg) | 1.00 | 270 | learnable | 1.00 | 270 | learnable | S |
| `copy_letters` | L0 | [card](CATALOGUE.md#copy_letters--copy-a-letter-sequence-separated-by-spaces) | [curve](img/curves/copy_letters.svg) | 0.88 | 270 | learnable | 0.74 | 270 | partial | S |
| `copy_packed` | L0 | [card](CATALOGUE.md#copy_packed--copy-a-number-written-without-separators) | [curve](img/curves/copy_packed.svg) | 0.77 | 270 | partial | 0.79 | 90 | partial | neither |
| `copy_newline` | L0 | [card](CATALOGUE.md#copy_newline--copy-digits-one-per-line) | [curve](img/curves/copy_newline.svg) | 0.98 | 270 | learnable | 0.94 | 270 | learnable | S |
| `copy_dash` | L0 | [card](CATALOGUE.md#copy_dash--copy-digits-separated-by-dashes) | [curve](img/curves/copy_dash.svg) | 0.94 | 270 | learnable | 0.77 | 270 | partial | S |
| `copy_bullet` | L0 | [card](CATALOGUE.md#copy_bullet--copy-a-bullet-list-of-digits) | [curve](img/curves/copy_bullet.svg) | 0.98 | 270 | learnable | 0.99 | 90 | learnable | S |
| `copy_arrow` | L0 | [card](CATALOGUE.md#copy_arrow--copy-digits-joined-by-spaced-arrows--) | [curve](img/curves/copy_arrow.svg) | 1.00 | 270 | learnable | 0.69 | 90 | partial | S |
| `copy_arrow_tight` | L0 | [card](CATALOGUE.md#copy_arrow_tight--copy-digits-joined-by-tight-arrows--) | [curve](img/curves/copy_arrow_tight.svg) | 0.99 | 270 | learnable | 1.00 | 90 | learnable | S |
| `copy_arrow_long` | L0 | [card](CATALOGUE.md#copy_arrow_long--copy-digits-joined-by-long-arrows---) | [curve](img/curves/copy_arrow_long.svg) | 0.76 | 90 | partial | 1.00 | 270 | learnable | L only |
| `mirror_digits` | L0 | [card](CATALOGUE.md#mirror_digits--write-the-digits-then-the-same-digits-backwards) | [curve](img/curves/mirror_digits.svg) | 0.86 | 270 | learnable | 0.85 | 270 | learnable | S |
| `reverse_seq` | L0 | [card](CATALOGUE.md#reverse_seq--write-the-digits-backwards) | [curve](img/curves/reverse_seq.svg) | 0.90 | 90 | learnable | 0.90 | 270 | learnable | S |
| `count_up` | L0 | [card](CATALOGUE.md#count_up--write-the-counting-sequence-1n-in-the-named-separator) | [curve](img/curves/count_up.svg) | 1.00 | 90 | learnable | 1.00 | 90 | learnable | S |
| `continue_count` | L0 | [card](CATALOGUE.md#continue_count--continue-a-counting-sequence-by-one-or-two) | [curve](img/curves/continue_count.svg) | 0.75 | 90 | partial | 0.75 | 270 | partial | neither |
| `nth_symbol` | L0 | [card](CATALOGUE.md#nth_symbol--give-the-symbol-at-position-n-of-a-sequence) | [curve](img/curves/nth_symbol.svg) | 0.25 | 270 | not_at_budget | 0.29 | 270 | not_at_budget | neither |
| `nth_indexed` | L0 | [card](CATALOGUE.md#nth_indexed--nth-symbol-of-a-sequence-with-printed-indices) | [curve](img/curves/nth_indexed.svg) | 0.08 | 90 | not_at_budget | 0.33 | 270 | not_at_budget | neither |
| `insert_at_indexed` | L0 | [card](CATALOGUE.md#insert_at_indexed--insert-into-an-indexed-sequence-at-position-n) | [curve](img/curves/insert_at_indexed.svg) | 0.38 | 270 | not_at_budget | 0.37 | 270 | not_at_budget | neither |
| `find_symbol` | L0 | [card](CATALOGUE.md#find_symbol--give-the-first-position-of-a-target-symbol) | [curve](img/curves/find_symbol.svg) | 0.23 | 270 | not_at_budget | 0.27 | 30 | not_at_budget | neither |
| `count_symbol` | L0 | [card](CATALOGUE.md#count_symbol--count-occurrences-of-a-target-symbol) | [curve](img/curves/count_symbol.svg) | 0.46 | 270 | not_at_budget | 0.50 | 90 | partial | neither |
| `bytes_of_char` | L0 | [card](CATALOGUE.md#bytes_of_char--give-the-utf-8-bytes-of-a-character-as-decimal-values) | [curve](img/curves/bytes_of_char.svg) | 0.97 | 270 | learnable | 1.00 | 90 | learnable | S |
| `insert_at` | L0 | [card](CATALOGUE.md#insert_at--insert-a-given-digit-at-a-given-position) | [curve](img/curves/insert_at.svg) | 0.29 | 90 | not_at_budget | 0.32 | 90 | not_at_budget | neither |
| `delete_at` | L0 | [card](CATALOGUE.md#delete_at--delete-the-digit-at-a-given-position) | [curve](img/curves/delete_at.svg) | 0.43 | 90 | not_at_budget | 0.53 | 90 | partial | neither |
| `replace_at` | L0 | [card](CATALOGUE.md#replace_at--replace-the-digit-at-a-given-position) | [curve](img/curves/replace_at.svg) | 0.57 | 90 | partial | 0.62 | 270 | partial | neither |
| `swap_at` | L0 | [card](CATALOGUE.md#swap_at--swap-positions-n-and-n1) | [curve](img/curves/swap_at.svg) | 0.50 | 90 | partial | 0.47 | 90 | not_at_budget | neither |
| `duplicate_each` | L0 | [card](CATALOGUE.md#duplicate_each--write-every-digit-twice-in-a-row) | [curve](img/curves/duplicate_each.svg) | 0.64 | 270 | partial | 0.60 | 90 | partial | neither |
| `paren_depth` | L1 | [card](CATALOGUE.md#paren_depth--deepest-bracket-nesting-depth) | [curve](img/curves/paren_depth.svg) | 0.83 | 270 | learnable | 0.58 | 270 | partial | S |
| `copy_bytes` | L0 | [card](CATALOGUE.md#copy_bytes--copy-a-comma-list-of-byte-values-0-255) | [curve](img/curves/copy_bytes.svg) | 0.21 | 270 | not_at_budget | 0.22 | 90 | not_at_budget | neither |
| `add_ones` | L1 | [card](CATALOGUE.md#add_ones--add-ones-sum-of-at-most-10) | [curve](img/curves/add_ones.svg) | 1.00 | 90 | learnable | 0.93 | 90 | learnable | S |
| `add_ones_long` | L1 | [card](CATALOGUE.md#add_ones_long--add-a-long-run-of-ones-length-scaled) | [curve](img/curves/add_ones_long.svg) | 1.00 | 30 | learnable | 1.00 | 30 | learnable | S |
| `add_small` | L1 | [card](CATALOGUE.md#add_small--add-2-3-small-numbers-sum-at-most-10) | [curve](img/curves/add_small.svg) | 0.35 | 270 | not_at_budget | 0.35 | 90 | not_at_budget | neither |
| `add_100` | L1 | [card](CATALOGUE.md#add_100--add-2-3-numbers-sum-at-most-100) | [curve](img/curves/add_100.svg) | 0.23 | 270 | not_at_budget | 0.21 | 90 | not_at_budget | neither |
| `sub_small` | L1 | [card](CATALOGUE.md#sub_small--subtract-result-non-negative) | [curve](img/curves/sub_small.svg) | 0.13 | 30 | not_at_budget | 0.16 | 30 | not_at_budget | neither |
| `mixed_addsub` | L1 | [card](CATALOGUE.md#mixed_addsub--mixed--and---chain-left-to-right) | [curve](img/curves/mixed_addsub.svg) | 0.29 | 90 | not_at_budget | 0.23 | 90 | not_at_budget | neither |
| `compare_vals` | L1 | [card](CATALOGUE.md#compare_vals--which-of-two-numbers-is-greater) | [curve](img/curves/compare_vals.svg) | 0.37 | 270 | not_at_budget | 0.41 | 270 | not_at_budget | neither |
| `paren_eval` | L1 | [card](CATALOGUE.md#paren_eval--evaluate-an-expression-with-one-bracket-pair) | [curve](img/curves/paren_eval.svg) | 0.27 | 90 | not_at_budget | 0.18 | 90 | not_at_budget | neither |
| `paren_balance` | L1 | [card](CATALOGUE.md#paren_balance--are-the-brackets-in-a-bracket-string-balanced-yesno) | [curve](img/curves/paren_balance.svg) | 0.98 | 270 | learnable | 1.00 | 30 | learnable | S |
| `mul_table` | L1 | [card](CATALOGUE.md#mul_table--multiplication-table-one-pair) | [curve](img/curves/mul_table.svg) | 0.54 | 90 | partial | 0.50 | 90 | partial | neither |
| `mul_as_add` | L1 | [card](CATALOGUE.md#mul_as_add--rewrite-a-product-as-a-sum-of-equal-parts) | [curve](img/curves/mul_as_add.svg) | 0.99 | 270 | learnable | 0.99 | 90 | learnable | S |
| `cyclic_next` | L1 | [card](CATALOGUE.md#cyclic_next--next-symbol-of-a-repeating-group) | [curve](img/curves/cyclic_next.svg) | 0.62 | 270 | partial | 0.67 | 270 | partial | neither |
| `insert_between_all` | L1 | [card](CATALOGUE.md#insert_between_all--insert-a-digit-between-every-pair-of-neighbours) | [curve](img/curves/insert_between_all.svg) | 0.90 | 270 | learnable | 0.93 | 270 | learnable | S |
| `insert_after_target` | L1 | [card](CATALOGUE.md#insert_after_target--insert-a-digit-after-every-occurrence-of-a-target) | [curve](img/curves/insert_after_target.svg) | 0.36 | 90 | not_at_budget | 0.32 | 90 | not_at_budget | neither |
| `insert_after_marked` | L1 | [card](CATALOGUE.md#insert_after_marked--mark-target-positions-then-insert-after-each) | [curve](img/curves/insert_after_marked.svg) | 0.29 | 90 | not_at_budget | 0.33 | 90 | not_at_budget | neither |
| `delete_all_target` | L1 | [card](CATALOGUE.md#delete_all_target--delete-every-occurrence-of-a-target-digit) | [curve](img/curves/delete_all_target.svg) | 0.44 | 90 | not_at_budget | 0.44 | 270 | not_at_budget | neither |
| `paren_expr_balance` | L1 | [card](CATALOGUE.md#paren_expr_balance--are-the-brackets-in-a-full-expression-balanced-yesno) | [curve](img/curves/paren_expr_balance.svg) | 0.97 | 270 | learnable | 0.87 | 270 | learnable | S |
| `paren_complete` | L1 | [card](CATALOGUE.md#paren_complete--append-the-missing-closing-brackets-to-an-expression-prefix) | [curve](img/curves/paren_complete.svg) | 0.76 | 90 | partial | 0.76 | 270 | partial | neither |
| `div_floor` | L2 | [card](CATALOGUE.md#div_floor--integer-division-quotient) | [curve](img/curves/div_floor.svg) | 0.24 | 270 | not_at_budget | 0.18 | 90 | not_at_budget | neither |
| `div_steps` | L2 | [card](CATALOGUE.md#div_steps--division-with-quotient-remainder-trace) | [curve](img/curves/div_steps.svg) | 0.79 | 270 | partial | 0.81 | 270 | learnable | L only |
| `binary_trace` | L2 | [card](CATALOGUE.md#binary_trace--decimal-to-binary-by-repeated-halving-remainders-shown) | [curve](img/curves/binary_trace.svg) | 0.79 | 270 | partial | 0.79 | 270 | partial | neither |
| `powers_trace` | L2 | [card](CATALOGUE.md#powers_trace--power-by-repeated-multiplication-steps) | [curve](img/curves/powers_trace.svg) | 0.76 | 90 | partial | 0.75 | 270 | partial | neither |
| `div_mod` | L2 | [card](CATALOGUE.md#div_mod--division-remainder) | [curve](img/curves/div_mod.svg) | 0.28 | 270 | not_at_budget | 0.28 | 30 | not_at_budget | neither |
| `binary_enc` | L2 | [card](CATALOGUE.md#binary_enc--decimal-to-binary-bits-space-separated) | [curve](img/curves/binary_enc.svg) | 0.57 | 90 | partial | 0.62 | 270 | partial | neither |
| `binary_dec` | L2 | [card](CATALOGUE.md#binary_dec--binary-bits-to-decimal) | [curve](img/curves/binary_dec.svg) | 0.43 | 90 | not_at_budget | 0.44 | 270 | not_at_budget | neither |
| `hex_enc` | L2 | [card](CATALOGUE.md#hex_enc--decimal-to-hexadecimal) | [curve](img/curves/hex_enc.svg) | 0.16 | 90 | not_at_budget | 0.09 | 270 | not_at_budget | neither |
| `oct_enc` | L2 | [card](CATALOGUE.md#oct_enc--decimal-to-octal) | [curve](img/curves/oct_enc.svg) | 0.22 | 90 | not_at_budget | 0.24 | 270 | not_at_budget | neither |
| `hex_dec` | L2 | [card](CATALOGUE.md#hex_dec--hexadecimal-to-decimal) | [curve](img/curves/hex_dec.svg) | 0.30 | 270 | not_at_budget | 0.31 | 270 | not_at_budget | neither |
| `mul_tens` | L2 | [card](CATALOGUE.md#mul_tens--multiply-by-ten-a-hundred-or-a-round-number) | [curve](img/curves/mul_tens.svg) | 0.52 | 90 | partial | 0.54 | 30 | partial | neither |
| `powers_two` | L2 | [card](CATALOGUE.md#powers_two--value-of-2k) | [curve](img/curves/powers_two.svg) | 0.93 | 90 | learnable | 0.89 | 90 | learnable | S |
| `powers_small` | L2 | [card](CATALOGUE.md#powers_small--value-of-ab-small-base-and-exponent) | [curve](img/curves/powers_small.svg) | 0.15 | 90 | not_at_budget | 0.07 | 90 | not_at_budget | neither |
| `primes_list` | L2 | [card](CATALOGUE.md#primes_list--list-all-primes-up-to-a-bound) | [curve](img/curves/primes_list.svg) | 1.00 | 90 | learnable | 1.00 | 90 | learnable | S |
| `is_prime` | L2 | [card](CATALOGUE.md#is_prime--is-the-number-prime-yesno) | [curve](img/curves/is_prime.svg) | 0.94 | 30 | learnable | 0.96 | 270 | learnable | S |
| `partition` | L2 | [card](CATALOGUE.md#partition--split-numbers-into-divisible-by-k-and-the-rest) | [curve](img/curves/partition.svg) | 0.13 | 270 | not_at_budget | 0.17 | 90 | not_at_budget | neither |
| `sort_seq` | L2 | [card](CATALOGUE.md#sort_seq--sort-numbers-ascending) | [curve](img/curves/sort_seq.svg) | 0.21 | 90 | not_at_budget | 0.21 | 270 | not_at_budget | neither |
| `digit_sum` | L2 | [card](CATALOGUE.md#digit_sum--sum-of-the-digits-of-a-sequence) | [curve](img/curves/digit_sum.svg) | 0.36 | 270 | not_at_budget | 0.47 | 270 | not_at_budget | neither |
| `digit_prod` | L2 | [card](CATALOGUE.md#digit_prod--product-of-the-digits-of-a-sequence) | [curve](img/curves/digit_prod.svg) | 0.35 | 90 | not_at_budget | 0.36 | 270 | not_at_budget | neither |
| `mul_large` | L3 | [card](CATALOGUE.md#mul_large--large-multiplication-direct-answer) | [curve](img/curves/mul_large.svg) | 0.16 | 90 | not_at_budget | 0.16 | 90 | not_at_budget | neither |
| `mul_large_scratch` | L3 | [card](CATALOGUE.md#mul_large_scratch--large-multiplication-with-partial-products) | [curve](img/curves/mul_large_scratch.svg) | 0.60 | 270 | partial | 0.58 | 270 | partial | neither |
| `add_column` | L3 | [card](CATALOGUE.md#add_column--two-digit-addition-step-by-step-tens-then-units) | [curve](img/curves/add_column.svg) | 0.87 | 270 | learnable | 0.87 | 270 | learnable | S |
| `sub_column` | L3 | [card](CATALOGUE.md#sub_column--subtraction-step-by-step-tens-then-units-no-borrow) | [curve](img/curves/sub_column.svg) | 0.95 | 270 | learnable | 0.95 | 270 | learnable | S |
| `precedence_expr` | L3 | [card](CATALOGUE.md#precedence_expr--evaluate-with-multiplication-before-addition) | [curve](img/curves/precedence_expr.svg) | 0.13 | 90 | not_at_budget | 0.22 | 270 | not_at_budget | neither |
| `paren_expr` | L3 | [card](CATALOGUE.md#paren_expr--evaluate-a-nested-bracket-expression) | [curve](img/curves/paren_expr.svg) | 0.17 | 90 | not_at_budget | 0.12 | 90 | not_at_budget | neither |
| `bits_bytes` | L3 | [card](CATALOGUE.md#bits_bytes--bit-length-of-a-number-no-leading-zeros) | [curve](img/curves/bits_bytes.svg) | 0.79 | 270 | partial | 0.75 | 90 | partial | neither |
| `shift_byte` | L3 | [card](CATALOGUE.md#shift_byte--leftright-shift-inside-one-byte-mask-255) | [curve](img/curves/shift_byte.svg) | 0.21 | 270 | not_at_budget | 0.17 | 90 | not_at_budget | neither |
| `progressions_next` | L3 | [card](CATALOGUE.md#progressions_next--next-term-of-an-arithmetic-or-geometric-progression) | [curve](img/curves/progressions_next.svg) | 0.39 | 270 | not_at_budget | 0.46 | 90 | not_at_budget | neither |
| `progressions_nth` | L3 | [card](CATALOGUE.md#progressions_nth--the-n-th-term-of-a-progression) | [curve](img/curves/progressions_nth.svg) | 0.29 | 90 | not_at_budget | 0.29 | 90 | not_at_budget | neither |
| `gcd_small` | L3 | [card](CATALOGUE.md#gcd_small--greatest-common-divisor) | [curve](img/curves/gcd_small.svg) | 0.69 | 30 | partial | 0.69 | 30 | partial | neither |
| `paren_fix_position` | L2 | [card](CATALOGUE.md#paren_fix_position--one-bracket-is-flipped-give-its-position) | [curve](img/curves/paren_fix_position.svg) | 0.81 | 90 | learnable | 0.87 | 90 | learnable | S |
| `ring_direct` | L4 | [card](CATALOGUE.md#ring_direct--position-on-a-ring-after-a-net-move) | [curve](img/curves/ring_direct.svg) | 0.08 | 30 | not_at_budget | 0.08 | 90 | not_at_budget | neither |
| `ring_multiturn` | L4 | [card](CATALOGUE.md#ring_multiturn--ring-walker-as-multi-turn-chat-one-step-per-turn) | [curve](img/curves/ring_multiturn.svg) | 0.38 | 90 | not_at_budget | 0.17 | 30 | not_at_budget | neither |
| `factorial_val` | L4 | [card](CATALOGUE.md#factorial_val--factorial-value) | [curve](img/curves/factorial_val.svg) | 1.00 | 90 | learnable | 1.00 | 270 | learnable | S |
| `collatz_steps` | L4 | [card](CATALOGUE.md#collatz_steps--collatz-steps-from-n-to-1) | [curve](img/curves/collatz_steps.svg) | 0.43 | 90 | not_at_budget | 0.34 | 30 | not_at_budget | neither |
<!-- trainability:end -->

### Hypothesis checks, per dependency

Each row is one potential dependency (target ← prerequisites from
the graph) with the check actually run, the metric, and the result.
"Prerequisite helps" can mean four different improvements, kept
separate because they need not coincide: **trainable at all**
(verdict flips from not_at_budget), **fewer repetitions to threshold**,
**higher final success rate**, **smaller model suffices**. The v1
drop ablations measure final token accuracy under joint training;
v2/v3 measure learning-curve AUC (content accuracy integrated over
checkpoints, small scale, mean over seeds) under sequential
pretraining. Unchecked edges list the screen baseline verdicts so
their first check starts from known trainability. The highlighted
register first below states, per hypothesis, *why* the prerequisite
set should help, whether the combination was ever trained as a
combination (so far: bundled sets and whole-family drops only — no
factorial per-prerequisite arms), and the three profit metrics:
time-to-threshold, max accuracy/AUC effect, and size effect from
the screen's two sizes.

<!-- hypotheses:start -->
#### Highlighted register — hypotheses, mechanisms, metrics

Time-to-threshold = first checkpoint (target steps) with small-scale content accuracy ≥ 0.5, mean over seeds (`>300` = never reached in the v2 budget); columns are none / semantic / scrambled. Honest coverage note: **no check so far trains prerequisites factorially** (each alone vs all together) — v2/v3 bundle the whole prerequisite set, v1 drops whole families. The register says so per row.

| target ← prerequisites | why it should help | combination tested? | time-to-0.5 (steps) | max/AUC effect | screen baseline by size | verdict |
|---|---|---|---|---|---|---|
| `nth_symbol` | copy = symbol identity while scanning; count_up = ordinal positions | bundled (all prereqs together) | >300 / >300 / >300 | AUC sem−scr +0.070 | S 0.25/not_at_budget · L 0.29/not_at_budget · ΔL−S +0.04 | **WEAK+ (AUC +0.07 v2, +0.04 gated; never reaches 0.5)** |
| `mul_as_add` | ones-sums + table make repeated-addition expansion familiar | bundled (all prereqs together) | 83 / 67 / 100 | AUC sem−scr +0.081 | S 0.99/learnable · L 0.99/learnable · ΔL−S +0.00 | **NULL for content (ceiling), negative for exact** |
| `ring_direct` | nth = position read-out; cyclic = modulo wrap-around | bundled (all prereqs together) | >300 / >300 / >300 | AUC sem−scr +0.031 | S 0.08/not_at_budget · L 0.08/not_at_budget · ΔL−S +0.00 | **NULL (semantic ≤ none on small)** |
| `paren_complete` | `paren_depth` · depth tracking is the whole difficulty; scalar depth first, generation second | none — screen only | — | — | S 0.76/partial · L 0.76/partial · ΔL−S +0.01 | **UNTESTED** |
| `insert_after_target` | `find_symbol` + `insert_at` · locate targets, then apply the edit operation | none — marked variant screened, pretrain not tested | — | — | S 0.36/not_at_budget · L 0.32/not_at_budget · ΔL−S -0.04 | **UNTESTED** |
| `sub_column` | `add_column` · tens/units schema transfers from addition to subtraction | none — variant itself screened learnable | — | — | S 0.95/learnable · L 0.95/learnable · ΔL−S +0.00 | **UNTESTED** |
| `div_steps` | `div_floor` + `sub_small` · guess quotient, verify by subtraction | none — variant itself screened | — | — | S 0.79/partial · L 0.81/learnable · ΔL−S +0.03 | **UNTESTED** |
| `binary_trace` | `binary_enc` + `div_mod` · remainder concept before halving trace | none — variant itself screened | — | — | S 0.79/partial · L 0.79/partial · ΔL−S +0.00 | **UNTESTED** |
| `insert_at` | `nth_symbol` + `copy_spaced` · position selection plus copy-with-gap | none — indexed scaffold screened, failed | — | — | S 0.29/not_at_budget · L 0.32/not_at_budget · ΔL−S +0.03 | **UNTESTED** |

#### Checked: v1 drop ablations (joint training, final token accuracy)

Dropping the prerequisite family from the shuffled mixture; Δ = dropped − shuffled token accuracy (matrix.json). Negative Δ = prerequisite was helping under joint training.

| target ← prereqs | shuffled | drop_L0 Δ | drop_copy Δ |
|---|---:|---:|---:|
| `mirror_digits` ← copy_digits | 0.58 | -0.38 | -0.37 |
| `reverse_seq` ← copy_digits | 0.43 | -0.30 | -0.30 |
| `count_up` ← copy_digits | 0.60 | -0.28 | +0.04 |
| `continue_count` ← count_up | 0.40 | -0.02 | -0.02 |
| `nth_symbol` ← copy_spaced, count_up | 0.54 | -0.13 | +0.00 |
| `find_symbol` ← copy_spaced | 0.60 | +0.00 | +0.04 |
| `count_symbol` ← copy_spaced, count_up | 0.67 | -0.25 | +0.00 |
| `bytes_of_char` ← copy_digits | 0.39 | -0.20 | +0.05 |
| `copy_bytes` ← copy_digits, copy_comma | 0.49 | -0.12 | -0.08 |
| `add_ones` ← count_up, continue_count | 0.56 | +0.00 | +0.00 |
| `add_ones_long` ← add_ones | 0.61 | +0.00 | -0.08 |
| `add_small` ← add_ones | 0.52 | +0.07 | +0.11 |
| `add_100` ← add_small | 0.36 | +0.00 | +0.00 |
| `sub_small` ← add_small, compare_vals | 0.47 | +0.03 | +0.03 |
| `mixed_addsub` ← add_100, sub_small | 0.47 | -0.15 | +0.03 |
| `compare_vals` ← count_up | 0.27 | +0.09 | +0.02 |
| `paren_eval` ← mixed_addsub, mul_table, paren_depth | 0.42 | +0.00 | -0.03 |
| `paren_balance` ← copy_comma | 0.85 | +0.06 | +0.06 |
| `mul_table` ← add_small | 0.44 | +0.14 | -0.03 |
| `mul_as_add` ← add_ones_long, mul_table | 0.89 | -0.09 | -0.08 |
| `cyclic_next` ← nth_symbol, count_up | 0.67 | +0.04 | +0.00 |
| `div_floor` ← mul_table, sub_small | 0.42 | +0.12 | +0.03 |
| `div_mod` ← mul_table, div_floor | 0.62 | +0.00 | +0.00 |
| `binary_enc` ← div_mod, partition | 0.64 | +0.09 | +0.09 |
| `binary_dec` ← copy_digits | 0.27 | +0.06 | +0.04 |
| `hex_enc` ← div_mod | 0.22 | +0.02 | +0.06 |
| `oct_enc` ← div_mod | 0.29 | -0.06 | -0.04 |
| `hex_dec` ← copy_letters | 0.20 | +0.05 | -0.04 |
| `mul_tens` ← mul_table, count_up | 0.46 | +0.02 | +0.00 |
| `powers_two` ← mul_table | 0.34 | +0.14 | +0.02 |
| `powers_small` ← mul_table | 0.29 | +0.02 | +0.02 |
| `primes_list` ← div_mod | 0.60 | +0.10 | +0.07 |
| `is_prime` ← div_mod, primes_list | 0.78 | +0.08 | +0.14 |
| `partition` ← div_mod | 0.45 | -0.01 | -0.02 |
| `sort_seq` ← compare_vals | 0.51 | +0.03 | -0.01 |
| `digit_sum` ← add_small | 0.43 | +0.06 | +0.00 |
| `digit_prod` ← mul_table | 0.35 | +0.04 | +0.00 |
| `mul_large` ← mul_table, add_100 | 0.22 | +0.00 | -0.06 |
| `mul_large_scratch` ← mul_as_add, add_100 | 0.46 | +0.03 | -0.01 |
| `add_column` ← add_100 | 0.56 | +0.05 | -0.01 |
| `precedence_expr` ← mul_table, mixed_addsub | 0.31 | -0.04 | -0.04 |
| `paren_expr` ← paren_eval, precedence_expr, paren_complete | 0.32 | -0.04 | +0.00 |
| `bits_bytes` ← binary_enc, powers_two | 0.50 | +0.12 | +0.21 |
| `shift_byte` ← bits_bytes | 0.51 | -0.10 | -0.03 |
| `progressions_next` ← add_small, mul_table | 0.19 | +0.10 | +0.10 |
| `progressions_nth` ← progressions_next, mul_table | 0.27 | +0.00 | +0.08 |
| `gcd_small` ← div_mod, primes_list | 0.64 | +0.04 | +0.04 |
| `ring_direct` ← nth_symbol, cyclic_next | 0.54 | -0.04 | -0.04 |
| `ring_multiturn` ← ring_direct | 0.58 | -0.04 | +0.00 |
| `factorial_val` ← mul_table | 0.46 | +0.15 | +0.10 |
| `collatz_steps` ← partition, div_mod | 0.52 | -0.03 | -0.03 |

#### Checked: v2 learn-speed (pretrain 150 → target curve AUC, small content)

| target | none | semantic | scrambled | semantic−scrambled |
|---|---:|---:|---:|---:|
| `mul_as_add` | 0.892 | 0.899 | 0.818 | +0.081 |
| `nth_symbol` | 0.182 | 0.233 | 0.163 | +0.070 |
| `ring_direct` | 0.250 | 0.217 | 0.186 | +0.031 |

#### Checked: v3 gated pretrain (nth_symbol, AUC small content)

| arm | AUC | pretrain steps |
|---|---:|---:|
| none | 0.188 | [0, 0, 0] |
| gated | 0.238 | [450, 450, 450] |
| matched | 0.194 | [450, 450, 450] |

#### Checked: order permutations on the latest version (equal 1500 steps, 81 cases)

| arm | exact (mean) | token (mean) | L0 token | L4 token |
|---|---:|---:|---:|---:|
| shuffled (joint) | 0.083 | 0.532 | 0.565 | 0.520 |
| cumulative L0→L4 | 0.076 | 0.518 | 0.555 | 0.451 |
| pure L0→L4 (no replay) | 0.016 | 0.188 | 0.125 | 0.557 |
| cumulative L4→L0 (reverse) | 0.064 | 0.491 | 0.537 | 0.515 |

Reading: cumulative forward ≈ shuffled (order with replay buys nothing at equal budget); pure sequential without replay collapses by forgetting (token .188 vs .532 shuffled, L0 .125) — replay is not optional in a sequential schedule; reverse cumulative trails forward slightly. The level order's value, if any, is in gating/diagnosis (§16), not in final accuracy at equal steps.


#### Not yet checked (screen baseline only)

Target ← prerequisites, with single-case screen verdicts (S/L) from the trainability table above. First check for each is the §12.1 paired dose-response once P0 fixes land.

- `copy_newline` ← copy_digits — screen S: learnable, L: learnable
- `copy_dash` ← copy_digits — screen S: learnable, L: partial
- `copy_bullet` ← copy_newline — screen S: learnable, L: learnable
- `copy_arrow` ← copy_dash — screen S: learnable, L: partial
- `copy_arrow_tight` ← copy_dash — screen S: learnable, L: learnable
- `copy_arrow_long` ← copy_arrow_tight — screen S: partial, L: learnable
- `nth_indexed` ← nth_symbol, copy_spaced — screen S: not_at_budget, L: not_at_budget
- `insert_at_indexed` ← insert_at, nth_indexed — screen S: not_at_budget, L: not_at_budget
- `insert_at` ← copy_spaced, nth_symbol, count_up — screen S: not_at_budget, L: not_at_budget
- `delete_at` ← nth_symbol — screen S: not_at_budget, L: partial
- `replace_at` ← nth_symbol, copy_spaced — screen S: partial, L: partial
- `swap_at` ← nth_symbol, copy_spaced — screen S: partial, L: not_at_budget
- `duplicate_each` ← copy_spaced — screen S: partial, L: partial
- `paren_depth` ← paren_balance — screen S: learnable, L: partial
- `insert_between_all` ← insert_at, copy_spaced — screen S: learnable, L: learnable
- `insert_after_target` ← insert_at, find_symbol — screen S: not_at_budget, L: not_at_budget
- `insert_after_marked` ← insert_after_target, find_symbol — screen S: not_at_budget, L: not_at_budget
- `delete_all_target` ← delete_at, count_symbol — screen S: not_at_budget, L: not_at_budget
- `paren_expr_balance` ← paren_balance, paren_depth — screen S: learnable, L: learnable
- `paren_complete` ← paren_depth — screen S: partial, L: partial
- `div_steps` ← div_floor, sub_small — screen S: partial, L: learnable
- `binary_trace` ← binary_enc, div_mod — screen S: partial, L: partial
- `powers_trace` ← powers_small, mul_table — screen S: partial, L: partial
- `sub_column` ← sub_small, add_column — screen S: learnable, L: learnable
- `paren_fix_position` ← paren_depth, paren_complete — screen S: learnable, L: learnable
<!-- hypotheses:end -->

Cases learnable at both sizes (21) already include every copy format,
`add_ones`/`add_ones_long`, bracket balance/depth/fix, `mul_as_add`,
`powers_two`, `primes_list`, `is_prime`, `add_column`,
`factorial_val`, `insert_between_all` —
the §12 dose-response should be run on targets from the
partial band (`nth_symbol` is *not* in it; `paren_complete` .76/.76
and `insert_after_target`'s fix variants are better candidates),
with per-case repetition budgets taken from this screen (≥270
repetitions or pool ≥ 4× larger) rather than the v2/v3 constants.

## 14. Logs, artifacts, and next steps

### What's saved, and how to re-derive it

All raw logs live in `results/` (JSON, committed) plus the derived
`results/learnable_summary.md`. `results/MANIFEST.json` (regenerate
with `python -m experiments.symbolic_foundations.manifest`) inventories
every artifact under `results/`, `tokenizers/` and `img/` with byte
size and sha256, so any later analysis can verify it is reading the
files this report cites. Provenance per artifact (command, config,
key fields) is VERIFY.md's traceability table; the data behind each
run is DATA.md §7. In short:

| artifact | produced by | contains |
|---|---|---|
| `audit.json` | `audit.py` | validator totals, finite-case overlap, untrained floors, v1 budgets |
| `probe_tokenizer.json` | `probe_tokenizer.py` | per-format token pieces/counts (`bpe8k`) |
| `tokenizer_patch.json` | `digit_patch.py` | dropped merges, patched pieces, token inflation |
| `tokenizer_patch_train.json`, `..._symbolic_only.json` | `digit_patch_train.py` | downstream A/B arms (symbolic exact/token, NSM per-byte) |
| `matrix.json` + 6 per-condition JSON | `run_matrix.py` | v1 ablation arms with full per-case/by-scale accuracy |
| `learnspeed.json` | `learnspeed.py` | v2 learning curves (3 targets × 3 arms × 3 seeds) |
| `learnspeed_gated_nth.json` | `gated.py` | v3 gated/scrambled curves |
| `transfer.json` | `transfer.py` | symbolic-first vs NSM-only pilot |
| `learnable.json` + `learnable_summary.md` | `learnable.py`, `analyze_learnable.py` | 148 screen runs: per-case curves at 10/30/90/270 repetitions, both sizes |
| `MANIFEST.json` | `manifest.py` | sha256/size/key inventory of all of the above |

Shell stdout of the long screen runs is not committed separately: the
JSON logs are written incrementally after every case and contain the
full curves, which supersede console output for analysis.

### Next steps, in dependency order

**P0 — make the not-trainable families trainable in the data (first).**
§13's failure modes dictate the generator changes, each shipped as
new case variants (validator + catalogue + screen-verified before
any hypothesis test touches them):

1. *Decomposed arithmetic traces*: `sub_column`, long-division steps
   for `div_floor`/`div_mod`, halving traces for `binary_enc/dec`,
   repeated-multiplication traces for `powers_small` — modelled on
   `add_column`, the one decomposed family already learnable.
2. *Index-scaffolded positional variants*: `nth_symbol`/`insert_at`
   with positions printed per element, and two-stage
   `insert_after_target` (list target positions, then edited
   sequence). If scaffolds rescue these at S, the positional claim
   becomes a data-format finding; if not, §12.4's RoPE control is
   next, and these cases stay evaluation-only.
3. *Fresh-stream pools for finite cases*: the screen's fixed
   192-record pools invite memorisation (gaps ≥0.87). Dataset builds
   should ship ≥4× larger pools or stream-generated records; re-screen
   `powers_small`, `hex_enc`, `sub_small`, `partition` under the
   larger pool before judging them.

Gate: a family graduates from "not_at_budget" only when a variant
reaches partial-or-better on the same screen protocol.

**P1 — settle repetitions and the dose-response (§12.1, with P0 fixes).**
Extend the repetitions axis to 1000+ for the partial band
(`paren_complete`, `binary_enc`, `mul_tens`, `bits_bytes`,
`gcd_small`, `mul_large_scratch`), then run the paired gated
dose-response on targets P0 made trainable. Budgets come from the
screen, not constants.

**P2 — priming curve (§12.3).** Copy/count length priming
{0, 10, 50, 250}; cheap, and its result is a concrete long-example
policy for the corpus regardless of P1's verdict.

**P3 — main-pipeline 2×2 factorial (§12.2).** Tokenizer × symbolic
data at equal tokens in `training/`; the only test that can justify
integration into `datasets/`. Run only after P0/P1, so the symbolic
arm contains the *fixed* case variants, not the v1 ones.

**P4 — header robustness (§12, C5)** and RoPE architecture control
(§12.4), in whichever order P0's positional results suggest.

Explicitly not next: more cases (74 is enough), more single-seed
pilots, or integration PRs. Each step above ends with a falsifiable
artifact (screen JSON → summary → report section) added the same way
§13 was.

## 15. P0 fixes screened: decomposition rescues, scaffolds do not

The §14 P0 variants were implemented as seven new cases (81 total;
catalogue regenerated) and screened on the same protocol, both sizes
(`results/learnable.json`, 162 runs; generated table in §13 updated):

| variant | base case (S/L best) | variant S | variant L | verdict |
|---|---|---:|---:|---|
| `sub_column` | `sub_small` .13/.16 | .95 | .95 | **learnable — rescued** |
| `div_steps` | `div_floor` .24/.18, `div_mod` .28/.28 | .79 | .81 | partial→**learnable (L)** |
| `binary_trace` | `binary_enc` .57/.62 | .79 | .79 | partial, improved |
| `powers_trace` | `powers_small` .15/.07 | .76 | .75 | partial — rescued from floor |
| `nth_indexed` | `nth_symbol` .25/.29 | .08 | .33 | **scaffold failed** |
| `insert_at_indexed` | `insert_at` .29/.32 | .38 | .37 | scaffold failed |
| `insert_after_marked` | `insert_after_target` .36/.32 | .29 | .33 | two-stage failed |

Decomposition is the reliable lever: every trace variant gains
+0.2…+0.8 content accuracy over its direct base at both sizes, and
`sub_column`/`div_steps` cross verdict boundaries. Index scaffolds
and two-stage marking do not rescue positional/conditional tasks —
printing `3:6` indices adds a parsing problem on top of the
position problem, and marking target positions explicitly does not
make the subsequent edit learnable. Positional difficulty is
therefore not a prompt-format issue at this scale; §12.4's RoPE
control (or accepting these as evaluation-only probes) is the
remaining lever, now with a cleaner baseline.

Pool-size probe (`results/learnable_pool768.json`): `powers_small`
and `sub_small` re-screened with a 768-record pool at the same step
budget (equal samples seen, one quarter the repetitions): .02/.10
and .16/.13 — not rescued. This does **not** cleanly test the
memorisation hypothesis (pool size and repetitions are confounded
at fixed steps); it shows only that more unique records at equal
samples does not help. The equal-repetitions variant (4× steps)
remains untested and is now low priority next to the trace variants,
which dominate it on the same cases.

Updated priorities after P0: (1) decomposed traces become the
canonical form for subtraction/division/binary/powers in any future
dataset build; (2) positional tasks need the RoPE control before
more format attempts; (3) §12.1's dose-response should use
`paren_complete` (partial .76/.76, scaffold-free) and the new trace
variants' bases as targets, with repetitions from §13's curves.

## 16. Scope note: position encodings (RoPE/NoPE), and what sequential training could profit

**RoPE and NoPE, in one paragraph each.** A decoder-only transformer
has no inherent notion of order: attention alone is permutation-
invariant, so every architecture must inject position information
somehow. *Absolute* (our pilot default): a learned vector per
position index is added to each token embedding — token at place 7
always gets vector #7, whatever the sequence. *RoPE* (used by the main
pipeline's Qwen3 models): no position vectors; instead query/key
vectors in attention are rotated by an angle proportional to their
position, so attention scores depend on *relative* offsets between
tokens — "three places back" is represented directly, for any
absolute place and any sequence length. *NoPE*: no position
information at all; order leaks only through the causal mask (a token
can attend to everything before it, so depth/counting cues exist
implicitly). RoPE was run here only as a *control*: if positional
tasks failed solely because of absolute positions, blaming the data
would be wrong — and since the main training already uses RoPE,
pilot conclusions drawn under absolute positions might not transfer
to the real pipeline. Architecture optimisation is otherwise out of
scope for this dataset experiment, and the control's result (RoPE at
size S: `nth_symbol` .17, `find_symbol` .27, `insert_at` .23,
`insert_after_target` .31, `ring_direct` .12 — all still
not_at_budget, `copy_digits` learnable at 90 repetitions instead of
270) says the positional failure is **not** an absolute-position
artifact. The data-side conclusion stands under both schemes.

**What sequential (simple→complex) training could profit, if the
§12.1 dose-response confirms an effect — and where to look first.**
The experiment's goal is maximal learning efficiency from the
sequential approach, so the profit taxonomy matters more than any
single accuracy number:

- *Time/iterations to threshold*: repetitions-to-0.8 per target with
  vs without prerequisites (paired; screen curves give the
  no-prerequisite baseline per case).
- *Success rate / ceiling*: final accuracy and verdict flips
  (not_at_budget → partial/learnable) attributable to ordering.
- *Model size needed*: smallest size reaching the gate with the
  constituent skills pretrained — the bundled-skill claim
  ("train basics first, then a smaller model suffices") is the
  strongest form of the hypothesis and is directly testable at S.
- *Sample efficiency*: unique records to threshold (fresh-stream
  arms), not just epochs over a fixed pool.
- *Retention*: earlier skills re-tested after each stage — sequential
  training's known risk (catastrophic forgetting) and the reason a
  replay ratio (prerequisite records mixed into later stages) is a
  tunable with its own sweep (0% / 20% / 50%).
- *Generalisation*: held-out combinations, longer scales, and
  cross-header/language transfer of the sequentially trained model
  vs the shuffled control — ordering may buy robustness even where
  final in-distribution accuracy ties.
- *Amortisation*: one prerequisite pool serves many dependents
  (`copy_*` → a dozen targets); cost accounting must charge
  prerequisite training once, shared, not per target — the fair
  frontier is total steps to *all* gates passed, sequential vs
  shuffled.

**New possibilities this opens in the training algorithm and dataset
structure**, independent of the verdict: mastery-gated stage
transitions (advance per skill on measured test, §9/§12.1) instead
of fixed epochs; per-skill repetition budgets and pool sizes as
dataset metadata (from the §13 screen, per case); canonical
decomposed answer formats (§15) as the default shape for composite
skills; modular case packs that can be enabled/replayed per stage
(the corpus's pack mechanism is the natural carrier); adaptive data
generation — failing a gate triggers generating more of that skill
at smaller scale/length, a feedback loop a shuffled corpus cannot
express; and per-skill checkpoints/evaluation as first-class
training outputs rather than one final model. The maximal-efficiency
question is therefore not only "does order help?" but "what schedule
— order, doses, replay ratio, gates — minimises total compute to
pass all gates at the smallest model size?"; §12.1's dose-response
is the first measurement of that schedule, and §15's trace variants
are its current best building blocks.

## 17. Extended repetitions for the partial band (810 epochs)

The ten partial-band cases nearest a verdict boundary were re-run at
size S with the repetitions axis extended to 810 epochs (checkpoints
10/30/90/270/810; `results/learnable_long.json`; schedule differs
from the screen run, so comparisons are best-vs-best):

| case | screen best (270 cap) | long best (810 cap) | Δ | long verdict |
|---|---:|---:|---:|---|
| `paren_complete` | .76 partial | .82 @810 | +.06 | learnable |
| `binary_trace` | .79 partial | .88 @810 | +.09 | learnable |
| `div_steps` | .79 partial | .81 @270 | +.03 | learnable |
| `cyclic_next` | .62 partial | .71 @90 | +.08 | partial |
| `binary_enc` | .57 partial | .61 @810 | +.04 | partial |
| `mul_table` | .54 partial | .54 @270 | .00 | partial (plateau) |
| `mul_large_scratch` | .60 partial | .60 @270 | .00 | partial (plateau) |
| `gcd_small` | .69 partial | .69 @30 | .00 | partial (plateau) |
| `powers_trace` | .76 partial | .73 @270 | −.03 | partial (plateau) |
| `bits_bytes` | .79 partial | .75 @270 | −.04 | partial (plateau) |

Reading: three cases cross to learnable with more repetitions
(`paren_complete` and `binary_trace` only at 810 epochs — the
screen's 270 cap was censoring them), while five plateau exactly
(Δ = 0.00 for `mul_table`/`mul_large_scratch`/`gcd_small`) and two
drift within schedule noise. Repetitions are therefore a real but
bounded lever: they rescue cases whose curve is still rising at
270, and do nothing for plateaued ones, where format/data changes
(§15) or larger pools are the remaining levers. Per-case repetition
budgets for any future dataset build should now read: traces and
`paren_complete` ≥810 epochs-over-192 (or fresh-stream equivalent),
plateaued partials get format fixes before more epochs. The RoPE
control (§16) sits in `results/learnable_rope.json`: positional
cases remain not_at_budget under RoPE, `copy_digits` reaches
mastery at 90 instead of 270 repetitions.

## 18. Thinking split: task / thinking / answer as chat messages

Reviewer suggestion, implemented as the `chat_think` header: trace
answers are rendered as one assistant turn containing
`<think>steps</think>` followed by only the final result — e.g.
`58-24` → `<think>58-24=50-20=30 ; 8-4=4</think>\n34` instead of the
single-string trace. Rationale: it matches how chat-served models
are consumed (thinking hidden, answer shown), lets evaluation score
the final answer separately from the scratchpad, and lets training
mask or weight the two parts independently. It fits the corpus's
existing message shape (`nsm/chat.py`: system/user/assistant only)
because the split lives *inside* the assistant content.

Screen (size S, `results/learnable_think.json`, content accuracy
over all assistant tokens — including the ~15 tag bytes, so read
cross-format deltas with that inflation in mind):

| case | md trace (S) | chat_think (S) |
|---|---:|---:|
| `sub_column` | .95 learnable | .96 learnable |
| `div_steps` | .79 partial @270 | .87 learnable @270 |
| `binary_trace` | .79 partial @270 (.88 @810 long) | .85 learnable @270 |

At equal 270-repetition budget the think split reaches learnable on
all three (binary_trace needs 810 repetitions in md form), but part
of the delta is tag-token inflation in the metric, and the final-
answer-only accuracy is not separated in this run — the honest
claim is "no worse, possibly reaches threshold earlier", not a
proven efficiency gain. Recommendation: adopt `chat_think` as the
canonical rendering for trace cases in any chat-served build (the
separation is free at serving time and enables final-answer
scoring and thinking-masking ablation), keep the single-string
trace for the corpus's `>`/`<` shape where no thinking channel
exists. The decisive follow-up is a final-answer-only metric
(exact match after `</think>`) on both renderings at equal steps.

## 19. Large-pool protocol: one pass over many unique exercises

Reviewer objection, accepted: a fixed 192-record pool repeated for
hundreds of epochs conflates learning with memorisation (the §13
train−test gaps ≥0.87 on finite cases are the symptom). Where the
generator is unbounded — random sequences, edits, counting, large
operand ranges — the cleaner measurement is **one pass over a
maximal fresh set**: `--pool 8192` unique records (≤6.3 epochs at
the screen's 51,840-sample budget), test set enlarged to 128
records (`--test-n 128`, exact-accuracy granularity 0.8 points),
same checkpoints in samples-seen. For finite universes (times
table: 81 payloads; factorial: 11) the pool is capped by the
combination count × surface variants, and held-out-combination
splits (§5 of DATA) remain the memorisation guard — there,
repetitions over the *universe* are unavoidable and should be
reported as such. Earlier pool-768 probe (equal samples, quarter
repetitions) is not this protocol and is superseded by it.

Status at time of writing: protocol implemented (`learnable.py
--pool/--test-n`); the rerun for the contested+partial subset is
queued behind the still-running L-long correction runs to avoid
GPU contention (the contention itself caused the earlier stalls).
Results will land here as a verdict table vs the 192-pool screen —
cases whose verdict flips under fresh data were memorisation
artefacts; cases unchanged are budget/format-bound as before.
