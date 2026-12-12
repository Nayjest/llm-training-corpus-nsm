# Symbolic foundations: pilot report

## 1. Question

Do small, checkable "foundation" exercises — copying and reversing symbol
sequences, counting ones, adding, multiplying, changing base, iterating
one step at a time — make a small language model learn the *next* skill
faster, and can the resulting prerequisite graph be trusted enough to
sequence a curriculum by it? A secondary question: does any of it help
the main corpus's text rules learn faster at equal training cost?

## 2. What was built

- 56 case families in five hypothesised levels L0–L4 (74 since the
  newline/dash/bullet/arrow formats (§3), bracket-balancing and
  sequence-edit families (§11) were added)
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
