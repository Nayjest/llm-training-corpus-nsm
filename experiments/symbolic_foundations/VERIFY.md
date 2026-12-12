# Verify the experiment, step by step

[README](README.md) · [DATA](DATA.md) · **VERIFY** · [RESEARCH](RESEARCH.md) · [REPORT](REPORT.md)

Each step names its purpose, the exact command, the artifact it
produces or checks, and the pass criterion. Steps 0–5 are cheap
(seconds to a couple of minutes, standard library plus the committed
tokenizer); steps 6–11 retrain models and take minutes each. Windows
commands assume the repo convention (`PYTHONIOENCODING=utf-8`,
`PYTHONPATH=.`); on Unix drop the `$env:` prefixes.

## Step 0 — environment

```powershell
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # steps 6+ only
```

Generation, validation, probes and the audit's non-training parts need
only the standard library plus `tokenizers` (for steps 4–5); training
steps need PyTorch as in `training/requirements.txt`. Run everything
from the repository root of this branch.

## Step 1 — look at the data

Purpose: see what a record is before trusting any number about it
([DATA §1](DATA.md#1-anatomy-of-one-record),
[DATA §3](DATA.md#3-clauses-frames-headers-languages)).

```powershell
python -m experiments.symbolic_foundations.cases --lang uk --cases copy_newline,insert_at,paren_complete --headers md,chat --n 1 --print
python -m experiments.symbolic_foundations.cases --lang en --cases mul_table,copy_arrow_long --n 2 --print
```

Expected: readable records in the shapes shown in DATA §1, ending
`0 failed verification`. Fail criterion: any `VERIFY FAIL` line or a
record whose answer a reader cannot derive from its prompt.

## Step 2 — validator and contract tests

Purpose: prove every case in every language/header recomputes from
its text ([DATA §9](DATA.md#9-the-validator-what-it-recomputes)).

```powershell
python -m unittest experiments.symbolic_foundations.test_cases
```

Expected: `OK` (7 tests). This covers all cases × 4 languages ×
all headers × both splits at seeds 7/99, determinism, header shapes,
context budget, prerequisite level ordering, and that every case has
a `DESCRIBE` line feeding the [DATA catalogue](DATA.md#8-case-catalogue).

## Step 3 — fresh-seed audit

Purpose: re-run the audit that found v1's defects; confirm the fixes
([REPORT §9](REPORT.md#9-addendum-audit-of-v1-conditions-and-learn-speed-reruns-v2v3)).

```powershell
python -m experiments.symbolic_foundations.audit
# -> results/audit.json
```

Expected: `validator: {'total': 7400, 'failed': 0}`; overlap 0/400 for
every enforced finite case (`compare_vals` is the documented
exception); untrained floor ≈ 0 exact / ≈0.005 token; v1 budgets
recorded. Any validator failure here fails the whole experiment —
do not proceed to training steps.

## Step 4 — tokenizer probe

Purpose: verify the token-cost claims ([DATA §6](DATA.md#6-sequence-formats-and-their-token-costs),
[REPORT §3](REPORT.md#3-tokenizer-findings-question-1-of-the-brief)).

```powershell
python -m experiments.symbolic_foundations.probe_tokenizer --out experiments/symbolic_foundations/results/probe_tokenizer.json
```

Expected pieces include packed digits `['12', '3', '45', …]`, spaced
digits one token each, newline `['1', '\n', '2', …]`, arrows with `-`
and `>` separate. The JSON overwrites the committed
`results/probe_tokenizer.json` with identical numbers.

## Step 5 — digit patch

Purpose: verify the no-digit-merge patch and its costs
([REPORT §10](REPORT.md#10-tokenizer-patch-point-stop-digits-sticking-together)).

```powershell
python -m experiments.symbolic_foundations.digit_patch
```

Expected: `dropped 97 merges`; patched pieces `['1','2','3',…]` for
packed digits, unchanged spaced digits; inflation +0.39% on the NSM
sample and +4.46% on symbolic records (`results/tokenizer_patch.json`).
Artifact: `tokenizers/bpe8k-nodigitmerge/tokenizer.json` (committed;
regenerating must reproduce it byte-for-byte up to JSON formatting).

## Step 6 — tiny training smoke

Purpose: end-to-end sanity of the training/eval loop before believing
any curve ([DATA §7](DATA.md#7-training-pools-what-each-script-actually-feeds)).

```powershell
python -m experiments.symbolic_foundations.train_tiny --name smoke --steps 60 --n-per-case 40 --eval-per-case 8
```

Expected: finishes in seconds, prints mean exact ≈ 0.00–0.05 (60 steps
is deliberately far below mastery). A crash, NaN loss, or nonzero-exit
without output is a fail.

## Step 7 — ablation matrix (REPORT §4)

```powershell
python -m experiments.symbolic_foundations.run_matrix --steps 900 --steps-per-level 300
# ~8 minutes on one GPU -> results/{shuffled_all,staged,drop_L0,drop_copy,mul_direct,mul_scratch}.json, results/matrix.json
```

Expected (seed 0, reference hardware): shuffled exact ≈0.068 token
≈0.473; staged ≈0.112/0.496 (1500 steps — the budget confound is the
point, §9.1); drop_L0/drop_copy close to shuffled on dependents.
Small numeric drift across GPUs is acceptable; order-of-magnitude
differences are not — investigate before citing.

## Step 8 — learn-speed v2 (REPORT §9)

```powershell
python -m experiments.symbolic_foundations.learnspeed --targets nth_symbol
python -m experiments.symbolic_foundations.learnspeed --targets mul_as_add
python -m experiments.symbolic_foundations.learnspeed --targets ring_direct
# -> results/learnspeed.json (merged across the three calls)
```

Expected: per-arm curves in the JSON; summary AUCs in the ranges of
REPORT §9's v2 table (nth semantic slightly above controls, within
noise; mul_as_add content saturated ≈0.89 all arms).

## Step 9 — gated pretrain v3 (REPORT §9)

```powershell
python -m experiments.symbolic_foundations.gated
# -> results/learnspeed_gated_nth.json
```

Expected: prerequisite criterion reached at 450 pretrain steps on
seed 0; AUCs ≈ gated 0.238 / matched 0.194 / none 0.188 (±0.04).
Criterion not reached within the 1000-step cap on your hardware is
reportable drift, not a pass.

## Step 10 — transfer pilot (REPORT §5)

```powershell
python -m experiments.symbolic_foundations.transfer
# ~5 minutes -> results/transfer.json
```

Expected: `nsm_only` exact ≈0.20 > `symbolic_first` ≈0.16 at equal
total steps (the negative pilot result). Reversing the inequality at
this scale would contradict REPORT §5 and must be investigated, not
celebrated silently.

## Step 11 — digit-patch downstream pilot (REPORT §10)

```powershell
python -m experiments.symbolic_foundations.digit_patch_train --steps 600
python -m experiments.symbolic_foundations.digit_patch_train --steps 800 --nsm 0 --out experiments/symbolic_foundations/results/tokenizer_patch_symbolic_only.json
```

Expected: both arms train; patched per-byte NLL within ±0.01 of
original on NSM valid; symbolic exact ≈0 in both (underpowered pilot
by design — the step's pass criterion is "runs and matches REPORT
§10's ranges", not "patched wins").

## Step 12 — docs and charts regenerate cleanly

```powershell
python -m experiments.symbolic_foundations.catalogue
python -m experiments.symbolic_foundations.build_catalogue
python -m experiments.symbolic_foundations.charts
python -m experiments.symbolic_foundations.curve_charts
python -m experiments.symbolic_foundations.report_tables
git status --short   # expect no changes under experiments/ beyond results/ you regenerated
```

## Step 13 — learnability screen (REPORT §13)

Purpose: per-case trainability at two sizes and optimal repetitions,
the precondition for testing the key hypothesis with optimised
parameters ([DATA §7](DATA.md#7-training-pools-what-each-script-actually-feeds)).

```powershell
python -m experiments.symbolic_foundations.learnable --sizes S --range 0:19   # then 19:37, 37:56, 56:74
python -m experiments.symbolic_foundations.learnable --sizes L --range 0:19
# -> results/learnable.json (merged across chunks)
```

Expected: one line per case/size with best test content accuracy,
optimal repetitions (earliest checkpoint within 0.02 of best) and
verdict (learnable ≥0.8 / partial ≥0.5 / not_at_budget). Chunk timing
varies with GPU contention; a case that takes >10× the median needs
its pool lengths checked before its verdict is trusted.

Expected: catalogue table unchanged (it is generated from
`cases.py`), both SVGs redrawn identical in content.

## Traceability: report claim → artifact → step

| REPORT claim | artifact | verified at |
|---|---|---|
| §3 token costs per format | `results/probe_tokenizer.json` | step 4 |
| §3/§10 patch cost +0.39% / +4.46%, 97 merges | `results/tokenizer_patch.json`, `tokenizers/bpe8k-nodigitmerge/meta.json` | step 5 |
| §4 matrix numbers | `results/matrix.json` + per-condition JSON | step 7 |
| §4.4 length cliff by scale | `by_scale` fields in matrix per-case results | step 7 |
| §5 transfer pilot | `results/transfer.json` | step 10 |
| §9 audit (overlap, floors, budgets, validator) | `results/audit.json` | step 3 |
| §9 v2 learn-speed AUCs | `results/learnspeed.json` | step 8 |
| §9 v3 gated AUCs | `results/learnspeed_gated_nth.json` | step 9 |
| §10 downstream patch pilot | `results/tokenizer_patch_train.json`, `..._symbolic_only.json` | step 11 |
| §11 new families pass validator | `test_cases.py` + audit totals | steps 2–3 |
| §13 learnability screen (both sizes) | `results/learnable.json`, `results/learnable_summary.md` | step 13 |
| §14 artifact inventory | `results/MANIFEST.json` (regenerate: `python -m experiments.symbolic_foundations.manifest`) | step 12 |
| §15 P0 variants (traces/scaffolds) | `results/learnable.json` (162 runs), `results/learnable_pool768.json` | step 13 with `--cases sub_column,div_steps,binary_trace,powers_trace,nth_indexed,insert_at_indexed,insert_after_marked` and `--pool 768` |

What verification cannot do: steps 7–11 reproduce *pilot-scale*
numbers on your hardware; they do not upgrade single-seed pilot
claims into settled ones. REPORT §9's protocol list is the boundary
between what is verified here and what remains open.
