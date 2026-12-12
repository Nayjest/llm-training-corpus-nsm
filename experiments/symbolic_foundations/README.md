# Symbolic foundations — an experiment, not (yet) a dataset

Seventy-four seeded case families (L0–L4) break arithmetic and symbol
handling into small pieces: copy a spaced sequence, insert a digit at a
position, balance brackets, add ones, multiply, change base, shift a
byte, walk a ring one step at a time. Each case is rendered from one
seed in **five header shapes** and **four languages**, and every answer
is recomputed from the rendered text by a validator. The experiment
asks whether foundational cases make dependent skills learn faster —
and, after a full audit and two reruns, reports that at pilot scale
they do not demonstrably do so ([REPORT §9](REPORT.md#9-addendum-audit-of-v1-conditions-and-learn-speed-reruns-v2v3)).

This folder is self-contained. It does not touch `nsm/` or `datasets/`.

## Documentation map

| page | what it answers |
|---|---|
| [DATA](DATA.md) | **What is the training data?** Record anatomy, generation/seeds, payload fields, splits, scales, headers, token costs per format, the pool every training script actually feeds, the validator's recomputation rules, and the generated [case catalogue](DATA.md#8-case-catalogue). |
| [VERIFY](VERIFY.md) | **How do I check each step myself?** Thirteen numbered steps (inspect → validate → probe → patch → train → rerun matrix/learn-speed/gated/transfer/pilots → regenerate docs), each with command, expected artifact and pass criterion, plus a claim→artifact→step traceability table. |
| [REPORT](REPORT.md) | **What was found?** Pilot results (§4–§5), tokenizer findings (§3), the v1 audit and its bugs (§9), learn-speed v2/v3 (§9), the tokenizer-patch point (§10), bracket/sequence-edit families (§11), conclusions and the integration criteria (§6). |
| [RESEARCH](RESEARCH.md) | **Why is it designed this way?** Literature (Lee et al. 2307.03381; Dziri et al. 2305.18654; Nye et al. 2112.00114; Jelassi et al. 2306.15400; McLeish et al. 2405.17399) and the five design corrections it forced. |

## The logic, in one diagram

```mermaid
flowchart LR
  P["payload<br/>seeded, language-neutral"] --> R["render<br/>clause × intent frame × header<br/>4 languages"]
  R --> V{"validator<br/>recompute answer<br/>from text alone"}
  V -->|pass| D["training pools<br/>cases.py records / fresh batches<br/>+ optional NSM records"]
  V -->|fail| X["record rejected<br/>test_cases / audit"]
  D --> T["tiny models<br/>byte-GPT (matrix, learnspeed, gated)<br/>Qwen3-BPE (transfer, patch pilot)"]
  T --> M["metrics<br/>exact / content-token / per-byte<br/>by case, scale, checkpoint"]
  M --> A["ablations<br/>drop / scrambled / staged-vs-shuffled<br/>none vs semantic pretrain"]
  A --> REP["REPORT.md<br/>claims traced in VERIFY.md"]
  TOK["corpus BPE probe"] --> R
  TOK --> PATCH["no-digit-merge patch<br/>cost +0.39% NSM tokens"]
  PATCH --> T
```

The arrows that are hypotheses, not plumbing: `ablations → REPORT`
(prerequisite edges, REPORT §9) and `PATCH → T` (downstream benefit,
REPORT §10). Everything left of `training pools` is deterministic and
checked by [VERIFY steps 1–5](VERIFY.md#step-1--look-at-the-data).

## Quick verification path

```bash
python -m experiments.symbolic_foundations.cases --lang uk --cases insert_at,paren_complete --print   # step 1: look
python -m unittest experiments.symbolic_foundations.test_cases                                        # step 2: contract
python -m experiments.symbolic_foundations.audit                                                      # step 3: fresh-seed audit
python -m experiments.symbolic_foundations.probe_tokenizer                                            # step 4: token costs
python -m experiments.symbolic_foundations.digit_patch_train --steps 60 --nsm 0                       # step 6-ish: smoke
```

Full numbered path with expected outputs: [VERIFY](VERIFY.md). Data
details behind every command: [DATA](DATA.md).

## Layout

```
experiments/symbolic_foundations/
  cases.py             generators (74 cases, levels, prereq graph, DESCRIBE),
                       headers, rendering, text-alone validator
  strings.yaml         language data: titles, clauses, intent frames, yes/no
  catalogue.py         regenerates DATA.md's case table from cases.py
  probe_tokenizer.py   corpus BPE: how formats/digits tokenise (VERIFY step 4)
  digit_patch.py       no-digit-merge tokenizer patch (VERIFY step 5)
  digit_patch_train.py downstream A/B pilot of the patch (REPORT §10)
  train_tiny.py        ~0.9M byte GPT; shuffled/staged/mastery training, ablations
  run_matrix.py        six-condition matrix (REPORT §4, VERIFY step 7)
  learnspeed.py        v2 learn-speed curves with scrambled control (§9)
  gated.py             v3 mastery-gated pretrain test (§9)
  audit.py             v1-condition audit: overlap, floors, budgets (§9, step 3)
  transfer.py          symbolic-first vs NSM-only pilot (REPORT §5)
  charts.py            img/dependency-graph.svg + img/results.svg (stdlib SVG)
  test_cases.py        contract tests (VERIFY step 2)
  tokenizers/          patched bpe8k-nodigitmerge tokenizer + meta
  results/             committed run artifacts (JSON) — see VERIFY traceability
  img/                 dependency graph and results charts
  DATA.md  VERIFY.md  RESEARCH.md  REPORT.md
```

Training needs PyTorch (`training/requirements.txt`); everything else
is standard library (plus `tokenizers` for the tokenizer steps).

## Headline results (details and caveats in REPORT)

- Tokenizer: only space gives 1 token/element; comma, newline and
  dash cost 1.9, arrows 2.8, bullets 2.9 ([DATA §6](DATA.md#6-sequence-formats-and-their-token-costs)).
  The no-digit-merge patch costs +0.39% tokens on NSM text; downstream
  benefit unproven at pilot scale (REPORT §10).
- Curriculum: staged ≈ shuffled; dropping prerequisites does not
  measurably slow dependents at pilot scale — the prerequisite graph
  is demoted to a hypothesis with two supported edges (REPORT §4.2, §9).
- Boundaries: large multiplication is reached neither directly nor as
  a scratchpad at minute scale; length, not operation choice, is the
  sharpest cliff (REPORT §4.3–4.4).
- Integration into the main dataset is **not** recommended on this
  evidence; REPORT §6 states the full-scale A/B required.
