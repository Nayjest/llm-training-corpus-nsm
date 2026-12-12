# Symbolic foundations — an experiment, not (yet) a dataset

Seventy-four seeded case families (L0–L4) that break arithmetic and symbol
handling into small pieces: copy a spaced sequence, mirror it, count ones,
add to ten, to a hundred, multiply, divide with remainder, change base,
shift a byte, walk a ring one step at a time. Each case is rendered in
**five header shapes** (Markdown `# Title`, hashtag `#Title`, plain title,
ALL-CAPS title, and a chat template) and **four languages** (en, uk, es,
pl) from one seed, so the same canonical problem appears under twenty
surface combinations. Answers are recomputed from the rendered text by a
validator (`cases.verify`), in the spirit of the main corpus: a record
whose answer cannot be read back from its own text fails.

This folder is a self-contained experiment. It does not touch `nsm/` or
`datasets/`; `python -m nsm.diff` against the base branch is unchanged.
Whether any case graduates into the main dataset is a separate decision
(see REPORT.md §6 for the integration checklist against
`docs/extending.md`).

## Layout

```
experiments/symbolic_foundations/
  cases.py            generators (74 cases, levels L0-L4, prereq graph),
                      headers, rendering, the text-alone validator
  strings.yaml        all language data: titles, clause templates (2-3
                      formulations per case per language), intent frames,
                      yes/no words, chat system line
  probe_tokenizer.py  how the main corpus's BPE treats digit sequences
  train_tiny.py       a ~0.9M-parameter byte-level GPT; shuffled / staged
                      (optionally mastery-gated) training, ablation by drop
  run_matrix.py       the six-condition ablation matrix
  transfer.py         symbolic-first vs NSM-only pilot on datasets/en
  audit.py            v1-condition audit: overlap, floors, budgets (REPORT §9)
  learnspeed.py       v2: pretrain -> target learning curves, scrambled control
  gated.py            v3: mastery-gated pretrain dose, matched-step control
  digit_patch.py      no-digit-merge tokenizer patch + token-cost probes
  digit_patch_train.py  downstream A/B pilot of the patch (orig vs patched)
  tokenizers/         the patched bpe8k-nodigitmerge tokenizer
  charts.py           img/dependency-graph.svg, img/results.svg (stdlib SVG)
  test_cases.py       every case × language × header recomputes from text
  results/            committed run outputs (JSON): matrix, transfer, probe
  img/                the charts below
  RESEARCH.md         what the literature changed in this design
  REPORT.md           pilot results, conclusions, limits, next steps (§9: audit + v2/v3)
```

## Quick start

```bash
python -m experiments.symbolic_foundations.cases --lang uk --cases mul_table,copy_digits --n 2 --print
python -m experiments.symbolic_foundations.probe_tokenizer
python -m unittest experiments.symbolic_foundations.test_cases
python -m experiments.symbolic_foundations.train_tiny --mode staged --mastery 0.5 --steps-per-level 300 --out experiments/symbolic_foundations/results/staged.json
python -m experiments.symbolic_foundations.run_matrix      # ~8 minutes on one GPU
python -m experiments.symbolic_foundations.transfer        # ~5 minutes
python -m experiments.symbolic_foundations.charts
```

Training needs PyTorch (`training/requirements.txt`); generation and the
validator are standard-library only, like the corpus.

## The case catalogue

Levels are a hypothesis about learning order, drawn as a graph in
[`img/dependency-graph.svg`](img/dependency-graph.svg) and tested by
ablation in REPORT.md. L0 is grounding (one token per symbol: copy,
mirror, reverse, count, find, nth, UTF-8 bytes). L1 turns counting into
operations (ones, small sums, subtraction, brackets, the times table,
multiplication as addition, cyclic groups). L2 is structure (division
and remainder, binary/hex/octal, powers, primes, partitioning, sorting,
digit sums). L3 is composition (large multiplication direct and as a
scratchpad, precedence, byte shifts, progressions, gcd). L4 is
iteration (a walker on a ring, direct and as multi-turn chat, factorial,
Collatz steps).

Two deliberate length axes run through every case: `scale` (small /
medium / long / extrapolate) and, for finite universes such as the times
table, held-out combinations in the test split. Training includes a few
long sequences on purpose (priming, RESEARCH.md); the test split always
includes longer-than-trained scales, reported separately as `by_scale`.

## Mastery instead of fixed steps

`train_tiny --mode staged --mastery 0.5` advances to the next level only
when the level's own held-out cases reach the exact-answer threshold
(extra rounds on the cumulative pool, capped by `--mastery-rounds`). The
level boundaries are therefore set by measured assimilation, not by a
hand-picked step count — the protocol the report recommends for any
future integration, and the one `run_matrix`'s fixed-step staged run is
compared against.
