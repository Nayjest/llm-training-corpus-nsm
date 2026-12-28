# Which changes to Value + Gated are worth keeping?

**Use one recipe for all sizes.** Keep scalar interpolation and peak AdamW LR
0.001. [PR #489](https://github.com/Nayjest/llm-training-corpus-nsm/pull/489)
accelerates long text training. None of the tested changes established a
better final benchmark score across S, M and L.

## Four directions

| Direction | Result | Decision |
|---|---|---|
| Architecture | Selective additive reuse of first-layer values (SAT) with higher LR led validation by 3.05 percentage points at 600 updates. The final greedy benchmark fell by 18.33 checks out of 977. | Keep scalar Value + Gated. |
| Optimizer | Raising LR to 0.0012 alone won all nine early comparisons on each release. After chat it won three of nine benchmark pairs and lost one check on average. The Muon hybrid cut throughput by 11.6% in the short test. | Keep AdamW at 0.001. |
| Reasoning | The four-language screen averaged 198.78, 196.00 and 192.44 of 925 with the original prefix, standard refinement and contrastive refinement. No model solved an entire held-out trio. | Drop this contrastive loss. |
| Training speed | On 0.26.0 the compiled decoder processed 34.2% more training tokens per second after warm-up, with +0.01 points validation accuracy. Including compilation, 600 updates took 29.3% longer. | Compile only long eligible runs. Inference is unchanged. |

## Full comparison on 0.26.0

Each size averages seeds 0–2. All 27 runs used the same six languages,
tokenizer, ten text epochs and 5% chat tail. L also had 96 instruction
updates. Inputs and assistant masks matched within each triple. Every arm
compiled the decoder. All 26,379 greedy answers were scored again from the
saved outputs. These runs predate the book mix, scheduled instructions and
0.27.0/0.28.0 releases.

| Recipe | S passed / 977 | M passed / 977 | L passed / 977 | Mean passed / 977 | Exact validation answers | Exact probe answers |
|---|---:|---:|---:|---:|---:|---:|
| Value + Gated, LR 0.001 | **380.00** | 385.00 | **415.67** | **393.56** | 86.70% | 85.44% |
| Value + Gated, LR 0.0012 | 369.67 | **393.00** | 415.00 | 392.56 | 86.70% | 85.52% |
| SAT, LR 0.0012 | 359.00 | 380.33 | 386.33 | 375.22 | **87.23%** | **86.76%** |

At equal higher LR, SAT lost 17.33 checks to scalar mixing. Against the
original recipe, its largest losses were grounding (5 of 66 fewer), unseen
wordings (4.78 of 240 fewer) and familiar wordings (2.89 of 80 fewer).
It gained 0.89 of 28 on belief and 0.56 of 12 on logic but lost 1 of 30
on counting. Small categories and three seeds limit these comparisons.

## Three challengers on 0.28.0

**Keep the scalar decoder across sizes.** Short convolutions beat the baseline
by 2.33 checks on average but lost 8 on L and reduced training throughput by 9.6%.
Per-head mixing lost 3.33 checks. Token-dependent mixing lost 6.22.

| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins–ties–losses | Valid exact | Probe exact | Warm targets/s vs base | Wall time vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Value + Gated | 278.67 | 289.00 | 322.00 | 296.56 | reference | 67.13% | 69.58% | reference | reference |
| Per head | 274.00 | 295.33 | 310.33 | 293.22 | 3–1–5 | 67.60% | 69.72% | +0.9% | -0.5% |
| Per token and head | 274.00 | 285.00 | 312.00 | 290.33 | 4–0–5 | 67.86% | 70.05% | -1.1% | +2.6% |
| Dynamic QKV convolution | 292.67 | 290.00 | 314.00 | 298.89 | 4–1–4 | 68.76% | 70.91% | -9.6% | +17.9% |

Scores count checks passed after chat. Each size averages three seeds.
Wins, ties and losses compare each candidate with the baseline in the same
nine groups. Valid and probe measure exact answers averaged over six
languages. Warm speed counts non-padding text targets per second after the
first 100 updates. Wall time includes compilation, chat and evaluation,
excluding shared setup. Percentage changes average same-GPU ratios.

Each of the nine size and seed pairs ran all four decoders on one RTX 3090
or 3090 Ti in rotating order. All 36 runs used the six-language 0.28.0
release, the same tokenizer, the book mix, AdamW at 0.001, one text epoch
(2,673 updates) and 134 chat updates with scheduled instructions.
Within each seed, packed text, chat IDs and loss masks matched across all
sizes and variants. We re-scored all 35,172 saved greedy answers.

Each layer after the first learns one weight for mixing the current
values with those from the first layer. The first two candidates use separate
weights per head, either fixed across tokens or predicted for each token.
The [convolution](https://arxiv.org/abs/2606.03825) adds a causal four-token
filter to Q, K and V. All models fit the same parameter ceiling per size.

The runs predate decoder version tags. The baseline corresponds to
[`value_gated` v1 (`vg1`)](https://github.com/Nayjest/llm-training-corpus-nsm/pull/498).
The three challenger names identify experimental variants only.

The convolution gained 14 checks on S and 1 on M. The S differences were
0, −4 and +46. Across all sizes, excluding one seed at a time moved the
mean gain between −0.50 and +6.50. It lost one counting check out of 30
on average. This implementation uses four PyTorch shifts. The paper's
fused kernel was outside this comparison.

All three raised exact validation accuracy. None earned a switch after
one epoch. Only revisit convolutions if a faster kernel closes the speed
gap. Then compare a full training schedule against the same baseline on
all sizes before changing the default.

[Results by seed, skill and language](https://github.com/Nayjest/llm-training-corpus-nsm/blob/3c36f1da0be1d03fcfd0627721fdeb77548c12c6/experiments/arch028/RESULTS.md) and
[provider charges](https://github.com/Nayjest/llm-training-corpus-nsm/blob/3c36f1da0be1d03fcfd0627721fdeb77548c12c6/experiments/arch028/results/cost.json) cover all nine rentals
($1.019). Run `python -m experiments.arch028.analyze --check` at
[the archive revision](https://github.com/Nayjest/llm-training-corpus-nsm/blob/3c36f1da0be1d03fcfd0627721fdeb77548c12c6/experiments/arch028/README.md) to reproduce the tables.

## Evidence

- [Short studies and costs](https://github.com/Nayjest/llm-training-corpus-nsm/blob/271f1ee4d78244c491fb5e800401c0b0abffe38a/experiments/gated/results.md) cost $1.477 across five launches.
- [Complete tables by epoch, seed, skill and language](https://github.com/Nayjest/llm-training-corpus-nsm/blob/951f369ec0c990f29c41a388acbf55d97c54b52e/experiments/confirm_sat/RESULTS.md)
  and [the charge breakdown](https://github.com/Nayjest/llm-training-corpus-nsm/blob/951f369ec0c990f29c41a388acbf55d97c54b52e/experiments/confirm_sat/cost.json)
  cover the $4.949 confirmation, including a failed boot and one restart
  after a GPU stalled during chat. Only completed trials count toward quality.
- Run `python -m experiments.confirm_sat.analyze --check` at
  [the complete results revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/951f369ec0c990f29c41a388acbf55d97c54b52e/experiments/confirm_sat)
  to verify the pairings, parameter limits, scores and tables. The last L
  control finished after the speedup merged. [Launch code](https://github.com/Nayjest/llm-training-corpus-nsm/tree/49df8f8300780c62d17484001897789a4c6c1f8c/experiments/confirm_sat).
