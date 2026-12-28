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

## Next candidates

1. **Dynamic interpolation** uses a bounded sigmoid per token and head.
   It won all nine early validation pairs on both releases (+1.61 points
   and −2.3% throughput on 0.26.0). Test at LR 0.001 through chat.
2. **Per-head interpolation** uses one learned weight per head. Check
   whether it captures the gain without a new projection.
3. **[Dynamic short convolutions](https://arxiv.org/abs/2606.03825)** mix
   recent tokens before attention. Test retrieval, throughput and cache
   correctness under the same parameter ceiling.

Require a common improvement across sizes on the final benchmark, with
paired timing on the same GPU. Treat early validation as a screening signal.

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
