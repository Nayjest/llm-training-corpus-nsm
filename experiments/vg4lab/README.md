# Four candidates for vg4 on dataset 0.36.0

This branch holds the experiment against `vg3.1` at `2526fcbf`. The control and all four candidates
use the same whole-word tokenizer, seed 0, C-e10 recipes for S, M and L, ten text epochs
and the standard chat phase with late averaging. Choose the highest arithmetic mean of
the three **numbers passed on chat benchmark 7.0.0 (2,818 questions per size)** if it
beats the control. Use one architecture for all sizes. Transfer and speed are secondary.
One seed gives a decision under this rule, with no estimate of between-seed variance.

| Arm | Change from vg3.1 | How it fits the budget |
| --- | --- | --- |
| `base` | [Current model](../../training/value_gated.py) | 8,910,533 / 17,297,286 / 36,309,896 trainable parameters |
| [ffn](ffn.py) | [Layerwise FFN placement](https://arxiv.org/abs/2508.17734). Keep attention at both ends and redistribute the two outer GEGLUs to the middle layers. | Reuse the initialized channels in groups of eight. Omit two unused norms. |
| [canon](canon.py) | [Canon-A](https://arxiv.org/abs/2512.17351). A residual four-tap causal depthwise filter feeds attention and its head gates in each layer. | Cut eight channels per six layers, rounding up. |
| [attnres](attnres.py) | [Block Attention Residuals](https://arxiv.org/abs/2603.15031). Read over the embedding, completed two-layer blocks and partial sums. | Trim eight GEGLU channels for the learned depth queries. |
| [delta](delta.py) | [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791). Replace softmax in one middle layer with a recurrent update with separate erase and write gates. Keep rotary projections, value mixing and the head gate. | Trade 64 GEGLU channels for rank-48 gate projections. |

These are adaptations at the project's scale. The experimental cache implementations target greedy generation.
Each candidate must have 99.9% to 100% of its control's parameter count.

## Verification

- [prepare.py](prepare.py) asks the production trainer for the actual token IDs, loss masks and
  chat targets, including books, contrast examples and instruction rows. The digest covers all of those tensors.
- [run.py](run.py) uses the production training loss, optimizer, schedule, compiled text decoder,
  fused GEGLU and chat training. It skips intermediate evaluations and model export.
  Each result includes machine type, timings, input metadata, answers and end-of-turn flags.
- [analyze.py](analyze.py) checks for exactly 15 completed runs, one shared input digest,
  identical schedules, token counts, tokenizer and parameter bounds. It regrades each response
  against the pinned benchmark, then reports paired gains and losses.

Run `python -m unittest discover -s experiments/vg4lab` for the CPU checks.
Run `python -m experiments.vg4lab.analyze` here to check archived results without a GPU.
The [cloud manifest](full.yml) describes a paid rerun from a fresh results directory.
It requires the release access inventories and tokenizer with SHA-256
`3a62ac3920c8a58e1e55c893db23d3600af03122fb40ea0e8528c96917c7bebc`.

## Matched throughput

[One RTX 3090](speed/gpu.json), 300 W, same process and synthetic 32 × 512 input on every pass.
The [timing code](speed_check.py) runs the full compiled text forward, backward, clipping
and fused AdamW with the learning rate set to zero. Discard 32 warmup steps.
Use the median time of three 32-step intervals for each model with 511 targets per row.
The reference for each size averages the control's rates before and after the other four.
Average the three relative changes equally. Individual full-run times on different machines
also reflect clock limits and cannot isolate a change in the model.

| Model | S targets/s | M targets/s | L targets/s | Mean change |
| --- | ---: | ---: | ---: | ---: |
| vg3.1 | 433,403 | 267,833 | 148,469 | — |
| FFN | 446,812 | 278,709 | 152,496 | +3.3% |
| Canon-A | 405,557 | 251,712 | 141,577 | −5.7% |
| Attention Residuals | 393,181 | 241,446 | 133,535 | −9.7% |
| Gated DeltaNet-2 | 379,082 | 238,898 | 136,534 | −10.5% |

