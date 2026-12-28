# Structural comparisons for the packed decoder

[structural.py](structural.py) implements five independent model changes.
Use the same tokenizer, data, schedule, scale and seed as the packed
control. Build a fresh model for each arm. The transform acts in place
and must precede device transfer and optimizer construction.

```python
from experiments.fast_study.model import build
from experiments.fast_study.structural import transform

net = transform(build(cfg, vocab, eos, seed, "packed"), "taper")
```

Save the arm name and recipe beside the training state. Recreate the same
arm before calling `load_state_dict`. The experiment supports that research
checkpoint path only. Standard Qwen3 export and the packing control's
`unpack` function assume other shapes or connectivity.

## What changes

* **taper** moves whole SwiGLU channels from later layers to their mirrored
  earlier layers. It preserves the corresponding gate and up rows and down
  column, with no new random draws. For layer `i` of `L` starting at zero,
  the width follows `f × (1 + 0.5 cos(π i / (L − 1)))` with mirrored
  rounding to multiples of 16. The sum stays exactly `L × f`.
  [Tapered Language Models](https://arxiv.org/abs/2606.23670) reports
  improvements at larger scales. [A second comparison](https://arxiv.org/abs/2608.02064)
  finds a much smaller cosine effect. Matrix shapes and peak activations
  change even at equal projection FLOPs.
* **recursive** evaluates the first block once, the entire sequence of
  middle blocks twice, then the last block once. Repeated calls share
  parameters and AdamW state. Every call has its own KV slot. At fixed
  targets, block work and KV memory grow by `(2L − 2) / L`, from 1.5× for
  4XS to 1.8× for L. This is a test of extra computation per parameter.
* **factor** replaces the tied vocabulary matrix by a token table of rank
  `r = d / 2` and an initially scaled orthogonal projection shared in both
  directions. With vocabulary size `V` and hidden width `d`, the savings
  are `V(d − r) − dr` parameters. Each additional SwiGLU channel costs
  `3d`. Distribute whole channels over the blocks, preferring multiples
  of eight. Lookup now requires a projection at every position. Output
  projection savings apply only to scored positions, while larger FFNs run
  everywhere. Count both maps when reporting the vocabulary budget.
  [Squeezing More from Limited Data with Recursive Transformers](https://arxiv.org/abs/2608.26973)
  motivates the previous two tests. Its vocabulary maps are untied and
  its compute budget differs. We isolate the two mechanisms here.
* **shift** adds `0.25 × V[t−1]` after scaled dot-product attention in
  each block, with zero at the start or behind left padding. It reuses
  the cached values for incremental decoding. This fixed one-step path
  is inspired by the local mixing in [Canon layers](https://arxiv.org/abs/2512.17351).
  Its coefficient and placement are experimental. It adds memory traffic
  and a scaled addition per channel. As in the control, packed records
  share their row's causal context.
* **gated** uses one learned gate `2 × sigmoid(wₕ z)` per attention head
  after SDPA, where `z` is the input after the attention RMSNorm.
  Zero initial gate weights give unit multipliers. This adapts
  [Gated Attention](https://arxiv.org/abs/2505.06708). Removing
  `8 × ceil(L × heads / 24)` channels from the last FFN covers the cost
  of the gates. Extra projections and pointwise operations can reduce
  throughput despite the parameter cap.

## Size checks

Counts below use the 8,192-entry vocabulary and unique trainable parameters.
Packed, taper, recursive and shift all have the control count.
The L shape comes from [qwen3-l-c-e10.toml](../../training/configs/qwen3-l-c-e10.toml).
These checks exercise shapes independently of the data layout in each file.

| Size | Control | Factor | Gated | Block calls, control → recursive |
|:--|--:|--:|--:|:--|
| 4XS | 738,112 | 737,984 | 737,088 | 4 → 6 |
| 3XS | 1,266,784 | 1,266,688 | 1,265,632 | 4 → 6 |
| 2XS | 2,328,960 | 2,328,960 | 2,327,424 | 6 → 10 |
| XS | 4,451,520 | 4,451,328 | 4,450,368 | 6 → 10 |
| S | 8,918,272 | 8,917,760 | 8,914,176 | 8 → 14 |
| M | 17,309,056 | 17,308,672 | 17,309,056 | 8 → 14 |
| L | 36,318,976 | 36,318,976 | 36,310,784 | 10 → 18 |

```sh
python -m unittest experiments.fast_study.test_structural -v
```

[The CPU tests](test_structural.py) check parameter budgets and cached
logits for each size and arm. Smaller examples cover masked training,
finite gradients, optimizer updates, left padding, greedy generation and
strict checkpoint reload. Report wall time, targets per second and quality
at equal targets separately. The tests establish correctness only.
