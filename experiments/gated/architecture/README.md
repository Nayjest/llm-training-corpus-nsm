# First-layer value reuse

Research prototype for the packed decoder at base `9bb3ae5e`, dataset 0.25.0.
Eight CPU tests passed. See the [paired GPU measurements](../results.md) on 0.25.0 and 0.26.0.

## Use

Build a fresh control for each arm with the same seed. The control in
[the shared screen](../screen.py) is called `gated`. Leave it unchanged.

```python
from experiments.gated.architecture import transform
from training.model import build
from training.train import optimizer_of

model = build(cfg, vocab, eos, seed)
model = transform(model, "sat")  # or "dynamic", "no_value"
model = model.to(device).train()
opt = optimizer_of(model, cfg["train"])
```

The function modifies the supplied `ValueGatedForCausalLM` in place and returns
it. Call once, before optimizer creation. Retain the arm name alongside any
state dict. Rebuild and transform the same arm before restoring model and
optimizer states. SAT and dynamic have identical tensor layouts but different
semantics. Ordinary production HF export and reload are unsupported.

## What changes

For each layer after the first, let `z` be the RMS-normalized input and
`V1` the first layer's raw values for the same tokens. Each learned projection
below is bias-free. Each coefficient broadcasts across one head's channels.

| Arm | Value supplied to attention | Initial behavior |
| --- | --- | --- |
| main (`gated`) | `lerp(V, V1, mix)` | One trainable scalar per layer, initially 0.5 |
| `sat` | `V + ReLU(z W) * V1` | Per token and head, PyTorch linear Kaiming uniform |
| `dynamic` | `lerp(V, V1, sigmoid(z W))` | Zero weights give 0.5 everywhere |
| `no_value` | `V` | No value parameter or shortcut |

[SATFormer v3, §3 and Appendix B](https://arxiv.org/html/2605.03953v3)
controls access to source-token values before attention. The ReLU can close
the path exactly or amplify it without an upper bound. Zero initialization
would block its gradient. Dynamic interpolation bounds the contribution and
attenuates the current value as access increases. The paper's sigmoid ablation
uses an additive residual, so it does not test this interpolation.

All arms retain the existing `2 * sigmoid(z G)` output gate. It scales each
query head **after** attention and before the output projection. QKV and
SwiGLU gate/up stay packed. Mixing precedes cache insertion, so prior tokens
need no separate V1 cache. The dynamic and SAT paths mirror the stock layer
around that insertion point. Recheck parity if production attention changes.

The paper's 130M comparison with output gating (Table 8) improved perplexity
on two datasets while mean task accuracy moved from 42.98 to 42.95. Our models
are smaller, use a different recipe and already have static value mixing.
The paper cannot establish a win over this control.

## Budget and matching

Counts use actual tied parameters on the meta device with 8,192 vocabulary
entries. Cells show parameters and final FFN width in parentheses. L uses
`qwen3-l-c-e10.toml`. All 21 transformed models leave less than one group
of eight SwiGLU units (`24 * hidden_size` parameters) unused.

| Size | Native Qwen3 cap | Main | SAT or dynamic | No value |
| --- | ---: | ---: | ---: | ---: |
| 4XS | 738,112 | 737,091 (184) | 737,472 (184) | 737,088 (184) |
| 3XS | 1,266,784 | 1,265,635 (280) | 1,266,496 (280) | 1,265,632 (280) |
| 2XS | 2,328,960 | 2,327,429 (376) | 2,328,704 (376) | 2,327,424 (376) |
| XS | 4,451,520 | 4,450,373 (568) | 4,448,640 (560) | 4,450,368 (568) |
| S | 8,918,272 | 8,914,183 (752) | 8,915,200 (744) | 8,914,176 (752) |
| M | 17,309,056 | 17,299,847 (1000) | 17,306,752 (992) | 17,309,056 (1008) |
| L | 36,318,976 | 36,310,793 (1376) | 36,310,784 (1352) | 36,310,784 (1376) |

Reuse all common weights exactly, including each packed FFN half separately
and corresponding down columns. A private generator seeded from the build
seed initializes new weights without advancing the training RNG. At M,
removing scalars frees eight FFN units. Their discarded native values are
unavailable, so only those new units use fresh Qwen-style normal draws.
Different widths can change initial logits even for dynamic. This comparison
includes FFN reallocation and matrix weight decay for new projections.

## Reproduce the checks

From the worktree root in PowerShell with the training dependencies installed.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:PYTHONPATH = "."
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
python -B -m unittest -v experiments.gated.architecture.test_architecture
python -B -m experiments.gated.architecture.smoke
```

Verified on PyTorch 2.13.0 and Transformers 5.14.1. Tests check the seven
caps, XS shared weights, an aligned growth case, scaled readout, direct V1
gradients, gate gradients and optimizer groups, state restoration, actual
cached values, padded chunked decoding and greedy generation.

The smoke command calls `training.train.chat_phase` and `optimizer_of` on
4XS with seed 7, a single 512-position row, four English/Ukrainian train
records and `bpe8k-d0.25.0-chat-digits`. Every arm updated all output gates
in one step on 49 target tokens. Initial cross-entropy was 9.022738 for
main and dynamic, 9.055819 for SAT and 9.055211 for no value. These are
pre-update integration checks only.

## Decision rule

Use the [shared protocol](../README.md) with `gated sat dynamic no_value`,
matching seed, batch order, token count, optimizer, schedule and hardware.
At the common final prefix compare exact validation accuracy, answer bits per
character and steady-state tokens/s after warmup. Average paired differences
across seeds within size, then weight S, M and L equally. Report regressions
and missing pairs individually. Use XS as a small-scale check.

Advance a single candidate for longer confirmation only if mean accuracy
holds or improves, answer bits per character do not rise, throughput holds
or improves, and either accuracy or throughput improves beyond repeat noise.
Require repeat runs for ambiguous differences and investigate size-specific
regressions before adopting a common architecture. Keep main while evidence
is incomplete. Early curves cannot establish final benchmark quality.
