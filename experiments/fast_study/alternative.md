# Two alternatives to the serial decoder

These are architectural controls for [plan item 7](../README.md#plan).
Both start with the same unscaled Packed weights and keep the tokenizer,
tied head, full RoPE, QK gains, causal mask and per-layer KV cache.
Measure speed and quality separately against Packed ×1 and native Qwen3 ×1.

## Parallel attention and SwiGLU

The `parallel` arm lets attention and SwiGLU read the same normalized
block input. This removes the dependency of the FFN on the current
attention output. [PaLM, section 2](https://jmlr.org/papers/volume24/22-1144/22-1144.pdf#page=7)
describes the parallel formulation and reports scale-dependent quality.
Here the attention remains multi-head with learned QK normalization.

One matrix produces Q, K, V, gate and up activations. Concatenating the
attention result and the gated hidden state lets one more matrix combine
the two output projections. This takes two large dense projections per
block, down from four in Packed, with the same dense multiply count.
The speed question is whether fewer launches and one shared RMSNorm
outweigh the extra concatenation. No explicit CUDA streams are required.
Sharing the input removes one trainable RMSNorm vector per layer.

## Attention across residual updates

The `attnres` arm tests whether tokens benefit from different paths through
depth. [Attention Residuals, Kimi Team, 2026](https://arxiv.org/abs/2603.15031)
uses attention over earlier outputs and groups them to control memory.
This study uses a smaller variant with one query at each pair boundary.
Attention and the FFN within a pair retain the usual serial residual path.

For each token, keep its embedding and the change in hidden state across
each completed pair of decoder layers. The final group can be a single
layer. A learned query scores each source after RMS normalization without
a trainable gain. The softmax is over depth alone. Apply those weights
to the unnormalized sources and multiply by the source count. This last
factor recovers an ordinary residual sum under zero-initialized queries.
The mixture feeds the next pair or the final norm. Histories exist only
inside one forward pass, so cached decoding needs no new persistent state.

For depth `n` and width `d`, the `q = ceil(n / 2)` queries cost `q × d`
parameters. To cover them, remove `ceil(q / 3)` complete SwiGLU channels
from the final FFN. This small width change can affect GPU efficiency.
The eager implementation stacks sources at each boundary, adding memory
traffic and storing intermediate tensors for backward. The paper's fused
inference strategy and large-scale performance claims do not apply here.

## Parameter counts

| Size | Packed ×1 | Parallel | Depth attention | Queries |
|---|---:|---:|---:|---:|
| 4XS | 738,112 | 737,856 | 738,048 | 2 |
| 3XS | 1,266,784 | 1,266,400 | 1,266,688 | 2 |
| 2XS | 2,328,960 | 2,328,192 | 2,328,960 | 3 |
| XS | 4,451,520 | 4,450,368 | 4,451,520 | 3 |
| S | 8,918,272 | 8,916,224 | 8,917,760 | 4 |
| M | 17,309,056 | 17,305,984 | 17,308,288 | 4 |
| L | 36,318,976 | 36,313,856 | 36,318,464 | 5 |

## Build and verify

Call [transform](alternative.py) once on a fresh model before building
the optimizer. Save the arm name and recipe with the state dictionary.
Restore by constructing the same arm and loading its state strictly.
These experiments have no native Qwen3 or standalone Hugging Face export.

```python
from experiments.fast_study.alternative import transform
from experiments.fast_study.model import build

model = transform(build(cfg, vocab, eos, seed, "packed"), "parallel")
```

`python -m unittest experiments.fast_study.test_alternative -v` checks
all seven model shapes, budgets, fused branch math, query initialization,
an optimizer update, strict reload and cached decoding with left padding.
These CPU checks establish implementation behavior. Compare full learning
curves, final skill counts, peak memory and measured GPU throughput before
selecting either arm.
