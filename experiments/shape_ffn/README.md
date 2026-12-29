# Depth, width and FFN choice at a fixed vg1 budget

This research branch uses [the 0.31.1 training code](https://github.com/Nayjest/llm-training-corpus-nsm/tree/436e1a2c15704c3ca7fcbbd012ee6d11d865e27a)
with four alternatives and a fresh vg1 control in each of nine groups.
The screen covers sizes S, M and L and seeds 0, 1 and 2. Compare the
greedy post-chat benchmark and training throughput across all three sizes.
An advantage after one epoch can disappear on a full training schedule.

## Decision

**Keep vg1.** [The matched results](RESULTS.md) favor GEGLU on the main
benchmark in seven of nine groups, including all M and L runs. It lost
8.67 checks on S on average and did not improve training throughput.
The wider model trained 3.7% faster overall but lost all three L comparisons.
Squared ReLU improved warm throughput and mean checks, with weaker validation
accuracy and losses at S and L. The deeper models trained 14.4% more slowly.
All four alternatives lost ground on Ukrainian.

GEGLU is the first candidate for a two-arm confirmation. Include S and the
separate book diagnostic. This screen predates dataset 0.32.0 and the
full-book-pass default. It does not measure either change.

## What changes

| Arm | S layers × width | M layers × width | L layers × width | FFN |
|---|---:|---:|---:|---|
| vg1 | 8 × 256 | 8 × 384 | 10 × 512 | SwiGLU |
| Deeper | 15 × 192 | 12 × 320 | 13 × 448 | SwiGLU |
| Wider | 5 × 320 | 6 × 448 | 8 × 576 | SwiGLU |
| GEGLU | 8 × 256 | 8 × 384 | 10 × 512 | GELU gate |
| Squared ReLU | 8 × 256 | 8 × 384 | 10 × 512 | No gate, 1.5× FFN width |

* **Shape.** [The Depth Delusion](https://arxiv.org/abs/2601.20994)
  motivates testing both directions at this much smaller scale. Add or
  remove a 64-dimensional head at every layer. Choose the integer depth
  nearest to the original FFN expansion ratio, then spread the available
  FFN channels over layers in multiples of eight. Tied embeddings change
  size as well. This measures the whole allocation trade-off, including
  the changed number of attention heads and embedding parameters.
* **GEGLU.** Replace only SiLU with GELU in the gated FFN as in
  [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).
  All weights start identically to vg1.
* **Squared ReLU.** Test the activation from
  [Primer](https://arxiv.org/abs/2109.08668) without convolution.
  Use two matrices and 1.5 times the intermediate width. The input and
  output projections reuse every initial FFN weight once. The result
  includes the effects of removing the gate and reallocating its weights.

Every model has tied embeddings, a 512-token context, packed QKV,
first-layer value mixing, per-head attention gates and AdamW. The maximum
parameter shortfall is below 0.05% and no model exceeds vg1. A fixed
parameter count does not fix training FLOPs. Compare the observed speed.

## Measurement

Each size and seed ran all five arms in rotated order on a single GPU.
A fresh control on that GPU anchors the time and quality comparisons.
The training stream uses the standard six languages, the book mix and
the production tokenizer. Train for one text epoch at a peak LR of 0.001
and 134 chat updates at 0.0001. The ten-epoch boost stays inactive.
Hash all text batches and the chat IDs and loss masks. Compare the packed
text with an independent CPU replay of the same release.

Average the 977 greedy post-chat checks equally over nine groups. Report
the three sizes, seed sensitivity, language and skill scores separately.
The 540 book prompts test a separate capability. Measure non-padding text
targets per second after the first 100 steps and compare each arm with
its local control. The wall clock also includes packing, compilation,
validation, chat and both generation suites. These runs do not measure
standalone inference throughput.

## Verification

Run the following checks from the repository root with training dependencies.
The tests and score replay require no rented GPU.

```sh
python -m experiments.shape_ffn.test_layers -v
python -m experiments.shape_ffn.analyze --check
```

The optional CPU command `python -m experiments.shape_ffn.replay` reconstructs
the packed text hashes in [analyze.py](analyze.py). A tiny training check is
`python -m experiments.shape_ffn.run s 0 training/checkpoints/shape-smoke --cpu --steps 1`.
The original paid command was `python -m experiments.shape_ffn.cloud up experiments/shape_ffn/screen.yml`
at [the launch revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/436e1a2c15704c3ca7fcbbd012ee6d11d865e27a).
It rents GPUs and is unnecessary for verifying the saved results.
