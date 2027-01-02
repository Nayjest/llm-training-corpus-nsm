# Does Binding add to Refine on 0.39.0?

The baseline is vg7 at `fb115292`. This branch holds the experiment
only. We compare one pair per size, seed 0, on a shared subset of the
C recipe. Use the same tokenizer, optimizer, long book rows, chat EMA
and 2,818 chat prompts. Choose the decoder with the higher unweighted
mean number of correct replies across S, M and L.

## Results

**Select Binding + Refine for vg8** by the higher unweighted mean.
The [full comparison](screen-comparison.json) shows a small gain
of 7 replies out of 8,454 comparisons, 967 gained and 960 lost.
Transfer ranking stayed near chance (50.13% to 49.91%). The single
seed and short run do not establish a repeatable advantage.

| Decoder | S / 2,818 | M / 2,818 | L / 2,818 | Mean correct |
| --- | ---: | ---: | ---: | ---: |
| vg7 | 762 | 816 | 836 | 804.7 |
| Binding + Refine | 768 | 811 | 842 | 807.0 |

See [saved replies](screen) and [mixed-length step times](mixed-timing.json).
Each size ran on one RTX 3090 with the control first. The first three
interruptible quality rentals stopped before any models finished.
We released them and retried on three on-demand machines. Total
cost with the separate throughput run was about $0.29.

Run `python -m experiments.refine039.analyze` on this branch to
regrade the replies. The study loads weights by arm and state dict.
The production export also counts the additional cache layer in the
Transformers config. It keeps the number of GEGLU blocks unchanged.

## Quality

A 48-channel attention head reads the prefix at the end of the decoder.
It takes keys after the first recurrent layer and values after the second
layer's Refine update. Its output projection starts at zero. Removing
64 GEGLU channels in aligned groups from the widest layers covers the
four projections exactly. The new head adds one key/value cache.

| Size | vg7 parameters | Binding + Refine parameters |
| --- | ---: | ---: |
| S | 8,903,173 | 8,903,173 |
| M | 17,278,022 | 17,278,022 |
| L | 36,289,736 | 36,289,736 |

[CPU checks](cpu.json) cover gradient flow, cached decoding and causality.
The training pass must leave the prefix bit-identical when the last
token changes. Sparse evaluation can select a different row count,
which can alter rounding. Check that the top token stays the same and
that the largest absolute difference stays below 0.000005.

## Matched inputs

From the same one-epoch pack, take complete batches at evenly spaced
midpoints in order. Each model sees 2,500 of 6,761 text steps, including
9,245 book passages with 2,048 tokens, then 125 of 338 chat steps.
The resulting inputs have 37,381,884 text and 417,122 chat prediction
targets. The one-epoch pack delivered 3,196 of 5,358 contrast families
before sampling. Input SHA-256 including book positions, instruction
masks and chat targets is
`9df90c8b3950bfcaf7d5016f5b3a2168591f4d77844f522893ce69d63e00e55a`.
This measures early learning. Avoid comparing raw scores to a full run.

## Training throughput

Measure the existing fused GEGLU kernel on the second pass in isolation.
The quality runs retain the vg7 arithmetic in both arms. The timing job
rotates all four variants on one RTX 3090 after 24 warm-up steps per
variant. Each measurement includes the dense 32 × 512 text pass, loss,
backward, clipping and AdamW. Check outputs and gradients against vg7.
Time eight blocks of 24 steps per variant per size. This excludes the
2,048-token book rows, compilation, generation and chat.

**Reject the fused Refine path.** On one 300 W RTX 3090 the mean change
across the three sizes was −0.09%. Replacing the pointwise activation
preserves the two large matrix projections in the extra block. That
change alone did not recover the cost of the second pass.

| Size | vg6.1 targets/s | vg7 targets/s | Fused Refine targets/s | Fused vs vg7 | Combined targets/s | Combined vs vg7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 409,351 | 392,802 | 392,791 | −0.003% | 388,491 | −1.10% |
| M | 243,492 | 233,965 | 233,907 | −0.025% | 233,899 | −0.03% |
| L | 139,320 | 133,656 | 133,336 | −0.239% | 131,746 | −1.43% |

The [raw GPU measurements](speed/gpu.json) include relative errors
of the forward output and gradients, temperatures, and eight timed
blocks per arm. The gate uses the same threshold in both variants.

## Reproduce

Run from the root of this study branch.

```sh
python -m experiments.refine039.check
NSM_SCREEN=1 python -m experiments.refine039.prepare
python -m experiments.refine039.subset 2500
python -m experiments.refine039.lean quality pack
```

The packaged batches include the per-row book flags, training masks
and shifted chat targets. The runner verifies the SHA-256 digest of all
input tensors before training. Run `python -m experiments.refine039.steps`
for the timing job on a supported CUDA machine. The launcher's `up`
command rents GPUs and incurs charges.
