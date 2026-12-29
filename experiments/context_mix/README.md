# Four ways to change contextual information in vg1

**Retain vg1 for S, M and L.** It won 11 of the 12 matched comparisons
on the [977-check benchmark](RESULTS.md). Partial RoPE trained 4.7%
faster on average but lost at each size. Bigram memory gained three
checks on L and lost 35 on S and 25 on M. The two ways of halving the
KV cache lost at all sizes. One seed gives a screening result.

The [launch revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/6cea6e662065f558a484f6d96c442b0597270f93)
pins 0.32.0, the production mixed book schedule with one required complete
pass, and the six-language C recipe. The control is the production vg1
decoder. GEGLU is outside this screen. Each variant changes one mechanism
and stays within 0.05% of the control's parameter count at every size.

## What changes

* **Grouped-query attention (GQA)** shares each KV head between two query
  heads, retaining full query width. The saved projections pay for more
  SwiGLU channels. This adapts [Ainslie et al.](https://arxiv.org/abs/2305.13245)
  for training from scratch at a matched total parameter budget.
* **Partial RoPE** rotates 16 channels per 64-dimensional head using every
  fourth original frequency. The other 48 channels are unrotated. This is
  a single fixed fraction motivated by [the 2026 partial RoPE study](https://arxiv.org/abs/2603.11611).
  All weights and dimensions are identical to the control at initialization.
* **Bigram memory** adds an 8,192-entry lookup indexed by the previous
  and current token to the input embedding. Project the d/16-wide rows
  back to d, initialize the added signal at about a quarter of the token
  embedding RMS, and skip boundaries and padding. Narrow the FFNs to
  fit the table. The lookup is inspired by [Engram](https://arxiv.org/abs/2601.07372).
  This small adaptation uses one table, no trigram path or convolution,
  and accepts collisions between token pairs. It caches the last token ID.
* **Cross-layer attention (shared KV)** computes keys and values once per
  pair of layers. The second layer keeps its own queries, attention gates,
  output projection and FFN. It reuses the first layer's rotated keys
  and mixed values, freeing more weight for the FFNs. See
  [Brandon et al.](https://arxiv.org/abs/2405.12981).

The two sharing schemes test different ways of spending a smaller KV
budget. Either can change quality through both the attention operation
and FFN width. Neither changes the hidden width, layer count, tokenizer
or vocabulary. All variants retain the existing SwiGLU activation.

## Cache measurement

[CPU measurements](cache.json) count distinct BF16 backing storage for
the live key and value tensors after prefilling 511 tokens and appending
one token. The batch size is one. The unit is MiB.

| Decoder | S | M | L |
|---|---:|---:|---:|
| vg1 | 4 | 6 | 10 |
| GQA | 2 | 3 | 5 |
| Partial RoPE | 4 | 6 | 10 |
| Bigram | 4 | 6 | 10 |
| Shared KV | 2 | 3 | 5 |

The cache excludes weights, temporary activations, the last token ID in
the bigram model and allocator overhead. These counts do not measure
total memory or inference throughput. The correctness tests include
causality, left padding, greedy generation with and without a cache,
full-graph capture and finite gradients.

## Screening protocol

Run each group of five on one GPU with a fresh vg1 control, rotating
the order across sizes. Use seed 0, context 512, batch 32, one complete
text epoch at peak LR 0.001 and a 5% chat phase at 0.0001. The ten-epoch
early LR boost is inactive. Extending one epoch to cover all books gives
a different book share from covering the books over ten epochs.

Verify the packed text and the actual chat inputs and shifted training
targets against the CPU replay. Check the same runtime and hardware
within each group. Score the 977 greedy chat checks and the separate
540 book prompts. Compare non-padding training targets per second
after the first 100 steps. Treat a single seed as screening evidence.

## Reproduction

Run these commands from the archive root with the training dependencies.
The score audit reads the archived answers directly. For the input
replay, use the same local dataset, books and split-digit chat tokenizer
as the six-language C recipe. The checksums are in [replay.json](replay.json)
and the [run configuration](results/0/s/base/metrics.json).

```sh
python -m experiments.context_mix.test_layers -v
python -m experiments.context_mix.cache_audit
python -m experiments.context_mix.replay
python -m experiments.context_mix.analyze --check
```

The optional smoke command is
`python -m experiments.context_mix.run s 0 training/checkpoints/context-smoke --cpu --steps 2`.
It samples the books and omits the two generation suites. The original
cloud command `python -m experiments.context_mix.cloud up experiments/context_mix/screen.yml`
**rents GPUs**. Use the launch revision for a training rerun. No rentals
are needed for the score audit.
