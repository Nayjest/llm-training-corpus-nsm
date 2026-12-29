# Three decoder changes at the vg1 parameter budget

This branch holds a one-epoch research screen on dataset 0.31.1.
[Results](RESULTS.md) cover S, M and L and all three seeds. The product
decoder is still `vg1`. The branch name and arm IDs do not assign a version.

**Keep vg1 at context 512.** Each candidate won three of nine post-chat
comparisons and trained more slowly in all nine. Differential attention
gained two checks in total over nine runs, with 18.2% lower throughput.
The sign of its mean gain changes when seed 0 is omitted. Two residual
streams led on validation accuracy but lost two greedy checks per run.
Hybrid linear attention lost 10.44 checks per run. None showed a reliable
reason to move the shared recipe to a different decoder.

## What changes

All three trials retain tied embeddings, the packed projections, value
mixing with the first layer, per-head output gates and the training recipe
of [the control](../../training/value_gated.py). These are adaptations
to this model and budget. A negative result applies to that adaptation.

* **Differential attention** computes a second softmax with another query
  and shared keys and values. Subtract the second output with a learned
  sigmoid coefficient per token and head, initially 0.5. This follows
  [Differential Transformer V2](https://huggingface.co/blog/microsoft/diff-attn-v2).
  Here the two queries share normalization gains. The extra projection
  displaces FFN capacity, so this measures the whole trade at fixed size.
* **Hybrid linear attention** alternates a causal ELU+1 kernel and the
  original softmax, starting with the kernel. The kernel uses head-specific
  exponential decay for position and sums previous key/value states by
  64-token chunks. The softmax layers keep RoPE. The design combines
  [kernel attention](https://arxiv.org/abs/2006.16236) and
  [chunkwise retention](https://arxiv.org/abs/2307.08621).
  Only dense fixed-length training uses the chunked path. Padding and
  cached inference use the equivalent explicit weights and a regular KV
  cache. This does not test constant-memory decoding.
* **Two residual streams** give attention and FFN separate learned read
  and write coefficients at each token. Each residual transition mixes
  identity and swap as in the permutation approach of
  [mHC-lite](https://arxiv.org/abs/2601.05732). Both streams start with
  the same embedding, asymmetric gates break symmetry, and the final hidden
  state averages the two. Attention and FFN each run once per layer.

Each arm starts from a fresh build of the same seed. Extra parameters are
paid for in eight-column FFN increments spread over the layers. No arm
exceeds its matched vg1 count. The largest shortfall is under 0.05%.

## Comparison

* One machine per size and seed. Run all four decoders there in rotated
  order. Keep the same 512-token inputs, optimizer, batch size, seed and
  tokenizer. The six languages include book passages and scheduled chat
  instructions from the production C configuration.
* One text epoch at a peak LR of 0.001, then 5% chat at 0.0001. The
  production schedule omits the early LR boost for a single epoch. This
  screen measures early learning. It cannot establish the final ranking
  on the ten-epoch recipe.
* Rank by mean post-chat greedy checks passed out of 977, weighting all
  nine size and seed combinations equally. Inspect each size, seed,
  language, skill and paired change before recommending a shared decoder.
  Measure warmed training targets per second separately. The wall clock
  includes compilation, validation, chat and both generation suites.
* Book cognition v2 is a separate diagnostic. Replay both answer orders
  for each question. Count answers in the required format, correct
  content and complete answer pairs. Never add these to the 977 checks.
* The audit compares hashes of all 18 dataset splits, book metadata,
  packed text, chat IDs and loss masks, checks the runtime, settings and
  parameter counts, and re-scores the saved replies.

## Reproduce

From the repository root at this archive revision, with the training
dependencies installed, run the following free checks.

```sh
python -m experiments.trio.test_layers -v
python -m experiments.trio.analyze --check
```

For an independent CPU replay of the three full packed text streams,
run `python -m experiments.trio.replay`. Compare its output with `PACKED`
in [analyze.py](analyze.py). Packing after the seed-specific shuffle
changes the total number of rows slightly between seeds.

For a tiny CPU smoke test, build the release tokenizer with the S recipe
and run `python -m experiments.trio.run s 0 training/checkpoints/trio-smoke --cpu --steps 1`.
It exercises text, chat, validation and the cache. It skips both generation
benchmarks.

The original cloud launch used the [source revision](https://github.com/Nayjest/llm-training-corpus-nsm/tree/dc28a8c0d0861399c155b8948686027112ff7f0a)
and `python -m experiments.trio.cloud up experiments/trio/screen.yml`.
That command **rents GPUs**. No rental is needed to reproduce the tables.
The archive contains metrics and replies, with no model weights or remote
connection details.
