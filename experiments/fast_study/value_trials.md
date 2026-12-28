# Can first-layer values help at all three sizes?

[The previous comparison](results.md#when-value-helps) found an early
advantage in exact chat accuracy at S, M and L. Only L kept the advantage
on both exact chat and the final benchmark. This follow-up compares three
changes to the unscaled Value decoder, with one shared recipe for S, M
and L. All three are research variants.

## Decision and controls

For each candidate compare the mean of three paired seeds at each size
with the production Packed control on exact chat accuracy and passes out
of 881. Both measures should increase at each size for a switch across
sizes. Check whether training remains faster than native Qwen3 at each
size. Report the cost relative to Packed, the 495 core checks, seed-level
wins and differences against unmodified Value separately. A short timing
prefix or an early accuracy lead alone cannot justify switching the
training pipeline. Treat close calls as uncertain with three seeds.

Reuse the complete [0.23.0 controls](README.md) at the same size and seed.
The dataset, tokenizer, four languages, packing, initial shared weights,
optimizer and schedule match those runs. Text training lasts ten epochs.
Assistant-only chat training adds 5% as many updates, without a separate
skills stream. The benchmark counts passed checks on the first line of
greedy replies. Many checks share facts or prompts. Exact chat measures
whole answers on held-out records, averaged over four languages.

## Interventions

- **Decay** keeps the learned coefficient in each later block. Multiply
  it by one for the first half of text training, then by a cosine schedule
  that reaches 0.5 at 90% of text updates. Hold that multiplier through
  the remaining text and chat, including evaluation. Update the multiplier
  once per 20-step training window. The coefficients keep learning, so
  they can partly compensate. This tests a scheduled reduction in the
  contribution from the first layer.
- **Gated** keeps the original Value interpolation and applies a learned
  [per-head output gate](structural.md) to the result of attention. It
  starts at one, with no change to the attention output. Its input is
  the normalized hidden state of this layer. The gate controls the whole
  head, including both the first-layer and local values.
- **Depth** retains the first-layer values and adds [attention over the
  residual updates of completed layer pairs](alternative.md). Zero query
  vectors initially give equal weights, scaled to reproduce the sum.
  Neither this history nor the first values persist across forward calls.

All variants pay for their extra weights by reducing the final SwiGLU
width. Decay uses the Value width. Gated aligns the width to eight channels.
Depth removes just enough channels for the learned queries and scalars.

## Measurements

On the same GPU, rotate the candidate, native and Packed through five
20-step windows. Drop the first window, then compare non-padding text
targets per second over steps 21–100. Continue only the candidate through
the full schedule. Host speeds vary, so these pairings estimate relative
throughput on a short prefix. Do not compare full times across machines.

Validate the text tensor digest of each epoch against the controls.
For chat, compare the token and mask digests of the rows actually used
with the [independent CPU replay](results/replay.json), and check the
logged steps, target counts, packing ratios and rates against the controls.
The original controls did not hash their chat tensors. Measure held-out
accuracy immediately before and after the chat phase on the new runs.
Only the post-chat result is a matched endpoint with the original controls.

The [S pilot](value-s.yml), [M and L pilot](value-ml.yml) and
[confirmation runs](value-confirm.yml) cover the full grid of 27.
All configurations run through the repository's cloud launcher and
incur rental charges. Each run records the source commit in its metrics.
