# Can first-layer values help at all three sizes?

[The previous comparison](results.md#when-value-helps) found an early
advantage in exact chat accuracy at S, M and L. Only L kept the advantage
on both exact chat and the final benchmark. This follow-up compares three
changes to the unscaled Value decoder, with one shared recipe for S, M
and L. The trainer now uses the Gated variant for all sizes.

## Outcome

**The trial's joint criterion favored retaining Packed Qwen3.**
The subsequent [pipeline decision](../../training/README.md#value--gated-attention)
prioritizes the best mean over sizes and adopts Gated, accepting the
speed and quality trade-offs below. The [full report](value_results.md)
contains machine-generated tables, [paired differences](value_changes.png)
and a [summary of the runs](results/value_summary.json). The three
candidates process fewer text targets per second than Packed in the
paired timing windows. At M every candidate lost exact chat accuracy
to Packed on each seed. The mean lead at epoch five had disappeared
by epoch nine, before the final chat phase.

**Gated leads on average.** With equal weight for each size and seed it
reached 76.36% exact chat and 361.8 passes out of 881, against 75.70%
and 352.0 for Packed. It also improved on unmodified Value by 1.06
percentage points and 2.0 passes. Its text throughput was 5.7% lower
than Packed and 23.2% higher than native Qwen3 over steps 21–100.

Gated won both quality measures on the same seed in three of nine pairs,
all at L. There it gained 1.16 percentage points and 30.0 checks over
Packed, including 8.7 on new wordings and 5.7 on counting. Belief fell
by 3.3 checks. The benchmark gain across sizes depends heavily on L.

- **Gated** improved exact chat accuracy at S by 1.22 points while
  losing 6.0 checks. It gained 4.0 core checks but lost 7.7 on new
  wordings and 2.7 on seen wordings, with a small gain on grounding.
  At M the gain of 5.3 checks included 2.7 more on counting and 2.3
  more on symbolic calculation. It lost 3.0 of the 12 logic checks.
  The M chat differences were −0.04, −0.06 and −1.11 percentage points.
  Most of the mean loss of 0.40 points came from one seed.
- **Depth** gained 12.7 passes at M, including 4.0 more on first-line
  chat checks, 2.7 on translation and 2.7 on new wordings. Exact
  whole-answer accuracy on the held-out chat set fell by 1.67 points.
  At S it lost both measures.
- **Decay** tested a multiplier on trainable, unconstrained coefficients.
  At M the final raw coefficient averaged about 1.45. Multiplication by
  0.5 left an effective mean of 0.726 versus 0.766 in unmodified Value.
  The intervention reduced actual mixing much less than intended. To
  isolate the effect of strong late attenuation, constrain the effective
  coefficient directly in a future test.

The [negative-answer breakdown](value_results.md#answering-yes-when-the-reference-says-no)
was motivated by the weak logic scores. Gated answered yes on 24 of
36 negative logic cases versus 11 for Packed. On the other negative
cases the counts were 213 of 369 and 191 of 369 respectively, pooling
the nine runs of each decoder. All twelve logic checks concern
one situation in four languages. The four checks asking for a negative
answer include whether someone who does not read daily can own a dog
when every dog owner reads daily. Treat the observed errors as motivation
for a balanced probe with changed facts, positive and negative questions
and an unknown condition. A general claim about reasoning needs more
independent situations.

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

All 270 text epoch digests matched their controls. All 27 pairs of
chat token and mask digests matched the independent replay. The recorded
chat step counts, training targets, fill and learning rates matched the
original training traces.

The [S pilot](value-s.yml), [M and L pilot](value-ml.yml) and
[confirmation runs](value-confirm.yml) cover the full grid of 27.
All configurations run through the repository's cloud launcher and
incur rental charges. The launch files describe the requested queues.
Replacement hosts repeated the affected jobs from initialization.
Only completed jobs contribute scores. All 27 use training source
`6009f46c`. Study data are from 0.23.0 throughout. The later 0.24.0
release and extra conversation checks are outside this comparison.

## Next test

Compare the new default with `--legacy-qwen3` on the same current release
under the full training recipe, including the skills stream.
Add a control with a hard upper bound on the effective first-layer
coefficient in Gated after epoch five. This isolates late mixing while
keeping the gate. First check whether the M gap persists and whether S
handles new wordings better. Keep L in the comparison. Score positive
and negative questions about the same facts together.

## Cloud cost

The three Vast.ai launches used 31 rentals including replacement hosts.
All have been released. The provider billed about **$4.12** including
GPU time, disk and transfers, within the $4.50 allocation.

| Launch | Completed runs | Rentals | Charge (USD) |
| --- | ---: | ---: | ---: |
| [S, seed 0](value-s.yml) | 3 | 3 | 0.29 |
| [M and L, seed 0](value-ml.yml) | 6 | 9 | 1.11 |
| [S, M and L, seeds 1 and 2](value-confirm.yml) | 18 | 19 | 2.72 |
| **Total** | **27** | **31** | **4.12** |

## Reproducing the report

From the repository root, run the following without renting GPUs.
The analysis reads the archived grading cases, checks each training
stream against the release controls and rescores the saved replies.
Matplotlib is needed only for the figure.

```sh
python -m unittest discover -s experiments/fast_study
python -m experiments.fast_study.value_analysis
python -m experiments.fast_study.value_plot
```

For a new training run, use an empty output directory and the
[original release and training source](README.md#checking-the-evidence).
The CPU smoke mode uses a tiny sample and cannot measure quality.
