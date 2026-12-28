# Decoder comparison on release 0.23.0

This is a matched text comparison for [plan item 7](../README.md#plan).
The central question is whether a decoder can deliver more exact held-out
answers and higher throughput within the existing parameter and data budget.
The control is the four-language C recipe for ten epochs with a 5% chat
phase. All arms use ×1 readout gain. The native and packed paths use the
[standard trainer's model builder](../../training/model.py).

## Pipeline decision

Use **Packed Qwen3** for new training at every size. It changes how the
model is computed while preserving the original decoder and standard
Transformers exports. Its speed benefit is the reason for adoption.
Value, Parallel and the remaining alternatives are research code only.
Early improvements did not reliably survive the full schedule.

## Protocol

- **Full runs** compare native Qwen3 (`q`), its packed backend (`packed`)
  and the research decoder with a first-layer value residual (`value1`).
  Use seeds 0, 1 and 2 at S, M and L. Report chat validation and probe
  accuracy at each epoch. Score the final greedy replies on the 495 core
  checks and all 881 checks, including the 386 wording and grounding
  probes. Keep all per-seed scores and show changes in reasoning, counting,
  belief, logic, Ukrainian and answers under new wordings. The probe counts
  exact whole turns averaged over four languages. The final point includes
  the assistant-only phase.
- **Short comparisons** use the first 360 updates of seed 0 at each of
  S, M and L. The first 200 steps warm up and the others use the constant
  learning rate. No decay or chat phase occurs this early. Evaluate only
  the validation split. All 12 variants share the same packed tensors
  within each job. Select a follow-up that improves mean validation answer
  bits per character over the matching research control across sizes,
  prioritizing candidates that are faster than native and also improve
  exact answers. Use three sizes as an initial check of consistency.
  A short comparison cannot decide a default or establish a new skill.
- **Timing only** compares native and packed over 100 updates on 4XS,
  3XS, 2XS and XS with the same four-language recipe and only the model
  shape changed. No claim about final accuracy at these sizes follows.
- For each size require a better mean final chat probe and more passed
  checks alongside faster training before recommending an architectural
  replacement. Compare architectural changes with both native and packed.
  Report a speed improvement separately for the optional packed execution
  layout. Keep native available and do not infer quality equivalence from
  floating-point agreement at initialization.

Every size/seed job rotates the order in which the models take a window
of steps on one GPU. Compare non-padding targets per second within a job,
excluding the first window (20 steps in full runs, 10 otherwise).
Text update times include the first window and exclude packing, transfers
and evaluation. The separately timed chat phase includes its own packing,
transfers, logging and synchronization. Combined time adds these two
measurements. The ten text tensors per seed have recorded SHA-256 digests.
For chat we can check the same seed, sampling code, logged target counts,
fill and learning rates. The chat tensors and masks were not hashed. Accuracy and throughput
deltas are paired before averaging. Each memory peak
covers the entire job on a single device. The first-line benchmark
scores and turn termination flags are separate. The 881 checks share
prompts and facts, so the seed is the replication unit. The core has
495 checks. The extra 386 comprise 80 seen wordings, 240 new wordings
of those facts and 66 grounding checks.

## What changes

| Arm | Difference |
|---|---|
| q | Original Qwen3 from Transformers |
| packed | Same model in [the production training layout](../../training/packed.py) |
| reference | Separate packed research implementation that the architectural variants share |
| value1 | Later layers blend in first-layer values, one scalar per layer initialized to 0.5 |
| value0 | Same as value1 with the scalars initialized to zero |
| taper | Reallocate complete SwiGLU channels toward early layers |
| recursive | Run the middle blocks twice, with shared parameters and distinct KV slots |
| factor | Factorize the tied embedding and put the savings into the FFNs |
| shift | Add a quarter of the preceding token's value after attention |
| gated | Learn an output gate on each attention head |
| parallel | Evaluate attention and the FFN on the same input with fused projections |
| attnres | Learn which earlier groups of layers each token should read |

The original two variants adapt [Value Residual Learning](https://arxiv.org/abs/2410.17897)
and spend one neuron in the final FFN to stay within budget. Their formula before attention is `V_i + a_i (V_1 − V_i)` with
an unconstrained learned scalar. The Q and K projections remain local
to each layer. See [structural changes](structural.md) and
[parallel and depth attention](alternative.md) for the other mechanisms,
their parameter counts, extra compute and research references.

## Reproduction

Use the dataset, tokenizer and prompts of 0.23.0 and the dependency
versions from [the launch](launch.yml). The runner verifies the tokenizer
digest. The local CPU mode uses sampled records, a shorter context and
a short schedule for exercising code paths. It provides no ranking.

```sh
python -m unittest experiments.fast_study.test_structural experiments.fast_study.test_alternative
python -m experiments.fast_study.run s 0 training/checkpoints/study-cpu/s0 --mode cpu
```

Generate the tokenizer with `python -m training.tokenizer` before using
the launch. With a fresh results directory and a spending allocation,
`python -m training.cloud up experiments/fast_study/launch.yml --no-dashboard`
rents GPUs. Other runs can be selected with `--arms` starting with `q`.
Only seed 0 of each primary full comparison requests a packed checkpoint.
It is saved in native Qwen3 format. Weights stay outside Git.

## Follow-up after the 360-step comparison

Value ×1 had the highest validation accuracy on all three sizes. It is
already in the full comparison. Parallel was fastest on all three sizes
and had lower answer BPC than the research reference on all three. Its
early accuracy against native was mixed. We selected it for nine further
runs with [parallel.yml](parallel.yml) using the same seeds and recipe.

The follow-up reuses the saved controls for quality, requiring identical
packed tensor digests, step counts and target budgets. Throughput on
different hosts cannot be paired directly. In each additional job, time
a fresh native control alongside the challenger for its first 100 steps,
exclude the first 20 and compare the other 80. Only the challenger
continues to the end of training. Report this prefix separately from
full-run speed. Use the original 360-step screen for same-host speed
relative to Packed. Run the follow-up with the same cloud command and
substitute the second YAML file. Each launch costs money.

## Combining the early leaders

The parallel block gained the most throughput in the first screen.
Factorization had a lower answer BPC than the parallel block at all
three sizes. Value led early accuracy. To test whether the improvements
coexist, [mix.yml](mix.yml) compares them again with four more variants
over the same 360 steps. This is exploratory. The seed used for
selection is also seed 0 of the full runs. Seeds 1 and 2 give a separate
check of the ranking.

| Arm | Contrast |
|---|---|
| hybrid | Add the learned Value interpolation to the parallel block. Sharing the norm already frees enough parameters to keep the full FFN. |
| factor_value | Add Value to the factorized tied vocabulary. Remove one FFN channel in the last layer to cover the learned coefficients. |
| fixed | Set every interpolation to 0.5. This keeps the original FFN widths and costs no learned parameters. |
| disabled | Match Value's narrower final FFN with every coefficient frozen at zero. This isolates mixing from the width change. |

Prioritize a follow-up that retains the early accuracy advantage and
improves throughput over the production packed layout. Compare speed
within each screen, as the hosts and set of models differ.

## Additional held-out seed

Hybrid was faster than Packed and more accurate in the second screen
at S, M and L. Factorization plus Value achieved the lowest answer BPC
at each size. [pair.yml](pair.yml) follows both through ten epochs and
the chat phase on seed 1. This seed was absent from the screens. Native
and Packed are each timed for a 100-step prefix on the same host as the
two combinations. The first 20 steps are excluded. Compare only the
final quality to the full controls on that same seed. Treat the results
as exploratory because one seed cannot establish a stable gain.
