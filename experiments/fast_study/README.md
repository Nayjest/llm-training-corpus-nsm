# Decoder comparison on release 0.23.0

This is a matched text comparison for [plan item 7](../README.md#plan).
The central question is whether a decoder can deliver more exact held-out
answers and higher throughput within the existing parameter and data budget.
The control is the four-language C recipe for ten epochs with a 5% chat
phase. All arms use ×1 readout gain. The native and packed paths use the
[standard trainer's model builder](../../training/model.py).

## Pipeline decision

New training uses [Value + Gated Attention](../../training/README.md#value--gated-attention)
at every size. The decision prioritizes the average across S, M and L
in the [follow-up](value_trials.md). The original study below and its
generated results describe the earlier choice of packed Qwen3.

Packed Qwen3 preserves the original decoder and standard Transformers
exports. Its speed benefit was the reason for its initial adoption.
Across the nine matched size and seed pairs, training processed **32.9%
more text targets per second** and took **24.6% less update time**.
Mean exact chat accuracy was 75.70% versus 75.87% for native Qwen3.
They passed 352.0 and 352.6 of 881 checks respectively. These comparisons
do not establish a quality gain or strict equivalence.

[Full results](results.md) · [Learning curves](curves.png) · [Data audit](#checking-the-evidence)

### What to pursue

- **Value** was the clearest architectural improvement at L. It beat
  Packed on both chat accuracy and the 881 checks on all three seeds.
  It added 25.0 passes on average, including 12.0 on new wordings.
  At M it lost 1.62 percentage points of exact chat accuracy despite
  gaining 3.7 passes. At S it lost 0.45 points and 5.3 passes.
- **Parallel** beat Packed by 4.0–6.3% in short speed tests, then lost
  exact chat accuracy in every full pair. Adding Value to Parallel
  still lost chat accuracy at all sizes on the one follow-up seed.
- **Factorized embeddings with Value** had the lowest early answer
  bits per character. On seed 1 the combination passed 21 fewer checks
  than Packed at S, tied at M and passed 12 more at L. It also ran
  slower in their paired prefixes. Keep these combinations in research.
- **Depth attention and gated attention** improved early validation
  accuracy at each size over the research reference. Both trailed
  Value in accuracy and Packed in speed in that screen. Recursive
  layers cost additional compute and lost early accuracy. Redistributing
  FFN widths and adding the preceding value gave mixed results. Only
  the [short comparisons](results.md#candidate-selection) cover these arms.

**Follow-up completed.** Value led Packed by 5.40–6.24 points of exact
chat accuracy after one epoch. At M it was already behind at epoch nine.
The [next 27 runs](value_trials.md) tested a late multiplier, per-head
gates and attention across layer pairs. All nine M runs still lost exact
chat accuracy to Packed. The [paired results](value_results.md) include
the final text checkpoint before chat tuning. Gated had the highest
mean chat accuracy and the most passes across sizes. The study's
stricter criterion requiring gains at each size was unmet.

### Cloud cost

Vast.ai instance charges recorded after shutdown, including disk and bandwidth,
totaled about **$5.02** against the $5.50 allocation. All 19 instances
from the four launches were released.

| Launch | Scope | Charge (USD) |
| --- | --- | ---: |
| [Primary](launch.yml) | 27 full runs, first screen and small-size timing | 3.401 |
| [Parallel](parallel.yml) | Nine full runs with native timing prefixes | 0.889 |
| [Combinations](mix.yml) | Second screen | 0.118 |
| [Follow-up](pair.yml) | Six full runs with timing prefixes | 0.615 |

The [Value follow-up costs](value_trials.md#cloud-cost) are separate.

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
  Report a speed improvement separately for the packed execution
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

The two learned Value variants adapt [Value Residual Learning](https://arxiv.org/abs/2410.17897)
and spend one neuron in the final FFN to stay within budget. Their formula before attention is `V_i + a_i (V_1 − V_i)` with
an unconstrained learned scalar. The Q and K projections remain local
to each layer. See [structural changes](structural.md) and
[parallel and depth attention](alternative.md) for the other mechanisms,
their parameter counts, extra compute and research references.

## Checking the evidence

[Results and per-seed tables](results.md) · [Generated summary](results/summary.json) ·
[Learning curves](curves.png) · [CPU replay](results/replay.json)

The study includes 42 complete training runs, two validation screens
with 66 short runs across 16 distinct variants including controls, and
four timing comparisons at smaller sizes. The full runs comprise 27
primary, nine Parallel and six one-seed combination runs. The models
trained on the four-language release with 261,739 fitting records and
8,192 vocabulary entries. The recipe has no additional skills stream.
These numbers do not estimate the effect on the separate 30-epoch
skills recipe or general knowledge beyond these tests.

All 31 jobs checked the same 12 release files, tokenizer and prompts.
Within each primary job, the same tensors fed all three models. The
21 full jobs recorded the digest of each of ten text epochs. All 210
entries agree by seed and epoch, including independent CPU regeneration
of the 30 distinct inputs using the trainer's normal release-loading path.
The CPU replay also called the production chat sampler for each seed.
The resulting cumulative target counts and packing ratios matched all
39 checkpoints per seed. The chat IDs and loss-mask digests in the replay
describe that reconstruction. The original jobs logged counts only.

The three retained seed-0 Packed exports loaded with the standard
Transformers Qwen3 class. Repacking and unpacking preserved every
weight exactly. CPU float32 predictions before and after packing chose
the same first token on all 2,643 prompts. This test covers conversion
of trained weights. It does not imply identical reduced-precision
training or bitwise reproduction of the GPU answers. The benchmark
audit rescores the original first lines and checks their end flags.

Run these from the repository root. The first command checks the
committed runs, scores the replies and rebuilds the report. Plotting
needs Matplotlib. The [release archive](results/release.json) pins
the split hashes and all 881 checks, including expected and
rejected answers, to the experiment. It contains the output of
`training.bench.items()` and `training.common.dataset(["en", "es",
"pl", "uk"])` at the recorded commit. On a newer checkout the analysis
uses the [frozen first-line grader](../../training/bench_v1.py) to score the same answers. With
0.23.0 checked out it also verifies the local bytes of the data files.

```sh
python -m experiments.fast_study.analyze
python -m experiments.fast_study.plot
```

For training or replay, use a checkout of the source recorded in the
metrics (commit `6009f46c` for the Value follow-up) with its 0.23.0
dataset, tokenizer and matching bench. The training runner rejects a
different dataset. `python -m experiments.fast_study.replay`
rebuilds the release streams on CPU. With the local exports available,
`python -m experiments.fast_study.verify s m l` repeats the conversion
checks. See the saved checks for [S](results/s0/export_check.json),
[M](results/m0/export_check.json) and [L](results/l0/export_check.json).
Use the original sources for training from scratch on a clean results
directory. Each source commit is recorded in its metrics. The experiment
pins native initialization when constructing the research models.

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
