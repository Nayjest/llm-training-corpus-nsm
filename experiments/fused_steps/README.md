# Fused GEGLU in vg2 training

The fused implementation won 59 of 60 paired rounds. Estimated savings
for the training steps were 1.46% on S, 1.09% on M and 1.04% on L.
The proposed production revision is `vg2.1`. Both arms here used the
`vg2` decoder before that version label was introduced. These timings
provide no evidence of a change in final model quality.

[Measurement charges](results/cost.json) cover only the timing rental.

[Results](RESULTS.md) · [Paired GPU steps](measure.py) · [Triton kernel](kernel.py)

The [earlier FFN test](https://github.com/Nayjest/llm-training-corpus-nsm/blob/6d9369516f869ab4079968df9a7d782c55d4793d/experiments/next033/SPEED.md)
measured a single feed-forward block. On S that block took 12.14% less
time with an explicit kernel for the exact GELU equation and product.
This experiment tests the same kernel in the full training step, with
the rest of the decoder, tied output projection, cross entropy, backward,
gradient clipping, AdamW update and clearing gradients.

## Conditions

The implementation starts from [main at 8c32ef0c](https://github.com/Nayjest/llm-training-corpus-nsm/commit/8c32ef0c),
dataset 0.35.0 and the ten-epoch C recipes for S, M and L, seed 0.
The experiment branch adds a data collection hook to the trainer, includes
books and the access inventory in the cloud package, and gives the research
harness a way to invoke the kernel on the copied model. These changes are
local to this research branch. The candidate uses the same model parameters
and mathematical activation as vg2. Rounding can differ in BF16.

- [Preparation](prepare.py) uses the real packer and all ten epochs. It checks
  the three recipes share their data, schedule, batch size and context.
  The text sample takes the first 21 batches from each of the first eight
  epochs and 20 from each of the last two. The chat sample takes the first
  208 batches of the scheduled tail with the original target masks. Each
  batch has 32 sequences of length 512. The 0.35.0 tokenizer, access rotation,
  complete book pass, chat instructions, book questions and contrast family
  placement all run before timing. Both arms read the same tensors.
- On both paths, compare loss and the L2 norm of the gradient difference
  divided by the control gradient norm at identical initial weights. Check
  both the regular and last FFN widths against an FP32 reference. Stop if
  the width checks reach 0.5%, the decoder gradient reaches 3% or the
  absolute loss difference reaches 0.01. These are engineering checks.
  They do not prove that training converges to the same weights or scores.
- The fixed text decoder uses the trainer's full-graph Inductor backend.
  The variable head and loss stay outside. Text tensors reside on the GPU.
  The chat path stays eager and includes host-to-device batch copies and
  the trainer's per-step target count readback. The CPU tests compare
  single-step updates in this harness to the trainer, including chat.
- Each arm runs eight warm-up updates, then ten rounds of twenty updates
  per phase. The first arm alternates each round. Each arm keeps its own
  optimizer and continues from its timed text steps into chat. Text learning
  rates follow the first 208 training steps. Chat uses the configured tail
  rate. The reference and candidate start from identical weights and follow
  the same schedule, independently, without a reset between rounds.
- Synchronize CUDA at both ends of each block and use wall time. Compare
  the median of the ten ratios of candidate to control. Targets match
  within each pair. A throughput change uses the reciprocal time ratio.
  The order split helps identify noise from clocks and thermal drift.
  The weighted estimate multiplies each phase's median control time by its
  scheduled step count, then applies the paired time change.

This is a steady-state measurement on a single GPU. It excludes data
preparation, compilation, validation, logging to disk and checkpoint writes.
The models run short trajectories through sampled batches. No final chat
score or ten-epoch wall time can be inferred from these losses.

## Reproduction

**Build the access inventory from the dataset release.** The trainer is
based on 8c32ef0c. In that revision the new concepts change the generated
questions. A cold rebuild in German produces 35,110 training rows and a
different checksum from the 35,084 rows pinned by dataset 0.35.0.
The experiment used cached inventories whose hashes match the release in
all six languages. The [first command](prepare_access.py) uses the generator
from [the release](https://github.com/Nayjest/llm-training-corpus-nsm/commit/15d8c8cdfedd437284b26ca2429f91d93858e6d6)
in a temporary directory, validates the hashes and fills missing files in
the ignored training cache. It requires the release commit in local Git.

Use this revision's configuration names. Install the project requirements
and train the six-language tokenizer for this release. The cloud command
uses one paid rental and brings the three raw JSON files home. Use a clean
checkout or move any older result directory aside before a new measurement.

```sh
python -m experiments.fused_steps.prepare_access
python -m unittest experiments.fused_steps.test_measure training.test_value_gated training.test_text_decoder
python -m training.cloud up experiments/fused_steps/cloud.yml
python -m experiments.fused_steps.report
```

For direct measurement on Linux with native BF16 CUDA and Triton, run
`python -m experiments.fused_steps.prepare` on the same host first,
then `python -m experiments.fused_steps.measure`. The packed inputs
belong under the ignored `training/checkpoints/` directory.
The report command alone verifies the archived numbers without a GPU.
