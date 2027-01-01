# vg6 candidates on 0.36.0

This branch holds the runners and paired records for the follow-up to vg5.
Use main at `59c5da97` as the reference. All twelve learning runs use the
new role-binding exercises, the same tokenizer, the C-e10 recipe on seed 0,
late chat averaging and the vg5 text loss. Earlier vg5 scores predate these
inputs. Use a fresh matched control for each size.

## Questions

1. **Selective Canon-A.** Retain local mixing in the first block and at
   the recurrent update only. Keep the FFN widths fixed. This saves
   5,120 / 8,960 / 16,128 parameters on S / M / L.
2. **Two recurrent blocks.** Move one middle DeltaNet-2 update to the
   one-third and two-thirds points and fund each update from its own FFN.
   [The adapter](placement.py) keeps the vg5 parameter counts.
3. **Fused RMSNorm and Canon-A.** Check [the kernel](fused.py) and timing
   independently. It combines normalization and a four-tap causal filter
   in training only. Recompute the normalized input in backward.
4. **Parallel attention and FFN.** Feed the same residual stream into
   separate attention and FFN norms, then add both outputs. The experiment
   changes the dependency in every block. Actual concurrency depends on the
   compiler. Use the same initialization and parameter counts as vg5.
6. **Test-time recurrence.** [Repeat one ordinary attention block](recur.py)
   just after DeltaNet with a separate cache. Apply one quarter of the
   second residual. Every control supplies the weights for its own repeat test.
   [The adaptive diagnostic](route.py) estimates the first-token probability
   on CPU in FP32 before considering any answers. Below 0.60, select the
   repeated path's reply. Otherwise use the ordinary reply. This offline
   policy estimates quality only. It has no deployed latency measurement.

## Decision and execution

Choose one architecture for all sizes. Compare mean chat pass counts on
S, M and L, 2,818 questions each, benchmark 7.0.0. Take the highest mean
if it beats the fresh control. Keep the same parameter ceilings. Report
transfer, language and skill changes separately. Do not mix a generation
policy with newly trained weights without measuring the combination.
One seed is a screen. It gives no measure of variation across seeds.

- [Prepare](prepare.py) uses a collection hook in the training loop to pack
  the ten epochs and chat minibatches without any parameter updates.
  Each machine stores a digest of IDs, masks and targets. Compare it
  along with the tokenizer, schedule and actual target counts.
- [Train and evaluate](run.py) with the [full launch](full.yml).
  Each machine runs one L or one M followed by S. It prepares the packs
  once. For a local reproduction use `python -m experiments.vg6lab.prepare`
  then `python -m experiments.vg6lab.run vg5 m` on a training host.
  Use `selective`, `placement` or `parallel` in place of `vg5` for the
  other training arms. Include the S C-e10 recipe when packaging a
  command run to ship book files and fixed access pools. Model weights
  stay outside Git. Save them before generation for independent checks.
- [Measure](timing.py) with [one card](timing.yml). Each path receives
  20 warmup steps and one 24-step window per position in the rotated
  order. The 32 × 512 synthetic batch has 16,352 targets. Use the median
  compiled BF16 text rate including loss, backward, clipping and AdamW
  at zero LR. A separate fixed-length generation clock decodes 48 new
  tokens for 32 prompts of 96 tokens, discarding the first of four rounds.
- Run `python -m unittest discover -s experiments/vg6lab` with CPU PyTorch
  for candidate, cache and numerical regression tests.

## Training throughput

[Raw results](speed/gpu.json) from one 350 W RTX 3090 give mean changes
of +4.39% for the fused operation, +4.12% for selective mixing, −9.98%
for two recurrent layers and +2.48% for parallel inputs. Each ratio uses
the vg5 median on the same card and size.

[The second test](production.py) exercises the actual trainer dispatch,
including the CUDA gradient test and nonzero taps at every layer.
Use [the integrated code](https://github.com/Nayjest/llm-training-corpus-nsm/commit/0a12c1c01919480efe5564a615e5f355003b77bc)
with this script in `experiments/vg6lab` and the [production job](production.yml).
It uses a separate RTX 3090, 24 warmup steps per path and six alternating
24-step windows each. See the [production medians and windows](release/vg51.json).
Run `python -m experiments.vg6lab.analyze --timing` on this branch to
check both measurements. Neither estimates time to a target chat score.
