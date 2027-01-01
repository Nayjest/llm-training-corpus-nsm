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

## Selection

**Select two recurrent layers for vg6.** The quality comparison uses
vg5 arithmetic for every training run. The later speed comparison
includes vg5.1's training kernel.

| Decoder or policy | S / 2,818 | M / 2,818 | L / 2,818 | Mean correct | Change over all 8,454 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vg5 control | 1,049 | 1,152 | 1,196 | 1,132.3 | 0 |
| Selective Canon-A | 1,057 | 1,126 | 1,185 | 1,122.7 | −29 |
| **Two DeltaNet-2 updates** | **1,055** | **1,153** | **1,239** | **1,149.0** | **+50** |
| Parallel inputs | 1,029 | 1,106 | 1,197 | 1,110.7 | −65 |
| Repeat once on vg5 | 1,040 | 1,135 | 1,187 | 1,120.7 | −35 |
| Repeat below 0.60 on vg5 | 1,039 | 1,140 | 1,184 | 1,121.0 | −34 |

The repeated pass took 13.50%, 12.10% and 14.76% longer for S, M and L
in the fixed generation test. The adaptive diagnostic repeated 2,805 of
8,454 replies. Neither policy improved any size.

Run `python -m experiments.vg6lab.analyze` on this branch to regrade all
50,724 stored responses with benchmark 7.0.0, check prompt digests, the
input packs and training totals and verify the adaptive selection. Each
[run folder](results) stores its answer packet, input metadata for trained
models, score and transfer report or routing decision. The [comparison](comparison.json)
includes paired changes by language and skill. The 12 trained checkpoints
are excluded from Git. To repeat the secondary probes, place each local
`weights.pt` beside its `done.json`, then run
`python -m experiments.vg6lab.cpu_cache` and
`python -m experiments.vg6lab.route s path/to/s-vg5/weights.pt`
for each control size with the corresponding size argument.

**Cache audit.** On the original CUDA run with TF32 allowed, nine
of 15 probes exceeded 0.001 relative L2 error in at least one of
three cached steps. The largest error was 0.001264 rounded up.
The next-token argmax agreed in all 180 comparisons. We retained each
CUDA measurement and its original threshold flag. We repeated all
checks on CPU with the same weights and padded inputs in FP32.
The maximum relative L2 was under 0.00000219 and all 180 argmaxes
matched. The CPU records include the SHA-256 digest of each checkpoint.

## Integrated vg6 timing

Copy [decision.py](decision.py) into the same path under
[the integrated decoder](https://github.com/Nayjest/llm-training-corpus-nsm/commit/3602c1ec4e1ba5a39f855e94d47aab32a732c30a)
and run `python -m experiments.vg6lab.decision` on one RTX 3090.
[Cloud settings](decision.yml) and [raw windows](release/vg6.json)
are archived here. The test visits every order of vg5, vg5.1 and vg6.
Use the same compiled step, nonzero taps, zero learning rate, synthetic
batch and 24-step windows as in the two-way production comparison.
No trained weights are used to measure throughput.

**Integrated training speed.** On a single 350 W RTX 3090 we timed
all six orders of the three versions. Each path used 24 warmup steps
and six 24-step windows with the same synthetic 32 × 512 batch and
nonzero Canon-A taps. Medians include loss, backward, clipping and AdamW
at zero LR. The average of the three throughput changes was −10.62%
vs vg5.1 and −6.68% vs vg5. At fixed text volume, the measured time
per step rose 11.93% on average vs vg5.1. This excludes setup, chat
and evaluation.

| Size | vg5 targets/s | vg5.1 targets/s | vg6 targets/s | vg6 vs vg5.1 |
| --- | ---: | ---: | ---: | ---: |
| S | 412,158 | 430,135 | 375,753 | −12.64% |
| M | 251,436 | 262,585 | 234,331 | −10.76% |
| L | 142,049 | 148,375 | 135,805 | −8.47% |

## vg6.1 training measurements

The main branch now includes dataset 0.37.0. All timings below use
synthetic inputs with the current C-e10 dimensions. No dataset was trained.
The integrated decoder and trainer are [here](https://github.com/Nayjest/llm-training-corpus-nsm/commit/0e33175893a77912507f76cbee09293f55fe7415). Copy the scripts
from this directory into `experiments/vg6lab` in that revision, with
the same package paths. The original 0.36.0 comparison above is separate.

1. Run `python -m experiments.vg6lab.verify_delta` on CPU to compare the
   32-token solve and its manual derivatives against autograd with the
   original 64-token chunks. The first proposed GPU inverse used a
   truncated series with repeated squaring. It failed the all-keys-equal
   stress case with 3.71 × 10⁻⁴ relative L2 error in the erase gradient.
   We discarded that implementation. The replacement doubles the
   diagonal block width at each stage using triangular block inversion.
2. [The direct probe](blocks.py) uses 512 tokens, normalized q and k,
   gated erase vectors, and log decays sampled from the model's range.
   For each fixture, [probe.json](deltatime/probe.json) records relative
   L2 errors in the output and gradients of q, k, erase, gated value
   and log decay. The acceptance limit is 10⁻⁴ for each. The largest
   observed error was 1.61 × 10⁻⁶ rounded up. Both implementations passed.
   The 32 × 7 × 512 × 64 microbenchmark measured one forward and
   backward per step. Median time over five 35-step windows after 12
   warmup steps was 6.908 ms for vg6, 4.259 ms for the [IEEE variant](ieee_delta.py)
   and 3.575 ms for the three-product TF32 variant. Select the latter.
   The archive assigns the IEEE variant to the lab and imports the
   winning kernel from training. The original probe used the opposite
   file locations.
3. [Full step](steps.py) and [cloud settings](steps.yml) use the
   actual training dispatch on both paths and the integrated CUDA test.
   Run `python -m experiments.vg6lab.steps` on a Linux CUDA machine.
   Inspect [raw results](deltatime/steps.json). To check the medians on
   CPU, run `python -m experiments.vg6lab.check_steps` on this branch.

| C-e10 | vg6 targets/s | vg6.1 targets/s | Throughput change | Time per step |
| --- | ---: | ---: | ---: | ---: |
| S | 358,598 | 403,348 | +12.48% | −11.09% |
| M | 211,830 | 231,710 | +9.38% | −8.58% |
| L | 118,224 | 125,740 | +6.36% | −5.98% |
| 2XL | 45,162 | 47,230 | +4.58% | −4.38% |

**Same-card comparison.** On one 350 W RTX 3090 we alternated which
version ran first over six pairs of 24-step windows after 24 warmup
steps each. The table gives median throughput, then changes computed
from unrounded medians. Each version used identical initialized weights
and nonzero filter taps, a fixed synthetic batch of 32 × 512 tokens,
16,352 targets, BF16 compiled decoding, loss, backward, clipping and AdamW
at zero LR. The 2XL probe ended
at 87 °C and 1,050 MHz. All six pairs favored vg6.1, with gains from
0.57% to 7.27%. The 2XL magnitude deserves caution. The earlier vg5.1
comparison used a different card.
These measurements establish a gain over vg6. They exclude compilation,
data preparation, chat and evaluation.
