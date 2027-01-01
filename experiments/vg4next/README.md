# vg4 follow-up on 0.36.0

This branch holds two independent tests. Use the same data, model dimensions and
evaluation as [the preceding vg4 study](../vg4lab/README.md).

## Does local mixing help the hybrid?

[The combination](combo.py) runs [Canon-A](https://arxiv.org/abs/2512.17351)
after the attention RMSNorm of every layer, including the recurrent layer.
It mixes the present input with three previous inputs through four learned
coefficients per channel. The filters start at zero on the residual path.
Keep the [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791) projection
initialization and trim groups of eight channels from the widest GEGLUs
to pay for the filters.

- Use the [saved vg4 controls](../vg4lab/results/) and [three new runs](full.yml).
  S, M and L each have one seed (0), ten C-e10 epochs and late chat averaging.
  The common 0.36.0 snapshot at `2526fcbf` predates the role-binding stream.
- Reject any mismatch in the tokenizer, packed text IDs, loss masks or chat
  inputs and targets before training. Each model sees 35,429 text steps and
  1,771 chat steps. Regrade 2,818 questions per model with chat benchmark 7.0.0.
- Choose the combination when it improves the unweighted mean of the three chat
  pass counts. The old total is 3,415. Do not select different decoders by size.
- Recheck the [paired analysis](analyze.py) with
  `python -m experiments.vg4next.analyze`. Only the experiment branch needs the runners.

## Can we recover the cost of vg4?

[One RTX 3090](speed.yml) measures the full text training step at 32 × 512
using a synthetic batch, compiled decoder, fused GEGLU, backward, clipping and
AdamW with zero learning rate. The [timing code](timing.py) compares three
[delta schedules](fast_chunks.py) with vg4's recurrent layer, and checks
the [compact gradient](compact_ce.py) independently on each decoder.

Use 16 warmup steps per path and the median of three interleaved 24-step windows.
Run vg4 first and last. Repeat the old vg3.1 network as a speed reference
on the same GPU. Each step has 16,352 prediction targets.
Check gradients on a partially masked batch too. No inference speed or
end-to-end training time is inferred from this measurement.
Run `python -m experiments.vg4next.analyze --timings` to print the recorded
measurements and gradient comparisons.

The [first screen](speed/gpu.json) gave +1.24%, −0.27% and +0.69% targets/s
for parallel reads, grouped reads and wider chunks vs the mean of the
two vg4 timings. We kept the original schedule. Backward-only loss fusion
improved the mean by 3.40%. Adding Canon-A with the original loss cost
another 5.39% vs vg4. The machine had a 210 W power limit.

### Text loss

Two more tests use the trainer with the updated backend selector. Copy
this `experiments/vg4next` directory into a clean checkout of the indicated
trainer revision for each. The speed tests use no corpus or model files.
The ground truth for each gradient check is PyTorch cross-entropy on the
same BF16 output tensor promoted to FP32.

1. For the [pilot](verify.py), use the [backward-only trainer](https://github.com/Nayjest/llm-training-corpus-nsm/commit/81b4c4301f86d5c2f355efd826d765285fb253b2)
   and run `python -m experiments.vg4next.verify`. The [recorded run](verified/training.json)
   used this change before rebasing it across #571. We rotated the order of
   PyTorch, backward-only fusion and [both passes](row_ce.py). On a 390 W
   RTX 3090 both passes beat PyTorch by 12.20%, 7.39% and 4.20% on S/M/L.
2. Run `python -m experiments.vg4next.production` with the [release trainer](https://github.com/Nayjest/llm-training-corpus-nsm/commit/77e6ec979072d8feb3a31da7ec869ec2d02ef121).
   This repeats the same-card comparison with the production kernel, adds
   vg3.1 and scales partially masked logits by 1, 5 and 12 for agreement tests.
   The vg4 and vg4.1 paths alternate which runs first on the same weights.
   Measure vg3.1 separately on the same card after each pair. Each path gets
   24 warmup steps and six windows of 24 timed steps.
3. On this research branch, run `python -m experiments.vg4next.analyze --release`
   to recompute the medians and differences from the [release record](release/paired.json).
   Mean changes weight sizes equally. A timing window contains the full text
   step at zero learning rate. It does not measure evaluation, chat or generation.

### Cache check for the combined model

An extra test with stronger filters exposed a dropped three-token history in
the recurrent layer during greedy generation. The original filter read the
length of this layer's empty KV slot. [The fix](causal.py) reads the first
attention layer's length instead. The regression test compares every logit
at three cached positions with uncached prefixes including left padding.

We found the problem after training started. The runner was already cached
in the process, so the first attempted change at evaluation time never ran.
We discarded S's entire first run (1,036/2,818) and stopped M and L before
evaluation. We restarted the same seed from scratch for each size. The M and
L machines reused the packed inputs and the S machine prepared them again.
The control models have no Canon-A filters and are unaffected.

For all three replacement runs [combo.py](combo.py) installs the corrected
function before training, checks it again before generation and writes
`cache_fix.json`. The analysis requires this record and regrades the raw text
with the original benchmark code. We kept the three final state dicts in
local storage for offline checks. The versioned archive contains the answers,
inputs' hashes and grades. Only the corrected runs enter the decision.

## Decision

**Select the combined decoder for vg5.** The [comparison](comparison.json)
uses one seed and holds vg4's loss and learning rates fixed. There were
3,454 passes across S/M/L vs 3,415. Mean accuracy rose 0.46 percentage
points, driven by M. Ranked transfer went from 49.98% to 49.78%.

| Size | vg4 passes / 2,818 | Combined passes / 2,818 | Change | Combined parameters |
| --- | ---: | ---: | ---: | ---: |
| S | 1,076 | 1,070 | −6 | 8,910,533 |
| M | 1,115 | 1,156 | +41 | 17,288,326 |
| L | 1,224 | 1,228 | +4 | 36,302,984 |

The [cache check](check_cache.py) reloads the locally archived state dicts.
Run `python -m experiments.vg4next.check_cache s /path/to/s-combo.pt` and
likewise for M and L. It checks all next-token scores at five positions in
each of four synthetic sequences with different amounts of left padding.
All 60 top tokens agreed with full recomputation. The largest relative L2
logit discrepancy in FP32 was below 0.0000022. See each run's
`cache_test.json` for the weights digest and per-step errors.

## Final training comparison

Use [the release code](https://github.com/Nayjest/llm-training-corpus-nsm/commit/9493816fc85dba8a9b4264b87ac3afa64076df17)
with this directory and run `python -m experiments.vg4next.final`. The
[final test](final.py) rotates all six possible orders of the three training
paths on one RTX 3090 at 300 W. Use the same synthetic batch, 24 warmup
steps per path, six windows of 24 steps, compiled BF16 decoder, clipping,
AdamW at zero LR and timing rules as above. The vg4 decoder runs with both
the old and the new loss. The vg5 decoder runs with the new loss. The
[record](vg5/training.json) includes raw timing windows, loss checks and
the medians. Each window processes 392,448 targets.

| Size | vg4 targets/s | vg4.1 targets/s | vg5 targets/s | vg5 vs vg4 | vg5 vs vg4.1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 381,030 | 427,072 | 396,196 | +4.0% | −7.2% |
| M | 240,376 | 258,013 | 242,791 | +1.0% | −5.9% |
| L | 137,010 | 142,473 | 136,044 | −0.7% | −4.5% |

The unweighted means of relative changes are +1.43% vs vg4 and −5.88% vs
vg4.1. The vg4.1 gain over vg4 on this card is 7.80%. Always compare timings
from the same host. The full learning runs above used different hosts.
