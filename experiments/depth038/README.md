# Cross-layer values, content memory and conditional depth on 0.38.0

This research branch starts at main `7ac78aad`. The control is vg6.1.
The architecture decision requires the same benchmark on S, M and L.
The [complete screen](screen-comparison.json) selected **Refine**.
The [CPU checks](cpu-checks.json) cover implementation correctness.

| Arm | S / 2,818 | M / 2,818 | L / 2,818 | Mean | Text targets/s change |
| --- | ---: | ---: | ---: | ---: | ---: |
| vg6.1 | 778 | 830 | 859 | 822.3 | 0% |
| Bridge | 731 | 777 | 871 | 793.0 | −1.17% |
| Binding | 802 | 835 | 868 | 835.0 | −1.05% |
| Refine | 802 | 843 | 896 | 847.0 | −4.36% |

All twelve runs share 37,889,610 text and 423,482 chat targets.
Refine gained 954 replies and lost 880. It selected 4,137 of 5,987
control misses and 1,757 of 2,467 control hits for an extra pass at
the first answer token. We did not observe preferential routing to
the control's misses. The full training horizon was not tested.

The separate speed job and short runs cost about $0.184 combined.
A preemption ended the first Bridge L attempt before completion.
Only the restarted run is scored. The control L trained on a different
RTX 3090 from the other eleven. The separate timing job measured all
four arms on one RTX 3090.

## Three independent trials

| Arm | Change | S parameters | M parameters | L parameters |
| --- | --- | ---: | ---: | ---: |
| vg61 | Control | 8,910,533 | 17,288,326 | 36,302,984 |
| bridge | Select between first and recent recurrent values | 8,907,653 | 17,279,366 | 36,301,256 |
| binding | Retrieve key/value pairs written at different depths | 8,910,533 | 17,288,326 | 36,302,984 |
| refine | Route tokens through a shared FFN a second time | 8,903,173 | 17,278,022 | 36,289,736 |

- **Bridge.** For each token and head, a learned projection chooses a
  mixture of its first-layer value and the raw value at the most recent
  DeltaNet layer. The standard scalar mixes that result with the current
  value. Earlier experiments only changed how much of the first value
  was reused.
- **Binding.** An extra 48-dimensional causal attention head gets keys
  after the first recurrent layer, values after the second, and queries
  after the last block. Its separate cache lasts for one sequence.
  Queries and keys use RMS normalization without positional rotation.
  The output starts at zero. This tests access to previously observed
  content, with no external database or persistent memory.
- **Refine.** A token-local linear projection scores the state after
  the second DeltaNet block. Above a sigmoid threshold of 0.5 it gets a
  second pass through that block's shared GEGLU, scaled by the score.
  Below threshold the extra update is zero. Training evaluates a dense
  candidate update with a straight-through gate to keep a fixed graph.
  Inference gathers only selected rows. Record the first-token decisions
  on the 2,818 prompts and compare routing on control hits and misses.
  Harder prompts receiving more computation is a hypothesis to test.

Each trial funds its projections by trimming eight channels at a time
from the widest GEGLU until its parameter count fits. All trials keep
the standard tokenizer, Canon-A, two recurrent layers and optimizer.
The research modules are installed only by `candidates.candidate`.
They are reconstructed from the arm identifier and a state dict.

## Matched short run

The actual screen uses a smaller sample of the one-epoch pack. The full
release epoch is 6,623 text batches plus 331 chat batches. We took 2,500
complete text batches and 125 complete chat batches at evenly spaced
midpoints in order. All 12 models share the same pack and seed 0.
The experiment measures early learning. It cannot establish the ranking
after ten epochs. The original book and contrast counts describe the
source pack only. In particular 3,130 of 5,358 contrast examples were
delivered before subsampling.

The source pack came from the CPU trainer in this checkout on Windows
with `NSM_SCREEN=1`. Recreate it with `python -m experiments.depth038.prepare`,
then use `python -m experiments.depth038.subset 2500` and
`python -m experiments.depth038.lean pack`. The latter builds the bundle
locally. Its `up` subcommand starts one interruptible GPU for all jobs.
The SHA-256 for the sampled tensors is
`3c7a98b8eb442ef7653d5af40406bec59cda1a152808021eb9e8216eafad6275`.
See [measured throughput](speed/gpu.json) for the separate timing job.

## Evaluation

Use seed 0, the six-language release 0.38.0, the C recipe, chat EMA and
one control per size. The full comparison uses ten epochs. The optional
screen uses the trainer's one-epoch override, with its own book schedule
and output directory. Compare only runs from the same mode. Verify the
SHA-256 of every ordered input, training mask and chat target, then grade
all greedy generations again on chat benchmark 7.0.0. Compare mean
correct answers over S, M and L, giving each size equal weight. Keep the
control in a tie. Inspect ranked and exact transfer separately. A single
seed with fused training kernels cannot establish cross-seed stability.

Measure warm text throughput on one GPU with a fixed dense 32 × 512
batch and rotate all four arms through each position. Report the mean
of within-size percentage changes. The per-run decode timings include
a fixed 96-token prefix and 48 new tokens for 32 sequences. Full runs
can land on different GPUs, so their wall times are descriptive only.

## Local checks

Run from the repository root with the usual training environment.

```sh
python -m training.tokenizer --whole
python -m experiments.depth038.smoke
python -m experiments.depth038.check
python -m experiments.depth038.cloud plan full
python -m experiments.depth038.cloud pack full
```

`smoke` checks all parameter counts and both static and dynamic
generation on S. `check` uses six 96-token prefixes from release train
files, masks 21 positions per row and takes two CPU AdamW steps on each
configuration. It checks finite gradients, isolation between examples,
causality, left padding with aligned position IDs, dense versus sparse
outputs and cached logits. S also exercises full-graph capture on the
eager backend. The GPU kernels require a separate device check.

## Cloud runner

`experiments.depth038.cloud` wraps the repository cloud controller to
ship the release books, pinned pools, tokenizer and research modules.
The modes are `full`, `screen` and `steps`. Only `up` rents machines.
Use `plan` for the queues, `pack` for a local packaging test and
`offers` for the price list. The timing job has its own budget.
The Windows launcher uses the system trust store via `truststore`.

After the runs, use `python -m experiments.depth038.cpu` to validate
the returned weights and `python -m experiments.depth038.analyze` to
audit the raw replies and timing windows. Set `NSM_SCREEN=1` when
auditing short runs. Keep checkpoints and packed training data out of Git.
