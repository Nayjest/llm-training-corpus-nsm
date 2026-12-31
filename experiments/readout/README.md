# A fixed readout scale for 4XS

This is an optional text control for [plan item 7](../README.md#plan).
It tests whether a narrow model learns faster when it can assign a
larger score to the right token early in training. It leaves the main
S recipe and the original 4XS control unchanged.

## What to use now

Use the two [4XS](../../training/configs/4xs.toml) and
[4XS scale 4](../../training/configs/experiments/readout/4xs-scale4.toml) configs
with the same seed. The new name keeps the run and its checkpoints
separate. Both use 738,112 parameters, the same tokenizer, batches,
optimizer and schedule. These commands use the checked-out release.

```sh
python -m training.train training/configs/4xs.toml --seed 0
python -m training.train training/configs/experiments/readout/4xs-scale4.toml --seed 0
```

`[model] logit_scale` defaults to 1. The multiplier acts on the final
RMSNorm output before the tied vocabulary head. At fixed weights a
positive scale preserves the ordering of logits. It changes softmax
probabilities and gradients, so an already trained checkpoint cannot
gain these greedy answers by changing its temperature.

The trainer uses the same scale for masked training positions, evaluation
and generation. `last.pt` keeps the original gain and optimizer state.
Resume with the same config. For `best/` and `final/`, use
`training.model.export` as the trainer does. It multiplies a copy of the
final RMSNorm gain and writes an ordinary Qwen3 checkpoint. A separate
`training.chat_phase` restores the training parameterization once.

## Earlier one-epoch pilot

These are paired results on a local snapshot labelled 0.7.0. All twelve
split files differ from the tag `datasets-v0.7.0`. The current release
also uses a different tokenizer and benchmark. The [counts and input
hashes](results.json) identify the pilot. They cannot reconstruct that
snapshot from a public tag.

Each pair started from the same weights and saw the same 17,347,876
prediction targets in the same order. The learning rate decayed within
one epoch. Exact answers are averaged over English, Spanish, Polish and
Ukrainian. Bench counts greedy answers passing the keyword checks.
The runs shared a local GPU and incurred no rental cost.

| Seed | Scale | Valid exact | Probe exact | Bench |
|---:|---:|---:|---:|---:|
| 0 | 1 | 12.86% | 13.41% | 42/227 |
| 0 | 4 | 30.56% | 30.75% | 63/227 |
| 1 | 1 | 13.20% | 13.42% | 33/227 |
| 1 | 4 | 33.35% | 33.02% | 75/227 |

The two seeds support trying this setting. They leave final accuracy,
throughput and skill acquisition open.

## Trainer check on release 0.21.0

Appending `--cpu --smoke` to each command above runs the trainer on a
small slice. Both completed 32 updates on the same 454,240 targets with
the release's digit-splitting tokenizer. The learning rate was still
warming up. Bits per character fell further with the scaled readout,
but neither model answered a full question correctly. This checks the
training and checkpoint paths only.

| Scale | Valid BPC | Probe BPC | Valid exact | Probe exact |
|---:|---:|---:|---:|---:|
| 1 | 4.1828 | 4.2879 | 0.00% | 0.00% |
| 4 | 3.9604 | 4.0588 | 0.00% | 0.00% |

Run `python -m experiments.readout.analyze` to regenerate and check both tables.

## Further research

1. Compare both 4XS configs on a single released dataset and tokenizer
   for all ten epochs, with seeds 0, 1 and 2. Record validation accuracy
   and elapsed training time at each evaluation. Compare final probe and
   benchmark scores by seed. Keep the baseline until the gain holds up.
2. Before changing the main model, repeat the comparison at its width.
   For skills, use fresh training examples and report steps to 90% on
   at least 512 held-out records per skill under the
   [experiment rules](../README.md#rules-for-every-experiment).
3. Measure projection fusion with identical QK gains and positional
   encoding first. Test embedding shortcuts, removing RoPE, sharing
   middle layers and factorizing embeddings separately. Each changes
   capacity or compute and needs its own control.
