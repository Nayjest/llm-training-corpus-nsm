# What changes during the last 96 steps?

This is a retention check for [plan item 4 and F40](../README.md#plan).
The historical comparison in #481 and #483 changed both the training
phase and the instructions. To separate them, each trial starts from
one exported model after its ordinary chat phase. The arms all use the
same tokenizer, language order, data release, seed and starting weights.

[Generated tables](results.md) · [Per-seed results](results.json)

## Design

| Arm | Extra AdamW steps | Peak learning rate | Added instructions |
|---|---:|---:|---:|
| base | 0 | — | 0 |
| replay | 96 | 0.000060 | 0 |
| fresh | 96 | 0.000060 | 384 |
| lowreplay | 96 | 0.000015 | 0 |
| low | 96 | 0.000015 | 384 |

S and M use 0.18.0, L uses 0.24.0. Compare within each row.
All three seeds use base, replay and fresh. Only seed 0 uses the two lower rates.

The continuations call the trainer's [chat phase](../../training/train.py)
with a fresh optimizer, a 20-step warmup and cosine decay, batch 8 and
context 512. They sample 2,400 records per language in release order
before tokenization and length filtering, as in the standalone continuation.
The corpus turns are identical for the same checkpoint. Insertion adds
supervision for a second conversation where it fits. The analysis checks
that subtracting those targets gives the replay target count in every arm.
The [generator](../../training/instructions.py) uses the #482 probe filter
and two letter targets per eight instructions for these four-language runs.

- **Replay minus base** estimates the combined effect of adding the
  phase, including a new optimizer, a small batch and ordinary examples.
  It cannot isolate any of those three mechanisms.
- **Fresh minus replay** estimates what adding instructions changes at
  fixed steps and identical ordinary examples.
- **Low minus fresh** changes only the peak learning rate. The lower
  peak was chosen after seeing the first pair of L results. Treat the
  comparison as exploratory.

The 925 chat checks use greedy generation in bfloat16, batch 96, with
the same scorer and stopping rules in every arm. This includes the 44
thread checks missing from the older 881-question comparison. The
[format diagnostic](../../training/check_instructions.py) uses its own
standard decoding settings. A scene requires both targets and, where
shown, both orders of the options. Reading and sleeping are outside the
fresh generator. The underlying corpus can still contain these actions.

These are short local continuations of Qwen3 checkpoints. The training
layout is packed, and the benchmark uses the native export layout.
The trials do not measure the effect on Value + Gated Attention, skill
streams, books or a model trained without an ordinary chat phase. They do
not establish transfer or a 90% learning threshold. No rented GPUs were used.

## Reproduce

Generation and collection both use the [frozen first-line grader](../../training/bench_v1.py) with the original 925 checks.

Use the original final weights and their run directories with the
dataset tags and commit `3c51513e` available locally. The runner reads
the original 925 checks from that commit and checks their digest. Run one checkpoint at a time. From
the repository root, repeat the following command for each source
listed in `results.json`. The output directory is for this study alone.

```sh
python -m experiments.refinement.run training/runs/<source> training/checkpoints/refinement base replay fresh
# Also run this for seed 0 of each model.
python -m experiments.refinement.run training/runs/<source> training/checkpoints/refinement lowreplay low
python -m experiments.refinement.analyze --collect training/checkpoints/refinement
python -m experiments.refinement.analyze
```

The runner reads the source weights without saving over them. It checks
the training texts against the run hashes and records the model file's
SHA-256. Collection re-scores the raw replies and checks the pairings.
The final command checks the saved report from the saved counts
without weights or a GPU.
