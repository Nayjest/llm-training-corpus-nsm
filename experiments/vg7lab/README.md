# Quality after vg6.1 on 0.37.0

This branch holds the runners and raw observations for one decision.
Use the decoder with the highest mean number of correct chat answers over
S, M and L. In a tie with vg6.1, keep vg6.1. Use one decoder at all sizes.
The training and inference changes below are mutually exclusive trials.

| Runner ID | Change from vg6.1 |
| --- | --- |
| vg61 | Control with two Gated DeltaNet-2 updates, Canon-A and GEGLU |
| triple | Replace the two slots at thirds with three slots at quarters. Pay for each recurrent projection from the same layer's FFN. |
| unrotated | Omit RoPE only for recurrent queries and keys. Keep their normalization and gain, and keep ordinary attention intact. |
| ffn | Add a second four-tap causal depthwise residual filter after each FFN's input normalization. Use a separate cache and fund taps from the widest FFNs. |

The study starts from commit `b189ed76` and uses seed 0. It tests the actual
compiled vg6.1 training path on RTX 3090 with CUDA 13 and PyTorch 2.13.0.
The deterministic switch disables the training kernels being studied.
This is a one-seed comparison with fixed inputs. It cannot establish
repeatability of the weights or statistical significance across seeds.

## Audit without training

From the repository root with the training dependencies installed, run

```sh
python -m experiments.vg7lab.smoke
python -m experiments.vg7lab.analyze
```

The audit reconstructs all 2,818 prompts in benchmark 7.0.0, grades the
archived greedy replies, checks the recorded grades, compares inputs and
counts, then writes `comparison.json`. Transfer accuracy uses the archived
summary of the separate transfer benchmark. The raw per-size files are under
`results/<size>-<arm>/<size>-<arm>/`. The timing run in `speed/gpu.json`
alternates the four arms on one GPU with a fixed dense 32 × 512 batch.
Each arm warms up for 24 steps, then moves through each position in
the order once. Each timing block has 24 forward, backward, clipping and
AdamW steps at zero learning rate. Compare medians within each size before
averaging percentage changes. Full runs on separate machines include
different setup and clock rates.

## Reproduce the inputs and runs

Use an isolated checkout of this branch with an empty results directory.
Provide the same tokenizer and pinned pools for the six languages as in
the release C-e10 recipes. For cloud packaging, include the books and
access pools selected by `training/configs/s-c-e10.toml` in addition to
the Python files of this lab. The command-only job list in `full.yml`
does not select these extra files by itself. Its commands assume Linux.
Run these commands from the root, once per host for preparation and
once per model for training, substituting the runner ID and size.

```sh
python -m experiments.vg7lab.prepare
python -m experiments.vg7lab.run vg61 s
python -m experiments.vg7lab.cpu
```

Preparation uses the production trainer's epoch and chat builders. It
collects the ten complete epochs with masks and the chat input/target
pairs before any gradient steps. Training replays those tensors with
the release optimizer, schedule, clipping, chat phase and EMA. Intermediate
validation and checkpoint exports are omitted. The digest covers the
ordered input IDs, masks and chat targets, including padding. Check it
before combining observations from different environments. A Windows
CPU rehearsal produced a different pack (36,349 steps), which was
excluded. The Linux training runs used 36,342 text steps and 1,817 chat
steps. The matching SHA-256 starts with `54df6a4e4721ec2a`.

Run `cpu` before setting weights aside. It checks all parameters for
finiteness and compares cached and full-prefix logits on held-out synthetic
sequences with left padding. The repository retains measurements and
weight hashes. Checkpoints and packed training batches stay outside Git.
For a separate on-device speed measurement run `python -m experiments.vg7lab.steps`.
