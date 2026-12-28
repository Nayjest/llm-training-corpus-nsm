# Matched architecture screen on 0.28.0

This is an isolated study. The production training and inference code is unchanged.
Each worker trains all four arms for one text epoch at LR 0.001 and the same 5%
chat tail. The training corpus includes the current book mix and scheduled
instructions. All four models run on the same host for each size × seed, with
rotating order across groups. The final greedy benchmark has 977 checks.

- **base** uses the scalar interpolation in Value + Gated.
- **head** learns a separate weight per head, initialized to 0.5.
- **dynamic** learns a bounded, token-dependent interpolation per head. The
  adapter matches the archived 600-step study's implementation.
- **conv** adds width-four causal dynamic QKV filtering before QK normalization
  and rotary positions. It uses head-wise filters and four PyTorch shifts,
  inspired by [Sieberling et al.](https://arxiv.org/html/2606.03825v2#S2).

All sizes stay within the native Qwen3 parameter ceiling. The study does not
export candidate weights in the stock format. CPU mode exercises updates,
chat masks and cache equivalence on a fixed sample. It cannot rank models.

```sh
python -m unittest experiments.arch028.test_mixing experiments.arch028.test_conv
python -m experiments.arch028.run s 0 training/checkpoints/screen028/s --cpu
python -m experiments.arch028.run m 0 training/checkpoints/screen028/m --cpu
python -m experiments.arch028.run l 0 training/checkpoints/screen028/l --cpu
python -m experiments.arch028.check training/checkpoints/screen028 --cpu
```

The [cloud manifest](screen.yml) has nine paired groups. Launching it incurs
rental charges. Use an empty results directory and the stock training dependencies.

```sh
python -m experiments.arch028.cloud up experiments/arch028/screen.yml --no-dashboard
python -m experiments.arch028.check training/checkpoints/arch028/0
```

Repeat the check for seeds 1 and 2. Compare greedy counts, chat validation
and probe accuracy, targets per second excluding the first 100 steps, peak
allocation and wall time. Time includes compilation, packing and evaluation
within each arm, excluding shared dataset setup. A screen can select a
candidate for a full run. A screen alone cannot establish a new default.
