# The pilot's results

Written by `python -m experiments.generator_targets.analyze --write` from `results/`.

## Each run

| arm | seed | 977 checks | grounding | belief | logic | para_new | valid | probe | skills | text bpc | minutes | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T0 | 0 | 391 | 19 | 11 | 5 | 85 | 79.08% | 74.28% | 62 | 0.3811 | 63.4 | NVIDIA GeForce RTX 3090 |
| T0 | 1 | 403 | 26 | 5 | 4 | 93 | 79.59% | 73.67% | 60 | 0.3921 | 56.6 | NVIDIA GeForce RTX 3090 |
| T0 | 2 | 419 | 28 | 5 | 4 | 87 | 80.60% | 75.97% | 61 | 0.3802 | 44.9 | NVIDIA GeForce RTX 3090 |
| D | 0 | 365 | 24 | 7 | 5 | 87 | 71.92% | 69.37% | 48 | 0.4048 | 61.6 | NVIDIA GeForce RTX 3090 |
| D | 1 | 334 | 22 | 11 | 3 | 71 | 72.36% | 68.69% | 50 | 0.4414 | 57.4 | NVIDIA GeForce RTX 3090 |
| D | 2 | 355 | 25 | 14 | 4 | 79 | 71.97% | 68.94% | 51 | 0.4053 | 45.2 | NVIDIA GeForce RTX 3090 |
| SD | 0 | 360 | 26 | 15 | 5 | 81 | 71.72% | 69.33% | 50 | 0.3986 | 65.8 | NVIDIA GeForce RTX 3090 |
| SD | 1 | 344 | 23 | 13 | 5 | 84 | 71.73% | 68.64% | 45 | 0.4064 | 60.4 | NVIDIA GeForce RTX 3090 |
| SD | 2 | 351 | 25 | 9 | 4 | 77 | 71.86% | 68.71% | 52 | 0.3981 | 48.2 | NVIDIA GeForce RTX 3090 |

## Each arm against T0, paired by seed

Δ is the arm minus T0 on the same seed; the mean over the seeds, and in brackets each seed.

| arm | Δ 977 checks | seeds up | Δ grounding | Δ belief | Δ logic | Δ para_new | Δ valid | Δ probe | Δ skills | Δ text bpc | time × T0 | at equal steps |
|---|---|---:|---|---|---|---|---|---|---|---|---|---|
| D | -53.0 (-26, -69, -64) | 0/3 | -0.7 (+5, -4, -3) | +3.7 (-4, +6, +9) | -0.3 (+0, -1, +0) | -9.3 (+2, -22, -8) | -7.67 | -5.64 | -11.3 (-14, -10, -10) | +0.0327 | 0.998 | fails |
| SD | -52.7 (-31, -59, -68) | 0/3 | +0.3 (+7, -3, -3) | +5.3 (+4, +8, +4) | +0.3 (+0, +1, +0) | -7.7 (-4, -9, -10) | -7.98 | -5.74 | -12.0 (-12, -15, -9) | +0.0166 | 1.059 | fails |

At equal steps (README.md): at least +5 of the 977 on the mean and up in two of three seeds; valid and probe each no more than a point lower; no more than two skills fewer.

## Equal time

Where an arm took more than 1.02× T0's wall time, its main phase's valid and probe answers (corpus layout, the checks every 1,000 steps) are read at T0's wall time on the same seed, against T0's at its end. It must be no more than 0.5 points below on the mean.

| arm | seed | T0 minutes | arm minutes | T0 valid / probe at its end | arm valid / probe at T0's time |
|---|---:|---:|---:|---|---|
| D | 0 | 46.2 | 45.1 | 75.38% / 69.66% | 67.02% / 64.04% |
| D | 1 | 42.4 | 43.1 | 75.72% / 69.29% | 66.48% / 63.59% |
| D | 2 | 35.0 | 35.3 | 76.43% / 71.81% | 66.67% / 63.61% |
| SD | 0 | 46.2 | 48.9 | 75.38% / 69.66% | 63.93% / 61.32% |
| SD | 1 | 42.4 | 46.2 | 75.72% / 69.29% | 62.33% / 59.75% |
| SD | 2 | 35.0 | 38.3 | 76.43% / 71.81% | 61.83% / 59.29% |

| arm | time × T0 | at equal steps | at equal time | proposed |
|---|---:|---|---|---|
| D | 0.998 | fails | fails (equal steps) | no |
| SD | 1.059 | fails | fails | no |

## Memorisation, unknowns, facts over the run, the decision's share

| arm | seed | valid − train text bpc | «unknown» to answerable | answered unanswerable | facts at 3,000, 6,000, 10,000, end | decision share, main phase mean |
|---|---:|---:|---:|---:|---|---:|
| T0 | 0 | +0.0937 | 1.61% | 25.53% | 16.2%, 26.3%, 34.7%, 60.4% | — |
| T0 | 1 | +0.0943 | 1.71% | 24.75% | 9.9%, 24.1%, 20.0%, 59.4% | — |
| T0 | 2 | +0.0971 | 1.53% | 26.75% | 14.1%, 20.1%, 30.2%, 57.4% | — |
| D | 0 | +0.0900 | 3.13% | 26.30% | 4.8%, 6.4%, 8.5%, 48.1% | 15.5% |
| D | 1 | +0.0838 | 3.53% | 29.08% | 5.3%, 9.0%, 8.6%, 44.6% | 15.5% |
| D | 2 | +0.0904 | 3.02% | 27.30% | 4.6%, 6.8%, 9.6%, 46.6% | 15.6% |
| SD | 0 | +0.0897 | 3.13% | 30.85% | 3.0%, 6.4%, 10.8%, 47.1% | 15.5% |
| SD | 1 | +0.0898 | 3.13% | 28.75% | 4.1%, 6.9%, 9.6%, 46.9% | 15.5% |
| SD | 2 | +0.0865 | 2.70% | 27.08% | 3.1%, 7.6%, 9.5%, 44.6% | 15.6% |

## Determinism

T0 seed 0 trained twice, on NVIDIA GeForce RTX 3090 and NVIDIA GeForce RTX 3090: final weights the same (`8e014f6ade57e91c`, `8e014f6ade57e91c`); 977 checks 391 and 391.

## Targets placed

- D: {"soft": false, "decision_weight": 1000.0, "nodes": 47167, "placed": {"decision episode:counterfactual": 1448, "decision logic:unknown": 3078, "decision mind:belief": 1810, "decision mind:knows": 688, "decision pretend:text": 3390, "decision pretend:world": 3390, "decision unknown": 9056, "free placed": 4417697, "free unaligned": 3}, "decision_share": {"main": 0.14389, "chat": 0.39264}}
- SD: {"soft": true, "decision_weight": 1000.0, "nodes": 47167, "placed": {"decision episode:counterfactual": 1448, "decision logic:unknown": 3078, "decision mind:belief": 1810, "decision mind:knows": 688, "decision pretend:text": 3390, "decision pretend:world": 3390, "decision unknown": 9056, "free placed": 4417697, "free unaligned": 3}, "decision_share": {"main": 0.1439, "chat": 0.39224}}
