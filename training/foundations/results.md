# Foundations transfer: the numbers

Drawn by `python -m training.foundations.analyze` from the runs; [README.md](README.md) reads them.

Symbolic tokens an epoch: 152,639 of 17,569,657 (0.87%).

## The runs

| arm | seed | run | steps | tokens | symbolic tokens | minutes |
|---|---:|---|---:|---:|---:|---:|
| none | 0 | [2026-12-17_qwen3-s-sym-none_d0.11.0_s0](../runs/2026-12-17_qwen3-s-sym-none_d0.11.0_s0/) | 12,300 | 174.8M | 0.00M | 20 |
| none | 1 | [2026-12-17_qwen3-s-sym-none_d0.11.0_s1](../runs/2026-12-17_qwen3-s-sym-none_d0.11.0_s1/) | 12,300 | 174.8M | 0.00M | 21 |
| none | 2 | [2026-12-17_qwen3-s-sym-none_d0.11.0_s2](../runs/2026-12-17_qwen3-s-sym-none_d0.11.0_s2/) | 12,300 | 174.8M | 0.00M | 21 |
| mixed 0.87% | 0 | [2026-12-17_qwen3-s-sym-mixed_d0.11.0_s0](../runs/2026-12-17_qwen3-s-sym-mixed_d0.11.0_s0/) | 12,300 | 174.9M | 1.52M | 20 |
| mixed 0.87% | 1 | [2026-12-17_qwen3-s-sym-mixed_d0.11.0_s1](../runs/2026-12-17_qwen3-s-sym-mixed_d0.11.0_s1/) | 12,300 | 175.0M | 1.52M | 20 |
| mixed 0.87% | 2 | [2026-12-17_qwen3-s-sym-mixed_d0.11.0_s2](../runs/2026-12-17_qwen3-s-sym-mixed_d0.11.0_s2/) | 12,300 | 174.9M | 1.52M | 21 |
| first 0.87% | 0 | [2026-12-17_qwen3-s-sym-first_d0.11.0_s0](../runs/2026-12-17_qwen3-s-sym-first_d0.11.0_s0/) | 12,300 | 174.9M | 1.53M | 20 |
| first 0.87% | 1 | [2026-12-17_qwen3-s-sym-first_d0.11.0_s1](../runs/2026-12-17_qwen3-s-sym-first_d0.11.0_s1/) | 12,300 | 174.9M | 1.53M | 21 |
| first 0.87% | 2 | [2026-12-17_qwen3-s-sym-first_d0.11.0_s2](../runs/2026-12-17_qwen3-s-sym-first_d0.11.0_s2/) | 12,300 | 174.9M | 1.53M | 20 |
| mixed 5.0% | 0 | [2026-12-17_qwen3-s-sym-x6_d0.11.0_s0](../runs/2026-12-17_qwen3-s-sym-x6_d0.11.0_s0/) | 12,300 | 175.7M | 8.78M | 20 |
| mixed 5.0% | 1 | [2026-12-17_qwen3-s-sym-x6_d0.11.0_s1](../runs/2026-12-17_qwen3-s-sym-x6_d0.11.0_s1/) | 12,300 | 175.6M | 8.77M | 20 |
| mixed 5.0% | 2 | [2026-12-17_qwen3-s-sym-x6_d0.11.0_s2](../runs/2026-12-17_qwen3-s-sym-x6_d0.11.0_s2/) | 12,300 | 175.7M | 8.78M | 20 |
| first 5.0% | 0 | [2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s0](../runs/2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s0/) | 12,300 | 175.6M | 8.85M | 21 |
| first 5.0% | 1 | [2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s1](../runs/2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s1/) | 12,300 | 175.6M | 8.85M | 20 |
| first 5.0% | 2 | [2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s2](../runs/2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s2/) | 12,300 | 175.6M | 8.85M | 20 |

## Effective natural data (valid)

Natural tokens the control needed to reach each arm's natural valid bpc, over the natural tokens the arm read, as a geometric mean over the steps of a window; per seed, then the mean and its 95% interval over seeds. 1.00 is no transfer. *Break-even* is the ratio a symbolic token worth one natural token would give (all tokens read over natural ones). Windows: early = steps 250–2,000, middle = 2,000–9,840.

| arm | window | seed 0 | seed 1 | seed 2 | mean | break-even | a symbolic token, in natural tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| mixed 0.87% | early | 1.001 | 0.999 | 1.001 | 1.000 (0.997–1.004) | 1.009 | +0.03 |
| mixed 0.87% | middle | 0.963 | 0.985 | 0.982 | 0.977 (0.947–1.007) | 1.009 | -2.66 |
| mixed 0.87% | all constant-lr steps | 0.970 | 0.988 | 0.985 | 0.981 (0.957–1.004) | 1.009 | -2.21 |
| first 0.87% | early | 1.079 | 1.118 | 1.115 | 1.104 (1.051–1.160) | 1.118 | +0.88 |
| first 0.87% | middle | 0.947 | 1.005 | 0.990 | 0.980 (0.908–1.059) | 1.023 | -0.84 |
| first 0.87% | all constant-lr steps | 0.967 | 1.023 | 1.008 | 0.999 (0.930–1.074) | 1.038 | -0.02 |
| mixed 5.0% | early | 1.020 | 1.028 | 0.992 | 1.013 (0.968–1.061) | 1.053 | +0.26 |
| mixed 5.0% | middle | 0.958 | 0.957 | 0.928 | 0.948 (0.906–0.991) | 1.053 | -1.00 |
| mixed 5.0% | all constant-lr steps | 0.967 | 0.967 | 0.938 | 0.957 (0.915–1.001) | 1.053 | -0.82 |
| first 5.0% | early | 1.158 | 1.099 | 1.090 | 1.115 (1.027–1.211) | 1.762 | +0.15 |
| first 5.0% | middle | 0.948 | 0.879 | 0.973 | 0.932 (0.818–1.063) | 1.150 | -0.45 |
| first 5.0% | all constant-lr steps | 0.968 | 0.900 | 0.985 | 0.951 (0.844–1.070) | 1.207 | -0.24 |

The break-even is taken over the same steps as the ratio: those where the control's curve reaches the arm's bpc. The last column is (ratio − 1) / (break-even − 1): 1 is a symbolic token worth one natural token, 0 worth nothing, below 0 harmful.

## By group of natural records, against the control

Seed by seed against the control: valid bpc minus the control's at the same step (×1000, the mean over steps 2,000–9,840), the final model's valid bpc minus the control's (×1000), and its valid answers right minus the control's (points). Mean over seeds and its 95% interval. Below zero in bpc, above zero in answers: better than the control. Groups are compared on plain differences, not effective data: a group's curve can be too flat in the middle of training to read tokens off it.

| arm | group | answers | bpc, middle | bpc, final | answers right, final |
|---|---|---:|---:|---:|---:|
| mixed 0.87% | natural | 24,378 | +0.86 ± 1.19 | +0.48 ± 0.95 | -0.2 ± 1.9 |
| mixed 0.87% | digits | 1,044 | -0.87 ± 2.49 | -0.33 ± 3.77 | -0.3 ± 8.6 |
| mixed 0.87% | in words | 1,612 | +1.82 ± 3.71 | +0.45 ± 3.95 | -0.2 ± 1.1 |
| mixed 0.87% | other kinds | 5,954 | +0.89 ± 1.67 | +0.25 ± 1.78 | +0.1 ± 2.9 |
| mixed 0.87% | stories | 15,768 | +0.88 ± 0.89 | +0.60 ± 1.12 | -0.3 ± 1.8 |
| mixed 0.87% | symbolic | 205 | -5539.88 ± 187.10 | -6316.27 ± 201.16 | +74.1 ± 3.2 |
| first 0.87% | natural | 24,378 | +1.35 ± 2.92 | -0.01 ± 0.24 | -0.2 ± 2.0 |
| first 0.87% | digits | 1,044 | +10.27 ± 8.73 | +0.68 ± 3.67 | -0.3 ± 4.1 |
| first 0.87% | in words | 1,612 | +2.44 ± 2.29 | +0.17 ± 10.10 | -0.1 ± 2.0 |
| first 0.87% | other kinds | 5,954 | +1.27 ± 2.83 | -0.24 ± 0.80 | -0.5 ± 4.1 |
| first 0.87% | stories | 15,768 | +0.88 ± 2.86 | +0.03 ± 0.66 | -0.1 ± 1.1 |
| first 0.87% | symbolic | 205 | -145.62 ± 453.11 | -57.85 ± 492.10 | +0.7 ± 0.7 |
| mixed 5.0% | natural | 24,378 | +3.08 ± 1.67 | +2.39 ± 0.80 | -0.6 ± 2.2 |
| mixed 5.0% | digits | 1,044 | +1.65 ± 14.06 | -1.93 ± 2.15 | +1.3 ± 7.2 |
| mixed 5.0% | in words | 1,612 | +2.95 ± 2.73 | +1.74 ± 3.12 | -0.0 ± 3.3 |
| mixed 5.0% | other kinds | 5,954 | +4.00 ± 2.84 | +3.30 ± 1.79 | -0.9 ± 2.2 |
| mixed 5.0% | stories | 15,768 | +2.84 ± 0.91 | +2.33 ± 0.69 | -0.6 ± 1.8 |
| mixed 5.0% | symbolic | 205 | -5918.47 ± 195.41 | -6489.75 ± 199.49 | +98.0 ± 2.4 |
| first 5.0% | natural | 24,378 | +7.98 ± 4.99 | +3.44 ± 2.11 | -0.8 ± 1.5 |
| first 5.0% | digits | 1,044 | +17.10 ± 4.78 | +5.10 ± 5.42 | -3.4 ± 9.3 |
| first 5.0% | in words | 1,612 | +3.27 ± 6.14 | +2.95 ± 7.41 | -0.9 ± 1.6 |
| first 5.0% | other kinds | 5,954 | +10.47 ± 4.96 | +4.85 ± 2.56 | -1.6 ± 2.4 |
| first 5.0% | stories | 15,768 | +6.93 ± 5.24 | +2.91 ± 1.76 | -0.3 ± 1.0 |
| first 5.0% | symbolic | 205 | -303.66 ± 140.81 | -198.30 ± 466.28 | -0.5 ± 0.0 |

## At the same step: natural valid bpc minus the control's (×1000)

Paired by seed (the same seed starts from the same weights in every arm); the mean over a window's steps, then the mean and its 95% interval over seeds.

| arm | early | middle | final (after the decay) |
|---|---:|---:|---:|
| mixed 0.87% | +1.49 ± 6.39 | +0.86 ± 1.19 | +0.48 ± 0.95 |
| first 0.87% | +2.67 ± 6.16 | +1.35 ± 2.92 | -0.01 ± 0.24 |
| mixed 5.0% | +9.38 ± 11.41 | +3.08 ± 1.67 | +2.39 ± 0.80 |
| first 5.0% | +1178.38 ± 149.40 | +7.98 ± 4.99 | +3.44 ± 2.11 |

## The final models

Mean over seeds and the band from the lowest to the highest seed. Natural records pooled over languages and types; *digits*: estimate, grid, numbers, program, sequence; *in words*: arithmetic, calendar, clock, spelling.

| arm | valid natural bpc | valid natural right | probe natural right | valid digits right | valid in words right | valid other kinds right | valid stories right | valid symbolic right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 0.1816 (0.1812–0.1817) | 84.2% (83.7–85.0) | 80.8% (80.4–81.6) | 53.7% (51.1–55.5) | 61.0% (60.6–61.3) | 82.1% (81.2–83.4) | 89.4% (89.0–90.0) | 0.8% (0.5–1.0) |
| mixed 0.87% | 0.1820 (0.1819–0.1821) | 84.0% (83.9–84.1) | 80.7% (80.5–80.9) | 53.4% (52.6–54.7) | 60.8% (60.0–61.4) | 82.2% (81.6–82.6) | 89.1% (88.9–89.2) | 75.0% (73.7–76.1) |
| first 0.87% | 0.1815 (0.1813–0.1817) | 84.0% (83.9–84.2) | 80.4% (80.0–80.7) | 53.4% (52.7–54.4) | 61.0% (60.5–61.4) | 81.6% (81.0–82.2) | 89.3% (89.0–89.5) | 1.5% (1.5–1.5) |
| mixed 5.0% | 0.1839 (0.1838–0.1841) | 83.6% (83.4–83.9) | 80.5% (80.4–80.6) | 55.0% (54.0–55.7) | 61.0% (59.7–61.8) | 81.2% (80.6–81.5) | 88.7% (88.6–89.0) | 98.9% (98.0–99.5) |
| first 5.0% | 0.1850 (0.1842–0.1859) | 83.4% (83.2–83.6) | 80.3% (79.9–80.7) | 50.3% (49.1–51.8) | 60.1% (59.8–60.4) | 80.5% (80.2–80.7) | 89.1% (88.9–89.3) | 0.3% (0.0–0.5) |

## Bench

Cases passed by the final model (`python -m training.bench <run>`), per seed. *Natural*: every skill but `symbolic_*`; *near*: calendar, clock, count, program, sequence.

| arm | natural | near | symbolic |
|---|---|---|---|
| none | 144 / 144 / 145 of 287 (mean 144.3) | 16 / 9 / 15 of 41 (mean 13.3) | 0 / 1 / 1 of 40 (mean 0.7) |
| mixed 0.87% | 139 / 131 / 129 of 287 (mean 133.0) | 14 / 13 / 10 of 41 (mean 12.3) | 11 / 9 / 10 of 40 (mean 10.0) |
| first 0.87% | 142 / 140 / 149 of 287 (mean 143.7) | 15 / 10 / 16 of 41 (mean 13.7) | 0 / 1 / 1 of 40 (mean 0.7) |
| mixed 5.0% | 134 / 138 / 134 of 287 (mean 135.3) | 9 / 14 / 10 of 41 (mean 11.0) | 13 / 9 / 0 of 40 (mean 7.3) |
| first 5.0% | 139 / 121 / 122 of 287 (mean 127.3) | 14 / 12 / 11 of 41 (mean 12.3) | 2 / 0 / 1 of 40 (mean 1.0) |
