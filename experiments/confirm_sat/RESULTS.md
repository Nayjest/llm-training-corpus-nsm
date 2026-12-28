# Ten text epochs plus chat on 0.26.0

All 27 runs passed the input and target checks. Each of the nine matched triples shares
all ten packed text streams, the chat tokens and assistant masks, including L refinement.
The benchmark was re-scored from the saved greedy answers against the frozen cases.

## Final quality

Each size averages seeds 0–2. All averages give the sizes equal weight.
Valid and probe are six-language mean exact answer percentages in the chat template.
Answer BPC is validation bits per answer character (lower is better).
The last two columns count passed checks and turns ended with the end token.

| Size | Arm | Parameters | Valid before chat % | Final valid % | Final probe % | Answer BPC | Passed / 977 | Ended / 977 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S | base | 8,914,183 | 82.69% | 83.13 | 81.69 | 0.10126 | 380.00 | 976.3 |
| S | rate | 8,914,183 | 83.05% | 83.44 | 82.25 | 0.10050 | 369.67 | 976.0 |
| S | sat | 8,915,200 | 83.42% | 83.72 | 82.83 | 0.10185 | 359.00 | 976.7 |
| M | base | 17,299,847 | 86.67% | 87.06 | 86.06 | 0.08647 | 385.00 | 975.7 |
| M | rate | 17,299,847 | 86.74% | 87.12 | 86.24 | 0.08596 | 393.00 | 976.3 |
| M | sat | 17,306,752 | 87.54% | 87.92 | 87.69 | 0.08639 | 380.33 | 977.0 |
| L | base | 36,310,793 | 89.34% | 89.91 | 88.59 | 0.07518 | 415.67 | 975.7 |
| L | rate | 36,310,793 | 89.30% | 89.55 | 88.06 | 0.07472 | 415.00 | 977.0 |
| L | sat | 36,310,784 | 89.81% | 90.07 | 89.76 | 0.07472 | 386.33 | 977.0 |
| ALL | base | – | 86.23% | 86.70 | 85.44 | 0.08764 | 393.56 | 975.9 |
| ALL | rate | – | 86.36% | 86.70 | 85.52 | 0.08706 | 392.56 | 976.4 |
| ALL | sat | – | 86.92% | 87.23 | 86.76 | 0.08765 | 375.22 | 976.9 |

## Paired differences

Positive numbers favor the first arm. W/T/L counts size × seed pairs.
The difference between sat and rate isolates the mixing rule and its parameter compensation.
The rate change includes the proportional change to chat LR.

| Contrast | Δ valid (pp) | W/T/L | Δ probe (pp) | W/T/L | Δ passed checks | W/T/L |
|---|---:|---|---:|---|---:|---|
| rate − base | +0.00 | 5/0/4 | +0.07 | 6/0/3 | -1.00 | 3/0/6 |
| sat − base | +0.54 | 7/0/2 | +1.32 | 9/0/0 | -18.33 | 4/0/5 |
| sat − rate | +0.53 | 8/0/1 | +1.24 | 8/0/1 | -17.33 | 2/0/7 |

## Validation over time

Mean exact answer percentage before chat, three seeds per size.

| Size | Arm | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Epoch 7 | Epoch 8 | Epoch 9 | Epoch 10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S | base | 55.34 | 64.80 | 69.10 | 71.87 | 73.20 | 74.17 | 74.71 | 75.30 | 79.37 | 82.69 |
| S | rate | 55.65 | 65.20 | 69.55 | 71.95 | 73.20 | 74.33 | 74.56 | 75.01 | 79.54 | 83.05 |
| S | sat | 56.32 | 65.62 | 69.82 | 71.76 | 73.66 | 74.41 | 74.76 | 75.53 | 79.76 | 83.42 |
| M | base | 60.70 | 70.69 | 73.95 | 75.74 | 77.48 | 78.35 | 78.65 | 79.24 | 83.40 | 86.67 |
| M | rate | 61.37 | 70.94 | 74.37 | 76.10 | 77.11 | 77.77 | 78.27 | 78.91 | 82.82 | 86.74 |
| M | sat | 61.71 | 71.10 | 74.86 | 76.67 | 77.58 | 78.49 | 79.09 | 79.78 | 83.80 | 87.54 |
| L | base | 65.98 | 74.22 | 77.46 | 78.67 | 80.07 | 80.73 | 81.66 | 81.80 | 86.17 | 89.34 |
| L | rate | 66.20 | 74.68 | 77.21 | 78.59 | 79.91 | 80.43 | 81.31 | 81.88 | 86.04 | 89.30 |
| L | sat | 66.84 | 75.15 | 78.11 | 79.53 | 80.61 | 81.46 | 81.56 | 82.47 | 86.32 | 89.81 |

## Time to the same validation accuracy

Each row counts the seeds reaching the threshold before chat. Medians use only those hits.
The clock sums setup and text update windows through the first qualifying epoch, including
compilation. It excludes per-epoch packing and evaluation, which were timed only in total.
Host speeds vary. All three arms used the same compiler policy.

| Size | Arm | Target | Hits / 3 | Median updates | Median setup + updates (min) |
|---|---|---:|---:|---:|---:|
| S | base | 75% | 3 | 21,320 | 16.9 |
| S | rate | 75% | 3 | 21,320 | 19.5 |
| S | sat | 75% | 3 | 21,316 | 17.9 |
| S | base | 80% | 3 | 26,646 | 20.4 |
| S | rate | 80% | 3 | 26,646 | 23.5 |
| S | sat | 80% | 3 | 26,643 | 21.7 |
| S | base | 90% | 0 | – | – |
| S | rate | 90% | 0 | – | – |
| S | sat | 90% | 0 | – | – |
| M | base | 75% | 3 | 10,660 | 14.2 |
| M | rate | 75% | 3 | 10,660 | 16.5 |
| M | sat | 75% | 3 | 10,653 | 15.1 |
| M | base | 80% | 3 | 23,981 | 28.0 |
| M | rate | 80% | 3 | 23,981 | 32.1 |
| M | sat | 80% | 3 | 23,981 | 29.3 |
| M | base | 90% | 0 | – | – |
| M | rate | 90% | 0 | – | – |
| M | sat | 90% | 0 | – | – |
| L | base | 75% | 3 | 7,994 | 20.5 |
| L | rate | 75% | 3 | 7,994 | 18.3 |
| L | sat | 75% | 3 | 5,329 | 15.4 |
| L | base | 80% | 3 | 13,324 | 31.2 |
| L | rate | 80% | 3 | 15,986 | 32.5 |
| L | sat | 80% | 3 | 13,322 | 31.0 |
| L | base | 90% | 0 | – | – |
| L | rate | 90% | 0 | – | – |
| L | sat | 90% | 0 | – | – |

## Individual runs and compute

Thresholds show the first end-of-epoch text update reaching the stated validation accuracy.
A dash means it was never reached. Best is the highest pre-chat validation percentage.
Total updates include chat and refinement. Wall time includes setup, training and evaluation,
excluding provisioning. Hosts differ, so use the paired speed screen in #488 for compiler effects.

| Run | 60% | 70% | 75% | 90% | Best % | Total updates | Final valid % | Probe % | Passed / 977 | Wall min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [s0-base](results/s0-base/metrics.json) | 5329 | 10660 | 21320 | – | 82.63 | 27982 | 83.14 | 81.72 | 391 | 24.4 |
| [s0-rate](results/s0-rate/metrics.json) | 5329 | 10660 | 21320 | – | 82.99 | 27982 | 83.47 | 82.39 | 368 | 29.3 |
| [s0-sat](results/s0-sat/metrics.json) | 5329 | 7995 | 18652 | – | 83.22 | 27982 | 83.48 | 82.97 | 345 | 30.6 |
| [s1-base](results/s1-base/metrics.json) | 5327 | 10653 | 21316 | – | 82.78 | 27978 | 83.20 | 81.55 | 375 | 23.6 |
| [s1-rate](results/s1-rate/metrics.json) | 5327 | 10653 | 21316 | – | 82.99 | 27978 | 83.37 | 82.24 | 371 | 26.3 |
| [s1-sat](results/s1-sat/metrics.json) | 5327 | 7992 | 21316 | – | 83.20 | 27978 | 83.49 | 81.83 | 352 | 27.3 |
| [s2-base](results/s2-base/metrics.json) | 5330 | 10660 | 23981 | – | 82.67 | 27975 | 83.04 | 81.79 | 374 | 36.6 |
| [s2-rate](results/s2-rate/metrics.json) | 5330 | 10660 | 23981 | – | 83.17 | 27975 | 83.48 | 82.12 | 370 | 38.3 |
| [s2-sat](results/s2-sat/metrics.json) | 5330 | 10660 | 21316 | – | 83.85 | 27975 | 84.20 | 83.69 | 380 | 25.6 |
| [m0-base](results/m0-base/metrics.json) | 2664 | 5329 | 10660 | – | 85.90 | 27982 | 86.22 | 84.93 | 372 | 36.7 |
| [m0-rate](results/m0-rate/metrics.json) | 2664 | 5329 | 10660 | – | 85.97 | 27982 | 86.14 | 84.71 | 371 | 40.9 |
| [m0-sat](results/m0-sat/metrics.json) | 2664 | 5329 | 10660 | – | 87.52 | 27982 | 87.98 | 87.72 | 376 | 42.4 |
| [m1-base](results/m1-base/metrics.json) | 2663 | 5327 | 10653 | – | 87.08 | 27978 | 87.57 | 86.99 | 373 | 35.2 |
| [m1-rate](results/m1-rate/metrics.json) | 2663 | 5327 | 10653 | – | 87.05 | 27978 | 87.58 | 86.79 | 397 | 37.8 |
| [m1-sat](results/m1-sat/metrics.json) | 2663 | 5327 | 10653 | – | 87.25 | 27978 | 87.60 | 87.40 | 377 | 42.5 |
| [m2-base](results/m2-base/metrics.json) | 2667 | 5330 | 10660 | – | 87.04 | 27975 | 87.41 | 86.25 | 410 | 51.2 |
| [m2-rate](results/m2-rate/metrics.json) | 2667 | 5330 | 10660 | – | 87.19 | 27975 | 87.63 | 87.21 | 411 | 54.0 |
| [m2-sat](results/m2-sat/metrics.json) | 2667 | 5330 | 7994 | – | 87.83 | 27975 | 88.17 | 87.95 | 388 | 37.8 |
| [l0-base](results/l0-base/metrics.json) | 2664 | 5329 | 7995 | – | 88.37 | 28078 | 89.34 | 88.84 | 418 | 56.3 |
| [l0-rate](results/l0-rate/metrics.json) | 2664 | 5329 | 7995 | – | 88.25 | 28078 | 88.71 | 86.90 | 402 | 59.0 |
| [l0-sat](results/l0-sat/metrics.json) | 2664 | 5329 | 5329 | – | 89.80 | 28078 | 90.09 | 89.80 | 376 | 66.0 |
| [l1-base](results/l1-base/metrics.json) | 2663 | 5327 | 7992 | – | 89.89 | 28074 | 90.29 | 88.36 | 429 | 97.5 |
| [l1-rate](results/l1-rate/metrics.json) | 2663 | 5327 | 7992 | – | 89.78 | 28074 | 89.91 | 88.62 | 421 | 59.0 |
| [l1-sat](results/l1-sat/metrics.json) | 2663 | 5327 | 5327 | – | 89.98 | 28074 | 90.12 | 89.65 | 375 | 62.0 |
| [l2-base](results/l2-base/metrics.json) | 2667 | 5330 | 7994 | – | 89.74 | 28071 | 90.09 | 88.55 | 400 | 66.9 |
| [l2-rate](results/l2-rate/metrics.json) | 2667 | 5330 | 7994 | – | 89.86 | 28071 | 90.03 | 88.65 | 422 | 62.7 |
| [l2-sat](results/l2-sat/metrics.json) | 2667 | 5330 | 7994 | – | 89.64 | 28071 | 90.00 | 89.82 | 408 | 74.9 |

## Benchmark by skill

Mean checks passed per run across S/M/L and all seeds.
Small categories are descriptive. No minimum per-skill mastery is inferred.

| Skill | Checks | base | rate | sat | rate − base | sat − base | sat − rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| belief | 28 | 5.00 | 5.00 | 5.89 | +0.00 | +0.89 | +0.89 |
| calendar | 4 | 0.33 | 0.44 | 0.33 | +0.11 | +0.00 | -0.11 |
| chat | 120 | 66.67 | 70.11 | 66.44 | +3.44 | -0.22 | -3.67 |
| clock | 4 | 0.56 | 0.56 | 0.22 | +0.00 | -0.33 | -0.33 |
| count | 30 | 14.78 | 14.11 | 13.78 | -0.67 | -1.00 | -0.33 |
| figure | 4 | 0.89 | 1.11 | 1.33 | +0.22 | +0.44 | +0.22 |
| grounding | 66 | 25.22 | 23.11 | 20.22 | -2.11 | -5.00 | -2.89 |
| holiday | 10 | 7.00 | 7.33 | 6.67 | +0.33 | -0.33 | -0.67 |
| kinds | 12 | 7.56 | 6.44 | 6.33 | -1.11 | -1.22 | -0.11 |
| logic | 12 | 3.67 | 4.22 | 4.22 | +0.56 | +0.56 | +0.00 |
| measure | 12 | 6.00 | 5.33 | 6.89 | -0.67 | +0.89 | +1.56 |
| names | 12 | 6.11 | 7.00 | 6.67 | +0.89 | +0.56 | -0.33 |
| para_new | 240 | 83.00 | 83.44 | 78.22 | +0.44 | -4.78 | -5.22 |
| para_seen | 80 | 36.78 | 33.78 | 33.89 | -3.00 | -2.89 | +0.11 |
| people | 12 | 2.67 | 2.78 | 1.89 | +0.11 | -0.78 | -0.89 |
| plan | 44 | 14.67 | 14.67 | 13.56 | +0.00 | -1.11 | -1.11 |
| predict | 3 | 1.22 | 1.22 | 1.11 | +0.00 | -0.11 | -0.11 |
| program | 1 | 0.00 | 0.00 | 0.11 | +0.00 | +0.11 | +0.11 |
| relation | 19 | 3.11 | 2.33 | 3.22 | -0.78 | +0.11 | +0.89 |
| rules | 16 | 14.56 | 14.11 | 13.33 | -0.44 | -1.22 | -0.78 |
| science | 4 | 2.67 | 2.78 | 2.33 | +0.11 | -0.33 | -0.44 |
| sequence | 2 | 0.00 | 0.00 | 0.00 | +0.00 | +0.00 | +0.00 |
| space | 8 | 5.67 | 5.44 | 5.56 | -0.22 | -0.11 | +0.11 |
| symbolic_brackets | 4 | 3.78 | 3.67 | 3.78 | -0.11 | +0.00 | +0.11 |
| symbolic_calc | 12 | 6.22 | 6.56 | 6.78 | +0.33 | +0.56 | +0.22 |
| symbolic_numbers | 12 | 1.33 | 1.44 | 2.11 | +0.11 | +0.78 | +0.67 |
| symbolic_sequences | 12 | 3.22 | 2.78 | 1.67 | -0.44 | -1.56 | -1.11 |
| talk | 2 | 1.67 | 2.00 | 2.00 | +0.33 | +0.33 | +0.00 |
| tell | 8 | 7.11 | 7.00 | 7.11 | -0.11 | +0.00 | +0.11 |
| thread | 96 | 25.89 | 26.56 | 24.89 | +0.67 | -1.00 | -1.67 |
| time | 19 | 8.56 | 8.89 | 7.89 | +0.33 | -0.67 | -1.00 |
| translate | 40 | 9.11 | 9.78 | 9.56 | +0.67 | +0.44 | -0.22 |
| why | 20 | 15.56 | 15.44 | 14.22 | -0.11 | -1.33 | -1.22 |
| words | 9 | 3.00 | 3.11 | 3.00 | +0.11 | +0.00 | -0.11 |

## Benchmark by language

Mean checks passed per run across S/M/L and all seeds.
Small categories are descriptive. No minimum per-skill mastery is inferred.

| Language | Checks | base | rate | sat | rate − base | sat − base | sat − rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| de | 16 | 4.22 | 4.22 | 3.56 | +0.00 | -0.67 | -0.67 |
| en | 258 | 109.89 | 109.00 | 105.00 | -0.89 | -4.89 | -4.00 |
| es | 225 | 89.33 | 89.33 | 84.00 | +0.00 | -5.33 | -5.33 |
| fr | 16 | 3.67 | 4.67 | 5.00 | +1.00 | +1.33 | +0.33 |
| pl | 229 | 87.22 | 86.56 | 83.78 | -0.67 | -3.44 | -2.78 |
| uk | 233 | 99.22 | 98.78 | 93.89 | -0.44 | -5.33 | -4.89 |
