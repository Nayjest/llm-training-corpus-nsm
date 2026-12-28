# Decoder comparison on 0.23.0

Three sizes, three seeds and ten text epochs followed by the chat phase. Each arm saw 222,928,178, 222,797,854, 222,727,869 loss targets for seeds 0, 1 and 2, respectively. The [protocol](README.md) defines the controls and selection criteria. Every table below is generated from the [audited results](results/summary.json).

## One decision across sizes

Keep **Packed Qwen3** for new training at every size. It reduces training time. No architectural change improved both final chat accuracy and the benchmark consistently across S, M and L. [Value](#when-value-helps) led on both measures at L.

Each of the nine size and seed pairs has equal weight. Speed and update time compare matched runs to the native implementation. Parallel has paired timing only on a short prefix.

| Decoder | Exact chat | Core /495 | All /881 | Δ targets/s | Δ update time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 75.87% | 222.2 | 352.6 | – | – |
| Packed | 75.70% | 221.4 | 352.0 | +32.9% | -24.6% |
| Value | 75.30% | 223.3 | 359.8 | +30.3% | -23.2% |
| Parallel | 73.52% | 216.2 | 342.2 | – | – |

![Chat accuracy and final benchmark differences by seed](curves.png)

## Final quality

Probe is exact chat answer accuracy averaged over four languages. Core and All count passed greedy checks. Corpus is the same held-out split in record format. Ended counts turns that emitted the expected stop token. All columns are means over seeds.

| Size · decoder | Parameters | Probe | Core /495 | All /881 | Corpus | Ended /881 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Qwen3 | 8,918,272 | 72.96% | 213.0 | 345.7 | 55.74% | 880.3 |
| S · Packed | 8,918,272 | 72.77% | 211.7 | 346.0 | 53.80% | 880.7 |
| S · Value | 8,917,511 | 72.33% | 209.0 | 340.7 | 52.05% | 879.7 |
| S · Parallel | 8,916,224 | 70.88% | 202.0 | 320.3 | 51.22% | 881.0 |
| M · Qwen3 | 17,309,056 | 76.39% | 223.3 | 346.3 | 60.23% | 881.0 |
| M · Packed | 17,309,056 | 76.26% | 222.0 | 353.3 | 61.55% | 879.7 |
| M · Value | 17,307,911 | 74.64% | 222.7 | 357.0 | 58.30% | 879.7 |
| M · Parallel | 17,305,984 | 73.27% | 219.0 | 349.3 | 58.00% | 881.0 |
| L · Qwen3 | 36,318,976 | 78.27% | 230.3 | 365.7 | 66.29% | 880.7 |
| L · Packed | 36,318,976 | 78.07% | 230.7 | 356.7 | 66.61% | 880.3 |
| L · Value | 36,317,449 | 78.94% | 238.3 | 381.7 | 65.37% | 879.7 |
| L · Parallel | 36,313,856 | 76.42% | 227.7 | 357.0 | 62.84% | 881.0 |

## Paired differences

Probe changes are percentage points. Gained and lost count core checks that changed outcome on the same seed. Wins count positive differences in probe, core and all checks out of three. The 881 checks overlap in prompts and facts. Small differences with mixed signs across seeds need replication.

| Comparison | Δ probe, pp | Δ core | Δ all | Core gained / lost | Wins, probe / core / all |
| --- | ---: | ---: | ---: | ---: | ---: |
| S · Packed vs Qwen3 | -0.18 | -1.3 | +0.3 | 51.3 / 52.7 | 1 / 1 / 1 |
| S · Value vs Qwen3 | -0.63 | -4.0 | -5.0 | 52.7 / 56.7 | 1 / 1 / 1 |
| S · Value vs Packed | -0.45 | -2.7 | -5.3 | 55.3 / 58.0 | 1 / 2 / 1 |
| S · Parallel vs Qwen3 | -2.08 | -11.0 | -25.3 | 51.3 / 62.3 | 0 / 1 / 0 |
| S · Parallel vs Packed | -1.89 | -9.7 | -25.7 | 49.3 / 59.0 | 0 / 0 / 0 |
| M · Packed vs Qwen3 | -0.13 | -1.3 | +7.0 | 48.7 / 50.0 | 1 / 1 / 2 |
| M · Value vs Qwen3 | -1.75 | -0.7 | +10.7 | 55.3 / 56.0 | 0 / 2 / 2 |
| M · Value vs Packed | -1.62 | +0.7 | +3.7 | 51.3 / 50.7 | 0 / 2 / 2 |
| M · Parallel vs Qwen3 | -3.12 | -4.3 | +3.0 | 49.3 / 53.7 | 0 / 2 / 1 |
| M · Parallel vs Packed | -2.99 | -3.0 | -4.0 | 52.3 / 55.3 | 0 / 1 / 2 |
| L · Packed vs Qwen3 | -0.20 | +0.3 | -9.0 | 51.0 / 50.7 | 1 / 2 / 1 |
| L · Value vs Qwen3 | +0.68 | +8.0 | +16.0 | 60.0 / 52.0 | 3 / 2 / 3 |
| L · Value vs Packed | +0.88 | +7.7 | +25.0 | 59.0 / 51.3 | 3 / 2 / 3 |
| L · Parallel vs Qwen3 | -1.85 | -2.7 | -8.7 | 48.7 / 51.3 | 0 / 2 / 1 |
| L · Parallel vs Packed | -1.65 | -3.0 | +0.3 | 50.0 / 53.0 | 0 / 0 / 2 |

## Training speed

Text targets per second exclude padding and the first 20 steps. Minutes include all text updates and the separate chat phase, which also includes chat data preparation. The last column compares their summed times against the native control. Percentages average within-host ratios. Evaluation and checkpoint transfers are excluded.

| Size · decoder | Targets/s | Δ rate | Text min | Chat min | Δ time |
| --- | ---: | ---: | ---: | ---: | ---: |
| S · Qwen3 | 171,696 | +0.0% | 22.58 | 1.11 | +0.0% |
| S · Packed | 234,208 | +37.2% | 16.35 | 0.84 | -26.9% |
| S · Value | 229,558 | +34.5% | 16.69 | 0.81 | -25.6% |
| M · Qwen3 | 110,588 | +0.0% | 35.44 | 1.75 | +0.0% |
| M · Packed | 145,009 | +31.2% | 26.99 | 1.44 | -23.5% |
| M · Value | 142,281 | +28.6% | 27.55 | 1.40 | -22.2% |
| L · Qwen3 | 73,832 | +0.0% | 49.98 | 2.45 | +0.0% |
| L · Packed | 96,367 | +30.4% | 38.37 | 1.89 | -23.3% |
| L · Value | 94,440 | +27.8% | 39.14 | 1.91 | -21.8% |

Parallel ran separately. Only the 80 measured updates in its local 100-step comparison are paired with native. Its contrast to Packed uses the first 360-step screen, excluding 10 warm-up updates. Neither column is a full training time comparison.

| Size · decoder | Qwen3 targets/s | Parallel targets/s | Δ rate | vs Packed in screen |
| --- | ---: | ---: | ---: | ---: |
| S · Parallel | 190,267 | 264,941 | +39.2% | +4.9% |
| M · Parallel | 127,405 | 177,126 | +38.9% | +6.3% |
| L · Parallel | 73,972 | 99,690 | +34.7% | +4.0% |

### Smaller shapes

Only short timings were collected at these sizes. No final benchmark or quality comparison.

| Size | Parameters | Qwen3 targets/s | Packed targets/s | Δ rate |
| --- | ---: | ---: | ---: | ---: |
| 4XS | 738,112 | 375,986 | 583,309 | +55.1% |
| 3XS | 1,266,784 | 538,472 | 765,414 | +42.1% |
| 2XS | 2,328,960 | 420,221 | 571,374 | +36.0% |
| XS | 4,451,520 | 312,454 | 414,694 | +32.7% |

## Learning speed

First observed epoch with at least 60% exact held-out chat answers. This descriptive threshold was chosen after the first results. A dash means no crossing or no paired timing. Minutes average only seeds that crossed. Checkpoints are one epoch apart.

| Size · decoder | Epoch by seed 0 / 1 / 2 | Mean update min |
| --- | ---: | ---: |
| S · Qwen3 | 5 / 4 / 5 | 10.28 |
| S · Packed | 5 / 4 / 5 | 7.47 |
| S · Value | 3 / 4 / 4 | 6.19 |
| S · Parallel | 7 / 6 / 6 | – |
| M · Qwen3 | 3 / 3 / 3 | 10.62 |
| M · Packed | 3 / 3 / 3 | 8.09 |
| M · Value | 2 / 3 / 2 | 6.26 |
| M · Parallel | 4 / 4 / 4 | – |
| L · Qwen3 | 3 / 2 / 2 | 11.55 |
| L · Packed | 3 / 2 / 3 | 10.09 |
| L · Value | 2 / 2 / 2 | 7.82 |
| L · Parallel | 3 / 3 / 3 | – |

## When Value helps

Exact chat accuracy and mean learned interpolation coefficient across later layers and seeds. The coefficient starts at 0.5. Epoch 10 combines the last text epoch and the chat phase, so their individual effects cannot be separated.

| Size | Epoch | Qwen3 | Packed | Value | Value vs Packed, pp | Mean coefficient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 1 | 39.31% | 39.35% | 44.75% | +5.40 | 0.781 |
| S | 5 | 62.10% | 61.29% | 64.03% | +2.74 | 0.822 |
| S | 9 | 69.45% | 69.27% | 69.95% | +0.69 | 0.830 |
| S | 10 | 72.96% | 72.77% | 72.33% | -0.45 | 0.829 |
| M | 1 | 44.12% | 44.45% | 49.87% | +5.42 | 0.796 |
| M | 5 | 66.82% | 66.60% | 67.15% | +0.55 | 0.781 |
| M | 9 | 73.48% | 73.16% | 72.44% | -0.73 | 0.769 |
| M | 10 | 76.39% | 76.26% | 74.64% | -1.62 | 0.766 |
| L | 1 | 48.44% | 47.68% | 53.92% | +6.24 | 0.790 |
| L | 5 | 68.09% | 68.26% | 69.86% | +1.60 | 0.778 |
| L | 9 | 76.02% | 75.64% | 75.89% | +0.26 | 0.769 |
| L | 10 | 78.27% | 78.07% | 78.94% | +0.88 | 0.766 |

## Skills and generalization

Reasoning groups why, plan, predict, relation, measure, space and time. Seen and New use different wordings of the same facts. Entries are mean passed checks.

| Size · decoder | Reasoning /125 | Count /30 | Belief /28 | Logic /12 | Seen /80 | New /240 | Grounding /66 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Qwen3 | 52.7 | 11.3 | 6.7 | 5.7 | 32.3 | 79.3 | 21.0 |
| S · Packed | 56.0 | 13.3 | 5.0 | 6.0 | 34.7 | 79.0 | 20.7 |
| S · Value | 52.7 | 12.7 | 5.3 | 3.3 | 33.0 | 81.3 | 17.3 |
| S · Parallel | 53.7 | 9.7 | 5.3 | 4.0 | 30.7 | 70.3 | 17.3 |
| M · Qwen3 | 55.7 | 12.3 | 5.7 | 6.3 | 30.7 | 74.7 | 17.7 |
| M · Packed | 54.0 | 13.7 | 4.3 | 6.7 | 33.7 | 76.7 | 21.0 |
| M · Value | 53.7 | 13.3 | 4.0 | 3.7 | 35.3 | 80.0 | 19.0 |
| M · Parallel | 54.3 | 12.0 | 6.0 | 4.7 | 34.0 | 78.3 | 18.0 |
| L · Qwen3 | 54.0 | 13.3 | 5.7 | 6.3 | 32.7 | 79.0 | 23.7 |
| L · Packed | 53.3 | 12.3 | 8.0 | 7.0 | 34.3 | 75.0 | 16.7 |
| L · Value | 55.0 | 16.7 | 5.7 | 4.7 | 36.3 | 87.0 | 20.0 |
| L · Parallel | 58.3 | 13.0 | 4.7 | 5.7 | 34.7 | 75.7 | 19.0 |

### Language breakdown

Core checks per language, with Ukrainian held-out exact chat accuracy in the last column.

| Size · decoder | EN /146 | ES /116 | PL /116 | UK /117 | UK probe |
| --- | ---: | ---: | ---: | ---: | ---: |
| S · Qwen3 | 64.3 | 49.0 | 46.7 | 53.0 | 70.96% |
| S · Packed | 65.7 | 45.3 | 50.3 | 50.3 | 70.80% |
| S · Value | 66.0 | 45.3 | 46.0 | 51.7 | 69.46% |
| S · Parallel | 58.0 | 49.3 | 44.7 | 50.0 | 68.66% |
| M · Qwen3 | 70.3 | 50.3 | 50.0 | 52.7 | 74.38% |
| M · Packed | 69.0 | 49.7 | 49.3 | 54.0 | 74.17% |
| M · Value | 64.0 | 51.3 | 52.0 | 55.3 | 72.48% |
| M · Parallel | 66.7 | 50.0 | 48.7 | 53.7 | 70.51% |
| L · Qwen3 | 70.7 | 50.3 | 53.7 | 55.7 | 76.74% |
| L · Packed | 71.7 | 50.0 | 54.0 | 55.0 | 75.74% |
| L · Value | 73.3 | 53.0 | 53.0 | 59.0 | 77.69% |
| L · Parallel | 70.7 | 50.0 | 52.7 | 54.3 | 73.86% |

## Seed sensitivity

Each seed shows exact chat accuracy, passed core checks out of 495 and total passes out of 881.

| Size · decoder | Seed 0 | Seed 1 | Seed 2 |
| --- | ---: | ---: | ---: |
| S · Qwen3 | 73.40% · 213 · 344 | 73.46% · 229 · 356 | 72.01% · 197 · 337 |
| S · Packed | 73.16% · 208 · 333 | 73.85% · 221 · 351 | 71.30% · 206 · 354 |
| S · Value | 71.69% · 210 · 337 | 72.39% · 204 · 334 | 72.90% · 213 · 351 |
| S · Parallel | 70.62% · 205 · 328 | 71.79% · 197 · 317 | 70.22% · 204 · 316 |
| M · Qwen3 | 76.78% · 240 · 360 | 75.56% · 217 · 327 | 76.83% · 213 · 352 |
| M · Packed | 76.32% · 227 · 367 | 75.68% · 213 · 354 | 76.76% · 226 · 339 |
| M · Value | 74.51% · 207 · 334 | 74.74% · 226 · 371 | 74.67% · 235 · 366 |
| M · Parallel | 74.06% · 210 · 346 | 74.30% · 227 · 357 | 71.44% · 220 · 345 |
| L · Qwen3 | 78.72% · 229 · 359 | 78.59% · 227 · 369 | 77.49% · 235 · 369 |
| L · Packed | 77.96% · 236 · 364 | 78.58% · 233 · 363 | 77.66% · 223 · 343 |
| L · Value | 79.52% · 226 · 376 | 79.31% · 240 · 382 | 78.00% · 249 · 387 |
| L · Parallel | 76.07% · 233 · 367 | 76.58% · 228 · 358 | 76.60% · 222 · 346 |

The screen used seed 0. Here are the mean differences on seeds 1 and 2 only.

| Comparison | Δ probe, pp | Δ core | Δ all |
| --- | ---: | ---: | ---: |
| S · Packed vs Qwen3 | -0.16 | +0.50 | +6.00 |
| S · Value vs Qwen3 | -0.09 | -4.50 | -4.00 |
| S · Parallel vs Qwen3 | -1.73 | -12.50 | -30.00 |
| M · Packed vs Qwen3 | +0.03 | +4.50 | +7.00 |
| M · Value vs Qwen3 | -1.49 | +15.50 | +29.00 |
| M · Parallel vs Qwen3 | -3.32 | +8.50 | +11.50 |
| L · Packed vs Qwen3 | +0.08 | -3.00 | -16.00 |
| L · Value vs Qwen3 | +0.61 | +13.50 | +15.50 |
| L · Parallel vs Qwen3 | -1.45 | -6.00 | -17.00 |

## Candidate selection

Each cell gives validation exact answers, answer bits per character (lower is better) and training rate change against native on the same host. Both screens used seed 0 for 360 updates. These are early learning comparisons.

| Arm | S | M | L |
| --- | ---: | ---: | ---: |
| q | 9.44% · 1.4580 · +0.0% | 9.96% · 1.3022 · +0.0% | 10.73% · 1.0942 · +0.0% |
| packed | 9.23% · 1.4594 · +35.4% | 9.99% · 1.3041 · +40.2% | 10.87% · 1.1065 · +30.8% |
| value1 | 11.54% · 1.1684 · +32.6% | 17.42% · 0.8873 · +37.4% | 20.34% · 0.7503 · +28.5% |
| reference | 9.38% · 1.4540 · +36.6% | 10.30% · 1.3007 · +41.7% | 10.67% · 1.1051 · +32.1% |
| taper | 9.49% · 1.4214 · +36.4% | 10.10% · 1.2447 · +42.1% | 11.23% · 1.1064 · +31.9% |
| factor | 9.55% · 1.3673 · +32.0% | 10.44% · 1.1401 · +37.1% | 11.53% · 1.0033 · +31.5% |
| parallel | 9.30% · 1.3760 · +42.1% | 10.75% · 1.1549 · +49.1% | 11.57% · 1.0432 · +36.0% |
| attnres | 9.82% · 1.3923 · +18.0% | 10.96% · 1.2050 · +20.0% | 12.94% · 0.9995 · +13.4% |
| recursive | 8.08% · 1.5773 · -15.3% | 9.54% · 1.3749 · -13.3% | 10.32% · 1.2351 · -23.2% |
| gated | 9.74% · 1.4046 · +30.3% | 11.00% · 1.1977 · +35.2% | 11.85% · 1.0451 · +26.5% |
| shift | 9.56% · 1.4837 · +32.0% | 10.46% · 1.2781 · +37.1% | 11.30% · 1.1530 · +28.0% |
| value0 | 9.27% · 1.4611 · +32.6% | 10.08% · 1.2992 · +37.4% | 10.78% · 1.1054 · +28.6% |

### Combination screen

| Arm | S | M | L |
| --- | ---: | ---: | ---: |
| q | 9.47% · 1.4645 · +0.0% | 10.03% · 1.2992 · +0.0% | 10.68% · 1.1016 · +0.0% |
| packed | 9.45% · 1.4557 · +34.2% | 10.28% · 1.2970 · +33.4% | 10.56% · 1.1009 · +32.6% |
| value1 | 11.39% · 1.1719 · +31.8% | 16.74% · 0.8917 · +30.7% | 19.90% · 0.7561 · +29.9% |
| reference | 9.72% · 1.4627 · +35.7% | 10.11% · 1.3017 · +34.7% | 10.75% · 1.1019 · +33.4% |
| parallel | 9.38% · 1.3730 · +41.3% | 10.71% · 1.1602 · +37.3% | 11.65% · 1.0458 · +37.2% |
| factor | 9.12% · 1.3708 · +31.1% | 9.66% · 1.1385 · +29.0% | 11.67% · 1.0056 · +32.8% |
| hybrid | 10.47% · 1.1905 · +37.4% | 14.26% · 0.9285 · +34.0% | 14.64% · 0.8413 · +33.8% |
| factor_value | 13.73% · 1.0155 · +27.6% | 16.71% · 0.8522 · +25.0% | 21.08% · 0.7416 · +29.2% |
| fixed | 10.50% · 1.2240 · +33.6% | 16.15% · 0.9306 · +32.5% | 19.34% · 0.7818 · +31.5% |
| disabled | 9.45% · 1.4600 · +33.2% | 10.01% · 1.3045 · +32.0% | 11.16% · 1.1035 · +31.2% |

## Combinations after ten epochs

Exploratory results on seed 1 only. Final quality differences are against Qwen3 with seed 1. Rates are paired within the same GPU across steps 21–100 only.

| Arm | Exact chat | Core /495 | All /881 | Δ chat, pp | Δ core | Δ all | Rate vs Qwen3 | Rate vs Packed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S · hybrid | 70.48% | 201 | 328 | -2.98 | -28 | -28 | +38.0% | +1.9% |
| S · factor_value | 73.16% | 211 | 330 | -0.30 | -18 | -26 | +28.3% | -5.3% |
| M · hybrid | 73.07% | 224 | 366 | -2.49 | +7 | +39 | +37.2% | +3.9% |
| M · factor_value | 74.58% | 220 | 354 | -0.98 | +3 | +27 | +25.0% | -5.4% |
| L · hybrid | 73.90% | 233 | 360 | -4.69 | +6 | -9 | +31.7% | +1.1% |
| L · factor_value | 78.84% | 248 | 375 | +0.24 | +21 | +6 | +26.9% | -2.5% |
