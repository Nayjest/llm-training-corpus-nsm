# Value follow-up on 0.23.0

**No candidate met the joint criterion across all sizes.** The [protocol](value_trials.md) defines the variants and decision rule. The tables use 27 completed runs and [matched controls](results.md#final-quality).

## Across S, M and L

Each size and seed pair has equal weight. A joint win means higher exact chat accuracy and more passes out of 881 than Packed on the same pair. The selection rule uses means at each size.

| Decoder | Runs | Exact chat | Core /495 | All /881 | Wins on both vs Packed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 9 | 75.87% | 222.2 | 352.6 | 3 |
| Packed | 9 | 75.70% | 221.4 | 352.0 | – |
| Value | 9 | 75.30% | 223.3 | 359.8 | 3 |
| Decay | 9 | 75.37% | 226.6 | 357.9 | 2 |
| Gated | 9 | 76.36% | 229.4 | 361.8 | 3 |
| Depth | 9 | 75.08% | 228.1 | 361.3 | 2 |

![Paired differences in exact chat accuracy and passed checks](value_changes.png)

## Final quality and paired throughput

Chat is exact held-out accuracy averaged over four languages. Core and All count passed checks. Rates compare text targets per second within each host over steps 21–100 only. ALL means the unweighted mean over completed size and seed pairs.

| Size · variant | Runs | Chat | Core /495 | All /881 | Rate vs Qwen3 | Rate vs Packed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Decay | 3 | 72.29% | 216.7 | 345.0 | +32.3% | -1.9% |
| M · Decay | 3 | 75.32% | 227.3 | 354.7 | +28.9% | -1.8% |
| L · Decay | 3 | 78.51% | 235.7 | 374.0 | +27.7% | -1.9% |
| ALL · Decay | 9 | 75.37% | 226.6 | 357.9 | +29.6% | -1.8% |
| S · Gated | 3 | 73.99% | 215.7 | 340.0 | +25.3% | -6.0% |
| M · Gated | 3 | 75.85% | 227.7 | 358.7 | +24.0% | -5.7% |
| L · Gated | 3 | 79.23% | 245.0 | 386.7 | +20.3% | -5.4% |
| ALL · Gated | 9 | 76.36% | 229.4 | 361.8 | +23.2% | -5.7% |
| S · Depth | 3 | 72.39% | 209.0 | 345.3 | +15.7% | -14.6% |
| M · Depth | 3 | 74.59% | 231.7 | 366.0 | +13.1% | -14.7% |
| L · Depth | 3 | 78.25% | 243.7 | 372.7 | +9.7% | -15.5% |
| ALL · Depth | 9 | 75.08% | 228.1 | 361.3 | +12.8% | -15.0% |

## Differences from Packed and unmodified Value

Chat changes are in percentage points. Wins count paired runs with a strictly higher score than Packed.

| Size · variant | Chat vs Packed | Core vs Packed | All vs Packed | Chat vs Value | Core vs Value | All vs Value | Chat wins | All wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Decay | -0.48 | +5.00 | -1.00 | -0.03 | +7.67 | +4.33 | 1 | 1 |
| M · Decay | -0.94 | +5.33 | +1.33 | +0.68 | +4.67 | -2.33 | 0 | 2 |
| L · Decay | +0.45 | +5.00 | +17.33 | -0.43 | -2.67 | -7.67 | 2 | 3 |
| ALL · Decay | -0.32 | +5.11 | +5.89 | +0.07 | +3.22 | -1.89 | 3 | 6 |
| S · Gated | +1.22 | +4.00 | -6.00 | +1.67 | +6.67 | -0.67 | 2 | 1 |
| M · Gated | -0.40 | +5.67 | +5.33 | +1.21 | +5.00 | +1.67 | 0 | 2 |
| L · Gated | +1.16 | +14.33 | +30.00 | +0.29 | +6.67 | +5.00 | 3 | 3 |
| ALL · Gated | +0.66 | +8.00 | +9.78 | +1.06 | +6.11 | +2.00 | 5 | 6 |
| S · Depth | -0.38 | -2.67 | -0.67 | +0.07 | +0.00 | +4.67 | 1 | 1 |
| M · Depth | -1.67 | +9.67 | +12.67 | -0.05 | +9.00 | +9.00 | 0 | 2 |
| L · Depth | +0.18 | +13.00 | +16.00 | -0.70 | +5.33 | -9.00 | 2 | 3 |
| ALL · Depth | -0.62 | +6.67 | +9.33 | -0.23 | +4.78 | +1.56 | 3 | 6 |

## Learning before and after the chat phase

Mean exact chat accuracy. The last column is the mean effective interpolation coefficient in later layers at the end of training. Chat training and the last text epoch have separate measurements.

| Size · variant | Epoch 1 | Epoch 5 | Epoch 9 | Epoch 10 before chat | After chat | Chat gain, pp | Mean mix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Decay | 44.95% | 64.13% | 70.04% | 72.26% | 72.29% | +0.03 | 0.780 |
| M · Decay | 49.36% | 67.67% | 72.31% | 75.43% | 75.32% | -0.12 | 0.726 |
| L · Decay | 53.95% | 69.50% | 75.30% | 78.54% | 78.51% | -0.03 | 0.724 |
| S · Gated | 45.58% | 65.30% | 71.33% | 73.78% | 73.99% | +0.21 | 0.635 |
| M · Gated | 51.00% | 68.18% | 72.86% | 75.60% | 75.85% | +0.25 | 0.682 |
| L · Gated | 55.40% | 70.83% | 77.05% | 79.31% | 79.23% | -0.07 | 0.722 |
| S · Depth | 45.43% | 64.17% | 70.33% | 72.62% | 72.39% | -0.23 | 0.856 |
| M · Depth | 49.48% | 67.26% | 72.64% | 74.92% | 74.59% | -0.33 | 0.747 |
| L · Depth | 54.25% | 70.11% | 75.82% | 78.12% | 78.25% | +0.13 | 0.748 |

### Exact chat differences from Packed by epoch

Entries are percentage points. Epoch 10 includes the chat phase for both models.

| Size · variant | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Decay | +5.60 | +3.27 | +2.83 | +3.11 | +2.85 | +2.24 | +1.74 | +1.10 | +0.77 | -0.48 |
| M · Decay | +4.91 | +3.49 | +2.63 | +1.60 | +1.07 | +0.66 | -0.32 | -0.13 | -0.85 | -0.94 |
| L · Decay | +6.27 | +4.38 | +2.33 | +1.43 | +1.24 | +0.92 | +0.25 | +0.21 | -0.34 | +0.45 |
| S · Gated | +6.23 | +4.56 | +3.54 | +4.27 | +4.02 | +3.41 | +3.41 | +2.75 | +2.06 | +1.22 |
| M · Gated | +6.55 | +5.13 | +3.24 | +2.69 | +1.58 | +1.65 | +1.21 | +0.39 | -0.31 | -0.40 |
| L · Gated | +7.72 | +4.94 | +3.82 | +2.89 | +2.57 | +2.11 | +1.89 | +1.70 | +1.41 | +1.16 |
| S · Depth | +6.08 | +2.98 | +3.12 | +2.84 | +2.88 | +2.55 | +2.16 | +1.47 | +1.06 | -0.38 |
| M · Depth | +5.03 | +3.67 | +2.81 | +1.77 | +0.66 | +0.89 | +0.64 | +0.11 | -0.52 | -1.67 |
| L · Depth | +6.57 | +4.83 | +3.74 | +2.56 | +1.85 | +0.90 | +0.86 | +0.39 | +0.18 | +0.18 |

## Did the multiplier reduce the first-layer contribution?

The effective coefficient multiplies the learned scalar by the scheduled multiplier. Scalars are unconstrained. Each cell averages over later layers and seeds. A coefficient describes interpolation between value vectors before attention. It does not measure the fraction of information coming from a layer.

| Size | Epoch | Original Value | Learned in Decay | Multiplier | Effective mix | Change vs Value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 5 | 0.822 | 0.820 | 1.000 | 0.820 | -0.3% |
| S | 7 | 0.827 | 1.067 | 0.751 | 0.802 | -3.1% |
| S | 9 | 0.830 | 1.557 | 0.500 | 0.779 | -6.2% |
| S | 10 | 0.829 | 1.560 | 0.500 | 0.780 | -5.9% |
| M | 5 | 0.781 | 0.782 | 1.000 | 0.782 | +0.2% |
| M | 7 | 0.775 | 1.002 | 0.751 | 0.752 | -2.9% |
| M | 9 | 0.769 | 1.454 | 0.500 | 0.727 | -5.5% |
| M | 10 | 0.766 | 1.452 | 0.500 | 0.726 | -5.2% |
| L | 5 | 0.778 | 0.777 | 1.000 | 0.777 | -0.1% |
| L | 7 | 0.773 | 0.998 | 0.751 | 0.750 | -3.0% |
| L | 9 | 0.769 | 1.448 | 0.500 | 0.724 | -5.9% |
| L | 10 | 0.766 | 1.447 | 0.500 | 0.724 | -5.6% |

## Changes in passed checks from Packed

Each column shows the mean difference on the indicated subset. The subsets overlap.

| Size · variant | Reasoning /125 | Count /30 | Belief /28 | Logic /12 | Seen /80 | New /240 | Grounding /66 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Decay | -3.7 | +0.0 | +0.7 | -2.7 | -1.0 | -3.7 | -1.3 |
| M · Decay | +1.0 | +0.0 | +1.7 | -2.7 | +1.0 | -4.0 | -1.0 |
| L · Decay | -0.3 | +6.7 | -3.0 | -1.7 | +0.7 | +6.7 | +5.0 |
| S · Gated | -5.3 | -0.7 | -0.7 | -2.7 | -2.7 | -7.7 | +0.3 |
| M · Gated | -1.0 | +2.7 | +0.3 | -3.0 | +2.3 | -2.7 | +0.0 |
| L · Gated | +3.0 | +5.7 | -3.3 | -2.7 | +3.7 | +8.7 | +3.3 |
| S · Depth | -6.0 | -3.0 | +0.3 | -2.0 | +2.3 | +2.0 | -2.3 |
| M · Depth | -1.7 | +1.7 | +1.3 | -3.0 | +2.0 | +2.7 | -1.7 |
| L · Depth | +8.7 | +4.7 | -4.3 | -3.3 | -0.7 | +0.0 | +3.7 |

### All check families

Each check belongs to exactly one row. The numbers are mean passes gained or lost relative to Packed, rounded independently. The chat family here uses first-line checks, while the held-out chat metric above requires exact whole answers.

| Check family | S Decay | S Gated | S Depth | M Decay | M Gated | M Depth | L Decay | L Gated | L Depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| para_new /240 | -3.7 | -7.7 | +2.0 | -4.0 | -2.7 | +2.7 | +6.7 | +8.7 | +0.0 |
| chat /120 | +8.0 | +6.7 | +5.7 | +2.7 | +2.0 | +4.0 | +3.0 | +6.0 | +5.0 |
| para_seen /80 | -1.0 | -2.7 | +2.3 | +1.0 | +2.3 | +2.0 | +0.7 | +3.7 | -0.7 |
| grounding /66 | -1.3 | +0.3 | -2.3 | -1.0 | +0.0 | -1.7 | +5.0 | +3.3 | +3.7 |
| plan /44 | +0.7 | +0.3 | -1.0 | +0.7 | +0.7 | +0.7 | +1.7 | +3.3 | +7.0 |
| translate /40 | +2.3 | +1.7 | +1.0 | +3.0 | +0.7 | +2.7 | +0.3 | +1.3 | +0.7 |
| count /30 | +0.0 | -0.7 | -3.0 | +0.0 | +2.7 | +1.7 | +6.7 | +5.7 | +4.7 |
| belief /28 | +0.7 | -0.7 | +0.3 | +1.7 | +0.3 | +1.3 | -3.0 | -3.3 | -4.3 |
| why /20 | +0.7 | -0.3 | -1.0 | +0.3 | +0.0 | +0.0 | +0.0 | -0.3 | +0.0 |
| time /19 | -0.7 | -1.0 | -0.7 | +0.3 | -1.0 | -0.7 | +1.0 | +2.3 | +2.7 |
| relation /19 | -0.7 | -2.0 | -2.0 | -0.3 | -1.3 | -0.3 | -1.0 | +0.3 | -0.3 |
| rules /16 | +1.0 | +0.7 | +0.0 | +1.0 | +2.3 | +1.0 | +0.7 | +2.0 | +0.7 |
| names /12 | -1.7 | -2.0 | -1.0 | -1.3 | -1.7 | -1.0 | -1.7 | -0.7 | -1.7 |
| logic /12 | -2.7 | -2.7 | -2.0 | -2.7 | -3.0 | -3.0 | -1.7 | -2.7 | -3.3 |
| kinds /12 | -1.0 | -0.3 | -1.0 | +1.0 | +1.7 | +1.0 | -1.7 | -1.0 | -2.0 |
| measure /12 | -2.3 | -2.3 | -0.3 | +0.0 | +0.7 | -2.0 | -1.7 | -1.7 | +0.0 |
| people /12 | +0.0 | -0.3 | +0.0 | +0.3 | +0.7 | +1.0 | +1.3 | +1.3 | +0.0 |
| symbolic_sequences /12 | +1.3 | +1.0 | +0.3 | +0.0 | -0.3 | +0.3 | +0.0 | +0.3 | +0.0 |
| symbolic_calc /12 | +1.3 | +3.3 | +2.7 | +1.7 | +2.3 | +1.3 | +3.0 | +1.0 | +3.0 |
| symbolic_numbers /12 | -2.3 | +0.0 | +0.0 | +0.0 | -0.3 | -0.3 | -0.3 | +0.3 | +1.0 |
| holiday /10 | +0.0 | -0.3 | +0.3 | +0.3 | +0.0 | +0.3 | -0.3 | +0.3 | +0.7 |
| words /9 | +1.7 | +1.3 | +2.0 | -1.7 | +0.3 | +0.7 | -1.0 | +0.3 | +0.0 |
| space /8 | -0.7 | -0.3 | -0.7 | +0.7 | +0.3 | +1.0 | +0.0 | -0.3 | -0.3 |
| tell /8 | -1.0 | -1.0 | -1.7 | -0.3 | -0.3 | +0.0 | +0.0 | +0.0 | +0.0 |
| figure /4 | -0.3 | +0.0 | +0.7 | +0.0 | +0.0 | +0.7 | +0.3 | +0.7 | +1.0 |
| science /4 | +0.3 | +1.0 | +0.3 | +0.0 | +0.3 | -0.3 | -0.3 | -0.3 | +0.7 |
| clock /4 | +0.0 | +0.7 | -0.3 | +0.0 | -0.3 | +0.3 | +0.0 | +0.0 | -0.3 |
| calendar /4 | +0.0 | +0.0 | +0.3 | +0.0 | +0.0 | +0.3 | +0.0 | -0.3 | -0.3 |
| symbolic_brackets /4 | +1.0 | +1.0 | -1.3 | -1.3 | -0.7 | -0.7 | +0.0 | +0.3 | -1.0 |
| predict /3 | -0.7 | +0.3 | -0.3 | -0.7 | -0.3 | -0.3 | -0.3 | -0.7 | -0.3 |
| sequence /2 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| talk /2 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| program /1 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |

### Answering yes when the reference says no

Exploratory breakdown after seeing the logic results. There are four negative checks on the same logic story in different languages and another 41 checks where the only accepted answer is the negative word in the question language. Passed uses the regular grader. Answered yes counts failed replies equal to the corresponding affirmative word after ignoring case, spaces around the reply and trailing periods. Counts pool repeated questions across runs. They are descriptive and cannot establish a general reasoning deficit.

| Decoder | Runs | Logic passed | Logic answered yes | Other passed | Other answered yes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 9 | 26 / 36 | 8 / 36 | 186 / 369 | 178 / 369 |
| Packed | 9 | 25 / 36 | 11 / 36 | 173 / 369 | 191 / 369 |
| Value | 9 | 11 / 36 | 25 / 36 | 118 / 369 | 250 / 369 |
| Decay | 9 | 8 / 36 | 25 / 36 | 113 / 369 | 254 / 369 |
| Gated | 9 | 11 / 36 | 24 / 36 | 151 / 369 | 213 / 369 |
| Depth | 9 | 10 / 36 | 25 / 36 | 127 / 369 | 234 / 369 |

## Per-seed scores

Differences compare against Packed on the same size and seed. Gained and lost count individual checks that changed outcome out of 881.

| Size · variant | Seed | Parameters | Chat | Core /495 | All /881 | Δ chat, pp | Δ core | Δ all | Gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Decay | 0 | 8,917,511 | 71.98% | 212 | 358 | -1.17 | +4 | +25 | 111 / 86 |
| S · Decay | 1 | 8,917,511 | 72.49% | 211 | 331 | -1.36 | -10 | -20 | 85 / 105 |
| S · Decay | 2 | 8,917,511 | 72.40% | 227 | 346 | +1.10 | +21 | -8 | 97 / 105 |
| M · Decay | 0 | 17,307,911 | 75.79% | 229 | 353 | -0.54 | +2 | -14 | 85 / 99 |
| M · Decay | 1 | 17,307,911 | 74.89% | 240 | 364 | -0.78 | +27 | +10 | 101 / 91 |
| M · Decay | 2 | 17,307,911 | 75.27% | 213 | 347 | -1.50 | -13 | +8 | 105 / 97 |
| L · Decay | 0 | 36,317,449 | 79.48% | 241 | 376 | +1.52 | +5 | +12 | 94 / 82 |
| L · Decay | 1 | 36,317,449 | 78.87% | 242 | 391 | +0.29 | +9 | +28 | 111 / 83 |
| L · Decay | 2 | 36,317,449 | 77.19% | 224 | 355 | -0.47 | +1 | +12 | 111 / 99 |
| S · Gated | 0 | 8,914,183 | 72.35% | 220 | 347 | -0.81 | +12 | +14 | 106 / 92 |
| S · Gated | 1 | 8,914,183 | 74.84% | 211 | 338 | +0.98 | -10 | -13 | 86 / 99 |
| S · Gated | 2 | 8,914,183 | 74.79% | 216 | 335 | +3.49 | +10 | -19 | 91 / 110 |
| M · Gated | 0 | 17,299,847 | 76.29% | 228 | 353 | -0.04 | +1 | -14 | 85 / 99 |
| M · Gated | 1 | 17,299,847 | 75.62% | 228 | 368 | -0.06 | +15 | +14 | 110 / 96 |
| M · Gated | 2 | 17,299,847 | 75.65% | 227 | 355 | -1.11 | +1 | +16 | 100 / 84 |
| L · Gated | 0 | 36,310,793 | 78.32% | 259 | 396 | +0.36 | +23 | +32 | 121 / 89 |
| L · Gated | 1 | 36,310,793 | 79.59% | 249 | 388 | +1.01 | +16 | +25 | 112 / 87 |
| L · Gated | 2 | 36,310,793 | 79.78% | 227 | 376 | +2.12 | +4 | +33 | 114 / 81 |
| S · Depth | 0 | 8,917,767 | 71.82% | 211 | 338 | -1.34 | +3 | +5 | 104 / 99 |
| S · Depth | 1 | 8,917,767 | 72.58% | 208 | 345 | -1.28 | -13 | -6 | 95 / 101 |
| S · Depth | 2 | 8,917,767 | 72.78% | 208 | 353 | +1.48 | +2 | -1 | 94 / 95 |
| M · Depth | 0 | 17,308,295 | 74.61% | 219 | 348 | -1.72 | -8 | -19 | 93 / 112 |
| M · Depth | 1 | 17,308,295 | 74.50% | 227 | 371 | -1.18 | +14 | +17 | 106 / 89 |
| M · Depth | 2 | 17,308,295 | 74.66% | 249 | 379 | -2.11 | +23 | +40 | 111 / 71 |
| L · Depth | 0 | 36,318,473 | 78.57% | 242 | 371 | +0.60 | +6 | +7 | 104 / 97 |
| L · Depth | 1 | 36,318,473 | 79.25% | 260 | 398 | +0.67 | +27 | +35 | 115 / 80 |
| L · Depth | 2 | 36,318,473 | 76.92% | 229 | 349 | -0.73 | +6 | +6 | 97 / 91 |
