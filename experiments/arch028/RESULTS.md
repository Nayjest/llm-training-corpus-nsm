# Value + Gated architecture screen on 0.28.0

All 36 runs use one text epoch at LR 0.001 followed by a 5% chat phase.
Within a seed, text batches, chat IDs and loss masks match across variants and sizes.
Each group of four ran on one GPU. All answers were re-scored locally.

## Post-chat results

| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins–ties–losses | Valid exact | Probe exact | Warm targets/s vs base | Wall time vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Value + Gated | 278.67 | 289.00 | 322.00 | 296.56 | reference | 67.13% | 69.58% | reference | reference |
| Per head | 274.00 | 295.33 | 310.33 | 293.22 | 3–1–5 | 67.60% | 69.72% | +0.9% | -0.5% |
| Per token and head | 274.00 | 285.00 | 312.00 | 290.33 | 4–0–5 | 67.86% | 70.05% | -1.1% | +2.6% |
| Dynamic QKV convolution | 292.67 | 290.00 | 314.00 | 298.89 | 4–1–4 | 68.76% | 70.91% | -9.6% | +17.9% |

Each size averages seeds 0–2. Overall means give the nine groups equal weight.
Wins compare benchmark counts with the scalar model for the same size and seed.
Timing changes average the nine paired percentage differences.
Higher throughput is better. Lower wall time is better.
Valid and probe are exact answer accuracy averaged over six languages.

## Sensitivity to the seed

Mean change in checks passed against the scalar model. Each seed column averages
S, M and L. The last two columns give the range across the three ways to leave
out one seed. These bounds describe sensitivity to seed selection.

| Decoder | Seed 0 | Seed 1 | Seed 2 | All seeds | Two-seed minimum | Two-seed maximum |
|---|---:|---:|---:|---:|---:|---:|
| Per head | -5.00 | -13.67 | +8.67 | -3.33 | -9.33 | +1.83 |
| Per token and head | -11.67 | -10.67 | +3.67 | -6.22 | -11.17 | -3.50 |
| Dynamic QKV convolution | -6.00 | +5.00 | +8.00 | +2.33 | -0.50 | +6.50 |

## Performance by size

| Size | Decoder | Parameters | Warm targets/s | Warm vs base | Wall seconds | Wall vs base | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| S | Value + Gated | 8,914,183 | 354,624 | +0.0% | 175.5 | +0.0% | 3.57 |
| S | Per head | 8,914,204 | 360,716 | +1.9% | 173.7 | -1.3% | 3.57 |
| S | Per token and head | 8,915,200 | 351,273 | -0.9% | 179.6 | +2.4% | 3.61 |
| S | Dynamic QKV convolution | 8,914,183 | 323,765 | -8.5% | 207.0 | +18.0% | 4.26 |
| M | Value + Gated | 17,299,847 | 219,007 | +0.0% | 230.6 | +0.0% | 4.50 |
| M | Per head | 17,299,882 | 220,502 | +0.7% | 230.1 | -0.2% | 4.50 |
| M | Per token and head | 17,306,752 | 217,903 | -0.5% | 233.9 | +1.4% | 4.55 |
| M | Dynamic QKV convolution | 17,299,847 | 198,956 | -9.2% | 268.2 | +16.3% | 5.52 |
| L | Value + Gated | 36,310,793 | 135,122 | +0.0% | 371.1 | +0.0% | 6.56 |
| L | Per head | 36,310,856 | 135,062 | -0.0% | 370.8 | -0.1% | 6.56 |
| L | Per token and head | 36,310,784 | 132,584 | -1.9% | 386.4 | +4.0% | 6.65 |
| L | Dynamic QKV convolution | 36,310,793 | 120,111 | -11.1% | 443.0 | +19.3% | 8.27 |

Warm throughput excludes the first 100 text updates of each run and counts
non-padding targets. Wall time includes compilation, packing, validation, chat
and generation. It excludes shared setup. Compilation caches can persist between
arms. Peak memory is the maximum allocated by PyTorch during text training.

## All paired comparisons

| Size | Seed | Order | Decoder | Passed / 977 | Change | Valid before chat | Valid after chat | Probe after chat | Warm targets/s | Warm vs base | Wall seconds |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 0 | 1 | Value + Gated | 286 | +0 | 60.77% | 62.09% | 64.95% | 354,997 | +0.0% | 171.4 |
| S | 0 | 2 | Per head | 278 | -8 | 61.16% | 62.28% | 64.97% | 352,486 | -0.7% | 160.9 |
| S | 0 | 3 | Per token and head | 288 | +2 | 61.34% | 62.41% | 64.80% | 349,015 | -1.7% | 167.0 |
| S | 0 | 4 | Dynamic QKV convolution | 286 | +0 | 63.25% | 64.67% | 68.08% | 316,649 | -10.8% | 210.3 |
| S | 1 | 1 | Per head | 268 | -26 | 60.97% | 62.28% | 64.86% | 343,535 | +6.4% | 199.6 |
| S | 1 | 2 | Per token and head | 261 | -33 | 60.65% | 62.27% | 65.02% | 325,172 | +0.7% | 192.2 |
| S | 1 | 3 | Dynamic QKV convolution | 290 | -4 | 63.47% | 64.84% | 66.70% | 307,494 | -4.7% | 219.2 |
| S | 1 | 4 | Value + Gated | 294 | +0 | 60.23% | 61.66% | 64.60% | 322,813 | +0.0% | 189.1 |
| S | 2 | 1 | Per token and head | 273 | +17 | 60.53% | 61.57% | 64.48% | 379,632 | -1.7% | 179.6 |
| S | 2 | 2 | Dynamic QKV convolution | 302 | +46 | 61.79% | 63.39% | 64.78% | 347,151 | -10.1% | 191.6 |
| S | 2 | 3 | Value + Gated | 256 | +0 | 59.87% | 61.37% | 65.03% | 386,062 | +0.0% | 166.0 |
| S | 2 | 4 | Per head | 276 | +20 | 60.64% | 62.20% | 65.07% | 386,128 | +0.0% | 160.5 |
| M | 0 | 1 | Per head | 296 | +6 | 66.92% | 68.05% | 69.93% | 217,323 | +2.5% | 235.2 |
| M | 0 | 2 | Per token and head | 282 | -8 | 66.84% | 68.05% | 70.26% | 211,707 | -0.2% | 234.2 |
| M | 0 | 3 | Dynamic QKV convolution | 297 | +7 | 68.45% | 69.26% | 72.04% | 193,203 | -8.9% | 268.6 |
| M | 0 | 4 | Value + Gated | 290 | +0 | 66.65% | 67.88% | 70.00% | 212,094 | +0.0% | 231.1 |
| M | 1 | 1 | Per token and head | 281 | -6 | 67.32% | 68.14% | 70.17% | 222,924 | -0.5% | 241.5 |
| M | 1 | 2 | Dynamic QKV convolution | 277 | -10 | 68.01% | 69.28% | 71.14% | 203,331 | -9.3% | 269.3 |
| M | 1 | 3 | Value + Gated | 287 | +0 | 66.27% | 67.10% | 69.64% | 224,098 | +0.0% | 232.4 |
| M | 1 | 4 | Per head | 287 | +0 | 66.98% | 67.95% | 70.00% | 223,450 | -0.3% | 231.2 |
| M | 2 | 1 | Dynamic QKV convolution | 296 | +6 | 67.99% | 68.85% | 70.67% | 200,333 | -9.3% | 266.8 |
| M | 2 | 2 | Value + Gated | 290 | +0 | 66.13% | 67.45% | 69.67% | 220,829 | +0.0% | 228.2 |
| M | 2 | 3 | Per head | 303 | +13 | 66.53% | 67.84% | 70.07% | 220,733 | -0.0% | 223.7 |
| M | 2 | 4 | Per token and head | 292 | +2 | 66.89% | 68.49% | 71.44% | 219,079 | -0.8% | 226.1 |
| L | 0 | 1 | Per token and head | 294 | -29 | 72.23% | 73.18% | 74.74% | 140,714 | -1.6% | 346.9 |
| L | 0 | 2 | Dynamic QKV convolution | 298 | -25 | 72.03% | 73.02% | 75.15% | 126,395 | -11.7% | 396.0 |
| L | 0 | 3 | Value + Gated | 323 | +0 | 71.20% | 72.26% | 73.94% | 143,064 | +0.0% | 338.2 |
| L | 0 | 4 | Per head | 310 | -13 | 71.57% | 72.79% | 74.50% | 142,473 | -0.4% | 335.4 |
| L | 1 | 1 | Dynamic QKV convolution | 326 | +29 | 72.18% | 72.93% | 74.87% | 118,017 | -11.6% | 461.1 |
| L | 1 | 2 | Value + Gated | 297 | +0 | 70.90% | 71.81% | 73.35% | 133,500 | +0.0% | 381.2 |
| L | 1 | 3 | Per head | 282 | -15 | 71.28% | 72.11% | 73.73% | 133,379 | -0.1% | 383.1 |
| L | 1 | 4 | Per token and head | 304 | +7 | 72.17% | 73.39% | 74.66% | 131,934 | -1.2% | 388.6 |
| L | 2 | 1 | Value + Gated | 346 | +0 | 71.77% | 72.60% | 75.05% | 128,802 | +0.0% | 393.9 |
| L | 2 | 2 | Per head | 339 | -7 | 71.79% | 72.85% | 74.38% | 129,333 | +0.4% | 393.9 |
| L | 2 | 3 | Per token and head | 338 | -8 | 71.97% | 73.21% | 74.85% | 125,105 | -2.9% | 423.8 |
| L | 2 | 4 | Dynamic QKV convolution | 318 | -28 | 72.05% | 72.55% | 74.77% | 115,919 | -10.0% | 472.0 |

## Skill breakdown

Mean checks passed per run across S, M and L.

| Skill | Checks | Value + Gated | Per head | Per token and head | Dynamic QKV convolution |
|---|---:|---:|---:|---:|---:|
| belief | 28 | 7.22 | 6.56 | 7.56 | 6.56 |
| calendar | 4 | 0.44 | 0.11 | 0.11 | 0.00 |
| chat | 120 | 25.00 | 23.11 | 22.78 | 24.44 |
| clock | 4 | 0.22 | 0.67 | 1.00 | 1.00 |
| count | 30 | 8.44 | 8.67 | 8.33 | 7.44 |
| figure | 4 | 1.33 | 1.44 | 1.22 | 1.22 |
| grounding | 66 | 18.33 | 20.67 | 19.22 | 19.22 |
| holiday | 10 | 7.11 | 6.33 | 6.33 | 6.33 |
| kinds | 12 | 3.44 | 3.89 | 3.56 | 3.78 |
| logic | 12 | 3.78 | 4.00 | 4.11 | 4.11 |
| measure | 12 | 4.11 | 4.67 | 4.11 | 3.89 |
| names | 12 | 5.33 | 6.11 | 6.33 | 6.78 |
| para_new | 240 | 80.56 | 76.44 | 77.56 | 80.33 |
| para_seen | 80 | 32.00 | 32.56 | 29.00 | 32.67 |
| people | 12 | 1.11 | 1.22 | 1.11 | 0.44 |
| plan | 44 | 12.89 | 11.00 | 11.44 | 12.11 |
| predict | 3 | 0.78 | 0.67 | 0.89 | 1.00 |
| program | 1 | 0.00 | 0.00 | 0.00 | 0.00 |
| relation | 19 | 1.89 | 1.67 | 1.44 | 2.44 |
| rules | 16 | 11.56 | 11.78 | 11.67 | 12.78 |
| science | 4 | 1.67 | 1.67 | 2.33 | 2.22 |
| sequence | 2 | 0.11 | 0.00 | 0.00 | 0.00 |
| space | 8 | 4.56 | 4.22 | 4.33 | 4.44 |
| symbolic_brackets | 4 | 3.89 | 3.11 | 3.33 | 3.78 |
| symbolic_calc | 12 | 0.11 | 0.00 | 0.00 | 0.00 |
| symbolic_numbers | 12 | 0.67 | 0.78 | 0.56 | 1.22 |
| symbolic_sequences | 12 | 2.33 | 2.22 | 2.33 | 3.56 |
| talk | 2 | 1.89 | 1.67 | 1.78 | 1.56 |
| tell | 8 | 4.33 | 5.00 | 4.78 | 4.89 |
| thread | 96 | 23.44 | 26.00 | 24.56 | 23.00 |
| time | 19 | 7.11 | 6.67 | 7.00 | 6.89 |
| translate | 40 | 3.89 | 4.11 | 4.22 | 3.78 |
| why | 20 | 13.78 | 13.89 | 14.33 | 15.11 |
| words | 9 | 3.22 | 2.33 | 3.00 | 1.89 |

## Language breakdown

Mean checks passed per run across S, M and L.

| Language | Checks | Value + Gated | Per head | Per token and head | Dynamic QKV convolution |
|---|---:|---:|---:|---:|---:|
| de | 16 | 3.11 | 3.44 | 4.00 | 4.22 |
| en | 258 | 82.67 | 82.78 | 82.11 | 85.44 |
| es | 225 | 72.44 | 71.22 | 70.89 | 69.00 |
| fr | 16 | 3.67 | 5.11 | 3.89 | 3.78 |
| pl | 229 | 66.44 | 60.78 | 59.78 | 63.33 |
| uk | 233 | 68.22 | 69.89 | 69.67 | 73.11 |

## Input audit

| Seed | Text steps | Text targets | Chat steps | Chat targets | Instruction records | Packed SHA-256 |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 2673 | 38,045,738 | 134 | 471,983 | 382 | 415c75a5e7dd9588f6135565e47ba9bd4775bde48afa27d9ade01d52747a69b2 |
| 1 | 2673 | 38,038,792 | 134 | 473,850 | 379 | 123891296f5969ca7d04ac3b54025f295149b1571cd8dfbdc6cea5377e5e53f0 |
| 2 | 2673 | 38,062,482 | 134 | 464,457 | 383 | d579203c71c73e2063c7aa4f7103ec2698f72f6da9276f77e5d3b32b837e5ef8 |

Vast.ai charged USD 1.019 for the [nine rentals](results/cost.json).
Source revision 7a125e71d81b6297140e2f9de958bbcadfb82474.
