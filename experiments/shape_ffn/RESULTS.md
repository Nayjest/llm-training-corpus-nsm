# Depth, width and FFN screen on 0.31.1

All 45 runs use one text epoch at LR 0.001 followed by a 5% chat phase.
Within a seed, text batches, chat IDs and loss masks match across variants and sizes.
Each group of five ran on one GPU. All answers were re-scored locally.

## Post-chat results

| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins–ties–losses | Valid exact | Probe exact | Warm targets/s vs base | Wall time vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vg1 | 283.33 | 277.33 | 310.33 | 290.33 | reference | 67.27% | 69.54% | reference | reference |
| Deeper | 259.00 | 286.67 | 300.33 | 282.00 | 4–0–5 | 67.23% | 69.66% | -14.4% | +20.6% |
| Wider | 280.00 | 304.33 | 296.00 | 293.44 | 5–0–4 | 67.02% | 69.36% | +3.7% | -5.0% |
| GEGLU | 274.67 | 285.00 | 324.33 | 294.67 | 7–0–2 | 67.22% | 69.48% | -0.4% | +1.5% |
| Squared ReLU | 282.00 | 294.00 | 301.67 | 292.56 | 6–0–3 | 65.89% | 68.54% | +1.7% | +0.4% |

Each size averages seeds 0–2. Overall means give the nine groups equal weight.
Wins compare benchmark counts with vg1 for the same size and seed.
Timing changes average the nine paired percentage differences.
Higher throughput is better. Lower wall time is better.
Valid and probe are exact answer accuracy averaged over six languages.

## Sensitivity to the seed

Mean change in checks passed against vg1. Each seed column averages
S, M and L. The last two columns give the range across the three ways to leave
out one seed. These bounds describe sensitivity to seed selection.

| Decoder | Seed 0 | Seed 1 | Seed 2 | All seeds | Two-seed minimum | Two-seed maximum |
|---|---:|---:|---:|---:|---:|---:|
| Deeper | -10.67 | -4.33 | -10.00 | -8.33 | -10.33 | -7.17 |
| Wider | +0.00 | -10.00 | +19.33 | +3.11 | -5.00 | +9.67 |
| GEGLU | +3.33 | +3.00 | +6.67 | +4.33 | +3.17 | +5.00 |
| Squared ReLU | +2.33 | -8.33 | +12.67 | +2.22 | -3.00 | +7.50 |

## Paired differences by size

Changes in correct checks relative to vg1. Report the mean change across each
size's three seeds and across all nine runs. Ukrainian overlaps the wording split.
Both wins count cases with higher warm throughput and more checks passed.

| Size | Arm | Mean | Median | Outside new wording | Ukrainian | Warm speed | Both wins / runs |
|---|---|---:|---:|---:|---:|---:|---:|
| S | Deeper | -24.33 | -19 | -12.33 | -11.67 | -20.8% | 0/3 |
| S | Wider | -3.33 | +3 | +0.00 | -9.67 | +7.4% | 2/3 |
| S | GEGLU | -8.67 | -3 | -3.00 | -14.33 | -0.2% | 1/3 |
| S | Squared ReLU | -1.33 | +8 | +2.00 | -6.67 | +0.8% | 2/3 |
| M | Deeper | +9.33 | +9 | +10.00 | +3.67 | -14.6% | 0/3 |
| M | Wider | +27.00 | +23 | +22.00 | +5.33 | +4.2% | 3/3 |
| M | GEGLU | +7.67 | +6 | +8.00 | +4.33 | -0.7% | 0/3 |
| M | Squared ReLU | +16.67 | +5 | +19.33 | +4.67 | +1.6% | 3/3 |
| L | Deeper | -10.00 | -22 | +6.00 | -5.00 | -7.8% | 0/3 |
| L | Wider | -14.33 | -11 | +1.33 | -11.00 | -0.6% | 0/3 |
| L | GEGLU | +14.00 | +9 | +17.67 | +0.67 | -0.4% | 0/3 |
| L | Squared ReLU | -8.67 | -5 | +4.33 | -6.00 | +2.7% | 1/3 |
| All | Deeper | -8.33 | -12 | +1.22 | -4.33 | -14.4% | 0/9 |
| All | Wider | +3.11 | +3 | +7.78 | -5.11 | +3.7% | 5/9 |
| All | GEGLU | +4.33 | +4 | +7.56 | -3.11 | -0.4% | 1/9 |
| All | Squared ReLU | +2.22 | +4 | +8.56 | -2.67 | +1.7% | 6/9 |

## Repeating the control

These vg1 runs have identical packed text, chat IDs and loss masks to the
[earlier screen](https://github.com/Nayjest/llm-training-corpus-nsm/blob/f946d50703ed23eb1b981cdfd5d8ed30eb25ac8a/experiments/trio/RESULTS.md).
The runs can differ in hardware and numerical execution. Only the fresh control
on the same GPU is used for the paired comparisons above.

| Size | Seed | Earlier vg1 / 977 | Current vg1 / 977 | Difference |
|---|---:|---:|---:|---:|
| S | 0 | 253 | 268 | +15 |
| S | 1 | 293 | 306 | +13 |
| S | 2 | 273 | 276 | +3 |
| M | 0 | 291 | 277 | -14 |
| M | 1 | 286 | 281 | -5 |
| M | 2 | 294 | 274 | -20 |
| L | 0 | 306 | 308 | +2 |
| L | 1 | 320 | 304 | -16 |
| L | 2 | 310 | 319 | +9 |

The mean absolute change was 10.78 checks per run.
The mean signed change was -1.44.

## Architecture and parameter counts

The final FFN width can differ to pay for attention gates. Counts include the tied embeddings.

| Size | Decoder | Layers | Width | Heads | FFN widths | Embedding weights | Total |
|---|---|---:|---:|---:|---|---:|---:|
| S | vg1 | 8 | 256 | 4 | 752, 768 | 2,097,152 | 8,914,183 |
| S | Deeper | 15 | 192 | 3 | 584, 592 | 1,572,864 | 8,911,502 |
| S | Wider | 5 | 320 | 5 | 880, 888 | 2,621,440 | 8,913,284 |
| S | GEGLU | 8 | 256 | 4 | 752, 768 | 2,097,152 | 8,914,183 |
| S | Squared ReLU | 8 | 256 | 4 | 1128, 1152 | 2,097,152 | 8,914,183 |
| M | vg1 | 8 | 384 | 6 | 1000, 1024 | 3,145,728 | 17,299,847 |
| M | Deeper | 12 | 320 | 5 | 840, 848 | 2,621,440 | 17,295,947 |
| M | Wider | 6 | 448 | 7 | 1088, 1096 | 3,670,016 | 17,296,709 |
| M | GEGLU | 8 | 384 | 6 | 1000, 1024 | 3,145,728 | 17,299,847 |
| M | Squared ReLU | 8 | 384 | 6 | 1500, 1536 | 3,145,728 | 17,299,847 |
| L | vg1 | 10 | 512 | 8 | 1376, 1408 | 4,194,304 | 36,310,793 |
| L | Deeper | 13 | 448 | 7 | 1264, 1272 | 3,670,016 | 36,310,284 |
| L | Wider | 8 | 576 | 9 | 1512, 1520 | 4,718,592 | 36,303,431 |
| L | GEGLU | 10 | 512 | 8 | 1376, 1408 | 4,194,304 | 36,310,793 |
| L | Squared ReLU | 10 | 512 | 8 | 2064, 2112 | 4,194,304 | 36,310,793 |

## Performance by size

| Size | Decoder | Parameters | Warm targets/s | Warm vs base | Wall seconds | Wall vs base | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| S | vg1 | 8,914,183 | 393,649 | +0.0% | 156.2 | +0.0% | 3.39 |
| S | Deeper | 8,911,502 | 311,517 | -20.8% | 203.2 | +30.3% | 4.11 |
| S | Wider | 8,913,284 | 422,677 | +7.4% | 142.1 | -9.0% | 3.00 |
| S | GEGLU | 8,914,183 | 393,096 | -0.2% | 153.9 | -1.3% | 3.39 |
| S | Squared ReLU | 8,914,183 | 397,025 | +0.8% | 155.3 | -0.5% | 3.59 |
| M | vg1 | 17,299,847 | 226,326 | +0.0% | 239.9 | +0.0% | 4.25 |
| M | Deeper | 17,295,947 | 193,547 | -14.6% | 289.0 | +20.3% | 4.88 |
| M | Wider | 17,296,709 | 235,833 | +4.2% | 231.1 | -4.0% | 3.88 |
| M | GEGLU | 17,299,847 | 224,901 | -0.7% | 252.1 | +5.2% | 4.25 |
| M | Squared ReLU | 17,299,847 | 229,661 | +1.6% | 242.5 | +1.3% | 4.58 |
| L | vg1 | 36,310,793 | 146,075 | +0.0% | 354.7 | +0.0% | 6.22 |
| L | Deeper | 36,310,284 | 134,676 | -7.8% | 395.0 | +11.2% | 6.86 |
| L | Wider | 36,303,431 | 145,295 | -0.6% | 347.4 | -2.1% | 5.76 |
| L | GEGLU | 36,310,793 | 145,543 | -0.4% | 357.8 | +0.7% | 6.22 |
| L | Squared ReLU | 36,310,793 | 150,095 | +2.7% | 357.1 | +0.4% | 6.90 |

Warm throughput excludes the first 100 text updates of each run and counts
non-padding targets. Wall time includes compilation, packing, validation, chat
and generation. It excludes shared setup. Compilation caches can persist between
arms. Peak memory is the maximum allocated by PyTorch during text training.

## All paired comparisons

| Size | Seed | Order | Decoder | Passed / 977 | Change | Valid before chat | Valid after chat | Probe after chat | Warm targets/s | Warm vs base | Wall seconds |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 0 | 1 | vg1 | 268 | +0 | 61.73% | 62.40% | 65.20% | 427,880 | +0.0% | 166.8 |
| S | 0 | 2 | Deeper | 249 | -19 | 60.32% | 61.42% | 64.11% | 336,653 | -21.3% | 208.6 |
| S | 0 | 3 | Wider | 271 | +3 | 61.15% | 62.11% | 65.18% | 457,932 | +7.0% | 140.0 |
| S | 0 | 4 | GEGLU | 271 | +3 | 61.79% | 62.77% | 65.68% | 428,980 | +0.3% | 152.5 |
| S | 0 | 5 | Squared ReLU | 276 | +8 | 61.26% | 62.11% | 65.19% | 432,112 | +1.0% | 157.3 |
| S | 1 | 1 | Deeper | 264 | -42 | 60.72% | 61.88% | 65.13% | 320,296 | -20.5% | 169.5 |
| S | 1 | 2 | Wider | 263 | -43 | 60.64% | 62.17% | 64.54% | 435,525 | +8.1% | 117.3 |
| S | 1 | 3 | GEGLU | 280 | -26 | 61.23% | 62.07% | 65.05% | 401,947 | -0.2% | 129.7 |
| S | 1 | 4 | Squared ReLU | 274 | -32 | 58.84% | 60.11% | 63.50% | 406,585 | +0.9% | 129.2 |
| S | 1 | 5 | vg1 | 306 | +0 | 60.94% | 62.00% | 65.21% | 402,891 | +0.0% | 127.5 |
| S | 2 | 1 | Wider | 306 | +30 | 60.81% | 61.72% | 64.78% | 374,573 | +7.0% | 169.1 |
| S | 2 | 2 | GEGLU | 273 | -3 | 60.69% | 62.00% | 64.44% | 348,360 | -0.5% | 179.4 |
| S | 2 | 3 | Squared ReLU | 296 | +20 | 58.48% | 59.65% | 62.35% | 352,380 | +0.6% | 179.4 |
| S | 2 | 4 | vg1 | 276 | +0 | 60.86% | 61.99% | 64.58% | 350,176 | +0.0% | 174.3 |
| S | 2 | 5 | Deeper | 264 | -12 | 59.66% | 61.34% | 64.49% | 277,603 | -20.7% | 231.5 |
| M | 0 | 1 | Wider | 296 | +19 | 66.12% | 67.10% | 68.92% | 189,629 | +4.3% | 283.3 |
| M | 0 | 2 | GEGLU | 280 | +3 | 66.21% | 67.29% | 69.70% | 178,823 | -1.6% | 297.6 |
| M | 0 | 3 | Squared ReLU | 281 | +4 | 65.93% | 66.85% | 69.84% | 187,706 | +3.3% | 283.8 |
| M | 0 | 4 | vg1 | 277 | +0 | 66.88% | 67.66% | 69.88% | 181,765 | +0.0% | 286.3 |
| M | 0 | 5 | Deeper | 286 | +9 | 66.90% | 67.78% | 69.94% | 153,406 | -15.6% | 348.5 |
| M | 1 | 1 | GEGLU | 287 | +6 | 66.76% | 67.70% | 69.62% | 251,423 | -0.0% | 226.2 |
| M | 1 | 2 | Squared ReLU | 286 | +5 | 65.74% | 66.48% | 69.35% | 253,420 | +0.8% | 216.8 |
| M | 1 | 3 | vg1 | 281 | +0 | 67.25% | 67.93% | 70.10% | 251,429 | +0.0% | 214.8 |
| M | 1 | 4 | Deeper | 288 | +7 | 66.71% | 67.99% | 70.33% | 216,424 | -13.9% | 253.9 |
| M | 1 | 5 | Wider | 304 | +23 | 67.03% | 67.88% | 70.04% | 262,181 | +4.3% | 203.0 |
| M | 2 | 1 | Squared ReLU | 315 | +41 | 64.54% | 65.62% | 67.90% | 247,855 | +0.8% | 227.0 |
| M | 2 | 2 | vg1 | 274 | +0 | 66.72% | 67.86% | 70.53% | 245,783 | +0.0% | 218.7 |
| M | 2 | 3 | Deeper | 286 | +12 | 66.99% | 68.00% | 70.47% | 210,811 | -14.2% | 264.5 |
| M | 2 | 4 | Wider | 313 | +39 | 65.69% | 66.91% | 69.03% | 255,691 | +4.0% | 207.0 |
| M | 2 | 5 | GEGLU | 288 | +14 | 66.45% | 67.53% | 69.97% | 244,458 | -0.5% | 232.6 |
| L | 0 | 1 | Squared ReLU | 303 | -5 | 70.48% | 71.28% | 73.41% | 148,688 | +0.5% | 381.5 |
| L | 0 | 2 | vg1 | 308 | +0 | 71.15% | 72.04% | 73.96% | 147,888 | +0.0% | 362.9 |
| L | 0 | 3 | Deeper | 286 | -22 | 70.81% | 71.76% | 73.43% | 136,982 | -7.4% | 404.8 |
| L | 0 | 4 | Wider | 286 | -22 | 70.66% | 71.50% | 73.63% | 147,447 | -0.3% | 353.5 |
| L | 0 | 5 | GEGLU | 312 | +4 | 71.12% | 71.95% | 73.61% | 147,505 | -0.3% | 367.8 |
| L | 1 | 1 | vg1 | 304 | +0 | 71.07% | 72.02% | 73.45% | 156,873 | +0.0% | 316.2 |
| L | 1 | 2 | Deeper | 326 | +22 | 71.20% | 72.17% | 74.74% | 143,189 | -8.7% | 342.7 |
| L | 1 | 3 | Wider | 294 | -10 | 70.65% | 71.80% | 74.26% | 156,351 | -0.3% | 306.1 |
| L | 1 | 4 | GEGLU | 333 | +29 | 71.16% | 72.23% | 73.37% | 156,225 | -0.4% | 310.9 |
| L | 1 | 5 | Squared ReLU | 306 | +2 | 69.48% | 70.70% | 72.26% | 166,000 | +5.8% | 300.0 |
| L | 2 | 1 | Deeper | 289 | -30 | 71.52% | 72.73% | 74.34% | 123,856 | -7.2% | 437.5 |
| L | 2 | 2 | Wider | 308 | -11 | 71.30% | 71.98% | 73.85% | 132,087 | -1.0% | 382.5 |
| L | 2 | 3 | GEGLU | 328 | +9 | 70.59% | 71.47% | 73.90% | 132,900 | -0.4% | 394.7 |
| L | 2 | 4 | Squared ReLU | 296 | -23 | 69.03% | 70.20% | 73.03% | 135,596 | +1.6% | 389.7 |
| L | 2 | 5 | vg1 | 319 | +0 | 70.82% | 71.51% | 72.94% | 133,465 | +0.0% | 385.0 |

## Skill breakdown

Mean checks passed per run across S, M and L.

| Skill | Checks | vg1 | Deeper | Wider | GEGLU | Squared ReLU |
|---|---:|---:|---:|---:|---:|---:|
| belief | 28 | 5.56 | 5.11 | 7.33 | 5.22 | 7.78 |
| calendar | 4 | 0.78 | 0.56 | 0.67 | 1.00 | 0.67 |
| chat | 120 | 23.89 | 22.56 | 24.22 | 23.22 | 25.33 |
| clock | 4 | 0.89 | 0.33 | 0.67 | 0.78 | 0.33 |
| count | 30 | 8.67 | 7.78 | 9.11 | 8.56 | 8.33 |
| figure | 4 | 1.22 | 1.56 | 1.67 | 1.33 | 1.00 |
| grounding | 66 | 18.33 | 20.00 | 19.56 | 22.00 | 22.22 |
| holiday | 10 | 7.00 | 6.44 | 6.89 | 6.56 | 6.33 |
| kinds | 12 | 2.33 | 3.11 | 2.89 | 2.89 | 2.78 |
| logic | 12 | 4.22 | 4.44 | 4.22 | 3.78 | 3.89 |
| measure | 12 | 2.89 | 4.44 | 4.22 | 4.56 | 4.44 |
| names | 12 | 6.44 | 6.56 | 6.33 | 6.22 | 6.89 |
| para_new | 240 | 79.89 | 70.33 | 75.22 | 76.67 | 73.56 |
| para_seen | 80 | 31.00 | 31.33 | 31.78 | 31.11 | 30.56 |
| people | 12 | 0.89 | 1.22 | 1.11 | 1.33 | 1.44 |
| plan | 44 | 12.22 | 10.44 | 13.00 | 12.22 | 13.00 |
| predict | 3 | 0.22 | 0.33 | 0.33 | 0.56 | 0.67 |
| program | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| relation | 19 | 2.33 | 2.00 | 1.44 | 2.22 | 2.22 |
| rules | 16 | 11.56 | 11.89 | 11.33 | 12.11 | 11.78 |
| science | 4 | 2.11 | 2.56 | 2.67 | 2.89 | 3.00 |
| sequence | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| space | 8 | 4.22 | 5.00 | 4.11 | 4.22 | 4.11 |
| symbolic_brackets | 4 | 3.67 | 2.89 | 2.44 | 3.89 | 3.67 |
| symbolic_calc | 12 | 0.00 | 0.00 | 0.44 | 0.00 | 0.56 |
| symbolic_numbers | 12 | 0.78 | 0.22 | 0.89 | 0.89 | 0.89 |
| symbolic_sequences | 12 | 2.22 | 2.00 | 2.67 | 1.89 | 2.33 |
| talk | 2 | 1.89 | 2.00 | 1.89 | 1.78 | 1.78 |
| tell | 8 | 4.78 | 3.67 | 3.00 | 3.11 | 3.56 |
| thread | 96 | 22.89 | 25.22 | 26.44 | 25.33 | 22.67 |
| time | 19 | 7.22 | 6.78 | 7.00 | 7.00 | 6.78 |
| translate | 40 | 3.44 | 4.22 | 3.78 | 3.89 | 2.89 |
| why | 20 | 13.78 | 13.78 | 14.00 | 14.67 | 14.11 |
| words | 9 | 3.00 | 3.22 | 2.11 | 2.78 | 3.00 |

## Language breakdown

Mean checks passed per run across S, M and L.

| Language | Checks | vg1 | Deeper | Wider | GEGLU | Squared ReLU |
|---|---:|---:|---:|---:|---:|---:|
| de | 16 | 3.33 | 3.44 | 4.11 | 4.11 | 2.89 |
| en | 258 | 82.00 | 82.22 | 88.44 | 84.56 | 88.89 |
| es | 225 | 68.00 | 67.44 | 68.22 | 69.44 | 70.33 |
| fr | 16 | 3.44 | 4.22 | 4.33 | 3.33 | 3.56 |
| pl | 229 | 60.44 | 55.89 | 60.33 | 63.22 | 56.44 |
| uk | 233 | 73.11 | 68.78 | 68.00 | 70.00 | 70.44 |

## Robustness checks

Mean counts across the nine runs per decoder. The main benchmark scores the first line.
The final column also requires the model to end the chat turn with the correct token.
Ukrainian and wording subsets can overlap.

| Decoder | Ukrainian / 233 | New wording / 240 | All other checks / 737 | Passed and ended / 977 |
|---|---:|---:|---:|---:|
| vg1 | 73.11 | 79.89 | 210.44 | 290.22 |
| Deeper | 68.78 | 70.33 | 211.67 | 281.89 |
| Wider | 68.00 | 75.22 | 218.22 | 293.11 |
| GEGLU | 70.00 | 76.67 | 218.00 | 294.56 |
| Squared ReLU | 70.44 | 73.56 | 219.00 | 292.44 |

## Book cognition v2

Mean counts per run on a separate diagnostic. The two-order columns require a correct
answer with both option orders. Joint requires both orders on both variants
of an apply/reverse pair. Strict also requires a complete, correctly formatted reply.

| Decoder | Format / 540 | Content / 540 | Strict / 540 | Both orders, content / 270 | Both orders, strict / 270 | Joint, content / 96 | Joint, strict / 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vg1 | 504.00 | 255.44 | 252.22 | 5.89 | 4.33 | 0.11 | 0.00 |
| Deeper | 457.67 | 236.00 | 228.67 | 8.89 | 5.78 | 0.00 | 0.00 |
| Wider | 522.44 | 263.78 | 260.89 | 6.67 | 5.44 | 0.00 | 0.00 |
| GEGLU | 447.89 | 234.67 | 223.11 | 9.89 | 5.00 | 0.00 | 0.00 |
| Squared ReLU | 421.78 | 236.22 | 211.67 | 13.67 | 3.89 | 0.11 | 0.00 |

## Input audit

| Seed | Text steps | Text targets | Chat steps | Chat targets | Instruction records | Packed SHA-256 |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 2673 | 38,050,091 | 134 | 470,712 | 384 | 6cc7643fc997692adb6436c19fd3f63ce43b941744cfdadee9e2bfd0966b5733 |
| 1 | 2675 | 38,073,442 | 134 | 474,143 | 384 | fa5badb62814071256bdfab04693432916db5380ec555729c682af79867b2588 |
| 2 | 2674 | 38,059,716 | 134 | 466,929 | 384 | 15cf63a41c7accaaf95f16d4782a08acdfaa7c48c967f483ce368e5c2c1e6cef |

Vast.ai charged USD 0.898 for [all rental attempts](results/cost.json).
Source revision 436e1a2c15704c3ca7fcbbd012ee6d11d865e27a.
