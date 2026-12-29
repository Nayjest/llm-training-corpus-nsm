# Value + Gated architecture screen on 0.31.1

All 36 runs use one text epoch at LR 0.001 followed by a 5% chat phase.
Within a seed, text batches, chat IDs and loss masks match across variants and sizes.
Each group of four ran on one GPU. All answers were re-scored locally.

## Post-chat results

| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins–ties–losses | Valid exact | Probe exact | Warm targets/s vs base | Wall time vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vg1 | 273.00 | 290.33 | 312.00 | 291.78 | reference | 67.29% | 69.66% | reference | reference |
| Differential | 272.67 | 291.33 | 312.00 | 292.00 | 3–1–5 | 67.56% | 69.14% | -18.2% | +19.8% |
| Hybrid linear | 256.33 | 280.67 | 307.00 | 281.33 | 3–0–6 | 65.47% | 67.72% | -4.3% | +10.2% |
| Two residual streams | 271.00 | 292.00 | 306.33 | 289.78 | 3–0–6 | 67.82% | 70.32% | -21.0% | +34.4% |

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
| Differential | +6.67 | -2.33 | -3.67 | +0.22 | -3.00 | +2.17 |
| Hybrid linear | -3.00 | -18.67 | -9.67 | -10.44 | -14.17 | -6.33 |
| Two residual streams | -11.67 | -1.00 | +6.67 | -2.00 | -6.33 | +2.83 |

## Performance by size

| Size | Decoder | Parameters | Warm targets/s | Warm vs base | Wall seconds | Wall vs base | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| S | vg1 | 8,914,183 | 371,143 | +0.0% | 181.7 | +0.0% | 3.39 |
| S | Differential | 8,912,135 | 304,499 | -17.8% | 210.9 | +16.4% | 3.69 |
| S | Hybrid linear | 8,914,183 | 354,619 | -4.5% | 198.5 | +9.2% | 3.59 |
| S | Two residual streams | 8,910,151 | 297,104 | -19.8% | 237.1 | +30.6% | 4.68 |
| M | vg1 | 17,299,847 | 286,036 | +0.0% | 201.7 | +0.0% | 4.25 |
| M | Differential | 17,299,847 | 230,836 | -19.2% | 247.9 | +23.1% | 4.77 |
| M | Hybrid linear | 17,299,847 | 275,079 | -3.7% | 226.2 | +12.2% | 4.58 |
| M | Two residual streams | 17,293,767 | 221,518 | -22.4% | 281.4 | +39.6% | 6.14 |
| L | vg1 | 36,310,793 | 147,390 | +0.0% | 348.9 | +0.0% | 6.22 |
| L | Differential | 36,306,697 | 121,486 | -17.5% | 417.7 | +19.9% | 7.19 |
| L | Hybrid linear | 36,310,793 | 140,409 | -4.6% | 381.1 | +9.3% | 6.75 |
| L | Two residual streams | 36,306,777 | 116,789 | -20.8% | 464.0 | +33.1% | 9.31 |

Warm throughput excludes the first 100 text updates of each run and counts
non-padding targets. Wall time includes compilation, packing, validation, chat
and generation. It excludes shared setup. Compilation caches can persist between
arms. Peak memory is the maximum allocated by PyTorch during text training.

## All paired comparisons

| Size | Seed | Order | Decoder | Passed / 977 | Change | Valid before chat | Valid after chat | Probe after chat | Warm targets/s | Warm vs base | Wall seconds |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 0 | 1 | vg1 | 253 | +0 | 61.82% | 62.76% | 65.46% | 387,751 | +0.0% | 168.4 |
| S | 0 | 2 | Differential | 270 | +17 | 62.26% | 63.22% | 64.90% | 305,038 | -21.3% | 201.1 |
| S | 0 | 3 | Hybrid linear | 258 | +5 | 60.13% | 61.24% | 63.54% | 371,516 | -4.2% | 174.9 |
| S | 0 | 4 | Two residual streams | 245 | -8 | 62.30% | 63.47% | 66.68% | 300,517 | -22.5% | 219.1 |
| S | 1 | 1 | Differential | 275 | -18 | 61.05% | 62.05% | 64.03% | 307,042 | -12.8% | 224.6 |
| S | 1 | 2 | Hybrid linear | 252 | -41 | 59.07% | 60.54% | 63.51% | 330,380 | -6.1% | 210.4 |
| S | 1 | 3 | Two residual streams | 287 | -6 | 61.49% | 62.68% | 66.00% | 294,341 | -16.4% | 248.1 |
| S | 1 | 4 | vg1 | 293 | +0 | 61.25% | 62.44% | 65.49% | 351,957 | +0.0% | 181.4 |
| S | 2 | 1 | Hybrid linear | 259 | -14 | 57.62% | 59.01% | 61.72% | 361,961 | -3.1% | 210.2 |
| S | 2 | 2 | Two residual streams | 281 | +8 | 61.06% | 62.28% | 65.28% | 296,454 | -20.7% | 244.2 |
| S | 2 | 3 | vg1 | 273 | +0 | 60.55% | 61.98% | 64.60% | 373,722 | +0.0% | 195.2 |
| S | 2 | 4 | Differential | 273 | +0 | 61.40% | 62.45% | 64.15% | 301,418 | -19.3% | 206.9 |
| M | 0 | 1 | Differential | 298 | +7 | 67.02% | 67.55% | 69.27% | 258,022 | -20.5% | 233.0 |
| M | 0 | 2 | Hybrid linear | 294 | +3 | 65.25% | 66.20% | 67.80% | 306,969 | -5.4% | 209.5 |
| M | 0 | 3 | Two residual streams | 284 | -7 | 66.96% | 67.74% | 70.49% | 243,488 | -25.0% | 260.4 |
| M | 0 | 4 | vg1 | 291 | +0 | 66.50% | 67.46% | 69.73% | 324,564 | +0.0% | 184.0 |
| M | 1 | 1 | Hybrid linear | 278 | -8 | 63.24% | 64.28% | 66.22% | 250,741 | -2.7% | 234.5 |
| M | 1 | 2 | Two residual streams | 301 | +15 | 67.65% | 68.46% | 70.40% | 203,520 | -21.0% | 288.1 |
| M | 1 | 3 | vg1 | 286 | +0 | 66.62% | 67.49% | 69.75% | 257,758 | +0.0% | 211.8 |
| M | 1 | 4 | Differential | 283 | -3 | 66.49% | 67.78% | 69.28% | 209,162 | -18.9% | 261.2 |
| M | 2 | 1 | Two residual streams | 291 | -3 | 67.38% | 68.39% | 70.73% | 217,546 | -21.1% | 295.6 |
| M | 2 | 2 | vg1 | 294 | +0 | 66.59% | 67.73% | 70.51% | 275,786 | +0.0% | 209.3 |
| M | 2 | 3 | Differential | 293 | -1 | 67.29% | 68.03% | 69.35% | 225,324 | -18.3% | 249.5 |
| M | 2 | 4 | Hybrid linear | 270 | -24 | 64.10% | 65.45% | 67.71% | 267,527 | -3.0% | 234.6 |
| L | 0 | 1 | Hybrid linear | 289 | -17 | 69.58% | 70.39% | 72.54% | 139,220 | -3.3% | 394.6 |
| L | 0 | 2 | Two residual streams | 286 | -20 | 71.07% | 72.14% | 74.08% | 114,215 | -20.7% | 476.0 |
| L | 0 | 3 | vg1 | 306 | +0 | 71.43% | 72.00% | 74.25% | 144,010 | +0.0% | 355.5 |
| L | 0 | 4 | Differential | 302 | -4 | 71.98% | 72.61% | 73.82% | 119,542 | -17.0% | 425.2 |
| L | 1 | 1 | Two residual streams | 308 | -12 | 71.85% | 72.82% | 74.85% | 124,807 | -21.0% | 418.4 |
| L | 1 | 2 | vg1 | 320 | +0 | 71.05% | 71.90% | 73.86% | 158,071 | +0.0% | 310.5 |
| L | 1 | 3 | Differential | 334 | +14 | 71.41% | 72.66% | 73.96% | 128,292 | -18.8% | 382.2 |
| L | 1 | 4 | Hybrid linear | 313 | -7 | 69.55% | 70.61% | 72.67% | 146,832 | -7.1% | 341.3 |
| L | 2 | 1 | vg1 | 310 | +0 | 70.99% | 71.81% | 73.26% | 140,088 | +0.0% | 380.6 |
| L | 2 | 2 | Differential | 300 | -10 | 71.18% | 71.69% | 73.54% | 116,624 | -16.7% | 445.8 |
| L | 2 | 3 | Hybrid linear | 319 | +9 | 70.33% | 71.53% | 73.76% | 135,175 | -3.5% | 407.2 |
| L | 2 | 4 | Two residual streams | 325 | +15 | 71.83% | 72.42% | 74.38% | 111,344 | -20.5% | 497.5 |

## Skill breakdown

Mean checks passed per run across S, M and L.

| Skill | Checks | vg1 | Differential | Hybrid linear | Two residual streams |
|---|---:|---:|---:|---:|---:|
| belief | 28 | 6.00 | 5.56 | 5.33 | 5.33 |
| calendar | 4 | 0.78 | 0.89 | 1.11 | 0.89 |
| chat | 120 | 21.44 | 21.56 | 20.89 | 26.44 |
| clock | 4 | 0.33 | 0.33 | 0.56 | 0.67 |
| count | 30 | 7.89 | 9.11 | 7.78 | 8.67 |
| figure | 4 | 1.44 | 0.89 | 1.33 | 1.22 |
| grounding | 66 | 18.56 | 22.11 | 20.11 | 20.78 |
| holiday | 10 | 6.67 | 6.33 | 6.33 | 6.44 |
| kinds | 12 | 2.33 | 3.00 | 2.33 | 2.44 |
| logic | 12 | 4.22 | 3.44 | 3.78 | 4.00 |
| measure | 12 | 3.89 | 4.22 | 4.00 | 4.22 |
| names | 12 | 6.00 | 6.22 | 6.11 | 6.33 |
| para_new | 240 | 80.22 | 76.11 | 78.44 | 74.00 |
| para_seen | 80 | 32.78 | 30.22 | 30.67 | 31.33 |
| people | 12 | 1.33 | 1.22 | 1.00 | 1.22 |
| plan | 44 | 12.78 | 11.89 | 10.33 | 11.89 |
| predict | 3 | 0.56 | 0.44 | 0.44 | 0.44 |
| program | 1 | 0.00 | 0.00 | 0.00 | 0.00 |
| relation | 19 | 2.00 | 2.22 | 1.78 | 2.11 |
| rules | 16 | 11.00 | 11.11 | 11.56 | 11.78 |
| science | 4 | 2.44 | 2.78 | 2.56 | 3.00 |
| sequence | 2 | 0.00 | 0.11 | 0.00 | 0.00 |
| space | 8 | 4.00 | 5.33 | 4.22 | 4.33 |
| symbolic_brackets | 4 | 3.44 | 3.33 | 3.33 | 3.33 |
| symbolic_calc | 12 | 0.22 | 0.22 | 0.11 | 0.00 |
| symbolic_numbers | 12 | 0.22 | 0.78 | 0.56 | 1.00 |
| symbolic_sequences | 12 | 2.22 | 2.22 | 2.33 | 1.22 |
| talk | 2 | 1.89 | 1.78 | 1.67 | 1.67 |
| tell | 8 | 3.44 | 3.33 | 4.00 | 2.89 |
| thread | 96 | 24.67 | 26.67 | 23.67 | 24.56 |
| time | 19 | 7.67 | 7.33 | 6.11 | 5.56 |
| translate | 40 | 3.89 | 3.56 | 2.44 | 5.00 |
| why | 20 | 14.67 | 15.56 | 13.67 | 14.44 |
| words | 9 | 2.78 | 2.11 | 2.78 | 2.56 |

## Language breakdown

Mean checks passed per run across S, M and L.

| Language | Checks | vg1 | Differential | Hybrid linear | Two residual streams |
|---|---:|---:|---:|---:|---:|
| de | 16 | 3.33 | 4.00 | 3.00 | 3.67 |
| en | 258 | 83.56 | 83.67 | 81.11 | 83.33 |
| es | 225 | 67.56 | 68.22 | 67.56 | 67.22 |
| fr | 16 | 3.89 | 3.78 | 4.00 | 3.44 |
| pl | 229 | 59.78 | 59.89 | 56.11 | 61.22 |
| uk | 233 | 73.67 | 72.44 | 69.56 | 70.89 |

## Robustness checks

Mean counts across the nine runs per decoder. The main benchmark scores the first line.
The final column also requires the model to end the chat turn with the correct token.
Ukrainian and wording subsets can overlap.

| Decoder | Ukrainian / 233 | New wording / 240 | All other checks / 737 | Passed and ended / 977 |
|---|---:|---:|---:|---:|
| vg1 | 73.67 | 80.22 | 211.56 | 291.56 |
| Differential | 72.44 | 76.11 | 215.89 | 292.00 |
| Hybrid linear | 69.56 | 78.44 | 202.89 | 281.22 |
| Two residual streams | 70.89 | 74.00 | 215.78 | 289.78 |

## Book cognition v2

Mean counts per run on a separate diagnostic. The two-order columns require a correct
answer with both option orders. Joint requires both orders on both variants
of an apply/reverse pair. Strict also requires a complete, correctly formatted reply.

| Decoder | Format / 540 | Content / 540 | Strict / 540 | Both orders, content / 270 | Both orders, strict / 270 | Joint, content / 96 | Joint, strict / 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vg1 | 503.67 | 254.22 | 251.11 | 8.44 | 6.89 | 0.22 | 0.11 |
| Differential | 500.00 | 253.78 | 250.22 | 6.33 | 4.78 | 0.00 | 0.00 |
| Hybrid linear | 520.33 | 263.22 | 260.89 | 8.44 | 7.44 | 0.00 | 0.00 |
| Two residual streams | 468.89 | 243.56 | 235.44 | 7.00 | 3.67 | 0.00 | 0.00 |

## Input audit

| Seed | Text steps | Text targets | Chat steps | Chat targets | Instruction records | Packed SHA-256 |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 2673 | 38,050,091 | 134 | 470,712 | 384 | 6cc7643fc997692adb6436c19fd3f63ce43b941744cfdadee9e2bfd0966b5733 |
| 1 | 2675 | 38,073,442 | 134 | 474,143 | 384 | fa5badb62814071256bdfab04693432916db5380ec555729c682af79867b2588 |
| 2 | 2674 | 38,059,716 | 134 | 466,929 | 384 | 15cf63a41c7accaaf95f16d4782a08acdfaa7c48c967f483ce368e5c2c1e6cef |

Vast.ai charged USD 0.922 for [all rental attempts](results/cost.json).
Source revision dc28a8c0d0861399c155b8948686027112ff7f0a.
