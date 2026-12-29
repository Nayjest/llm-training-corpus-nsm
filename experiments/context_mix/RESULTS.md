# Context and cache screen on 0.32.0

All 15 runs use one text epoch at LR 0.001 followed by a 5% chat phase.
Within a seed, text batches, chat IDs and loss masks match across variants and sizes.
Each group of five ran on one GPU. All answers were re-scored locally.

## Post-chat results

| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins–ties–losses | Valid exact | Probe exact | Warm targets/s vs base | Wall time vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vg1 | 303 | 307 | 310 | 306.67 | reference | 64.88% | 67.68% | reference | reference |
| GQA | 264 | 285 | 292 | 280.33 | 0–0–3 | 65.22% | 67.83% | +1.0% | +1.0% |
| Partial RoPE | 301 | 291 | 302 | 298.00 | 0–0–3 | 63.95% | 66.21% | +4.7% | -2.9% |
| Bigram | 268 | 282 | 313 | 287.67 | 1–0–2 | 64.45% | 67.06% | +2.4% | +0.2% |
| Shared KV | 279 | 285 | 282 | 282.00 | 0–0–3 | 63.93% | 66.70% | +0.4% | +2.7% |

Each size uses seed 0. The mean gives S, M and L equal weight.
Wins compare benchmark counts with vg1 for the same size and seed.
Timing changes average the three paired percentage differences.
Higher throughput is better. Lower wall time is better.
Valid and probe are exact answer accuracy averaged over six languages.

## Paired differences by size

Changes in correct checks relative to vg1. One seed per
size. The last rows summarize all three sizes. Ukrainian overlaps the wording split.
Both wins count cases with higher warm throughput and more checks passed.

| Size | Arm | Mean | Median | Outside new wording | Ukrainian | Warm speed | Both wins / runs |
|---|---|---:|---:|---:|---:|---:|---:|
| S | GQA | -39.00 | -39 | -28.00 | -16.00 | -2.3% | 0/1 |
| S | Partial RoPE | -2.00 | -2 | +0.00 | -9.00 | +0.9% | 0/1 |
| S | Bigram | -35.00 | -35 | -21.00 | -12.00 | -1.0% | 0/1 |
| S | Shared KV | -24.00 | -24 | -15.00 | -15.00 | -1.4% | 0/1 |
| M | GQA | -22.00 | -22 | -12.00 | -5.00 | +1.1% | 0/1 |
| M | Partial RoPE | -16.00 | -16 | -14.00 | +4.00 | +2.4% | 0/1 |
| M | Bigram | -25.00 | -25 | -17.00 | -6.00 | -0.2% | 0/1 |
| M | Shared KV | -22.00 | -22 | -18.00 | -8.00 | +1.9% | 0/1 |
| L | GQA | -18.00 | -18 | -13.00 | -2.00 | +4.3% | 0/1 |
| L | Partial RoPE | -8.00 | -8 | -2.00 | -7.00 | +11.0% | 0/1 |
| L | Bigram | +3.00 | +3 | +0.00 | -10.00 | +8.5% | 1/1 |
| L | Shared KV | -28.00 | -28 | -24.00 | -18.00 | +0.7% | 0/1 |
| All | GQA | -26.33 | -22 | -17.67 | -7.67 | +1.0% | 0/3 |
| All | Partial RoPE | -8.67 | -8 | -5.33 | -4.00 | +4.7% | 0/3 |
| All | Bigram | -19.00 | -25 | -12.67 | -9.33 | +2.4% | 1/3 |
| All | Shared KV | -24.67 | -24 | -19.00 | -13.67 | +0.4% | 0/3 |

## Changes on the same questions

Gains are checks passed only by the candidate, losses only by vg1.
Net is gains minus losses. Recurring questions and a single seed limit
what the differences tell us about generalization.

| Size | Candidate | Gains | Losses | Net | Both pass | Both fail |
|---|---|---:|---:|---:|---:|---:|
| S | GQA | 80 | 119 | -39 | 184 | 594 |
| S | Partial RoPE | 96 | 98 | -2 | 205 | 578 |
| S | Bigram | 83 | 118 | -35 | 185 | 591 |
| S | Shared KV | 85 | 109 | -24 | 194 | 589 |
| M | GQA | 90 | 112 | -22 | 195 | 580 |
| M | Partial RoPE | 100 | 116 | -16 | 191 | 570 |
| M | Bigram | 89 | 114 | -25 | 193 | 581 |
| M | Shared KV | 89 | 111 | -22 | 196 | 581 |
| L | GQA | 84 | 102 | -18 | 208 | 583 |
| L | Partial RoPE | 100 | 108 | -8 | 202 | 567 |
| L | Bigram | 101 | 98 | +3 | 212 | 566 |
| L | Shared KV | 86 | 114 | -28 | 196 | 581 |

## Architecture and KV cache

BF16 KV tensors for one 512-token sequence. The bigram variant also stores one token ID.
These figures exclude model weights, activations and allocator overhead.

| Size | Decoder | Parameters | FFN widths | KV layers | KV heads | KV MiB |
|---|---|---:|---|---:|---:|---:|
| S | vg1 | 8,914,183 | 752, 768 | 8 | 4 | 4.0 |
| S | GQA | 8,912,135 | 840, 848, 856 | 8 | 2 | 2.0 |
| S | Partial RoPE | 8,914,183 | 752, 768 | 8 | 4 | 4.0 |
| S | Bigram | 8,914,183 | 736, 744, 752 | 8 | 4 | 4.0 |
| S | Shared KV | 8,911,875 | 840, 848, 856 | 4 | 4 | 2.0 |
| M | vg1 | 17,299,847 | 1000, 1024 | 8 | 6 | 6.0 |
| M | GQA | 17,299,847 | 1128, 1152 | 8 | 3 | 3.0 |
| M | Partial RoPE | 17,299,847 | 1000, 1024 | 8 | 6 | 6.0 |
| M | Bigram | 17,293,703 | 984, 1000 | 8 | 6 | 6.0 |
| M | Shared KV | 17,299,587 | 1128, 1152 | 4 | 6 | 3.0 |
| L | vg1 | 36,310,793 | 1376, 1408 | 10 | 8 | 10.0 |
| L | GQA | 36,306,697 | 1552, 1576, 1584 | 10 | 4 | 5.0 |
| L | Partial RoPE | 36,310,793 | 1376, 1408 | 10 | 8 | 10.0 |
| L | Bigram | 36,306,697 | 1360, 1384, 1392 | 10 | 8 | 10.0 |
| L | Shared KV | 36,306,372 | 1552, 1576, 1584 | 5 | 8 | 5.0 |

## Performance by size

| Size | Decoder | Parameters | Warm targets/s | Warm vs base | Wall seconds | Wall vs base | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| S | vg1 | 8,914,183 | 402,296 | +0.0% | 303.1 | +0.0% | 3.80 |
| S | GQA | 8,912,135 | 392,862 | -2.3% | 309.6 | +2.2% | 3.80 |
| S | Partial RoPE | 8,914,183 | 405,738 | +0.9% | 290.3 | -4.2% | 3.80 |
| S | Bigram | 8,914,183 | 398,317 | -1.0% | 313.0 | +3.3% | 3.81 |
| S | Shared KV | 8,911,875 | 396,698 | -1.4% | 319.2 | +5.3% | 3.71 |
| M | vg1 | 17,299,847 | 264,524 | +0.0% | 434.8 | +0.0% | 4.57 |
| M | GQA | 17,299,847 | 267,533 | +1.1% | 440.6 | +1.4% | 4.56 |
| M | Partial RoPE | 17,299,847 | 270,764 | +2.4% | 448.5 | +3.2% | 4.57 |
| M | Bigram | 17,293,703 | 263,886 | -0.2% | 452.1 | +4.0% | 4.58 |
| M | Shared KV | 17,299,587 | 269,542 | +1.9% | 440.3 | +1.3% | 4.43 |
| L | vg1 | 36,310,793 | 257,149 | +0.0% | 422.5 | +0.0% | 6.31 |
| L | GQA | 36,306,697 | 268,234 | +4.3% | 420.0 | -0.6% | 6.30 |
| L | Partial RoPE | 36,310,793 | 285,400 | +11.0% | 390.2 | -7.7% | 6.31 |
| L | Bigram | 36,306,697 | 279,085 | +8.5% | 395.1 | -6.5% | 6.33 |
| L | Shared KV | 36,306,372 | 258,893 | +0.7% | 429.3 | +1.6% | 6.09 |

Warm throughput excludes the first 100 text updates of each run and counts
non-padding targets. Wall time includes compilation, packing, validation, chat
and generation. It excludes shared setup. Compilation caches can persist between
arms. Peak memory is the maximum allocated by PyTorch during text training.

### Timing variation

Seconds for a window of 100 text updates, excluding the first window and the
short final window. Percentiles use the observed value at floor(p × count).
These windows come from the same run. Device load can vary between runs.

| Size | Decoder | Full windows | P10 seconds | P50 seconds | P90 seconds |
|---|---|---:|---:|---:|---:|
| S | vg1 | 55 | 3.770 | 3.801 | 3.826 |
| S | GQA | 55 | 3.886 | 3.894 | 3.899 |
| S | Partial RoPE | 55 | 3.758 | 3.773 | 3.779 |
| S | Bigram | 55 | 3.826 | 3.841 | 3.851 |
| S | Shared KV | 55 | 3.834 | 3.861 | 3.872 |
| M | vg1 | 55 | 5.740 | 5.785 | 5.827 |
| M | GQA | 55 | 5.688 | 5.722 | 5.743 |
| M | Partial RoPE | 55 | 5.542 | 5.669 | 5.694 |
| M | Bigram | 55 | 5.764 | 5.795 | 5.848 |
| M | Shared KV | 55 | 5.615 | 5.678 | 5.714 |
| L | vg1 | 55 | 5.706 | 5.896 | 6.328 |
| L | GQA | 55 | 5.589 | 5.722 | 5.746 |
| L | Partial RoPE | 55 | 5.262 | 5.388 | 5.409 |
| L | Bigram | 55 | 5.388 | 5.499 | 5.530 |
| L | Shared KV | 55 | 5.430 | 5.974 | 6.241 |

## All paired comparisons

| Size | Seed | Order | Decoder | Passed / 977 | Change | Valid before chat | Valid after chat | Probe after chat | Warm targets/s | Warm vs base | Wall seconds |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 0 | 1 | vg1 | 303 | +0 | 56.11% | 59.10% | 62.22% | 402,296 | +0.0% | 303.1 |
| S | 0 | 2 | GQA | 264 | -39 | 57.11% | 60.13% | 63.15% | 392,862 | -2.3% | 309.6 |
| S | 0 | 3 | Partial RoPE | 301 | -2 | 54.62% | 58.11% | 60.37% | 405,738 | +0.9% | 290.3 |
| S | 0 | 4 | Bigram | 268 | -35 | 54.51% | 57.83% | 61.10% | 398,317 | -1.0% | 313.0 |
| S | 0 | 5 | Shared KV | 279 | -24 | 55.66% | 58.62% | 61.87% | 396,698 | -1.4% | 319.2 |
| M | 0 | 1 | Partial RoPE | 291 | -16 | 61.55% | 64.10% | 66.68% | 270,764 | +2.4% | 448.5 |
| M | 0 | 2 | Bigram | 282 | -25 | 62.02% | 65.05% | 67.86% | 263,886 | -0.2% | 452.1 |
| M | 0 | 3 | Shared KV | 285 | -22 | 61.78% | 64.44% | 67.14% | 269,542 | +1.9% | 440.3 |
| M | 0 | 4 | vg1 | 307 | +0 | 62.01% | 64.99% | 68.27% | 264,524 | +0.0% | 434.8 |
| M | 0 | 5 | GQA | 285 | -22 | 62.52% | 65.27% | 68.08% | 267,533 | +1.1% | 440.6 |
| L | 0 | 1 | Shared KV | 282 | -28 | 66.30% | 68.75% | 71.11% | 258,893 | +0.7% | 429.3 |
| L | 0 | 2 | vg1 | 310 | +0 | 68.43% | 70.54% | 72.55% | 257,149 | +0.0% | 422.5 |
| L | 0 | 3 | GQA | 292 | -18 | 67.66% | 70.28% | 72.28% | 268,234 | +4.3% | 420.0 |
| L | 0 | 4 | Partial RoPE | 302 | -8 | 67.19% | 69.64% | 71.59% | 285,400 | +11.0% | 390.2 |
| L | 0 | 5 | Bigram | 313 | +3 | 68.19% | 70.49% | 72.24% | 279,085 | +8.5% | 395.1 |

## Skill breakdown

Mean checks passed per run across S, M and L.

| Skill | Checks | vg1 | GQA | Partial RoPE | Bigram | Shared KV |
|---|---:|---:|---:|---:|---:|---:|
| belief | 28 | 9.00 | 5.67 | 12.00 | 9.67 | 9.67 |
| calendar | 4 | 0.33 | 0.33 | 0.33 | 0.33 | 0.67 |
| chat | 120 | 22.33 | 21.33 | 16.67 | 17.00 | 20.00 |
| clock | 4 | 2.00 | 0.67 | 1.00 | 1.33 | 1.00 |
| count | 30 | 9.33 | 10.67 | 8.33 | 10.00 | 7.00 |
| figure | 4 | 0.33 | 1.00 | 0.67 | 1.33 | 0.67 |
| grounding | 66 | 23.67 | 19.33 | 22.00 | 20.33 | 17.67 |
| holiday | 10 | 5.67 | 6.67 | 6.33 | 7.00 | 5.33 |
| kinds | 12 | 3.67 | 3.00 | 3.00 | 3.00 | 3.67 |
| logic | 12 | 4.33 | 3.33 | 4.00 | 3.67 | 4.00 |
| measure | 12 | 4.00 | 4.33 | 5.33 | 3.67 | 3.33 |
| names | 12 | 5.33 | 5.67 | 6.33 | 6.67 | 6.33 |
| para_new | 240 | 83.33 | 74.67 | 80.00 | 77.00 | 77.67 |
| para_seen | 80 | 32.67 | 30.33 | 32.33 | 32.67 | 33.33 |
| people | 12 | 0.33 | 1.00 | 1.67 | 0.33 | 0.33 |
| plan | 44 | 12.33 | 10.67 | 11.67 | 10.67 | 10.33 |
| predict | 3 | 0.00 | 0.33 | 1.00 | 0.67 | 0.67 |
| program | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| relation | 19 | 3.00 | 3.33 | 2.67 | 4.00 | 3.00 |
| rules | 16 | 11.67 | 11.33 | 11.67 | 11.00 | 10.33 |
| science | 4 | 2.67 | 2.67 | 2.67 | 2.00 | 3.00 |
| sequence | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| space | 8 | 4.67 | 6.00 | 5.67 | 4.00 | 5.00 |
| symbolic_brackets | 4 | 3.33 | 1.33 | 2.67 | 2.00 | 3.00 |
| symbolic_calc | 12 | 0.00 | 0.00 | 0.00 | 0.33 | 0.00 |
| symbolic_numbers | 12 | 0.33 | 0.33 | 0.00 | 1.00 | 0.33 |
| symbolic_sequences | 12 | 2.33 | 2.00 | 1.33 | 2.33 | 0.67 |
| talk | 2 | 1.67 | 2.00 | 1.67 | 1.33 | 1.67 |
| tell | 8 | 4.00 | 4.67 | 3.33 | 3.00 | 3.33 |
| thread | 96 | 27.67 | 22.67 | 24.67 | 26.00 | 23.67 |
| time | 19 | 7.33 | 9.33 | 8.67 | 5.67 | 7.00 |
| translate | 40 | 2.33 | 2.00 | 2.00 | 3.33 | 3.00 |
| why | 20 | 15.00 | 11.67 | 15.00 | 14.67 | 14.33 |
| words | 9 | 2.00 | 2.00 | 3.33 | 1.67 | 2.00 |

## Language breakdown

Mean checks passed per run across S, M and L.

| Language | Checks | vg1 | GQA | Partial RoPE | Bigram | Shared KV |
|---|---:|---:|---:|---:|---:|---:|
| de | 16 | 4.33 | 2.67 | 3.67 | 3.67 | 3.33 |
| en | 258 | 85.00 | 82.00 | 90.00 | 79.67 | 87.33 |
| es | 225 | 75.00 | 68.67 | 66.67 | 71.67 | 69.00 |
| fr | 16 | 3.33 | 3.00 | 3.00 | 4.00 | 3.00 |
| pl | 229 | 63.00 | 55.67 | 62.67 | 62.00 | 57.00 |
| uk | 233 | 76.00 | 68.33 | 72.00 | 66.67 | 62.33 |

## Robustness checks

Mean counts across the three runs per decoder. The main benchmark scores the first line.
The final column also requires the model to end the chat turn with the correct token.
Ukrainian and wording subsets can overlap.

| Decoder | Ukrainian / 233 | New wording / 240 | All other checks / 737 | Passed and ended / 977 |
|---|---:|---:|---:|---:|
| vg1 | 76.00 | 83.33 | 223.33 | 306.67 |
| GQA | 68.33 | 74.67 | 205.67 | 280.33 |
| Partial RoPE | 72.00 | 80.00 | 218.00 | 298.00 |
| Bigram | 66.67 | 77.00 | 210.67 | 287.33 |
| Shared KV | 62.33 | 77.67 | 204.33 | 281.67 |

## Book cognition v2

Mean counts per run on a separate diagnostic. The two-order columns require a correct
answer with both option orders. Joint requires both orders on both variants
of an apply/reverse pair. Strict also requires a complete, correctly formatted reply.

| Decoder | Format / 540 | Content / 540 | Strict / 540 | Both orders, content / 270 | Both orders, strict / 270 | Joint, content / 96 | Joint, strict / 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vg1 | 504.00 | 257.00 | 254.00 | 6.67 | 5.33 | 0.00 | 0.00 |
| GQA | 241.67 | 171.00 | 120.33 | 19.67 | 1.33 | 0.00 | 0.00 |
| Partial RoPE | 306.33 | 211.67 | 153.33 | 29.00 | 4.33 | 0.00 | 0.00 |
| Bigram | 471.67 | 247.33 | 235.00 | 13.00 | 7.67 | 0.00 | 0.00 |
| Shared KV | 443.67 | 235.33 | 219.67 | 14.00 | 7.00 | 0.00 | 0.00 |

### Book scores and choice of letter by size

Same letter counts questions where both orders produced the same valid
letter even though the correct letter changed. A model always answering A
can pass 270 of 540 prompts while failing every two-order check.
A low same-letter count can also result from poorly formatted replies.

| Size | Decoder | Valid A / 540 | Valid B / 540 | Strict / 540 | Same letter / 270 | Both orders, strict / 270 | Joint, content / 96 | Joint, strict / 96 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S | vg1 | 116 | 393 | 256 | 241 | 7 | 0 | 0 |
| S | GQA | 81 | 118 | 98 | 90 | 2 | 0 | 0 |
| S | Partial RoPE | 127 | 347 | 240 | 215 | 11 | 0 | 0 |
| S | Bigram | 202 | 324 | 264 | 251 | 5 | 0 | 0 |
| S | Shared KV | 272 | 134 | 202 | 179 | 8 | 0 | 0 |
| M | vg1 | 68 | 399 | 236 | 215 | 7 | 0 | 0 |
| M | GQA | 82 | 144 | 111 | 95 | 0 | 0 | 0 |
| M | Partial RoPE | 123 | 170 | 144 | 130 | 2 | 0 | 0 |
| M | Bigram | 168 | 220 | 190 | 176 | 3 | 0 | 0 |
| M | Shared KV | 139 | 263 | 200 | 191 | 2 | 0 | 0 |
| L | vg1 | 10 | 526 | 270 | 266 | 2 | 0 | 0 |
| L | GQA | 60 | 240 | 152 | 128 | 2 | 0 | 0 |
| L | Partial RoPE | 60 | 92 | 76 | 62 | 0 | 0 | 0 |
| L | Bigram | 206 | 295 | 251 | 219 | 15 | 0 | 0 |
| L | Shared KV | 312 | 211 | 257 | 234 | 11 | 0 | 0 |

## Input audit

| Seed | Text steps | Text targets | Chat steps | Chat targets | Instruction records | Packed SHA-256 |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 5649 | 86,403,814 | 282 | 993,779 | 384 | 238586672e550a3a757c5d8810504587537a4432d47c99b4696a194a74519829 |

Vast.ai charged USD 0.601 for [all rental attempts](results/cost.json).
Source revision 6cea6e662065f558a484f6d96c442b0597270f93.
