# GEGLU follow-up on 0.33.0

**Highest mean on general chat — vg2.**

The selection metric is the mean number of correct answers on 977 chat
prompts with equal weight for S, M and L. The reference wins a tie.
Each cell uses one final checkpoint after ten epochs and chat, seed 0.
The concept test, book tests and timing are separate diagnostics.

## General chat on benchmark 1.0.0

| Variant | S / 977 | M / 977 | L / 977 | Mean / 977 | Mean change vs vg2 |
|---|---:|---:|---:|---:|---:|
| vg2 | 382 | 406 | 435 | 407.67 | +0.00 |
| Predict two tokens | 375 | 399 | 428 | 400.67 | -7.00 |
| Repeat middle pair | 364 | 383 | 414 | 387.00 | -20.67 |
| 50% RoPE | 381 | 410 | 416 | 402.33 | -5.33 |
| 75% RoPE | 353 | 403 | 411 | 389.00 | -18.67 |

## Concept recall

| Variant | S / 882 | M / 882 | L / 882 | Mean / 882 | Mean change vs vg2 |
|---|---:|---:|---:|---:|---:|
| vg2 | 164 | 198 | 219 | 193.67 | +0.00 |
| Predict two tokens | 130 | 192 | 229 | 183.67 | -10.00 |
| Repeat middle pair | 163 | 214 | 219 | 198.67 | +5.00 |
| 50% RoPE | 153 | 198 | 223 | 191.33 | -2.33 |
| 75% RoPE | 162 | 223 | 223 | 202.67 | +9.00 |

## Answers that changed

Gains and losses count individual questions relative to vg2. New wording
and Ukrainian are subsets of general chat and can overlap.

| Size | Variant | Chat gained | Chat lost | Concepts gained | Concepts lost | Ukrainian change / 233 | New wording change / 240 |
|---|---|---:|---:|---:|---:|---:|---:|
| S | Predict two tokens | 119 | 126 | 38 | 72 | -9 | -4 |
| S | Repeat middle pair | 97 | 115 | 49 | 50 | -12 | +0 |
| S | 50% RoPE | 98 | 99 | 32 | 43 | -8 | -3 |
| S | 75% RoPE | 94 | 123 | 32 | 34 | -13 | -10 |
| M | Predict two tokens | 105 | 112 | 71 | 77 | -4 | +0 |
| M | Repeat middle pair | 94 | 117 | 69 | 53 | -9 | -9 |
| M | 50% RoPE | 113 | 109 | 69 | 69 | +10 | +5 |
| M | 75% RoPE | 97 | 100 | 75 | 50 | +0 | -3 |
| L | Predict two tokens | 104 | 111 | 77 | 67 | -9 | +8 |
| L | Repeat middle pair | 94 | 115 | 75 | 75 | -18 | +9 |
| L | 50% RoPE | 109 | 128 | 66 | 62 | -12 | +10 |
| L | 75% RoPE | 87 | 111 | 54 | 50 | -19 | +4 |

## L concept diagnostics

The [vg1 to vg2 analysis](CONCEPTS.md) identified these operations.
The seven rows partition the 882 concept questions. Values are exact matches.

| Operation | Questions | vg2 | MTP | Repeat | 50% RoPE | 75% RoPE |
|---|---:|---:|---:|---:|---:|---:|
| Verify | 164 | 97 | 104 | 67 | 79 | 94 |
| Unknown | 137 | 51 | 45 | 75 | 62 | 48 |
| Count body parts | 133 | 2 | 1 | 2 | 4 | 2 |
| Retrieve a property | 40 | 3 | 6 | 6 | 6 | 8 |
| Complete a word in context | 90 | 27 | 30 | 31 | 27 | 31 |
| Compare | 34 | 22 | 18 | 18 | 21 | 19 |
| Other | 284 | 17 | 25 | 20 | 24 | 21 |

## Skill changes on general chat

Mean change in correct answers relative to vg2 across the three sizes.

| Skill | Questions | MTP | Repeat | 50% RoPE | 75% RoPE |
|---|---:|---:|---:|---:|---:|
| belief | 28 | +1.67 | -1.67 | +1.00 | -0.67 |
| calendar | 4 | +0.00 | +0.33 | +0.33 | +0.33 |
| chat | 120 | -2.00 | -1.67 | +1.33 | -2.33 |
| clock | 4 | +1.00 | +0.67 | +0.33 | +0.33 |
| count | 30 | -1.67 | +1.67 | +1.00 | +2.33 |
| figure | 4 | +0.67 | +0.33 | +0.00 | -0.33 |
| grounding | 66 | -3.67 | -4.67 | -0.33 | -3.67 |
| holiday | 10 | +0.00 | +0.33 | -1.00 | -0.33 |
| kinds | 12 | -0.33 | -0.33 | -0.67 | -0.67 |
| logic | 12 | +0.33 | +0.00 | -1.00 | -0.33 |
| measure | 12 | +0.67 | -0.33 | +0.33 | +2.67 |
| names | 12 | +1.33 | -0.67 | +1.33 | +1.33 |
| para_new | 240 | +1.33 | +0.00 | +4.00 | -3.00 |
| para_seen | 80 | -2.67 | -1.67 | -0.67 | +0.33 |
| people | 12 | -0.33 | -0.33 | -0.67 | -1.33 |
| plan | 44 | -0.67 | -2.67 | -0.67 | -1.67 |
| predict | 3 | -0.67 | -0.67 | +0.00 | -0.33 |
| program | 1 | +0.00 | +0.00 | +0.00 | +0.00 |
| relation | 19 | +0.00 | -1.33 | -2.00 | -2.67 |
| rules | 16 | -0.67 | -1.00 | -2.67 | -1.00 |
| science | 4 | -1.00 | -0.67 | -1.33 | +0.00 |
| sequence | 2 | +0.00 | +0.00 | +0.00 | +0.00 |
| space | 8 | +0.67 | +0.67 | -1.67 | +0.33 |
| symbolic_brackets | 4 | +0.00 | +0.00 | +0.00 | +0.00 |
| symbolic_calc | 12 | -2.33 | -0.33 | -1.33 | +0.33 |
| symbolic_numbers | 12 | +1.00 | -0.33 | -1.67 | -1.67 |
| symbolic_sequences | 12 | -2.33 | -2.33 | -0.33 | -1.00 |
| talk | 2 | -0.33 | -0.33 | +0.00 | -0.33 |
| tell | 8 | +0.33 | -0.33 | +0.00 | -0.67 |
| thread | 96 | -0.33 | -0.67 | +1.67 | -0.33 |
| time | 19 | -0.33 | +0.33 | +0.00 | -1.67 |
| translate | 40 | +3.67 | -1.00 | -0.67 | -1.00 |
| why | 20 | +2.00 | -1.00 | +0.33 | -0.67 |
| words | 9 | -2.33 | -1.00 | -0.33 | -1.00 |

## Language changes on general chat

Mean change in correct answers relative to vg2 across the three sizes.

| Language | Questions | MTP | Repeat | 50% RoPE | 75% RoPE |
|---|---:|---:|---:|---:|---:|
| de | 16 | +0.67 | +1.33 | +1.00 | -0.33 |
| en | 258 | -2.33 | -13.00 | +0.33 | -4.00 |
| es | 225 | +4.33 | +3.00 | +1.00 | +0.67 |
| fr | 16 | -1.00 | -0.67 | -1.33 | -0.33 |
| pl | 229 | -1.33 | +1.67 | -3.00 | -4.00 |
| uk | 233 | -7.33 | -13.00 | -3.33 | -10.67 |

## Book cognition v2

Both orders require correct content when the two choices swap places.
The last column also requires correct answers to the reverse condition.

| Size | Variant | Content / 540 | Both orders / 270 | Joint / 96 |
|---|---|---:|---:|---:|
| S | vg2 | 258 | 6 | 0 |
| S | Predict two tokens | 259 | 8 | 0 |
| S | Repeat middle pair | 269 | 22 | 0 |
| S | 50% RoPE | 255 | 3 | 0 |
| S | 75% RoPE | 267 | 8 | 0 |
| M | vg2 | 255 | 8 | 0 |
| M | Predict two tokens | 270 | 3 | 0 |
| M | Repeat middle pair | 258 | 19 | 0 |
| M | 50% RoPE | 229 | 12 | 0 |
| M | 75% RoPE | 268 | 8 | 0 |
| L | vg2 | 261 | 13 | 0 |
| L | Predict two tokens | 201 | 30 | 0 |
| L | Repeat middle pair | 262 | 3 | 0 |
| L | 50% RoPE | 268 | 20 | 0 |
| L | 75% RoPE | 271 | 22 | 0 |

## Training time

Each row used a separate rental. Host differences can affect training time.
Timing covers text and chat training, excluding pauses for evaluation and saving.

| Size | Variant | Parameters | GPU | Training seconds | Time vs vg2 | Targets/s |
|---|---|---:|---|---:|---:|---:|
| S | vg2 | 8,914,183 | NVIDIA GeForce RTX 3090 | 1367 | +0.0% | 318,233 |
| S | Predict two tokens | 8,914,183 | NVIDIA GeForce RTX 3090 | 1590 | +16.3% | 273,571 |
| S | Repeat middle pair | 8,914,183 | NVIDIA GeForce RTX 3090 | 2374 | +73.7% | 183,205 |
| S | 50% RoPE | 8,914,183 | NVIDIA GeForce RTX 3090 Ti | 1463 | +7.0% | 297,341 |
| S | 75% RoPE | 8,914,183 | NVIDIA GeForce RTX 3090 | 1560 | +14.1% | 278,812 |
| M | vg2 | 17,299,847 | NVIDIA GeForce RTX 3090 | 2490 | +0.0% | 174,653 |
| M | Predict two tokens | 17,299,847 | NVIDIA GeForce RTX 3090 | 2251 | -9.6% | 193,245 |
| M | Repeat middle pair | 17,299,847 | NVIDIA GeForce RTX 3090 | 3556 | +42.8% | 122,308 |
| M | 50% RoPE | 17,299,847 | NVIDIA GeForce RTX 3090 Ti | 1910 | -23.3% | 227,729 |
| M | 75% RoPE | 17,299,847 | NVIDIA GeForce RTX 3090 | 2316 | -7.0% | 187,786 |
| L | vg2 | 36,310,793 | NVIDIA GeForce RTX 3090 Ti | 3251 | +0.0% | 133,790 |
| L | Predict two tokens | 36,310,793 | NVIDIA GeForce RTX 3090 Ti | 3356 | +3.2% | 129,613 |
| L | Repeat middle pair | 36,310,793 | NVIDIA GeForce RTX 3090 | 4864 | +49.6% | 89,433 |
| L | 50% RoPE | 36,310,793 | NVIDIA GeForce RTX 3090 | 3934 | +21.0% | 110,559 |
| L | 75% RoPE | 36,310,793 | NVIDIA GeForce RTX 3090 | 3611 | +11.1% | 120,463 |

## Paired feed-forward timings

One NVIDIA GeForce RTX 3090 for all variants. Negative percentages indicate a reduction
relative to compiled exact GEGLU. Each timing includes forward and backward
for one FFN block. Attention, optimizer steps and the rest of the model are excluded.

| FFN size | vg1 vs vg2 | Tanh vs vg2 | Fused vs vg2 | Eager vs vg2 | vg2 time (ms) |
|---|---:|---:|---:|---:|---:|
| S | +0.58% | +0.68% | -12.14% | +6.95% | 1.6219 |
| M | +0.19% | +0.22% | +0.15% | +17.02% | 2.4648 |
| L | -0.10% | +0.15% | +0.00% | +14.32% | 4.0755 |

See [method](SPEED.md) and [rounds](results/speed.json).

## General chat on benchmark 2.0.0

This version was released after training began. We evaluated each final
model again on CPU in FP32, including the three vg2 controls. Of 977
prompts, 805 matched the previous inventory, counting duplicates.
Both prompts and grading changed. The new comparison is a separate
check and does not change the original selection rule.

| Variant | S / 977 | M / 977 | L / 977 | Mean / 977 | Mean change vs vg2 |
|---|---:|---:|---:|---:|---:|
| vg2 | 375 | 406 | 440 | 407.00 | +0.00 |
| Predict two tokens | 368 | 400 | 427 | 398.33 | -8.67 |
| Repeat middle pair | 354 | 380 | 418 | 384.00 | -23.00 |
| 50% RoPE | 372 | 417 | 421 | 403.33 | -3.67 |
| 75% RoPE | 350 | 391 | 411 | 384.00 | -23.00 |

Highest mean on 2.0.0 — vg2. See the [complete replies](benchmark2).

## Audit

Within each size, input file, rotation, book schedule, tokenizer and training trace
hashes matched the control. The trace covers step, target count, learning rate
and phase. The runs do not preserve every packed token ID. Raw predictions
and normalized summaries are in [results](results) and the [control archive](../decoder033/results).
One seed does not measure variance across initializations.

[Vast.ai charges](results/cost.json) totaled USD 2.561 at 2026-12-29T21:11:06+00:00.
