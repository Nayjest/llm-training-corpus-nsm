# GEGLU on 0.33.0

**Use vg2.** Each size has equal weight. The choice uses the higher
mean count on the general chat benchmark, keeping vg1 in a tie. Concepts,
books and throughput are separate diagnostics. All runs used seed 0.

| Size | vg1 chat / 977 | GEGLU chat / 977 | Change | vg1 concepts / 882 | GEGLU concepts / 882 | Change |
|---|---:|---:|---:|---:|---:|---:|
| S | 354 | 382 | +28 | 161 | 164 | +3 |
| M | 395 | 406 | +11 | 186 | 198 | +12 |
| L | 426 | 435 | +9 | 233 | 219 | -14 |
| Mean | 391.67 | 407.67 | +16.00 | 193.33 | 193.67 | +0.33 |

The main score checks the first generated line using the project's scorer.
Concepts require an exact match after trimming whitespace. A single training
seed leaves uncertainty about how well a gain repeats across initializations.

## Changes on the same questions

Gains are questions answered correctly only by GEGLU. Losses are questions
answered correctly only by vg1. Wording and Ukrainian subsets can overlap.

| Size | Chat gained | Chat lost | Concepts gained | Concepts lost | Ukrainian change / 233 | New wording change / 240 |
|---|---:|---:|---:|---:|---:|---:|
| S | 126 | 98 | 49 | 46 | +16 | +1 |
| M | 114 | 103 | 66 | 54 | -1 | -6 |
| L | 105 | 96 | 58 | 72 | +6 | +0 |

## Skill breakdown

| Skill | Checks | vg1 S | GEGLU S | vg1 M | GEGLU M | vg1 L | GEGLU L | Mean change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| belief | 28 | 7 | 11 | 8 | 5 | 8 | 5 | -0.67 |
| calendar | 4 | 0 | 0 | 0 | 0 | 0 | 0 | +0.00 |
| chat | 120 | 59 | 61 | 63 | 72 | 72 | 76 | +5.00 |
| clock | 4 | 1 | 0 | 0 | 0 | 0 | 0 | -0.33 |
| count | 30 | 14 | 10 | 11 | 14 | 16 | 18 | +0.33 |
| figure | 4 | 1 | 2 | 2 | 0 | 1 | 1 | -0.33 |
| grounding | 66 | 19 | 26 | 21 | 28 | 25 | 29 | +6.00 |
| holiday | 10 | 6 | 7 | 8 | 7 | 7 | 7 | +0.00 |
| kinds | 12 | 5 | 6 | 4 | 7 | 7 | 8 | +1.67 |
| logic | 12 | 3 | 4 | 4 | 2 | 4 | 7 | +0.67 |
| measure | 12 | 4 | 6 | 3 | 4 | 11 | 6 | -0.67 |
| names | 12 | 6 | 4 | 4 | 3 | 11 | 9 | -1.67 |
| para_new | 240 | 82 | 83 | 92 | 86 | 84 | 84 | -1.67 |
| para_seen | 80 | 34 | 36 | 40 | 36 | 32 | 36 | +0.67 |
| people | 12 | 0 | 3 | 3 | 1 | 2 | 2 | +0.33 |
| plan | 44 | 13 | 14 | 13 | 17 | 18 | 15 | +0.67 |
| predict | 3 | 1 | 1 | 2 | 2 | 1 | 1 | +0.00 |
| program | 1 | 0 | 0 | 0 | 0 | 1 | 0 | -0.33 |
| relation | 19 | 6 | 3 | 4 | 5 | 4 | 6 | +0.00 |
| rules | 16 | 12 | 14 | 14 | 15 | 15 | 16 | +1.33 |
| science | 4 | 3 | 3 | 2 | 3 | 2 | 4 | +1.00 |
| sequence | 2 | 0 | 0 | 0 | 0 | 0 | 0 | +0.00 |
| space | 8 | 6 | 5 | 5 | 7 | 5 | 6 | +0.67 |
| symbolic_brackets | 4 | 4 | 4 | 4 | 4 | 4 | 4 | +0.00 |
| symbolic_calc | 12 | 4 | 7 | 8 | 8 | 8 | 8 | +1.00 |
| symbolic_numbers | 12 | 0 | 0 | 3 | 2 | 3 | 4 | +0.00 |
| symbolic_sequences | 12 | 1 | 4 | 4 | 2 | 4 | 4 | +0.33 |
| talk | 2 | 2 | 2 | 2 | 2 | 2 | 2 | +0.00 |
| tell | 8 | 7 | 6 | 7 | 6 | 8 | 7 | -1.00 |
| thread | 96 | 18 | 23 | 26 | 33 | 27 | 32 | +5.67 |
| time | 19 | 9 | 8 | 9 | 8 | 11 | 9 | -1.33 |
| translate | 40 | 8 | 9 | 8 | 8 | 14 | 11 | -0.67 |
| why | 20 | 16 | 15 | 17 | 15 | 15 | 15 | -1.00 |
| words | 9 | 3 | 5 | 4 | 4 | 4 | 3 | +0.33 |

## Language breakdown

| Language | Checks | vg1 S | GEGLU S | vg1 M | GEGLU M | vg1 L | GEGLU L | Mean change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| de | 16 | 2 | 3 | 5 | 4 | 4 | 5 | +0.33 |
| en | 258 | 110 | 109 | 106 | 111 | 126 | 123 | +0.33 |
| es | 225 | 85 | 84 | 94 | 97 | 87 | 87 | +0.67 |
| fr | 16 | 2 | 4 | 4 | 7 | 5 | 7 | +2.33 |
| pl | 229 | 71 | 82 | 85 | 87 | 94 | 97 | +5.33 |
| uk | 233 | 84 | 100 | 101 | 100 | 110 | 116 | +7.00 |

## Concept recall

The two split rows and the language rows each partition the same 882 prompts.

| Subset | Checks | vg1 S | GEGLU S | vg1 M | GEGLU M | vg1 L | GEGLU L |
|---|---:|---:|---:|---:|---:|---:|---:|
| probe | 215 | 27 | 33 | 34 | 32 | 40 | 39 |
| valid | 667 | 134 | 131 | 152 | 166 | 193 | 180 |
| de | 146 | 17 | 24 | 34 | 32 | 48 | 40 |
| en | 155 | 22 | 27 | 26 | 33 | 32 | 34 |
| es | 128 | 31 | 32 | 31 | 37 | 32 | 31 |
| fr | 139 | 29 | 21 | 27 | 27 | 33 | 32 |
| pl | 178 | 35 | 36 | 35 | 36 | 47 | 43 |
| uk | 136 | 27 | 24 | 33 | 33 | 41 | 39 |

## Book cognition v2

These are the trainer's final live scores for both arms. A separate reload
and evaluation can produce slightly different completions. Both orders
require correct content twice. Joint also requires both conditions of an
apply/reverse pair. Either a correct letter or the correct text can pass.

| Size | Decoder | Format / 540 | Content / 540 | Same letter / 270 | Both orders / 270 | Joint / 96 |
|---|---|---:|---:|---:|---:|---:|
| S | vg1 | 532 | 267 | 246 | 10 | 0 |
| S | vg2 | 536 | 258 | 245 | 6 | 0 |
| M | vg1 | 494 | 257 | 232 | 9 | 0 |
| M | vg2 | 482 | 255 | 235 | 8 | 0 |
| L | vg1 | 454 | 253 | 214 | 17 | 0 |
| L | vg2 | 524 | 261 | 232 | 13 | 0 |

## Training

Runs used different GPU rentals. The trainer's average targets per second
includes text and assistant targets. Timing cannot isolate an activation's
effect on throughput. Valid and probe measure exact answers in chat format.

| Size | Decoder | Parameters | GPU | Training seconds | Targets/s | Valid | Probe |
|---|---|---:|---|---:|---:|---:|---:|
| S | vg1 | 8,914,183 | NVIDIA GeForce RTX 3090 | 1321 | 329,223 | 76.41% | 71.15% |
| S | vg2 | 8,914,183 | NVIDIA GeForce RTX 3090 | 1367 | 318,233 | 75.96% | 70.84% |
| M | vg1 | 17,299,847 | NVIDIA GeForce RTX 3090 | 2190 | 198,655 | 81.05% | 75.44% |
| M | vg2 | 17,299,847 | NVIDIA GeForce RTX 3090 | 2490 | 174,653 | 81.24% | 75.28% |
| L | vg1 | 36,310,793 | NVIDIA GeForce RTX 3090 | 3540 | 122,868 | 84.59% | 77.42% |
| L | vg2 | 36,310,793 | NVIDIA GeForce RTX 3090 Ti | 3251 | 133,790 | 84.91% | 77.66% |

## Audit

All six runs used 29,784 text updates, 1,489 chat updates and 434,965,908
targets. Within each size, input file, access rotation, book schedule and
tokenizer hashes, parameter counts, normalized recipes, and the logged
steps, target counts and learning rates matched. The controls did not save
all packed token IDs, so the comparison cannot prove byte-level input identity.

The [evidence](results) includes the scored outputs and summaries for each model.
The checks re-score 5,862 chat answers, 5,292 concept answers and 3,240 book answers.

[Rental charges](results/cost.json) totaled USD 0.796 at 2026-12-29T18:19:20+00:00.
The control models were already trained.
