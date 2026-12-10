# Paired tests

McNemar's test on the same answers: between configurations with the same seed, then between the seeds of one configuration.

| a | seed | b | seed | split | only a right | only b right | p (exact) |
|---|---:|---|---:|---|---:|---:|---:|
| qwen3-s | 0 | qwen3-s-nonames | 0 | valid | 652 | 689 | 0.33 |
| qwen3-s | 0 | qwen3-s-nonames | 0 | probe | 178 | 289 | 3.2e-07 |
| qwen3-s | 0 | qwen3-m | 0 | valid | 394 | 1063 | 4e-71 |
| qwen3-s | 0 | qwen3-m | 0 | probe | 167 | 450 | 6.2e-31 |
| qwen3-s | 1 | qwen3-m | 1 | valid | 718 | 732 | 0.73 |
| qwen3-s | 1 | qwen3-m | 1 | probe | 305 | 274 | 0.21 |
| qwen3-s | 2 | qwen3-m | 2 | valid | 411 | 1004 | 1.7e-57 |
| qwen3-s | 2 | qwen3-m | 2 | probe | 160 | 384 | 2.9e-22 |
| qwen3-s-nonames | 0 | qwen3-m | 0 | valid | 445 | 1077 | 1.4e-60 |
| qwen3-s-nonames | 0 | qwen3-m | 0 | probe | 211 | 383 | 1.6e-12 |
| qwen3-s | 0 | qwen3-s | 1 | valid | 592 | 881 | 5.2e-14 |
| qwen3-s | 0 | qwen3-s | 1 | probe | 215 | 371 | 1.2e-10 |
| qwen3-s | 0 | qwen3-s | 2 | valid | 727 | 677 | 0.19 |
| qwen3-s | 0 | qwen3-s | 2 | probe | 234 | 247 | 0.58 |
| qwen3-s | 1 | qwen3-s | 2 | valid | 918 | 579 | 1.7e-18 |
| qwen3-s | 1 | qwen3-s | 2 | probe | 351 | 208 | 1.6e-09 |
| qwen3-m | 0 | qwen3-m | 1 | valid | 891 | 525 | 1.8e-22 |
| qwen3-m | 0 | qwen3-m | 1 | probe | 375 | 217 | 8.6e-11 |
| qwen3-m | 0 | qwen3-m | 2 | valid | 614 | 488 | 0.00016 |
| qwen3-m | 0 | qwen3-m | 2 | probe | 258 | 212 | 0.038 |
| qwen3-m | 1 | qwen3-m | 2 | valid | 562 | 802 | 8.7e-11 |
| qwen3-m | 1 | qwen3-m | 2 | probe | 209 | 321 | 1.3e-06 |
