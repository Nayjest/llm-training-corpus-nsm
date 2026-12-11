# How small a model can be

S made smaller, trained the same way (paper section 5.7). Final models; mean ± sd over seeds. A size passes if both its valid answers and its probe answers without what train never shows are at most 5 points below S's mean.

| model | params | of them, embedding | seeds | train min | valid bpc | valid answers | probe answers | probe, without what train never shows | bench | passes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| majority answer | — | — | — | — | — | 19.7% | 20.5% | 26.1% | 15.5% | — |
| qwen3-4xs | 0.74M | 71% | 1 | 10 | 0.169 | 66.5% | 48.1% | 61.2% | 36.8% | **no**: valid, probe |
| qwen3-3xs | 1.27M | 62% | 1 | 12 | 0.130 | 76.5% | 54.5% | 69.3% | 43.2% | **no**: valid, probe |
| qwen3-2xs | 2.33M | 45% | 1 | 19 | 0.117 | 81.0% | 57.9% | 73.7% | 44.1% | **no**: valid, probe |
| qwen3-xs | 4.45M | 35% | 1 | 26 | 0.110 | 83.3% | 60.3% | 76.8% | 45.0% | yes |
| qwen3-s | 8.92M | 24% | 3 | 42 ± 0 | 0.107 ± 0.000 | 86.2 ± 0.8% | 62.2 ± 1.6% | 79.2 ± 2.0% | 49.1 ± 3.4% | yes |
| qwen3-m | 17.31M | 18% | 3 | 77 ± 25 | 0.105 ± 0.000 | 88.2 ± 0.8% | 65.1 ± 1.5% | 82.8 ± 1.9% | 49.4 ± 1.0% | yes |

Pass lines: valid at least 81.2%, probe without what train never shows at least 74.2% (the mean of S's seeds, less 5 points).
