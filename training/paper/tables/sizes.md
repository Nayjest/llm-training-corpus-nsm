# How small a model can be

S made smaller, trained the same way (paper section 5.7). Final models; mean ± sd over seeds. A size passes if both its valid answers and its probe answers without what train never shows are at most 5 points below S's mean.

| model | params | of them, embedding | seeds | train min | valid bpc | valid answers | probe answers | probe, without what train never shows | bench | passes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| majority answer | — | — | — | — | — | 19.7% | 20.5% | 26.1% | 15.0% | — |
| qwen3-4xs | 0.74M | 71% | 1 | 10 | 0.169 | 66.5% | 48.1% | 61.2% | 34.5% | **no**: valid, probe |
| qwen3-3xs | 1.27M | 62% | 1 | 12 | 0.130 | 76.5% | 54.5% | 69.3% | 40.5% | **no**: valid, probe |
| qwen3-2xs | 2.33M | 45% | 3 | 19 ± 0 | 0.116 ± 0.000 | 81.1 ± 0.1% | 58.4 ± 0.4% | 74.3 ± 0.5% | 40.9 ± 1.4% | **no**: valid |
| qwen3-xs | 4.45M | 35% | 3 | 26 ± 0 | 0.110 ± 0.000 | 84.0 ± 0.8% | 61.4 ± 1.3% | 78.2 ± 1.7% | 45.6 ± 3.0% | yes |
| qwen3-s | 8.92M | 24% | 3 | 42 ± 0 | 0.107 ± 0.000 | 86.2 ± 0.8% | 62.2 ± 1.6% | 79.2 ± 2.0% | 48.2 ± 3.9% | yes |
| qwen3-m | 17.31M | 18% | 3 | 77 ± 25 | 0.105 ± 0.000 | 88.2 ± 0.8% | 65.1 ± 1.5% | 82.8 ± 1.9% | 49.1 ± 1.2% | yes |

Pass lines: valid at least 81.2%, probe without what train never shows at least 74.2% (the mean of S's seeds, less 5 points).

## Valid answers by record family

Mean over seeds; the families that lose most from S to the smaller sizes, on average, come first.

| family | answers | qwen3-4xs | qwen3-3xs | qwen3-2xs | qwen3-xs | qwen3-s | qwen3-m |
|---|---:|---:|---:|---:|---:|---:|---:|
| numbers | 246 | 12% | 20% | 46% | 67% | 80% | 84% |
| estimate | 198 | 5% | 9% | 21% | 38% | 56% | 68% |
| sequence | 216 | 11% | 15% | 17% | 29% | 54% | 60% |
| explain | 30 | 7% | 40% | 52% | 74% | 79% | 79% |
| story: quantifiers | 365 | 39% | 47% | 53% | 68% | 79% | 86% |
| figure | 192 | 23% | 72% | 85% | 91% | 93% | 93% |
| geography | 170 | 31% | 48% | 69% | 77% | 81% | 83% |
| program | 240 | 30% | 45% | 50% | 58% | 70% | 82% |
| story: counting | 920 | 49% | 58% | 72% | 82% | 89% | 94% |
| science | 70 | 37% | 64% | 69% | 81% | 86% | 89% |
| game | 279 | 33% | 44% | 52% | 61% | 70% | 75% |
| arithmetic | 343 | 9% | 9% | 19% | 28% | 38% | 47% |
| history | 198 | 25% | 39% | 56% | 60% | 67% | 74% |
| steps | 114 | 24% | 39% | 47% | 54% | 62% | 65% |
| story: shop | 175 | 66% | 74% | 86% | 94% | 98% | 99% |
| story: scenes | 382 | 52% | 70% | 80% | 84% | 88% | 90% |
| measure | 69 | 57% | 62% | 76% | 81% | 85% | 86% |
| mind | 120 | 26% | 39% | 46% | 54% | 55% | 59% |
| words | 183 | 34% | 45% | 45% | 52% | 56% | 57% |
| story: properties | 389 | 62% | 70% | 76% | 79% | 83% | 85% |
| story: space | 493 | 65% | 82% | 89% | 90% | 92% | 96% |
| story: routines | 376 | 70% | 88% | 93% | 94% | 97% | 97% |
| logic | 138 | 34% | 34% | 42% | 48% | 50% | 53% |
| story: motives | 367 | 69% | 86% | 92% | 94% | 94% | 94% |
| people | 338 | 20% | 25% | 28% | 30% | 34% | 38% |
| grid | 135 | 19% | 21% | 26% | 32% | 33% | 35% |
| story: naming | 227 | 53% | 74% | 76% | 77% | 78% | 78% |
| story: motion | 172 | 68% | 77% | 84% | 84% | 86% | 87% |
| story: ethics | 374 | 71% | 84% | 90% | 91% | 92% | 91% |
| story: animals | 182 | 69% | 88% | 92% | 93% | 93% | 93% |
| relation | 75 | 19% | 23% | 27% | 28% | 31% | 30% |
| story: exchange | 565 | 77% | 86% | 91% | 93% | 94% | 97% |
| story: effort | 334 | 73% | 83% | 87% | 88% | 90% | 89% |
| story: belief | 567 | 75% | 83% | 89% | 89% | 91% | 90% |
| story: choice | 358 | 70% | 84% | 89% | 90% | 90% | 90% |
| story: social | 361 | 71% | 88% | 92% | 92% | 93% | 93% |
| story: persistence | 526 | 81% | 85% | 87% | 91% | 92% | 95% |
| predict | 154 | 37% | 41% | 44% | 49% | 49% | 52% |
| story: places | 465 | 78% | 85% | 88% | 92% | 92% | 95% |
| story: couple | 721 | 82% | 91% | 96% | 97% | 97% | 97% |
| story: kinds | 460 | 71% | 75% | 79% | 80% | 82% | 91% |
| story: hearing | 309 | 74% | 83% | 89% | 88% | 89% | 90% |
| story: work | 532 | 77% | 87% | 89% | 90% | 91% | 91% |
| story: family | 546 | 74% | 85% | 89% | 89% | 89% | 89% |
| story: day | 462 | 77% | 85% | 89% | 89% | 89% | 90% |
| story: base | 656 | 83% | 90% | 92% | 94% | 94% | 95% |
| story: physics | 134 | 74% | 84% | 86% | 86% | 86% | 87% |
| story: life | 139 | 76% | 86% | 89% | 89% | 89% | 89% |
| story: goals | 131 | 81% | 85% | 89% | 89% | 90% | 92% |
| story: time | 358 | 85% | 92% | 92% | 95% | 95% | 97% |
| talk | 3178 | 85% | 97% | 98% | 99% | 99% | 99% |
| story: needs | 796 | 87% | 95% | 96% | 98% | 98% | 98% |
| story: holidays | 454 | 78% | 88% | 90% | 90% | 90% | 91% |
| story: ability | 220 | 87% | 90% | 95% | 95% | 95% | 96% |
| story: tasks | 199 | 77% | 85% | 86% | 88% | 88% | 88% |
| story: deal | 450 | 86% | 90% | 91% | 93% | 93% | 96% |
| story: rules | 621 | 89% | 93% | 93% | 95% | 95% | 96% |
| story: matter | 180 | 81% | 87% | 87% | 87% | 87% | 87% |
| story: weather | 369 | 88% | 91% | 93% | 93% | 93% | 93% |
| dictionary (uk) | 305 | 25% | 32% | 32% | 32% | 32% | 32% |
| calendar | 25 | 0% | 4% | 4% | 1% | 3% | 3% |
| clock | 31 | 10% | 10% | 4% | 5% | 8% | 4% |
