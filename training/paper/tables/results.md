# Results

Final models; mean ± standard deviation over seeds. Bits per character (bpc) and answers given exactly are means over the four languages; `train` is every 20th record of train.

| model | params | seeds | train min | train bpc | valid bpc | valid bpc text | valid bpc answers | probe bpc | train answers | valid answers | probe answers | bench |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gzip -9 | — | — | — | — | 1.644 | — | — | 1.617 | — | — | — | — |
| majority answer | — | — | — | — | — | — | — | — | — | 19.7% | 20.5% | 15.5% |
| qwen3-4xs | 0.7M | 1 | 10 | 0.172 | 0.169 | 0.176 | 0.134 | 0.947 | 67.7% | 66.5% | 48.1% | 36.8% |
| qwen3-3xs | 1.3M | 1 | 12 | 0.130 | 0.130 | 0.140 | 0.077 | 0.840 | 78.7% | 76.5% | 54.5% | 43.2% |
| qwen3-2xs | 2.3M | 1 | 19 | 0.112 | 0.117 | 0.128 | 0.056 | 0.810 | 82.7% | 81.0% | 57.9% | 44.1% |
| qwen3-xs | 4.5M | 1 | 26 | 0.101 | 0.110 | 0.122 | 0.046 | 0.739 | 85.9% | 83.3% | 60.3% | 45.0% |
| qwen3-s | 8.9M | 3 | 42 ± 0 | 0.095 ± 0.000 | 0.107 ± 0.000 | 0.119 ± 0.000 | 0.038 ± 0.001 | 0.711 ± 0.028 | 89.0 ± 0.6% | 86.2 ± 0.8% | 62.2 ± 1.6% | 49.1 ± 3.4% |
| qwen3-s-nonames | 8.9M | 1 | 188 | 0.095 | 0.106 | 0.118 | 0.037 | 0.541 | 89.1% | 86.1% | 63.2% | 57.7% |
| qwen3-m | 17.3M | 3 | 77 ± 25 | 0.090 ± 0.000 | 0.105 ± 0.000 | 0.118 ± 0.000 | 0.033 ± 0.001 | 0.698 ± 0.008 | 91.3 ± 0.6% | 88.2 ± 0.8% | 65.1 ± 1.5% | 49.4 ± 1.0% |
