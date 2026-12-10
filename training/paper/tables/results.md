# Results

Final models; mean ± standard deviation over seeds. Bits per character (bpc) and answers given exactly are means over the four languages; `train` is every 20th record of train.

| model | params | seeds | train min | train bpc | valid bpc | valid bpc text | valid bpc answers | probe bpc | train answers | valid answers | probe answers | bench |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gzip -9 | — | — | — | — | 1.644 | — | — | 1.617 | — | — | — | — |
| majority answer | — | — | — | — | — | — | — | — | — | 19.7% | 20.5% | 15.5% |
| qwen3-s | 8.9M | 3 | 42 ± 0 | 0.095 ± 0.000 | 0.107 ± 0.000 | 0.119 ± 0.000 | 0.038 ± 0.001 | 0.711 ± 0.028 | 89.0 ± 0.6% | 86.2 ± 0.8% | 62.2 ± 1.6% | 49.1 ± 3.4% |
| qwen3-s-nonames | 8.9M | 1 | 188 | 0.095 | 0.106 | 0.118 | 0.037 | 0.541 | 89.1% | 86.1% | 63.2% | 57.7% |
| qwen3-m | 17.3M | 3 | 77 ± 25 | 0.090 ± 0.000 | 0.105 ± 0.000 | 0.118 ± 0.000 | 0.033 ± 0.001 | 0.698 ± 0.008 | 91.3 ± 0.6% | 88.2 ± 0.8% | 65.1 ± 1.5% | 49.4 ± 1.0% |
