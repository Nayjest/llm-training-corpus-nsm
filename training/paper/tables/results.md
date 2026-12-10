# Results

Final models; mean ± standard deviation over seeds. Bits per character (bpc) and answers given exactly are means over the four languages; `train` is every 20th record of train.

| model | params | seeds | train min | train bpc | valid bpc | valid bpc text | valid bpc answers | probe bpc | train answers | valid answers | probe answers | bench |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gzip -9 | — | — | — | — | 1.644 | — | — | 1.617 | — | — | — | — |
| majority answer | — | — | — | — | — | — | — | — | — | 19.7% | 20.5% | 15.5% |
| qwen3-s | 8.9M | 2 | 42 ± 0 | 0.095 ± 0.000 | 0.107 ± 0.001 | 0.119 ± 0.000 | 0.037 ± 0.002 | 0.701 ± 0.032 | 89.1 ± 0.8% | 86.5 ± 0.9% | 62.6 ± 2.0% | 47.5 ± 2.9% |
| qwen3-m | 17.3M | 1 | 106 | 0.091 | 0.105 | 0.119 | 0.032 | 0.706 | 91.8% | 88.9% | 66.3% | 50.0% |
