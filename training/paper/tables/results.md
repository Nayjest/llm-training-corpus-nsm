# Results

Final models; mean ± standard deviation over seeds. Bits per character (bpc) and answers given exactly are means over the four languages; `train` is every 20th record of train.

| model | params | seeds | train min | train bpc | valid bpc | valid bpc text | valid bpc answers | probe bpc | train answers | valid answers | probe answers | bench |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gzip -9 | — | — | — | — | 1.644 | — | — | 1.617 | — | — | — | — |
| majority answer | — | — | — | — | — | — | — | — | — | 19.7% | 20.5% | 15.5% |
| qwen3-s | 8.9M | 1 | 42 | 0.095 | 0.107 | 0.120 | 0.038 | 0.679 | 88.5% | 85.9% | 61.2% | 45.5% |
