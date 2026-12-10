# Held-out names swapped for seen ones

The probe records of English and Spanish that hold a held-out name (Robert, Emma, Pablo, Carmen), scored as they are (held) and with that name swapped for one train shows (swapped), by `python -m training.swap_names`; answers given exactly, mean ± sd over seeds.

| answers | n | qwen3-s: held | qwen3-s: swapped | qwen3-s-nonames: held | qwen3-s-nonames: swapped | qwen3-m: held | qwen3-m: swapped |
|---|---:|---:|---:|---:|---:|---:|---:|
| the answer is the name | 580 | 0.0 ± 0.0% | 96.2 ± 0.2% | 0.0% | 96.2% | 0.0 ± 0.0% | 96.6 ± 0.3% |
| other answers | 971 | 83.9 ± 0.1% | 88.4 ± 2.3% | 86.4% | 87.1% | 86.6 ± 0.7% | 91.0 ± 2.1% |
