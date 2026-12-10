# Probe by what is held out

Answers given exactly on `probe`, final models, mean ± sd over seeds. The group of a record is found in its text with the patterns of `nsm/release.py` (records.yaml keeps no tags): a held-out name first, then a held card's word, a held colour, a held scenario's thing; the rest are the held sums. A held-out name's answers are split by whether the answer is that name.

| held out | answers (four languages) | majority | qwen3-s | qwen3-m |
|---|---:|---:|---:|---:|
| scene | 428 | 13.8% | 90.7 ± 3.5% | 94.9 ± 4.2% |
| colour | 1854 | 25.1% | 74.9 ± 3.0% | 79.1 ± 2.2% |
| name: other answers | 1936 | 31.4% | 84.2 ± 0.5% | 86.2 ± 0.8% |
| name: the answer is the name | 1164 | 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| arithmetic | 128 | 1.6% | 29.7 ± 6.2% | 47.7 ± 12.2% |
| word | 32 | 9.4% | 14.6 ± 1.8% | 13.5 ± 1.8% |
