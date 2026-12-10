# Probe by what is held out

Answers given exactly on `probe`, final models, mean ± sd over seeds. The group of a record is found in its text with the patterns of `nsm/release.py` (records.yaml keeps no tags): a held-out name first, then a held card's word, a held colour, a held scenario's thing; the rest are the held sums. A held-out name's answers are split by whether the answer is that name.

| held out | answers (four languages) | majority | qwen3-s | qwen3-s-nonames | qwen3-m |
|---|---:|---:|---:|---:|---:|
| scene | 428 | 13.8% | 90.7 ± 3.5% | 89.7% | 94.9 ± 4.2% |
| colour | 1854 | 25.1% | 74.9 ± 3.0% | 76.1% | 79.1 ± 2.2% |
| name: other answers | 1936 | 31.4% | 84.2 ± 0.5% | 86.8% | 86.2 ± 0.8% |
| name: the answer is the name | 1164 | 0.0% | 0.0 ± 0.0% | 0.0% | 0.0 ± 0.0% |
| arithmetic | 128 | 1.6% | 29.7 ± 6.2% | 18.8% | 47.7 ± 12.2% |
| word: other answers | 8 | 37.5% | 58.3 ± 7.2% | 50.0% | 54.2 ± 7.2% |
| word: its meaning | 24 | 0.0% | 0.0 ± 0.0% | 0.0% | 0.0 ± 0.0% |
| **all but name: the answer is the name and word: its meaning** (mean over languages) | 4354 | 26.1% | 79.2 ± 2.0% | 80.5% | 82.8 ± 1.9% |
