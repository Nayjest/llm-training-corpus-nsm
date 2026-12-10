# Names: can a model give back a name it never saw?

Written by `python -m training.names`. The story, in each language: a person had a book and gave it to a woman; the question asks who gave it, and the answer is the person's name. A name of another language is in `train` only in that language's texts; a held-out name is never in `train`; an invented one is in no text. Answers given exactly by greedy decoding, and the mean probability of the right answer, mean over the seeds of each configuration.

## Tokens per name

| tokenizer | language | its names: tokens each | held-out names: tokens each |
|---|---|---:|---:|
| bpe8k-d0.1.0 | en | 1–1 (mean 1.0) | 4, 2 |
| bpe8k-d0.1.0 | es | 1–1 (mean 1.0) | 3, 3 |
| bpe8k-d0.1.0 | pl | 1–1 (mean 1.0) | 3, 2 |
| bpe8k-d0.1.0 | uk | 1–1 (mean 1.0) | 4, 4 |
| bpe8k-nonames-d0.1.0 | en | 2–6 (mean 3.5) | 4, 3 |
| bpe8k-nonames-d0.1.0 | es | 2–5 (mean 3.3) | 3, 3 |
| bpe8k-nonames-d0.1.0 | pl | 2–6 (mean 3.6) | 3, 2 |
| bpe8k-nonames-d0.1.0 | uk | 2–7 (mean 3.7) | 4, 4 |

## Answers

| giver | tests (four languages) | qwen3-m | qwen3-s |
|---|---:|---:|---:|
| a name of this language | 40 | 100% (p 1.00) | 100% (p 1.00) |
| a name of another language | 36 | 84% (p 0.84) | 92% (p 0.86) |
| a held-out name | 32 | 0% (p 0.00) | 0% (p 0.00) |
| an invented name | 12 | 0% (p 0.00) | 0% (p 0.00) |
