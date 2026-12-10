# Small language models on the NSM corpus: a first training run

*A sub-paper of the corpus paper. Sections 1–4 were written and
committed before any model was trained (pre-registration, 2026-12-10);
section 5 reports what came out, and changes nothing above it. A change
made to the plan after a run started is listed in section 5 with its
reason.*

## 1. Question

Can a model of a few million parameters, trained only on this corpus,
learn its language and answer its questions: keep track of who has
what, where a thing is, and what someone believes, from the text alone?
And how much does doubling the model help?

This is the baseline for every later comparison: other architectures
(a Qwen4-style hybrid next), other dataset versions and other sizes are
measured against it, on the same evaluation.

## 2. Hypotheses and success criteria

Fixed before training. "Final" is the model after the last epoch; the
best epoch by valid loss is reported too, but is not what is judged.

**Criteria.** A model works if it meets 1–3. Criterion 4 is the test of
what the corpus is meant to teach, and may fail.

1. **It learns the corpus.** In every language, its bits per character
   on `valid` are at most half of what `gzip -9` gets on the same file
   (en 1.557, es 1.518, pl 1.573, uk 1.927), and at most 10% above its
   bits per character on a sample of `train` (every 20th record): it
   learned, not memorized.
2. **It writes valid text.** Of the words in its greedy continuations of
   ten fixed story openings per language, at most 1% are words `train`
   never shows; and at least 9 of 10 continuations per language read as
   grammatical, in the corpus's style, to the author.
3. **It answers what it read.** At least 80% of the answers of `valid`,
   averaged over the languages, are given exactly; and in every language
   more than the majority baseline gives (the most common answer to
   questions that begin with the same two words, counted on `train`).
4. **It carries over.** On `bench/` (texts no dataset holds), it passes
   more questions than the majority baseline in every language; and its
   answer accuracy on `probe` (combinations, words and names `train`
   never shows) is within 10 points of `valid`.

**Hypotheses.**

- H1. Both sizes meet criteria 1–3.
- H2. M gives more answers of `valid` right than S (paired, exact
  McNemar test on the answers, p < 0.05, seed 0).
- H3 (exploratory). Accuracy on `probe` is lower than on `valid`, and
  the gap is largest for the held-out names and words.

## 3. Setup

**Data.** Datasets version 0.1.0 (git tag `datasets-v0.1.0`, the sha256
of every file in `datasets/stats.json`): English, Spanish, Polish and
Ukrainian together, every record of `train`. A record longer than the
512-token context with its separators is dropped: 223 records, the
`figure` dot pictures of about 10,000 tokens each, 10% of all tokens.
The same filter applies to `valid` and `probe`.

**Tokenizer.** Byte-level BPE with 8,192 tokens, trained on `train` of
the four languages only (`training/tokenizers/bpe8k-d0.1.0/`), so the
words held out for `probe` stay unseen yet encodable. `<|endoftext|>`
stands between records.

**Models.** A Qwen3-style decoder (transformers' `Qwen3ForCausalLM`,
randomly initialised): pre-norm RMSNorm, QK-norm, rotary positions,
SwiGLU, no biases, tied embeddings, full multi-head attention, context
512.

| | width | layers | heads | FFN | parameters | of them embedding |
|---|---:|---:|---:|---:|---:|---:|
| S | 256 | 8 | 4 | 768 | 8.9M | 2.1M |
| M | 384 | 8 | 6 | 1024 | 17.3M | 3.1M |

**Training.** Each sequence starts with `<|endoftext|>` and holds whole
records in a shuffled order, a new order each epoch; the rest is padding
outside the loss. AdamW (β 0.9, 0.95; weight decay 0.1 on matrices),
learning rate 1e-3, 200 steps of warm-up, constant, then a linear decay
to 0 over the last 20% of steps; 32 sequences of 512 tokens a step,
gradient clipping at 1, bf16 autocast, 10 epochs. Seed 0 for both sizes
first; then seeds 1 and 2.

**Compute.** One laptop GPU (NVIDIA RTX A2000, 8 GB), Windows, PyTorch
2.13, transformers 5.14. Every run's `run.json` records the exact
versions, the commit and the time taken.

## 4. Evaluation

On `valid`, `probe` and every 20th record of `train`, in each language:

- **Bits per character**, in all and split into the text and the
  answers. An answer is a line "< …" after its "<", with the line break
  or the record's end that closes it. Characters are counted the same
  way as the bits, so the parts add up.
- **Answers given exactly.** An answer is right when, at each of its
  tokens and its close, the most likely next token is the true one:
  exactly the line greedy decoding writes after "<", given the record
  up to there.
- **Per record type**, the answers right, summed over languages.
- **Samples**: the greedy continuation of the first sentence of ten
  stories of `valid` per language, one per scenario, after each epoch;
  the words `train` never shows are counted.
- **bench**: each case of `bench/cases/` asked as `bench/run.py` asks it
  (the text, "> question", "<"; greedy; the first line), scored by the
  bench's own rules.
- **Baselines**: `gzip -9` of each file, and the majority answer by the
  first two words of the question (from `train`) for `valid`, `probe`
  and `bench`.

Every answer of the final model is kept with its result and bits
(`eval/d0.1.0/answers.jsonl.gz`), and the loss of every token
(`token_losses.npz`), so models can be compared item by item later, by
McNemar's test on answers and paired differences on bits. Seeds give
the spread; a difference smaller than the spread over seeds is not
claimed.

## 5. Results

*To be written after the runs.*

## 6. Reproducing

```
python -m training.tokenizer
python -m training.train training/configs/qwen3-s.toml --seed 0
python -m training.train training/configs/qwen3-m.toml --seed 0
python -m training.baselines
python -m training.bench <run>
python -m training.report
```

The weights of every run are on the Hugging Face Hub (private for now):
`Nayjest/nsm-lm`, one folder per run; the dataset version is
`Nayjest/nsm-corpus` at revision `v0.1.0`.
