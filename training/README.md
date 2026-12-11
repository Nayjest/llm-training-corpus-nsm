# training — small models trained on the corpus

Everything about training language models on [`datasets/`](../datasets/):
the code, the configs, every run's data and figures, and the sub-paper
that reports them ([paper/](paper/README.md)). It needs PyTorch and
transformers; the generator in `nsm/` never imports it.

```
pip install -r training/requirements.txt          # PyTorch for your CUDA first: pytorch.org
python -m training.tokenizer                       # bpe8k for the current dataset version
python -m training.tokenizer --no-names            # bpe8k-nonames: no person's name is a token
python -m training.train training/configs/qwen3-s.toml --seed 0
python -m training.train training/configs/qwen3-s.toml --smoke   # the whole pipeline in minutes
python -m training.baselines                       # gzip and the majority answer
python -m training.bench <run>                     # bench/ cases, asked of a run's final model
python -m training.swap_names [<run>]              # probe with held-out names swapped for seen ones
python -m training.report                          # figures and tables of every run
python -m training.publish <run>                   # its weights to the Hugging Face Hub
python -m training.ask <run>                       # load a model once, then ask it line by line
python -m training.names                           # can each run give back a name it never saw?
```

Commands run from the repository root; on Windows set
`PYTHONIOENCODING=utf-8` and `PYTHONPATH=.`. The Hugging Face token is
read from `training/.env` (`HF_TOKEN=…`), which git ignores.

## Layout

```
training/
  configs/            a model and its training, one TOML file each
  tokenizers/         bpe8k-d<version>/: tokenizer.json and what it was made from
  runs/
    index.jsonl       one line per finished run
    <run>/            <date>_<config>_d<dataset version>_s<seed>
      run.json        config, data and tokenizer with sha256, commit, machine, time, result
      metrics.jsonl   training rows and an evaluation per epoch
      samples/        greedy continuations of fixed prompts, per epoch
      eval/d<version>/  summary.json, answers.jsonl.gz, token_losses.npz, bench.jsonl
      figures/        drawn from the files above
    baselines/        gzip and the majority answer, evaluated as a run is
  paper/              the sub-paper, its figures/ and tables/
  checkpoints/        weights, never committed (git-ignored)
```

A run never changes after it ends, except for evaluations added later
(`eval/d<version>/` of another dataset version, `bench.jsonl`). Figures
and tables are drawn from the committed files, so `python -m
training.report` draws them all again.

## Runs

<!-- runs:start -->
| run | params | data | minutes | valid bpc | valid answers | probe answers | bench |
|---|---:|---|---:|---:|---:|---:|---:|
| [2026-12-10_qwen3-m_d0.1.0_s0](runs/2026-12-10_qwen3-m_d0.1.0_s0/) | 17.3M | 0.1.0 | 106 | 0.105 | 88.9% | 66.3% | 110/220 |
| [2026-12-10_qwen3-m_d0.1.0_s1](runs/2026-12-10_qwen3-m_d0.1.0_s1/) | 17.3M | 0.1.0 | 62 | 0.105 | 87.3% | 63.5% | 110/220 |
| [2026-12-10_qwen3-m_d0.1.0_s2](runs/2026-12-10_qwen3-m_d0.1.0_s2/) | 17.3M | 0.1.0 | 63 | 0.105 | 88.3% | 65.5% | 106/220 |
| [2026-12-10_qwen3-s-nonames_d0.1.0_s0](runs/2026-12-10_qwen3-s-nonames_d0.1.0_s0/) | 8.9M | 0.1.0 | 188 | 0.106 | 86.1% | 63.2% | 127/220 |
| [2026-12-10_qwen3-s_d0.1.0_s0](runs/2026-12-10_qwen3-s_d0.1.0_s0/) | 8.9M | 0.1.0 | 42 | 0.107 | 85.9% | 61.2% | 100/220 |
| [2026-12-10_qwen3-s_d0.1.0_s1](runs/2026-12-10_qwen3-s_d0.1.0_s1/) | 8.9M | 0.1.0 | 42 | 0.106 | 87.2% | 64.0% | 109/220 |
| [2026-12-10_qwen3-s_d0.1.0_s2](runs/2026-12-10_qwen3-s_d0.1.0_s2/) | 8.9M | 0.1.0 | 42 | 0.107 | 85.7% | 61.4% | 115/220 |
| [2026-12-11_qwen3-2xs_d0.1.0_s0](runs/2026-12-11_qwen3-2xs_d0.1.0_s0/) | 2.3M | 0.1.0 | 19 | 0.117 | 81.0% | 57.9% | 97/220 |
| [2026-12-11_qwen3-2xs_d0.1.0_s1](runs/2026-12-11_qwen3-2xs_d0.1.0_s1/) | 2.3M | 0.1.0 | 18 | 0.116 | 81.2% | 58.7% | 92/220 |
| [2026-12-11_qwen3-2xs_d0.1.0_s2](runs/2026-12-11_qwen3-2xs_d0.1.0_s2/) | 2.3M | 0.1.0 | 18 | 0.116 | 81.0% | 58.5% | 91/220 |
| [2026-12-11_qwen3-3xs_d0.1.0_s0](runs/2026-12-11_qwen3-3xs_d0.1.0_s0/) | 1.3M | 0.1.0 | 12 | 0.130 | 76.5% | 54.5% | 95/220 |
| [2026-12-11_qwen3-4xs_d0.1.0_s0](runs/2026-12-11_qwen3-4xs_d0.1.0_s0/) | 0.7M | 0.1.0 | 10 | 0.169 | 66.5% | 48.1% | 81/220 |
| [2026-12-11_qwen3-s_d0.2.0_s0](runs/2026-12-11_qwen3-s_d0.2.0_s0/) | 8.9M | 0.2.0 | 53 | 0.176 | 85.2% | 84.3% | 116/220 |
| [2026-12-11_qwen3-xs_d0.1.0_s0](runs/2026-12-11_qwen3-xs_d0.1.0_s0/) | 4.5M | 0.1.0 | 26 | 0.110 | 83.3% | 60.3% | 99/220 |
| [2026-12-11_qwen3-xs_d0.1.0_s1](runs/2026-12-11_qwen3-xs_d0.1.0_s1/) | 4.5M | 0.1.0 | 26 | 0.110 | 83.8% | 61.1% | 102/220 |
| [2026-12-11_qwen3-xs_d0.1.0_s2](runs/2026-12-11_qwen3-xs_d0.1.0_s2/) | 4.5M | 0.1.0 | 26 | 0.110 | 84.9% | 62.9% | 112/220 |
<!-- runs:end -->
