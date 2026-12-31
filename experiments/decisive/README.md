# The decisive-words pilot

Two data-level findings of the FAGI line, tried on the main model:
- **TOK:** the decisive words kept whole, one token each.
- **MORE:** four times the distinct one-word contrasts.

Each is set against T0, the main recipe with deterministic kernels, by the
composition probe's rule share. The plan, its rule, its power and its price are in
[PREREG.md](PREREG.md), sealed before any run. It is launched only once the owner
has approved it.

```bash
python -m experiments.prereg check experiments/decisive/PREREG.md     # line 1 is the hash of the rest
python -m experiments.decisive.splitcount                              # the split count, on the run's tokenizer
python -m training.cloud up experiments/decisive/smoke.yml             # first: the three arms end to end, about $0.10
python -m training.cloud up experiments/decisive/launch.yml            # 36 runs, capped at $13
python -m experiments.decisive.analyze --write                         # the verdict, by the rule
```

- `run.py` trains one seed's arms in turn, resuming any it lost, and benches each.
- `analyze.py` is the rule as written: the primary keys with Holm, then the guards.
- `splitcount.json` is the count of decisive words the 0.33.0 tokenizer splits.
