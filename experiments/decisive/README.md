# The decisive-words pilot

Two data-level findings of the FAGI line, and its decision weight, tried on the main
model:
- **TOK:** the decisive words kept whole, one token each.
- **MORE:** four times the distinct one-word contrasts.
- **DW:** the decision weight, on for the whole run, at 64.

TOK and MORE are set against T0 by the composition probe's rule share (seeds 0–11),
and DW by grounding + belief (seeds 0–23). T0 is the main recipe with deterministic
kernels. The plan, its rule, its power and its price are in
[PREREG.md](PREREG.md), sealed before any run. It is launched only once the owner
has approved it.

```bash
python -m experiments.prereg check experiments/decisive/PREREG.md     # line 1 is the hash of the rest
python -m experiments.decisive.splitcount                              # the split count, on the run's tokenizer
python -m training.cloud up experiments/decisive/smoke.yml             # first: the four arms end to end, about $0.15
python -m training.cloud up experiments/decisive/launch.yml            # 72 runs, capped at $24
python -m experiments.decisive.analyze --write                         # the verdict, by the rule
```

- `run.py` trains one seed's arms in turn, resuming any it lost, and benches each.
- `analyze.py` is the rule as written: family A's keys with Holm, family B's alone, then the guards.
- `DEVIATIONS.md` lists what changed after a seal, and why.
- `splitcount.json` is the count of decisive words the 0.33.0 tokenizer splits.
