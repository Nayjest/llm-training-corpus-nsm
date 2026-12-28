# Value + Gated research on 0.25.0

The production decoder is the reference for all four studies. The work uses a
single shared cloud allocation. No study changes a production default.

| Study | Main comparison | Status |
| --- | --- | --- |
| [Architecture](architecture/README.md) | Selective access to the first layer, dynamic interpolation and no mixing | Prototype |
| [Intelligence](intelligence/README.md) | Counterfactual answer groups and retention | Prototype |
| [Performance](performance/README.md) | Joint QKV and gate projection, compilation and loss computation | Prototype |
| [Optimization](optimization/README.md) | Learning curves, Muon, rate, decay and weight averaging | Prototype |

## Short selection protocol

Compare S, M and L on the same release, languages, tokenizer, parameter ceiling and
packed batches within each size and seed. Preserve the C text recipe and compare early
validation accuracy and answer bits per character before the chat phase. Exclude warmup
windows from steady-state throughput. Report exact answers and training rate separately.
Run speed probes on the same device as their control. For paired questions, score the
entire group and check retention on unrelated examples.

A short screen can eliminate weak variants and select a candidate for a full run. It
cannot demonstrate a lasting improvement or measure the 30-epoch skills recipe. The
[previous study](../fast_study/value_results.md) illustrates the risk of early rankings
changing later. Compare each arm with the current default, weight sizes equally, and
report per-size regressions and missing runs.
