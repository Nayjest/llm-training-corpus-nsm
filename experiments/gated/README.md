# Which changes improve Value + Gated?

[Results by size](results.md) · [Raw 0.25.0 measurements](results) · [Six-language replication](results026) · [Compiled training](compiled026)

**Keep Value + Gated as the single default.** The short six-language screen
selects SAT with a 20% higher AdamW learning rate for a full comparison.
The results describe learning early in the text phase. They leave the final
chat benchmark and skill retention open.

| Question | Observed result | Decision |
| --- | --- | --- |
| Which architecture leads? | On 0.26.0, SAT at 1.2× LR reached 31.06% exact against 28.01% for the default. The paired improvement was 2.47 pp at S, 2.76 at M and 3.92 at L. | Advance this combination to confirmation. It won 8 of 9 pairs and cost 1.9% of throughput. |
| How much did SAT add? | Against the higher-rate control SAT added 1.09 pp, winning 7 of 9. The worst pair fell 1.88 pp. Dynamic interpolation won all nine pairs against the stock model on each release, at a 2.3–2.4% throughput cost. | Keep the rate-matched control. Require recovery of the speed penalty and a final quality win for a change of default. |
| Which optimizer change helps? | Increasing AdamW from 0.001 to 0.0012 won 9 of 9 on each release (+1.81 pp, +1.96 pp) at essentially unchanged throughput. The Muon hybrid gained 1.68 pp on 0.25.0 and cost 11.6% of throughput. | Prioritize the rate. Stop this Muon variant. The sampled EMA regressed on S on 0.26.0. |
| Does contrast improve reasoning? | Across nine prefixes the baseline, ordinary and contrastive refinements passed 198.78, 196.00 and 192.44 checks out of 925 on average. No arm got a whole held-out trio right. | Drop this loss at this stage. More correct negative answers coexisted with worse performance on the other checks. |
| Which implementation is faster? | Compiling just the decoder improved warmed training throughput by 34.9%, 33.7% and 33.6% at S, M and L on 0.25.0. Peak allocated memory fell 18.3–23.2%. Fusion added little. Chunking saved memory but slowed all three sizes. | Prioritize compilation for long runs. Keep eager execution in short tests. |

**Compilation pays back slowly.** The independent 0.26.0 training pairs
gained 34.2% throughput after warm-up with a mean exact accuracy change of
+0.01 pp. Including compilation, 600 updates took 29.3% longer on average.
Estimated median break-even was 1,872 steps at S, 1,497 at M and 651 at L.
These estimates assume the measured step times persist. The [cost table](results.md#cost)
includes retries and all five launches.

### Next experiment

Use the same full recipe, tokenizer, parameter ceiling and three paired seeds
at S, M and L. Compare the default, the rate increase alone and SAT at the
higher rate. Measure compilation on the default separately before combining
it with architecture changes. Include cold setup, final exact chat, held-out
answer BPC, the benchmark by skill, training time and time to the same fixed
quality threshold. Use one decision across sizes. The 0.23.0 archive shows
why the full run matters. The M lead over Packed at epoch one reversed by
the end of chat tuning.

## Protocol

- **Architecture.** Compare [three ways of using first-layer values](architecture/README.md)
  with the production `gated` model and the historical packed Qwen3 (`legacy`).
  Keep the output gate for all three variants. Charge new matrices to the final
  feed-forward width and enforce the Qwen3 parameter ceiling separately at each size.
- **Optimization.** Test [Muon on projection matrices, and a 20% higher AdamW rate](optimization/README.md)
  separately. Evaluate an EMA of the control at 30-step window boundaries with
  decay `0.99 ** 30`. This is a sampled average. No averaging work enters timing.
- **Logic.** Recreate the control on matching packed data. Export it once per size
  and seed, reload twice and compare [two equal 96-step refinements](intelligence/README.md).
  The loss changes. Data, supervised targets and candidate-token counts stay fixed.
  Use the 192 held-out trios and every one of the 925 four-language bench checks
  with a 32-token generation cap. The three translations of a semantic key beyond
  its original language are correlated. The same test items recur across seeds.
- **Speed.** Measure [projection fusion, chunked cross-entropy, Inductor and fusion with Inductor](performance/README.md)
  in BF16 autocast on the same GPU per size. Each of four paired repeats starts
  from identical weights and packed rows. Reverse the order on alternate repeats.
  Exclude one cold and six warm-up steps before timing 40 updates. The dedicated
  speed probe samples train records independently of the training-prefix study.

### Training comparisons

Use the first 600 updates of the respective S/M/L C text recipes, three seeds
(0, 1, 2), 32 sequences of length 512 per step and 200 warm-up steps. The first
screen uses en, es, pl and uk on 0.25.0. During the study the project moved to
0.26.0 with de and fr added. Freeze the first run. On the new release repeat
the two selective Value variants and the higher rate, try the exploratory SAT
and higher-rate combination, and measure compilation in a separate paired run.
Never pool scores or speed ratios across releases. Each release has its own BPE.

Each job packs once and rotates the execution order every 30 updates.
For training speed, count non-padding targets starting in the second window.
The compiled comparison also includes the entire first window in its elapsed
training time. Each job runs in a separate process. On reused machines,
Inductor may find previously compiled kernels in its disk cache. Data preparation,
validation and export are outside the timed windows. This measures training
updates, excluding the cost of the full pipeline.

At steps 300 and 600, score all-token exact answers in the chat layout with
`training.evaluate`, averaging the four or six language scores equally.
Draw 512 fixed validation records per language before length filtering. The
raw files include retained counts, release hashes, packed tensor digest,
tokenizer digest, parameter counts, source commit and per-window losses and
times. Compare each variant to its own control. Average the three seed
differences per size and give all sizes equal weight. A positive accuracy
delta is in percentage points. A negative BPC delta means fewer bits per answer
character. Wins are descriptive counts and do not imply significance.

These prefixes end before learning-rate decay, chat tuning and the skills
curriculum. They cannot establish final accuracy, skill mastery or the effect
of replacing ten epochs with seven or eight. The [historical curves](optimization/README.md)
show why a first-epoch lead needs confirmation.

## Reproduction

Regenerate and verify the tables from the committed JSON and JSONL files
without a GPU, network access or model weights.

```sh
python -m experiments.gated.analyze
python -m experiments.gated.analyze --check
python -m unittest discover -s experiments/gated -p 'test_*.py'
```

For a new paid run use a clean checkout at the corresponding commit, with
no earlier output directories. Run each manifest separately. Command jobs
need the release tokenizer locally before packaging. The 0.25.0 tokenizer is
tracked. For 0.26.0 the following command builds the six-language BPE if absent.

```sh
python -c "from experiments.gated.screen import recipe, tokenizer; tokenizer.for_config(recipe('s'), '0.26.0')"
```

| Study | Code revision | Manifest | Launcher |
| --- | --- | --- | --- |
| First screen | `fb6eb892` | [screen.yml](screen.yml) | `python -m training.cloud up experiments/gated/screen.yml` |
| Refinement and timing | `71add3d4` | [probes.yml](probes.yml) | `python -m experiments.gated.cloud up experiments/gated/probes.yml` |
| S/M timing retry | `842b98bd` | [realign.yml](realign.yml) | `python -m training.cloud up experiments/gated/realign.yml` |
| Six-language screen | `26db6ca8` | [six.yml](six.yml) | `python -m training.cloud up experiments/gated/six.yml` |
| Compiled quality and timing | `9c8c1ba9` | [compiled.yml](compiled.yml) | `python -m training.cloud up experiments/gated/compiled.yml` |

The refinement launcher adds `bench/run.py` and `bench/cases` to the remote
archive. The original S/M timing runs failed during the fused projection
test with CUDA alignment errors. The affected directories contain only the
first control row. The `-fixed` runs repeat the whole comparison, including
the control. L has aligned rows already. No partial comparison enters the tables.
