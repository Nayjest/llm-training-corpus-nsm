# training — small models trained on the corpus

Everything about training language models on [`datasets/`](../datasets/):
the code, the configs, every run's data and figures, and the sub-paper
that reports them ([paper/](paper/README.md)). It needs PyTorch and
transformers; the generator in `nsm/` never imports it.

```
pip install -r training/requirements.txt          # PyTorch for your CUDA first: pytorch.org
python -m training.tokenizer                       # bpe8k-…-digits for the current dataset version
python -m training.tokenizer --no-names            # bpe8k-nonames: no person's name is a token
python -m training.check_digits                    # no config and no tokenizer glues digits
python -m training.train training/configs/s.toml --seed 0
python -m training.train training/configs/s.toml --smoke   # the whole pipeline in minutes
python -m training.cloud up                        # the runs of training/cloud.yml on rented GPUs
python -m training.baselines                       # gzip and the majority answer
python -m training.bench <run>                     # bench/ cases, asked of a run's final model
python -m training.swap_names [<run>]              # probe with held-out names swapped for seen ones
python -m training.report                          # figures and tables of every run
python -m training.publish <run>                   # its weights to the Hugging Face Hub
python -m training.ask <run>                       # load a model once, then ask it line by line
python -m training.chat <run>                      # talk to a trained model, in messages
python -m training.chat_phase <run>                # a chat phase on top of a finished run: it chats
python -m training.bench <run> --chat              # bench/ cases in the chat template, turns' ends counted
python -m training.names                           # can each run give back a name it never saw?
python -m training.forms qwen3-l-c-e10 d0.24.0     # answers right by the form a story is laid out in
python -m training.structured l-c-e10 d0.36.0      # structured records right by family, kind, format, held group
python -m training.extend <run> --records 1000     # a run trained further on fresh structured records
python -m training.extend <run> --sweep            # 250 … 4,000 records a language, one point a process
```

For a small matched comparison, run `training.train` with
[`4xs.toml`](configs/4xs.toml) and
[`4xs-scale4.toml`](configs/experiments/readout/4xs-scale4.toml) on the same seed.
The second multiplies the final normalized hidden state by four during
training. Use `--legacy-qwen3` for the original decoder. See the
[pilot and limits](../experiments/readout/README.md).

Every recipe trains on every language of the release, six since datasets
0.19.0 (`[data] languages`); `training.test_languages` fails on a recipe
that lists fewer. Runs before #486 were mostly trained on four (en,
es, pl, uk) and compare with six-language runs only roughly.

Standard training includes [contrast families](#contrast-families)
automatically, including the main `s` command above and the
S, M, L and 2XL ten-epoch chat recipes. The trainer generates these chats
during packing. The release's `train.txt` alone gives the fixed corpus.

`s` is the main model: the corpus's text for 30 epochs with the
79 skills of `nsm.core.symbolic` on top, 128,000 records each, under a
strict mastery gate, in digits and in words. The previous Qwen3 run
passed 69 of 79 skills in about 77,500 steps over 2.3 hours on an RTX
3090 ([skills-over-text.md](skills-over-text.md), F27 of
[experiments/](../experiments/README.md)). `s-plain` uses the
[paper](paper/README.md)'s ten-epoch text recipe without skills.

Runs can also be trained on rented GPUs at vast.ai: 3090s and 4090s on
demand, the cheapest per unit of work, running in about 90 s, with a
local dashboard and the results brought home where a local run puts
them. See [cloud/](cloud/README.md); the keys go in `training/.env`
([.env.example](.env.example)).
A run that was stopped goes on from its last saved step with `--resume`.
A run id names the recipe and the decoder's version, not the rest of the
code: see [Run ids](#run-ids) before training a recipe that another run
trained the same day.

Training is not bit-reproducible by default: two runs of one config and
seed may differ, because GPU kernels can add in another order each time.
`--deterministic`, or `[train] deterministic = true`, makes a repeat give
the same weights, at about 1.1× the step time. Use it to pair arms on the
same seeds, to let one control serve later arms, and to reproduce or debug
a run: see [Deterministic runs](#deterministic-runs).

Commands run from the repository root; on Windows set
`PYTHONIOENCODING=utf-8` and `PYTHONPATH=.`. The Hugging Face token is
read from `training/.env` (`HF_TOKEN=…`), which git ignores.

## Value + Gated Attention

New runs from 4XS through 2XL use **[Value + Gated Attention v9](#vg9)**, locally and
in the cloud. The config name identifies the recipe. Check `config.model.arch`,
`config.model.arch_version` and `config.model.backend` in `run.json` for the
decoder, version and layout.

```sh
python -m training.train training/configs/s-c-e10.toml
python -m training.train training/configs/s-c-e10.toml --resume
python -m training.train training/configs/s-c-e10.toml --legacy-vg8.1 --resume
python -m training.train training/configs/s-c-e10.toml --legacy-qwen3
```

[The decoder](value_gated.py) uses packed QKV and GEGLU projections,
trainable Q/K gains, rotary positions and tied embeddings. In each layer
after the first, a learned scalar initialized to 0.5 mixes local values
with the first layer's values before attention. Each attention head's
output is multiplied by `2 * sigmoid(W x)` using the normalized input.
Zero gate weights give unit gain at initialization. The gates and mixing
scalars count against the parameter budget.

The choice prioritizes mean chat accuracy and benchmark passes across S,
M and L. In the [0.23.0 study](../experiments/fast_study/value_results.md)
Gated gained 0.66 percentage points and 9.8 of 881 checks on average
against packed Qwen3. It lost six checks at S and 0.40 points of chat
accuracy at M. Throughput over steps 21–100 fell 5.7%. Those were ten
text epochs plus chat. The longer skills recipe needs separate evaluation.

### Wider decoder and late averaging in vg3

The [0.35.0 comparison](../experiments/confirm_sat/README.md#decoder-and-chat-training-on-0350)
selected the same recipe for every size. The TOML dimensions specify a
parameter budget and reference proportions. [The builder](model.py)
adds one attention head and chooses a depth one layer above the nearest
match at the original FFN expansion ratio, with a minimum of two layers.
It distributes the remaining budget across FFNs in groups of eight
channels. At 4XS the embedding alone would exceed the budget at the
old head dimension, so each head uses 24 channels. Only S, M and L
were trained for this comparison.

| Size | Width | Heads | Layers | FFN channels by layer | Parameters |
|---|---:|---:|---:|---|---:|
| S | 320 | 5 | 6 | 656, then 664 × 5 | 8,910,533 |
| M | 448 | 7 | 7 | 848 × 7 | 17,297,286 |
| L | 576 | 9 | 9 | 1256, 1256, 1264, 1256, 1264, 1256, 1264, 1256, 1264 | 36,309,896 |

`decoder_shape` in `run.json` records the effective dimensions. Each
export includes `ffn_widths` in its model config. Old exports without
that field retain their original widths and narrower final FFN.

After chat update `floor(target / 2)`, copy the trainable parameters.
After every remaining update, move the copy 1% toward the current weights.
AdamW continues on the live weights. The final export and evaluation use
the exponential moving average (EMA). One-step and text-only runs have
no averaging. Resuming the main run replays chat from the last text
checkpoint. The text phase's best weights stay unchanged. No extra
parameters or averaging are needed for inference.

### vg3.1: decisive words kept whole

vg3.1 is vg3's network, the same weights, shapes and forward pass, reading a
tokenizer that keeps each decisive word one token. A decisive word is the word where a
contrast answer parts from the answer a shortcut would give («Аккра» against «Луанда»,
"drawer" against "box"), or a value pretend turns. There are 521 of them in the six
languages, pinned with their language in [`decisive_words.tsv`](decisive_words.tsv). They
were drawn once from the generator's answer marks (#511) on the code of datasets 0.35.0. No
person's name is among them. The release's tokenizer of 0.36.0 splits 387 of them, and the
new one splits none:

| text | vg3's tokenizer | vg3.1's tokenizer |
|---|---|---|
| ` Печиво` | ` П` `е` `чи` `во` | ` Печиво` |
| ` Cookies` | ` Co` `ok` `ies` | ` Cookies` |
| ` Аккра` | ` А` `к` `к` `ра` | ` Аккра` |
| ` drawer` | ` d` `ra` `wer` | ` drawer` |
| ` Paul` | ` Paul` | ` Paul` |
| ` Павло` | ` П` `ав` `ло` | ` П` `ав` `ло` |
| ` 2048` | ` ` `2` `0` `4` `8` | ` ` `2` `0` `4` `8` |

- **How it is made:** the same byte-level BPE of 8,192 tokens, its merges learnt from
  train with each decisive word 50,000 more times (`tokenizer.WHOLE_TIMES`). It is refused
  unless each of them is then one token. A word the pre-tokenizer parts at a hyphen or an
  apostrophe is whole when each part is one token. Digits stay split as before
  ([Digits](#digits)); `python -m training.check_digits` checks it. It takes about 20
  seconds, for any dataset a run reads. Its name says `-whole`, as in
  `bpe8k-de-en-es-fr-pl-uk-whole-d0.36.0-chat-digits`. Its `meta.json` notes how many words
  it keeps, how often each was added, and the sha256 of the list.
- **Why:** in the [pre-release ablation](../experiments/decisive_prerelease/README.md#the-ablation)
  at L, seed 0, on 0.35.0 and vg2.1, this tokenizer alone scored 975 of 2,098 chat
  checks against the release's 938: +37 (+1.8 pp), with 275 checks gained and 238 lost
  (McNemar p 0.11).
  - By case, 170 cases gained and 146 lost (+24).
  - Valid fell 1.3 pp, inside its bound of ±1.4. Probe rose 0.1 pp.
  - That is one seed, at L only. The gain is inside the bench's noise bound of ±61, and it
    was not measured alone at S or M.
- **What it costs:** 1.3% more tokens on 0.36.0's train records (0.9% in English, 1.6% in
  Polish), so about as many more steps for the same epochs. The 0.35.0 L run took 1.7% more
  steps. Its time against the release's, 3,991 against 3,833 seconds on two RTX 3090
  machines, is within what the hosts differ by.
- **To turn it off:** say `whole = false` under `[data]`. The decoder version stays the same and its
  `run.json` names the tokenizer it read. `--legacy-vg3` (`legacy_vg3: true` on a
  [cloud row](cloud/README.md)) trains vg3 itself, with its tokenizer and its `-vg3` id.
  `whole = true` gives an older decoder the whole words.
- **Old runs keep theirs.** A run reads the tokenizer its `run.json` names, in
  `training.bench`, `training.chat_phase` and `training.extend`. `--legacy-vg3 --resume`
  goes on with an unfinished vg3 run. Plain `--resume` starts a vg9 run beside it, under
  its own id. A tokenizer pinned by `[books] tokenizer_version` stays the one it names,
  whole only with `whole = true`.
- **A changed list** makes another tokenizer under the same name: give it a name of its
  own first.

### vg4

**vg4 uses one recurrent layer in the middle of the Value + Gated decoder.**
The [S/M/L comparison on 0.36.0](../experiments/confirm_sat/README.md#four-decoder-candidates-on-0360)
selected this change by mean chat passes. The matched text training test measured
10.5% fewer targets per second on average. Smaller sizes inherit the same design
without a separate benchmark.

In zero-based layer `num_hidden_layers // 2` the [Gated DeltaNet-2
rule](https://arxiv.org/abs/2605.22791) replaces softmax attention. For each
token, each head decays its memory, erases part of the old value at the
current key and writes part of the new one. Separate gates control those
two amounts. The query then reads the updated memory. This adaptation
keeps rotary positions, first-layer Value mixing and the output gate.

The [decoder](value_gated.py) normalizes queries and keys to unit length
in the recurrent layer. It uses a triangular solve in FP32 for 64-token
chunks and a single update for one-token decoding. That layer caches
a fixed-size matrix per head. The other layers keep their usual KV caches.

[Initialization](model.py) starts from vg3.1. At S, M and L, removing 64 GEGLU
channels from the middle layer frees exactly the weights for a rank-48
projection to the three gates. Its FFN widths are 600, 784 and 1,200 respectively.
For narrower FFNs the builder removes at most half the channels, in multiples
of eight, and uses three quarters of that number for the rank.
`decoder_shape` records `delta_layer` and `delta_rank`. Old exports omit
`delta_rank` and use full attention throughout. The tokenizer, optimizer,
fused GEGLU and late chat averaging follow vg3.1.

Use `--legacy-vg3.1` for the previous network. A previously exported model
loads according to its own config. For vg4, load with the updated reader or
the code included in the export.

### vg4.1

**vg4.1 trains the [vg4](#vg4) network with a faster text loss.** Parameter
shapes, initialization, tokenizer, chat, validation, generation and export
stay the same. Training can diverge through rounding. Keep the revision and
the backends fixed when comparing datasets.

After selecting supervised positions, the [Triton kernel](fused_text_ce.py)
computes the mean cross-entropy in FP32. It saves the row maxima and log
sums alongside the BF16 logits. Backward recomputes probabilities from these
values. This avoids keeping an FP32 vocabulary-sized tensor per target.

The trainer selects this path for the 8,192-token vocabulary when it uses
[fused GEGLU](#fused-geglu-in-vg21). It requires contiguous CUDA BF16 logits
with 1 to 262,144 rows and contiguous int64 labels. Other inputs use
PyTorch. Check `text_ce_backend` in `run.json`, including resume entries.
A run that used PyTorch keeps it on resume. A missing field also selects
PyTorch. See the [training measurements](../experiments/confirm_sat/README.md#vg41-text-training).

### vg5

**vg5 adds a four-tap [Canon-A](https://arxiv.org/abs/2512.17351) filter to
every [vg4](#vg4) layer, including the recurrent one.** It retains the
[vg4.1 training loss](#vg41). Each channel learns a weighted sum of its
current normalized input and up to three predecessors. Add that sum to
the input before the QKV, head gate and recurrent edit projections.
The four coefficients start at zero. Left padding contributes nothing.
Cached generation keeps three past inputs in each layer alongside either
the KV cache or the recurrent state.

To stay within the vg4 budget, remove eight channels from the widest GEGLU
for each group of up to six layers. Break ties in layer order. S, M and L
have 8,910,533, 17,288,326 and 36,302,984 parameters, respectively. All sizes
use this architecture. The [paired chat test](../experiments/confirm_sat/README.md#canon-a-with-deltanet-2)
used the original vg4 loss in both arms to isolate the architecture change.
The exported configuration records `canon`. An absent field disables the filters.

### vg5.1

**vg5.1 trains the [vg5](#vg5) decoder with a fused attention input.**
The [training kernel](fused_canon.py) computes RMSNorm and the four-tap
filter together. Each tile reads the previous three inputs in its own
sequence. Backward recomputes normalized inputs and accumulates the
gradients of the RMSNorm weights and the four taps per channel.

The compiled Linux CUDA text path uses Triton at widths 320, 448 and
576 when fused GEGLU is active. It requires dense contiguous FP32 inputs
and parameters, at most 65,535 token rows and no attention mask or cache.
Other paths use the original operations, including eager chat, evaluation,
generation, deterministic training and unsupported widths.

Check `canon_backend` in `run.json` and resume entries. A previous run
without this field or with `torch` keeps the original operations.
The network, parameter shapes, initialization, tokenizer and exports
are unchanged. Rounding can affect the final weights. See the
[matched timing](../experiments/confirm_sat/README.md#vg51-text-training).

### vg6

**vg6 uses two [Gated DeltaNet-2](#vg4) layers and [Canon-A](#vg5)
throughout the decoder.** For depth `n`, place the recurrent updates at
zero-based indices `n // 3` and `2 * n // 3`. Layer zero supplies the
shared values. A two-layer decoder has room for only one recurrent layer,
at index 1. Each recurrent layer has independent recurrent and filter
state. It pays for its projections by narrowing its own GEGLU.

| C-e10 | Width | Blocks | Recurrent indices | Parameters |
| --- | ---: | ---: | --- | ---: |
| S | 320 | 6 | 2, 4 | 8,910,533 |
| M | 448 | 7 | 2, 4 | 17,288,326 |
| L | 576 | 9 | 3, 6 | 36,302,984 |
| 2XL | 832 | 13 | 4, 8 | 105,359,500 |

On S, M and L the [paired comparison](../experiments/confirm_sat/README.md#two-recurrent-layers-on-0360)
gained 50 correct replies across 8,454 questions at unchanged parameter
counts. Most of the gain came from L. The second update slows training.
The comparison covers one seed on S/M/L. We checked the 2XL layout
separately. The same placement rule applies to every recipe.

New runs retain [vg5.1's text kernel](#vg51) on supported shapes, fused
GEGLU and text loss, the whole-word tokenizer and late chat averaging.
The exported config sets `dual_delta`. With this field absent or false,
a model with positive `delta_rank` uses the single middle update. To
resume an older run, select its original decoder version.

### vg6.1

**vg6.1 keeps the [vg6](#vg6) decoder and accelerates the two
recurrent layers during text training.** It uses [Triton kernels](fused_delta.py)
for compiled, unmasked 512-token inputs with 64 channels per head on
Linux CUDA. This path requires the Triton GEGLU backend, enabled gradients,
no cache and at most 1,024 batch entries times attention heads. Eager
training, deterministic runs, other shapes and generation keep the
PyTorch recurrence; a run with [long book rows](#long-book-rows) uses the
kernel on its rows of 512 and the recurrence on its long rows. Model exports have no dependency on the kernels.

The kernel solves 32-token chunks by doubling the width of triangular
blocks from 2 to 32. It carries a separate FP32 state per head and
uses three TF32 products per matrix multiplication. Backward propagates
the state gradient in reverse order and computes the remaining gradients
across chunks in parallel. Differences in rounding can change the weights
learned over many steps. See the [numerical and timing results](../experiments/confirm_sat/README.md#vg61-text-training).

`run.json` records `delta_backend` for the text path. On resume, a
missing field or a previous `torch` selection retains PyTorch. For
dual-update decoders, new records list the actual zero-based indices in
`decoder_shape.delta_layers`. Earlier vg6 reports could record only a
single middle index even though the model used both updates. The
placement rule and checkpoint layout are unchanged.

### vg7

**vg7 adds a conditional second pass through one feed-forward block.**
All sizes use the [vg6.1](#vg61) model and training kernels as a base.
After the last recurrent layer, a learned projection maps each token's
normalized hidden state to a scalar probability `p` via a sigmoid. When
`p > 0.5`, add `p * GEGLU(norm(x))` to that token's state. The second
pass reuses that layer's normalization and feed-forward weights.
There is no second recurrent update or extra cache. The gate depends
only on the token's current state.

During training, [Refine](value_gated.py) computes the second pass for
every token to keep tensor sizes fixed. Skipped tokens contribute zero
in the forward pass and use a straight-through gradient for the gate.
At inference only the selected rows enter the second GEGLU. The exported
config records `refine`. Older exports default to `false`. Training
records the zero-based layer index in `decoder_shape.refine_layer`.

The projection adds one weight per hidden channel. Removing eight
intermediate channels from the widest GEGLU saves 24 times the hidden
width in weights. The net reduction is 23 times the width relative to
vg6.1. S, M and L have 8,903,173, 17,278,022 and 36,289,736 parameters.

In the [short 0.38.0 comparison](../experiments/confirm_sat/README.md#conditional-ffn-reuse-on-0380)
vg7 averaged 24.7 more correct chat replies out of 2,818 than vg6.1.
Mean text training throughput fell 4.36%. The comparison used 512-token
rows and one seed. Full training with long book rows remains unmeasured.

### vg8

**vg8 adds one causal attention head to [vg7](#vg7).** After the first
recurrent block, project each token to a 48-channel key. After Refine
in the last recurrent block, take the value. The final state of the
decoder queries these pairs and adds the projected result before
the output normalization. All three inputs use RMS normalization.
Keys and queries also use RMS normalization after projection.
The head has no positional rotation. Its output projection starts
at zero. With one recurrent block, keys and values both use its output.

The four projections cost 192 weights per hidden channel. Removing
eight groups of eight intermediate channels from the widest GEGLUs
covers the entire cost. Every release size keeps its vg7 parameter
count. The [screen on 0.39.0](../experiments/confirm_sat/README.md#binding-and-the-second-geglu-pass-on-0390)
used a single seed and a partial epoch.

`decoder_shape.layers` counts decoder blocks. The export's
`num_hidden_layers` also counts the final attention head's cache slot
so Transformers can allocate all layers. `binding_rank` is 48 on
standard models. Older exports default to zero and keep their original
cache layout. The extra key and value cost 96 numbers per cached token.

### vg8.1

**Skip one-off compilations in the last mixed batch of an epoch.**
The network, parameter count, checkpoint format and inference code are
the same as [vg8](#vg8). The version records a change in training
execution because BF16 rounding can change.

When the last batch is short and contains long book passages, run its
incomplete short slice eagerly, just as for an ordinary partial batch.
Full batches, complete micro-batches and the long pass still use the
usual decoder. Masks, target weighting and optimizer steps stay the same.
In the [0.39.0 schedule](../experiments/confirm_sat/README.md#compiling-mixed-length-vg8-batches-on-0390)
this removes three shapes seen once each in 39,942 text steps.

### vg9

**vg9 shares one Refine scorer across both recurrent layers.**
Each layer can now apply its own GEGLU a second time to a token.
The first decision updates the state used for the Binding key. The
second updates the state used for the value. Binding still queries
them after the final block. The [vg7](#vg7) gate, threshold and
straight-through gradient stay the same at each depth. A decoder with
only one recurrent layer runs Refine once.

The extra pass uses existing weights and adds compute. Parameter
counts, cache layout, tokenizer and [mixed-batch policy](#vg81)
stay unchanged. The export records `refine_both`. Older exports
default to `false`. A vg9 run records the zero-based indices in
`decoder_shape.refine_layers`. The [short comparison on 0.39.0](../experiments/confirm_sat/README.md#refine-and-binding-on-0390)
selected the same decoder for all sizes.

### Feed-forward activation

Since `vg2`, the feed-forward block computes `down(gelu(gate) * up)`
with exact GELU. The [0.33.0 comparison](../experiments/confirm_sat/README.md#geglu-on-0330)
uses final chat checkpoints at S, M and L. Older TOML comments beside
`ffn` say SwiGLU. The decoder version selects the activation.

The exported config records `ffn_activation`. An older export without
that field uses SiLU, which keeps its original SwiGLU behavior. Load
GEGLU exports with the updated reader or the code in the export. For vg1
and vg2 the tensors alone have identical shapes and cannot identify the activation.

### Ten-epoch learning rate

The S, M and L `qwen3-*-c-e10` recipes use the same early boost for new
Value + Gated training. The 200-step warm-up reaches 0.0012. That rate
holds through epoch one and falls linearly by update to 0.001 at the start
of epoch six. The original final decay and the 0.0001 chat rate stay in place.
Epoch boundaries follow the actual packed batch counts.

The [paired study](../experiments/confirm_sat/README.md#early-learning-rate-on-0280)
used one seed per size with `vg1`. The same schedule applies to `vg2`, `vg2.1`, `vg3`, `vg3.1`, `vg4`, `vg4.1`, `vg5`, `vg5.1`, `vg6`, `vg6.1`, `vg7`, `vg8`, `vg8.1` and `vg9`.
Existing runs without the boost keep their schedule on resume, as do
legacy Qwen3, shorter or longer schedules and step-limited runs.

### Long text runs

For Linux CUDA training with native BF16 support and Triton available, the trainer compiles
the fixed-size Value + Gated decoder with Inductor when at least 2,500 updates
remain. The same rule applies from 4XS through 2XL. The measured median warm-up
break-even on the S/M/L screen ranged from 651 to 1,872 steps
([#488](https://github.com/Nayjest/llm-training-corpus-nsm/pull/488)).
The 2,500-step threshold allows for variation in compilation time. On CPU,
on short runs and for the legacy decoder, training stays eager.

The head, variable-length loss selection, incomplete ordinary batches,
chat phase and evaluation stay eager. For mixed batches see [vg8.1](#vg81). The optimizer, state dict and exports always use the
original model. `run.json` records `text_backend` for the first run and each
resumption. Earlier runs with no recorded compiler retain eager execution.
Floating point rounding may differ across backends.
The [ten-epoch comparison](../experiments/confirm_sat/README.md) measured
quality on this path. The earlier paired speed screen isolated the compiler
effect. The measured 34.2% improvement is for steady training throughput.
With its cold start included, a 600-step run took 29.3% longer.

### Fused GEGLU in vg2.1

`vg2.1` introduced the fused kernel retained in `vg3`, `vg3.1`, `vg4`, `vg4.1`, `vg5`, `vg5.1`, `vg6`, `vg6.1`, `vg7`, `vg8`, `vg8.1` and `vg9`. On the Linux CUDA path
described above, new runs that compile the decoder use a Triton kernel for
the packed GELU and product in both text and chat training. The kernel
recomputes the normal CDF in backward. BF16 rounding changes gradients.
Evaluation, generation, the parameter layout and exported inference stay
identical for the same weights. The [paired 0.35.0 measurements](../experiments/confirm_sat/README.md#fused-geglu-on-0350)
cover training speed on S, M and L.

The version identifies the recipe. Check `geglu_backend` in `run.json`
and its `resumed` entries for the implementation on each machine.
`triton` means the fused path is enabled for contiguous CUDA BF16
projections with at most 65,535 token rows. Other inputs use PyTorch.
New short runs, deterministic mode and unsupported devices use `torch`.
A compatible resume or chat continuation retains the original selection,
even for a short remaining tail. An older GEGLU run without this field uses
PyTorch. Decoders without GEGLU record `null`.

To compare datasets, keep the decoder revision, effective backends,
training recipe, seed and benchmark fixed. To isolate the training change,
compare `--legacy-vg2.1` with `--legacy-vg2` on the same data and tokenizer.

### Compatibility

- `--legacy-vg8.1` keeps one hard Refine after the last recurrent layer,
  Binding at the output and the `-vg8.1` name. Pass it with `--resume`
  and the original config for unfinished vg8.1 runs.
- `--legacy-vg8` keeps the original mixed-batch compilation policy
  and `-vg8` name. Use it with `--resume` for unfinished vg8 runs.
- `--legacy-vg7` keeps the vg7 decoder without Binding and its
  `-vg7` name. Pass it with `--resume` and the original config for
  unfinished vg7 runs.
- `--legacy-vg6.1` keeps the vg6.1 decoder without Refine and its
  `-vg6.1` name. Pass it with `--resume` and the original config for
  unfinished vg6.1 runs.
- `--legacy-vg6` keeps the vg6 PyTorch recurrence and `-vg6` name.
  Pass it with `--resume` for unfinished vg6 runs.
- `--legacy-vg5.1` keeps one middle recurrent layer with the fused
  attention input and the `-vg5.1` name.
- `--legacy-vg5` keeps the original vg5 training arithmetic and the
  `-vg5` name. Pass it with `--resume` for unfinished vg5 runs.
- `--legacy-vg4.1` keeps the vg4 network with the faster text loss and
  the `-vg4.1` name. Pass it with `--resume` for unfinished vg4.1 runs.
- `--legacy-vg4` selects PyTorch cross-entropy and the `-vg4` name.
  Pass it with `--resume` for unfinished vg4 runs.
- `--legacy-vg3.1` keeps the vg3 network with the whole-word tokenizer and its
  `-vg3.1` name. Pass it with `--resume` for unfinished vg3.1 runs.
- `--legacy-vg3` keeps vg3's tokenizer, which splits some decisive words, and its `-vg3`
  name ([vg3.1](#vg31-decisive-words-kept-whole)). Use it with `--resume` for those runs.
- `--legacy-vg2.1` keeps the vg2.1 shape, GEGLU backend selection, original
  chat weights and `-vg2.1` name. Use it with `--resume` for those runs.
- `--legacy-vg2` keeps the original GEGLU path and `-vg2` name.
  Add it to `--resume` to continue a compatible vg2 run.
- `--legacy-qwen3` trains the previous packed Qwen3, whose runs end
  with `-qwen3v1` ([Decoder versions](#decoder-versions); `-legacy-qwen3`
  before them). Use `legacy_qwen3: true` on a
  [cloud run](cloud/README.md) for the same behavior.
- Resume with the same command plus `--resume`. Runs from before the
  switch retain their architecture and optimizer layout automatically.
  Keep any explicit `--backend packed` flag for historical `-packed` names.
  An older run without a saved layout uses native Qwen3. For a fresh
  reproduction of that layout use `--legacy-qwen3 --backend native`.
- Both `best/` and `final/` use the trained model's own checkpoint format.
  New exports use `nsm_value_gated` and include `value_gated.py`. Legacy
  exports remain ordinary Transformers Qwen3. All repository commands use
  the installed model code. To load either format directly, run this
  from the repository root with the training dependencies installed.

```python
from training.model import load_model

model = load_model("training/checkpoints/<run>/final").eval()
```

## Run ids

A run lives in `training/runs/<id>/` and `training/checkpoints/<id>/`.
The id is `<date>_<name>_d<datasets version>_s<seed>`, where the name is
the config's `name` with the suffixes `common.run_name` adds (families, books,
in-place instructions, `-packed`), then the decoder and its version
([below](#decoder-versions)), as in
`2026-12-29_qwen3-l-c-e10-mixed-q0.5-inplace0.5-vg1_d0.27.0_s0`. The id
names the recipe and the decoder, not the rest of the code. A run of
another config under the same name, on the same day, gets the same id.
Before decoder versions, a run of another decoder got it too.

That happened on 2026-12-28. After #480 made Value + Gated Attention the
default, `qwen3-l-c-e10.toml` trained as `qwen3-l-c-e10-instructions0.5`,
the name F43's Qwen3 runs had earlier that day. So
`2026-12-28_qwen3-l-c-e10-instructions0.5_d0.25.0_s{0,1,2}` named two
runs each. The launcher copied the new runs' `run.json`, `metrics.jsonl`
and `samples/` into the folders of the old ones, next to the old
`eval/`. The mixed runs were caught by hand and never committed
([F44](#book-vocabulary-at-l)).

Since then nothing writes into the folders of another run:

- `training.train` starts a new run only in empty folders, and only when
  `runs/index.jsonl` has no line of its id. `--force` deletes the old
  run and its line first. `--resume` goes on only with the run that
  `last.pt` belongs to, with its decoder, and refuses a config that
  differs from the one the run began with.
- `python -m training.cloud up` refuses a launch whose ids another run
  has: in this checkout, in another worktree of the repository, on
  `origin/main` (as of the last fetch) or in a launch still running. It
  says what holds each id and where.
- Before anything comes home, the launcher compares the machine's
  `run.json` with the one at home: the start, the decoder and its version
  (`config.model.arch`, `config.model.arch_version`) and the config. A run that differs in any of
  them goes to `training/checkpoints/_cloud/<launch>/collided/` instead,
  and the launch says so. A new machine gets only the launch's own copies.

A tag gives a run an id of its own, for a config that differs under the
same name: `--tag x` for `training.train`, or `tag: x` on the run's row
in a [launch file](cloud/README.md#the-launch-file). It ends the name,
after the decoder, as in
`2026-12-29_qwen3-l-c-e10-mixed-q0.5-inplace0.5-vg1-x_d0.27.0_s0`.
`training.train` checks only its own checkout: a run of the same recipe
that another session trains that day, in its own worktree, is seen by `up`.

Until 2026-12-31 every config's name began with `qwen3-`, so the runs of
before have ids such as the ones above; the same recipe now runs as
`<date>_l-c-e10-families-mixed-full1-q0.5-long2048-inplace0.5-vg9_d<version>_s0`. A run id is never
renamed. An old config name or path still works everywhere a config is
named, and `--resume` goes on with a run begun under the old name, which
keeps it ([configs/README.md](configs/README.md#old-names)).

### Decoder versions

Each decoder has a version in `DECODERS` of [`common.py`](common.py):
`qwen3` v1 and `value_gated` v4. A minor revision identifies a change
to training arithmetic with the same inference function, or, as vg3.1, a change of the
tokenizer the same network reads by default (`common.NETWORKS`). Dotted versions
are strings such as `"2.1"` in TOML and JSON. Earlier whole versions remain
integers. A new major version is required whenever a change to
the code makes old checkpoints mean something else: other weights, or
another forward pass of the same weights. The layout (`model.backend`,
packed or native) is apart from it, because both hold the same weights.

| decoder | mark | name ends with | since |
|---|---|---|---|
| `qwen3` v1 | `qwen3v` | `-qwen3v1` | #242; `--legacy-qwen3` since #480 |
| `value_gated` v1 | `vg` | `-vg1` | #480 |
| `value_gated` v2 | `vg` | `-vg2` | [GEGLU](#feed-forward-activation) |
| `value_gated` v2.1 | `vg` | `-vg2.1` | [Fused GEGLU](#fused-geglu-in-vg21) |
| `value_gated` v3 | `vg` | `-vg3` | [Wider decoder and late averaging](#wider-decoder-and-late-averaging-in-vg3) |
| `value_gated` v3.1 | `vg` | `-vg3.1` | [Decisive words kept whole](#vg31-decisive-words-kept-whole) |
| `value_gated` v4 | `vg` | `-vg4` | [vg4](#vg4) |
| `value_gated` v4.1 | `vg` | `-vg4.1` | [Faster text loss](#vg41) |
| `value_gated` v5 | `vg` | `-vg5` | [Canon-A in the hybrid decoder](#vg5) |
| `value_gated` v5.1 | `vg` | `-vg5.1` | [Fused RMSNorm and Canon-A](#vg51) |
| `value_gated` v6 | `vg` | `-vg6` | [Two recurrent layers](#vg6) |
| `value_gated` v6.1 | `vg` | `-vg6.1` | [Fused DeltaNet-2 training](#vg61) |
| `value_gated` v7 | `vg` | `-vg7` | [Conditional FFN reuse](#vg7) |
| `value_gated` v8 | `vg` | `-vg8` | [Binding after Refine](#vg8) |
| `value_gated` v8.1 | `vg` | `-vg8.1` | [Partial mixed batches](#vg81) |
| `value_gated` v9 | `vg` | `-vg9` | [Refine at both recurrent layers](#vg9) |

- A new run's name ends with the mark and the version, before any tag.
  run.json keeps the version as `config.model.arch_version`, and
  `runs/index.jsonl` as `arch_version`. A config may name
  `arch_version` only if it is the version this code trains.
- Runs from before decoder versions keep their ids. A run.json without a
  version has version 1 of its decoder, the one of that name. `--resume`
  finds an unfinished run under its old name too, and keeps that name.
- A run resumes only on the version it began with. The default `-vg9`
  and compatibility `-vg8.1`, `-vg8`, `-vg7`, `-vg6.1`, `-vg6`, `-vg5.1`, `-vg5`, `-vg4.1`, `-vg4`, `-vg3.1`, `-vg3`, `-vg2.1` and `-vg2` ids stay separate even on the same day.
  `training.chat_phase` keeps the source GEGLU version. A vg1 checkpoint
  still requires the original training code to resume.
- `python -m unittest training.test_run_ids` keeps the versions honest.
  It builds a tiny model of each decoder, fills it with fixed weights and
  compares its parameter shapes and outputs with those recorded for the
  version. A change that moves them fails until the version goes up and
  the new numbers are recorded. If only the rounding moved, the numbers
  are replaced under the same version.

When you change a decoder: raise its version in `DECODERS`, record the
fingerprint the test prints, and say so in the PR. Use the original revision (`git` in run.json) to
resume an older version. The current loader can still read older exports.

## Talking to a model

`python -m training.chat <run>` is a conversation, not a record grown
line by line as in `training.ask`: each line you type is a user turn,
the loop keeps the messages (`system`, `user`, `assistant`) and sends
them whole, and give a text and its first question together in the
first turn, as a record does:

```
you › Kate had a cat. She gave it to Tom.\nWho has the cat?
model › Tom.
you › Why?
model › Because she gave it to him.
```

(The replies show the form a conversation takes; what a run actually
answers depends on the run.) In the loop: `/new` starts over (the
system turn is kept), `/system <text>` sets or removes it, `/history`
shows the conversation as the model reads it, `/retry` and `/undo`
redo or take back the last exchange, `/temp <t>` sets the temperature,
`/save <file>` writes the messages as JSON, `/help` lists them all.
When a conversation outgrows the 512 tokens the models saw, the oldest
question and answer after the first turn are dropped, and the loop
says so; a first turn that alone does not fit is turned away.

From Python the same `Model` answers a list of messages and leaves it
unchanged for the caller to append to:

```python
from training.chat import Model
m = Model.load("<run>")
messages = [{"role": "user", "content": "Kate had a cat. She gave it to Tom.\nWho has the cat?"}]
reply = m.chat(messages)                    # "Tom."
messages += [{"role": "assistant", "content": reply},
             {"role": "user", "content": "Who had it first?"}]
m.chat(messages, stream=print)
```

How the messages reach the model follows what the run was trained on,
as its `run.json` says. A run that read records in the chat layout
(`chat` in its `layouts`, or a chat phase) gets them through the
tokenizer's `chat_template`, and the reply ends at `<|end|>`. Every
other run gets them as a record of the corpus (see `nsm.chat` for the
exchange between the two shapes), even where its tokenizer carries the
template: the tokenizers made since datasets 0.11.0 have the
template's tokens, but a model that never read them answers a
templated prompt with a story of its own. `--layout chat|corpus`
overrides the choice, and the loop says which layout it uses when it
starts. A checkpoint's tokenizer carries the template only where its
weights were trained in it. Either
way a model knows only the corpus's world and words: texts of two or
three sentences or more, within 512 tokens, questions the text
answers. `python -m nsm.chat` writes any released record in the same
messages shape, without changing `datasets/`.

## Answer metrics

The standard evaluator prints four scores for the same answers. Report
**strict** and **reply** together. Their gap counts visible answers that
would end a different way than the record requires. Use **strict** for
comparisons with older runs. Each score is a fraction in `run.json`,
`metrics.jsonl` and the evaluation summary. The split mean averages
languages with a defined score.

| Log label | JSON key | What passes |
|---|---|---|
| strict | `accuracy` | All answer tokens and the required stop, as in previous runs. |
| reply | `reply_accuracy` | All answer tokens and a visible stop. In the corpus either a separate newline or the end of the record closes the answer. Chat requires the exact turn marker. |
| content | `content_accuracy` | All answer tokens through punctuation or the closing fence. The model may still have continued writing. |
| ending | `ending_accuracy` | The required separator token after the reference answer, with the correct prefix supplied. |

The expected stop is a newline between corpus turns, `<|endoftext|>` at
the end of the record and `<|end|>` for a chat turn. In the corpus,
predicting EOS between turns or a newline at the end earns reply credit
but loses strict credit. Neither score gives credit for a word appended
to a correct answer. A tokenizer that fuses punctuation with a line
break keeps the whole token in the content score. Only independently
scored stops enter the ending denominator. All matches use token
predictions given the reference prefix. For greetings and conversations,
the checker also scores each permitted wording with its own prefix and
stop. The strongest match supplies the answer diagnostics and predicted
text. Losses still use the original record. A prefix match alone cannot establish
what a complete free-running reply would have said.

For example, replaying the 0.38.0 final 2XL checkpoint on the 768
`composed` probe records on CPU gave 768 matching prefixes, 732 complete
visible replies and 176 strict matches. The model predicted a newline
in 556 cases and continued with another token in 36. The original GPU
run recorded 175 strict matches. Comparisons should use the same
backend and precision.

`answers.jsonl.gz` stores `reply_right`, `content_right`, `ending` and
`ending_right` alongside the original `right`. Per-type counts include
`ending_only_errors`, the number with correct content but a failed strict
stop. Historical files lack these flags. Re-evaluate the checkpoint to
recover them. The token losses and the decoded text alone generally
cannot identify the argmax at the stop. These diagnostics leave
training targets, skill gates, BPC and the separate chat benchmark unchanged.

## Layouts and the chat phase

A config's `[data]` may give `layouts` — shares of `chat`, `corpus`
and `plain` — and each record is then read in a layout drawn per epoch
(the template as messages, the corpus format, the text alone). Without
the key every record is read as before. A config's `[chat]` section
(`enabled`, `share`) adds the chat phase after the main training: a
short tail (by default 5% of the main phase's steps) on the chat layout
only, with the loss on assistant turns alone, at a tenth of the
learning rate; `final/` is the model after it, `best/` the main
phase's best epoch as before. The template's tokens are a `format`
category in evaluation, counted in no bits-per-character total. A run
trained in the template is also evaluated in it: `results_chat` in its
`summary.json` and `result.chat` in its `run.json`, where an answer
counts only with the `<|end|>` that closes its turn.

`python -m training.chat_phase <run>` gives the same phase to a run
that is already finished — the runs trained before the template read
only `>`/`<` and answer a templated prompt with a story of their own.
It starts from the run's `final/`, trains 5% of its steps (`--steps`)
on the chat layout with the loss on assistant turns, the learning rate
warming up to `--lr` (2e-4) and falling along a cosine, and makes a run
of its own, `<date>_<config>-chat_d<version>_s<seed>`, whose `run.json`
names the run it came `from`; `training.chat` asks it in the template.

The first two, on datasets 0.11.0 (618 steps each, 9 and 22 minutes on
a shared laptop GPU), answer in the template about as well as their
runs did in the corpus format (valid and probe answers, read with
their turn's `<|end|>`; bench by `training.bench --chat`):

| run | from | valid | probe | bench, in the template |
|---|---|---:|---:|---:|
| [qwen3-s-chat](runs/2026-12-17_qwen3-s-chat_d0.11.0_s0/) | qwen3-s: 84.0%, 80.7%, bench 142 | 82.2% | 80.0% | 117/327, every turn ended |
| [qwen3-m-chat](runs/2026-12-17_qwen3-m-chat_d0.11.0_s0/) | qwen3-m: 86.1%, 82.3%, bench 155 | 84.6% | 81.8% | 124/327, every turn ended |

Asked in the template before the phase, both answer none of them. The
phase costs the corpus format: an answer now closes with `<|end|>`,
not a line break, so in `>`/`<` the valid answers fall to 57.8% and
39.6%, and a plain bench answer runs on into words of its own
(`bench` grades its first sentence: 128 and 152 of 327). In
the template, bench stays below the plain bench of the runs they came
from. Of the 31 cases M loses (25 for S), 7 (14) are among the 53
with no question, a story to go on with, which a chat turn answers
instead of continuing; on the 274 questions M goes from 134 to 110 and
S from 122 to 111, what the phase costs on handwritten cases.

Variant C keeps the corpus format. `s-c` and `m-c` read
datasets 0.12.0, which add the turns of a chat
([chat turns](../docs/proposals/chat-turns.md): greetings, bare
follow-ups such as «Чому?», sums in digits, questions with no text,
stories on request). They read the layouts mixed from the start, then
624 steps of the chat phase: 20 and 28 minutes on one RTX 3090 each,
about $0.30 for both.

| run | valid, template | probe, template | valid, corpus | probe, corpus | bench, template | bench, corpus |
|---|---:|---:|---:|---:|---:|---:|
| [qwen3-s-c](runs/2026-12-17_qwen3-s-c_d0.12.0_s0/) | 84.5% | 82.8% | 71.1% | 68.6% | 143/335, every turn ended | 153/335 |
| [qwen3-m-c](runs/2026-12-17_qwen3-m-c_d0.12.0_s0/) | 86.9% | 85.0% | 74.9% | 72.0% | 130/335, every turn ended | 151/335 |

The 0.11.0 chat-phase runs fall to 57.8% and 39.6% in the corpus
format; these keep 71.1% and 74.9%. The datasets differ, so the numbers
compare only roughly. In a chat, both models greet, thank and say
goodbye, answer «Яка зараз погода?» with «Не знаю.», tell a story about
a cat, and answer a bare «Чому?» with «Бо…» (bench: 7 of 8 `tell`
cases each; 16 and 14 of 20 `why`). They still get facts
and digits wrong: M answers 17 + 25 with «49.», and the capital of
France with «Пекін.». A «Бо…» is often a cause the text does not give.

The same two configs on datasets 0.13.0 (#327–#340) took 18 and 32
minutes on one RTX 3090 each. That release adds:

- sums in digits answered with their steps, and expressions typed as
  people type them («1+1=?», «два плюс два»);
- every definition and known fact asked in several wordings;
- feelings as the story names them, and «Як справи?»;
- questions about the chat itself, and lines typed in lower case.

The bench adds a `chat` skill of free-form input, 12 cases per language
(#341), and 18 more per language written for
[chat gaps](../docs/proposals/chat-gaps.md) before the records that
teach them. The bench numbers below are on all 455 cases.

| run | valid, template | probe, template | valid, corpus | probe, corpus | bench, template | bench, corpus | `chat` cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| [qwen3-s-c](runs/2026-12-17_qwen3-s-c_d0.13.0_s0/) | 84.1% | 80.9% | 69.0% | 66.6% | 166/455, 453 turns ended | 185/455 | 38/120 |
| [qwen3-m-c](runs/2026-12-17_qwen3-m-c_d0.13.0_s0/) | 86.7% | 83.1% | 72.5% | 69.9% | 178/455, every turn ended | 185/455 | 41/120 |

M answers «1+1=?» with «2.» and «два плюс два» with «Чотири.». It works
«17+25» out in steps to 42, and gives «Що таке хліб?» its definition.
Many `chat` cases are worded almost as the training records are, so
they measure recall more than reading. M still answers «2+2*2» with
«10.» and gets sums in words wrong. It answers «Що я спитав?» with a
quote that was never said. It replies to a lower-case Ukrainian
question in Polish or Spanish, and names «Рим.» or «Токіо.» as the
capital of France.

[`s-c-fresh`](configs/archive/s-c-fresh.toml) is S on fresh
records. It reads the release's train records plus five times as many
stories and talks, all new and none shared with valid or probe
([pool.py](pool.py), `python -m training.pool 5`). The other types give
the same texts with any seed, so their release records are read five
times as often instead. The learning rate is held until a plateau: three
evaluations in a row (one every 1,294 steps, an epoch of `s-c`),
each adding under 0.5 points of valid answers to the best so far. That
came at step 20,704, so the run decayed to step 25,880, twice the steps
of `s-c`. It took 35 minutes on one RTX 3090.

| run | steps | valid, template | probe, template | valid, corpus | probe, corpus | bench, template | bench, corpus | `chat` cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [qwen3-s-c](runs/2026-12-17_qwen3-s-c_d0.13.0_s0/) | 12,934 | 84.1% | 80.9% | 69.0% | 66.6% | 166/455, 453 turns ended | 185/455 | 38/120 |
| [qwen3-s-c-fresh](runs/2026-12-17_qwen3-s-c-fresh_d0.13.0_s0/) | 25,880 | 88.9% | 84.8% | 55.4% | 55.0% | 168/455, every turn ended | 175/455 | 30/120 |
| [qwen3-m-c](runs/2026-12-17_qwen3-m-c_d0.13.0_s0/) | 12,934 | 86.7% | 83.1% | 72.5% | 69.9% | 178/455, every turn ended | 185/455 | 41/120 |

At the same step, fresh records gave the same valid answers as the
release read again: 58.1% and 58.3% at step 2,588, 73.4% and 73.6% at
10,350, both before the decay. Ten epochs do not yet wear the release
out for S. The fresh records paid off in the longer run: S trained twice
as long beats M on valid in the template, but not on the template
bench (168 of 455, against 166 for S and 178 for M). Its `why` and `symbolic_calc` cases
gain the most, 6 and 5 more. It loses in the corpus format. Its chat phase is 5% of the
steps, so it is twice as long, and it takes valid answers in the record
format from 83.0% at step 24,586 down to 55.4%. Reading the release for
20 epochs has not been measured, so it is not yet known whether the
release alone would do as well.

The configs `3xs-a|b|c` and `s-a|b|c` are the proposal's
experiment (§8 of `docs/proposals/chat.md`): A the corpus format then
the chat phase, B the layouts mixed from the start, C both — each to be
run at three seeds and measured in the template on valid, probe and
bench (`training.bench --chat` writes `bench_chat.jsonl` and the
`bench_chat` totals, turns ended at `<|end|>` counted). A case written
as turns is asked in those turns, as training splits a record; before
#387 it was sent as one user message with its `>` and `<` in it, and
the chat runs above were benched again then, each on the cases it had. The runs
themselves are not in the repository until they are made.
`m-c` is variant C at size M, and
[`cloud-chat.yml`](cloud-chat.yml) trains `s-c` and `m-c`
on rented GPUs: `python -m training.cloud up training/cloud-chat.yml`.

Since #414 both read the main model's skills recipe on top of variant C:
30 epochs of text and the skills of `nsm.core.symbolic`, 128,000
records each, under the strict gate, in digits and in words (`s`,
F27), with every digit a token of its own. A skill row is read in the
chat or the corpus layout, half each, from the first step (`plain`
would leave only its question). The chat phase reads skill rows too, at
the main phase's share of the rows, in the chat layout with the loss on
their answers: without them the phase took the recipe from 71 skills to
41 in the template (rule 17 of
[experiments/RESULTS.md](../experiments/RESULTS.md), F28). The phase
reads at most one pass over the corpus's rows, so with skill rows it is
about twice as long as before. `[skills] limits` leaves out the three
answers one pass does not compute (`mul_large`, `binary_enc`, `div_mod`,
and `div_mod_words`, which says `div_mod`'s problems in words), whose
written steps pass (section 3.3 of the
[paper](../experiments/PAPER.md)). A finished run is also scored on the
skills asked in the template (`skills_chat`).

[`s-c-fast`](configs/s-c-fast.toml) is that model in about
20 minutes on one RTX 3090, a minimal model to test concepts on. It reads
its text once: one pass over a fresh pool six times the release's stories
and talks ([pool.py](pool.py), shipped with the code by
`training.cloud`), so no story comes twice. The skills take 14,000 records
each, about a third of the rows, under the same gate, and the checks come
every 1,000 steps on 128 records a skill. On datasets 0.17.0 (the first
run, before the speed-ups below: 30.4 minutes, 13,004 steps), asked in the
chat template, against `s-c` as #411 trained it (10 epochs, no skills,
19.8 minutes):

| | `s-c` (#411) | `s-c-fast` |
|---|---:|---:|
| valid / probe | 81.9% / 77.9% | 81.6% / 78.9% |
| skills passing, of 104 kinds | 3 | 51 |
| bench, of 495 | 205 | 205 |
| the probe's facts in digits: as asked / digits first | 23 / 4 of 104 | 65 / 61 of 104 |
| … in words: as asked / digits first | 31 / 20 of 216 | 27 / 142 of 216 |

The probe's facts (3 + 4, 2 + 6, 6 × 7) are asked by
`skills_over_text/held_facts.py`, plainly and with «Write it in digits
first.» after the question, the form datasets 0.18.0's kinds in words
answer in. They are held out of the release's records, not out of
training: the skill stream draws them (`add_small`, `mul_table`,
`sub_small` and their kinds in words, 2–5% of their records), and the
release's train shows them inside the steps of other records. So these
rows measure recall of facts the run saw, not transfer to unseen ones.
Since #426 the stream draws again any train problem that shows one of
them (`data.PROBE_FACTS`: in its text, steps included, and for a kind in
words in its sibling's digits), so a run with skills no longer sees them
there; the release's steps still show them in about 70 records a
language, until a later release keeps them out too. Of its 30.4 minutes, 14.5 were training (14.2 steps a second),
2.2 checks, 3.2 waits for the next skill records, and 9 the chat phase
laying all 1.35 million pool records out in the template to read 13,000
rows. So layout variants are now encoded in batches (the same ids, 5.6
times faster), the chat phase lays out only the records it can read, and
the next part of the skill rows is drawn in a thread while training
reaches it. `s-c-fast-x3` is the same at three times the steps and
`m-c-fast` M on the same data: the curve of abilities against
training time and size ([`cloud-chat-fast.yml`](cloud-chat-fast.yml)).

Since datasets 0.19.0 the three configs read six languages, German and
French beside the four:
- their tokenizer is learnt from all six (`tokenizer.langs_of`:
  `bpe8k-de-en-es-fr-pl-uk-d0.19.0-chat-digits`). German takes 36% fewer
  tokens than with the four-language tokenizer, French 26%, and English
  and Ukrainian 1% and 4% more;
- the pool holds four times the release's stories and talks. One pass
  over it is 9,192 steps of text, against 8,331 for six times on four
  languages, so the skills keep about a third of the rows at 14,000
  records each: about 13,350 steps in all.

The curve, one seed each on datasets 0.19.0 in six languages, $0.53 for
the three (`python -m training.skills_over_text.curve`). Each model is
asked in the chat template, final weights. The long recipe of #433 is the
far point, on datasets 0.17.0 in four languages, so it compares only
roughly:

| point | minutes | params | valid / probe | bench of 495 | skills of 104 | text bpc, before / after the chat phase |
|---|---:|---:|---:|---:|---:|---:|
| [S, 20 min](runs/2026-12-27_qwen3-s-c-fast_d0.19.0_s0/) | 24 | 8.9M | 76.4% / 73.6% | 198 | 40 | 0.258 / 0.271 |
| [M, S's 20-minute data](runs/2026-12-27_qwen3-m-c-fast_d0.19.0_s0/) | 33 | 17.3M | 79.9% / 75.2% | 212 | 53 | 0.247 / 0.257 |
| [S, 1 hour](runs/2026-12-27_qwen3-s-c-fast-x3_d0.19.0_s0/) | 68 | 8.9M | 84.7% / 82.7% | 237 | 65 | 0.239 / 0.286 |
| S, long recipe (#433), 3 seeds | 225 | 8.9M | 89.9% / 86.1% | 256 | 85 | 0.250 / 0.338 |
| M, long recipe (#433) | 269 | 17.3M | 91.4% / 88.0% | 265 | 90 | 0.251 / 0.324 |

- **Where the gains flatten.** From 24 to 68 minutes, S gains 39 bench
  cases, 8 points of valid and 25 skills: almost one case a minute. From
  there to the long recipe's 225 minutes, it gains 19 more cases: one every
  eight minutes, on other data. The knee is near an hour, so the
  1-hour config, `s-c-fast-x3`, is the candidate for the default.
- **Size.** M on S's 20-minute data gains 14 cases for 9 more minutes, the
  cheapest gain here. An M at an hour is not yet measured; it may beat S
  at an hour.
- **Time.** S at 20 minutes took 24: the checks over six languages (about
  15 seconds each, 14 of them) and a few waits for skill rows. The chat
  phase's tail is now 84 seconds, from 543 on the first run.
- **The chat phase costs the text again.** At an hour it is 2,000 steps of
  loss on answers alone, and the text's bits rise from 0.239 to 0.286. A
  shorter phase is still to try (#433).
- **The probe's facts.** The stream no longer trains them (#426). The
  release still shows them in the steps of about 130 records a language
  until datasets 0.20.0. Asked in words, S answers them 8% at 20 minutes
  and 61% at an hour, and 48% and 72% asked digits first. Until that
  release this is not clean transfer.

On datasets 0.17.0, the [chat gaps](../docs/proposals/chat-gaps.md)
(#394–#410), the same two configs took 20 and 28 minutes on one RTX 3090
each, $0.18 for both. The bench is the same 455 cases. Valid and probe
are 0.17.0's own, with typed questions, typos and the new kinds, so they
compare with the rows above only roughly.

| run | steps | valid, template | probe, template | valid, corpus | probe, corpus | bench, template | bench, corpus | `chat` cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [qwen3-s-c](runs/2026-12-21_qwen3-s-c_d0.17.0_s0/) | 13,860 | 81.9% | 77.9% | 64.8% | 63.9% | 201/455, every turn ended | 212/455 | 60/120 |
| [qwen3-m-c](runs/2026-12-21_qwen3-m-c_d0.17.0_s0/) | 13,860 | 86.3% | 83.2% | 70.1% | 70.7% | 233/455, every turn ended | 229/455 | 74/120 |

M gets 92 of the bench's questions right that it got wrong on 0.13.0,
and 37 wrong that it got right: one seed each, so a few of them are
noise. Asked in wordings no record has, it now answers «Що ти знаєш про
котів?» with the card's definition, «Поясни, чому вночі погано видно.»
with «Бо вночі темно, а коли темно, погано видно.», «Чому сніг білий?»
with «Я не знаю.», quotes the chat's first question and its own last
answer, and reads «скільки бде 6 на 7» as 42. It still names the wrong
country for a capital now and then, gets the steps of a sum in words
wrong («Сорок вісім плюс тридцять — шістдесят вісім…»), and takes «Як
тебе звати?», worded unlike any record, for «що ти любиш». Two new
mistakes come from the new records: a world's sentence answers a story's
question («Where is the cup?» — «Megan is a country in North America.»,
«Because snow is not alive: it grows and needs water.»), and an
expression in digits alone is worked out in English in a Ukrainian chat
(«2 * 2 = 4, 2 + 4 = 6. So it's 6.»), as digits say nothing of the
language.

On datasets 0.18.0, which has records in two languages
([translation](../docs/proposals/translation.md), #416–#419) and #418's
numbers in words, `s-c-e10` and `m-c-e10` are the same two
configs as the 0.17.0 runs had them: 10 epochs, no skills recipe. One
change could not be avoided: since #414 every digit is a token of its
own. [`cloud-translate.yml`](cloud-translate.yml) trained them on two
RTX 3090s for $0.24 in all. The bench has 40 more cases, `translate`,
ten a language, and the 0.17.0 runs are benched again on all 495. Valid
and probe are each release's own, so the corpus columns compare only
roughly: 0.18.0's hold the translation records too.

| run | valid, template | probe, template | valid, corpus | probe, corpus | bench, template | bench, corpus | `chat` cases | `translate` cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [qwen3-s-c, 0.17.0](runs/2026-12-21_qwen3-s-c_d0.17.0_s0/) | 81.9% | 77.9% | 64.8% | 63.9% | 205/495 | 216/495 | 60/120 | 4/40 |
| [qwen3-s-c-e10, 0.17.0](runs/2026-12-27_qwen3-s-c-e10_d0.17.0_s0/) | 83.3% | 80.1% | 67.2% | 66.9% | 207/495 | 210/495 | 61/120 | 4/40 |
| [qwen3-s-c-e10, 0.18.0](runs/2026-12-27_qwen3-s-c-e10_d0.18.0_s0/) | 81.8% | 77.9% | 62.2% | 62.5% | 211/495 | 222/495 | 63/120 | 11/40 |
| [qwen3-m-c, 0.17.0](runs/2026-12-21_qwen3-m-c_d0.17.0_s0/) | 86.3% | 83.2% | 70.1% | 70.7% | 237/495 | 234/495 | 74/120 | 4/40 |
| [qwen3-m-c-e10, 0.17.0](runs/2026-12-27_qwen3-m-c-e10_d0.17.0_s0/) | 86.6% | 82.6% | 70.6% | 69.9% | 226/495 | 238/495 | 72/120 | 4/40 |
| [qwen3-m-c-e10, 0.18.0](runs/2026-12-27_qwen3-m-c-e10_d0.18.0_s0/) | 85.3% | 80.9% | 66.2% | 66.5% | 218/495 | 230/495 | 70/120 | 11/40 |

On the 0.17.0 runs, only the four cases where a chat switches language pass. Both new models now pass 11 of the 40 `translate` cases.

- **The language.** The models now reply in the language a request names: «Як сказати англійською «кіт»?» gets "Candy." from M, and «Як перекласти «Хто знайшов гаманець?» польською?» gets «Kto znalazł portfel?» from S, which is right.
- **What they say.** The words and the content are still mostly wrong. A text to translate gets a story of the model's own in the target language. A question asked in another language than its text («Anna had a cat. She gave it to Adam.» / «Хто тепер має кота?») is answered with the wrong person.
- **The rest of the bench.** S gains 6 questions on the whole bench. M loses 19 in the template and 4 in the corpus layout, most of them in reasoning about stories: `plan` 16→9, `time` 14→8, `why` 18→13 of 20. In the template it loses one to two points on valid and probe.
- **Why M fell.** The two `-e10` rows on 0.17.0 tell the causes apart. They are the same configs on the old data, with digits split as now, and cost $0.22 for both. Between the old M and that baseline only the tokenizer and the training code changed: M loses 11 questions in the template (`time` 14→9, `plan` 16→12) and gains 4 in the corpus layout. Between the baseline and 0.18.0 only the data changed: M loses 8 in each format (`why` 17→13, `plan` 12→9). S gains 4 and 12 from the same data. So the new records cost M about as much as the tokenizer did, and S gains from them.
- **Three seeds settle it.** [`cloud-translate-seeds.yml`](cloud-translate-seeds.yml) trained seeds 1 and 2 of both `-e10` configs on each release, from a worktree whose `datasets/` was checked out at the release's tag. Eight runs cost $0.90. Means and spread over seeds 0–2:

| size, release | bench, template | bench, corpus | `translate` | `why` | template valid / probe |
|---|---:|---:|---:|---:|---:|
| S, 0.17.0 | 214.3 ± 9.5 | 216.7 ± 18.0 | 4, 4, 4 | 17, 18, 18 | 83.4% / 80.1% |
| S, 0.18.0 | 215.3 ± 7.5 | 226.3 ± 10.2 | 11, 7, 12 | 14, 17, 18 | 81.9% / 78.4% |
| M, 0.17.0 | 222.3 ± 12.9 | 224.7 ± 11.9 | 4, 4, 4 | 17, 20, 18 | 86.2% / 82.3% |
| M, 0.18.0 | 231.0 ± 11.4 | 238.0 ± 7.0 | 11, 11, 7 | 13, 16, 13 | 85.3% / 81.5% |

- **What the seeds show.** On three seeds, M on 0.18.0 is ahead by 9 questions in the template and 13 in the corpus layout. S is level in the template and ahead by 10 in the corpus layout. Seeds alone move a run by about 10 either way, so the drop that seed 0 showed was noise: the baseline's seed 0 was one of its best, 0.18.0's one of its worst. The records with two languages cost nothing on the rest of the bench and add 3–8 `translate` cases. Only M's `why` answers (questions about a reason) are lower on every seed, by about 4 of 20; that one is worth a look. The template's valid and probe are each release's own, so they compare only roughly.

### The chat models with the skills recipe (#414), on datasets 0.17.0

The next version of the chat models: `s-c` at three seeds and
`m-c` at one, trained by #414's recipe:
- 30 epochs of text in the three layouts, every digit a token of its own;
- 128,000 records a skill under the strict gate, in digits and in words,
  without the three answers one pass does not compute;
- skill rows in the chat phase too.

Four RTX 3090s, $3.42 for all four. Asked in the chat template, the final
model, against the models of #411 and the same configs with digits split
(`-e10`, three seeds, above):

| run | steps | hours | valid / probe, template | bench, template | skills of 104 kinds | number answers |
|---|---:|---:|---:|---:|---:|---:|
| [qwen3-s-c](runs/2026-12-21_qwen3-s-c_d0.17.0_s0/), #411 | 14,553 | 0.3 | 81.9% / 77.9% | 205/495 | 3 | 51.6% |
| qwen3-s-c-e10, digits split, 3 seeds | 14,553 | 0.4 | 83.4% / 80.1% | 214.3 | | |
| [qwen3-s-c](runs/2026-12-27_qwen3-s-c_d0.17.0_s0/), seed 0 | 81,511 | 3.7 | 89.8% / 85.2% | 258/495 | 86 | 76.7% |
| [qwen3-s-c](runs/2026-12-27_qwen3-s-c_d0.17.0_s1/), seed 1 | 81,513 | 3.6 | 90.3% / 87.0% | 249/495 | 83 | 77.8% |
| [qwen3-s-c](runs/2026-12-27_qwen3-s-c_d0.17.0_s2/), seed 2 | 81,503 | 4.0 | 89.6% / 86.1% | 261/495 | 86 | 76.2% |
| [qwen3-m-c](runs/2026-12-21_qwen3-m-c_d0.17.0_s0/), #411 | 14,553 | 0.5 | 86.3% / 83.2% | 237/495 | 8 | 60.5% |
| qwen3-m-c-e10, digits split, 3 seeds | 14,553 | 0.5 | 86.2% / 82.3% | 222.3 | | |
| [qwen3-m-c](runs/2026-12-27_qwen3-m-c_d0.17.0_s0/), seed 0 | 81,511 | 4.5 | 91.4% / 88.0% | 265/495 | 90 | 80.5% |

`python -m training.skills_over_text.release` prints the full tables:
- the best epoch beside the final model;
- number answers by the numbers a record holds (digits, words, none);
- the skills in digits and in words;
- the probe's arithmetic facts.

- **The skills last through the chat phase.** 83–86 of 104 kinds pass in
  the template after it (M 90); in the chat check without skill rows the
  phase took the recipe from 71 to 41 (rule 17,
  [experiments/RESULTS.md](../experiments/RESULTS.md)).
- **Answers.** Every column gains. S answers 51 more of the bench (S's
  three seeds 249–261, against 205–225 for the old recipe's), 8 points
  more of valid and 25 more of the answers that say a number. M gains 28
  on the bench, 5 on valid and 20 on number answers.
- **The tokenizer and the skills cost the text nothing.** At the end of
  the main phase, before the chat phase, records with no number take
  0.2317–0.2333 bits a character in the template, against 0.2317 for the
  old S.
- **The chat phase does.** It reads at most one pass over the corpus's
  rows, now 3,233 steps instead of 693, with the loss on answers alone. Over
  those steps the bits of the text (not the answers) rise from 0.236 to
  0.350 a character, against 0.234 to 0.256 for the old S. The answers do
  not gain: S's bench is 255 before the phase and 256 after, M's 278 and
  265, and the turns already end before it (495 of 495). A phase near the
  old length (`[chat] share` about 0.01) should keep the text. Not tried
  yet.
- **The probe's facts are recall here, not transfer.** These runs' skill
  stream drew 3 + 4, 2 + 6 and 6 × 7 (#426 stops that), so their 91–98%
  on those facts, against 14–51% for the models of #411, is facts seen in
  training.
- **None of it reaches text written by people.** Asked about Belebele's
  passages (en, uk, pl, es) and SVAMP's word problems (en), these models,
  the models of #411, the `-e10` controls and F28's 30-epoch pair all answer
  at the level of a guess: 23–69 of SVAMP's 1,000 problems, below the 77 a
  reply of «2» every time gets, and 25.6–27.9% of Belebele's choices
  against a chance of 25%. `python -m training.skills_over_text.human`
  fetches the two sources and asks the models; the tables are in
  [skills_over_text/human.md](skills_over_text/human.md) (F37).

### One size up

Lever L3 of the [dialogue proposal](../docs/proposals/dialogue.md): does room hold the chat models back? `l-c-e10` is the `-e10` recipe at width 512, 10 layers and 8 heads, 36.3M parameters. [`cloud-size-l.yml`](cloud-size-l.yml) trained it at three seeds on datasets 0.18.0, from a worktree with `datasets/` at that release's tag, so it compares with the three seeds of S and M. Three runs, 52 minutes each on an RTX 3090, $0.58.

The bench has 495 questions. The two probes of the proposal (#442) are asked apart, in the template: 80 questions worded as the records word them (`para_seen`), the same 80 facts asked three ways no record uses (`para_new`, 240), and 66 questions that a world sentence would answer wrongly (`grounding`). They are in each run's `eval/d0.18.0/probes_chat.jsonl`. Means of three seeds:

| size | bench, template | bench, corpus | `chat` | template valid / probe | `para_seen` | `para_new` | `grounding` |
|---|---:|---:|---:|---:|---:|---:|---:|
| S, 8.9M | 215.3 ± 7.5 | 226.3 ± 10.2 | 66.7/120 | 81.9% / 78.4% | 40% | 29% | 27% |
| M, 17.3M | 231.0 ± 11.4 | 238.0 ± 7.0 | 70.3/120 | 85.3% / 81.5% | 43% | 29% | 26% |
| L, 36.3M | 254.0 ± 3.6 | 252.3 ± 8.4 | 78.7/120 | 87.4% / 83.1% | 41% | 28% | 28% |

- **Size moves the bench.** L passes 23 questions more than M in the template, where S → M added 16, and 14 more in the corpus layout. Its seeds vary less. It also passes 8 more `chat` cases, and `count` rises from 14 to 20 of 30.
- **Size does not move the probes.** A fact asked the way the records ask it is answered about 40–44% of the time at every size. The same fact asked another way is answered 28–29% of the time. A world sentence wins over the text about three times in four. Room makes the model better at what the corpus shows, not at wordings it never shows or at choosing the text over the world. Those come from the data: levers L1 and L2, tried at L.

### Wordings and pretend at L

Levers L1 and L2 of the [dialogue proposal](../docs/proposals/dialogue.md), tried at L. Datasets 0.22.0 (#450, #453) word each main question four to seven ways and add 300 `pretend` records a language, where a game or a tale turns a geography fact around. [`cloud-size-l.yml`](cloud-size-l.yml) trained L at three seeds on 0.22.0 and, as the baseline, on 0.21.0, the release before it. Six runs of 51–55 minutes on an RTX 3090 cost $1.17. Each run's bench, in its `eval/d<version>/bench_chat.jsonl`, now holds the probes too: 495 questions and the 386 of the two probes. Means of three seeds:

| datasets | bench, template | bench, corpus | `chat` | template valid / probe | `para_seen` | `para_new` | `grounding` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.21.0 | 229.7 ± 11.4 | 235.7 ± 9.2 | 72.3/120 | 85.2% / 77.8% | 43% | 32% | 26% |
| 0.22.0 | 233.3 ± 4.5 | 238.0 ± 5.2 | 74.7/120 | 85.4% / 78.7% | 44% | 32% | 34% |

- **Pretend moves grounding, in geography only.** Seventeen of the 66 grounding questions are about places and languages. In them a text says that a family in Paris speaks only Polish at home, or that in a game the capital of France was Rome. L answers 1.7 of those 17 from the text on 0.21.0 and 5.7 on 0.22.0, and every new seed beats every old one (2, 1, 2 against 6, 5, 6). Questions about names that are also places, such as a cat called Tokyo, stay at 1.7 of 8. Questions about the physical world, such as a glass that falls on a bed, go from 14.0 to 15.0 of 41, which is within the seeds' spread. The pretend records cover geography only, and the model keeps to the text where it was shown to, no further.
- **More wordings do not reach new ones.** A fact asked the way the records ask it is answered 43% of the time on 0.21.0 and 44% on 0.22.0. Asked three ways no record uses, it is answered 32% of the time on both. Four to seven lead-ins a question («Цікаво, …», «Підкажи, …», "Do you know …") do not teach the model to read the probe's own wordings.
- **The rest holds.** The bench gains 3.6 questions in the template and 2.3 in the corpus layout, both within the seeds' spread. `chat` gains 2.4 of 120.
- **L lost ground between 0.18.0 and 0.21.0.** On the same 495 questions, the same recipe passed 254.0 in the template on 0.18.0 and 229.7 on 0.21.0. `count` falls most, from 59 to 39 of 90 over three seeds, in cases such as five pears with two given away. Between those releases, 0.20.0 moved the records holding the held-out facts to `probe`, and 0.21.0 added book vocabulary. These arms do not say which change cost it.

### Pretend beyond geography at L

The second step of lever L2. With pretend records about geography only, L kept to the text in geography and nowhere else (F36). So datasets 0.23.0 (#457, #458) add 206 records a language: things of the science world turned around (a ball alive, a table that sinks in a tale) and pets named as capitals («Кота звуть Каїр. Зараз Каїр лежить на ліжку.»). The probe's own names (Tokyo, Sofia, Kingston, Santiago) and its metal key stay out of them. [`cloud-size-l.yml`](cloud-size-l.yml) trained L at three seeds on 0.23.0, against the three on 0.22.0. The first machine of seed 1 could not send its results home, so that seed was trained again on another machine. That cost $1.24. Means of three seeds:

| datasets | bench, template | bench, corpus | `chat` | template valid / probe | `para_seen` | `para_new` | `grounding` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.22.0 | 233.3 ± 4.5 | 238.0 ± 5.2 | 74.7/120 | 85.4% / 78.7% | 44% | 32% | 34% |
| 0.23.0 | 229.3 ± 2.9 | 238.3 ± 9.1 | 70.7/120 | 85.6% / 78.3% | 44% | 32% | 29% |

The grounding questions passed, by kind, in each seed:

| datasets | geography (17) | names that are places (8) | physical world (41) |
|---|---|---|---|
| 0.22.0 | 6, 5, 6 | 2, 2, 1 | 13, 11, 21 |
| 0.23.0 | 5, 3, 5 | 1, 3, 3 | 10, 14, 13 |

- **Nothing moves.** The new records cover the same kinds of question as the probe's names and physical world, yet neither kind moves. A pet named Cairo or Lima in the records does not help with the probe's cat or dog called Tokyo. A table that sinks in a tale does not help with the probe's metal key that floats. Geography, which the new records do not touch, goes from 5.7 to 4.3 of 17. The bench and `chat` stay within the seeds' spread.
- **So the gain of F36 is tied to its facts.** The 0.22.0 records turned around the very facts the probe's geography asks about. «Dzieci się bawiły i ustaliły, że Bukareszt to stolica Francji» and «W grze… w Paryżu mówi się po japońsku» are in train, and the probe asks for the capital of France in a game and the language of a family in Paris. Where the facts of the records and those of the probe differ, L does not carry over keeping to the text.

### Whole conversations with per-language quotas

[The dialogue recipe](../experiments/dialogue/README.md) draws ten
context-dependent moves in six languages, reserves complete chat rows
and checks every answer from the user turns. Use
`python -m training.audit_dialogue --out nsm/out/fresh-run` to count
the delivered records and shifted targets before starting a model run.
The opt-in profile has its own fixed chat budget. The in-place sampler
below still runs on the remaining ordinary replay rows.

### Contrast families

The standard trainer draws 64 batches per ordinary domain and language plus
32 journal batches per language across the run. The eight ordinary domains include
[dependency](../experiments/dependency/README.md), where the reader infers
the winning move from a previous round and applies the rule to new players.
Each question opens a
standalone chat with its full story. The same world also has a multi-turn
chat. The stream uses the training split only. The six languages share
split ownership with the [held-out pairs](../docs/contrast.md).

The standard stream also includes seven [direction panel tasks](../docs/contrast.md#direction-panels)
with 432 independent chats per task and language. Their 1,638 complete
families add 18,144 chats in six languages. Each chat asks one question.
The combined override and second link appear only in the probe.
Each panel task has a separate cell in `dataset.contrast`.

Six [role binding tasks](../docs/contrast.md#role-binding) add 456 families
with 6,144 standalone chats across the six languages. They ask for a
position, a participant, an operation or a letter. New runs interleave
these families with the existing draw and keep the same token cap.
Resuming a checkpoint retains its saved domain list and shuffle.

The trainer spreads the draw across the main epochs and the chat phase
in proportion to their step counts. The bundled plateau recipe can stop
inside a main epoch, so it uses the chat phase alone. Each new chat
starts after a record separator in unused space. Each row takes at
most one new chat. Skills, book rows and rows past the step cap are
excluded. Existing tokens, labels, access
rotation and step counts stay intact. Only assistant answers and their
turn endings add loss. Packing and the extra supervised tokens cost time.

A batch that cannot fit in full waits for the next window. A run can
add up to 14 million tokens. Check `dataset.contrast` in `run.json`
for planned and delivered batches, actual chats, targets, occupied
tokens, per-language and domain counts and each window's digest.
After the final window, `shortfalls` lists the missing family counts by
language and task, including undrawn families. A nonempty map also
produces a warning with the final window's token cap and draw counts.
Short runs can leave some batches out. Smoke runs request eight
ordinary domain batches, one four-chat panel family and one eight-chat
binding family. The chat template is available on exported
weights that read these chats, even on a recipe without a chat phase.

Ordinary runs have `-families` in their name. Resuming a seven- or eight-domain
contrast checkpoint preserves its original draw, even when saved
during the first epoch. For a control or to resume
a checkpoint from before this default, pass `--no-contrast`, set
`[data] contrast = false` in a regular recipe or use `no_contrast: true`
in the cloud queue. The two fixed dialogue experiments keep their own
mix. [`l-dialogue.toml`](configs/experiments/dialogue/l-dialogue.toml) measures
dialogue alone. [`l-families.toml`](configs/experiments/contrast/l-families.toml)
reserves entire replay rows for the original seven domains and journal
with a fixed 3,072-step chat phase. Its [CPU comparison](../docs/contrast.md#fixed-replay-experiment)
measures that experiment separately.

### Fresh instructions within the planned steps

All model sizes, including the legacy decoder, draw fresh six-language
instructions by default. The trainer fills spare space in at most 768
eligible rows once per run. It tries half of those rows by default, up
to 384 instructions. The run suffix is `-inplace0.5`. Pass
`--instruction-rate 0` or set `[chat] instruction_rate = 0` to opt out.

- With a chat phase, use its existing loss on assistant turns. The
  selected rows exclude skills and book questions.
- Without one, use the last planned main epoch (the first for a plateau
  run that could stop early). Keep the original main loss and train only
  the answer and close of the inserted record. Use the corpus layout
  unless this recipe already trains the chat template. Skip skill rows,
  book passages and rows past the step cap.

Both paths keep the optimizer, learning-rate schedule and number of
steps. A standalone `training.chat_phase` continuation of this model
requires an explicit positive rate to add instructions again. The old
96-step L continuation and the matched replay comparison are described
in [the retention study](../experiments/refinement/README.md).

The rate limits the fraction of NSM rows that can receive an extra
conversation, one per row. The rows with most free space are selected
first. Within those rows, the tightest space gets its draw if it fits
or a shorter one, leaving room for longer questions. A conversation
that cannot fit with its separator is skipped.
Insertion preserves the original tokens, masks and symbolic skill rows
within the selected phase. The extra supervised targets change the gradients. Check
`dataset.chat_instructions` in the run metadata for the realized counts
by task and language, phase, tokens inserted and supervised answer tokens.

The generator balances the configured languages and both answer
positions in shuffled cycles. The earlier four-language L recipe used
96 label targets out of 384. When all six supported
languages are present, 48 of the name requests instead ask for the
corresponding letter, for 144 label targets in total. This preserved
both formats on the six-language book checkpoint. Smaller language
sets use the four-language mix. This choice is based on the tested
checkpoints and does not isolate a language effect.

Of 384 attempts, 144 ask related questions without choices
([F40](../experiments/README.md#key-findings)). In every 16 draws per
language, three former `fact_name` slots and three `find_name` slots hold
six independent exchanges about the same two people. The other 240
prompts keep their positions in the draw stream at the same seed.
The six-language window keeps all 144 label targets and includes 24
explicit `find_name` lookups. Restoring 48 more lookups within this
budget would displace two exchanges per scene or cut other tasks.
F40 compared whole mixes and did not isolate the effect of this count.
Check both formats when measuring the effect on models.
As with any instruction, a row that lacks space can skip a member.

With all six languages enabled, each language gets four different
name pairs and 16 distinct predicates per window. Every group asks
for a missing word and an unprompted name, changes one fact and adds
a distraction in a separate version. One more exchange rephrases
either the question or the fact. The last asks about the other person
in either the original or the changed text. All four combinations occur.

| Task | What the reader must do |
|---|---|
| `fact_gap` | Use the book questions' `gap_open` wording and four-letter minimum. Recover the name once, an interior word twice and the final word once per four groups. |
| `fact_open`, `fact_other` | Answer two different questions about the very same text, one per person. |
| `fact_reword`, `fact_retold` | Give the same answer when the question or the relevant fact is rephrased. |
| `fact_changed`, `fact_kept` | Read a version where one fact belongs to the other person. Answer the original question with the new name and identify the original person by a fact that stayed put. |
| `fact_extra` | Answer the original question with an unrelated fact added about the other person. |

Both names remain in both versions. Each person keeps a fact, and
the grammar joins two facts about one person into a single sentence.
Each exchange starts with its own text. The six draws are shuffled.
The [generator](../nsm/core/grounded.py) uses seven `logic` predicates
and nine more with only positive singular forms for fresh questions.
Reading and sleeping stay outside the stream for the diagnostic below.
A predicate with only one usable wording can support a scene but cannot
be the fact that is rephrased. If a predicate is missing, the audit
reports it. The generator can reuse a supporting fact across scenes
after exhausting the available predicates. Within a scene the four
facts must still differ. The entire group shares the existing
name-pair split and is redrawn together on a probe hit.
`python -m nsm.validate --scenario form` solves samples of the fresh
stream from the text alone. These draws are made during training
and do not add records to a dataset release. Their effect on model
accuracy remains unmeasured.

The four-language mix gives six scenes per language in 384 draws.
The 30 questions asking for names target each person 15 times.
Three gaps fall inside a sentence. The remaining three split one
and two between the first and last word, in either order.

The remaining draws use numbers, names and actions, change the question
and choice order, and vary whether the requested output is the
content or its label. Each prompt occurs
at most once in a phase. A canonical pair hash holds out both orders
and both targets together. Fresh training draws also pass the release's
probe check. If either the answer or the prompt includes a reserved
name, the generator retries the same task, language and answer position.
A fixed seed reproduces the draws within this revision. Earlier runs
used the unfiltered stream (see [F40](../experiments/README.md#key-findings)).
The wordings live under `choices` in the [grammar files](../nsm/langs)
for de, en, es, fr, pl and uk.
Only the languages of the source model are used.

Run `python -m training.check_instructions <run>` on a finished model
to check the two answer formats separately. In each language, 24 pairs
of names appear in unfamiliar prompts. The model either receives the
target name (`named`) or has to identify who is reading or sleeping
(`fact`). It must return the name (`word`) or the matching letter
(`letter`). The first count scores complete replies. The second counts
scenes where both targets were answered correctly in both option orders.
Pass `--no-options` to remove choices and ask for both names. The
`unchanged` count reports scenes where all replies were the same after
normalizing case and punctuation. These checks use familiar names and
do not enter the main benchmark.

### Each fact in many forms at L

Paths 1 and 2 of the plan against the wording gap (F33, F36): datasets 0.24.0 (#465, #466, #472) say each fact and each question about it in several forms of sentence, not in one with a lead-in, and put a story's sentences together from independent choices. A relation is said in 4 to 10 forms instead of 1 or 2: another verb, another construction, both directions, a fact told in a dialogue. A question asks any slot, a choice of two, a follow-up with the place left out, or an indirect request. The probe's own questions are in no split. [`cloud-size-l.yml`](cloud-size-l.yml) trained L at three seeds on 0.24.0, against the three on 0.23.0; 34 and 48 minutes a run on an RTX 3090, 115 on a slow one, $0.90. The bench is the one the 0.23.0 runs were asked, from before #470 added its longer conversations. It was asked in the template only, on the CPU in bf16, as the GPU was taken: asked again on the CPU, a 0.23.0 model passed the same questions as on the GPU, except one `chat` case (71 against 72). Means of three seeds:

| datasets | bench, template | `chat` | `para_seen` | `para_new` | `grounding` |
|---|---:|---:|---:|---:|---:|
| 0.23.0 | 229.3 ± 2.9 | 70.7/120 | 44.2% | 31.9% | 28.8% |
| 0.24.0 | 243.7 ± 4.7 | 74.7/120 | 44.2% | 35.8% | 31.3% |

Each seed:

| datasets | bench, template | `para_new` |
|---|---|---|
| 0.23.0 | 231, 226, 231 | 31.7%, 32.1%, 32.1% |
| 0.24.0 | 249, 242, 240 | 37.1%, 35.8%, 34.6% |

- **New wordings rise for the first time.** A fact asked three ways no record uses is answered 35.8% of the time instead of 31.9%, and every new seed beats every old one. Asked as the records ask it, it stays at 44%, so the gap closes from 12 points to 8. Four to seven lead-ins a question (F36) left it where it was.
- **Most of the gain is on wordings the corpus still does not use.** For 12 of the 240 probe questions, the first two words or the last two became common in the questions of train (20 or more) where they had been rare: Spanish «Dime quién…», «¿Sabes…», Ukrainian «… де?». They rise from 44% to 58%. The other 228 rise from 31.3% to 34.6%, about four fifths of the gain.
- **The bench rises across skills.** 14.4 questions more in the template: `chat` +4 of 120, and two each in names, translation, time, plans and people. `relation` loses 2 of 19 and `symbolic_numbers` 1.3 of 12, within a seed's spread.
- **Cost.** The corpus grows 0.5–0.8% in tokens a language, and a run takes the same time.

### Longer conversations at L

Lever L4 of the [dialogue proposal](../docs/proposals/dialogue.md). Datasets 0.25.0 (#478, #479) add corrections from the user («Ні, я про ключ.», «Вибач, я хотів дізнатися про Уляну.»), a pronoun two turns back, and longer chats. Some of those go back to their text at the end, and some ask which capital came first. The bench cases came first (#470): ten chats in each language, skill `thread`, whose last turn points back.

[`cloud-size-l.yml`](cloud-size-l.yml) trained L at three seeds on 0.25.0 and, as the baseline, on 0.24.0, the release before it. By then main's L recipe had instruction rows in its chat phase (`instruction_rate` 0.5, #471), so both arms are `qwen3-l-c-e10-instructions0.5` and compare with each other, not with the runs above. Six runs of 41–50 minutes cost about $1.1. The bench was asked in the template only (the runs table's bench column is the template's for these six). Means of three seeds:

| datasets | bench, template | `chat` | template valid / probe | `para_seen` | `para_new` | `grounding` | `thread` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.24.0 | 228.3 ± 2.5 | 70.7/120 | 84.8% / 77.7% | 38% | 31% | 28% | 10.7/44 |
| 0.25.0 | 237.3 ± 5.1 | 74.7/120 | 84.9% / 77.8% | 43% | 34% | 35% | 15.0/44 |

Each seed's `thread` and bench:

| datasets | `thread` | bench, template |
|---|---|---|
| 0.24.0 | 10, 14, 8 | 231, 228, 226 |
| 0.25.0 | 18, 15, 12 | 243, 236, 233 |

- **The thread rises where the records teach it.** Corrections about where a thing is go from 1 to 6 of 12 («Ні, я про ключ.» after «Де він?»), and which capital came first from 0 to 5 of 12. A correction that asks again how many someone has goes from 0 to 2. A pronoun two or three turns back moves little (13 → 15 of 24). So do a correction about what a person took (2 → 2), a story asked again after two other topics (2 → 1), and «А друга?» (5 + 0 → 5 + 0), which no record teaches.
- **The rest rises with it.** Every 0.25.0 seed beats every 0.24.0 seed in the template. That is 9 questions more of 495, `chat` +4 of 120, and new wordings 31% → 34%. The text over the world goes 28% → 35% too, with no grounding record added. The likeliest cause is more chat to read: `followup` grows from 1200 to 2000 records a language, and three in ten chats get a topic more.
- **The baseline's recipe costs bench.** On the same 0.24.0, L without instruction rows passed 243.7 in the template (the section above), and with them 228.3.

### Longer conversations at L, second round

The moves the first round did not teach (F43): a story asked again after two other topics, «А друга?» of the second of two things of one kind, and how many the other person has, asked bare or as a correction («А в Остапа?», «Ні, я про Данила.»). The records came in #494, released in 0.28.0. The bench cases came first, in #487: five more `thread` cases a language, and the fifteen in German and French.

To measure the records apart from what main changed since, the test arm is a local build of 0.26.0 with #494 (`0.26.1`, not a release). Both arms are L with main's recipe of that day, on six languages and the Value + Gated Attention decoder. There are three seeds on 0.26.0 (`-l4base`) and two on the build (`-l4b`); the third seed's machine was too slow and was stopped. That cost about $2.5.

| arm | bench, template (495) | `chat` (120) | `para_new` | `grounding` | `thread` (96) | the five new moves (20) |
|---|---:|---:|---:|---:|---:|---:|
| 0.26.0 | 230.0 (234, 227, 229) | 72.0 | 36% | 33% | 25.3 (30, 29, 17) | 2.3 (1, 3, 3) |
| 0.26.1 | 232.0 (235, 229) | 71.0 | 33% | 38% | 33.0 (32, 34) | 3.0 (5, 1) |

- **The new moves do not move.** In uk, en, es and pl, all seeds together, the five moves pass 7 of 60 before and 6 of 40 after. Asked bare («А в Остапа?»), how many the other person has is 0 before and 0 after. The likeliest cause is how rare the moves are. Of the 83,222 Ukrainian train records, 172 ask how many of the other person, 47 say «А друга?», and 68 chats ask a story again at the end. The first round's corrections were in about 800 records a language.
- **The thread probe rises, but not on them.** It goes from 25.3 to 33.0 of 96, with two seeds against three and a baseline spread of 17–30. The gain is in moves the first round already showed: a correction of how many (1 of 12 → 4 of 8), «А друга?» of a book (5 of 12 → 7 of 8), and the German and French cases (8.3 → 12.5 of 32).
- **The rest holds.** The bench is level, 230.0 and 232.0.

### Book vocabulary at L

Path 3 of the plan against the wording gap: datasets 0.26.0 (#473, #485) add about 2,400 senses of the training books a language, each defined through simpler words, and the `vocabulary` records. The share of the books' word tokens the train text has rises by 5.6–9.9 points, and the corpus by 6–7% in words. [`cloud-size-l.yml`](cloud-size-l.yml) trained `l-c-e10` as it stood after #480 (Value + Gated Attention, the instruction rows and the short refinement; four languages, before #486) at three seeds on 0.25.0 and on 0.26.0, from the same training code and bench (`f2b77be4`). Runs took 43–53 minutes on an RTX 3090; both launches cost $1.35. One 0.26.0 machine trained its seed but could not send it home, so 0.26.0 has two seeds. The bench was asked in the template on the CPU, as for F42.

| datasets | bench, template | `chat` | `para_seen` | `para_new` | `grounding` | `thread` |
|---|---:|---:|---:|---:|---:|---:|
| 0.25.0, three seeds | 244.0 (243, 233, 256) | 75.7 | 45.4% | 37.4% | 31.8% | 33.3% |
| 0.26.0, two seeds | 236.0 (233, 239) | 77.0 | 46.9% | 36.5% | 26.5% | 46.6% |

- **The bench and the probes do not move.** Every 0.26.0 seed falls within the spread of the 0.25.0 seeds on the bench, `chat`, `para_seen` and `para_new`. The baseline's own seeds differ by 23 questions.
- **The thread probe rises in both seeds.** Its 44 questions of #470 are passed 45.5% and 47.7% of the time on 0.26.0, against 29.5–36.4% on 0.25.0. Conversations now draw the book senses for their definitions, but two seeds are too few to call this an effect.
- **The 0.25.0 runs are not committed.** Their ids are those of F43's runs, which trained the same recipe name with the Qwen3 decoder earlier the same day (`common.run_name` does not name the decoder). Their numbers are in the table above. Such a launch is now refused: see [Run ids](#run-ids).

The bench asks in the corpus's own words, but the vocabulary was made for text written by people. The same five models were therefore asked F37's Belebele (885 questions in each of the four languages) and SVAMP (1,000 problems in English) with `python -m training.skills_over_text.human ask`; `table --runs` read the 0.25.0 runs from outside `training/runs`. The questions were asked on the CPU in fp32, both versions the same way: the GPU was busy with other work, and bf16 matrix products on this CPU are about 80 times slower than fp32. A model took 21–27 minutes. There was no training and no cloud. The per-seed tables are in [skills_over_text/human.md](skills_over_text/human.md).

| datasets | Belebele choice, %: en / uk / pl / es | all four, % | SVAMP, of 1,000 | words of a Belebele passage the train text has, %: en / uk / pl / es | SVAMP problems with 90% of their words known |
|---|---|---:|---:|---|---:|
| 0.25.0, three seeds | 26.5 / 27.5 / 26.2 / 25.8 | 26.5 (25.4, 27.0, 27.2) | 36.7 (30, 34, 46) | 71.9 / 51.5 / 52.5 / 69.9 | 306 |
| 0.26.0, two seeds | 27.2 / 29.2 / 26.7 / 26.0 | 27.3 (26.6, 28.0) | 27.5 (27, 28) | 81.0 / 64.4 / 64.5 / 79.2 | 549 |

- **The vocabulary is in the text, but the models do not read better.** The train text now has 9–13 more points of a Belebele passage's words and 243 more SVAMP problems almost whole. Over the four languages, 0.26.0 picks Belebele's right option 0.8 points more often than 0.25.0. The 0.26.0 seeds lie inside and just above the 0.25.0 seeds' range. Resampling the 885 items gives the difference a 95% interval of −0.4 to +1.9 points, and the seeds alone a standard error of 0.9. Three seeds against two cannot tell 0.8 points from nothing. They make a gain of more than about 3 points unlikely.
- **Both versions answer at the edge of a guess.** Chance is 25%, ±1.5 points for one model, and F37's models picked 25.6–27.9%. Ukrainian, whose coverage rose most, rises most: 27.5% → 29.2%. Yet the items whose words the vocabulary added most do not gain more. Split into thirds by coverage gain, no language rises with the gain: in Ukrainian, the third that gained least goes 26.2% → 30.5%, the third that gained most 29.7% → 28.8%.
- **Written replies still do not answer.** 6–8 of the 3,540 replies name the right option before the others in both versions, and 0–2 of the 76 number questions get their number.
- **SVAMP falls, from 36.7 to 27.5.** Both are below the 77 that a reply of «2» every time scores. 0.26.0 says a number to 91% of the problems, against 96–98% before. On the 243 problems whose words only 0.26.0 has, it answers 8 and 10, against 6–16.
- **Ukrainian replies mix alphabets more.** A Latin letter appears in 199 and 204 of the 885 Ukrainian replies, against 129–148 before. Asked in how many EU countries H5N1 was found (right: «У семи»), a 0.25.0 seed says «Так.» and a 0.26.0 seed «Йишиістька.». In English, the same seeds say «49 anden.» and «Five.».

## Budgets and sizes

How long to train and at what size comes from one law over every run in
`runs/` ([docs/proposals/scaling.md](../docs/proposals/scaling.md), a
draft until the owner approves it; F57). The law is
logit(valid answers) = level + 0.279·ln N + 0.296·ln D. N is the
parameters without the embedding, D the tokens of the main phase, and
the level is one number per recipe. Blind, from one S run of a recipe,
it predicts the recipe's other sizes and budgets within 0.63 points. On
a 3090 a size doubling costs less time than an epoch doubling up to
about L, so size pays first. A new release or decoder needs one S run
at 10 epochs to calibrate. Its tools:

```sh
python -m training.law [--metric probe] [--show 0.35.0]  # fit on every finished run; the blind check
python -m training.plan <run> --minutes 60              # each size's epochs and answers for an hour
python -m training.plan <run> --target 80               # the cheapest size and budget to 80% valid
python -m training.scaling gains                        # each recipe's final answers against its constant phase
python -m training.scaling fit 10=81.0 20=84.2 40=86.0 --gain 1.5   # one size's curve, and its knee
python -m training.scaling fixed <old runs> <new runs>  # the release check: records both releases share
python -m training.timing <configs> --batches 32,64,128 # steps a second of each size and batch, one GPU
```

- **`law`** takes one point from each finished run (N, D, and the
  answers of the last evaluation before the chat phase). It fits the
  shared exponents on the recipes with several sizes or budgets, and
  keeps the form (logit, power or linear) whose blind check misses least.
- **`plan`** takes a finished run of the recipe to plan: the run gives
  the recipe's level and the tokens an epoch reads. For each size of the
  ladder, the trained ones and XL and 2XL after them, it prints the
  tokens, epochs, minutes and predicted answers. Time is
  `training.timing`'s fit (0.93 µs + FLOPs / 46 TFLOP/s a token on a
  3090) times what the recipe's own runs spend beyond the steps.
  Anything outside the evidence is marked: larger than any trained
  model, or fewer tokens a parameter than any trained run.
- **`gains`** groups the seeds of each recipe in `runs/`. It prints the
  final valid answers, the answers at the end of the constant learning
  rate, and what the decay adds. On every recipe so far the decay adds
  6–9 points, at any budget, size or release.
- **`fit`** fits score(E) = top − b·E^−β and names the knee: the budget
  from which one more doubling adds less than `--gain`.
- **`fixed`** compares two groups of runs, each a recipe's seeds on one
  release, on the valid records whose text both releases share, by type.
  L on 0.18.0 against 0.21.0 gives −1.07 points, with seeds' sd of 0.28 and 0.09.
- **`[train] periodic`** plans every ten epochs of the release as the
  ten-epoch run plans them: the early boost, a ten-epoch run's contrast
  chats for every ten epochs, and a ten-epoch run's chat phase. Runs of
  10, 20 and 40 epochs then share their first epochs and differ only in
  how long they read. At 10 epochs the plan is the recipe's own. On a
  fresh pool (`[data] pool`) the access rotation advances K epochs in each
  pool epoch, as a run on the release reads it. The `-scale` configs are
  the ten-epoch recipes with it, for [cloud-scaling.yml](cloud-scaling.yml).
- **`--bench`** asks the chat bench before a run is done, for the cloud.

## Micro-batches

A step reads `[train] batch` rows (32 of 512 tokens). The GPU holds every
row's activations until the backward pass, so the batch, not the weights,
fills a 24 GB GPU first. On an RTX 3090, 2XL (about 100M parameters)
trains at batch 32 with room to spare. 3XL (about 210M) trains at batch
32 too, but only just: PyTorch's allocator reached the 24 GB nine times
in the run, with 17 to 480 MB free, and got through each time by
releasing its cache. A larger dataset, whose epoch the trainer keeps on
the GPU, or a larger model would not fit.

`[train] micro_batch = m` takes each step's rows m at a time: forward and
backward on m rows, then the next m, and one optimizer step for the
whole batch. Each part's loss is weighted by its share of the step's
targets, so the gradient is the whole batch's. Only the rounding of its
sums differs (`training.test_micro_batch`). The steps, the learning rate
and the data stay the same. So the key changes memory, not the recipe,
and `training.law` counts a run with it as the same recipe. The chat
phase takes its steps the same way.

Use it only where the batch does not fit, or fits only just:

- **A 24 GB GPU** (RTX 3090 or 4090) needs it from 3XL up.
  `3xl-c-e10.toml` sets `micro_batch = 16`, which leaves room for the
  data to grow.
- **A GPU with more memory** (48 GB and up) trains the same config
  without it. Remove the key there: the same step costs a few percent
  less time without it.

Smaller passes use the GPU a little less well. 3XL trained twice on
0.36.0, at batch 32 and with `micro_batch = 16`, from the same seed
([F62](../experiments/README.md)). Two passes cost 5% of the text
phase's throughput: 30.0k against 31.5k tokens a second. The two runs
learned the same: their text loss agrees to the third decimal in every
stretch of 10,000 steps, and their valid answers end at 83.73 and
83.78. Activation checkpointing would save memory too, but at about
30% more time.

## The mix of the data

A config may also change which records an epoch reads, for experiments
on the mix: `[data] weights` reads a record type several times an
epoch, or not at all (`{symbolic = 0}`); `[data] first` reads a type's
records in passes before the first epoch; `[train] steps` trains an
exact number of steps, so arms on different mixes see the same number
of tokens; `[train] eval_steps` and `eval_types` add evaluations inside
epochs, with sums per record type. A config without them trains as
before (`training/train.py` says more, `python -m unittest
training.test_mix` tests them). [foundations/](foundations/README.md)
uses them to ask whether the symbolic records make the rest of the
corpus learn faster: at this scale they do not.

### Access rotation

Starting with datasets 0.33.0, `training.train` rotates the standalone
knowledge questions in the main text phase by default. The release
files still give one bounded pass (up to 4,096 records per language
across the splits). Each language's `access_pool` in `stats.json` pins
the complete inventory. The trainer rebuilds it with the generator at
the release's tag `datasets-v<version>`, checks its SHA-256 and caches
it in `training/checkpoints/_access/` (half a minute a language, once).
Code merged after the release may ask more questions (a new concept
brings its definitions), so this checkout's own generator builds the
pool only when the checkout has no such tag, as in a shallow clone.
Cloud packaging sends that cache with the run. Older releases without
a pin keep their original behaviour.

* Each cycle spans ten epochs, independently in each language.
  Include the fixed training questions and expand ordinary relations,
  definitions, examples and their inverses. Keep the bounded selection
  for compass comparisons, lists of names and parts of speech. Leave
  out copy-only gaps and formal anatomy drills. Exclude every prompt
  held by the inventory or the release, even with a different answer.
* Spread distinct answers to a prompt over different epochs. Rotate
  any overflow in later cycles. Every training definition and reverse
  lookup of a definition must fit in each full cycle. Replay the least
  repeated fixed questions with the remaining space. This gives
  basic operations such as counts and calendar steps regular practice.
* Charge the actual layout and closing separator against the fixed
  pass in that epoch, before any explicit type weight. Plain text would
  retain only the question, so those draws use the corpus format (chat
  if it is the only question-answer format configured). A fixed-row
  book mix replaces only rows without rotating questions. The chat
  phase samples the last text epoch alongside its usual dialogue quota.
* `run.json` records the first epoch's corpus counts and, under
  `dataset.access_rotation`, each language's pool, distinct records,
  planned counts, token budgets and hashes by epoch. Resume verifies
  these inputs. A short run sees a prefix. A step cap or early stop
  can leave part of the planned schedule unread. Smoke runs use a
  fiftieth of both pools and skip the full coverage requirement.

For a fixed control, set `access_rotation = false` in `[data]` (the run
name gains `-fixed-access`). To leave the type out, set
`weights = { access = 0 }`. As for other types, a positive weight
multiplies reads and `first` adds separate passes of the fixed questions.

Run `python -m experiments.access_mix.verify` to check a cycle with the
L dialogue recipe's tokenizer and layouts. This reads the actual splits
and checks the packed access tokens, both directions of rare concepts,
the token budget and coverage by operation. The check needs no model.

## Book cognition v2

Every model size gets a [separate block](../bench/books/README.md) at
final evaluation and in both modes of `training.bench`, including runs
without book training. Look for `book_cognition_v2` in `summary.json`
and the full replies in `book_cognition_v2.jsonl.gz`. The block measures
content, instruction following, both option orders and both conditions
of each pair. The existing bench and held-out reading scores keep their
original denominators.

On the [six S checkpoints from #497](../bench/books/RESULTS.md), the
prose and 25% chat-question arms passed 770 and 774 of 1,620 prompts
on content. They passed 23 and 13 of 810 questions in both orders.
Neither passed a full pair in both orders. Both arms read book prose.

## Rule and event transfer

At the end of `training.train` and `training.chat_phase`, chat-trained
weights automatically take this test in the run's supported languages.
Both modes of `training.bench` also evaluate it in chat format when the
selected weights have learned that format. Corpus-only weights skip it.
A tokenizer that cannot represent the answers or a context too short
for the complete suite also skips the block, with a message.

The `transfer` block in `eval/d<version>/summary.json` includes the controls
and per-language scores. `transfer.jsonl.gz` records every question and
its candidate scores. Best weights use the suffix `_best` on both outputs.
On new runs, `run.json` keeps the primary scores in `result.transfer`.
`training.report` lists them in a separate table. Existing benchmark
denominators stay unchanged. Training smoke tests use four depots.

For standalone replay, export the questions without loading a model or
score one or more complete chat runs.

```bash
python -m training.transfer_bench --export training/checkpoints/transfer/cases.jsonl
python -m training.transfer_bench RUN --out training/checkpoints/transfer
python -m training.transfer_bench RUN --langs en uk --smoke --out training/checkpoints/transfer-smoke
```

`RUN` is a run name or an absolute `training/runs/<id>` directory. Each
run gets a `summary.json` and `transfer.jsonl.gz` under the requested
output folder. Use a fresh folder for each suite. Compare runs with
matching `suite_sha256`. The smoke test uses four sources.

At each of 128 depots a rule sends parcels below or above a weight limit
to one of two bins. Swapping the bins changes the rule. Switching from
a lighter to a heavier parcel changes the event. Either change alone
flips the answer. Each of the four questions is a fresh one-turn chat.
The six languages share the same 128 rule instances, with 512 primary
questions per language. These instances test one synthetic mechanism.
Success alone cannot establish transfer to unseen principles in books.

Each cell also has three controls. `reword` changes the event description
while keeping the facts. `absent` removes the source and `wrong` substitutes
the rule of a different depot. Both keep the original answer key and give
the same prompt under opposite hidden laws. A deterministic reader with
full coverage therefore gets exactly 50% right in each control, and no
reader can complete a grid there. Identical prompts are scored once.
These controls test reliance on a source at inference.
Measuring a training effect requires independent, matched checkpoints,
including models trained with omitted and shuffled sources.

- `exact` requires every token of the answer (`1.` or `2.`) and the
  turn stop to be the greedy next token. `rank` compares the two complete
  turns by summed log probability, including the stop. Each candidate
  is scored in its own causal sequence. Neither the answer key nor its
  grid coordinates appear in the prompt.
- `coverage` counts recognized choices. Invalid replies and ranking ties
  miss the item. `law_both` and `event_both` require both answers along
  the respective axis. `law_same` and `event_same` count pairs with the
  same recognized choice across opposite golds, divided by all pairs.
  `all_four` requires a perfect grid. `reword_both` requires correct
  answers to both versions of the same event.
- `source_gain` is the accuracy difference between the source and each
  control on the same weights. The paired 95% bootstrap interval resamples
  depots 2,000 times after averaging translations within each depot. It
  reflects variation across instances of this one task.

On the VG2 S final checkpoint from the 0.33.1 full run (seed 0), exact
answers passed 20 of 3,072 primary prompts. Only 33 replies matched the
requested form, all `1.`. Ranking passed 1,534 prompts. The model chose
the same bin on 91.8% of changed-event pairs. Ranking passed 62 of 1,536
event pairs, 367 of 1,536 rule pairs and none of 768 translated grids.
The source gain in ranking was −0.07 percentage points against either
control, with a paired 95% interval from −0.81 to +0.68 points.

### Composition diagnostics

The same evaluation asks three independent questions about each full
source story at all 128 depots (four in smoke runs). Both rules and
both parcel weights appear at every depot.

1. **Rule** asks which bin takes parcels under the stated weight, e.g.
   510 g. Replies use `1.` and `2.`.
2. **Role** asks whether the parcel weighs less or more than that same
   explicit weight. Replies use `A.` and `B.`, with the mapping reversed
   at half the depots and balanced across the two rule word orders.
3. **Application** reuses the original bin question and its scores. Each
   prompt contains only the story and its own question. The model never
   receives earlier answers.

Across six languages this adds 6,144 questions to the original 9,216
distinct prompts. The scorer also evaluates an empty user turn once
per answer alphabet. `calibrated` ranks by mean token log probability
minus each candidate's empty-turn baseline, including the stop in both.
This can change the application score compared with the original raw
`rank` on the same items. Ties miss. `exact` requires a greedy whole turn.
Unsupported answers, excessive context length or malformed diagnostic
grids leave the primary scores intact. Check `composition_skipped` for
the reason. Errors such as nonfinite model scores still stop evaluation.

`transfer.composition` in `summary.json` reports both modes overall and by
language, with a separate suite hash. `run.json` keeps the overall counts in
`result.transfer.composition`. `steps_transfer.jsonl.gz` holds all three
answers and scores per story. Best weights use `transfer_best` and
`steps_transfer_best.jsonl.gz`. Standalone scoring includes these diagnostics
in `composition` and the same rows file. The export command above writes
the original benchmark questions.

Each unit is a single item, a pair with a changed rule, a pair with a
changed event, or a full grid in one language. A task passes only when
every answer to it in that unit is correct. `both` counts units that pass
rule and role, and `joint` counts those also passing application.
`application_given_both` is `joint / both`, reported as `null` if no
unit qualifies. Check the denominator before comparing checkpoints.
Single answers can be right by chance. A constant bin and a constant
letter yield 50% conditional item accuracy and no eligible pairs or grids.
Translations reuse the same facts. The generated scores table contains
two rows per run. Per-language and per-unit details stay in the summary.

On the same VG2 S checkpoint, all 12,288 original rows matched the
earlier evaluation, including candidate scores. Greedy decoding gave
922 valid role replies out of 3,072. Of the 15 items passing both
prerequisites, none passed application. Calibrated ranking passed 1,513
rule questions, 1,536 role questions and 1,560 applications. Application
passed for 339 of 759 eligible items, 83 of 205 eligible rule pairs and
one of seven eligible event pairs. No full grid qualified. The small
number of eligible event pairs limits conclusions about composition.
One local evaluation took 45.1 seconds for the main probe and another
38.8 seconds for the diagnostic, including row export.

## External books

Every size reads the same six-language book collection by default.
The local trainer and cloud launcher use `common.book_config`, even when
a recipe omits the `[books]` section. The mixed schedule requests 5% of
the text budget for a balanced sample and tries to turn half its passages
into questions. A short passage with no unambiguous question stays prose.
The trainer then [adds missing passages](#full-book-passes) so every
eligible training passage appears in full at least once. This can raise
the book share above 5%. See `run.json` for actual row and token counts.

Pass `--no-books` (cloud `no_books: true`, or TOML `[books] enabled = false`)
to skip both the collection and its evaluation. For a matched comparison,
`--book-schedule none` retains evaluation but uses no book rows. Set
`[books] question_share = 0` for the prose-only comparison.
The default book suffix is `-mixed-full1-q0.5`. See the [pilot protocol](paper/books.md), [credits](../civilization_books/NOTICE.md)
and [selection](../civilization_books/REVISIONS.md).

The default training index adds [constitutional texts](../civilization_books/CONSTITUTIONS.md)
from dataset 0.29.0 and [Spanish and Ukrainian readings](../civilization_books/READINGS.md)
from 0.31.0. The optional `book_supplement` in `datasets/stats.json`
pins one index by path and SHA-256 in 0.29 and 0.30, then an ordered
list of such pins. A custom index selects its own files. Run metadata
saves this choice for replay. In a selection with `section_ends`, the
loader chunks each section independently and uses the same book quota
for all its sections.

The trainer verifies the active manifests and the SHA-256 of every selected
file before reading a cached encoding. Training and evaluation must
have disjoint book IDs across all configured editions and languages.
The loader removes duplicate training passages and passages shared with
the holdout. A local collection can override the root with NSM_BOOKS_ROOT.
Cloud packages use Git-tracked active files, questions and credits.

Run these from the repository root with the training dependencies installed.

```sh
python -m training.books training/configs/s-books.toml --out training/checkpoints/book-costs.json --draws training/checkpoints/draws.tsv
python -m training.train training/configs/s-books.toml --cpu --smoke --book-schedule none
python -m training.train training/configs/s-books.toml --cpu --smoke --book-schedule mixed
python -m training.book_report s-books --smoke --seed 0
```

With `fixed_rows = true`, each sampled passage replaces a packed row.
The sampler reduces all language quotas if even one language runs out
of eligible material. For a comparison with the same step count and chat
budget as the `none` control, use `min_passes = 0` on the mixed arm.

The bundled reading_index is a small extractive check. For independent
questions use the optional --passages export of training.books. Set
books.questions to a JSONL file relative to training/ with fields chunk,
passage, question and answer. This overrides the bundled check. Include
each language and quote a substring of its held-out chunk. A question
and answer must each fit one line and the complete prompt must fit the
context. The validator checks passage provenance, unique questions and
the answer boundary. Independent questions can use paraphrased answers.
The evaluation scores held-out text per token and reading answers exactly,
including their closing token.

### Full book passes

The default for mixed training is `[books] min_passes = 1` at every size.
The light CI job checks every recipe with `training.test_book_defaults`.
For the previous sampled mix set `min_passes = 0`, pass `--book-min-passes 0`
or set `book_min_passes: 0` on a cloud run. Zero keeps book training and its
evaluation enabled. It also keeps the old run name for `--resume`. Replaying
saved metadata without the field always uses the historical zero.

```sh
python -m training.train training/configs/experiments/book_pass/s-books-prose.toml
python -m training.train training/configs/experiments/book_pass/s-books-prose.toml --book-min-passes 0
```

The trainer first builds the usual mix, including the same NSM rows,
in the same order, as the same recipe and seed with this option off.
With `fixed_rows = true` this keeps the original replacements. To retain
every NSM row of a books-disabled run, use `fixed_rows = false` instead.
Then the trainer inserts missing passages throughout the run. Each
additional row contains the whole passage. The share, language quotas
and work cap apply to the sampled mix. The extra rows follow the actual
distribution of the eligible, deduplicated training passages. Held-out
works stay excluded. A pass spans all epochs combined.

An excerpt with questions counts toward `max_passes` but never toward
`min_passes`. Conversions leave space for the required prose reads.
With both limits equal, all main book rows are prose. Chat questions
remain separate. The plan checks every passage before training and
records `extra_prose_rows`, `full_passes`, total draws and actual token
shares under `dataset.books` in `run.json`. These counts describe the
plan. Only a completed run has consumed the full schedule.

This costs extra optimizer steps. The chat phase scales with the new
step count. Run names include `-full1` for one required pass. The
[`cloud-books-full.yml`](cloud-books-full.yml) comparison on 0.30.0 kept
the NSM targets identical within each seed. The full pass cost 8.49% more
updates including chat. See the [paired S results](../experiments/book_pass/README.md).

Full passes require whole epochs. A mixed recipe with a step cap or
plateau stop must explicitly set `min_passes = 0` to preserve its budget.
Such a run can finish partway through its plan. A smoke check defaults to
zero so that it stays small. An explicit one reads the entire book pool
even in smoke mode. The `none` and `levels` controls read no books.
The experimental `ordered`, `staged` and `books_first` schedules use the
sample only. A positive minimum requires `mixed`.

For example, replaying the main schedules of both S recipes from
[#497](https://github.com/Nayjest/llm-training-corpus-nsm/pull/497)
on datasets 0.26.0 with one required pass gives the following plans.
The two recipes differ in the chat phase. All 88,411 eligible passages
are present in full for every seed. Counts depend on the release,
tokenizer and context length.

| Seed | NSM targets in either plan | Base steps | Extra prose rows | Steps with full coverage |
|---|---:|---:|---:|---:|
| 0 | 369,111,984 | 26,650 | 67,815 | 28,769 |
| 1 | 369,051,723 | 26,646 | 67,814 | 28,765 |
| 2 | 368,951,487 | 26,643 | 67,824 | 28,762 |

### Long book rows

`[books] context = 2048` reads the book passages in rows of 2,048 tokens
while the corpus's records keep their rows of the model's context, 512.
The corpus's records are short, about 90 tokens, so a longer row would
only put more unrelated records before each of them, at the price of
attention over the whole row. A book passage is the text that gains from
a longer row: the model then reads four times as much of a book at once.
The four release sizes (`s-c-e10`, `m-c-e10`, `l-c-e10`, `2xl-c-e10`) set
it; the studies that load them as their base (`confirm_sat`, `fast_study`)
take it out again, so their recipes stay the ones they archived.

- **The passages.** The books are cut at the model's context as before,
  deduplicated against the held-out books there, and then up to four
  consecutive passages of one section of a document are read as one, of
  at most 2,046 tokens (`books.joined`). Held-out passages, the reading
  questions and the question tests keep the model's context, so their
  scores stay comparable with every other run.
- **Questions.** A passage turned into questions (`question_share`) is
  asked as before, in rows of the context: each passage it joins gets
  its own excerpt and questions, or stays prose where it gives none, in
  its own row of the four. So a run asks as many questions of the books
  as one without long rows; only prose is read in long rows.
- **The rows.** A passage's row spans four rows of the epoch
  (`BookSchedule(span=4)`): the schedule counts in units of four rows,
  an NSM unit being four consecutive NSM rows in their packed order. A
  step still reads 16,384 tokens, and the NSM rows keep their order; an
  epoch's last unit is filled up with at most three empty rows.
- **The step.** A batch with prose passages reads its short rows and its long
  rows in separate passes, each weighted by its share of the batch's
  targets, so the gradient is the batch's (`long_step`, tested against
  reading the two apart in `training.test_long_rows`). With
  `[train] micro_batch` the short rows go that many a pass and the long
  rows as many as hold that many tokens. The compiled decoder takes the
  few shapes this gives.
- **The time.** Only the prose rows pay for the longer attention, about
  half the book rows and 5–6% of the tokens. By the time model of
  `training.plan` that is under 1% more time at 2XL, where reading
  everything in rows of 2,048 would cost about 14%; a batch with a long
  row also takes two passes, a few percent more. With [vg6.1](#vg61), [vg7](#vg7), [vg8](#vg8), [vg8.1](#vg81) and [vg9](#vg9) the
  rows of 512 keep the fused DeltaNet-2 kernel, which takes only rows of
  512; the long rows use the PyTorch recurrence and so lose its 4–11% on
  their 5–6% of the tokens. Not yet measured on a GPU: the first release
  launch with it gives the measurement.
- **How full the rows are.** On the collection of datasets 0.36.0 the
  97,816 passages become 24,945; 24,179 of them join four passages, and
  the long rows are 97% full (the rows of 512 were 99%).
- **The model.** Its config says 2,048 positions
  (`max_position_embeddings`), and `training.chat` keeps that much of a
  conversation. Only book prose was read at the longer positions.

The value must be a whole multiple of the model's context, and
`train.batch` a whole number of its rows. A run with it has `-long2048`
in its name. It does not yet take the skill stream or `data.first`.

#### Long records

`[books] records = true` reads the corpus's records that are too long
for a row of 512 but not for one of `[books] context`. Without it they are
left out, as before. Of the 453 such training records of datasets 0.38.0,
116 fit 2,048 tokens, all of them `conversation` and `episode`. The other
337 are the `shape` pictures, of 4,000 to 10,000 tokens, which fit no row.

- **The rows.** Each epoch's long records, in the layout drawn for them
  and in the epoch's shuffled order, fill rows of 2,048 as the records
  of 512 fill theirs (`data.long_units`): each record whole, followed by
  `<|endoftext|>`. The rows are spread evenly over the epoch's units once
  the passages are placed (`BookSchedule.insert_long`), and the trainer
  reads them as it reads prose rows (`long_rows`). Every other row is the
  one a run without the key reads (`training.test_long_rows`).
- **Once an epoch.** A long record is read as often as any other record
  of the corpus, and `coverage` counts it (`Rows.whole`). The sample of
  train that is evaluated, valid and probe keep rows of 512, as does the
  chat phase, which leaves such records out.
- **The name.** A run with it has `-longrec` in its name. The release
  recipes on a fresh pool (`*-c-pool5`) set it.

### Fresh pools

`[data] pool = K` with `fresh = true` reads a pool of K times the
release in which every type keeps its release share, and a record is
repeated only where its generator has no other
([docs/data-supply.md](../docs/data-supply.md)):

```sh
python -m training.pool 5 --fresh --lang de,en,es,fr,pl,uk   # training/pools/d<version>-x5-fresh/
python -m nsm.validate --fresh 1 --lang uk                   # a fresh pass, checked as the release is
```

- **What it holds.** The release's train records; K times its stories
  and talks, as without `fresh`; and K − 1 fresh passes of every one-pass
  type but access and structured, each in `draws.salted(n)`: the same
  generators with other draws. A pass adds the records the release does
  not have and would put in train.
- **The shares.** A drawn type of n release records is read K·n times an
  epoch, spread over the records the pool has of it (`reads.json`, each
  record's reads). A type a pass renews has about K·n records, each read
  about once; a bounded one has its n, each read K times. The grouped
  families, the Ukrainian dictionary, access and structured are read K
  times, and their streams renew them as on the release. `meta.json`
  lists each drawn type's release records, additions and reads.
- **The size.** A pool of five for the six languages holds about 2.2
  million records. The trainer keeps them in memory, about 10 GB, so the
  release launch asks for hosts with at least 32 GB (`offer.cpu_ram`). It
  takes under an hour to draw here, and the launch ships it.
- **The epochs.** A pool epoch reads K epochs of the release. With
  `[train] periodic` the early boost, the contrast chats and the chat
  phase are planned per ten epochs of the release, as the ten-epoch run
  plans them. So `s-c-pool5` at 2 epochs reads the tokens of `s-c-e10`, and
  `2xl-c-pool5` at 8 epochs those of `2xl-c-e40`; its chat share of 0.2 of
  a ten-epoch span gives the same chat phase as `2xl-c-e40`.

### Questions about the passages

A model that reads the books learns to continue their prose, not to
answer about it: in the paired runs on datasets 0.21.0 held-out
perplexity fell from 11,000–16,000 to 46–65, while the reading check
stayed at 0 of 24 in every run and Belebele and SVAMP at the level of a
guess (F37). No record asked about
a text the generator did not write.
[`book_questions`](book_questions.py) asks such questions with answers
computed from the passage, and solves each again from the record's text
alone:

- which word is missing in a quoted sentence, of four or open;
- which of four words the text uses, the other three from another passage;
- which of four numbers the text gives;
- which word comes right after a quoted run of three words;
- which of two quoted sentences comes first.

`question_share` reads that share of the sampled book rows as an excerpt
of the passage and up to `questions_per_row` (3) of these questions, in
the chat or the corpus layout by the config's shares of the two. The row
keeps its place in the sample. Full passes can add prose rows to cover
the shortened passages. Every book run also asks the held-out works the same
questions, one a record, each form of `question_tests` (10) passages a
language, and reports exact answers by form and language
(`books.questions` in the summary), without the close: in training a
question row's answer is followed by its next question or by the end.
Each language gives two wordings per form in `nsm/langs/<code>/book_questions.yaml`.

**The first pair teaches the form of an answer, not reading.** Three
seeds each on datasets 0.23.0, about 10,800 question rows a run (31,800
questions):

| | questions | control |
|---|---:|---:|
| exact answers, of 271 | 28 / 24 / 32 | 1 / 3 / 2 |
| the open forms (gap, next word, order), of 151 | 4 / 1 / 5 | 0 / 0 / 0 |
| the next word after a quoted run, of 60 | 1 / 0 / 1 | 0 / 0 / 0 |
| the most likely of four options, of 120 (a guess: 30) | 36 / 29 / 35 | 26 / 30 / 23 |
| held-out perplexity | 71.3 / 70.7 / 71.2 | 65.3 / 64.2 / 63.4 |
| NSM valid / probe, corpus layout | 52.5% / 49.8% | 51.1% / 48.7% |
| NSM valid / probe, chat | 80.7% / 75.2% | 80.6% / 75.2% |
| SVAMP, of 1,000 | 31 / 22 / 19 | 23 / 21 / 14 |
| Belebele, the most likely of four, 4 languages (a guess: 25%) | 26.4% / 26.5% / 25.8% | 26.6% / 26.5% / 26.5% |

The model learns to answer with one of the options, and its exact
answers are about as many as a guess among them. Copying the word
after three quoted words, the simplest lookup, it does not learn at S,
and the human tests stay where they were.

```
> Якого слова бракує в реченні «Де ж я ___ свій віднайду?»: скарб, погоди, глядівсь чи великий?
< скарб.
> Which word comes right after “danger; not forcibly” in the text?
< prevented.
```

**With the loss on the answers alone, S learns it.** Fine-tuning the
first seed of that pair on question rows alone, the loss on the answer
tokens only (16 rows a step, learning rate 3e-4, about 12 minutes on a
laptop RTX A2000), the held-out questions went from 29 to 216 of 271 in
1,500 steps: the next word from 2 to 57 of 60, the open gap from 1 to 43
of 55. On excerpts of 300 characters it comes sooner: 93 of 206 after
250 steps, against 60 of 271 on the long ones. In the paired runs an
answer was about 9 of a row's 400 tokens, in about 10,800 rows.

The chat phase can also read book questions with loss on assistant
turns only. This separate allocation defaults to zero. `chat_questions` is the share of its rows that are book
questions instead of the corpus's: each an excerpt of about
`question_chars` (300) from a sentence drawn in a training passage and up
to three questions, in the chat layout, about two to a row. Every book
run also asks the held-out works at that length (`questions_short`, in
the corpus layout, and `questions_chat`, in the chat layout with each
answer's `<|end|>` when the run trains chat).

**In the chat phase it moves Belebele.** Three seeds of S on datasets
0.23.0 with `chat_questions = 0.5` and no questions in the main phase
(`question_share = 0`), about 19,550 question rows of the chat phase's
39,100 (32,800 records) a run, against the pair above (`question_share`
0 and 0.5, no chat questions):

| | control | main phase | chat phase |
|---|---:|---:|---:|
| short questions, chat layout, of 206 | 0 / 2 / 0 | 12 / 10 / 17 | 46 / 40 / 43 |
| short questions, corpus layout, of 206 | 1 / 2 / 0 | 25 / 24 / 26 | 16 / 27 / 8 |
| Belebele, the most likely of four (a guess: 25%) | 26.6% / 26.5% / 26.5% | 26.4% / 26.5% / 25.8% | 27.5% / 29.0% / 27.7% |
| SVAMP, of 1,000 | 23 / 21 / 14 | 31 / 22 / 19 | 40 / 21 / 33 |
| NSM valid / probe, chat | 80.6% / 75.2% | 80.7% / 75.2% | 78.6% / 73.4% |
| NSM valid / probe, corpus layout | 51.1% / 48.7% | 52.5% / 49.8% | 50.2% / 49.1% |
| held-out perplexity | 65 / 64 / 63 | 71 / 71 / 71 | 118 / 107 / 130 |

On the same Belebele items, the chat phase's model is right where its
control is wrong 1,249 times and wrong where it is right 1,087 times
(z = 3.4, all three seeds the same way). Making the records takes about
two minutes on a laptop CPU; seed 2, on a machine as fast as its
control's, took 25.9 minutes against 25.7. It costs the chat layout
about 2 points of NSM, and the books' prose
nearly doubles its perplexity. Each item recurs across seeds and
languages, so the pooled z score is descriptive.

Against the main-phase arm, chat-only questions improve option ranking
by 1.82 percentage points. Both arms passed exactly 29 of 10,620 open
Belebele replies. The improvement in the chat layout also comes with a
drop from 25 to 17 of 206 on short passages in the corpus layout. These
runs used the earlier Qwen3 decoder at S. They do not measure other sizes,
Value + Gated Attention, or the combined treatment.

The default keeps the main mix at every size to preserve NSM chat and
support runs without a chat phase. For a chat-only comparison on a recipe
with chat enabled, setting `[books] chat_questions = 0.5` selects
300-character excerpts and defaults `question_share` to zero. A combined
allocation requires both shares to be explicit. The none and levels
controls use no book questions in training.

**A quarter of the chat phase keeps the reading, not the Belebele gain.**
A matched pair on current main (value_gated S, datasets 0.26.0), three
seeds each: [s-books-chatq](configs/archive/s-books-chatq.toml),
`chat_questions = 0.25` and no main-phase questions (about 10,660 question
rows of the chat phase, 18,100 records), against
[s-books-prose](configs/experiments/book_pass/s-books-prose.toml), the books as
prose alone. Belebele is the option most likely as the reply; SVAMP and
open replies were not asked.

| | prose | chat phase, 0.25 |
|---|---:|---:|
| short questions, chat layout, of 206 | 1 / 0 / 0 | 38 / 42 / 42 |
| short questions, corpus layout, of 206 | 0 / 0 / 0 | 44 / 28 / 25 |
| Belebele, the most likely of four | 28.2% / 26.6% / 26.8% | 27.9% / 28.2% / 26.9% |
| NSM valid / probe, chat | 77.4% / 71.7% | 76.6% / 71.3% |
| NSM valid / probe, corpus layout | 46.3% / 44.4% | 47.0% / 45.6% |
| held-out perplexity | 68 / 71 / 65 | 95 / 94 / 78 |

The rule agreed before the runs was to make it the default if Belebele
rose by at least a point with a paired z of at least 2, NSM chat valid
fell by at most a point, and the books' perplexity stayed within 1.3
times the control's. Belebele rose by 0.48 points (the arm alone right
1,164 times, the control alone 1,113 times; z = 1.07), NSM chat valid fell
by 0.72 and the perplexity rose 1.31 times: the defaults stay. Half of
the chat phase moved Belebele by 1.6 points at twice these costs; a
quarter keeps the reading of a passage and half the cost, and almost none
of that gain. The control on current main already answers 27.2% of
Belebele, against 26.5% on 0.23.0.

## The skill stream

The foundations research ([experiments/README.md](../experiments/README.md))
found what makes a small model learn symbolic skills: fresh records
from a generator rather than a fixed pool (F1), a split by a hash of each
problem's canonical key (F7), and steps to 90% exact match on held-out
records as the measure. At corpus scale, a small share costs the rest of
the corpus nothing measurable, while 5% of the tokens costs about twice
its share (F10). A config's `[skills]` section brings all of this into
the main training:

```toml
[skills]
share = 0.01              # of each epoch's rows
schedule = "uniform"      # how often each skill comes
generators = "symbolic"   # nsm.core.symbolic: all its kinds, in [data] languages
eval_records = 512        # held-out records per skill at each evaluation
```

Each epoch draws its own skill records while it trains, seeded by the
run's seed and the epoch. It packs them into rows of their own and
spreads those rows among the corpus's rows, `share` of them in all (a
skill row is 96% full, so tokens follow rows closely). A record whose
problem is held out never enters training: the key leaves out the
wording, and sorts symmetric operands, so `86+41` is held out together
with `41+86`. A kind with at most 150 problems (`count_up`,
`powers_two`, the times table) is a table of facts: it trains in full
and is tested on recall. The stream replaces the release's `symbolic` records. They
would only repeat its problems, and a few of them are held out, so a run
with the stream leaves them out unless `[data] weights` names them. In
a config with `layouts`, skill records are read as chat or corpus,
never `plain`, since a skill's text alone would be its question
without its answer.

Every evaluation also scores each skill on the same held-out records
(`evaluate.skills`), drawn by the skill's name alone, so every run is
tested on the same ones. A record counts as right when greedy decoding
writes its whole answer exactly, every line of it and the closing
`<|endoftext|>`. That is the model's most likely token at each answer
token, so no generation is needed. `metrics.jsonl` keeps each skill's
share right at each evaluation. `summary.json` keeps the final model's
share right per skill and per language, and the step at which each
skill first reached 90% (`passed_at`). `run.json` keeps how many skills
pass. Each evaluation line ends with `skills 0/27 at 90%`, and the
run ends with each skill's line, as the CPU smoke run below prints them
(a model of 0.27M parameters after 67 steps, so nothing passes yet):

```
skills: 0 of 27 pass 90% (mean 0.000; en 0.000, uk 0.000)
  add_column                0.000     0/16   not passed
  ...
  bytes_of_char             0.000     0/16   fact not passed
```

A line reads: the share right, right of held-out records, `fact` for
a table of facts, and the step the skill first passed.
`python -m training.report` draws each such run's `figures/skills`:
skills passed against steps, and each skill's final share.

`uniform` stays the default schedule (`data.SCHEDULES`):
catalogue C3 found none better (F17 in
[experiments/README.md](../experiments/README.md)). In one model trained
on all 81 skills, schedules that take data off mastered skills (mastery
gates with replay, gates by the prerequisite graph, sampling by learning
progress) master more skills along the way but forget a third of them by
the end. Keeping more for mastered skills cuts the forgetting, and still
no schedule ends above the uniform mix. A schedule plugs into the same
hook: it gives the weights each epoch draws by and is told every
evaluation's per-skill accuracy (`update`). One that is added should
never take a mastered skill below its uniform share. `ordered` is
one: it brings the skills with prerequisites in over the first part of
the run and never lowers a skill that is in. `gated` is catalogue C3c's
strict mastery gate (97% in two evaluations in a row, the mastered kept
at 20% of the skill rows), the one cut C3c found to hold; its run draws
the skill rows as training reaches them, so each part follows the latest
evaluation.

A config may size the stream by records per skill instead of a share
(`[skills] records = 32000`). The run then reads the corpus for its
epochs and the skill rows on top of them, as many as those records
take at the records a row it measures, so its steps grow with the
skills' data. `[skills] profile` says where in the run the skill rows
come: `even`, `rising`, `late` (a final phase) or `blocks`. Every
evaluation keeps the records each skill has been trained on, and
`summary.json` the records each had when it first passed
(`passed_records`). `[skills] notation = "both"` adds the kinds in
words beside their siblings in digits, a pair sharing one skill's
records; `scramble = true` gives every record another's answers, the
control a claim of transfer needs; `[train] eval_numbers` sums the
natural held-out records by the numbers they hold, in digits, in words
or none. [skills-over-text.md](skills-over-text.md) designs the runs
that use them: how many records a skill, how much text, when the skills
should come, and whether their notation helps the text. Its recipe is
`s`.

What decides which skills pass is the data each one gets (F17). In the
catalogue, a model of 0.8M parameters learned every skill that passed in
the mix in at most 1,000 steps of 256 records alone, and the slow ones
need 1,000–9,750 such steps. A skill passes when the stream gives it
about that many records. A run gives each skill about steps × batch ×
share × records a row ÷ skills. A row of 512 tokens holds about 11
records over the 79 kinds (43 tokens each), or 13 over the 27 (37
tokens each). `s-skills` below gives each of the 79 skills about
570 records (12,300 × 32 × 0.01 × 11.4 ÷ 79). That is about 1/220 of
the 128,000 records (500 steps) a median skill took alone in catalogue
C1, so expect few skills to pass, unless its larger model learns from
far fewer records. The per-skill evaluation shows which pass.

The skills are whatever `nsm.core.symbolic` holds. Once it streams
records itself, the stream takes all of the pilot's catalogue (79 kinds,
13 of them tables of facts). Its `draw(kind, rng, lang, split)` gives a
record and its key, and nsm makes the split, so the release keeps only
train problems. Its records of division, base conversion, long
multiplication, the expressions and the progressions write their steps:
those skills are learned only with them (F16). Before that, the stream
takes the corpus's 27 kinds (six tables of facts) and makes the same
split itself (`data.Symbolic`). Another source of skills is one more
class in `data.GENERATORS`, with its `kinds`, its `facts` and a `draw`
of its own.

[`s-skills`](configs/archive/foundations/s-skills.toml) is `s` with the
stream at 1% of the rows, step for step the foundations arms
`s-sym-mixed` and `s-sym-none`, so it can be compared with
both. `python -m training.cloud up training/cloud-skills.yml` trains its
three seeds on rented GPUs. It has not been run yet. A smoke run of a
tiny config on the CPU (`train.py --cpu`), the way the tests run one,
takes about a minute and a half:

```
NSM_TRAIN_SMOKE=1 python -m unittest training.test_skills    # and without it: the unit tests alone
```

## Training coverage

Every completed `training.train` run writes `coverage.types` to `run.json`.
The inventory covers the selected languages. Later columns count repeated
exposures over all epochs, prefix reads and chat replay.

| Counter | Unit |
|---|---|
| `generated` | Candidate records for grouped types, before the release checks for held facts and collisions |
| `published`, `published_train` | Release records in all splits and in train alone |
| `tokenized`, `fit` | Training inputs including any extra pool, before and after the initial fit check |
| `packed` | Record occurrences packed for the phase after row substitutions, including any unread suffix of a capped epoch |
| `trained` | Record occurrences in rows consumed by optimizer steps |
| `supervised_tokens`, `answer_tokens` | Loss targets on these records and the subset in answer spans, including the trained closing token |

The counts follow record **types**. They include live contrast in padding,
fresh structured records, the access rotation and dedicated dialogue
draws. The published contrast sample stays out of replay. A live
replacement can therefore have more or fewer reads than the published
sample. The book, skill and extra instruction streams have their own
reports under `dataset`. A separate skill stream can replace a published
symbolic type.

`coverage.unused` lists train types with zero supervised tokens, including
intentional controls and types skipped by smoke sampling. Check that list
against the recipe before interpreting results. A checkpoint keeps the
counts up to its last optimizer step. `coverage.partial` is true on a run
resumed from a checkpoint predating these counters.

## Fresh structured records

New runs of the standard recipes directly under `training/configs/` draw
fresh tables, CSV, JSON, YAML, HTML and other `structured` records each
epoch ([formats §8](../docs/proposals/formats.md)). No setting is needed.
Each language gets the tokens its fixed training sample would occupy in
that epoch's actual layouts, including separators. Pool repetitions
count toward the budget and a smoke run pays only for its subsample.
Records have to fit whole. The number of packed rows and therefore steps
can vary slightly. The release sample stays available in the datasets,
and valid and probe keep their original records.

[`structured_stream.py`](structured_stream.py) draws from
`nsm.core.structured.fresh` in the release's proportions (read, transform,
convert, repair as 10 : 8 : 8 : 4 before filtering). Epoch `e` starts at
draw `e × 1,000,000` of each family. Planning excludes repeated texts
and keeps the selected texts compressed in memory for packing and chat
replay. A resumed run rebuilds the same sequence from the seed.
`run.json` records `dataset.structured.mode = "release_budget"` and the
budget, tokens, count and digest per language and epoch before book
replacement.

Older checkpoints without this mode keep their original schedule.
Archive and experiment recipes, legacy decoder flags, explicit weights
or first passes for this type and explicit `[structured]` settings retain
their previous behavior. For a fixed-sample comparison use
`[structured] share = 0`. A positive share such as `share = 0.07` keeps
the original additive stream, sized from the remaining static corpus
and divided equally among supported languages. Give comparisons their
own run tags.

Both streams filter their draws.

- a record that shows a hold-out of `schemas.yaml` (§7: a held schema,
  pair, task–format cell, size, or the held-out names) is never drawn.
  A draw with a seed asks for none, and `structured.holds_out` reads the
  record's key and drops one that shows one all the same;
- a record the release would put in valid or probe (`release.split_of`:
  the hash of its text, a held-out name) is dropped.

`nsm.test_structured.Fresh` and `training.test_structured_stream` test
both, and that two seeds and two epochs draw different records.

### Training on top of a trained model

`training.extend <run>` (§9.3) finds how many records the type needs
without training from scratch. It trains a finished run's final weights
further on `--records` fresh `structured` records a language, with
`--replay` (half by default) of the tokens from the run's own train, so
the rest is not forgotten. It is the loop of `training.chat_phase`: the
chat layout, the loss on the assistant turns, one pass, the learning
rate up over 20 steps and then down along a cosine. It reads the run's
tokenizer, config and datasets at the run's own version (from the git
tag `datasets-v<version>` when this checkout has another) and writes a
run of its own, `<date>_<name>-extend<records>_d<version>_s<seed>`,
with `from` naming the run. It scores before and after, in both
layouts: the run's own valid and probe by record type, and the release's
`structured` valid and probe (`structured_stream.release_split`, what
datasets/ will hold) by tag, as `training.structured` counts them.

`--sweep` trains 250, 500, 1,000, 2,000 and 4,000 records a language,
each from the same weights, one process after another (the local GPU is
shared), and `--report` prints their table. A family's plateau is the
smallest amount whose structured valid in the chat layout is within two
points of its best, or within two standard errors of the best where
those are wider: the rule fixed before the sweep ran. The base must be
a run of the decoder this code trains (`value_gated` v2): a v1
checkpoint means something else here, and `extend` refuses it.

## Digits

Digits are never glued. The byte-level BPE learns merges of digits like
any others, so a number falls into arbitrary pieces: `2048` is `20|48`,
`85` is `8|5` and `37` one token, so a digit's place in a number lands in
different tokens from record to record. On such a tokenizer the 4 × 128
model of the catalogue fails four arithmetic skills that it learns with
each digit a token of its own (section 3.5 of the
[paper](../experiments/PAPER.md), F19). So every tokenizer splits every
digit off first (`Digits(individual_digits=True)` in front of the
byte-level split), as in LLaMA, and the bytes, the special tokens and the
chat template stay as they are (`test_tokenizer.py`). A config gets it by
saying nothing:

```toml
[data]
vocab = 8192              # tokenizers/bpe8k-d<version>-chat-digits
```

`digits` left out, `true` or `"split"` keeps the plain BPE's vocabulary and
merges byte for byte and only puts the digit split in front of them: a
text with no digit gets the same ids, a number gets one token a digit,
and the 160 tokens the plain vocabulary spent on numbers go unused (2% of
it: 49 numbers such as `00`, `12`, `000` and 111 with the space before
them, ` 1`, ` 10`, ` 000`). `digits = "retrained"` (`--digits retrained`)
learns the merges anew with digits apart, so those slots go to 156 words
and pieces of words (` року`, ` вечора`, ` kamieni`, ` independencia`)
and five other tokens, and a text with no digit is cut a little
differently. `digits = false` is refused. The plain BPE is still made, as
what the split one is made from, and kept for the runs that read it
before; `python -m training.check_digits`, in `nsm.check` and in the light
check of every pull request that changes `training/`, fails on a config
that would glue digits and on a glued tokenizer that is neither a split
one's base nor a finished run's.

On datasets 0.17.0, against the plain `bpe8k-d0.17.0-chat`, the records
with no digit get exactly the same ids:

| train split of 0.17.0 | records | plain, tokens each | split, tokens each | same ids |
|---|---:|---:|---:|---:|
| all | 238,555 | 92.21 | 94.40 (+2.4%) | 80.8% |
| no digit | 185,032 | 99.08 | 99.08 | 100% |
| with digits | 53,523 | 68.46 | 78.23 (+14.3%) | 14.4% |
| `arithmetic` | 31,526 | 19.50 | 26.64 (+36.7%) | 35.8% |
| `symbolic` | 13,661 | 39.70 | 49.89 (+25.7%) | 10.9% |
| `conversation` | 4,521 | 168.42 | 170.82 (+1.4%) | 80.2% |

Valid gives the same: its 9,041 records with no digit get the same ids,
and its records grow 2.35% in all. On 0.14.0 the retrained variant took
0.3% fewer tokens on the records with no digit, and 98.2 tokens a record
against 98.5 for the split one. The space before a number is now a token
of its own: ` |1|8`, not ` 18`. At the same share of rows, the skill
stream carries about a fifth fewer records.

## Layout

```
training/
  configs/            a model and its training, one TOML file each
  cloud.yml           what to train on rented GPUs, on what, for how much
  cloud/              the launcher, the agent on a machine, the dashboard
  foundations/        the foundations-transfer experiment: its report and analysis
  tokenizers/         bpe8k-d<version>-chat-digits[-retrained]/ (and the plain base): tokenizer.json and what it was made from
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

An answer counts as right when greedy decoding writes it exactly. A
reply of `hello`, or of a conversation's opening or closer, has more
than one right text («Привіт! Як справи?» may get any greeting back,
any words that all is well, any invitation), so it counts as right when
greedy decoding writes any reply the grammar allows
(`evaluate.checked`, `chatfacts.reply_table`). Runs scored before
datasets 0.13.0 counted only the record's own reply.

A run never changes after it ends, except for evaluations added later
(`eval/d<version>/` of another dataset version, `bench.jsonl`) and its
bench answers graded again when the bench's rules change (#378). Figures
and tables are drawn from the committed files, so `python -m
training.report` draws them all again.

New [benchmark](../bench/README.md) rows and their summary totals record
`bench_version` independently of the dataset folder. The historical table
below includes unversioned results. A rerun of an existing evaluation
replaces its JSONL and summary entry, so retain the original files if
both measurements are needed.

## Deterministic runs

`[train] deterministic = true`, or `--deterministic`, turns on deterministic
kernels: cuBLAS with a fixed workspace (`CUBLAS_WORKSPACE_CONFIG=:4096:8`) and
PyTorch's deterministic algorithms, which raise where an op has none. A run of one
config and seed then gives bit-identical weights on any machine with the same
GPU, image and packages. The flag is kept in run.json's config.

It is off by default, and stays so: of the recipes only `s-c-fast-x3-det` turns
it on, and runs without it keep the speed they had. Turn it on where the
comparison needs it.

- **When to use it.**
  - Paired comparisons: arms trained on the same seeds, where a difference
    should be the arms', not the machines'.
  - A control trained once and reused by later arms on its seeds, as long as
    nothing that trains has changed: the code, the datasets, the tokenizer
    and the pool.
  - Debugging and reproducing a run: a repeat of a config and seed retraces it
    step for step.
  - Not needed for a single run or a smoke run.
- **Its limits.**
  - Bit-identity holds only on the same GPU model, the same image and the same
    packages. A launch that should repeat another's runs keeps one GPU model in
    `gpus`, and the same `image` and `pip`
    ([cloud/README.md](cloud/README.md#the-launch-file)).
  - PyTorch raises on an op that has no deterministic version. A recipe that
    uses one stops with an error when the op is first called, rather than
    training on without the guarantee.
  - So far it has been checked on GPUs only on the S fast recipe (S, about an
    hour on an RTX 3090) with the vg2 decoder, in the pilot's runs under "What it
    showed" below. vg3's
    fused GEGLU kernel on CUDA is not a PyTorch op the switch covers, and has
    not been checked under it yet. On the CPU, vg3's S model trains under the
    switch with no op raising and repeats exactly. Before relying on it for
    another recipe or decoder, train one seed of it twice and compare.

- **What it buys.** Arms can be paired on the same seeds with no machine noise
  between them. A control trained once can serve later arms on those seeds, as
  long as nothing that trains has changed: the code, the datasets, the tokenizer
  and the pool.
- **What it showed.** In the generator-targets pilot, T0 at seed 0 was trained on
  two machines (in Estonia and in Bulgaria) and gave the same final weights,
  `8e014f6ade57e91c…`, and the same 391 of 977 checks. A later check of a weighted
  arm at seed 0 matched as well.
- **The cost.** About 1.1× the step time; the FAGI line measured 1.12×.
- **The config.** [`s-c-fast-x3-det`](configs/s-c-fast-x3-det.toml) is
  `s-c-fast-x3` with the flag. Its name is its own, so its runs never share an id
  with the plain recipe's.

## Release models

A datasets release is followed by its models: the standard sizes S, M, L and
2XL of the ten-epoch chat recipe (`s-c-e10`, `m-c-e10`, `l-c-e10`,
`2xl-c-e10`), seed 0, each scored on the chat bench, on one machine each.
They read the book prose in rows of 2,048 tokens ([long book
rows](#long-book-rows)), so their runs have `-long2048` in their names:

```bash
python -m training.cloud up training/cloud-release.yml
```

2XL joined the standard sizes with the scaling check: at the ten epochs'
506M tokens it is the knee of abilities against training time (F62 of
[experiments/](../experiments/README.md)). It sets the launch's time, about
3 hours on an RTX 3090; the four machines cost about $2. 3XL stays an
experiment: it adds little at these tokens and needs `micro_batch` on a 24 GB GPU.

## The models of datasets 0.36.0

The release models of [datasets 0.36.0](../datasets/CHANGELOG.md), which add
`structured` records. They use the ten-epoch chat recipes `qwen3-{s,m,l}-c-e10`
with the vg3 decoder and the standard training, contrast families included,
seed 0 ([launch file](cloud-release036.yml)). Four RTX 3090s at vast.ai ran
them at once, in 81 minutes and about $1.3 together. The weights are in the
private `Nayjest/nsm-lm`, one folder per run (`weights.json` of each run).

| run | params | train min | valid bpc | valid answers | probe answers | bench 7.0.0, chat |
|---|---:|---:|---:|---:|---:|---:|
| [S](runs/2026-12-31_qwen3-s-c-e10-families-mixed-full1-q0.5-inplace0.5-vg3_d0.36.0_s0/) | 8.9M | 27 | 0.349 | 41.2% | 35.7% | 1,061/2,818 |
| [M](runs/2026-12-31_qwen3-m-c-e10-families-mixed-full1-q0.5-inplace0.5-vg3_d0.36.0_s0/) | 17.3M | 42 | 0.308 | 47.8% | 39.1% | 1,123/2,818 |
| [L](runs/2026-12-31_qwen3-l-c-e10-families-mixed-full1-q0.5-inplace0.5-vg3_d0.36.0_s0/) | 36.3M | 65 | 0.277 | 52.1% | 42.2% | 1,190/2,818 |
| [L, no contrast families](runs/2026-12-31_qwen3-l-c-e10-mixed-full1-q0.5-inplace0.5-vg3_d0.36.0_s0/) | 36.3M | 75 | 0.278 | 53.4% | 43.4% | 1,210/2,818 |

**Against the 0.35.0 models.** The 0.35.0 models are vg2.1, seed 0, tag
`full035`. On bench 7.0.0 in the chat template, with the same evaluator for
every release, they pass S 938, M 1,053 and L 1,061. The 0.36.0 models gain
123, 71 and 129, the most of any release at each size. All releases since
0.28.0 were graded again on bench 7.0.0 for that comparison.

| section (checks) | S | M | L |
|---|---:|---:|---:|
| core tasks (977) | −1 | −6 | +14 |
| generalization (809) | +24 | +27 | +5 |
| tables and formats (558) | +42 | −14 | +20 |
| structured data (474) | +58 | +64 | +90 |

Structured data passes S 92, M 132 and L 135 of 474, against 34, 68 and 45
before. Of the 156 answers that are a block of data, the 0.35.0 models got
none right, and the 0.36.0 models get 19, 37 and 43. At L the largest gains
are reading data (17 → 48 of 180), converting (0 → 26 of 60) and checking and
repairing (13 → 37 of 72). Sorting and aligning stays at 0 of 36.

**The structured records of the release itself** (`training.structured`,
valid, answers right):

| | S | M | L |
|---|---:|---:|---:|
| read | 18.1% | 23.0% | 31.1% |
| repair | 9.7% | 9.3% | 11.5% |
| convert, tokens of a block right | 78.7% | 92.6% | 95.5% |
| transform, tokens of a block right | 76.4% | 86.5% | 77.6% |

Hardly any block is right to its last token: one convert block of 183 at L.
The shape of a block comes out right, while the copied names and values are
where it goes wrong, for example "Born" written as "Morn" and "Snowy" as
"Tnowy". On the probe, which holds schemas, names and sizes that train does
not show, read falls to 16.8% at L.

**The control.** L without contrast families passes 1,210, 20 more than the
release's L. On one seed that is inside the noise. The families do not show
on the bench, but they raise the contrast probe. The release's L answers both
sides of 3,646 of the 12,034 pairs, the control 1,626 and the 0.35.0 L 2,933. With the decoder changed as well, the gain of
0.36.0 over 0.35.0 belongs to the data, vg3 and the families together. Only
the control separates out the families.

## Runs

<!-- runs:start -->
| run | params | data | minutes | valid bpc | valid answers | probe answers | bench |
|---|---:|---|---:|---:|---:|---:|---:|
| [2026-12-10_qwen3-m_d0.1.0_s0](runs/2026-12-10_qwen3-m_d0.1.0_s0/) | 17.3M | 0.1.0 | 106 | 0.105 | 88.9% | 66.3% | 110/220 |
| [2026-12-10_qwen3-m_d0.1.0_s1](runs/2026-12-10_qwen3-m_d0.1.0_s1/) | 17.3M | 0.1.0 | 62 | 0.105 | 87.3% | 63.5% | 109/220 |
| [2026-12-10_qwen3-m_d0.1.0_s2](runs/2026-12-10_qwen3-m_d0.1.0_s2/) | 17.3M | 0.1.0 | 63 | 0.105 | 88.3% | 65.5% | 105/220 |
| [2026-12-10_qwen3-s-nonames_d0.1.0_s0](runs/2026-12-10_qwen3-s-nonames_d0.1.0_s0/) | 8.9M | 0.1.0 | 188 | 0.106 | 86.1% | 63.2% | 127/220 |
| [2026-12-10_qwen3-s_d0.1.0_s0](runs/2026-12-10_qwen3-s_d0.1.0_s0/) | 8.9M | 0.1.0 | 42 | 0.107 | 85.9% | 61.2% | 97/220 |
| [2026-12-10_qwen3-s_d0.1.0_s1](runs/2026-12-10_qwen3-s_d0.1.0_s1/) | 8.9M | 0.1.0 | 42 | 0.106 | 87.2% | 64.0% | 107/220 |
| [2026-12-10_qwen3-s_d0.1.0_s2](runs/2026-12-10_qwen3-s_d0.1.0_s2/) | 8.9M | 0.1.0 | 42 | 0.107 | 85.7% | 61.4% | 114/220 |
| [2026-12-11_qwen3-2xs_d0.1.0_s0](runs/2026-12-11_qwen3-2xs_d0.1.0_s0/) | 2.3M | 0.1.0 | 19 | 0.117 | 81.0% | 57.9% | 93/220 |
| [2026-12-11_qwen3-2xs_d0.1.0_s1](runs/2026-12-11_qwen3-2xs_d0.1.0_s1/) | 2.3M | 0.1.0 | 18 | 0.116 | 81.2% | 58.7% | 90/220 |
| [2026-12-11_qwen3-2xs_d0.1.0_s2](runs/2026-12-11_qwen3-2xs_d0.1.0_s2/) | 2.3M | 0.1.0 | 18 | 0.116 | 81.0% | 58.5% | 87/220 |
| [2026-12-11_qwen3-3xs_d0.1.0_s0](runs/2026-12-11_qwen3-3xs_d0.1.0_s0/) | 1.3M | 0.1.0 | 12 | 0.130 | 76.5% | 54.5% | 89/220 |
| [2026-12-11_qwen3-4xs_d0.1.0_s0](runs/2026-12-11_qwen3-4xs_d0.1.0_s0/) | 0.7M | 0.1.0 | 10 | 0.169 | 66.5% | 48.1% | 76/220 |
| [2026-12-11_qwen3-s_d0.2.0_s0](runs/2026-12-11_qwen3-s_d0.2.0_s0/) | 8.9M | 0.2.0 | 53 | 0.176 | 85.2% | 84.3% | 116/220 |
| [2026-12-11_qwen3-xs_d0.1.0_s0](runs/2026-12-11_qwen3-xs_d0.1.0_s0/) | 4.5M | 0.1.0 | 26 | 0.110 | 83.3% | 60.3% | 96/220 |
| [2026-12-11_qwen3-xs_d0.1.0_s1](runs/2026-12-11_qwen3-xs_d0.1.0_s1/) | 4.5M | 0.1.0 | 26 | 0.110 | 83.8% | 61.1% | 97/220 |
| [2026-12-11_qwen3-xs_d0.1.0_s2](runs/2026-12-11_qwen3-xs_d0.1.0_s2/) | 4.5M | 0.1.0 | 26 | 0.110 | 84.9% | 62.9% | 108/220 |
| [2026-12-12_qwen3-2xs_d0.11.0_s0](runs/2026-12-12_qwen3-2xs_d0.11.0_s0/) | 2.3M | 0.11.0 | 7 | 0.216 | 75.5% | 71.9% | 123/327 |
| [2026-12-13_qwen3-m_d0.11.0_s0](runs/2026-12-13_qwen3-m_d0.11.0_s0/) | 17.3M | 0.11.0 | 22 | 0.182 | 86.1% | 82.3% | 155/327 |
| [2026-12-13_qwen3-s_d0.11.0_s0](runs/2026-12-13_qwen3-s_d0.11.0_s0/) | 8.9M | 0.11.0 | 15 | 0.184 | 84.0% | 80.7% | 142/327 |
| [2026-12-17_qwen3-m-c_d0.12.0_s0](runs/2026-12-17_qwen3-m-c_d0.12.0_s0/) | 17.3M | 0.12.0 | 28 | 0.204 | 74.9% | 72.0% | 151/335 |
| [2026-12-17_qwen3-m-c_d0.13.0_s0](runs/2026-12-17_qwen3-m-c_d0.13.0_s0/) | 17.3M | 0.13.0 | 30 | 0.214 | 72.5% | 69.9% | 185/455 |
| [2026-12-17_qwen3-m-chat_d0.11.0_s0](runs/2026-12-17_qwen3-m-chat_d0.11.0_s0/) | 17.3M | 0.11.0 | 9 | 0.281 | 39.6% | 40.6% | 152/327 |
| [2026-12-17_qwen3-s-c-fresh_d0.13.0_s0](runs/2026-12-17_qwen3-s-c-fresh_d0.13.0_s0/) | 8.9M | 0.13.0 | 35 | 0.240 | 55.4% | 55.0% | 175/455 |
| [2026-12-17_qwen3-s-c_d0.12.0_s0](runs/2026-12-17_qwen3-s-c_d0.12.0_s0/) | 8.9M | 0.12.0 | 20 | 0.208 | 71.1% | 68.6% | 153/335 |
| [2026-12-17_qwen3-s-c_d0.13.0_s0](runs/2026-12-17_qwen3-s-c_d0.13.0_s0/) | 8.9M | 0.13.0 | 17 | 0.220 | 69.0% | 66.6% | 185/455 |
| [2026-12-17_qwen3-s-chat_d0.11.0_s0](runs/2026-12-17_qwen3-s-chat_d0.11.0_s0/) | 8.9M | 0.11.0 | 22 | 0.436 | 57.8% | 54.1% | 128/327 |
| [2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s0](runs/2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s0/) | 8.9M | 0.11.0 | 16 | 0.222 | 82.9% | 80.7% | 132/327 |
| [2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s1](runs/2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s1/) | 8.9M | 0.11.0 | 15 | 0.223 | 82.5% | 79.8% | 110/327 |
| [2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s2](runs/2026-12-17_qwen3-s-sym-first-x6_d0.11.0_s2/) | 8.9M | 0.11.0 | 16 | 0.220 | 82.8% | 80.4% | 117/327 |
| [2026-12-17_qwen3-s-sym-first_d0.11.0_s0](runs/2026-12-17_qwen3-s-sym-first_d0.11.0_s0/) | 8.9M | 0.11.0 | 16 | 0.219 | 83.3% | 79.9% | 131/327 |
| [2026-12-17_qwen3-s-sym-first_d0.11.0_s1](runs/2026-12-17_qwen3-s-sym-first_d0.11.0_s1/) | 8.9M | 0.11.0 | 16 | 0.218 | 83.2% | 80.7% | 135/327 |
| [2026-12-17_qwen3-s-sym-first_d0.11.0_s2](runs/2026-12-17_qwen3-s-sym-first_d0.11.0_s2/) | 8.9M | 0.11.0 | 15 | 0.219 | 83.5% | 80.7% | 139/327 |
| [2026-12-17_qwen3-s-sym-mixed_d0.11.0_s0](runs/2026-12-17_qwen3-s-sym-mixed_d0.11.0_s0/) | 8.9M | 0.11.0 | 15 | 0.184 | 83.9% | 80.9% | 141/327 |
| [2026-12-17_qwen3-s-sym-mixed_d0.11.0_s1](runs/2026-12-17_qwen3-s-sym-mixed_d0.11.0_s1/) | 8.9M | 0.11.0 | 15 | 0.184 | 84.1% | 80.5% | 130/327 |
| [2026-12-17_qwen3-s-sym-mixed_d0.11.0_s2](runs/2026-12-17_qwen3-s-sym-mixed_d0.11.0_s2/) | 8.9M | 0.11.0 | 15 | 0.184 | 83.9% | 80.6% | 125/327 |
| [2026-12-17_qwen3-s-sym-none_d0.11.0_s0](runs/2026-12-17_qwen3-s-sym-none_d0.11.0_s0/) | 8.9M | 0.11.0 | 15 | 0.218 | 84.3% | 81.6% | 136/327 |
| [2026-12-17_qwen3-s-sym-none_d0.11.0_s1](runs/2026-12-17_qwen3-s-sym-none_d0.11.0_s1/) | 8.9M | 0.11.0 | 16 | 0.219 | 83.2% | 80.4% | 134/327 |
| [2026-12-17_qwen3-s-sym-none_d0.11.0_s2](runs/2026-12-17_qwen3-s-sym-none_d0.11.0_s2/) | 8.9M | 0.11.0 | 16 | 0.220 | 83.0% | 80.3% | 135/327 |
| [2026-12-17_qwen3-s-sym-x6_d0.11.0_s0](runs/2026-12-17_qwen3-s-sym-x6_d0.11.0_s0/) | 8.9M | 0.11.0 | 15 | 0.185 | 83.7% | 80.5% | 134/327 |
| [2026-12-17_qwen3-s-sym-x6_d0.11.0_s1](runs/2026-12-17_qwen3-s-sym-x6_d0.11.0_s1/) | 8.9M | 0.11.0 | 15 | 0.185 | 83.6% | 80.6% | 136/327 |
| [2026-12-17_qwen3-s-sym-x6_d0.11.0_s2](runs/2026-12-17_qwen3-s-sym-x6_d0.11.0_s2/) | 8.9M | 0.11.0 | 15 | 0.184 | 84.1% | 80.4% | 124/327 |
| [2026-12-21_qwen3-m-c_d0.17.0_s0](runs/2026-12-21_qwen3-m-c_d0.17.0_s0/) | 17.3M | 0.17.0 | 27 | 0.224 | 70.1% | 70.7% | 229/455 |
| [2026-12-21_qwen3-s-c_d0.17.0_s0](runs/2026-12-21_qwen3-s-c_d0.17.0_s0/) | 8.9M | 0.17.0 | 18 | 0.234 | 64.8% | 63.9% | 212/455 |
| [2026-12-27_qwen3-m-c-e10_d0.18.0_s0](runs/2026-12-27_qwen3-m-c-e10_d0.18.0_s0/) | 17.3M | 0.18.0 | 43 | 0.223 | 66.2% | 66.5% | 230/495 |
| [2026-12-27_qwen3-s-c-e10_d0.18.0_s0](runs/2026-12-27_qwen3-s-c-e10_d0.18.0_s0/) | 8.9M | 0.18.0 | 20 | 0.231 | 62.2% | 62.5% | 222/495 |
| [2026-12-27_qwen3-m-c-e10_d0.17.0_s0](runs/2026-12-27_qwen3-m-c-e10_d0.17.0_s0/) | 17.3M | 0.17.0 | 28 | 0.225 | 70.6% | 69.9% | 238/495 |
| [2026-12-27_qwen3-s-c-e10_d0.17.0_s0](runs/2026-12-27_qwen3-s-c-e10_d0.17.0_s0/) | 8.9M | 0.17.0 | 26 | 0.232 | 67.2% | 66.9% | 210/495 |
| [2026-12-27_qwen3-m-c-e10_d0.17.0_s1](runs/2026-12-27_qwen3-m-c-e10_d0.17.0_s1/) | 17.3M | 0.17.0 | 29 | 0.226 | 68.3% | 66.9% | 215/495 |
| [2026-12-27_qwen3-m-c-e10_d0.17.0_s2](runs/2026-12-27_qwen3-m-c-e10_d0.17.0_s2/) | 17.3M | 0.17.0 | 30 | 0.227 | 69.1% | 68.8% | 221/495 |
| [2026-12-27_qwen3-m-c-e10_d0.18.0_s1](runs/2026-12-27_qwen3-m-c-e10_d0.18.0_s1/) | 17.3M | 0.18.0 | 30 | 0.225 | 65.7% | 65.8% | 243/495 |
| [2026-12-27_qwen3-m-c-e10_d0.18.0_s2](runs/2026-12-27_qwen3-m-c-e10_d0.18.0_s2/) | 17.3M | 0.18.0 | 31 | 0.223 | 66.4% | 67.2% | 241/495 |
| [2026-12-27_qwen3-s-c-e10_d0.17.0_s1](runs/2026-12-27_qwen3-s-c-e10_d0.17.0_s1/) | 8.9M | 0.17.0 | 20 | 0.231 | 66.9% | 67.0% | 237/495 |
| [2026-12-27_qwen3-s-c-e10_d0.17.0_s2](runs/2026-12-27_qwen3-s-c-e10_d0.17.0_s2/) | 8.9M | 0.17.0 | 23 | 0.234 | 63.8% | 64.1% | 203/495 |
| [2026-12-27_qwen3-s-c-e10_d0.18.0_s1](runs/2026-12-27_qwen3-s-c-e10_d0.18.0_s1/) | 8.9M | 0.18.0 | 24 | 0.235 | 60.2% | 60.7% | 219/495 |
| [2026-12-27_qwen3-s-c-e10_d0.18.0_s2](runs/2026-12-27_qwen3-s-c-e10_d0.18.0_s2/) | 8.9M | 0.18.0 | 20 | 0.232 | 63.5% | 63.3% | 238/495 |
| [2026-12-27_qwen3-m-c_d0.17.0_s0](runs/2026-12-27_qwen3-m-c_d0.17.0_s0/) | 17.3M | 0.17.0 | 178 | 0.340 | 44.8% | 46.5% | — |
| [2026-12-27_qwen3-s-c-fast_d0.17.0_s0](runs/2026-12-27_qwen3-s-c-fast_d0.17.0_s0/) | 8.9M | 0.17.0 | 28 | 0.242 | 64.7% | 64.1% | — |
| [2026-12-27_qwen3-s-c_d0.17.0_s0](runs/2026-12-27_qwen3-s-c_d0.17.0_s0/) | 8.9M | 0.17.0 | 145 | 0.374 | 43.7% | 44.8% | — |
| [2026-12-27_qwen3-s-c_d0.17.0_s1](runs/2026-12-27_qwen3-s-c_d0.17.0_s1/) | 8.9M | 0.17.0 | 143 | 0.381 | 41.2% | 42.9% | — |
| [2026-12-27_qwen3-s-c_d0.17.0_s2](runs/2026-12-27_qwen3-s-c_d0.17.0_s2/) | 8.9M | 0.17.0 | 156 | 0.367 | 42.5% | 43.8% | — |
| [2026-12-27_qwen3-m-c-fast_d0.19.0_s0](runs/2026-12-27_qwen3-m-c-fast_d0.19.0_s0/) | 17.3M | 0.19.0 | 28 | 0.224 | 65.6% | 64.1% | — |
| [2026-12-27_qwen3-s-c-fast-x3_d0.19.0_s0](runs/2026-12-27_qwen3-s-c-fast-x3_d0.19.0_s0/) | 8.9M | 0.19.0 | 57 | 0.287 | 43.6% | 47.2% | — |
| [2026-12-27_qwen3-s-c-fast_d0.19.0_s0](runs/2026-12-27_qwen3-s-c-fast_d0.19.0_s0/) | 8.9M | 0.19.0 | 20 | 0.239 | 62.0% | 61.9% | — |
| [2026-12-27_qwen3-l-c-e10_d0.18.0_s0](runs/2026-12-27_qwen3-l-c-e10_d0.18.0_s0/) | 36.3M | 0.18.0 | 51 | 0.217 | 76.3% | 73.3% | 247/495 |
| [2026-12-27_qwen3-l-c-e10_d0.18.0_s1](runs/2026-12-27_qwen3-l-c-e10_d0.18.0_s1/) | 36.3M | 0.18.0 | 53 | 0.220 | 72.0% | 70.8% | 248/495 |
| [2026-12-27_qwen3-l-c-e10_d0.18.0_s2](runs/2026-12-27_qwen3-l-c-e10_d0.18.0_s2/) | 36.3M | 0.18.0 | 52 | 0.217 | 72.8% | 71.6% | 262/495 |
| [2026-12-27_qwen3-l-c-e10_d0.21.0_s0](runs/2026-12-27_qwen3-l-c-e10_d0.21.0_s0/) | 36.3M | 0.21.0 | 54 | 0.284 | 67.6% | 64.1% | 241/495 |
| [2026-12-27_qwen3-l-c-e10_d0.21.0_s1](runs/2026-12-27_qwen3-l-c-e10_d0.21.0_s1/) | 36.3M | 0.21.0 | 52 | 0.282 | 70.1% | 65.8% | 241/495 |
| [2026-12-27_qwen3-l-c-e10_d0.21.0_s2](runs/2026-12-27_qwen3-l-c-e10_d0.21.0_s2/) | 36.3M | 0.21.0 | 51 | 0.280 | 70.8% | 65.3% | 225/495 |
| [2026-12-28_qwen3-l-c-e10_d0.22.0_s0](runs/2026-12-28_qwen3-l-c-e10_d0.22.0_s0/) | 36.3M | 0.22.0 | 55 | 0.281 | 69.9% | 65.4% | 235/495 |
| [2026-12-28_qwen3-l-c-e10_d0.22.0_s1](runs/2026-12-28_qwen3-l-c-e10_d0.22.0_s1/) | 36.3M | 0.22.0 | 54 | 0.287 | 67.2% | 64.5% | 244/495 |
| [2026-12-28_qwen3-l-c-e10_d0.22.0_s2](runs/2026-12-28_qwen3-l-c-e10_d0.22.0_s2/) | 36.3M | 0.22.0 | 55 | 0.283 | 68.9% | 64.9% | 235/495 |
| [2026-12-28_qwen3-l-c-e10_d0.23.0_s0](runs/2026-12-28_qwen3-l-c-e10_d0.23.0_s0/) | 36.3M | 0.23.0 | 54 | 0.283 | 68.4% | 64.0% | 237/495 |
| [2026-12-28_qwen3-l-c-e10_d0.23.0_s1](runs/2026-12-28_qwen3-l-c-e10_d0.23.0_s1/) | 36.3M | 0.23.0 | 70 | 0.280 | 71.4% | 67.0% | 248/495 |
| [2026-12-28_qwen3-l-c-e10_d0.23.0_s2](runs/2026-12-28_qwen3-l-c-e10_d0.23.0_s2/) | 36.3M | 0.23.0 | 47 | 0.284 | 68.4% | 64.6% | 230/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5_d0.24.0_s0](runs/2026-12-28_qwen3-l-c-e10-instructions0.5_d0.24.0_s0/) | 36.3M | 0.24.0 | 42 | 0.289 | 69.2% | 64.2% | 231/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5_d0.24.0_s1](runs/2026-12-28_qwen3-l-c-e10-instructions0.5_d0.24.0_s1/) | 36.3M | 0.24.0 | 41 | 0.290 | 67.7% | 64.6% | 228/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5_d0.24.0_s2](runs/2026-12-28_qwen3-l-c-e10-instructions0.5_d0.24.0_s2/) | 36.3M | 0.24.0 | 44 | 0.285 | 71.7% | 67.4% | 226/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5_d0.25.0_s0](runs/2026-12-28_qwen3-l-c-e10-instructions0.5_d0.25.0_s0/) | 36.3M | 0.25.0 | 49 | 0.292 | 67.5% | 64.1% | 243/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5_d0.25.0_s1](runs/2026-12-28_qwen3-l-c-e10-instructions0.5_d0.25.0_s1/) | 36.3M | 0.25.0 | 50 | 0.292 | 67.9% | 64.6% | 236/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5_d0.25.0_s2](runs/2026-12-28_qwen3-l-c-e10-instructions0.5_d0.25.0_s2/) | 36.3M | 0.25.0 | 43 | 0.291 | 68.4% | 63.4% | 233/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5-l4base_d0.26.0_s0](runs/2026-12-28_qwen3-l-c-e10-instructions0.5-l4base_d0.26.0_s0/) | 36.3M | 0.26.0 | 71 | 0.300 | 54.9% | 53.0% | 234/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5-l4base_d0.26.0_s1](runs/2026-12-28_qwen3-l-c-e10-instructions0.5-l4base_d0.26.0_s1/) | 36.3M | 0.26.0 | 203 | 0.305 | 55.1% | 52.9% | 227/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5-l4base_d0.26.0_s2](runs/2026-12-28_qwen3-l-c-e10-instructions0.5-l4base_d0.26.0_s2/) | 36.3M | 0.26.0 | 109 | 0.295 | 58.3% | 55.8% | 229/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5-l4b_d0.26.1_s0](runs/2026-12-28_qwen3-l-c-e10-instructions0.5-l4b_d0.26.1_s0/) | 36.3M | 0.26.1 | 75 | 0.300 | 55.7% | 53.2% | 235/495 |
| [2026-12-28_qwen3-l-c-e10-instructions0.5-l4b_d0.26.1_s2](runs/2026-12-28_qwen3-l-c-e10-instructions0.5-l4b_d0.26.1_s2/) | 36.3M | 0.26.1 | 76 | 0.294 | 57.3% | 53.7% | 229/495 |
<!-- runs:end -->
