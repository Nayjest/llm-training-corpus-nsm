# Training configs

A config is one TOML file: the model, the data, the schedule and what is
measured. `python -m training.train training/configs/s.toml --seed 0`
trains one, and a [launch file](../cloud/README.md#the-launch-file) names
configs to train on rented GPUs. What each key means is in
[training/README.md](../README.md) and in the docstring of
[train.py](../train.py).

## Folders

- **`training/configs/`**: the recipes to train now. These are the main
  model, its sizes, the chat recipes and the books recipes.
- **`experiments/<experiment>/`**: the arms of one experiment that is
  still going on. The folder has the name of the experiment's folder under
  [experiments/](../../experiments/README.md), or of the document that
  describes it.
- **`archive/`**: configs of finished experiments, in
  `archive/<experiment>/`, and one-off configs of no experiment, at the
  top. They are kept so that their runs can be trained again, and some
  tests read them. When an experiment is finished, its folder moves here
  as a whole.

All the configs stay under `training/`. A cloud launch ships what git
tracks there (`training/cloud/ship.py`).

## Names

A config's `name` is its file's stem, and no two configs share it in any
folder (`training.test_configs` checks it). A run id names the config by
it: `<date>_<name><suffixes>_d<datasets version>_s<seed>`. The suffixes
come from the config: `-families`, the books schedule (`-mixed-full1`,
`-q0.5`), the in-place instructions (`-inplace0.5`), `-packed`. After them
come the decoder's mark and version (`-vg8.1` today, `common.DECODERS`) and
then a tag (`-x`). For example, `s-c-fast-x3.toml` trains as
`<date>_s-c-fast-x3-families-mixed-full1-q0.5-inplace0.5-vg8.1_d<version>_s0`.
See [run ids](../README.md#run-ids) and
[decoder versions](../README.md#decoder-versions).

## Old names

Until 2026-12-31, every config was `qwen3-<name>.toml`, from the time
when Qwen3 was the decoder. Since 2026-12-28 every config trains Value +
Gated Attention, and the decoder's mark already ends the run's name, so
the prefix no longer said anything. [renamed.tsv](renamed.tsv) lists
every old name and the file that holds that config now: `qwen3-s-c-fast-x3`
is `s-c-fast-x3.toml`, and `qwen3-s-r32k` is
`archive/skills-over-text/s-r32k.toml`. It is a table, not code, so it sits
beside the configs and `grep` finds either name in it. Each place that
opens a config reads it through `training.common.config_path`:

- **An old path still trains.** `python -m training.train
  training/configs/qwen3-s.toml` prints the new path and trains `s.toml`
  under its new name. A launch file that names an old path does the same.
- **Launches and runs keep going.** A launch begun before the rename keeps
  its old paths and run names in `launch.json`. `--resume` goes on with an
  unfinished run begun under the old name, and the run keeps that name.
  The cloud agent finds such a run under either name.
- **History keeps its names.** Run folders, `runs/index.jsonl`, papers
  and experiment reports keep the old names, because a run id is never
  renamed. A lookup of a config's runs takes both names from
  `common.config_names` (`training.book_report` does).
- **Old names are not reused.** A new `qwen3-*.toml` fails
  `training.test_configs`, which the light CI check runs.

To move or rename a config later, `git mv` it, set its `name`, and add a
line to `renamed.tsv` for the old name. Never remove a line from it.

## Adding a config

1. Start from the nearest recipe below. In a comment at the top, say what
   the config is for and how it differs from that recipe.
2. Give it a name of its own, without the `qwen3-` prefix, and make it the
   file's stem. A config that differs from another must not share its
   name: two runs of one name, on the same day, get the same id
   ([run ids](../README.md#run-ids)).
3. Put it in the folder where it belongs: at the top for a recipe to train
   from now on, and in `experiments/<experiment>/` for an arm of an
   experiment.
4. Add a row for it to the tables below.
5. Run `python -m unittest training.test_configs training.test_book_defaults`
   and `python -m training.check_digits`.

Training is not bit-reproducible by default. Arms that will be compared
seed by seed, or a control that later arms will reuse, can set
`[train] deterministic = true`: a repeat of the config and seed then gives the
same weights, at about 1.1× the step time, on the same GPU model, image and
packages. It is off in every recipe but `s-c-fast-x3-det`. See
[deterministic runs](../README.md#deterministic-runs) for when to use it and its limits.

Since vg3.1 a config's tokenizer keeps the decisive words whole, each one token, unless
`[data] whole = false` says otherwise. The decoder version stays the same. `whole = true` gives
an older decoder the whole words. See
[decisive words kept whole](../README.md#vg31-decisive-words-kept-whole).

## Recipes

| config | size | what it is for |
|---|---|---|
| [s](s.toml) | S, 8.9M | The main model. It reads the corpus's text for 30 epochs, with the 79 skills of `nsm.core.symbolic` on top, 128,000 records each, under the strict gate, in digits and in words (F27). |
| [s-plain](s-plain.toml) | S, 8.9M | S as the [training paper](../paper/README.md) trained it: the corpus as released, 10 epochs, no skill stream. `s` was this until F27. |
| [m](m.toml) | M, 17.3M | The paper's recipe one size up. |
| [xs](xs.toml) | XS, 4.5M | S made smaller and trained the same way: the size ladder (paper, section 5.7). |
| [2xs](2xs.toml) | 2XS, 2.3M | The same, smaller. The cloud's examples use it for smoke runs. |
| [3xs](3xs.toml) | 3XS, 1.3M | The same, smaller. |
| [4xs](4xs.toml) | 4XS, 0.74M | The smallest size. Most training tests read it. |
| [s-c](s-c.toml) | S, 8.9M | The general-purpose chat model: variant C of [chat §8](../../docs/proposals/chat.md) (the layouts mixed through training, then a short chat phase) with the main model's skills recipe, 30 epochs (#433). |
| [m-c](m-c.toml) | M, 17.3M | `s-c` at M. |
| [s-c-e10](s-c-e10.toml) | S, 8.9M | Variant C for ten epochs, without the skills, the book prose in rows of 2,048 tokens ([long book rows](../README.md#long-book-rows)). It is the base of the decoder studies in [confirm_sat](../../experiments/confirm_sat/README.md) and [fast_study](../../experiments/fast_study/README.md). |
| [m-c-e10](m-c-e10.toml) | M, 17.3M | `s-c-e10` at M. |
| [l-c-e10](l-c-e10.toml) | L, 36M | `m-c-e10` one size up: the base of the chat studies at L, from [one size up](../README.md#one-size-up) (F33) on. |
| [2xl-c-e10](2xl-c-e10.toml) | 2XL, 99M without the embedding | `l-c-e10` at 2XL: the largest standard size. At the ten epochs' 506M tokens it is the knee of abilities against training time, about 3 hours on one RTX 3090 (F62); 3XL adds little for 1.65 times the time. |
| [2xl-c-e40](2xl-c-e40.toml) | 2XL, 99M without the embedding | `2xl-c-e10` for 40 epochs: 2XL at its optimum of tokens, about 20 a parameter (`python -m training.plan <run> --optimum`). The release's 2XL since datasets 0.38.0, about 13-14 hours on one RTX 3090. |
| [s-c-pool5](s-c-pool5.toml) | S, 8.9M | `s-c-e10` on a fresh pool: five times the release, every type in its share ([data supply](../../docs/data-supply.md)), read twice, so ten epochs of the release in tokens but a renewable record read about twice instead of ten times. Records longer than 512 tokens are read in rows of 2,048 (`[books] records`). The release's S from datasets 0.39.0. |
| [m-c-pool5](m-c-pool5.toml) | M, 17.3M | `s-c-pool5` at M. |
| [l-c-pool5](l-c-pool5.toml) | L, 36.3M | `s-c-pool5` at L. |
| [2xl-c-pool5](2xl-c-pool5.toml) | 2XL, 99M without the embedding | `2xl-c-e40` on the same fresh pool, read eight times: forty epochs of the release in tokens, a renewable record read about eight times instead of forty. About 13-14 hours on one RTX 3090. |
| [s-c-fast](s-c-fast.toml) | S, 8.9M | The chat model in about 20 minutes on one RTX 3090: `s-c`'s layouts, skills and chat phase, with the text read once from a fresh pool. A small model to test ideas on. |
| [s-c-fast-x3](s-c-fast-x3.toml) | S, 8.9M | `s-c-fast` at three times its steps, about an hour: where the abilities flatten against training time (F35). |
| [s-c-fast-x3-det](s-c-fast-x3-det.toml) | S, 8.9M | `s-c-fast-x3` with deterministic kernels: a repeat of a seed gives the same weights, at about 1.1× the step time. It is for arms paired on seeds and for a control that later arms reuse ([deterministic runs](../README.md#deterministic-runs)). |
| [s-books](s-books.toml) | S, 8.9M | The ten-epoch chat recipe with the [external books](../README.md#external-books). |
| [m-books](m-books.toml) | M, 17.3M | `s-books` at M. |

## Experiments

| config | size | experiment | what it is for |
|---|---|---|---|
| [4xs-scale4](experiments/readout/4xs-scale4.toml) | 4XS, 0.74M | [readout](../../experiments/readout/README.md) | `4xs` with a fixed multiplier before the tied head. The open follow-up compares it over the full schedule. |
| [l-dialogue](experiments/dialogue/l-dialogue.toml) | L, 36M | [dialogue](../../experiments/dialogue/README.md) | The L text phase with a fixed chat budget, for matched quota comparisons of the dialogue moves. It is the default of `training.audit_dialogue`. |
| [l-families](experiments/contrast/l-families.toml) | L, 36M | [contrast](../../docs/contrast.md) | The L text phase with whole replay rows for contrast families and a fixed 3,072-step chat phase. It is the default of `training.contrast` and `training.audit_contrast`. |
| [s-books-prose](experiments/book_pass/s-books-prose.toml) | S, 8.9M | [book_pass](../../experiments/book_pass/README.md) | `s-books` with the books read as prose alone. It is the full-pass comparison's recipe, and the control of `s-books-chatq`. |
| [l-c-scale](experiments/scaling/l-c-scale.toml) | L, 36M | [scaling](../../experiments/scaling/README.md) | `l-c-e10` at any number of epochs: `periodic` plans every ten epochs of the release as `l-c-e10` plans them, so at 10 epochs it is `l-c-e10` as it was before long book rows (F56). |
| [m-c-scale](experiments/scaling/m-c-scale.toml) | M, 17.3M | [scaling](../../experiments/scaling/README.md) | `m-c-e10` at any number of epochs, the same way. |
| [s-c-scale](experiments/scaling/s-c-scale.toml) | S, 8.9M | [scaling](../../experiments/scaling/README.md) | `s-c-e10` at any number of epochs, the same way. |
| [s-c-scale-pool4](experiments/scaling/s-c-scale-pool4.toml) | S, 8.9M | [scaling](../../experiments/scaling/README.md) | `s-c-scale` on a fresh pool of four times the stories and talks (R3 of round 1). |
| [s-c-scale-wd3](experiments/scaling/s-c-scale-wd3.toml) | S, 8.9M | [scaling](../../experiments/scaling/README.md) | `s-c-scale` with weight decay 0.3 (R4 of round 1). |
| [xl-c-e10](experiments/scaling/xl-c-e10.toml) | XL, 59M without the embedding | [scaling](../../experiments/scaling/README.md) | `l-c-e10` at the ladder's next size: the check of the scaling law above L ([proposal §5](../../docs/proposals/scaling.md)). |
| [3xl-c-e10](experiments/scaling/3xl-c-e10.toml) | 3XL, 206M without the embedding | [scaling](../../experiments/scaling/README.md) | [`2xl-c-e10`](2xl-c-e10.toml) at twice its size. On a 24 GB GPU (RTX 3090) it takes its batch in two passes (`micro_batch = 16`, [micro-batches](../README.md#micro-batches)); on a larger GPU remove the key. |

## Archive

Finished experiments. The findings are in
[experiments/README.md](../../experiments/README.md#key-findings) and in
each experiment's report.

### Skills over text

[training/skills-over-text.md](../skills-over-text.md), F22–F28. These
are the arms that found the main model's skills recipe.

| config | size | arm |
|---|---|---|
| [s-text](archive/skills-over-text/s-text.toml) | S, 8.9M | Stage 1 control: 10 epochs of text, no skills. |
| [s-r8k](archive/skills-over-text/s-r8k.toml) | S, 8.9M | Stage 1: 8,000 records a skill on top of 10 epochs. |
| [s-r32k](archive/skills-over-text/s-r32k.toml) | S, 8.9M | Stage 1: 32,000 records a skill. It is also stage 2's `even` arm and stage 3's digits arm. |
| [s-r128k](archive/skills-over-text/s-r128k.toml) | S, 8.9M | Stage 1: 128,000 records a skill. |
| [s-r512k](archive/skills-over-text/s-r512k.toml) | S, 8.9M | Stage 1b: 512,000 records a skill. |
| [s-text-e20](archive/skills-over-text/s-text-e20.toml) | S, 8.9M | Stage 1 control with twice the text: 20 epochs. |
| [s-r32k-e20](archive/skills-over-text/s-r32k-e20.toml) | S, 8.9M | Stage 1: 32,000 records a skill on 20 epochs. |
| [xs-text](archive/skills-over-text/xs-text.toml) | XS, 4.5M | Stage 1 control at XS. |
| [xs-r8k](archive/skills-over-text/xs-r8k.toml) | XS, 4.5M | Stage 1 at XS: 8,000 records a skill. |
| [xs-r32k](archive/skills-over-text/xs-r32k.toml) | XS, 4.5M | Stage 1 at XS: 32,000 records a skill. |
| [xs-r128k](archive/skills-over-text/xs-r128k.toml) | XS, 4.5M | Stage 1 at XS: 128,000 records a skill. |
| [s-r32k-rising](archive/skills-over-text/s-r32k-rising.toml) | S, 8.9M | Stage 2: the skill rows rise from 0.25 to 1.75 of their mean share. |
| [s-r32k-late](archive/skills-over-text/s-r32k-late.toml) | S, 8.9M | Stage 2: every skill row in a last phase, from 80% of the rows. |
| [s-r32k-blocks](archive/skills-over-text/s-r32k-blocks.toml) | S, 8.9M | Stage 2: the skill rows in 10 blocks, with text between them. |
| [s-r32k-ordered](archive/skills-over-text/s-r32k-ordered.toml) | S, 8.9M | Stage 2: the skills with prerequisites brought in over the first 30%, easier first. |
| [s-r32k-gated](archive/skills-over-text/s-r32k-gated.toml) | S, 8.9M | Stage 2: catalogue C3c's strict gate. |
| [s-r8k-words](archive/skills-over-text/s-r8k-words.toml) | S, 8.9M | Stage 3: the kinds in words beside those in digits, 8,000 records a skill. |
| [s-r32k-words](archive/skills-over-text/s-r32k-words.toml) | S, 8.9M | Stage 3: the same at 32,000. |
| [s-r128k-words](archive/skills-over-text/s-r128k-words.toml) | S, 8.9M | Stage 3: the same at 128,000. |
| [s-r32k-scr](archive/skills-over-text/s-r32k-scr.toml) | S, 8.9M | Stage 3: the scrambled control of `s-r32k`, each record with another's answers. |
| [s-r32k-words-scr](archive/skills-over-text/s-r32k-words-scr.toml) | S, 8.9M | Stage 3: the scrambled control of `s-r32k-words`. |
| [s-r128k-scr](archive/skills-over-text/s-r128k-scr.toml) | S, 8.9M | Stage 3b: the scrambled control of `s-r128k`. |
| [s-r128k-words-scr](archive/skills-over-text/s-r128k-words-scr.toml) | S, 8.9M | Stage 3b: the scrambled control of `s-r128k-words`. |
| [s-r32k-e20-words-gated](archive/skills-over-text/s-r32k-e20-words-gated.toml) | S, 8.9M | The recipe check: every setting that won its stage, at 32,000 records a skill on 20 epochs. |
| [s-r128k-e20-words-gated](archive/skills-over-text/s-r128k-e20-words-gated.toml) | S, 8.9M | The recipe check at 128,000 records a skill. |
| [s-text-e30](archive/skills-over-text/s-text-e30.toml) | S, 8.9M | Control: 30 epochs of text. |
| [s-r128k-e30-words-gated](archive/skills-over-text/s-r128k-e30-words-gated.toml) | S, 8.9M | The recipe on 30 epochs of text: the main model's recipe (F27). |
| [s-text-e40](archive/skills-over-text/s-text-e40.toml) | S, 8.9M | Control: 40 epochs of text. |
| [s-r128k-e40-words-gated](archive/skills-over-text/s-r128k-e40-words-gated.toml) | S, 8.9M | The recipe on 40 epochs of text. |
| [s-c-text-e30](archive/skills-over-text/s-c-text-e30.toml) | S, 8.9M | The chat check's control: `s-c`'s layouts and chat phase on 30 epochs of text, no skills. |
| [s-c-r128k-e30-words-gated](archive/skills-over-text/s-c-r128k-e30-words-gated.toml) | S, 8.9M | The chat check: the recipe with `s-c`'s layouts and chat phase (F28). `training.skills_over_text.chat_eval` reads it. |

### Foundations

[training/foundations](../foundations/README.md), F10: do symbolic
records make the text learn faster? The arms differ in `[data]` alone,
and all train the same number of steps.

| config | size | arm |
|---|---|---|
| [s-sym-none](archive/foundations/s-sym-none.toml) | S, 8.9M | The control: no symbolic record read. |
| [s-sym-mixed](archive/foundations/s-sym-mixed.toml) | S, 8.9M | The corpus as released: symbolic records mixed into every epoch, 0.87% of the tokens. |
| [s-sym-x6](archive/foundations/s-sym-x6.toml) | S, 8.9M | Symbolic records read six times an epoch: 5.0% of the tokens. |
| [s-sym-first](archive/foundations/s-sym-first.toml) | S, 8.9M | The same records all read before the first epoch: 10 passes, about 100 steps. |
| [s-sym-first-x6](archive/foundations/s-sym-first-x6.toml) | S, 8.9M | As many symbolic tokens as `s-sym-x6`, all read first: 58 passes, about 570 steps. |
| [s-skills](archive/foundations/s-skills.toml) | S, 8.9M | The [skill stream](../README.md#the-skill-stream) at 1% of the rows, step for step as `s-sym-mixed` and `s-sym-none` (#351). |
| [s-skills-digits](archive/foundations/s-skills-digits.toml) | S, 8.9M | `s-skills` with every digit a token of its own. `training.test_tokenizer` reads the pair. |

### Chat layouts

[docs/proposals/chat.md §8](../../docs/proposals/chat.md): where the
chat template comes in. Variant C won, and the `-c` recipes above carry it
on.

| config | size | arm |
|---|---|---|
| [3xs-a](archive/chat-layouts/3xs-a.toml) | 3XS, 1.3M | A: the corpus format through the main phase, then a short chat phase. |
| [3xs-b](archive/chat-layouts/3xs-b.toml) | 3XS, 1.3M | B: the layouts mixed from the start, no chat phase. |
| [3xs-c](archive/chat-layouts/3xs-c.toml) | 3XS, 1.3M | C: both. |
| [xs-a](archive/chat-layouts/xs-a.toml) | XS, 4.5M | A at XS. |
| [xs-b](archive/chat-layouts/xs-b.toml) | XS, 4.5M | B at XS. |
| [xs-c](archive/chat-layouts/xs-c.toml) | XS, 4.5M | C at XS. |
| [s-a](archive/chat-layouts/s-a.toml) | S, 8.9M | A at S. |
| [s-b](archive/chat-layouts/s-b.toml) | S, 8.9M | B at S (C at S became `s-c`). |

### One-offs

| config | size | what it was for |
|---|---|---|
| [s-nonames](archive/s-nonames.toml) | S, 8.9M | S with a tokenizer that learnt no person's name as a token (paper, section 5.6, exploratory). |
| [s-c-fresh](archive/s-c-fresh.toml) | S, 8.9M | `s-c` on five times the release's stories and talks, trained until valid answers stop improving ([layouts and the chat phase](../README.md#layouts-and-the-chat-phase)). |
| [m-c-fast](archive/m-c-fast.toml) | M, 17.3M | M on `s-c-fast`'s data, step for step: the size axis of the curve of abilities against training time (F35). |
| [s-books-chatq](archive/s-books-chatq.toml) | S, 8.9M | `s-books` with a quarter of the chat phase as book excerpts and the questions they answer. Its control is `s-books-prose` ([external books](../README.md#external-books)). |
