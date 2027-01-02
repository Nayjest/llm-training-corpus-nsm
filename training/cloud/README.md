# training/cloud: runs on rented GPUs at vast.ai

One command rents the cheapest suitable GPUs at [vast.ai](https://vast.ai),
sends them the code and the data, trains the runs that
[`training/cloud.yml`](../cloud.yml) lists, and brings the results home:
`training/runs/<run>/` and `training/checkpoints/<run>/`, the same
places a run trained here uses. It destroys each machine once its
results are home. A machine that is paused or lost along the way is
replaced, and its runs go on from the last saved step
([`--resume`](../README.md) of `training.train`).

```
python -m training.cloud setup        # once: check the key, the balance and the ssh key
python -m training.cloud offers       # what would be rented now, and at what price
python -m training.cloud up           # launch, and watch it until it ends
```

`up` serves a [dashboard](#the-dashboard) at http://127.0.0.1:8790 while it watches.
It first works out the run ids the launch will use and refuses it when
another run has one of them, here, in another worktree, on `origin/main`
or in a running launch. A run id names the recipe and the decoder's
version, not the rest of the config, so a recipe trained twice in a day
with another config needs `tag:` ([Run ids](../README.md#run-ids)).
From renting a machine to its first training step takes about 90 seconds
on a host with a fast link, most of it the host pulling the image: see
[A fast start](#a-fast-start-what-it-costs-measured).

Contents: [Before the first launch](#before-the-first-launch) ·
[Examples](#examples) · [The launch file](#the-launch-file) ·
[A fast start](#a-fast-start-what-it-costs-measured) ·
[Cheap](#cheap-the-choices-made) · [What happens](#what-happens) ·
[Watching, stopping, coming back](#watching-stopping-coming-back) ·
[When something goes wrong](#when-something-goes-wrong) · [Files](#files)

Every config run includes the selected books and passage questions by
default. Set `no_books: true` on a run to omit them. The agent passes
`--no-books` and the package skips the books if no run needs them.
Mixed training defaults to one full read of every eligible passage
across the run. Budget for extra steps, including the longer chat phase.
For the old sampled mix use `book_min_passes: 0` on the run. The agent
passes `--book-min-passes 0`. Smoke checks default to zero. See the
[paired comparison](../cloud-books-full.yml) and [coverage rules](../README.md#full-book-passes).

The same runs fill spare space with fresh instructions once, with up to
384 attempts by default. Set `instruction_rate: 0` on a run to opt out.
The agent passes the rate to the trainer and both use the same name.

New config runs train with [Value + Gated Attention](../README.md#value--gated-attention)
at every size. To reproduce the legacy Qwen3 decoder add `legacy_qwen3: true`
to a config row under `runs`. The agent passes `--legacy-qwen3` and tracks
the separate `-qwen3v1` name. Every run's name ends with its decoder and
version. New runs use [`-vg9`](../README.md#vg9). To continue a vg8.1 run,
set `legacy_vg81: true` on its original config row. The agent passes
`--legacy-vg8.1` to keep the previous decoder. To continue a vg8 run,
set `legacy_vg8: true` on its original config row. The agent passes
`--legacy-vg8` to retain the original mixed-batch policy. To continue a vg7 run,
set `legacy_vg7: true` on its original config row. The agent passes
`--legacy-vg7` and keeps the decoder without Binding. To continue a vg6.1 run,
set `legacy_vg61: true` on its original config row. The agent passes
`--legacy-vg6.1` and keeps the decoder without Refine. To continue a vg6 run,
set `legacy_vg6: true` on its config row. The agent passes `--legacy-vg6`
and keeps the PyTorch recurrence. To continue a vg5.1 run,
set `legacy_vg51: true` on its config row. The agent passes `--legacy-vg5.1`
and keeps the single middle recurrent layer. To continue a vg5 run,
set `legacy_vg5: true` on its config row. The agent passes `--legacy-vg5`
and keeps the older training arithmetic. Set `legacy_vg41: true`
for a vg4.1 config row. The agent passes `--legacy-vg4.1` and keeps the
previous decoder with the fused text loss. To continue a vg4 run,
set `legacy_vg4: true` on its config row. The agent passes `--legacy-vg4`
and keeps the original loss and run name. To continue a vg3.1 run, set
`legacy_vg31: true` on its config row. The agent passes `--legacy-vg3.1` and
keeps the whole-word tokenizer and the `-vg3.1` name.
Set `legacy_vg3: true` on a config row to pass
`--legacy-vg3` and keep vg3's tokenizer and `-vg3` name: the packer then makes and ships
that tokenizer ([vg3.1](../README.md#vg31-decisive-words-kept-whole)). A run of vg3 goes on
only with it. Set `legacy_vg21: true` on a config row
to pass `--legacy-vg2.1` and retain the earlier dimensions, training
recipe and `-vg2.1` name. Set `legacy_vg2: true`
to pass `--legacy-vg2` and keep `-vg2` training arithmetic and names.
Choose only one compatibility flag. See [decoder versions](../README.md#decoder-versions)
and [GEGLU backend selection](../README.md#fused-geglu-in-vg21).
Resume a historical launch with its
original revision and YAML. New defaults change what data the model sees. Explicit `backend: packed` retains historical `-packed`
names. Old Qwen3 runs without a saved backend resume in native layout.

## Before the first launch

1. **An account with credit.** Top up a few dollars at
   console.vast.ai (Billing). A 3090 costs about $0.20 an hour on
   demand; a smoke run costs a cent or two, and a run of `s` (about
   an hour) some 20 cents.
2. **The API key.** console.vast.ai, Account, API Keys: create one and
   put it in `training/.env` of the checkout you run from (a worktree
   has its own), next to the Hugging Face token. Git ignores the file;
   [`training/.env.example`](../.env.example) shows what goes in it:
   ```
   cp training/.env.example training/.env      # then fill in VAST_API_KEY
   ```
3. **An ssh key.** The launcher talks to the machines over ssh with
   `~/.ssh/id_ed25519` (`ssh_key` in the yml). If you have none, run
   `ssh-keygen -t ed25519`. `python -m training.cloud setup` registers
   its `.pub` at vast.ai. A key is let into machines rented after it is registered.

`ssh` and `tar` must be on the PATH. Windows 10 and later have both, and so do Linux and macOS.
The launcher itself uses only the standard library and PyYAML.

## Examples

Each is a yml of its own, run with `python -m training.cloud up <file>`.
Keys left out keep the values of [`training/cloud.yml`](../cloud.yml).

**Try the setup first: a smoke run** (a few minutes, a cent or two). The
whole pipeline runs on a sliver of the data, and the results land in
`training/runs/_smoke/`:

```yaml
runs:
  - config: training/configs/2xs.toml
    smoke: true
budget: 0.5
max_hours: 1
```

**Several seeds at once, one machine each.** Independent runs finish in
the time of one, and each machine starts in parallel with the others:

```yaml
runs:
  - config: training/configs/s.toml
    seeds: [0, 1, 2]
machines: 3
budget: 3.0
```

**A sweep of sizes on two machines.** The runs are shared out longest
first, so the two machines end at about the same time:

```yaml
runs:
  - {config: training/configs/xs.toml, seeds: [0]}
  - {config: training/configs/s.toml, seeds: [0]}
  - {config: training/configs/m.toml, seeds: [0]}
machines: 2
```

**A long run, as cheap as it gets.** Interruptible machines and 4090s
only. A machine that is outbid loses at most `save_minutes` of work:

```yaml
runs:
  - {config: training/configs/m.toml, seeds: [0], epochs: 20}
gpus: {RTX 4090: 1.6}
interruptible: true
max_price: 0.40
max_hours: 24
```

**A command instead of a config: an experiment's sweep.** A run with
`command` runs that command, in bash, in the code's folder on the
machine, with `PYTHONPATH` set to it and `python` being the Python that
has PyTorch. Its `results` folder comes home when the command ends and
every `pull_minutes` while it runs. `name` is its key in the dashboard
and in `logs/`:

```yaml
runs:
  - command: python -m experiments.skill_unlock.sweep --tag boundary --arms trace,direct,internalize --seeds 0 -- --budget 20000
    name: boundary-s0
    results: experiments/skill_unlock/results/boundary
  - command: python -m experiments.skill_unlock.sweep --tag boundary --arms trace,direct,internalize --seeds 1 -- --budget 20000
    name: boundary-s1
    results: experiments/skill_unlock/results/boundary
machines: 2
budget: 1.0
max_hours: 2
```

With a command run, the files of `experiments/` are sent too, as they
are in your working tree, results included. A command run that fails is
started again up to twice, and a lost machine's command starts again on
the next one with the results that came home so far. Neither goes on
from where it stopped unless the command skips what its results folder
already holds, as `experiments.skill_unlock.sweep` does.

A launch prints what each machine does. A typical start, from renting
to the first training step, looks like this:

```
launch 2026-12-12_181702: 3 run(s) on 3 machine(s), at most $1.0
18:17:04 m2: rented RTX 3090 at $0.208/h (Bulgaria, BG), instance 65490561
18:18:36 m3: start: container +37 s, running +44 s, ssh +44 s, code sent +55 s, pip done +55 s, training +55 s, first step +85 s
18:18:59 m3: qwen3-4xs_s9_smoke done: 2026-12-12_qwen3-4xs_d0.10.0_s9 taken home (7 MB in 7 s)
```

## The launch file

[`training/cloud.yml`](../cloud.yml) says what to train, on what, and
for how much. Copy it to try something else (`python -m training.cloud up my.yml`).

| key | what it does |
|---|---|
| `runs` | a config of `training/configs/` and its `seeds`. `epochs` replaces the config's; `smoke: true` runs the whole pipeline on a sliver of the data; `tag` (letters, digits, `.` and `-`) ends the run's name, for an id that no other run has ([Run ids](../README.md#run-ids)); `weight` (1 by default) multiplies the run's estimated length, for a run longer than its epochs say (skill records on top of them). `bench: true` asks the chat bench on the machine before the run is done (`training.train --bench`), so its results come home with it. Or a `command` with its `name`, and optionally its `results` folder (it comes home), a `weight` (1 by default: how long it takes compared with the other command runs, for sharing them out) and the `languages` whose dataset files it reads ([an example](#examples)). |
| `machines` | how many machines at once. Runs are shared out, the longest first onto the least loaded machine, and a machine trains its runs one after another. |
| `gpus` | the GPUs to rent, with how fast each trains our models compared with a 3090. An offer is ranked by its price divided by this speed. |
| `interruptible` | rent on demand (the default), or bid for spare capacity: a little cheaper, and may be taken away. |
| `bid` | interruptible only: the bid, as a multiple of the offer's lowest bid. |
| `max_price` | dollars an hour per machine, at most. |
| `budget` | dollars for the whole launch. When it is spent, results are taken home and the machines are destroyed. |
| `max_hours` | each machine stops itself after this long, even if the launcher on your computer is gone. |
| `offer` | what a host must have: `reliability`, `inet_down` (Mbit/s), `cpu_cores`, `cuda` (highest CUDA its driver runs), `verified`, the `disk` to rent in GB and, optionally, `cpu_ram`, its memory in GB (a run on a fresh pool holds several times the release's records). |
| `exclude_countries` | countries whose hosts are never rented (`CN`: Docker Hub is too slow from there). |
| `boot_minutes` | a machine that is not running the code by then is dropped, and another one is rented. Its host is skipped by every launch for a day (`checkpoints/_cloud/bad_hosts.json`). |
| `price_slack` | among offers at most this much dearer per unit of work than the cheapest (0.15: 15%), the one with the fastest link is rented. |
| `image`, `pip` | the Docker image (PyTorch is in it) and the packages installed on top. |
| `save_minutes` | `last.pt` is also saved this often during an epoch. |
| `pull_minutes` | how often `last.pt` of a running run is copied home. |
| `outbid_minutes` | how long a paused machine is waited for before its runs move to a new one. |
| `linger_minutes` | how long a machine whose runs ended waits to be emptied before it stops itself. The launcher waits as long for transfers that keep failing ([When something goes wrong](#when-something-goes-wrong)). |

A run trains with deterministic kernels when its config says
`[train] deterministic = true`: a repeat of a config and seed then gives the
same weights, at about 1.1× the step time
([Deterministic runs](../README.md#deterministic-runs)). The launch file
has no key for it, so give such runs a config of their own. The weights
repeat only on the same GPU model, image and packages. For arms that
should pair seed by seed, keep one GPU model in `gpus`, and keep `image`
and `pip` the same in every launch the arms come from.

### A fast start: what it costs, measured

The start is everything between renting and the first training step. On
the first launches (smoke runs of `qwen3-2xs` on 3090s, December 2026) it went like this:

| step | took | what decides it |
|---|---|---|
| finding and renting an offer | under a second | one search, one call |
| the container runs | 23–34 s on links of 5 Gbit/s, 60–220 s on 0.6–1.9 Gbit/s; some hosts never get there | the host pulling the image: by far the largest part |
| the code arrives | 27 s for 30 MB to Japan, 8–11 s to Europe and Canada | 8 ssh streams at once (one stream took 388 s to Japan) |
| pip | 17 s, while the code arrives | five small packages; PyTorch is the image's |
| tokenizing the data | about 10 s on 24 cores here, ~30 s on 8 | `training.data`'s cache is not sent (163 MB) |
| the results come home | 20 s for 19 MB | 8 streams again |

What is done to keep it short:

- **PyTorch comes with the image, never from pip.** The image is the
  smallest one that has it, `pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime`,
  2.8 GB, the build `training/requirements.txt` names. pip installs only
  transformers, tokenizers, safetensors, numpy and PyYAML, with torch pinned
  to the image's version, so it can never replace torch. The CUDA 13.0 image
  needs `cuda` ≥ 13.0 on the host, and every cheap host had that.
- **Hosts with a fast link.** `inet_down` ≥ 500 Mbit/s, because the image
  pull is most of a start. It added 8% to the cheapest price. Within
  `price_slack` of the cheapest, the fastest link wins: the 5 Gbit/s host
  was a tenth of a cent dearer an hour and started in 30 s instead of 3 minutes.
- **The image does not matter, the host does.** vast.ai's own PyTorch
  image (`vastai/pytorch`, 4.7 GB) started no faster than the 2.8 GB
  `pytorch/pytorch` on the same hosts (31 s against 34 s, 205 against
  188 s): neither is cached on the hosts. The agent finds the Python that has
  torch, so either image works.
- **Everything that can overlap does.** The code archive is made while the
  machine is rented and starts. pip runs from the machine's onstart script
  while the code is sent. The launcher looks every 5 s while a machine
  starts and every 20 s after that.
- **No machine waits for another.** Each machine's turn runs on its own, so
  one that spends half an hour taking its results home through the slow
  proxy holds up neither the other machines nor the check of the budget:
  they are looked at as usual, and that machine's next turn comes when its
  transfer ends.
- **Several streams, not one.** One ssh stream to a far host crawls, so
  files travel as 8 parts at once both ways. More than about 10 at once
  are turned away by the machine's sshd.
- **The machine's own ssh port** (`ssh_direct`) first, vast.ai's proxy
  when it fails. The proxy is slower, and it once dropped a transfer. But in
  launch `2026-12-17_123242` a machine's own port dropped every transfer for
  40 minutes, while the proxy brought the same files home in one stream. A
  command whose connection fails is tried through the proxy. A fetch that the
  own port drops goes on through the proxy from where it stopped, then one
  part at a time. After that, the machine's later transfers go through the
  proxy first.
- **The tokenizer is made at home** (in about 5 s) and sent. A machine
  never trains one, so runs there and here read the same tokenizer.
- **No waiting on a machine that is stuck.** If it is not running the
  code within `boot_minutes` (8), or is paused before its code arrived, it
  is dropped and another one is rented, on another host: a host that
  failed once is skipped for a day by every launch. Three of the cheapest
  hosts, in California, never left "loading", launch after launch. Hosts in China are never rented (`exclude_countries`): one
  was still pulling the image after ten minutes, on a 540 Mbit/s link.
- **One machine per host.** The machines of one launch are spread over
  different hosts where the price allows, so one slow or broken host does
  not hold them all.

### Cheap: the choices made

- **Cheapest per unit of work, not per hour.** A 4090 is about 1.6
  times as fast as a 3090 on these models (`gpus`), so it is rented when
  its price is less than 1.6 times a 3090's. If you measure other speeds, change the numbers.
- **On demand by default.** Interruptible machines were only 15–20%
  cheaper ($0.16 against $0.18–0.19 an hour for a 3090), and two of the
  first three were taken away within 1–10 minutes, the second after its
  code had arrived. On vast.ai an on-demand renter takes the GPU whatever
  the bid. For short experiments the restarts cost more than the saving.
  For long runs `interruptible: true` may still pay off: a paused machine
  loses at most `save_minutes` of work, and its runs move after
  `outbid_minutes`.
- **Small models need CPU too.** A run of these sizes waits on Python
  as much as on the GPU, so `cpu_cores` ≥ 4 is required.
- **One machine per long run.** With `machines` equal to the number of
  runs, everything ends in the time of the longest run. One machine for
  all of them saves only the start-up of the others: a few minutes each.

## What happens

```
your computer                                   a rented machine
-------------                                   ----------------
up: pick the offer, rent it          ──────►    onstart: pip install the packages
send code.tar.gz and queue.json      ──────►    agent: python -m training.train … --resume, run by run
read status.json every 20 s          ◄──────    status.json: progress, last loss and evaluation
copy last.pt home every pull_minutes ◄──────    last.pt every save_minutes
a run ended: take its folder,        ◄──────
  final/ and best/ home
all ended: take the logs, destroy
```

- **The code.** The repository is private, so a machine does not clone
  it. It gets the files of your working tree: what git tracks or would
  track under `nsm/` and `training/`, the tokenizers, and the dataset
  files of the runs' languages; `experiments/` too when a run is a
  command. With them comes `git.json`, so run.json
  records the commit and the uncommitted diff as it does at home.
  `training/runs/`, `training/paper/` and the checkpoints are not sent.
- **The agent** ([agent.py](agent.py)) trains the queue on the machine,
  one run after another, always with `--resume`. It writes
  `/workspace/status.json`, which the launcher reads. When everything has
  ended, it waits `linger_minutes` for the launcher to empty the machine,
  then stops the machine. It also stops the machine after `max_hours`.
  A stopped machine keeps its disk and costs only the storage.
- **Resuming.** `python -m training.train … --resume` continues the
  newest unfinished run of the config, dataset version and seed from its
  `last.pt`: the weights, the optimizer, the step and the place in the
  epoch. The data order depends only on the seed and the epoch, so the
  resumed run reads the same batches. Rows of metrics.jsonl past the saved
  step are dropped and written again. run.json keeps its start and lists
  each resumption with its machine under `resumed`.
- **A paused or lost machine.** An interruptible machine that is outbid
  stops, and its disk stays. If it comes back within `outbid_minutes`, the
  agent starts again and the run resumes on it. If not, the launcher
  destroys it and rents another. The new machine gets the code and the
  `last.pt` copied home at most `pull_minutes` ago. The same happens to a
  machine that disappears.
- **Results.** As soon as a run ends, its `training/runs/<run>/`, its
  `final/` and `best/` weights and its line of `runs/index.jsonl` come
  home. Before each copy, the saved state too, the launcher compares the
  machine's `run.json` with the one at home. If the folders at home hold
  another run of the id (another start, decoder, decoder version or config), the files go
  to `training/checkpoints/_cloud/<launch>/collided/` instead and the
  launch says so. Only the launch's own copies go to a new machine
  ([Run ids](../README.md#run-ids)). After that, `training.report`, `training.bench` and
  `training.publish` ([training/README](../README.md)) work on it as on a run trained here. A
  command run's `results` folder comes home to the same path in your
  working tree. The machines'
  logs are kept in `training/checkpoints/_cloud/<launch>/logs/`.
- **Money.** The launcher counts the price of each machine for the time
  it runs. The dashboard also shows the account balance, which shows what
  vast.ai actually charged, storage included. When the count reaches
  `budget`, everything is taken home and every machine is destroyed.
  `up` refuses to start when the balance is below `budget` plus what
  the running launches may still spend: when the credit runs out,
  vast.ai stops every machine at once, and their runs start again from
  nothing. `--any-balance` launches anyway. A launch that meets an
  empty account keeps its offers and waits for credit.

## Watching, stopping, coming back

- `up` watches until the launch ends. Ctrl+C stops only the watching:
  the machines go on. A transfer under way is dropped, and the next watch
  makes it again. `python -m training.cloud watch` takes it up again,
  for the newest launch, or for one you name.
- With `up --detach` (it returns once every machine has its code), or
  after you close the terminal, the machines train, wait
  `linger_minutes`, and stop themselves with the results on their disks.
  A stopped machine costs only its disk, a few cents a day. The next `watch` starts them again and takes the results
  home. A stopped machine may find its GPU taken: the start then waits until the GPU is free.
- `python -m training.cloud status` prints one look, and
  `python -m training.cloud dashboard` serves only the page.
- `python -m training.cloud down` takes home what it can, then destroys
  every machine of the launch. `down --all` also destroys every `nsm-`
  instance of the account, whatever launch rented it.
  `python -m training.cloud instances` lists every instance of the
  account: after a launch it should list none of ours.

A launch's state lives in `training/checkpoints/_cloud/<launch>/launch.json`.
`watch` can stop and start again at any time without losing track. The
machines' ssh host keys are kept next to it, in `known_hosts`.

## When something goes wrong

Nothing can be left running for long, whatever fails:

- **The launcher dies before a machine has its code** (Ctrl+C early, a
  crash, a closed laptop): the machine destroys itself after 30 minutes
  without a `queue.json` (`ORPHAN_MINUTES` in [control.py](control.py)).
- **The launcher dies later:** the agent on the machine finishes the
  runs, waits `linger_minutes` and stops the machine; it stops it after
  `max_hours` in any case. `watch` takes the results home later.
- **A host never starts the machine** ("loading" for minutes, no ssh):
  after `boot_minutes` the machine is destroyed, another host is rented,
  and the failed host is skipped by every launch for a day
  (`training/checkpoints/_cloud/bad_hosts.json`; delete it to forget).
- **The results cannot be taken home**, neither through the machine's own
  port nor through the proxy: each failure is printed with how long
  transfers have failed so far. A copy of `last.pt` that fails is tried again after
  `pull_minutes`. Once the machine has nothing left to train and transfers
  have failed for `linger_minutes`, the launcher stops the machine with the
  results on its disk, so it costs only the storage. It prints the instance and marks the machine
  failed. Take what you need by hand (start it at console.vast.ai and
  ssh to it), then `python -m training.cloud down` destroys it.

Messages you may see:

| message | what it means |
|---|---|
| `this launch's runs would get the ids of other runs` | `up` found another run under an id this launch would use, and names where. Add `tag: <word>` to the run's row; a smoke run's old folder may be deleted instead. |
| `<run>: training/runs/<id> holds another run (...). Its files go to .../collided/ instead` | an id became taken after `up` (by another launch, or a run that started after midnight). The run is kept in the launch's `collided/`, and nothing at home is changed. |
| `no offer within $0.3/h ...: waiting` | nothing matches now. Raise `max_price`, add a GPU to `gpus`, or lower `offer.inet_down`. `python -m training.cloud offers` shows what matches. |
| `not running after 8 min (loading)` | the host was too slow pulling the image; another one is rented. |
| `no ssh: another machine` | the machine runs but takes no ssh connection; `setup` may not have registered the key. |
| `pip install failed: see logs/pip.log` | a package in `pip` does not install on the image. The machine is destroyed and not replaced, since every other one would fail the same way. The log is in `training/checkpoints/_cloud/<launch>/logs/<machine>/`. |
| `vast.ai: ... 429 ... API requests too frequent` | several launches poll at once (vast.ai allows about 10 calls a second). Harmless: the call is retried. One launch with several machines makes fewer calls than several launches. |
| `<run> failed` | the run exited with an error three times. Its log is `logs/<machine>/<run>.log`. |
| `ssh 38.34.175.110:14604 dropped the transfer (...): through ssh9.vast.ai:18930 from now on` | the machine's own port dropped a fetch, and vast.ai's proxy brought the rest. Slower, but nothing is lost. |
| `transfer failed, 12 min of failures so far: ...` | a fetch failed every way. It is tried again; see [above](#when-something-goes-wrong). |
| `results not taken home in 60 min: instance ... is stopped with them on its disk` | the launcher gave up on the machine. It costs only storage until `down` destroys it. |

## The dashboard

http://127.0.0.1:8790 lists the launches. For each machine it shows the
GPU, the price, where it is, how long it has been up and what it has
cost. For each run it shows its state, a progress bar, the epoch, the
loss and a curve of it, tokens a second, the last evaluation (valid bpc,
valid and probe answers) and the time left. The page reads
`launch.json` every five seconds. It never calls vast.ai and listens on
127.0.0.1 only.

## Files

```
training/.env.example       the keys: copy to training/.env
training/cloud.yml          the launch file
training/cloud/
  __main__.py               the commands
  config.py                 the launch file read; offers ranked; runs shared out
  vast.py                   the vast.ai REST calls (standard library only)
  ship.py                   the code package; ssh, and files both ways as tar streams
  control.py                the launcher's loop
  agent.py                  what runs on a machine
  dashboard.py, .html       the local page
  test_cloud.py             python -m unittest training.cloud.test_cloud
```
