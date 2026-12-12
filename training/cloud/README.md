# training/cloud: runs on rented GPUs at vast.ai

One command rents the cheapest suitable GPUs at [vast.ai](https://vast.ai),
sends them the code and the data, trains the runs that
[`training/cloud.yml`](../cloud.yml) lists, and brings the results home:
`training/runs/<run>/` and `training/checkpoints/<run>/`, the same
places a run trained here uses. It destroys each machine once its
results are home. Interruptible machines that get paused or lost
along the way are handled: their runs go on from the last saved step.

```
python -m training.cloud setup        # once: check the key, the balance and the ssh key
python -m training.cloud offers       # what would be rented now, and at what price
python -m training.cloud up           # launch, and watch it until it ends
```

`up` serves a dashboard at http://127.0.0.1:8765 while it watches.

## Before the first launch

1. **An account with credit.** Top up a few dollars at
   console.vast.ai (Billing). A run of `qwen3-s` takes about an hour on
   a 3090 and costs roughly $0.10–0.20 on an interruptible machine.
2. **The API key.** console.vast.ai, Account, API Keys: create one and
   put it in `training/.env`, next to the Hugging Face token (git ignores the file):
   ```
   VAST_API_KEY=...
   ```
3. **An ssh key.** The launcher talks to the machines over ssh with
   `~/.ssh/id_ed25519` (`ssh_key` in the yml). If you have none, run
   `ssh-keygen -t ed25519`. `python -m training.cloud setup` registers
   its `.pub` at vast.ai. A key is let into machines rented after it is registered.

`ssh` and `tar` must be on the PATH. Windows 10 and later have both, and so do Linux and macOS.
The launcher itself uses only the standard library and PyYAML.

## The launch file

[`training/cloud.yml`](../cloud.yml) says what to train, on what, and
for how much. Copy it to try something else (`python -m training.cloud up my.yml`).

| key | what it does |
|---|---|
| `runs` | a config of `training/configs/` and its `seeds`. `epochs` replaces the config's; `smoke: true` runs the whole pipeline on a sliver of the data. |
| `machines` | how many machines at once. Runs are shared out, the longest first onto the least loaded machine, and a machine trains its runs one after another. |
| `gpus` | the GPUs to rent, with how fast each trains our models compared with a 3090. An offer is ranked by its price divided by this speed. |
| `interruptible` | bid for spare capacity (cheap, may be paused) or rent on demand. |
| `bid` | the bid, as a multiple of the offer's lowest bid. A higher bid is paused less often. |
| `max_price` | dollars an hour per machine, at most. |
| `budget` | dollars for the whole launch. When it is spent, results are taken home and the machines are destroyed. |
| `max_hours` | each machine stops itself after this long, even if the launcher on your computer is gone. |
| `offer` | what a host must have: `reliability`, `inet_down` (Mbit/s), `cpu_cores`, `cuda` (highest CUDA its driver runs), `verified`, and the `disk` to rent in GB. |
| `image`, `pip` | the Docker image (PyTorch is in it) and the packages installed on top. |
| `save_minutes` | `last.pt` is also saved this often during an epoch. |
| `pull_minutes` | how often `last.pt` of a running run is copied home. |
| `outbid_minutes` | how long a paused machine is waited for before its runs move to a new one. |
| `linger_minutes` | how long a machine whose runs ended waits to be emptied before it stops itself. |

### Fast and cheap: the choices made

- **Cheapest per unit of work, not per hour.** A 4090 is about 1.6
  times as fast as a 3090 on these models (`gpus`), so it is rented when
  its price is less than 1.6 times a 3090's. If you measure other speeds, change the numbers.
- **Interruptible by default.** Spare capacity costs about half the
  on-demand price. A paused machine loses at most `save_minutes` of
  work, and its runs move after `outbid_minutes`.
- **A quick start.** The image already holds PyTorch
  (`pytorch/pytorch:…-runtime`, about 3 GB), and a host must have
  `inet_down` ≥ 200 Mbit/s to pull it fast. The other pip packages
  install while the code is being sent, and the code and data travel as
  one 30 MB archive. The CUDA 12.6 build of the image runs on most
  hosts, which widens the choice of offers. A host that is not reachable
  after 15 minutes is dropped, and the launcher rents another.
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
  files of the runs' languages. With them comes `git.json`, so run.json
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
  home. After that, `training.report`, `training.bench` and
  `training.publish` work on it as on a run trained here. The machines'
  logs are kept in `training/checkpoints/_cloud/<launch>/logs/`.
- **Money.** The launcher counts the price of each machine for the time
  it runs. The dashboard also shows the account balance, which shows what
  vast.ai actually charged, storage included. When the count reaches
  `budget`, everything is taken home and every machine is destroyed.

## Watching, stopping, coming back

- `up` watches until the launch ends. Ctrl+C stops only the watching:
  the machines go on. `python -m training.cloud watch` takes it up again,
  for the newest launch, or for one you name.
- With `up --detach`, or after you close the terminal, the machines
  train, wait `linger_minutes`, and stop themselves with the results on
  their disks. The next `watch` starts them again and takes the results
  home. A stopped machine may find its GPU taken: the start then waits until the GPU is free.
- `python -m training.cloud status` prints one look, and
  `python -m training.cloud dashboard` serves only the page.
- `python -m training.cloud down` takes home what it can, then destroys
  every machine of the launch. `python -m training.cloud instances` lists
  every instance of the account, in case something is left.

A launch's state lives in `training/checkpoints/_cloud/<launch>/launch.json`.
`watch` can stop and start again at any time without losing track.

## The dashboard

http://127.0.0.1:8765 lists the launches. For each machine it shows the
GPU, the price, where it is, how long it has been up and what it has
cost. For each run it shows its state, a progress bar, the epoch, the
loss and a curve of it, tokens a second, the last evaluation (valid bpc,
valid and probe answers) and the time left. The page reads
`launch.json` every five seconds. It never calls vast.ai and listens on
127.0.0.1 only.

## Files

```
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
