"""Train on rented GPUs at vast.ai: see training/cloud/README.md.

    python -m training.cloud setup               # check the key, the balance and the ssh key
    python -m training.cloud offers              # what training/cloud.yml would rent now, and at what price
    python -m training.cloud up [file.yml]       # launch, then watch it with the dashboard until it ends
    python -m training.cloud watch [launch]      # watch a launch again (the newest by default)
    python -m training.cloud status [launch]     # one look, printed
    python -m training.cloud down [launch]       # take what can be taken, destroy its machines
    python -m training.cloud down --all          # also destroy every nsm- instance of the account
    python -m training.cloud dashboard           # only the page, http://127.0.0.1:8790
    python -m training.cloud instances           # every instance of the account, ours or not
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from training import common
from training.cloud import config as cloud_config
from training.cloud import control, dashboard
from training.cloud.control import HOME, Launch
from training.cloud.vast import Vast


def vast() -> Vast:
    common.load_env()
    return Vast()


def launch_of(name: str | None) -> Launch:
    folder = HOME / name if name else Launch.latest()
    if not folder or not (folder / "launch.json").exists():
        raise SystemExit("no launch: python -m training.cloud up")
    return Launch(folder, vast())


def setup(cfg: dict) -> None:
    v = vast()
    balance = v.balance()
    print(f"vast.ai key works; balance ${balance:.2f}" if balance is not None else "vast.ai key works")
    pub = Path(os.path.expanduser(cfg["ssh_key"]) + ".pub")
    if not pub.exists():
        raise SystemExit(f"no {pub}: make one with ssh-keygen -t ed25519, or set ssh_key in the yml")
    key = pub.read_text(encoding="utf-8").strip()
    body = key.split()[1] if len(key.split()) > 1 else key
    if any(body in k for k in v.ssh_keys()):
        print(f"{pub.name} is registered at vast.ai")
    else:
        v.add_ssh_key(key)
        print(f"{pub.name} registered at vast.ai: new machines let it in")


def running_budgets() -> float:
    """What the launches still running may yet spend: their budgets less
    their costs so far. They draw on the same balance as a new launch."""
    left = 0.0
    for path in HOME.glob("*/launch.json"):
        s = common.read_json(path)
        if s.get("state") == "running":
            left += max(0.0, s["config"]["budget"] - s.get("cost", 0.0))
    return left


def registered(cfg: dict) -> tuple[bool, str]:
    """Whether a launch may rent by its pre-registration (`prereg:` in the launch file,
    experiments/README.md rule 15): none named, or one whose line 1 is the sha256 of
    the rest; and what to say of it."""
    if not cfg.get("prereg"):
        return True, ""
    path = common.REPO / cfg["prereg"]
    if not path.is_file():
        return False, f"prereg {cfg['prereg']}: no such file"
    from experiments import prereg
    ok, said = prereg.check(path)
    return ok, said if ok else f"{said}: seal it again with its deviations noted, or fix the launch file"


def credit_short(balance: float | None, budget: float, running: float) -> str:
    """Why a launch should not start, or "". When the credit runs out,
    vast.ai stops every machine at once: the runs on them start again
    from nothing once there is credit, and new machines cannot be rented."""
    if balance is None or balance >= budget + running:
        return ""
    others = f" and ${running:.2f} that running launches may still spend" if running else ""
    return (f"the vast.ai balance is ${balance:.2f}, below this launch's budget of ${budget:.2f}{others}: "
            f"add credit, lower `budget` in the yml, or pass --any-balance")


def ids_taken(runs: list[dict]) -> str:
    """Why `up` refuses: the ids its runs would have are other runs'. "" when they are free."""
    found = control.taken(runs)
    if not found:
        return ""
    return "\n".join([
        "this launch's runs would get the ids of other runs, and their files would mix (training/README.md#run-ids):",
        *(f"  {line}" for line in found),
        "An id is <date>_<name>_d<datasets version>_s<seed>: it names the recipe, not the decoder or the code.",
        "Give these runs ids of their own with `tag: <word>` on their rows under `runs`, e.g. `tag: vg` makes "
        "<date>_<name>-vg_d<version>_s<seed>. A smoke run's folder under training/runs/_smoke/ may be deleted instead."])


def offers(cfg: dict) -> None:
    found = vast().offers(cloud_config.filters(cfg), cfg["interruptible"], cfg["offer"]["disk"])
    ranked = cloud_config.choose(found, cfg)
    print(f"{len(found)} offers match training/cloud.yml, {len(ranked)} within ${cfg['max_price']}/h; "
          f"the best per unit of work first:")
    print(f"{'offer':>10} {'gpu':<9} {'$/h':>6} {'$/work':>7} {'reliab':>6} {'cpu':>4} "
          f"{'net Mb/s':>8} {'cuda':>5}  where")
    for price, o in ranked[:15]:
        print(f"{o['id']:>10} {o['gpu_name']:<9} {price:>6.3f} {price / cfg['gpus'][o['gpu_name']]:>7.3f} "
              f"{o.get('reliability2') or 0:>6.3f} {o.get('cpu_cores_effective') or 0:>4.0f} "
              f"{o.get('inet_down') or 0:>8.0f} {o.get('cuda_max_good') or 0:>5}  {o.get('geolocation') or ''}")


def status(launch: Launch) -> None:
    s = launch.state
    print(f"{s['name']}: {s['state']}, about ${s['cost']:.2f} of ${s['config']['budget']}")
    for m in s["machines"]:
        inst = (m["instances"] or [{}])[-1]
        print(f"  {m['name']}: {m['state']}  {inst.get('gpu', '')} ${inst.get('price', 0):.3f}/h  "
              f"instance {m['instance']}  ${m['cost']:.2f}")
        for run in m["queue"]:
            e = m["runs"].get(run["key"], {})
            t = e.get("train") or {}
            ev = e.get("eval") or {}
            where = 'at home' if e.get('pulled') else e.get('state', 'queued')
            if run.get("command"):
                files = f"{e.get('files', 0)} files ({e.get('new', 0)} new)  " if run.get("results") else ""
                print(f"    {run['key']:<24} {where:<10} {files}{e.get('line') or ''}")
                continue
            print(f"    {run['key']:<24} {where:<10} "
                  f"step {t.get('step', 0)}/{e.get('steps', '?')}  loss {t.get('loss', 0):.4f}  "
                  f"valid bpc {ev.get('valid_bpc') or 0:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["setup", "offers", "up", "watch", "status", "down", "dashboard",
                                        "instances"])
    ap.add_argument("target", nargs="?", help="the yml for setup, offers and up; a launch's name otherwise")
    ap.add_argument("--no-dashboard", action="store_true", help="watch without serving the page")
    ap.add_argument("--detach", action="store_true",
                    help="up: return once every machine has its code; they finish and stop themselves")
    ap.add_argument("--all", action="store_true",
                    help="down: also destroy every instance labelled nsm-, of any launch")
    ap.add_argument("--any-balance", action="store_true",
                    help="up: launch even when the balance is below the budgets of this and running launches")
    a = ap.parse_args()
    file_cmds = {"setup", "offers", "up"}
    cfg = cloud_config.load(Path(a.target) if a.target and a.command in file_cmds else cloud_config.DEFAULT) \
        if a.command in file_cmds | {"dashboard"} else None

    if a.command == "setup":
        setup(cfg)
    elif a.command == "offers":
        offers(cfg)
    elif a.command == "instances":
        for i in vast().instances():
            print(f"{i['id']:>10} {i.get('actual_status')!s:<9} {i.get('gpu_name')!s:<9} "
                  f"${i.get('dph_total') or 0:.3f}/h  {i.get('label') or ''}")
    elif a.command == "dashboard":
        dashboard.serve(HOME, cfg["dashboard_port"])
    elif a.command == "status":
        status(launch_of(a.target))
    elif a.command == "down":
        if Launch.latest() or a.target:
            launch_of(a.target).down()
        if a.all:
            v = vast()
            for i in v.instances():
                if (i.get("label") or "").startswith("nsm-"):
                    v.destroy(i["id"])
                    print(f"{i['id']} ({i.get('label')}) destroyed")
    else:
        if a.command == "up":
            source = Path(a.target) if a.target else cloud_config.DEFAULT
            clash = ids_taken(cfg["runs"])
            if clash:
                raise SystemExit(clash)
            ok, said = registered(cfg)
            if not ok:
                raise SystemExit(said)
            if said:
                print(f"pre-registered: {said}")
            v = vast()
            if not a.any_balance:
                short = credit_short(v.balance(), cfg["budget"], running_budgets())
                if short:
                    raise SystemExit(short)
            launch = Launch.create(cfg, source, v)
            print(f"launch {launch.state['name']}: {len(cfg['runs'])} run(s) on "
                  f"{len(launch.state['machines'])} machine(s), at most ${cfg['budget']}")
            if a.detach:                   # a machine without its code would never stop: wait for that
                launch.watch(until=launch.all_shipped)
                print("detached: python -m training.cloud watch takes it up again")
                return
        else:
            launch = launch_of(a.target)
        if not a.no_dashboard:
            try:
                dashboard.serve(HOME, launch.cfg["dashboard_port"], background=True)
            except OSError:
                print("the dashboard port is taken: another watch serves it")
        try:
            launch.watch()
        except KeyboardInterrupt:
            launch.save()
            print("\nstopped watching; the machines go on: python -m training.cloud watch, or down")
            time.sleep(0.2)


if __name__ == "__main__":
    main()
