"""Queue all 12 trials on one interruptible GPU with the validated local tensors."""
import argparse
import os
from pathlib import Path
import sys
import tarfile
import tempfile

import yaml

from experiments.depth038.cloud import manifest
from training import common
from training.cloud import config, control, ship
from training.cloud.__main__ import main as cloud_main

TARGET = "training/checkpoints/_depth038_screen"
HOME = common.CHECKPOINTS
ARCHIVE = HOME / "d38-prepared.tar.gz"


def package():
    source = HOME / "_depth038_sample"
    ship.EXTRA = ("experiments/depth038/*.py",)
    with tempfile.TemporaryDirectory() as tmp:
        base = ship.package(set(), Path(tmp) / "base.tar.gz", [{"command": "lab"}])
        with tarfile.open(base, "r:gz") as src, tarfile.open(ARCHIVE, "w:gz", compresslevel=2) as dst:
            for info in src:
                dst.addfile(info, src.extractfile(info))
            for name in ("epoch1.pt", "chat.pt", "meta.json"):
                dst.add(source / name, arcname=f"{TARGET}/{name}", recursive=False)
    print("prepared", ARCHIVE.stat().st_size, flush=True)


def ship_ready(langs, out, runs):
    os.link(ARCHIVE, out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pack", "offers", "up"])
    args = parser.parse_args()
    if args.command == "pack":
        package()
        return
    if sys.platform == "win32":
        import truststore
        truststore.inject_into_ssl()
    raw = manifest("screen")
    raw.update(machines=1, interruptible=True, bid=1.09, max_price=.119, budget=.151,
               max_hours=2.1, pull_minutes=15, outbid_minutes=3, boot_minutes=5)
    raw["offer"]["disk"] = 20
    for job in raw["runs"]:
        job["languages"] = []
        job["command"] = job["command"].replace(" || python -u -m experiments.depth038.prepare", "")
    choose = config.choose

    def match(offers, cfg, skip=frozenset()):
        usable = [o for o in offers if (o.get("gpu_max_power") or 0) >= 300
                  and (o.get("cpu_ram") or 0) >= 16000
                  and (o.get("inet_up_cost") or 0) <= .012
                  and (o.get("inet_down_cost") or 0) <= .012]
        return choose(usable, cfg, skip)

    config.choose = match
    control.package = ship_ready
    if args.command == "up" and not ARCHIVE.is_file():
        raise SystemExit("Run pack first")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"budget.yml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        sys.argv = ["training.cloud", args.command, str(path)]
        cloud_main()


if __name__ == "__main__":
    main()
