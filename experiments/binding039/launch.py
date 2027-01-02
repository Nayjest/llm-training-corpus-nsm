"""Launch the paired 0.39.0 screen."""
import argparse
import os
from pathlib import Path
import sys
import tarfile
import tempfile

import yaml

from training import common
from training.cloud import config, control, ship
from training.cloud.__main__ import main as cloud_main

TARGET = "training/checkpoints/_refine039_sample"
HOME = common.CHECKPOINTS
ARCHIVE = HOME / "binding039.tar.gz"


def package(speed=False):
    source = HOME / "_refine039_sample"
    ship.EXTRA = ("experiments/binding039/*.py",)
    with tempfile.TemporaryDirectory() as tmp:
        base = ship.package(set(), Path(tmp) / "base.tar.gz", [{"command": "lab"}])
        with tarfile.open(base, "r:gz") as src, tarfile.open(ARCHIVE, "w:gz", compresslevel=2) as dst:
            for info in src:
                dst.addfile(info, src.extractfile(info))
            for name in ("epoch1.pt", "chat.pt", "meta.json"):
                dst.add(source / name, arcname=f"{TARGET}/{name}", recursive=False)
            if speed:
                for size in "sml":
                    for name in ("input.json", "weights.pt", "answers.json.gz"):
                        path = Path("experiments/binding039/control") / size / name
                        dst.add(path, arcname=path.as_posix(), recursive=False)
    print("prepared", ARCHIVE.stat().st_size, flush=True)


def ship_ready(langs, out, runs):
    os.link(ARCHIVE, out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pack", "offers", "up"])
    global ARCHIVE
    parser.add_argument("--speed", action="store_true", help="time the frozen vg9 models on one device")
    args = parser.parse_args()
    if args.speed:
        ARCHIVE = HOME / "binding039-speed.tar.gz"
    if args.command == "pack":
        package(args.speed)
        return
    if sys.platform == "win32":
        import truststore
        truststore.inject_into_ssl()
    ship.EXTRA = ("experiments/binding039/*.py",)
    base = "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 RAYON_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4"
    raw = dict(gpus={"RTX 3090": 1.0}, offer=dict(cpu_cores=6, inet_down=300), price_slack=.04,
               dashboard_port=8941, exclude_countries=["CN", "RU", "BY"],
               pip=["transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0",
                    "numpy==2.5.0", "PyYAML==6.0.3"], linger_minutes=3, runs=[])
    for size in "lms":
        for arm in ("wide", "reread"):
            raw["runs"].append(dict(name=f"b39-{size}-{arm}",
                command=base+f" && python -u -m experiments.binding039.run {arm} {size}",
                results=f"experiments/binding039/results/{size}-{arm}", languages=[]))
    raw.update(machines=6, interruptible=False, max_price=.268,
               budget=.535, max_hours=.55, pull_minutes=8, outbid_minutes=3, boot_minutes=5)
    raw["offer"]["disk"] = 20
    if args.speed:
        raw["runs"] = [dict(name="b39-speed", command=base+" && python -u -m experiments.binding039.speed",
                            results="experiments/binding039/results/speed", languages=[])]
        raw.update(machines=1, max_price=.245, budget=.085, max_hours=.35, dashboard_port=8942)
        raw["offer"]["inet_down"] = 700
    choose = config.choose

    def match(offers, cfg, skip=frozenset()):
        usable = [o for o in offers if o.get("machine_id") not in (59000, 161513)
                  and (o.get("reliability2") or 0) >= .98
                  and (o.get("gpu_max_power") or 0) >= 300
                  and (o.get("cpu_ram") or 0) >= 15000
                  and (o.get("inet_up_cost") or 0) <= .014
                  and (o.get("inet_down_cost") or 0) <= .014]
        familiar = {34528, 18741, 52126, 13935}
        return sorted(choose(usable, cfg, skip), key=lambda x: x[1].get("machine_id") not in familiar)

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
