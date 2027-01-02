"""Run paired quality jobs or a separate A/B timing job on one GPU."""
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

TARGET = "training/checkpoints/_refine039_screen"
HOME = common.CHECKPOINTS
ARCHIVE = HOME / "r39-prepared.tar.gz"


def package():
    source = HOME / "_refine039_sample"
    ship.EXTRA = ("experiments/refine039/*.py",)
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
    parser.add_argument("mode", choices=["speed", "quality"])
    parser.add_argument("command", choices=["pack", "offers", "up"])
    args = parser.parse_args()
    if args.command == "pack":
        package()
        return
    if sys.platform == "win32":
        import truststore
        truststore.inject_into_ssl()
    ship.EXTRA = ("experiments/refine039/*.py",)
    speed = args.mode == "speed"
    base = "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 RAYON_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4"
    raw = dict(gpus={"RTX 3090": 1.0}, offer=dict(cpu_cores=5, inet_down=150), price_slack=.03,
               dashboard_port=8926 if speed else 8927, exclude_countries=["CN", "RU", "BY"],
               pip=["transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0",
                    "numpy==2.5.0", "PyYAML==6.0.3"], linger_minutes=3, runs=[])
    if speed:
        raw["runs"].append(dict(name="r39-speed", command=base+" && python -u -m experiments.refine039.steps",
                                results="experiments/refine039/speed"))
    else:
        for size in "lms":
            for arm in ("vg7","combined"):
                raw["runs"].append(dict(name=f"r39-{size}-{arm}", weight=dict(l=3.0,m=2.0,s=1.0)[size],
                    command=base+f" NSM_SCREEN=1 && python -u -m experiments.refine039.run {arm} {size}",
                    results=f"experiments/refine039/screen/{size}-{arm}"))
    raw.update(machines=1 if speed else 3, interruptible=speed, bid=1.11, max_price=.163 if speed else .235,
               budget=.083 if speed else .38, max_hours=.50 if speed else .89,
               pull_minutes=4 if speed else 8, outbid_minutes=3, boot_minutes=5)
    raw["offer"]["disk"] = 20
    for job in raw["runs"]:
        job["languages"] = []
    choose = config.choose

    def match(offers, cfg, skip=frozenset()):
        usable = [o for o in offers if (o.get("gpu_max_power") or 0) >= 300
                  and (o.get("cpu_ram") or 0) >= 15000
                  and (o.get("inet_up_cost") or 0) <= .014
                  and (o.get("inet_down_cost") or 0) <= .014]
        return choose(usable, cfg, skip)

    config.choose = match
    if not speed:
        # Keep each matched pair on one physical GPU.
        def pairs(runs, machines):
            assert len(runs) == 2 * machines
            groups = [[r for r in runs if r["key"].startswith("r39-"+s+"-")] for s in "lms"]
            assert all(len(group) == 2 for group in groups)
            return groups
        config.share = pairs
        control.package = ship_ready
    if args.command == "up" and not speed and not ARCHIVE.is_file():
        raise SystemExit("Run pack first")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"budget.yml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        sys.argv = ["training.cloud", args.command, str(path)]
        cloud_main()


if __name__ == "__main__":
    main()
