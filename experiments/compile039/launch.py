"""Run one isolated pair per size. Run prepare first."""
import argparse
from pathlib import Path
import sys
import tarfile
import tempfile

import yaml

from training import common
from training.cloud import config, control, ship
from training.cloud.__main__ import main as cloud_main


def package(langs, out, runs):
    ship.EXTRA = ("experiments/compile039/*.py",)
    with tempfile.TemporaryDirectory() as tmp:
        base = ship.package(set(), Path(tmp) / "base.tar.gz", [{"command": "lab"}])
        with tarfile.open(base, "r:gz") as src, tarfile.open(out, "w:gz", compresslevel=2) as dst:
            for info in src:
                dst.addfile(info, src.extractfile(info))
            dst.add(common.CHECKPOINTS / "compile039.pt", arcname="training/checkpoints/compile039.pt")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pack", "offers", "up"])
    parser.add_argument("--tails", action="store_true")
    args = parser.parse_args()
    if args.command == "pack":
        out = package([], common.CHECKPOINTS/"cc39.tar.gz", [])
        print(out.stat().st_size)
        return
    if sys.platform == "win32":
        import truststore
        truststore.inject_into_ssl()
    base = "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 RAYON_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4"
    raw = dict(gpus={"RTX 3090": 1.0}, offer=dict(cpu_cores=5, inet_down=150, disk=20),
               price_slack=.03, dashboard_port=8928, exclude_countries=["CN", "RU", "BY"],
               pip=["transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0",
                    "numpy==2.5.0", "PyYAML==6.0.3"], linger_minutes=3, runs=[],
               machines=3, interruptible=False, max_price=.235, budget=.25, max_hours=.355,
               pull_minutes=3, outbid_minutes=3, boot_minutes=5)
    for size in "lms":
        raw["runs"].append(dict(name=f"cc39-{size}", languages=[],
            command=base+f" && python -u -m experiments.compile039.runner {size}",
            results=f"experiments/compile039/results/{size}"))
    if args.tails:
        raw.update(machines=1, max_price=.22, max_hours=.265, budget=.064, dashboard_port=8929,
                   runs=[dict(name="cc39-tails", languages=[],
                              command=base+" && python -u -m experiments.compile039.tails",
                              results="experiments/compile039/tails")])
    choose = config.choose

    def match(offers, cfg, skip=frozenset()):
        usable = [o for o in offers if (o.get("gpu_max_power") or 0) >= 300
                  and (o.get("cpu_ram") or 0) >= 15000
                  and (o.get("inet_up_cost") or 0) <= .014
                  and (o.get("inet_down_cost") or 0) <= .014]
        return choose(usable, cfg, skip)

    config.choose = match
    control.package = package
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"budget.yml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        sys.argv = ["training.cloud", args.command, str(path)]
        cloud_main()


if __name__ == "__main__":
    main()
