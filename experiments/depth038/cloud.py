"""Prepare a lab manifest or run it with the repository's existing cloud controller."""
import argparse
from pathlib import Path
import sys
import tempfile

import yaml

from training import common
from training.cloud import config, control, ship
from training.cloud.__main__ import main as cloud_main

LAB = Path(__file__).parent


def manifest(mode):
    source = LAB / ("steps.yml" if mode == "steps" else "full.yml")
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if mode == "screen":
        raw.update(machines=4, budget=1.20, dashboard_port=8983, max_hours=1.8)
        for job in raw["runs"]:
            job["name"] = job["name"].replace("d38-", "s38-")
            job["results"] = job["results"].replace("/results/", "/screen/")
            job["command"] = ("export NSM_SCREEN=1 && " + job["command"]).replace(
                "_depth038/meta.json", "_depth038_screen/meta.json")
    return raw


def package(langs, out, runs):
    needs_data = any(r.get("name") != "d38-steps" and r["key"] != "d38-steps" for r in runs)
    recipes = [{"config": "training/configs/s-c-e10.toml"}] if needs_data else []
    return ship.package(langs, out, [*runs, *recipes])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "pack", "offers", "up"])
    parser.add_argument("mode", choices=["screen", "full", "steps"])
    args = parser.parse_args()
    if common.stats()["version"] != "0.38.0":
        raise SystemExit("Use the checkout containing release 0.38.0")
    ship.EXTRA = ("experiments/depth038/*.py",)
    control.package = package
    raw = manifest(args.mode)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "study.yml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        cfg = config.load(path)
        jobs = cfg["runs"]
        assert len(jobs) == len({r["key"] for r in jobs}) == (1 if args.mode == "steps" else 12)
        print(args.mode, len(jobs), "runs", cfg["machines"], "machines", cfg["budget"], "USD cap", flush=True)
        if args.command == "plan":
            for queue in config.share(jobs, cfg["machines"]):
                print(" ".join(r["key"] for r in queue))
            return
        if args.command == "pack":
            archive = package(control.languages(jobs), Path(tmp)/"code.tar.gz", jobs)
            print("Local package check", archive.stat().st_size, "bytes")
            return
        if sys.platform == "win32":
            import truststore
            truststore.inject_into_ssl()
        choose = config.choose

        def match(offers, cfg, skip=frozenset()):
            usable = [o for o in offers if (o.get("gpu_max_power") or 0) >= 285
                      and (o.get("cpu_ram") or 0) >= 16000]
            return choose(usable, cfg, skip)

        config.choose = match
        sys.argv = ["training.cloud", args.command, str(path)]
        cloud_main()


if __name__ == "__main__":
    main()
