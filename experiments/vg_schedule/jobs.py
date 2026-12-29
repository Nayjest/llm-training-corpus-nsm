"""Print a launch file for explicit seeds and a spending ceiling. This never rents a GPU."""
import argparse
import yaml


def plan(seeds, budget):
    runs = []
    for seed in seeds:
        for index, size in enumerate("sml", 1):
            for rate in ("stock", "early"):
                out = f"training/checkpoints/vg_schedule/{seed}/{size}/{rate}"
                runs.append(dict(name=f"sched-{size}{seed}-{rate}", weight=index,
                                 command="TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=3 "
                                         "MKL_NUM_THREADS=3 RAYON_NUM_THREADS=4 "
                                         f"python -u -m experiments.vg_schedule.run {size} {seed} {rate} {out}",
                                 results=out, languages=["de", "en", "es", "fr", "pl", "uk"]))
    return dict(runs=runs, machines=len(runs), budget=budget,
                pip=["transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0",
                     "numpy==2.5.0", "PyYAML==6.0.3"],
                gpus={"RTX 3090": 1., "RTX 3090 Ti": 1.05, "RTX 4090": 1.45},
                max_price=.27, price_slack=.03, max_hours=2.1, boot_minutes=8,
                pull_minutes=5, linger_minutes=12, offer=dict(cpu_cores=5, inet_down=500, disk=24))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", required=True, choices=range(3))
    p.add_argument("--budget", type=float, required=True)
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or not 0 < a.budget < float("inf"):
        p.error("use distinct seeds and a positive finite budget")
    print(yaml.safe_dump(plan(a.seeds, a.budget), sort_keys=False, width=180))
