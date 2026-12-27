"""Rebuild the paired 4XS pilot table from the saved counts."""

import json
from pathlib import Path
from statistics import mean


def pilot_table(report):
    langs = report["config"]["data"]["languages"]
    lines = ["| Seed | Scale | Valid exact | Probe exact | Bench |", "|---:|---:|---:|---:|---:|"]
    for run in report["runs"]:
        for model in run["models"].values():
            rates = []
            for split in ("valid", "probe"):
                counts = [model["results"][f"{split}/{lang}"] for lang in langs]
                rates.append(mean(r["right"] / r["answers"] for r in counts))
            bench = model["bench"]
            lines.append(f"| {run['seed']} | {model['logit_scale']:g} | {rates[0]:.2%} | {rates[1]:.2%} "
                         f"| {bench['passed']}/{bench['total']} |")
    return "\n".join(lines)


def smoke_table(report):
    lines = ["| Scale | Valid BPC | Probe BPC | Valid exact | Probe exact |", "|---:|---:|---:|---:|---:|"]
    for model in report["smoke"]["models"]:
        valid, probe = model["valid"], model["probe"]
        lines.append(f"| {model['logit_scale']:g} | {valid['bpc']:.4f} | {probe['bpc']:.4f} "
                     f"| {valid['accuracy']:.2%} | {probe['accuracy']:.2%} |")
    return "\n".join(lines)


if __name__ == "__main__":
    root = Path(__file__).parent
    report = json.loads((root / "results.json").read_text(encoding="utf-8"))
    text = (root / "README.md").read_text(encoding="utf-8")
    for result in (pilot_table(report), smoke_table(report)):
        print(result)
        if result not in text:
            raise SystemExit("Update the tables in experiments/readout/README.md")
