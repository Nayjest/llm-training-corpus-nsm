"""Reproduce the reason for removing the LR boost before the second half of training."""
from statistics import mean
import json
import subprocess

REF = "951f369ec0c990f29c41a388acbf55d97c54b52e"


def read(size, seed, arm):
    name = f"experiments/confirm_sat/results/{size}{seed}-{arm}/metrics.json"
    return json.loads(subprocess.check_output(["git", "show", f"{REF}:{name}"]))


def history():
    pairs = []
    for size in "sml":
        for seed in range(3):
            a, b = [read(size, seed, arm) for arm in ("base", "rate")]
            for key in ("seed", "size", "data", "tokenizer", "bench_hash", "steps"):
                if a[key] != b[key]:
                    raise ValueError(f"{size}{seed}: mismatch in {key}")
            if ([e["packed"] for e in a["epochs"]] != [e["packed"] for e in b["epochs"]]
                    or a["chat"]["ids"] != b["chat"]["ids"] or a["chat"]["masks"] != b["chat"]["masks"]):
                raise ValueError(f"{size}{seed}: different batches")
            pairs.append((a, b))
    return pairs


def report():
    pairs = history()
    lines = ["| Stage | S delta (pp) | M delta (pp) | L delta (pp) | Mean delta (pp) | Wins / 9 |",
             "|---|---:|---:|---:|---:|---:|"]
    for i in range(11):
        def accuracy(r):
            metrics = r["final"] if i == 10 else r["epochs"][i]
            return metrics["valid/mean"]["accuracy"]
        delta = [100 * (accuracy(b)-accuracy(a)) for a, b in pairs]
        values = [mean(delta[j:j+3]) for j in (0, 3, 6)] + [mean(delta)]
        label = "Chat" if i == 10 else f"Epoch {i+1}"
        lines.append(f"| {label} | " + " | ".join(f"{v:+.2f}" for v in values)
                     + f" | {sum(d > 0 for d in delta)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
