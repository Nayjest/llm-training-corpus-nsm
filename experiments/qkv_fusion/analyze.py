"""Audit the recorded timing windows and regenerate the performance tables."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent
SOURCE = "52c58e4025f77f3ec2e911a3ba3bee58b18cef4d"
INPUT = "b157de7110181168ad6cee1dfbe5facaeefb443c6dab00effef63e76bc134269"
ARMS = ("base", "shifts", "triton", "causal")
SIZES = "sml"


def verify(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, size):
    r = json.loads(path.read_bytes())
    verify(r["complete"] and r["size"] == size and not r["cpu"], "incomplete measurement")
    verify(r["input_sha"] == INPUT and r["source"] == SOURCE, "unexpected inputs")
    verify(r["environment"]["gpu"] and r["triton"], "GPU required")
    verify(len(r["order"]) == 8 and all(sorted(p) == sorted(ARMS) for p in r["order"]), "arms")
    for col in zip(*r["order"]):
        verify(Counter(col) == Counter({a: 2 for a in ARMS}), "unbalanced order")
    verify(r["arms"]["triton"]["compiled_filter_calls"] == (10 if size == "l" else 8), "missing filter")
    verify(len(r["checks"]) == 8 and
           {(c["length"], c["dtype"]) for c in r["checks"]} ==
           {(n, d) for n in (1, 3, 33, 512) for d in ("torch.float32", "torch.bfloat16")}, "missing test")
    for x in r["checks"]:
        tol = .005 if x["dtype"] == "torch.bfloat16" else 1e-5
        verify(len(x["relative_l2"]) == 3 and all(0 <= v < tol for v in x["relative_l2"]), "filter")
    arms = r["arms"]
    verify(arms["triton"]["parameters"] == arms["shifts"]["parameters"] ==
           arms["base"]["parameters"] == arms["causal"]["parameters"], "different parameter counts")
    errors = arms["triton"]["projection_errors"]
    verify(len(errors) == 4 and all(0 <= v < .02 for v in errors), "projection")
    for name in ARMS:
        a = arms[name]
        verify(a["compiled"] and len(a["windows"]) == 9, "decoder mode or window count")
        for i, win in enumerate(a["windows"]):
            first, count = (100+48*(i-1), 48) if i else (0, 100)
            verify(win["first"] == first and win["steps"] == count, "step sequence")
            verify(win["targets"] > 0 and math.isfinite(win["loss"]) and
                   0 < win["seconds"] < math.inf and win["extra_memory"] > 0, "bad measurement")
    return r


def ratio(a, b):
    return 100 * (a/b - 1)


def produce(root):
    rows = {s: read(root/s/"metrics.json", s) for s in SIZES}
    counts = {tuple(w["targets"] for w in a["windows"]) for r in rows.values() for a in r["arms"].values()}
    verify(len(counts) == 1, "different text targets")
    count = counts.pop()
    throughput, pair, peak = [], [], []
    table = ["| Size | Scalar targets/s | Shifts targets/s | Triton targets/s | Triton vs shifts | Triton vs scalar | Native causal targets/s | Native causal vs scalar |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, r in rows.items():
        w = {k: v["windows"][1:] for k, v in r["arms"].items()}
        times = {k: sum(x["seconds"] for x in a) for k, a in w.items()}
        rates = [sum(count[1:])/times[k] for k in ARMS]
        g, b = ratio(rates[2], rates[1]), ratio(rates[2], rates[0])
        c = ratio(rates[3], rates[0])
        throughput.append((g, b, c))
        table.append(f"| {s.upper()} | " + " | ".join(f"{n:,.0f}" for n in rates[:3]) +
                     f" | {g:+.1f}% | {b:+.1f}% | {rates[3]:,.0f} | {c:+.1f}% |")
        for arm, name in (("triton", "shifts"), ("triton", "base"), ("causal", "base")):
            changes = [ratio(a["seconds"], b["seconds"])
                       for a, b in zip(w[name], w[arm], strict=True)]
            pair.append(f"| {s.upper()} | {arm} vs {name} | {sum(x>0 for x in changes)} | {min(changes):+.1f}% | "
                        f"{median(changes):+.1f}% | {max(changes):+.1f}% |")
        peak.append(f"| {s.upper()} | " + " | ".join(
            f"{max(x['extra_memory'] for x in w[name])/2**30:.3f}" for name in ARMS) + " |")
    gains = [mean(q) for q in zip(*throughput)]
    table.append(f"| Mean change | | | | {gains[0]:+.1f}% | {gains[1]:+.1f}% | | {gains[2]:+.1f}% |")
    cost = json.loads((root/"cost.json").read_bytes())
    verify(abs(sum(x["charged_usd"] for x in cost["rentals"])-cost["charged_usd"]) < .0001, "billing")
    verify(sorted(x["tasks"] for x in cost["rentals"] if x["completed"] and x["confirmed"]) == [["l"], ["m"], ["s"]], "coverage")
    maxima = {dt: max(max(c["relative_l2"]) for r in rows.values() for c in r["checks"] if c["dtype"] == dt)
              for dt in ("torch.float32", "torch.bfloat16")}
    layer = max(max(r["arms"]["triton"]["projection_errors"]) for r in rows.values())
    lines = ["# Short QKV filter timing on 0.28.0", "",
             "One GPU per size. Each GPU ran the same 484 batches on four compiled decoders.",
             "The first 100 steps per decoder include compilation and warm-up. The eight measured",
             "48-step windows place each arm twice in each slot and include the text loss,",
             "backward pass, gradient clipping and fused AdamW. The weights and optimizer",
             "state carry forward independently for each model.", "",
             f"Each decoder processed {sum(count[1:]):,} non-padding targets after warm-up.",
             "Rates divide those targets by total measured seconds. Mean changes weight sizes equally.", "",
             *table, "", "## Paired windows", "",
             "| Size | Comparison | Wins / 8 | Minimum change | Median change | Maximum change |",
             "|---|---|---:|---:|---:|---:|", *pair, "",
             "## Incremental GPU allocation", "",
             "Peak extra GiB over the allocation at the start of each warm window,",
             "taking the maximum across the eight windows. This excludes resident states.", "",
             "| Size | Scalar | Shifts | Triton | Native causal |", "|---|---:|---:|---:|---:|", *peak, "",
             "## Numerical checks", "",
             "Maximum relative L2 errors for filter output and packed input and bias gradients",
             f"against FP32 PyTorch were {maxima['torch.float32']:.3g} in FP32 and "
             f"{maxima['torch.bfloat16']:.3g} in BF16.",
             f"The maximum first-layer output or gradient error versus BF16 shifts was {layer:.3g}.",
             "These are numerical checks. The use of FP32 accumulation can change the training trajectory.",
             "No new chat, inference or accuracy scores were measured.", "",
             f"Total Vast.ai charges including the discarded timing launch were USD {cost['charged_usd']:.3f}.",
             f"Source {SOURCE}.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = produce(ROOT / "results")
    dst = ROOT / "RESULTS.md"
    if args.check:
        verify(dst.read_text(encoding="utf-8") == text, "outdated tables")
    else:
        dst.write_text(text, encoding="utf-8", newline="\n")
    print(text)
