"""Audit the S/M/L step measurements and render a compact report without PyTorch."""
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
SIZES = "sml"
ARMS = ("stock", "fused")
PHASES = ("text", "chat")


def load():
    data = {s: json.loads((ROOT / "results" / (s+".json")).read_text(encoding="utf-8")) for s in SIZES}
    for key in ["git", "input_sha256", "dataset", "counts", "chat_steps", "contrast_records",
                "environment", "triton", "tokenizer", "seed", "warmup", "steps", "rounds"]:
        assert all(m[key] == data["s"][key] for m in data.values()), key
    assert data["s"]["dataset"] == "0.35.0" and len(data["s"]["counts"]) == 10
    for s, m in data.items():
        assert len(m["widths"]) == 2 and all(max(v.values()) < .005 for v in m["widths"].values())
        for ph in PHASES:
            test = m[ph]
            check = test["check"]
            assert 0 <= check["grad_relative_l2"] < .03
            assert abs(check["loss_stock"]-check["loss_fused"]) < .01
            rows = test["rounds"]
            assert len(rows) == m["rounds"] == 10 and m["steps"] == 20
            for i, row in enumerate(rows):
                assert tuple(row) == (ARMS if i%2 else ARMS[::-1])
                assert 0 < row["stock"]["targets"] == row["fused"]["targets"]
                assert all(row[k]["seconds"] > 0 and math.isfinite(row[k]["loss"]) for k in ARMS)
            assert [r["stock"]["targets"] for r in rows] == [
                r["stock"]["targets"] for r in data["s"][ph]["rounds"]]
            ratios = [r["fused"]["seconds"]/r["stock"]["seconds"] for r in rows]
            assert math.isclose(test["summary"]["paired_time_pct"], 100*(median(ratios)-1))
    return data


def format_report(data):
    base = data["s"]
    out = ["# Paired GEGLU training steps on dataset "+base["dataset"], "",
        f'One {base["environment"]["gpu"]}, PyTorch {base["environment"]["torch"]}, ' +
        f'Triton {base["triton"]}. Seed {base["seed"]}.',
        f'The recipe packs {sum(base["counts"]):,} text steps and {base["chat_steps"]:,} chat steps.',
        f'Each timed cell uses {base["steps"]*base["rounds"]} steps after {base["warmup"]} updates for warm-up.',
        "A negative time change is faster. A positive throughput change is faster.", "",
        "| Size | Phase | Standard ms/step | Fused ms/step | Paired time change | Targets/s change | Fused wins / 10 | Fused first | Fused second |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, m in data.items():
        for ph in PHASES:
            q = m[ph]["summary"]
            out.append(f'| {s.upper()} | {ph} | {q["stock"]["median_ms"]:.2f} | {q["fused"]["median_ms"]:.2f} | '
                       f'{q["paired_time_pct"]:+.2f}% | {q["paired_throughput_pct"]:+.2f}% | {q["faster"]} | '
                       f'{q["first_pct"]:+.2f}% | {q["second_pct"]:+.2f}% |')
    out += ["", "Times are separate medians. Paired changes use the median within-round time ratio.",
            "The last two columns split the paired time change by execution order.", "",
            "## Estimated change in time for optimizer steps", "",
            "These projections weight the two phases by their planned step counts. They exclude",
            "compilation, packing, evaluation and checkpoint I/O. They are not full-run timings.", "",
            "| Size | Weighted change | Projected seconds saved |",
            "|---|---:|---:|"]
    for s, m in data.items():
        times = [m[p]["summary"]["stock"]["median_ms"]*n/1000 for p, n in zip(
                    PHASES, (sum(m["counts"]), m["chat_steps"]), strict=True)]
        diff = sum(t*m[p]["summary"]["paired_time_pct"]/100 for t, p in zip(times, PHASES, strict=True))
        out.append(f'| {s.upper()} | {100*diff/sum(times):+.2f}% | {-diff:+.1f} |')
    out += ["", "## First update from identical weights", "",
            "| Size | Phase | Initial loss, standard | Initial loss, fused | Relative gradient L2 error |",
            "|---|---|---:|---:|---:|"]
    for s, m in data.items():
        for ph in PHASES:
            q = m[ph]["check"]
            out.append(f'| {s.upper()} | {ph} | {q["loss_stock"]:.7f} | {q["loss_fused"]:.7f} | '
                       f'{100*q["grad_relative_l2"]:.5f}% |')
    out += ["", f'Packed input file SHA-256 `{base["input_sha256"]}`.',
            f'Source revision `{base["git"]}`.', "",
            "See [method](README.md) and the raw data for [S](results/s.json), [M](results/m.json) and [L](results/l.json)."]
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    text = format_report(load())
    (ROOT / "RESULTS.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
