"""The scaling law of this corpus: answers right against model size and tokens read.

    python -m training.law                      # fit on every finished run; the blind check
    python -m training.law --metric probe       # the same for the probe split
    python -m training.law --show 0.35.0        # each cell of a release's recipes

Every finished run of training/runs/ is one point: its model's parameters without the
embedding (N), the tokens its main phase read (D), and the exact answers of its last
evaluation before the chat phase (valid or probe). A run that read less than one pass
of its release (a chat phase begun from another run's weights) is left out. A recipe is everything in a run's
config but its model, its epochs and its name, on one release and decoder: its seeds
and sizes and budgets share it. One law holds for all recipes,

    t(answers) = level[recipe] + a * ln(N / 1e7) + b * ln(D / 3e8),

where t is ln(1 - answers) (`power`: the error is a power law in N and D), the logit,
or the answers themselves (`linear`). Each recipe has its own level; a and b, the
exponents, are shared. They are fitted by weighted least squares on the recipes with
more than one size or budget (the seeds of a cell averaged, weighted by their count).

The chat bench (`--metric bench`) is fitted the same way on the runs that asked it, after
the chat phase. Its versions differ in their checks, so a version is part of the recipe.

The blind check is what makes the law worth using: for each such recipe, the law is
fitted without it, its level is taken from one cheap run (the smallest N * D with N of
4M or more, the S size and up), and its other cells are predicted. The mean miss, in
points of answers, says how far a plan made from one run can be trusted. The form with
the smallest miss is used (`best`). docs/proposals/scaling.md describes the method.

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from training.common import RUNS

N0, D0 = 1e7, 3e8          # where the features are zero: about M and ten epochs of a release
CALIBRATE_FROM = 4e6       # the least N a level is taken from: smaller models fall off the law
SPLITS = ("valid", "probe", "train")
METRICS = (*SPLITS, "bench")


def _logit(a: float) -> float:
    return math.log(a / (1 - a))


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))


FORMS = {
    "power": (lambda a: math.log(1 - a), lambda z: 1 - math.exp(z)),
    "logit": (_logit, _sigmoid),
    "linear": (lambda a: a, lambda z: z),
}


def recipe_key(info: dict) -> str:
    """What a run shares with the other sizes and budgets of its recipe."""
    cfg = json.loads(json.dumps(info["config"]))
    model = cfg.pop("model", {})
    for k in ("name", "tag"):
        cfg.pop(k, None)
    train = cfg.get("train", {})
    for k in ("epochs", "log_every", "eval_every", "eval_steps", "micro_batch"):   # micro_batch: memory, not the recipe
        train.pop(k, None)
    keyed = [cfg, info["dataset"]["version"], model.get("arch", "qwen3"), model.get("arch_version")]
    return hashlib.sha1(json.dumps(keyed, sort_keys=True).encode()).hexdigest()[:10]


def _last_eval(folder: Path) -> dict | None:
    """The last evaluation of the main phase (the chat phase logs none of these)."""
    path = folder / "metrics.jsonl"
    if not path.exists():
        return None
    last = None
    with path.open(encoding="utf-8") as lines:          # a run with skills logs hundreds of MB
        for line in lines:
            if line.startswith('{"kind": "eval"') and '"valid/mean"' in line:
                last = line
    return json.loads(last) if last else None


def points(root: Path = RUNS) -> list[dict]:
    """One point per finished run: its recipe, N, D and answers of each split."""
    out = []
    for path in sorted(root.glob("*/run.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        if info.get("status") != "done" or info.get("smoke"):
            continue
        row = _last_eval(path.parent)
        unique = info["dataset"].get("train_tokens")
        if row is None or not row.get("tokens") or not unique or row["tokens"] < unique:
            continue                    # a chat phase begun from another run's weights reads less than a release
        p = info["parameters"]
        n = p.get("non_embedding") or p["total"] - p.get("embedding", 0)
        model = info["config"].get("model", {})
        point = {"id": info["id"], "recipe": recipe_key(info), "release": info["dataset"]["version"],
                 "arch": model.get("arch", "qwen3"), "N": n, "D": row["tokens"], "U": unique,
                 "epochs": info["config"]["train"].get("epochs"),
                 "tokens_per_second": info.get("tokens_per_second"),
                 "gpu": (info.get("environment") or {}).get("gpu")}
        for split in SPLITS:
            m = row.get(f"{split}/mean") or {}
            point[split] = m.get("accuracy")
        point["bench"], point["bench_version"] = _bench(path.parent, info)
        out.append(point)
    return out


def _bench(folder: Path, info: dict) -> tuple[float | None, str | None]:
    """The chat bench's share passed after the chat phase, and its version: from run.json
    when the run asked it on the machine, else from the eval file a later `training.bench
    <run> --chat` wrote. Versions differ in their checks, so each is a recipe of its own."""
    found = info.get("result", {}).get("bench_chat")
    if found and found.get("total"):
        return found["passed"] / found["total"], found.get("version") or str(found["total"])
    path = folder / "eval" / f"d{info['dataset']['version']}" / "bench_chat.jsonl"
    if not path.exists():
        return None, None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return None, None
    return sum(bool(r.get("passed")) for r in rows) / len(rows), rows[0].get("bench_version") or str(len(rows))


def cells(pts: list[dict], metric: str = "valid") -> list[dict]:
    """The seeds of one recipe, size and budget averaged into a cell."""
    grouped = defaultdict(list)
    for p in pts:
        if p.get(metric) is not None and 0 < p[metric] < 1:
            recipe = f"{p['recipe']}/bench {p['bench_version']}" if metric == "bench" else p["recipe"]
            grouped[(recipe, p["N"], round(p["D"], -7))].append(p)    # seeds differ by a few batches
    return [{"recipe": r, "N": n, "D": statistics.mean(q["D"] for q in qs), "y": statistics.mean(q[metric] for q in qs),
             "n": len(qs), "release": qs[0]["release"], "id": qs[0]["id"]}
            for (r, n, _), qs in sorted(grouped.items())]


def features(n: float, d: float) -> tuple[float, float]:
    return math.log(n / N0), math.log(d / D0)


def _solve(rows: list[list[float]], ys: list[float], ws: list[float]) -> list[float]:
    """Weighted least squares by the normal equations (a few dozen unknowns)."""
    k = len(rows[0])
    a = [[0.0] * (k + 1) for _ in range(k)]
    for x, y, w in zip(rows, ys, ws):
        nz = [i for i, v in enumerate(x) if v]
        for i in nz:
            a[i][k] += w * x[i] * y
            for j in nz:
                a[i][j] += w * x[i] * x[j]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(a[r][i]))
        a[i], a[p] = a[p], a[i]
        if abs(a[i][i]) < 1e-12:
            raise ValueError("the points do not determine the law")
        for r in range(k):
            if r != i and a[r][i]:
                f = a[r][i] / a[i][i]
                for c in range(i, k + 1):
                    a[r][c] -= f * a[i][c]
    return [a[i][k] / a[i][i] for i in range(k)]


def fit(cs: list[dict], form: str = "power") -> dict:
    """The shared exponents from the recipes with more than one cell, and every recipe's level."""
    t, _ = FORMS[form]
    by = defaultdict(list)
    for c in cs:
        by[c["recipe"]].append(c)
    multi = sorted(r for r, group in by.items() if len(group) > 1)
    if not multi:
        raise ValueError("no recipe has two sizes or budgets")
    rows, ys, ws = [], [], []
    for i, r in enumerate(multi):
        for c in by[r]:
            rows.append([1.0 if j == i else 0.0 for j in range(len(multi))] + list(features(c["N"], c["D"])))
            ys.append(t(c["y"]))
            ws.append(c["n"])
    coef = _solve(rows, ys, ws)
    a, b = coef[-2:]
    levels = {r: statistics.fmean(t(c["y"]) - a * features(c["N"], c["D"])[0] - b * features(c["N"], c["D"])[1]
                                  for c in group) for r, group in by.items()}
    resid = [y - sum(x * c for x, c in zip(row, coef)) for row, y in zip(rows, ys)]
    return {"form": form, "a": a, "b": b, "levels": levels, "recipes": len(multi), "cells": len(rows),
            "rmse": math.sqrt(sum(w * e * e for w, e in zip(ws, resid)) / sum(ws))}


def predict(law: dict, level: float, n: float, d: float) -> float:
    x, y = features(n, d)
    return FORMS[law["form"]][1](level + law["a"] * x + law["b"] * y)


def level_of(law: dict, c: dict) -> float:
    x, y = features(c["N"], c["D"])
    return FORMS[law["form"]][0](c["y"]) - law["a"] * x - law["b"] * y


def reference(group: list[dict]) -> dict:
    """The cell a recipe's level is taken from in the blind check: the cheapest of S and up."""
    big = [c for c in group if c["N"] >= CALIBRATE_FROM] or group
    return min(big, key=lambda c: c["N"] * c["D"])


def blind(cs: list[dict], form: str = "power") -> dict:
    """Each recipe with several cells predicted from a law fitted without it and one of its cells."""
    by = defaultdict(list)
    for c in cs:
        by[c["recipe"]].append(c)
    rows = []
    for r, group in sorted(by.items()):
        if len(group) < 2:
            continue
        others = [c for c in cs if c["recipe"] != r]
        try:
            law = fit(others, form)
        except ValueError:
            continue
        ref = reference(group)
        level = level_of(law, ref)
        for c in group:
            if c is not ref:
                rows.append({**c, "predicted": predict(law, level, c["N"], c["D"]), "from": ref})
    if not rows:
        raise ValueError("nothing to predict blind")
    def mean_miss(chosen: list[dict]) -> float | None:
        if not chosen:
            return None
        return 100 * sum(abs(r["predicted"] - r["y"]) * r["n"] for r in chosen) / sum(r["n"] for r in chosen)
    stay = sum(abs(r["from"]["y"] - r["y"]) * r["n"] for r in rows) / sum(r["n"] for r in rows)
    sizes = [r for r in rows if abs(r["D"] / r["from"]["D"] - 1) < 0.05]     # another size, the same budget
    return {"form": form, "miss": mean_miss(rows), "no_change": 100 * stay, "rows": rows,
            "miss_sizes": mean_miss(sizes), "sizes": len(sizes)}


def best(cs: list[dict]) -> tuple[dict, dict]:
    """The law of the form with the smallest blind miss, and the blind check of each form."""
    checks = {form: blind(cs, form) for form in FORMS}
    form = min(checks, key=lambda f: checks[f]["miss"])
    return fit(cs, form), checks


def doubling(law: dict, n: float, d: float, level: float) -> tuple[float, float]:
    """What a doubling of N and of D adds at (n, d), in points."""
    here = predict(law, level, n, d)
    return 100 * (predict(law, level, 2 * n, d) - here), 100 * (predict(law, level, n, 2 * d) - here)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metric", default="valid", choices=METRICS)
    ap.add_argument("--show", metavar="RELEASE", help="each cell of the recipes of a release with several cells")
    a = ap.parse_args()
    pts = points()
    cs = cells(pts, a.metric)
    law, checks = best(cs)
    ns, ds = [c["N"] for c in cs], [c["D"] for c in cs]
    print(f"{len(pts)} finished runs, {len(cs)} cells, {len({c['recipe'] for c in cs})} recipes; "
          f"{law['recipes']} recipes with several cells fit the exponents")
    print(f"evidence: N {min(ns) / 1e6:.1f}M to {max(ns) / 1e6:.1f}M without the embedding, "
          f"D {min(ds) / 1e6:.0f}M to {max(ds) / 1e6:.0f}M tokens, "
          f"{min(d / n for n, d in zip(ns, ds)):.0f} to {max(d / n for n, d in zip(ns, ds)):.0f} tokens a parameter")
    print(f"\nblind check on {a.metric}: one cell of a recipe and the law fitted without it predict the rest")
    for form, check in checks.items():
        mark = "  <- used" if form == law["form"] else ""
        sizes = f"; {check['miss_sizes']:.2f} on the {check['sizes']} that differ in size alone" \
            if check["miss_sizes"] is not None else ""
        print(f"  {form:7s} mean miss {check['miss']:.2f} points over {len(check['rows'])} cells{sizes} "
              f"(staying at the calibration cell misses {check['no_change']:.2f}){mark}")
    print(f"\n{law['form']}: t(answers) = level + {law['a']:.4f} * ln(N/1e7) + {law['b']:.4f} * ln(D/3e8)")
    if law["form"] == "power":
        print(f"  a doubling of N multiplies the error by {2 ** law['a']:.3f}, of D by {2 ** law['b']:.3f}")
    ref = max((c for c in cs if c["release"] == max(x["release"] for x in cs)), key=lambda c: c["N"], default=None)
    if ref:
        level = level_of(law, ref)
        dn, dd = doubling(law, ref["N"], ref["D"], level)
        print(f"  at {ref['id']}: a doubling of N adds {dn:+.2f} points, of D {dd:+.2f}")
    if a.show:
        check = checks[law["form"]]
        rows = [r for r in check["rows"] if r["release"] == a.show]
        print(f"\n{a.show}, blind ({law['form']}): actual, predicted, from")
        for r in sorted(rows, key=lambda r: (r["N"], r["D"])):
            print(f"  {r['id'][:72]:72s} N {r['N'] / 1e6:5.1f}M D {r['D'] / 1e6:6.0f}M  "
                  f"{100 * r['y']:6.2f}  {100 * r['predicted']:6.2f} ({100 * (r['predicted'] - r['y']):+.2f})  "
                  f"from {100 * r['from']['y']:.2f}")


if __name__ == "__main__":
    main()
