"""Audit matched data and aggregate step timings, validation curves and saved replies."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import cache
import hashlib
import math
from statistics import mean

from experiments.fast_study.run import BPE, CANDIDATES, CONTROLS, MIX_SCREEN, ROOT, SIZES, recipe
from training import bench, bench_v1, common, data

RESULTS = ROOT / "results"
LARGE = SIZES[-3:]
PROBES = {"para_seen", "para_new", "grounding"}
REASONING = {"why", "plan", "predict", "relation", "measure", "space", "time"}
PARAMETERS = dict(zip(SIZES, (738112, 1266784, 2328960, 4451520, 8918272, 17309056, 36318976), strict=True))


def require(ok, label):
    if not ok:
        raise ValueError(f"Unmatched or incomplete result at {label}")


def avg(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0]}


@cache
def archive():
    # Keep both the grading rules and the data identity fixed as the live bench grows.
    path = RESULTS / "release.json"
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    require(digest == "2d304ba5e24c868dd581a2070c0f202aad3d3b194e1adba7f2d882c5b26d1cfd", path)
    return common.read_json(path)


@cache
def dataset():
    released = archive()["data"]
    if common.stats()["version"] == released["version"]:
        require(common.dataset(recipe("s")["data"]["languages"]) == released, "local release")
    return released


@cache
def cases():
    questions = archive()["cases"]
    require(len(questions) == 881, "total checks")
    require(sum(q["skill"] not in PROBES for q in questions) == 495, "core checks")
    require(common.read_json(ROOT / "prompts.json") == [data.chat_prompt(bench.chat_messages(i)) for i in questions],
            "prompt order")
    return questions


def score(raw):
    answers, ended = raw["answers"], raw["ended"]
    require(len(answers) == len(ended) == len(cases()), "greedy answers")
    require(all(isinstance(a, str) for a in answers) and all(type(b) is bool for b in ended), "answer types")
    rows = bench_v1.score(cases(), answers, ended)
    passes = [bool(row["passed"]) for row in rows]
    by_skill = Counter(row["skill"] for row in rows if row["passed"])
    counts = dict(all=sum(passes), bench=sum(v for k, v in by_skill.items() if k not in PROBES),
                  reasoning=sum(by_skill[k] for k in REASONING), ended=sum(ended))
    counts.update({k: by_skill[k] for k in sorted({q["skill"] for q in cases()})})
    for lang in ("en", "es", "pl", "uk"):
        counts["bench_" + lang] = sum(r["passed"] for r in rows if r["lang"] == lang and r["skill"] not in PROBES)
    return counts, passes


def transitions(a, b):
    pairs = list(zip(a, b, strict=True))
    core = [p for p, q in zip(pairs, cases(), strict=True) if q["skill"] not in PROBES]
    return dict(gained=pairs.count((True, False)), lost=pairs.count((False, True)),
                core_gained=core.count((True, False)), core_lost=core.count((False, True)))


def chat_trace(path, d, key):
    """Match the logged cumulative targets and schedule of the separate chat phase."""
    logs = common.read_jsonl(path / f"{key}.jsonl")
    m, train = d["models"][key], d["cfg"]["train"]
    steps = m["chat_steps"]
    expected = [*range(train["log_every"], steps, train["log_every"]), steps]
    require([r["step"] - d["steps"] for r in logs] == expected, path)
    require(all(r["phase"] == "chat" and r["epoch"] == 10 and math.isfinite(r["loss"])
                and math.isclose(r["lr"], train["lr"] * .1) for r in logs), path)
    require(logs[-1]["tokens"] == m["chat_targets"], path)
    return [(r["step"], r["tokens"], r["lr"], r["fill"]) for r in logs]


def timing(windows):
    warm = windows[1:]
    return sum(w["tokens"] for w in warm) / sum(w["seconds"] for w in warm)


def check(d, size, seed, mode, arms):
    label = f"{mode}-{size}{seed}"
    cfg = recipe(size)
    require(d["complete"] and (d["size"], d["seed"], d["mode"]) == (size, seed, mode), label)
    require(d["data"] == dataset() and d["data"]["version"] == "0.23.0" and d["cfg"] == cfg, label)
    prompt_digest = hashlib.sha256((ROOT / "prompts.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    require(d["tokenizer"] == BPE and d["prompts"] in (prompt_digest, common.sha256(ROOT / "prompts.json")), label)
    require(tuple(d["arms"]) == tuple(arms) and set(d["models"]) == set(arms), label)
    require(d["source"] and d["train_records"] > 0 and d["environment"]["gpu"], label)
    full = mode == "full"
    n = 10 if full else 1
    require(len(d["packed"]) == n and all(len(r["sha256"]) == 64 for r in d["packed"]), label)
    require(d["steps"] == sum(r["steps"] for r in d["packed"]), label)
    if full:
        require(d["schedule_steps"] == d["steps"], label)
    else:
        require(d["steps"] == {"screen": 360, "timing": 100}[mode], label)
        require(int(d["schedule_steps"] * (1 - cfg["train"]["decay"])) > d["steps"], label)
    layouts = []
    for arm, m in d["models"].items():
        tag = f"{label}/{arm}"
        limit = PARAMETERS[size]
        require(0 < m["parameters"] <= limit, tag)
        if arm in ("q", "packed", "reference", "taper", "shift", "recursive"):
            require(m["parameters"] == limit, tag)
        if arm == "fixed":
            require(m["parameters"] == limit, tag)
        if arm == "hybrid":
            width, depth = cfg["model"]["hidden_size"], cfg["model"]["layers"]
            require(m["parameters"] == limit - width * depth + depth - 1, tag)
        if arm == "parallel":
            require(m["parameters"] == limit - cfg["model"]["hidden_size"] * cfg["model"]["layers"], tag)
        if arm in ("value0", "value1", "disabled"):
            require(m["parameters"] == limit - 3*cfg["model"]["hidden_size"] + cfg["model"]["layers"] - 1, tag)
        require(len(m["scores"]) == (0 if mode == "timing" else n), tag)
        if full:
            require(m["chat_steps"] == round(d["steps"] * cfg["chat"]["share"]), tag)
            require(m["chat_seconds"] > 0 and m["chat_targets"] > 0, tag)
        windows = m["windows"]
        require(all(0 < w["seconds"] < math.inf and math.isfinite(w["loss"]) and w["tokens"] > 0
                    for w in windows), tag)
        require(math.isclose(m["train_s"], sum(w["seconds"] for w in windows)), tag)
        require(math.isclose(m["targets_s"], timing(windows)), tag)
        width = 20 if full else 10
        start = base = 0
        for epoch, part in enumerate(d["packed"], 1):
            steps = part["steps"]
            expected = [base + min(i + width, steps) for i in range(0, steps, width)]
            segment = windows[start:start+len(expected)]
            require([w["step"] for w in segment] == expected, tag)
            require(sum(w["tokens"] for w in segment) == part["targets"], tag)
            if mode != "timing":
                require(m["scores"][epoch - 1]["epoch"] == epoch, tag)
            base += steps
            start += len(segment)
        require(start == len(windows), tag)
        layouts.append(([(w["step"], w["tokens"]) for w in windows], m.get("chat_targets")))
    require(all(x == layouts[0] for x in layouts), label)
    return (d["train_records"], [(r["sha256"], r["targets"], r["steps"]) for r in d["packed"]],
            d["models"][arms[0]].get("chat_targets"))


def audit(path, size, seed, mode, arms, streams):
    d = common.read_json(path / "metrics.json")
    signature = check(d, size, seed, mode, arms)
    require(streams.setdefault((mode, seed), signature) == signature, f"{path}/stream")
    values, curves, passed = {}, {}, {}
    for key, m in d["models"].items():
        samples = []
        steps = 0
        for i, stage in enumerate(m["scores"]):
            steps += d["packed"][i]["steps"]
            seconds = sum(w["seconds"] for w in m["windows"] if w["step"] <= steps)
            if i == 9:
                seconds += m["chat_seconds"]
            valid = stage["valid/mean"]
            row = dict(seconds=seconds, valid=100 * valid["accuracy"], answer_bpc=valid["bpc_answers"],
                       valid_bpc=valid["bpc"])
            if mode == "full":
                row.update(probe=100 * stage["probe/mean"]["accuracy"], uk=100 * stage["probe/uk"]["accuracy"],
                           probe_bpc=stage["probe/mean"]["bpc"])
            if key == "value1":
                gains = stage["mix"]
                require(len(gains) == d["cfg"]["model"]["layers"] - 1 and all(map(math.isfinite, gains)), path)
                # Keep the coefficient history separate from cross-arm deltas.
            require(all(map(math.isfinite, row.values())), path)
            samples.append(row)
        values[key] = dict(parameters=m["parameters"], targets_s=m["targets_s"], seconds=m["train_s"])
        if samples:
            values[key].update(samples[-1])
            curves[key] = samples
        if mode == "full":
            trace = chat_trace(path, d, key)
            require(streams.setdefault(("chat", seed), trace) == trace, f"{path}/chat")
            values[key].update(chat_seconds=m["chat_seconds"], text_seconds=m["train_s"])
            counts, passed[key] = score(common.read_json(path / f"{key}.json"))
            require(counts["ended"] == m["scores"][-1]["ended"], key)
            values[key].update(counts, corpus=100 * m["scores"][-1]["corpus"]["probe/mean"]["accuracy"])
    changes = {}
    for control in ("q", "packed", "reference"):
        if control not in values:
            continue
        for key in values:
            if key == control:
                continue
            a, b = values[key], values[control]
            delta = {k: a[k] - b[k] for k in a}
            delta.update(speed=100 * (a["targets_s"] / b["targets_s"] - 1),
                         time=100 * (a["seconds"] / b["seconds"] - 1))
            if passed:
                delta.update(transitions(passed[key], passed[control]))
                require(delta["core_gained"] - delta["core_lost"] == delta["bench"], key)
                require(delta["gained"] - delta["lost"] == delta["all"], key)
            changes[f"{key}-{control}"] = delta
    mix = [mean(e["mix"]) for e in d["models"].get("value1", {}).get("scores", [])]
    return dict(job=path.name, source=d["source"], seed=seed, values=values, changes=changes, curves=curves, mix=mix,
                targets=sum(r["targets"] for r in d["packed"]) + d["models"][arms[0]].get("chat_targets", 0))


def screen(root, streams):
    out = {}
    for size in LARGE:
        out[size] = audit(root / f"screen-{size}", size, 0, "screen", CONTROLS + CANDIDATES, streams)
    require(len({r["source"] for r in out.values()}) == 1, "screen source")
    return out


def pooled(runs):
    summary = {k: {arm: avg([r[k][arm] for r in runs]) for arm in runs[0][k]} for k in ("values", "changes")}
    wins = {key: {k: sum(r["changes"][key][k] > 0 for r in runs)
                  for k in ("probe", "all", "bench", "speed") if k in summary["changes"][key]} for key in summary["changes"]}
    return dict(**summary, wins=wins, runs=runs)


def calibration(d, key, field="calibration"):
    """Only the first 100 steps were timed against a control on this host."""
    native = d[field]
    windows = native["windows"]
    prefix = d["models"][key]["windows"][:5]
    require(native["parameters"] == PARAMETERS[d["size"]] and not native["scores"], key)
    require([w["step"] for w in windows] == [20, 40, 60, 80, 100], key)
    require(all((a["step"], a["tokens"]) == (b["step"], b["tokens"]) and
                0 < a["seconds"] < math.inf and math.isfinite(a["loss"])
                for a, b in zip(windows, prefix, strict=True)), key)
    speed = timing(windows)
    require(math.isclose(native["targets_s"], speed), key)
    return dict(native=speed, candidate=timing(prefix), speed=100 * (timing(prefix) / speed - 1))


def followup(root, size, baseline, streams):
    """Pair final scores across identical streams. Keep cross-host time out of the deltas."""
    runs = []
    for primary in baseline["runs"]:
        seed = primary["seed"]
        folder = root / f"parallel-{size}{seed}"
        run = audit(folder, size, seed, "full", ("parallel",), streams)
        require(run["targets"] == primary["targets"], folder)
        run["prefix"] = calibration(common.read_json(folder / "metrics.json"), "parallel")
        values = run["values"]["parallel"]
        passes = score(common.read_json(folder / "parallel.json"))[1]
        for control in CONTROLS:
            comp = primary["values"][control]
            delta = {k: v - comp[k] for k, v in values.items() if k != "targets_s" and not k.endswith("seconds")}
            saved = common.read_json(root / primary["job"] / f"{control}.json")
            delta.update(transitions(passes, score(saved)[1]))
            require(delta["core_gained"] - delta["core_lost"] == delta["bench"], folder)
            require(delta["gained"] - delta["lost"] == delta["all"], folder)
            run["changes"]["parallel-" + control] = delta
        runs.append(run)
    out = pooled(runs)
    out["prefix"] = avg([r["prefix"] for r in runs])
    return out


def combinations(root, size, baseline, streams):
    """The two combination leaders have one confirmation seed, absent from the screen."""
    seed = 1
    folder = root / f"pair-{size}{seed}"
    arms = ("hybrid", "factor_value")
    run = audit(folder, size, seed, "full", arms, streams)
    require(run["targets"] == baseline["runs"][seed]["targets"], folder)
    d = common.read_json(folder / "metrics.json")
    run["prefix"] = {key: {"q": calibration(d, key), "packed": calibration(d, key, "packed_calibration")}
                     for key in arms}
    for key in arms:
        for control in CONTROLS:
            comp = baseline["runs"][seed]["values"][control]
            delta = {k: v - comp[k] for k, v in run["values"][key].items()
                     if k != "targets_s" and not k.endswith("seconds")}
            run["changes"][f"{key}-{control}"] = delta
    return run


def collect(root=RESULTS):
    streams = {}
    results = dict(screen=screen(root, streams), timing={}, full={})
    for size in SIZES[:-3]:
        results["timing"][size] = audit(root / f"timing-{size}", size, 0, "timing", CONTROLS[:2], streams)
    for size in LARGE:
        runs = [audit(root / f"{size}{seed}", size, seed, "full", CONTROLS, streams) for seed in range(3)]
        results["full"][size] = pooled(runs)
    sources = {r["source"] for size in LARGE for r in results["full"][size]["runs"]}
    sources.update(r["source"] for part in ("screen", "timing") for r in results[part].values())
    require(len(sources) == 1, "mixed sources")
    results["mix"] = {s: audit(root / f"mix-{s}", s, 0, "screen", MIX_SCREEN, streams) for s in LARGE}
    require(len({r["source"] for r in results["mix"].values()}) == 1, "mix source")
    results["followup"] = {s: followup(root, s, results["full"][s], streams) for s in LARGE}
    require(len({r["source"] for s in LARGE for r in results["followup"][s]["runs"]}) == 1, "follow-up source")
    results["pair"] = {s: combinations(root, s, results["full"][s], streams) for s in LARGE}
    require(len({r["source"] for r in results["pair"].values()}) == 1, "combination source")
    replay = root / "replay.json"
    if replay.exists():
        manifest = common.read_json(replay)
        require(manifest["version"] == dataset()["version"] and manifest["tokenizer"] == BPE, replay)
        for seed in range(3):
            recs, packed, chat_targets = streams["full", seed]
            part = manifest["seeds"][str(seed)]
            require(manifest["records"] == recs and part["text_sha256"] == [p[0] for p in packed], replay)
            require(part["chat"]["targets"] == chat_targets and
                    part["chat"]["matched_log_rows"] == len(streams["chat", seed]), replay)
    return results


def show_screen(data):
    for key in next(iter(data.values()))["values"]:
        print(f"{key:10s}", end=" ")
        for r in data.values():
            v = r["values"][key]
            speed = r["changes"].get(f"{key}-q", {}).get("speed", 0.)
            print(f"{v['valid']:5.2f}% {v['answer_bpc']:.4f} {speed:+5.1f}% ", end=" ")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--screen", action="store_true")
    args = ap.parse_args()
    if args.screen:
        show_screen(screen(RESULTS, {}))
    else:
        result = collect()
        from experiments.fast_study.report import report
        common.write_json(RESULTS / "summary.json", result)
        (ROOT / "results.md").write_text(report(result), encoding="utf-8", newline="\n")
        show_screen(result["screen"])
        show_screen(result["mix"])
        for name, summary in result["full"].items():
            extra = result["followup"][name]
            for arm, values in {**summary["values"], **extra["values"]}.items():
                detail = {k: round(values[k], 3) for k in ("probe", "all", "bench")}
                if arm == "parallel":
                    detail["prefix_speed_pct"] = round(extra["prefix"]["speed"], 2)
                elif arm != "q":
                    detail["speed_pct"] = round(summary["changes"][f"{arm}-q"]["speed"], 2)
                print(name, arm, detail)
