"""Train a finished run further on fresh `structured` records, in minutes
(docs/proposals/formats.md §9.3):

    python -m training.extend <run>                       # 1,000 records a language
    python -m training.extend <run> --records 4000 --replay 0.5 --seed 0
    python -m training.extend <run> --smoke               # a few steps, into runs/_smoke/
    python -m training.extend <run> --sweep               # 250 … 4,000, one process each

Training a model from scratch after every change to the records is slow.
This takes a trained model with its own tokenizer and config and trains
its final weights further on `--records` fresh `structured` records a
language (`structured_stream.draw`: drawn from `--seed`, none that shows a
hold-out or that the release would put in valid), with `--replay` of the
tokens from the run's own train so that the rest is not forgotten. It is
the loop of `training.chat_phase` (`train.chat_phase`): the chat layout,
the loss on the assistant turns only, one pass over the records, the
learning rate warmed up and then down along a cosine, the optimizer
afresh.

It scores the model before and after, in the chat layout and in the
corpus format, on:

- the run's own valid and probe, by record type: how much the rest drops;
- the release's `structured` valid and probe (`structured_stream.release_split`,
  what datasets/ will hold), by tag (`training.structured`): each family,
  kind, format and held group, a block by its tokens and whole.

The result is a run of its own, `<date>_<config>-extend<records>_d<version>_s<seed>`,
with `from` naming the run it started from, as `chat_phase` writes one:

    checkpoints/<id>/final/      the weights and the tokenizer
    runs/<id>/run.json           `from`, and `config.extend`: records, replay, seed
    runs/<id>/metrics.jsonl      the loss, and the evaluations
    runs/<id>/eval/d<version>/   summary.json: `results` and `results_chat`, before and
                                 after; `by_type` of the other types; `structured`, by tag

The run's datasets are read at its own version (`common.records`, from
the git tag of that version when this checkout has another), so a run on
an older release extends on the datasets it was trained on.

`--sweep` trains one point for each of `SWEEP` records a language, one
after another, each in a process of its own (the local GPU is shared:
never two at once), then prints the table `--report` prints of the runs
extended from `<run>`: for each amount, the structured valid and probe of
each family in the chat layout, and the drop of the run's own valid. A
family's plateau is the smallest amount whose valid is within `PLATEAU`
of its best (or within two standard errors of the best, where those are
wider), the rule fixed before the sweep ran.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import random
import subprocess
import sys
import time

from training import common
from training.common import CHECKPOINTS, RUNS, SMOKE, append_jsonl, read_json, write_json

RECORDS = 1000               # fresh structured records a language
REPLAY = 0.5                 # of the tokens, from the run's own train
SWEEP = (250, 500, 1000, 2000, 4000)
LR = 2e-4                    # the peak learning rate, as chat_phase's
FAMILIES = ("read", "transform", "convert", "repair")
PLATEAU = 0.02               # a family's plateau: within this of its best valid


def run_id(cfg_name: str, records: int, replay: float, seed: int, version: str, src_seed: int) -> str:
    tag = f"-extend{records}"
    if replay != REPLAY:
        tag += f"-replay{replay:g}"
    if seed:
        tag += f"-draw{seed}"
    return f"{dt.date.today().isoformat()}_{cfg_name}{tag}_d{version}_s{src_seed}"


def replay_of(texts: list[str], tokens: int, sizes, seed: int, lang: str) -> list[int]:
    """Indices of the run's own train records, shuffled by the seed and the
    language, until their sizes hold `tokens` tokens."""
    order = list(range(len(texts)))
    random.Random(f"extend-replay:{seed}:{lang}").shuffle(order)
    found, have = [], 0
    for i in order:
        if have >= tokens:
            break
        found.append(i)
        have += sizes(i)
    return found


def tally(sets: dict, scored: dict, layout_sets: dict | None = None) -> dict:
    """Per split and record type, over every language: answers and right,
    a story told on request left out (`evaluate.told`). With `layout_sets`
    (`evaluate.in_layout`), the answers are those of the layout."""
    from training import evaluate
    found: dict[str, list[int]] = {}
    for key, recs in (layout_sets or sets).items():
        for rec, (_, ok, _) in zip(recs, scored[key]):
            for k, (first, last, _) in enumerate(rec.answers):
                if k == 0 and evaluate.told(rec):
                    continue
                row = found.setdefault(f"{key[1]}/{rec.type}", [0, 0])
                row[0] += 1
                row[1] += bool(ok[first:last].all())
    return {k: {"answers": n, "right": r} for k, (n, r) in sorted(found.items())}


def structured_answers(sets: dict, scored: dict, tags: dict, layout_sets: dict | None = None) -> list[dict]:
    """Each answer of a structured record as `training.structured.rates`
    reads them: its split, its record's tags, right or not, and for a
    block (right tokens, tokens) of the model's most likely tokens."""
    from training.data import answer_blocks
    found = []
    for key, recs in (layout_sets or sets).items():
        lang, split = key
        if not split.startswith("structured-"):
            continue
        for rec, (_, ok, _) in zip(recs, scored[key]):
            spans = answer_blocks(rec.text)
            for (start, _, _), (first, last, _) in zip(spans, rec.answers):
                block = rec.text[start + 2:].startswith("```")
                row = {"split": split.removeprefix("structured-"), "tags": tags[(lang, rec.text)],
                       "right": bool(ok[first:last].all()), "block": block}
                if block:
                    row["tokens"] = (int(ok[first:last].sum()), int(last - first))
                found.append(row)
    return found


def score(model, sets: dict, tok, eos: int, context: int, tags: dict) -> dict:
    """The model on the sets, in the corpus format and in the chat layout."""
    from training import evaluate, structured
    results, scored = evaluate.evaluate(model, sets, eos, tok=tok)
    chat_sets, cats = evaluate.in_layout(sets, tok, "chat", context)
    chat, chat_scored = evaluate.evaluate(model, chat_sets, eos, cats, tok=tok, layout="chat")
    out = {"results": results, "results_chat": chat,
           "by_type": tally(sets, scored), "by_type_chat": tally(sets, chat_scored, chat_sets)}
    for name, (s, sc) in {"structured": (sets, scored), "structured_chat": (chat_sets, chat_scored)}.items():
        found = structured_answers(s, sc, tags)
        out[name] = {split: structured.rates(found, split) for split in ("valid", "probe")}
    return out


def points(base: str) -> list[dict]:
    """The runs extended from `base`, by records a language."""
    found = []
    for path in RUNS.glob("*/run.json"):
        info = read_json(path)
        if info.get("from") == base and "extend" in info.get("config", {}) and info.get("status") == "done":
            summary = read_json(path.parent / "eval" / f"d{info['dataset']['version']}" / "summary.json")
            found.append({"info": info, "summary": summary})
    return sorted(found, key=lambda p: (p["info"]["config"]["extend"]["records"], p["info"]["id"]))


def share(rate: dict | None) -> tuple[float, int] | None:
    return (rate["right"] / rate["answers"], rate["answers"]) if rate and rate["answers"] else None


def plateau(found: list[tuple[int, tuple[float, int] | None]]) -> int | None:
    """The smallest amount whose share is within `PLATEAU` of the best, or
    within two standard errors of it where they are wider."""
    known = [(n, v) for n, v in found if v]
    if not known:
        return None
    best, answers = max((v for _, v in known), key=lambda v: v[0])
    margin = max(PLATEAU, 2 * math.sqrt(best * (1 - best) / answers))
    return next(n for n, (value, _) in known if value >= best - margin)


def drop(before: dict, after: dict) -> tuple[float, str] | None:
    """The type of the run's own valid that lost the most answers right
    (by share), and how much: `by_type` before and after."""
    found = []
    for key, b in before.items():
        split, kind = key.split("/", 1)
        if split == "valid" and b["answers"] and after.get(key, {}).get("answers"):
            found.append((b["right"] / b["answers"] - after[key]["right"] / after[key]["answers"], kind))
    return max(found) if found else None


def report(base: str) -> str:
    """The sweep's table, in Markdown: per amount, the families' structured
    valid and probe in the chat layout, the blocks right whole, and the
    run's own valid, with the type that lost the most."""
    runs = points(base)
    if not runs:
        return f"no runs extended from {base}"
    pct = lambda v: f"{100 * v[0]:.1f}" if v else "—"
    lines = [f"Extended from `{base}`: answers right in the chat layout, %, valid / probe of the "
             "release's structured records; the run's own valid in both layouts.", "",
             "| records a language | steps | minutes | " + " | ".join(FAMILIES) + " | blocks whole | "
             "run's valid, chat | run's valid, corpus | most lost (chat) |",
             "|---:|---:|---:|" + "---|" * len(FAMILIES) + "---:|---:|---:|---|"]
    before = runs[0]["summary"]["before"]
    series: dict[str, list] = {f: [] for f in FAMILIES}
    for info, s in [(None, before)] + [(r["info"], r["summary"]) for r in runs]:
        n = info["config"]["extend"]["records"] if info else None
        cells = []
        for f in FAMILIES:
            v = share(s["structured_chat"]["valid"].get(f"structured:{f}"))
            cells.append(f"{pct(v)} / {pct(share(s['structured_chat']['probe'].get(f'structured:{f}')))}")
            if info:
                series[f].append((n, v))
        families = [x for k, x in s["structured_chat"]["valid"].items() if k.startswith("structured:")]
        count = sum(x["blocks"] for x in families)
        whole = f"{100 * sum(x['whole'] for x in families) / count:.1f}" if count else "—"
        lost = drop(before["by_type_chat"], s["by_type_chat"]) if info else None
        lines.append(" | ".join([
            f"| {n:,}" if info else "| before", str(info["steps"]) if info else "",
            f"{info['seconds'] / 60:.1f}" if info else "", *cells, whole,
            f"{100 * s['results_chat']['valid/mean']['accuracy']:.1f}",
            f"{100 * s['results']['valid/mean']['accuracy']:.1f}",
            f"{lost[1]} {-100 * lost[0]:+.1f}" if lost else ""]) + " |")
    lines += ["", f"Plateau, the smallest amount within {100 * PLATEAU:.0f} points of the family's best "
              "valid (or two standard errors of it): "
              + ", ".join(f"{f} {plateau(series[f]) or '—'}" for f in FAMILIES) + "."]
    return "\n".join(lines)


def sweep(a) -> None:
    """One point for each of `SWEEP`, one process after another."""
    done = []
    for n in SWEEP:
        cmd = [sys.executable, "-m", "training.extend", a.run, "--records", str(n), "--replay", str(a.replay),
               "--seed", str(a.seed), "--lr", str(a.lr)] + (["--force"] if a.force else [])
        print(f"sweep: {' '.join(cmd[1:])}", flush=True)
        started = time.perf_counter()
        subprocess.run(cmd, check=True)
        done.append((n, round(time.perf_counter() - started)))
        print(f"sweep: {n} records a language done in {done[-1][1] / 60:.1f} min", flush=True)
    print(f"sweep done: {', '.join(f'{n}: {s / 60:.1f} min' for n, s in done)}", flush=True)
    print(report(a.run))


def main() -> None:
    from training import data, structured_stream, tokenizer
    from training.chat_phase import WARMUP, lr_schedule
    from training.model import export, load_model, prepare
    from training.train import chat_phase, hf_tokenizer, optimizer_of

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="a finished run, e.g. 2026-12-28_qwen3-l-c-e10-instructions0.5_d0.26.0_s1")
    ap.add_argument("--records", type=int, default=RECORDS, help="fresh structured records a language")
    ap.add_argument("--replay", type=float, default=REPLAY, help="share of the tokens from the run's own train")
    ap.add_argument("--seed", type=int, default=0, help="the seed the records are drawn from")
    ap.add_argument("--lr", type=float, default=LR, help="the peak learning rate")
    ap.add_argument("--sweep", action="store_true", help=f"one point for each of {SWEEP}, one process each")
    ap.add_argument("--report", action="store_true", help="print the table of the runs extended from <run>")
    ap.add_argument("--smoke", action="store_true", help="a few steps on a sliver of the data, into runs/_smoke/")
    ap.add_argument("--force", action="store_true", help="replace a run of the same name")
    a = ap.parse_args()
    if a.records < 1:
        ap.error("--records must be positive")
    if not 0 <= a.replay < 1:
        ap.error("--replay is a share: at least 0, below 1")
    if a.sweep:
        return sweep(a)
    if a.report:
        return print(report(a.run))

    smoke_base = not (RUNS / a.run).exists() and (SMOKE / a.run).exists()     # a smoke run, for a smoke test
    src = read_json((SMOKE if smoke_base else RUNS) / a.run / "run.json")
    if src.get("status") != "done":
        raise SystemExit(f"{a.run} is not finished")
    weights = CHECKPOINTS / ("_smoke" if smoke_base else "") / a.run / "final"
    if not weights.exists():
        raise SystemExit(f"no {weights}: the run's weights are not on this machine")
    cfg, t, m = src["config"], src["config"]["train"], src["config"]["model"]
    arch, arch_version = common.decoder(src)
    # a vg3 run reads its own tokenizer, so vg3.1's whole words change nothing for it
    if (arch_version != common.arch_version(arch)
            and (arch, common.network(arch_version)) not in {("value_gated", "2.1"), ("value_gated", 3), ("value_gated", 4), ("value_gated", 5)}):
        raise SystemExit(f"{a.run} trained {arch} v{arch_version}, and this code has v{common.arch_version(arch)}: "
                         f"its weights mean something else here; see {common.RUN_IDS}")
    m.setdefault("arch_version", arch_version)
    version = src["dataset"]["version"]
    langs = [lang for lang in src["dataset"]["languages"] if structured_stream.has(lang)]
    if not langs:
        raise SystemExit(f"{a.run}: none of its languages has structured records")
    tok_name = src["tokenizer"]["name"]
    tok = tokenizer.load(tok_name)
    if tok.token_to_id("<|user|>") is None:
        raise SystemExit(f"{tok_name} has no chat template tokens: the run predates the template")
    eos = data.eos_id(tok)
    context = m["context"]
    records = 8 if a.smoke else a.records

    rid = run_id(cfg["name"], a.records, a.replay, a.seed, version, src["seed"])
    folder = (SMOKE if a.smoke else RUNS) / rid
    ckpt = CHECKPOINTS / ("_smoke" if a.smoke else "") / rid
    if (taken := common.clash(folder, ckpt)) and not a.force:
        raise SystemExit(f"{rid}: {taken}: pass --force to replace it; see {common.RUN_IDS}")
    folder.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    metrics = folder / "metrics.jsonl"
    metrics.write_text("", encoding="utf-8")
    print(f"{rid}: from {a.run}, {records:,} structured records a language in {', '.join(langs)}, "
          f"replay {a.replay:.0%} from datasets {version}, tokenizer {tok_name}", flush=True)

    train_recs, sets, tags, drawn = [], {}, {}, {}
    for lang in src["dataset"]["languages"]:
        types = data.types(lang, version)
        fresh = structured_stream.draw(tok, lang, a.seed, context, records=records) if lang in langs else []
        texts = common.records(lang, "train", version)
        own = data.encode(tok, lang, "train", types, texts)
        tokens = sum(r.size for r in fresh)
        want = round(tokens * a.replay / (1 - a.replay)) if fresh else 0
        replay = [own[i] for i in replay_of(texts, want, lambda i: own[i].size, a.seed, lang)]
        replay = data.fitting(replay, context)
        train_recs += fresh + replay
        drawn[lang] = {"structured": len(fresh), "structured_tokens": tokens,
                       "replay": len(replay), "replay_tokens": sum(r.size for r in replay)}
        for split in ("valid", "probe"):
            sets[(lang, split)] = data.fitting(
                data.encode(tok, lang, split, types, common.records(lang, split, version)), context)
        if lang in langs:
            for split, found in structured_stream.release_split(lang).items():
                if split == "train":
                    continue
                key = (lang, f"structured-{split}")
                texts = [text for text, _ in found]
                tags.update(((lang, text), tuple(sorted(tg))) for text, tg in found)
                sets[key] = data.fitting(data.encode(tok, lang, key[1], {x: structured_stream.TYPE for x in texts},
                                                     texts), context)
    if a.smoke:
        sets = {k: v[::40] for k, v in sets.items()}
    rows = data.packed_count(train_recs, context, a.seed, 0, tok, {"chat": 1.0})
    steps = max(1, math.ceil(rows / t["batch"]))

    model = prepare(load_model(weights), m, from_export=True).cuda()
    opt = optimizer_of(model, t)
    git = common.git()
    if git.get("dirty"):
        (folder / "code.diff").write_text(git["diff"], encoding="utf-8", newline="\n")
    name = rid.split("_")[1]
    info = {
        "id": rid, "status": "running", "smoke": a.smoke, "from": a.run,
        "config": {**cfg, "name": name,
                   "extend": {"records": records, "replay": a.replay, "seed": a.seed, "steps": steps, "lr": a.lr,
                              "warmup": WARMUP, "schedule": "cosine", "layout": "chat", "on_top_of": a.run}},
        "seed": src["seed"], "parameters": src["parameters"],
        "dataset": {**src["dataset"], "structured_languages": langs, "extend_records": drawn,
                    "eval_records": {f"{s}/{lang}": len(v) for (lang, s), v in sets.items()}},
        "tokenizer": src["tokenizer"], "steps": 0,
        "git": {k: v for k, v in git.items() if k != "diff"}, "environment": common.environment(),
        "started": dt.datetime.now().isoformat(timespec="seconds"),
    }
    write_json(folder / "run.json", info)

    print(f"scoring {a.run} before: {sum(len(v) for v in sets.values()):,} records", flush=True)
    scored_at = time.perf_counter()
    before = score(model, sets, tok, eos, context, tags)
    score_seconds = time.perf_counter() - scored_at
    append_jsonl(metrics, {"kind": "eval", "step": 0, "epoch": 0, "tokens": 0, **before["results"]})
    start = time.perf_counter()
    trained, tokens = chat_phase(model, opt, train_recs, tok, eos, context, a.seed + 7919, steps, t,
                                 lr_schedule(a.lr, steps), metrics, 0, 0, 0, languages=langs,
                                 ema=common.network(arch_version) in (3, 4, 5, 6, 7, 8, 9))
    seconds = time.perf_counter() - start
    export(model, ckpt / "final")
    hf_tokenizer(tok, chat=True).save_pretrained(ckpt / "final")
    after = score(model, sets, tok, eos, context, tags)
    append_jsonl(metrics, {"kind": "eval", "step": trained, "epoch": 1, "tokens": tokens, **after["results"]})

    out = folder / "eval" / f"d{version}"
    summary = {"model": "final", "dataset": version, **after, "before": before}
    write_json(out / "summary.json", summary)
    info.update({"status": "done", "steps": trained, "extend_steps": trained,
                 "ended": dt.datetime.now().isoformat(timespec="seconds"),
                 "seconds": round(seconds), "score_seconds": round(score_seconds), "tokens": tokens,
                 "train_seconds": round(seconds), "tokens_per_second": round(tokens / max(seconds, 1e-9)),
                 "result": {split: after["results"][f"{split}/mean"]
                            for split in ("valid", "probe", "structured-valid", "structured-probe")}
                 | {"chat": {split: after["results_chat"][f"{split}/mean"]
                             for split in ("valid", "probe", "structured-valid", "structured-probe")}}})
    write_json(folder / "run.json", info)
    if not a.smoke:
        append_jsonl(RUNS / "index.jsonl", {
            "id": rid, "config": name, "from": a.run, "arch": m["arch"], "arch_version": m["arch_version"],
            "seed": src["seed"], "dataset": version, "tokenizer": tok_name,
            "parameters": src["parameters"]["total"], "extend_steps": trained, "tokens": tokens,
            "seconds": round(seconds), "valid": after["results"]["valid/mean"],
            "probe": after["results"]["probe/mean"]})
    b, c = before["results_chat"], after["results_chat"]
    print(f"done in {seconds / 60:.1f} min, {trained} steps: in the template, structured valid "
          f"{b['structured-valid/mean']['accuracy']:.3f} → {c['structured-valid/mean']['accuracy']:.3f}, "
          f"probe {b['structured-probe/mean']['accuracy']:.3f} → {c['structured-probe/mean']['accuracy']:.3f}; "
          f"the run's valid {b['valid/mean']['accuracy']:.3f} → {c['valid/mean']['accuracy']:.3f}", flush=True)


if __name__ == "__main__":
    main()
