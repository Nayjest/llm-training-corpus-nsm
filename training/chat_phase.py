"""A chat phase on top of a finished run: a model that chats, in minutes.

    python -m training.chat_phase <run>                    # 5% of the run's steps
    python -m training.chat_phase <run> --steps 600 --lr 2e-4
    python -m training.chat_phase <run> --smoke            # a few steps, into runs/_smoke/

The run's final weights train a little longer on the chat layout alone,
with the loss on the assistant turns only (their `<|end|>` included),
as a config's `[chat]` section does at the end of a run (§7 of
docs/proposals/chat.md; `train.chat_phase` is the one loop for both).
The runs trained before the template read only the corpus's `>`/`<`
and answer a templated prompt with a story of their own; after this
phase the same model answers in the template about as well as it did
in its own format. The learning rate warms up over `WARMUP` steps and
then falls to zero along a cosine; the optimizer starts afresh.

The result is a run of its own, `<date>_<config>-chat_d<version>_s<seed>`:

    checkpoints/<id>/final/      the weights, and the tokenizer with the template
    runs/<id>/run.json           `from` names the run it started from;
                                 `chat_steps` has `training.chat` ask it in the template
    runs/<id>/metrics.jsonl      the phase's loss, and the evaluations
    runs/<id>/eval/d<version>/   summary.json: `results` in the corpus format,
                                 as every run's, and `results_chat` in the template

It reads the datasets its run read: a checkout at another version is
turned away, since the tokenizer and the splits belong to the run's.
`python -m training.bench <id> --chat` then measures it like any run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import random
import time

from training import common
from training.common import CHECKPOINTS, RUNS, SMOKE, append_jsonl, read_json, write_json

WARMUP = 20                        # steps
SHARE = 0.05                       # of the run's own steps, as a config's [chat] share


def lr_schedule(lr: float, steps: int, warmup: int = WARMUP):
    """The learning rate at each step: up over `warmup` steps, then down
    to zero along a cosine by the last."""
    def at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        return lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
    return at


def replay_sample(records, seed: int, lang: str, count: int):
    """Same language-specific draws for encoded records and for standalone text."""
    return random.Random(f"chat-replay:{seed}:{lang}").sample(records, count)


def continuation_rate(cfg: dict, override: float | None = None) -> float:
    """Only inherit an explicit, unbounded rate from a historical chat run."""
    chat = cfg.get("chat") or {}
    if override is not None:
        return common.instruction_rate({"chat": {"instruction_rate": override}})
    if "instruction_rate" not in chat or chat.get("refinement") or chat.get("instruction_rows"):
        return 0.0
    return common.instruction_rate(cfg)


def main() -> None:
    from training import book_bench, data, evaluate, samples, tokenizer, transfer_bench
    from training.model import export, load_model, prepare
    from training.train import chat_evaluation, chat_phase, hf_tokenizer, optimizer_of, training_geglu

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="a finished run, e.g. 2026-12-13_qwen3-m_d0.11.0_s0")
    ap.add_argument("--steps", type=int, help=f"instead of {SHARE:.0%} of the run's own steps")
    ap.add_argument("--lr", type=float, default=2e-4, help="the peak learning rate")
    ap.add_argument("--smoke", action="store_true", help="20 steps on a sliver of the data, into runs/_smoke/")
    ap.add_argument("--batch", type=int, help="override the source batch size for this phase")
    ap.add_argument("--replay-per-language", type=int, help="draw this many training records per language")
    ap.add_argument("--instruction-rate", type=float, help="try a fresh instruction in this fraction of chat rows")
    ap.add_argument("--force", action="store_true", help="replace a run of the same name")
    a = ap.parse_args()

    src = read_json(RUNS / a.run / "run.json")
    if src.get("status") != "done":
        raise SystemExit(f"{a.run} is not finished")
    weights = CHECKPOINTS / a.run / "final"
    if not weights.exists():
        raise SystemExit(f"no {weights}: the run's weights are not on this machine")
    cfg, t, m = src["config"], src["config"]["train"], src["config"]["model"]
    arch, arch_version = common.decoder(src)
    if (arch_version != common.arch_version(arch)
            and (arch, common.network(arch_version)) not in {("value_gated", 2), ("value_gated", "2.1"), ("value_gated", 3), ("value_gated", 4), ("value_gated", 5)}):
        raise SystemExit(f"{a.run} trained {arch} v{arch_version}, and this code has v{common.arch_version(arch)}: "
                         f"its weights mean something else here; see {common.RUN_IDS}")
    m.setdefault("arch_version", arch_version)
    if a.batch is not None:
        if a.batch < 1:
            ap.error("--batch must be positive")
        t = dict(t, batch=a.batch)
    if a.replay_per_language is not None and a.replay_per_language < 1:
        ap.error("--replay-per-language must be positive")
    langs = src["dataset"]["languages"]
    rate = continuation_rate(cfg, a.instruction_rate)
    tag = f"-instructions{rate}" if rate else ""
    if a.batch:
        tag += f"-b{a.batch}"
    if a.replay_per_language:
        tag += f"-r{a.replay_per_language}"
    dataset = common.dataset(langs)
    version = dataset["version"]
    if version != src["dataset"]["version"]:
        raise SystemExit(f"{a.run} read datasets {src['dataset']['version']}; this checkout has {version}")
    tok_name = src["tokenizer"]["name"]
    tok = tokenizer.load(tok_name)
    if tok.token_to_id("<|user|>") is None:
        raise SystemExit(f"{tok_name} has no chat template tokens: the run predates the template")
    eos = data.eos_id(tok)
    steps = 20 if a.smoke else (a.steps or max(1, round(SHARE * src["steps"])))
    if steps < 1:
        raise SystemExit("--steps must be at least 1")

    run_id = f"{dt.date.today().isoformat()}_{cfg['name']}-chat{tag}_d{version}_s{src['seed']}"
    folder = (SMOKE if a.smoke else RUNS) / run_id
    ckpt = CHECKPOINTS / ("_smoke" if a.smoke else "") / run_id
    if (taken := common.clash(folder, ckpt)) and not a.force:
        raise SystemExit(f"{run_id}: {taken}: pass --force to replace it; see {common.RUN_IDS}")
    folder.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    metrics = folder / "metrics.jsonl"
    metrics.write_text("", encoding="utf-8")

    print(f"{run_id}: from {a.run}, reading the datasets {version} with {tok_name}", flush=True)
    types = {lang: data.types(lang) for lang in langs}
    train_recs = []
    for lang in langs:
        texts = common.records(lang, "train")
        if a.replay_per_language:
            if a.replay_per_language > len(texts):
                ap.error(f"--replay-per-language exceeds the {lang} training split")
            texts = replay_sample(texts, src["seed"], lang, a.replay_per_language)
        train_recs.extend(data.fitting(data.encode(tok, lang, "train", types[lang], texts), m["context"]))
    sets = {(lang, split): data.fitting(data.encode(tok, lang, split, types[lang]), m["context"])
            for split in ("valid", "probe") for lang in langs}
    sets.update({(lang, "train"): [r for r in train_recs if r.lang == lang][::20] for lang in langs})
    if a.smoke:
        train_recs = train_recs[::50]
        sets = {k: v[::20] for k, v in sets.items()}

    model = prepare(load_model(weights), m, from_export=True).cuda()
    geglu_backend = training_geglu(model, arch_version, "eager", src)
    opt = optimizer_of(model, t)
    git = common.git()
    if git.get("dirty"):
        (folder / "code.diff").write_text(git["diff"], encoding="utf-8", newline="\n")
    info = {
        "id": run_id, "status": "running", "smoke": a.smoke, "from": a.run,
        "config": {**cfg, "train": t, "name": f"{cfg['name']}-chat{tag}",
                   "chat": {"enabled": True, "steps": steps, "lr": a.lr, "warmup": WARMUP,
                            "schedule": "cosine", "on_top_of": a.run}},
        "seed": src["seed"], "parameters": src["parameters"],
        "dataset": {**src["dataset"], "chat_records": len(train_recs),
                    "eval_records": {f"{s}/{lang}": len(v) for (lang, s), v in sets.items()}},
        "tokenizer": src["tokenizer"], "steps": 0, "geglu_backend": geglu_backend,
        "git": {k: v for k, v in git.items() if k != "diff"}, "environment": common.environment(),
        "started": dt.datetime.now().isoformat(timespec="seconds"),
    }
    if a.replay_per_language:
        info["config"]["chat"]["replay_per_language"] = a.replay_per_language
    if rate:
        info["config"]["chat"]["instruction_rate"] = rate
    write_json(folder / "run.json", info)

    def eval_row(step: int) -> dict:
        results, _ = evaluate.evaluate(model, sets, eos, tok=tok)
        append_jsonl(metrics, {"kind": "eval", "step": step, "epoch": 0, "tokens": 0, **results})
        return results

    before = eval_row(0)
    before_chat = chat_evaluation(model, sets, tok, eos, m["context"])
    start = time.perf_counter()
    stats = {}
    chat_steps, tokens = chat_phase(model, opt, train_recs, tok, eos, m["context"], src["seed"] + 7919,
                                    steps, t, lr_schedule(a.lr, steps), metrics, 0, 0, 0,
                                    instruction_rate=rate, languages=langs, instruction_stats=stats,
                                    ema=common.network(arch_version) in (3, 4, 5, 6, 7, 8, 9))
    if stats:
        info["dataset"]["chat_instructions"] = stats
    seconds = time.perf_counter() - start
    export(model, ckpt / "final")
    hf_tokenizer(tok, chat=True).save_pretrained(ckpt / "final")

    results, scored = evaluate.evaluate(model, sets, eos, tok=tok)
    append_jsonl(metrics, {"kind": "eval", "step": chat_steps, "epoch": 1, "tokens": tokens, **results})
    chat_results = chat_evaluation(model, sets, tok, eos, m["context"])
    rows = evaluate.answer_rows(tok, sets, scored, eos)
    out = folder / "eval" / f"d{version}"
    evaluate.write_rows(out / "answers.jsonl.gz", rows)
    made = samples.continue_(model, tok, eos, samples.prompts(langs, types, 2 if a.smoke else samples.PER_LANG))
    vocab = samples.vocabulary(made, samples.known_words(langs))
    write_json(folder / "samples" / "final.json", {"epoch": 1, "vocabulary": vocab, "samples": made})
    summary = {"model": "final", "dataset": version, "results": results,
               "results_chat": chat_results, "results_before": before, "results_chat_before": before_chat,
               "by_type": evaluate.by_type(rows), "vocabulary": vocab}
    info.update({"status": "done", "steps": chat_steps, "chat_steps": chat_steps,
                 "ended": dt.datetime.now().isoformat(timespec="seconds"),
                 "seconds": round(seconds), "tokens": tokens, "train_seconds": round(seconds),
                 "tokens_per_second": round(tokens / max(seconds, 1e-9)),
                 "result": {"train": results["train/mean"], "valid": results["valid/mean"],
                            "probe": results["probe/mean"],
                            "chat": {"valid": chat_results["valid/mean"], "probe": chat_results["probe/mean"]}}})
    book_bench.add_to_summary(summary, model, tok, info, out)
    transfer_bench.add_to_summary(summary, model, tok, info, out)
    write_json(out / "summary.json", summary)
    info["result"][book_bench.BLOCK] = summary[book_bench.BLOCK]["all"]
    transfer_bench.add_to_result(info["result"], summary)
    write_json(folder / "run.json", info)
    if not a.smoke:
        append_jsonl(RUNS / "index.jsonl", {
            "id": run_id, "config": info["config"]["name"], "from": a.run, "arch": m["arch"],
            "arch_version": m["arch_version"], "geglu_backend": geglu_backend,
            "seed": src["seed"], "dataset": version, "tokenizer": tok_name,
            "parameters": src["parameters"]["total"], "chat_steps": chat_steps, "tokens": tokens,
            "seconds": round(seconds), "train": results["train/mean"], "valid": results["valid/mean"],
            "probe": results["probe/mean"]})
    v, c = results["valid/mean"], chat_results["valid/mean"]
    print(f"done in {seconds / 60:.1f} min: valid answers in the corpus format "
          f"{evaluate.answer_rates(before['valid/mean'])} → {evaluate.answer_rates(v)}, in the template "
          f"{evaluate.answer_rates(before_chat['valid/mean'])} → {evaluate.answer_rates(c)}", flush=True)


if __name__ == "__main__":
    main()
