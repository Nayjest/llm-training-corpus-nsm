"""Train the model a config describes on the released datasets, and keep everything about the run.

    python -m training.train training/configs/qwen3-s.toml --seed 0
    python -m training.train training/configs/qwen3-s.toml --smoke    # a few minutes, into runs/_smoke/

A run is `training/runs/<date>_<config>_d<dataset version>_s<seed>/`:

  run.json            the config, the data and tokenizer with their sha256,
                      the code's commit (and diff, if dirty), the machine,
                      the time, the parameters, the result
  metrics.jsonl       a row every `log_every` steps, and an evaluation
                      before training and after every `eval_every`
                      epochs (the last two epochs always evaluate)
  samples/            the greedy continuations of fixed prompts, per epoch
  eval/d<version>/    the final model: summary.json, a row per answer
                      (answers.jsonl.gz) and the loss of every token
                      (token_losses.npz) of valid and probe

The weights are kept in training/checkpoints/<run>/ (final/, best/,
last.pt) and published with `python -m training.publish`.

`--resume` continues the newest unfinished run of the same config,
dataset version and seed from its last.pt, at the step it was saved
(`--save-minutes` also saves it during an epoch), and starts a new run
when there is none: a machine that may be taken away (training/cloud/)
always passes it. The data order depends only on the seed and the
epoch, so a resumed run reads the batches it would have read anyway.

What a config may add, for experiments on the mix of the data (none of
it changes a run whose config leaves it out):

  [data] weights      times an epoch reads each record of a type, e.g.
                      {symbolic = 0} leaves the type out, {symbolic = 6}
                      reads it six times; a type not named is read once
  [data] first        passes over a type's records before the first
                      epoch, e.g. {symbolic = 10}; the first epoch's
                      sequences begin with them, in the same schedule
  [train] steps       train exactly this many steps: as many epochs as it
                      takes, the last one cut short (`--epochs` and
                      `--smoke` set epochs instead), so runs on different
                      mixes see the same number of tokens
  [train] eval_steps  also evaluate every this many steps, inside epochs
  [train] eval_types  each evaluation also keeps, per record type of
                      valid and probe, the sums `evaluate.type_sums` makes
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import time
import tomllib
from pathlib import Path

import torch
import torch.nn.functional as F

from training import common, data, evaluate, samples, tokenizer
from training.common import CHECKPOINTS, RUNS, SMOKE, append_jsonl, write_json
from training.model import build, sizes


def lr_at(step: int, total: int, t: dict) -> float:
    """Warm up, hold, then decay linearly to `min_lr` over the last `decay` of the steps."""
    if step < t["warmup"]:
        return t["lr"] * (step + 1) / t["warmup"]
    start = int(total * (1 - t["decay"]))
    if step < start:
        return t["lr"]
    return t["min_lr"] + (t["lr"] - t["min_lr"]) * max(0.0, (total - step) / max(1, total - start))


def step_counts(rows_of, batch: int, epochs: int, steps: int | None = None) -> list[int]:
    """Steps of each epoch, from `rows_of(epoch)`, its sequences: `epochs`
    whole epochs, or, given `steps`, as many epochs as reach that many
    steps, the last one cut short."""
    if not steps:
        return [math.ceil(rows_of(e) / batch) for e in range(epochs)]
    counts: list[int] = []
    while sum(counts) < steps:
        counts.append(math.ceil(rows_of(len(counts)) / batch))
    counts[-1] -= sum(counts) - steps
    return counts


def optimizer_of(model, t: dict) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"]},
                              {"params": rest, "weight_decay": 0.0}],
                             lr=t["lr"], betas=tuple(t["betas"]), eps=1e-8, fused=True)


def hf_tokenizer(tok, chat: bool):
    """The tokenizer saved beside weights. It carries the chat template
    only where those weights were trained in it (`chat`): a model that
    never read the template's tokens answers a templated prompt with a
    story of its own, so `apply_chat_template` must not be offered."""
    from transformers import PreTrainedTokenizerFast
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=common.EOS, bos_token=common.EOS,
                                 pad_token=common.EOS)
    if chat and tok.token_to_id("<|user|>") is not None:
        hf.chat_template = common.CHAT_TEMPLATE
    return hf


def chat_phase(model, opt, recs, tok, eos: int, context: int, seed: int, target: int, t: dict,
               lr_at, metrics: Path, step0: int, epoch: float, tokens: int) -> tuple[int, int]:
    """The chat phase (§7 of docs/proposals/chat.md): up to `target` steps
    of `t["batch"]` sequences of the chat layout alone, the loss on the
    assistant turns only (their `<|end|>` included), at the learning rate
    `lr_at(step)`. A row goes to `metrics` every `t["log_every"]` steps,
    numbered on from `step0`. Returns the steps taken, and `tokens` with
    the trained ones added."""
    seqs, fill, masks = data.packed(recs, context, eos, seed, 0, tok, {"chat": 1.0}, answer_only=True)
    print(f"chat phase: up to {target:,} steps, loss on assistant turns only", flush=True)
    steps = 0
    model.train()
    for b in range(0, len(seqs), t["batch"]):
        if steps >= target:
            break
        batch = seqs[b:b + t["batch"]].long().cuda(non_blocking=True)
        labels = batch.masked_fill(batch < 0, -100)
        labels = labels.masked_fill(masks[b:b + t["batch"]].cuda(non_blocking=True) == 0, -100)
        ids = batch.masked_fill(batch < 0, eos)
        for group in opt.param_groups:
            group["lr"] = lr_at(steps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
            targets = labels[:, 1:]
            keep = targets != -100
            logits = model.lm_head(hidden[:, :-1][keep]).float()
            loss = F.cross_entropy(logits, targets[keep])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        steps += 1
        tokens += int(keep.sum())
        if steps % t["log_every"] == 0 or steps == target:
            append_jsonl(metrics, {"kind": "train", "phase": "chat", "step": step0 + steps,
                                   "epoch": epoch, "tokens": tokens, "lr": opt.param_groups[0]["lr"],
                                   "loss": float(loss.detach()), "fill": round(fill, 4)})
            if steps % (t["log_every"] * 10) == 0:
                print(f"chat step {steps}/{target} loss {float(loss.detach()):.4f}", flush=True)
    return steps, tokens


def chat_evaluation(model, sets: dict, tok, eos: int, context: int) -> dict:
    """`evaluate.evaluate` of the sets read in the chat layout: each answer
    an assistant turn that must end with `<|end|>` to count."""
    chat_sets, cats = evaluate.in_layout(sets, tok, "chat", context)
    results, _ = evaluate.evaluate(model, chat_sets, eos, cats, tok=tok, layout="chat")
    return results


def unfinished(root: Path, ckpt_root: Path, suffix: str) -> str | None:
    """The newest run ending in `suffix` that is still running and has a last.pt."""
    found = []
    for path in root.glob(f"*{suffix}/run.json"):
        info = common.read_json(path)
        if info.get("status") == "running" and (ckpt_root / path.parent.name / "last.pt").exists():
            found.append((info.get("started", ""), path.parent.name))
    return max(found)[1] if found else None


def keep_rows(metrics: Path, step: int) -> None:
    """Drop the rows a resumed run will write again: those after `step`."""
    if not metrics.exists():
        return
    rows = [line for line in metrics.read_text(encoding="utf-8").splitlines()
            if line and json.loads(line)["step"] <= step]
    metrics.write_text("".join(f"{line}\n" for line in rows), encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, help="instead of the config's")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on a sliver of the data, into runs/_smoke/")
    ap.add_argument("--force", action="store_true", help="replace a run of the same name")
    ap.add_argument("--resume", action="store_true",
                    help="continue the newest unfinished run of this config and seed, or start one")
    ap.add_argument("--save-minutes", type=float, default=0.0,
                    help="also save last.pt during an epoch this often (0: at the end of an epoch only)")
    a = ap.parse_args()

    cfg = tomllib.loads(a.config.read_text(encoding="utf-8"))
    t, m, d = cfg["train"], cfg["model"], cfg["data"]
    epochs = 1 if a.smoke else (a.epochs or t["epochs"])
    langs = d["languages"]
    dataset = common.dataset(langs)
    version = dataset["version"]
    tok_name = tokenizer.ensure(d["vocab"], version, d.get("names", True))
    tok = tokenizer.load(tok_name)
    eos = data.eos_id(tok)
    layouts = d.get("layouts")
    if layouts is not None:
        if not set(layouts) <= set(data.LAYOUTS) or sum(layouts.values()) <= 0:
            raise SystemExit(f"data.layouts names no layout: {layouts}")
        if "chat" in layouts and tok.token_to_id("<|user|>") is None:
            raise SystemExit(f"{tok_name} has no chat template tokens: train it again")

    run_id = f"{dt.date.today().isoformat()}_{cfg['name']}_d{version}_s{a.seed}"
    root, ckpt_root = (SMOKE if a.smoke else RUNS), CHECKPOINTS / ("_smoke" if a.smoke else "")
    state = None                     # what last.pt holds, when resuming
    if a.resume:
        found = unfinished(root, ckpt_root, f"_{cfg['name']}_d{version}_s{a.seed}")
        if found:
            run_id = found
            state = torch.load(ckpt_root / run_id / "last.pt", map_location="cpu", weights_only=False)
            state.setdefault("next_batch", 0)    # a last.pt saved at the end of an epoch
    folder = root / run_id
    ckpt = ckpt_root / run_id
    if state is not None:
        print(f"{run_id}: resuming after step {state['step']} (epoch {state['epoch']}, "
              f"next batch {state['next_batch']})", flush=True)
    elif folder.exists():
        if not a.force:
            raise SystemExit(f"{folder} exists: --force to replace it")
        shutil.rmtree(folder)
        shutil.rmtree(ckpt, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)

    print(f"{run_id}: reading the datasets {version} with {tok_name}", flush=True)
    types = {lang: data.types(lang) for lang in langs}
    train_all = [r for lang in langs for r in data.encode(tok, lang, "train", types[lang])]
    fit = data.fitting(train_all, m["context"])
    dropped = {"records": len(train_all) - len(fit),
               "tokens": sum(r.size for r in train_all) - sum(r.size for r in fit)}
    weights = {k: int(v) for k, v in (d.get("weights") or {}).items()}
    first = {k: int(v) for k, v in (d.get("first") or {}).items()}
    if min([*weights.values(), *first.values()], default=0) < 0:
        raise SystemExit(f"data.weights and data.first count reads: {weights} {first}")
    unknown = (set(weights) | set(first)) - {r.type for r in fit}
    if unknown:
        raise SystemExit(f"data.weights or data.first names no record type of train: {sorted(unknown)}")
    train_recs = data.mixed(fit, weights)
    first_recs = data.first_passes(fit, first)
    sets = {(lang, split): data.fitting(data.encode(tok, lang, split, types[lang]), m["context"])
            for split in ("valid", "probe") for lang in langs}
    # every 20th record of train, read as valid is: the gap between them is what was memorized
    sets.update({(lang, "train"): [r for r in fit if r.lang == lang and weights.get(r.type, 1)][::20]
                 for lang in langs})
    if a.smoke:
        train_recs = train_recs[::50]
        first_recs = [p[::50] for p in first_recs]
        sets = {k: v[::20] for k, v in sets.items()}
    prompts = samples.prompts(langs, types, 2 if a.smoke else samples.PER_LANG)
    known = samples.known_words(langs)

    torch.backends.cuda.matmul.allow_tf32 = True
    model = build(cfg, tok.get_vocab_size(), eos, a.seed).cuda()
    model.train()
    opt = optimizer_of(model, t)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    def epoch_rows(e: int) -> int:
        """Sequences of epoch e (from 0): the first one's begin with the `first` passes."""
        n = data.packed_count(train_recs, m["context"], a.seed, e, tok, layouts)
        if e == 0:
            n += sum(data.packed_count(p, m["context"], a.seed, -1 - k, tok, layouts)
                     for k, p in enumerate(first_recs))
        return n

    def epoch_seqs(e: int):
        """Epoch e's sequences (from 0) and the share of their places that hold tokens."""
        parts = [data.packed(train_recs, m["context"], eos, a.seed, e, tok, layouts)]
        if e == 0 and first_recs:
            parts = [data.packed(p, m["context"], eos, a.seed, -1 - k, tok, layouts)
                     for k, p in enumerate(first_recs)] + parts
        if len(parts) == 1:
            return parts[0]
        rows = sum(len(s) for s, _ in parts)
        return torch.cat([s for s, _ in parts]), sum(f * len(s) for s, f in parts) / rows

    steps = None if (a.smoke or a.epochs) else t.get("steps")
    counts = step_counts(epoch_rows, t["batch"], epochs, steps)
    epochs = len(counts)
    total_steps = sum(counts)
    git = common.git()
    if git["dirty"] and state is None:
        (folder / "code.diff").write_text(git["diff"], encoding="utf-8", newline="\n")
    info = {
        "id": run_id, "status": "running", "smoke": a.smoke,
        "config": {**cfg, "train": {**t, "epochs": epochs}}, "config_file": a.config.as_posix(),
        "seed": a.seed, "parameters": sizes(model),
        "dataset": {**dataset, "languages": langs, "layouts": layouts or {"corpus": 1.0},
                    "train_records": len(train_recs), "train_tokens": sum(r.size for r in train_recs),
                    **({"weights": weights} if weights else {}),
                    **({"first": first, "first_tokens": sum(r.size for p in first_recs for r in p)}
                       if first else {}),
                    "dropped": dropped,
                    "eval_records": {f"{s}/{lang}": len(v) for (lang, s), v in sets.items()}},
        "tokenizer": common.read_json(common.TOKENIZERS / tok_name / "meta.json"),
        "steps": total_steps, "git": {k: v for k, v in git.items() if k != "diff"},
        "environment": common.environment(),
        "started": dt.datetime.now().isoformat(timespec="seconds"),
    }
    metrics = folder / "metrics.jsonl"
    if state is not None:
        # the run keeps what it began with; each resumption notes where and on what
        before = common.read_json(folder / "run.json")
        info = {**before, "resumed": [*before.get("resumed", []), {
            "at": info["started"], "step": state["step"], "git": info["git"],
            "environment": info["environment"]}]}
        keep_rows(metrics, state["step"])
    write_json(folder / "run.json", info)
    print(f"{info['parameters']['total']:,} parameters, {len(train_recs):,} records, "
          f"{info['dataset']['train_tokens']:,} tokens an epoch, {total_steps:,} steps", flush=True)

    def eval_row(step: int, epoch: int, tokens: int):
        results, scored = evaluate.evaluate(model, sets, eos, tok=tok)
        row = {"kind": "eval", "step": step, "epoch": epoch, "tokens": tokens, **results}
        if t.get("eval_types"):
            row["types"] = evaluate.type_sums(sets, scored)
        append_jsonl(metrics, row)
        print(f"  eval epoch {epoch}: train bpc {results['train/mean']['bpc']:.4f}  "
              f"valid bpc {results['valid/mean']['bpc']:.4f} "
              f"answers {results['valid/mean']['accuracy']:.3f}  probe bpc {results['probe/mean']['bpc']:.4f} "
              f"answers {results['probe/mean']['accuracy']:.3f}", flush=True)
        return results, scored

    step, tokens, best, best_epoch, done_epochs, next_batch = 0, 0, math.inf, 0, 0, 0
    elapsed = paused = 0.0           # paused: seconds spent evaluating, sampling and saving
    if state is None:
        eval_row(0, 0, 0)
    else:
        # a last.pt of before --resume has only the weights, the optimizer, the step and the epoch
        step, done_epochs, next_batch = state["step"], state["epoch"], state["next_batch"]
        tokens, best, best_epoch = state.get("tokens", 0), state.get("best", math.inf), state.get("best_epoch", 0)
        elapsed, paused = state.get("seconds", 0.0), state.get("paused", 0.0)
        del state
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter() - elapsed
    saved = time.perf_counter()

    def save(epoch_done: int, batch_next: int, tokens_now: int) -> None:
        """last.pt: everything a resumed run needs to go on as this one would."""
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                    "epoch": epoch_done, "next_batch": batch_next, "tokens": tokens_now,
                    "best": best, "best_epoch": best_epoch,
                    "seconds": time.perf_counter() - start, "paused": paused}, ckpt / "last.tmp")
        (ckpt / "last.tmp").replace(ckpt / "last.pt")     # never half a file, if the machine goes

    eval_every = t.get("eval_every", 1)
    eval_steps = t.get("eval_steps")
    final_results = final_scored = final_made = final_vocab = None
    # loss and token counts accumulate on the GPU and are read back only
    # when a row is logged; a read-back per step would drain the pipeline
    def new_window(at: float) -> dict:
        return {"loss": torch.zeros((), device="cuda", dtype=torch.float64),
                "n": torch.zeros((), device="cuda", dtype=torch.long), "time": at}

    window = new_window(time.perf_counter())
    for epoch in range(done_epochs + 1, epochs + 1):
        seqs_cpu, fill = epoch_seqs(epoch - 1)
        seqs = seqs_cpu.long().cuda()
        del seqs_cpu
        end = min(len(seqs), counts[epoch - 1] * t["batch"])      # short of len(seqs) when `steps` cuts it
        epoch_evaluates = epoch == epochs or epoch == epochs - 1 or epoch % eval_every == 0
        for b in range(next_batch if epoch == done_epochs + 1 else 0, end, t["batch"]):
            batch = seqs[b:b + t["batch"]]
            labels = batch.masked_fill(batch < 0, -100)
            ids = batch.masked_fill(batch < 0, eos)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total_steps, t)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
                targets = labels[:, 1:]
                keep = targets != -100
                logits = model.lm_head(hidden[:, :-1][keep]).float()
                loss = F.cross_entropy(logits, targets[keep])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            n = keep.sum()
            window["loss"] += loss.detach().to(torch.float64) * n.to(torch.float64)
            window["n"] += n
            if step % t["log_every"] == 0 or step == total_steps:
                now = time.perf_counter()
                n_window = int(window["n"])
                tokens += n_window
                row = {"kind": "train", "step": step, "epoch": round(epoch - 1 + (b + t["batch"]) / len(seqs), 4),
                       "tokens": tokens, "lr": opt.param_groups[0]["lr"],
                       "loss": float(window["loss"]) / n_window, "grad_norm": float(norm),
                       "tokens_per_second": round(n_window / (now - window["time"])),
                       "memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       "seconds": round(now - start, 1), "fill": round(fill, 4)}
                append_jsonl(metrics, row)
                if step % (t["log_every"] * 10) == 0:
                    print(f"step {step}/{total_steps} epoch {row['epoch']:.2f} loss {row['loss']:.4f} "
                          f"lr {row['lr']:.2e} {row['tokens_per_second']:,} tok/s", flush=True)
                window = new_window(now)
            if eval_steps and step % eval_steps == 0 and not (epoch_evaluates and b + t["batch"] >= end):
                pause = time.perf_counter()
                eval_row(step, round(epoch - 1 + (b + t["batch"]) / len(seqs), 4), tokens + int(window["n"]))
                took = time.perf_counter() - pause
                paused += took
                window["time"] += took          # tokens a second count training only
            if a.save_minutes and time.perf_counter() - saved > a.save_minutes * 60 \
                    and b + t["batch"] < end:
                pause = time.perf_counter()
                save(epoch - 1, b + t["batch"], tokens + int(window["n"]))
                saved = time.perf_counter()
                paused += saved - pause
        pause = time.perf_counter()
        results = None
        if epoch_evaluates:
            results, scored_epoch = eval_row(step, epoch, tokens + int(window["n"]))
            made = samples.continue_(model, tok, eos, prompts)
            vocab_epoch = samples.vocabulary(made, known)
            common.write_json(folder / "samples" / f"epoch{epoch:02d}.json",
                              {"epoch": epoch, "vocabulary": vocab_epoch, "samples": made})
            if epoch == epochs:
                final_results, final_scored = results, scored_epoch
                final_made, final_vocab = made, vocab_epoch
        if results is not None and results["valid/mean"]["bpc"] < best:
            best, best_epoch = results["valid/mean"]["bpc"], epoch
            model.save_pretrained(ckpt / "best")
            hf_tokenizer(tok, chat=bool((layouts or {}).get("chat"))).save_pretrained(ckpt / "best")
        save(epoch, 0, tokens + int(window["n"]))
        saved = time.perf_counter()
        paused += time.perf_counter() - pause
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()     # the logged memory is training's, not evaluation's
        window["time"] = time.perf_counter()

    # The chat phase (§7 of the proposal): a short tail of training on the
    # chat layout only, with the loss on assistant turns alone, so the
    # final model ends its turns reliably. best/ stays the main phase's.
    chat_cfg = cfg.get("chat") or {}
    chat_steps = 0
    if chat_cfg.get("enabled"):
        target = max(1, round(float(chat_cfg.get("share", 0.05)) * total_steps))
        chat_lr = float(chat_cfg.get("lr", t["lr"] * 0.1))
        chat_steps, tokens = chat_phase(model, opt, train_recs, tok, eos, m["context"], a.seed + 7919,
                                        target, t, lambda _: chat_lr, metrics, step, epochs, tokens)
        if chat_steps:                     # the final weights are the phase's: re-evaluate below
            final_scored = final_made = None

    seconds = time.perf_counter() - start
    chat_trained = bool((layouts or {}).get("chat")) or chat_steps > 0
    model.save_pretrained(ckpt / "final")
    hf_tokenizer(tok, chat=chat_trained).save_pretrained(ckpt / "final")
    if final_scored is None:
        results, scored = evaluate.evaluate(model, sets, eos, tok=tok)
    else:
        results, scored = final_results, final_scored
    chat_results = chat_evaluation(model, sets, tok, eos, m["context"]) if chat_trained else None
    rows = evaluate.answer_rows(tok, sets, scored, eos)
    out = folder / "eval" / f"d{version}"
    evaluate.write_rows(out / "answers.jsonl.gz", rows)
    (out / "token_losses.npz").write_bytes(evaluate.token_losses(sets, scored))
    if final_made is None:
        final_samples = samples.continue_(model, tok, eos, prompts)
        vocab = samples.vocabulary(final_samples, known)
    else:
        final_samples, vocab = final_made, final_vocab
    write_json(folder / "samples" / "final.json", {"epoch": epochs, "vocabulary": vocab, "samples": final_samples})
    summary = {"model": "final", "dataset": version, "results": results,
               "by_type": evaluate.by_type(rows), "vocabulary": vocab}
    if chat_results:
        summary["results_chat"] = chat_results
    write_json(out / "summary.json", summary)
    info.update({"status": "done", "chat_steps": chat_steps,
                 "ended": dt.datetime.now().isoformat(timespec="seconds"),
                 "seconds": round(seconds), "tokens": tokens,
                 "train_seconds": round(seconds - paused),
                 "tokens_per_second": round(tokens / (seconds - paused)), "best_epoch": best_epoch,
                 "result": {"train": results["train/mean"], "valid": results["valid/mean"],
                            "probe": results["probe/mean"]}})
    if chat_results:
        info["result"]["chat"] = {"valid": chat_results["valid/mean"], "probe": chat_results["probe/mean"]}
    write_json(folder / "run.json", info)
    if not a.smoke:
        append_jsonl(RUNS / "index.jsonl", {
            "id": run_id, "config": cfg["name"], "arch": m["arch"], "seed": a.seed, "dataset": version,
            "tokenizer": tok_name, "parameters": info["parameters"]["total"], "epochs": epochs,
            "tokens": tokens, "seconds": round(seconds), "train": results["train/mean"],
            "valid": results["valid/mean"],
            "probe": results["probe/mean"]})
    print(f"done in {seconds / 60:.1f} min: valid bpc {results['valid/mean']['bpc']:.4f}, "
          f"answers {results['valid/mean']['accuracy']:.3f}; best epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    main()
