"""Rule and event transfer at final chat evaluation and on saved weights."""

import argparse
import hashlib
import json
import random
import tomllib
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from training import common, transfer_steps

BLOCK = "transfer"
ANSWERS = ("1.", "2.")
CONDITIONS = ("source", "absent", "wrong", "reword")
LANGS = ("en", "uk", "de", "es", "fr", "pl")
CELLS = tuple(product(range(2), repeat=2))


class Incompatible(ValueError):
    """A checkpoint cannot represent this suite without changing the prompts."""


def cases(langs=LANGS, smoke=False):
    """Fixed across training seeds. Each depot has its own cutoff and two parcels."""
    texts = tomllib.loads(Path(__file__).with_name("transfer_cases.toml").read_text(encoding="utf-8"))
    rng = random.Random(3591)
    cuts = rng.sample(range(200, 900), 128)
    for i, cut in enumerate(cuts[:4] if smoke else cuts):
        masses = cut - rng.randint(1, 15), cut + rng.randint(1, 15)
        site = 100 + i
        for lang in langs:
            t = texts[lang]
            rule = t["low" if i % 2 == 0 else "high"]
            # The wrong source concerns another depot. Use the same distractor for
            # both laws so that it cannot reveal which rule was removed.
            first = (i // 2) % 2
            wrong = rule.format(site=site + 400, cut=cut + 24, lo=1 + first, hi=2 - first)
            for law, event in CELLS:
                lo, hi = 1 + law, 2 - law
                source = rule.format(site=site, cut=cut, lo=lo, hi=hi)
                mass = masses[event]
                answer = f"{lo if mass < cut else hi}."
                for condition, background in zip(CONDITIONS, (source, "", wrong, source), strict=True):
                    wording = "other" if condition == "reword" else "event"
                    question = t[wording].format(site=site, mass=mass) + " " + t["ask"]
                    prompt = f"{background}\n{question}" if background else question
                    yield dict(site=site, lang=lang, law=law, event=event, condition=condition,
                               prompt=prompt, answer=answer)


def grid(cells, mode):
    """One translated source, all four conditions and all four cells per condition."""
    if set(cells) != set(product(CONDITIONS, CELLS)):
        raise ValueError("incomplete grid")
    scores = {}
    for cond in CONDITIONS:
        rows = [cells[cond, key] for key in CELLS]
        picks = [r[mode] for r in rows]
        right = [p == r["answer"] for p, r in zip(picks, rows, strict=True)]
        scores[cond] = dict(accuracy=mean(right), coverage=mean(p is not None for p in picks),
                            all_four=int(all(right)))
        for axis, pairs in (("law", [(0, 2), (1, 3)]), ("event", [(0, 1), (2, 3)])):
            scores[cond][axis + "_both"] = mean(right[i] and right[j] for i, j in pairs)
            scores[cond][axis + "_same"] = mean(picks[i] is not None and picks[i] == picks[j]
                                               for i, j in pairs)
        if cond == "source":
            scores[cond]["reword_both"] = mean(ok and cells["reword", key][mode] == row["answer"]
                                                for key, row, ok in zip(CELLS, rows, right, strict=True))
    return scores


def average(grids):
    return {cond: {key: mean(g[cond][key] for g in grids) for key in metrics}
            for cond, metrics in grids[0].items()}


def report(rows):
    """Pair controls within a reader. Bootstrap over depots, never over translations."""
    grouped = defaultdict(dict)
    for row in rows:
        cells = grouped[row["site"], row["lang"]]
        key = row["condition"], (row["law"], row["event"])
        if key in cells:
            raise ValueError("duplicate cell")
        cells[key] = row
    sites = sorted({site for site, _ in grouped})
    langs = sorted({lang for _, lang in grouped})
    if not sites or len(grouped) != len(sites) * len(langs):
        raise ValueError("missing sources or translations")
    result = dict(sources=len(sites), translations=langs, rows=len(rows))
    for mode in ("exact", "rank"):
        scores = {k: grid(cells, mode) for k, cells in grouped.items()}
        sources = [average([scores[site, lang] for lang in langs]) for site in sites]
        by_lang = {lang: average([scores[site, lang] for site in sites]) for lang in langs}
        deltas = {}
        for control in ("absent", "wrong"):
            differences = [s["source"]["accuracy"] - s[control]["accuracy"] for s in sources]
            rng = random.Random(3592)
            draws = sorted(sum(rng.choices(differences, k=len(sites))) / len(sites) for _ in range(2000))
            deltas[control] = dict(mean=mean(differences), ci95=[draws[49], draws[1949]])
        result[mode] = dict(all=average(sources), by_lang=by_lang, source_gain=deltas)
    return result


def predict(model, tok, prompts, batch, candidates=ANSWERS):
    """Score only answer tokens including the turn stop. Inputs contain no answer keys."""
    import torch
    from training.data import chat_prompt

    eos, end = [tok.token_to_id(t) for t in (common.EOS, common.END)]
    if None in (eos, end) or eos == end:
        raise Incompatible("need a chat tokenizer with distinct record and turn stops")
    targets = [tok.encode(a, add_special_tokens=False).ids + [end] for a in candidates]
    if targets[0] == targets[1] or any(tok.decode(t[:-1]) != a for t, a in zip(targets, candidates, strict=True)):
        raise Incompatible("answers must round-trip through the tokenizer")
    requests = []
    for prompt in dict.fromkeys(prompts):
        text = chat_prompt([{"role": "user", "content": prompt}])
        prefix = [eos] + tok.encode(text, add_special_tokens=False).ids
        if len(prefix) + max(map(len, targets)) > model.config.max_position_embeddings:
            raise Incompatible("question exceeds model context")
        requests.append((prompt, prefix))
    requests.sort(key=lambda t: len(t[1]))
    model.eval()
    answers = {}
    with torch.inference_mode():
        for start in range(0, len(requests), batch):
            part = requests[start:start + batch]
            seqs = [prefix + target for _, prefix in part for target in targets]
            width = max(map(len, seqs))
            ids = torch.tensor([s + [eos] * (width - len(s)) for s in seqs], device=model.device)
            # Right padding is after every scored position in this causal model.
            logits = model(input_ids=ids, use_cache=False).logits
            sizes = list(map(len, targets)) * len(part)
            indices = [(i, j) for i, (seq, size) in enumerate(zip(seqs, sizes, strict=True))
                       for j in range(len(seq) - size - 1, len(seq) - 1)]
            row, pos = torch.tensor(indices, device=model.device).T
            scores = logits[row, pos].float()
            del logits
            gold = ids[row, pos + 1]
            logp = scores.log_softmax(-1).gather(1, gold[:, None]).flatten()
            greedy = scores.argmax(-1) == gold
            if not logp.isfinite().all():
                raise ValueError("nonfinite model scores")
            values = [float(s.sum()) for s in logp.cpu().split(sizes)]
            matches = [bool(s.all()) for s in greedy.cpu().split(sizes)]
            for k, (prompt, _) in enumerate(part):
                a, b = values[2*k:2*k + 2]
                hit = matches[2*k:2*k + 2]
                answers[prompt] = dict(logp=[a, b], rank=None if a == b else candidates[int(b > a)],
                                       exact=candidates[hit.index(True)] if any(hit) else None)
    return answers


def composition(model, tok, path, items, answers, batch):
    """Reuse the original application scores, with no intermediate responses in its prompt."""
    from training.evaluate import write_rows

    try:
        tests = list(transfer_steps.cases(items, ANSWERS))
    except (ValueError, KeyError) as exc:
        raise transfer_steps.InvalidSuite(str(exc)) from exc
    predictions = {"application": answers}
    calibration = {}
    extra = 0
    for task, candidates in (("rule", ANSWERS), ("role", transfer_steps.LETTERS)):
        prompts = [r["prompt"] for r in tests if r["task"] == task]
        scores = predict(model, tok, ["", *prompts], batch, candidates)
        extra += len(scores)
        lengths = [len(tok.encode(a, add_special_tokens=False).ids)+1 for a in candidates]
        calibration[task] = dict(candidates=candidates, empty_user_logp=scores.pop("")["logp"],
                                 answer_lengths=lengths)
        predictions[task] = scores
    rows = []
    for r in tests:
        prediction = predictions[r["task"]][r["prompt"]]
        c = calibration["role" if r["task"] == "role" else "rule"]
        chosen = transfer_steps.calibrated(prediction["logp"], c["empty_user_logp"],
                                           c["answer_lengths"], c["candidates"])
        rows.append(dict(**r, **prediction, calibrated=chosen))
    digest = hashlib.sha256(json.dumps(tests, sort_keys=True).encode()).hexdigest()
    result = dict(suite_sha256=digest, extra_prompts=extra, calibration=calibration, **transfer_steps.report(rows))
    write_rows(path, rows)
    for mode in transfer_steps.MODES:
        s = result[mode]["all"]["items"]
        both = f"{s['joint']}/{s['both']}" if s["both"] else "n/a (0 eligible)"
        print(f"Composition ({mode})  rule {s['rule']}/{s['total']}  role {s['role']}/{s['total']}  "
              f"application {s['application']}/{s['total']}  given both {both}", flush=True)
    return result


def evaluate(model, tok, info, path, items, *, weights="final", batch=16):
    """Score the same suite on a live model or a saved checkpoint."""
    from training.evaluate import write_rows

    answers = predict(model, tok, (r["prompt"] for r in items), batch)
    rows = [dict(**r, **answers[r["prompt"]]) for r in items]
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    result = dict(run=info["id"], seed=info["seed"], decoder=common.decoder_name(info),
                  weights=weights, tokenizer_sha256=info["tokenizer"]["tokenizer_sha256"],
                  suite_sha256=digest, batch=batch, device=str(model.device),
                  candidates=ANSWERS, distinct_prompts=len(answers), **report(rows))
    write_rows(path, rows)
    for mode in ("exact", "rank"):
        s = result[mode]["all"]["source"]
        print(f"Transfer ({mode})  accuracy {s['accuracy']:.2%}  event pairs {s['event_both']:.2%}  "
              f"law pairs {s['law_both']:.2%}  all four {s['all_four']:.2%}", flush=True)
    try:
        result["composition"] = composition(model, tok, path.with_name("steps_"+path.name), items, answers, batch)
    except (Incompatible, transfer_steps.InvalidSuite) as exc:
        result["composition_skipped"] = str(exc)
        print(f"Skipping composition ({weights}): {exc}", flush=True)
    return result


def add_to_summary(summary, model, tok, info, out, weights="final"):
    """Evaluate the run's chat languages. Keep historical corpus scores intact."""
    from training.chat import trained_layout

    langs = [lang for lang in LANGS if lang in info["dataset"]["languages"]]
    if not langs or trained_layout(info, weights) != "chat":
        return
    key = BLOCK if weights == "final" else f"{BLOCK}_{weights}"
    items = list(cases(langs, smoke=info.get("smoke", False)))
    try:
        summary[key] = evaluate(model, tok, info, out / f"{key}.jsonl.gz", items, weights=weights)
    except Incompatible as exc:
        print(f"Skipping transfer ({weights}): {exc}", flush=True)


def add_to_result(result, summary):
    """Keep the primary source scores in run.json. Controls stay in summary.json."""
    if BLOCK in summary:
        block = summary[BLOCK]
        result[BLOCK] = {key: block[key] for key in ("sources", "translations", "suite_sha256")}
        for mode in ("exact", "rank"):
            result[BLOCK][mode] = block[mode]["all"]["source"]
        if "composition" in block:
            steps = block["composition"]
            result[BLOCK]["composition"] = dict(suite_sha256=steps["suite_sha256"],
                                                 **{m: steps[m]["all"] for m in transfer_steps.MODES})


def evaluate_run(run, out, items, batch, device):
    from tokenizers import Tokenizer
    from training.chat import trained_layout
    from training.model import load_model

    run = (common.RUNS / run).resolve()
    info = common.read_json(run / "run.json")
    if info["status"] != "done" or info["id"] != run.name or trained_layout(info) != "chat":
        raise ValueError(f"{run}: need a complete chat run")
    training = run.parents[1]
    vocab = info["tokenizer"]
    path = training / "tokenizers" / vocab["name"] / "tokenizer.json"
    if common.sha256(path) != vocab["tokenizer_sha256"]:
        raise ValueError(f"{path}: tokenizer differs from training")
    tok = Tokenizer.from_file(str(path))
    weights = training / "checkpoints" / run.name / "final"
    model = load_model(weights, local_files_only=True).to(device)
    folder = out / run.name
    print(run.name, flush=True)
    result = evaluate(model, tok, info, folder / f"{BLOCK}.jsonl.gz", items, batch=batch)
    result["weights_sha256"] = common.sha256(weights / "model.safetensors")
    common.write_json(folder / "summary.json", result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path, nargs="*", help="run names or absolute training/runs/<id> directories")
    ap.add_argument("--langs", nargs="+", choices=LANGS, default=LANGS)
    ap.add_argument("--smoke", action="store_true", help="four source groups for an interface check")
    ap.add_argument("--export", type=Path, help="write the fixed prompts and gold answers as JSONL")
    ap.add_argument("--out", type=Path, help="parent output folder for per-run results")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", choices=["cpu", "cuda"])
    args = ap.parse_args()
    if args.batch < 1 or len(args.langs) != len(set(args.langs)):
        ap.error("need a positive batch size and distinct languages")
    if not (args.runs or args.export) or (args.runs and not args.out):
        ap.error("supply --export or a run with --out")
    items = list(cases(args.langs, args.smoke))
    if args.export:
        from training.bench import write
        write(args.export, items)
    if args.runs:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        for run in args.runs:
            evaluate_run(run, args.out, items, args.batch, device)


if __name__ == "__main__":
    main()
