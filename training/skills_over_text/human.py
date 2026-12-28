"""The chat models asked about text written by people: reading questions and number answers.

    python -m training.skills_over_text.human fetch                 # the sources, into training/external/human/
    python -m training.skills_over_text.human ask <run> [<run> ...] [--checkpoints DIR] [--runs DIR]
    python -m training.skills_over_text.human table [--runs DIR]    # the comparison, into human.md

`--runs` names a folder of runs kept out of training/runs, such as runs
whose ids other runs there already have; it is looked in first.

Every other measure of the corpus's models reads the corpus's own records,
synthetic like the training data. These two sources were written and
translated by people, and no record of the corpus holds them:

- Belebele (Bandarkar et al., ACL 2024; CC BY-SA 4.0,
  https://huggingface.co/datasets/facebook/belebele): 900 multiple-choice
  questions on 488 passages of FLORES-200 (Wikinews, Wikijunior,
  Wikivoyage), the same items in English, Ukrainian, Polish and Spanish;
  885 of them fit the models' 512 tokens (`LONG`).
  Annotators wrote the questions and answers in English; professional
  translators carried passages, questions and answers into the others.
- SVAMP (Patel et al., NAACL 2021; MIT, https://github.com/arkilpatel/SVAMP):
  1,000 arithmetic word problems in English, each one operation on the
  numbers its text gives, its answer a whole number.

`fetch` downloads them at fixed revisions and checks their sha256; the
files stay out of the repository (training/external/.gitignore), and the
rows this writes name items by id.

Each item is asked as one user turn in the chat template, the text, a line
break and the question, as `bench.chat_messages` splits a bench case; the
reply is generated greedily up to `<|end|>` and its first line kept
(`bench.generate_chat`). Scored:

- `svamp`: the first number the reply says, in digits or in words
  (`nsm.core.number_words.read`), is the problem's answer; beside it,
  whether the reply says a number, one of the problem's own, or a sum,
  difference, product or quotient of two of them (`said`, `copied`,
  `computed`);
- Belebele's `number`: the 19 questions whose right answer in English is
  a bare number ("1974", "Seven"), in each language, scored the same way;
- `open`: every question, the reply scored by `bench/run.py`'s `passed`:
  it says the right option before any of the three others;
- `choice`: the option the model finds most likely as the whole reply,
  by its log-likelihood per character (the primary score, chance 25%),
  and by its total (`choice_sum`).

`table` adds two controls: SVAMP's problems whose words the corpus has
(`KNOWN`), and the right answers a run's replies get shuffled across the
problems.

Into the run's `eval/d<version>/human_chat.jsonl.gz`, its totals into
`summary.json` as `human_chat`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import statistics
import urllib.request
from functools import cache
from pathlib import Path

from training.common import CHECKPOINTS, HERE, RUNS, read_json, write_json

DATA = HERE / "external" / "human"
REPORT = HERE / "skills_over_text" / "human.md"
BELEBELE_REV = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
SVAMP_REV = "78e727689e1c1bebfc4be39c446898e8e10b0518"
CODES = {"en": "eng_Latn", "uk": "ukr_Cyrl", "pl": "pol_Latn", "es": "spa_Latn"}
FILES = {
    "belebele_eng_Latn.jsonl": "15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31",
    "belebele_ukr_Cyrl.jsonl": "a064f157a9322a8bf76f3027da353fe85dbe79e5e5b86aa39b131246d9add932",
    "belebele_pol_Latn.jsonl": "1699bb60b65e258d71989c541027c5439eb36a4f5032a5be392137bf5a1b6bec",
    "belebele_spa_Latn.jsonl": "04741f3bc179d9d21a71d5fc0fa3eb1873986d0bef1ad47fbbbb3f710428a5b9",
    "svamp.json": "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e",
}
VOCAB_REV = "7b08b3b89d476cf2b3ebf101c6e68e5f0ada2991"   # main with datasets 0.17.0, the release runs' train text
# The commits of the train text of each datasets version the table compares,
# for the share of the sources' words that each has.
VOCAB = {"0.17.0": VOCAB_REV,
         "0.25.0": "4414109e4bdb4a018359c6396d00230449345742",
         "0.26.0": "1ea6baa65b9961af503fdb46f4434bdd922bb1e3"}
KNOWN = 0.9                  # a SVAMP problem whose words the corpus has at least this share of
MAX_NEW = 64                 # a reply here is a few words; longer ones are cut and do not end
# A number in digits: with thousands separated by commas or spaces
# ("23,764", «23 764»), or with a decimal part ("2.5", «2,5»).
DIGITS = re.compile(r"(?<![\d.,])\d{1,3}(?:(?:,|[ \u00a0])\d{3})+(?![\d,])|\d+(?:[.,]\d+)?")
THOUSANDS = re.compile(r"\d{1,3}(?:(?:,|[ \u00a0])\d{3})+")
WORD = re.compile(r"[^\W\d_]+(?:['’ʼ][^\W\d_]+)*")
# Belebele's items that do not fit the models' 512 tokens, the reply's 64
# included, with one of the runs' tokenizers in one of the languages: left
# out in every language, so that each asks the same 885.
LONG = frozenset({21, 22, 88, 106, 107, 140, 141, 195, 196, 337, 539, 540, 606, 738, 739})

# The comparison: groups of runs that differ in the skills or the data, each
# a list of seeds, and the architecture its runs must have, where runs of
# another one share their ids.
GROUPS = [
    ("S, skills: the release recipe (#433), 30 epochs", "2026-12-27_qwen3-s-c_d0.17.0_s{}", (0, 1, 2)),
    ("S, no skills: #411, 10 epochs, digits glued", "2026-12-21_qwen3-s-c_d0.17.0_s{}", (0,)),
    ("S, no skills: 10 epochs, digits split", "2026-12-27_qwen3-s-c-e10_d0.17.0_s{}", (0, 1, 2)),
    ("M, skills: the release recipe (#433), 30 epochs", "2026-12-27_qwen3-m-c_d0.17.0_s{}", (0,)),
    ("M, no skills: #411, 10 epochs, digits glued", "2026-12-21_qwen3-m-c_d0.17.0_s{}", (0,)),
    ("M, no skills: 10 epochs, digits split", "2026-12-27_qwen3-m-c-e10_d0.17.0_s{}", (0, 1, 2)),
    ("S on 0.15.0, skills, 30 epochs (F28)", "2026-12-20_qwen3-s-c-r128k-e30-words-gated_d0.15.0_s{}", (0, 1, 2)),
    ("S on 0.15.0, text alone, 30 epochs (F28)", "2026-12-20_qwen3-s-c-text-e30_d0.15.0_s{}", (0, 1, 2)),
    ("L on 0.25.0, Value + Gated Attention, instruction rows (F44)",
     "2026-12-28_qwen3-l-c-e10-instructions0.5_d0.25.0_s{}", (0, 1, 2), "value_gated"),
    ("L on 0.26.0, the same with the book vocabulary (F44)",
     "2026-12-28_qwen3-l-c-e10-instructions0.5_d0.26.0_s{}", (1, 2), "value_gated"),
]
# `--runs`: folders of runs that are not in training/runs, looked in first.
ELSEWHERE: list[Path] = []


def folder(run: str) -> Path:
    """The run's folder: in a `--runs` folder that has it, else in training/runs."""
    return next((d / run for d in ELSEWHERE if (d / run / "run.json").exists()), RUNS / run)


# ------------------------------------------------------------------ the sources

def url(name: str) -> str:
    if name == "svamp.json":
        return f"https://raw.githubusercontent.com/arkilpatel/SVAMP/{SVAMP_REV}/SVAMP.json"
    return (f"https://huggingface.co/datasets/facebook/belebele/resolve/{BELEBELE_REV}/data/"
            f"{name.removeprefix('belebele_')}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = DATA / name
        if not path.exists():
            print(f"fetching {url(name)}")
            with urllib.request.urlopen(url(name)) as response:
                path.write_bytes(response.read())
        if sha256(path) != digest:
            raise SystemExit(f"{path} is not the file this measure read (sha256 differs)")
    print(f"{len(FILES)} files in {DATA}")


def source(name: str) -> Path:
    path = DATA / name
    if not path.exists():
        raise SystemExit(f"no {path}: python -m training.skills_over_text.human fetch")
    if sha256(path) != FILES[name]:
        raise SystemExit(f"{path} is not the file this measure read (sha256 differs)")
    return path


@cache
def language(code: str):
    from nsm.core.realize import Language
    return Language.load(code)


@cache
def numeral_forms(lang: str) -> dict[str, int]:
    """The language's numerals from 2 to 11 in every gender and case that
    `number_words.read` does not read alone («дві», «dwie»); one is left
    out, since its forms are also articles («un», «una»)."""
    from nsm.core import number_words
    forms: dict[str, int] = {}

    def add(value: int, v) -> None:
        if isinstance(v, dict):
            for w in v.values():
                add(value, w)
        elif isinstance(v, str) and not number_words.read(language(lang), v):
            forms[v.lower()] = value
    for key, v in language(lang).numerals.items():
        if 2 <= int(key) <= 11:
            add(int(key), v)
    return forms


def first_number(lang: str, reply: str) -> float | None:
    """The first number a reply says, in digits or in words of its language."""
    from nsm.core import number_words
    m = DIGITS.search(reply)
    limit = m.start() if m else len(reply)
    for w in WORD.finditer(reply[:limit]):
        word = w.group()
        if number_words.read(language(lang), word):
            return float(number_words.read(language(lang), reply[w.start():limit])[0])
        if word.lower() in numeral_forms(lang):
            return float(numeral_forms(lang)[word.lower()])
    if m is None:
        return None
    s = m.group()
    s = re.sub(r"[, \u00a0]", "", s) if THOUSANDS.fullmatch(s) else s.replace(",", ".")
    return float(s)


def bare_number(answer: str) -> int | None:
    """The value of an English answer that is a number alone: "1974", "Seven"."""
    from nsm.core import number_words
    a = answer.strip().rstrip(".")
    if re.fullmatch(r"\d+", a):
        return int(a)
    said = number_words.read(language("en"), a)
    if len(said) == 1 and number_words.say(language("en"), said[0]).lower() == a.lower():
        return said[0]
    return None


@cache
def svamp() -> list[dict]:
    rows = json.loads(source("svamp.json").read_text(encoding="utf-8"))
    return [{"set": "svamp", "id": r["ID"], "lang": "en", "text": r["Body"].strip(),
             "question": r["Question"].strip(), "value": float(r["Answer"]),
             "type": r["Type"].replace("Divison", "Division")} for r in rows]


@cache
def belebele() -> list[dict]:
    """Every language's 885 questions that fit, the same items in the same order."""
    per = {lang: [json.loads(line) for line in source(f"belebele_{code}.jsonl").read_text(encoding="utf-8").splitlines()]
           for lang, code in CODES.items()}
    english = per["en"]
    items = []
    for lang, rows in per.items():
        for i, (r, e) in enumerate(zip(rows, english)):
            if (r["link"], r["question_number"], r["correct_answer_num"]) != (
                    e["link"], e["question_number"], e["correct_answer_num"]):
                raise SystemExit(f"belebele {lang} item {i} is not the English item {i}")
            right = int(r["correct_answer_num"]) - 1
            value = bare_number(e[f"mc_answer{right + 1}"])
            if i in LONG:
                continue
            items.append({"set": "belebele", "id": i, "lang": lang, "text": r["flores_passage"].strip(),
                          "question": r["question"].strip(),
                          "options": [r[f"mc_answer{k}"].strip() for k in range(1, 5)],
                          "right": right, "value": None if value is None else float(value)})
    return items


def messages(item: dict) -> list[dict]:
    return [{"role": "user", "content": f"{item['text']}\n{item['question']}"}]


# ------------------------------------------------------------------ asking

def choices(model, tok, eos: int, items: list[dict], batch: int = 16) -> list[tuple[int, int]]:
    """For each item, the option most likely as the whole reply: (by its
    log-likelihood per character, by its total)."""
    import torch
    from training import data
    seqs = []                                    # (ids, first option token)
    for item in items:
        prompt = data.chat_prompt(messages(item))
        for option in item["options"]:
            enc = tok.encode(prompt + option, add_special_tokens=False)
            first = next(k for k, (_, e) in enumerate(enc.offsets) if e > len(prompt))
            seqs.append(([eos] + enc.ids, first + 1))
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k][0]))
    total = [0.0] * len(seqs)
    model.eval()
    for start in range(0, len(order), batch):
        part = order[start:start + batch]
        width = max(len(seqs[k][0]) for k in part)
        ids = torch.full((len(part), width), eos, dtype=torch.long)
        for row, k in enumerate(part):
            ids[row, :len(seqs[k][0])] = torch.tensor(seqs[k][0])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids.cuda()).logits[:, :-1].float()
            logp = logits.gather(-1, ids[:, 1:].cuda().unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)
            del logits
        for row, k in enumerate(part):
            seq, first = seqs[k]
            total[k] = float(logp[row, first - 1:len(seq) - 1].sum())
    out = []
    for n, item in enumerate(items):
        sums = total[4 * n:4 * n + 4]
        per_char = [s / max(len(o), 1) for s, o in zip(sums, item["options"])]
        out.append((max(range(4), key=per_char.__getitem__), max(range(4), key=sums.__getitem__)))
    return out


def replies(model, tok, eos: int, end: int, items: list[dict]) -> tuple[list[str], list[bool]]:
    """Greedy replies in the chat template, shortest prompts batched together."""
    from training import bench, data
    prompts = [data.chat_prompt(messages(i)) for i in items]
    order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))
    said, ended = bench.generate_chat(model, tok, eos, end, [prompts[k] for k in order], max_new=MAX_NEW)
    out, done = [""] * len(items), [False] * len(items)
    for k, s, e in zip(order, said, ended):
        out[k], done[k] = s, e
    return out, done


def numbers_of(text: str) -> list[float]:
    return [float(m.group().replace(",", "")) for m in DIGITS.finditer(text)]


def results(given: list[float]) -> set[float]:
    """Every sum, difference, product and quotient of two of the numbers."""
    out = set()
    for i, a in enumerate(given):
        for j, b in enumerate(given):
            if i != j:
                out |= {a + b, a - b, a * b} | ({a / b} if b else set())
    return out


def score(item: dict, reply: str) -> dict:
    from training import bench
    row = {"set": item["set"], "id": item["id"], "lang": item["lang"], "reply": reply}
    if item.get("value") is not None:
        said = first_number(item["lang"], reply)
        row["number"] = said is not None and math.isclose(said, item["value"])
    if item["set"] == "svamp":
        row["type"] = item["type"]
        row["said"] = said is not None
        given = numbers_of(f"{item['text']} {item['question']}")
        row["copied"] = said is not None and any(math.isclose(said, g) for g in given)
        row["computed"] = (said is not None and not row["copied"]
                           and any(math.isclose(said, r) for r in results(given)))
    else:
        right = item["options"][item["right"]]
        others = [o for k, o in enumerate(item["options"]) if k != item["right"]]
        row["open"] = bench.runner().passed(reply, [right], others, item["question"])
    return row


def totals(rows: list[dict]) -> dict:
    def share(rs: list[dict], key: str) -> dict:
        rs = [r for r in rs if key in r]
        return {"passed": sum(bool(r[key]) for r in rs), "total": len(rs)}
    sv = [r for r in rows if r["set"] == "svamp"]
    out = {"svamp": share(sv, "number"), "svamp_said": share(sv, "said"), "svamp_copied": share(sv, "copied"),
           "svamp_computed": share(sv, "computed"), "svamp_by_type": {}, "belebele": {}}
    for kind in sorted({r["type"] for r in rows if r["set"] == "svamp"}):
        out["svamp_by_type"][kind] = share([r for r in rows if r.get("type") == kind], "number")
    for lang in CODES:
        b = [r for r in rows if r["set"] == "belebele" and r["lang"] == lang]
        out["belebele"][lang] = {key: share(b, key) for key in ("open", "number", "choice", "choice_sum")}
    out["ended"] = share(rows, "ended")
    return out


def ask(run: str, checkpoints: Path, weights: str = "final") -> dict:
    from training.model import load_model
    from training import data, tokenizer
    from training.common import END
    info = read_json(folder(run) / "run.json")
    tok = tokenizer.load(info["tokenizer"]["name"])
    eos, end = data.eos_id(tok), tok.token_to_id(END)
    model = load_model(checkpoints / run / weights).cuda()
    items = svamp() + belebele()
    said, ended = replies(model, tok, eos, end, items)
    picked = choices(model, tok, eos, [i for i in items if i["set"] == "belebele"])
    rows, at = [], 0
    for item, reply, e in zip(items, said, ended):
        row = score(item, reply)
        row["ended"] = e
        if item["set"] == "belebele":
            by_char, by_sum = picked[at]
            at += 1
            row["choice"], row["choice_sum"] = by_char == item["right"], by_sum == item["right"]
        rows.append(row)
    out = folder(run) / "eval" / f"d{info['dataset']['version']}"
    suffix = "" if weights == "final" else f"_{weights}"
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / f"human_chat{suffix}.jsonl.gz", "wt", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    summary_path = out / "summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    summary[f"human_chat{suffix}"] = found = totals(rows)
    write_json(summary_path, summary)
    b = found["belebele"]
    print(f"{run}: svamp {found['svamp']['passed']}/{found['svamp']['total']}; belebele open "
          + " ".join(f"{k} {v['open']['passed']}" for k, v in b.items()) + "; choice "
          + " ".join(f"{k} {v['choice']['passed']}" for k, v in b.items()) + f" of {b['en']['choice']['total']}", flush=True)
    return found


# ------------------------------------------------------------------ the table

def baselines() -> dict:
    """What a reply that copies a number of the text, or says the most
    common answer every time, would score on SVAMP."""
    from collections import Counter
    out = {}
    s = svamp()
    for name, pick in (("first", 0), ("last", -1)):
        hits = 0
        for item in s:
            numbers = numbers_of(item["text"])
            hits += bool(numbers) and math.isclose(numbers[pick], item["value"])
        out[f"svamp_{name}"] = hits
    out["svamp_common"], out["svamp_common_hits"] = Counter(i["value"] for i in s).most_common(1)[0]
    return out


@cache
def corpus_words(lang: str, rev: str = VOCAB_REV) -> frozenset[str]:
    """The words of the train text at `rev` (by default the release runs',
    datasets 0.17.0), lower case."""
    import subprocess
    text = subprocess.run(["git", "show", f"{rev}:datasets/{lang}/train.txt"], cwd=HERE.parent,
                          capture_output=True, check=True).stdout.decode("utf-8")
    return frozenset(w.lower() for w in WORD.findall(text))


def item_words(item: dict) -> list[str]:
    return [w.lower() for w in WORD.findall(f"{item['text']} {item['question']}")]


def coverage(item: dict, rev: str = VOCAB_REV) -> float:
    """The share of an item's words (text and question) that the train text at `rev` has."""
    words = item_words(item)
    return sum(w in corpus_words(item["lang"], rev) for w in words) / max(len(words), 1)


def vocabulary_rows() -> list[dict]:
    """For each datasets version of `VOCAB`, the share of the sources'
    words its train text has: a problem's or passage's words on average,
    SVAMP's problems with at least `KNOWN` of them, and the share of the
    distinct words."""
    out = []
    for version, rev in VOCAB.items():
        row = {"version": version, "svamp": statistics.fmean(coverage(i, rev) for i in svamp()),
               "svamp_known": sum(coverage(i, rev) >= KNOWN for i in svamp()), "belebele": {}, "distinct": {}}
        for lang in CODES:
            items = [i for i in belebele() if i["lang"] == lang]
            row["belebele"][lang] = statistics.fmean(coverage(i, rev) for i in items)
            distinct = {w for i in items for w in item_words(i)}
            row["distinct"][lang] = len(distinct & corpus_words(lang, rev)) / len(distinct)
        distinct = {w for i in svamp() for w in item_words(i)}
        row["distinct"]["svamp"] = len(distinct & corpus_words("en", rev)) / len(distinct)
        out.append(row)
    return out


@cache
def known() -> frozenset[str]:
    """SVAMP's problems whose words the corpus mostly has (`KNOWN`)."""
    return frozenset(i["id"] for i in svamp() if coverage(i) >= KNOWN)


def rows_of(run: str) -> list[dict]:
    version = read_json(folder(run) / "run.json")["dataset"]["version"]
    with gzip.open(folder(run) / "eval" / f"d{version}" / "human_chat.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def svamp_parts(run: str) -> dict:
    """A run's SVAMP answers right on the problems whose words the corpus
    has, and the right answers its replies would get shuffled across the
    problems (each value the times it is said times the problems it
    answers, over the problems): what saying small numbers often scores
    alone."""
    from collections import Counter
    rows = [r for r in rows_of(run) if r["set"] == "svamp"]
    value = {i["id"]: i["value"] for i in svamp()}
    said = Counter(first_number("en", r["reply"]) for r in rows)
    answers = Counter(value[r["id"]] for r in rows)
    return {"known": sum(r["number"] for r in rows if r["id"] in known()),
            "shuffled": sum(n * answers[v] for v, n in said.items() if v is not None) / len(rows)}


def found(run: str, key: str = "human_chat", arch: str | None = None) -> dict | None:
    """The run's totals, if it was asked, and has the architecture `arch` where one is given."""
    info = folder(run) / "run.json"
    if not info.exists():
        return None
    info = read_json(info)
    if arch is not None and info["config"]["model"].get("arch") != arch:
        return None
    path = folder(run) / "eval" / f"d{info['dataset']['version']}" / "summary.json"
    return read_json(path).get(key) if path.exists() else None


def cell(values: list[float], digits: int = 1) -> str:
    if not values:
        return "–"
    mean = statistics.fmean(values)
    if len(values) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ({'/'.join(f'{v:.0f}' for v in values)})"


def table() -> str:
    """The comparison as markdown, into `REPORT`."""
    langs = list(CODES)
    groups, parts, away = [], {}, []
    for name, pattern, seeds, *arch in GROUPS:
        arch = arch[0] if arch else None
        runs = [pattern.format(s) for s in seeds if found(pattern.format(s), arch=arch)]
        if runs:
            groups.append((name, [found(r) for r in runs]))
            parts[name] = [svamp_parts(r) for r in runs]
            if any(folder(r) != RUNS / r for r in runs):
                away.append(name)
    mean_svamp = statistics.fmean(coverage(i) for i in svamp())
    b = baselines()
    n = groups[0][1][0]["belebele"]["en"]["choice"]["total"] if groups else 0
    spread = 100 * 2 * math.sqrt(0.25 * 0.75 / (4 * n)) if n else 0
    out = [
        "# The chat models on text written by people (generated by human.py)",
        "",
        "`python -m training.skills_over_text.human table`. Every model asked in the chat template, "
        "greedily, its final weights; a cell is the mean over seeds, each seed in brackets. "
        f"Belebele: {n} of its 900 questions in each language (the rest do not fit 512 tokens); "
        "SVAMP: 1,000 problems in English. The sources and the scoring are in the module's docstring.",
        "",
        "## Right answers",
        "",
        "| models | seeds | SVAMP, of 1,000 | Belebele number, of 19: " + " / ".join(langs)
        + f" | Belebele open, of {n}: " + " / ".join(langs)
        + " | Belebele choice, %: " + " / ".join(langs) + " | choice, all four, % |",
        "|---|---:|---:|---|---|---|---:|",
    ]
    for name, got in groups:
        sv = cell([g["svamp"]["passed"] for g in got])
        num = " / ".join(cell([g["belebele"][lang]["number"]["passed"] for g in got]) for lang in langs)
        opn = " / ".join(cell([g["belebele"][lang]["open"]["passed"] for g in got]) for lang in langs)
        cho = " / ".join(f"{statistics.fmean(100 * g['belebele'][lang]['choice']['passed'] / g['belebele'][lang]['choice']['total'] for g in got):.1f}"
                         for lang in langs)
        pooled = cell([100 * sum(g["belebele"][lang]["choice"]["passed"] for lang in langs)
                       / sum(g["belebele"][lang]["choice"]["total"] for lang in langs) for g in got])
        out.append(f"| {name} | {len(got)} | {sv} | {num} | {opn} | {cho} | {pooled} |")
    out += [
        "",
        f"Chance in the choice is 25%; two standard deviations of chance over the four languages' "
        f"{4 * n:,} questions are ±{spread:.1f} points. On SVAMP a reply that copies the text's first "
        f"number answers {b['svamp_first']} problems, its last {b['svamp_last']}, and one that says "
        f"{b['svamp_common']:.0f} every time {b['svamp_common_hits']}.",
    ]
    if away:
        out += ["", "Not in training/runs, and read from outside it with `table --runs`: "
                + "; ".join(away) + ". Runs of another architecture there share their ids."]
    out += [
        "",
        "## SVAMP: what the reply's first number is",
        "",
        f"Of the 1,000 problems. The last two columns: the answer on the {len(known())} problems at least "
        f"{KNOWN:.0%} of whose words the train text of datasets 0.17.0 has (it has {mean_svamp:.0%} of a "
        "problem's words on average), and the right answers the same replies would get shuffled across the problems.",
        "",
        "| models | a number | one of the problem's numbers | a sum, difference, product or quotient of two of them, "
        "not one of them | the answer | the answer, words known | replies shuffled |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, got in groups:
        out.append(f"| {name} | " + " | ".join(cell([g[k]["passed"] for g in got]) for k in
                                              ("svamp_said", "svamp_copied", "svamp_computed", "svamp"))
                   + f" | {cell([p['known'] for p in parts[name]])} | {cell([p['shuffled'] for p in parts[name]])} |")
    out += ["", "## The sources' words in the train text", "",
            "The share of an item's words (passage or problem, and question) that a datasets version's "
            f"train text has, on average; SVAMP's problems with at least {KNOWN:.0%} of them; and the share "
            "of the source's distinct words.", "",
            "| datasets | SVAMP | SVAMP, problems known | Belebele: " + " / ".join(langs)
            + " | distinct, SVAMP | distinct, Belebele: " + " / ".join(langs) + " |",
            "|---|---:|---:|---|---:|---|"]
    for v in vocabulary_rows():
        out.append(f"| {v['version']} | {100 * v['svamp']:.1f}% | {v['svamp_known']} | "
                   + " / ".join(f"{100 * v['belebele'][lang]:.1f}" for lang in langs)
                   + f" | {100 * v['distinct']['svamp']:.1f}% | "
                   + " / ".join(f"{100 * v['distinct'][lang]:.1f}" for lang in langs) + " |")
    kinds = list(groups[0][1][0]["svamp_by_type"]) if groups else []
    out += ["", "## SVAMP by operation", "",
            "| models | " + " | ".join(f"{k}, of {groups[0][1][0]['svamp_by_type'][k]['total']}" for k in kinds) + " |",
            "|---|" + "---:|" * len(kinds)]
    for name, got in groups:
        out.append(f"| {name} | " + " | ".join(cell([g["svamp_by_type"][k]["passed"] for g in got]) for k in kinds)
                   + " |")
    text = "\n".join(out) + "\n"
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    return text


def main() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download the sources and check them")
    a_ask = sub.add_parser("ask", help="ask runs' models every item")
    a_ask.add_argument("runs", nargs="+")
    a_ask.add_argument("--checkpoints", type=Path, default=CHECKPOINTS,
                       help="the folder of the runs' weights (default training/checkpoints)")
    a_ask.add_argument("--weights", default="final", choices=("final", "best"))
    a_table = sub.add_parser("table", help="the comparison, as markdown")
    for p in (a_ask, a_table):
        p.add_argument("--runs", dest="elsewhere", type=Path, action="append", default=[],
                       help="a folder of runs not in training/runs, looked in first (ask writes there)")
    a = ap.parse_args()
    ELSEWHERE.extend(getattr(a, "elsewhere", []))
    if a.command == "fetch":
        fetch()
    elif a.command == "ask":
        for run in a.runs:
            ask(run, a.checkpoints, a.weights)
    else:
        print(table(), end="")


if __name__ == "__main__":
    main()
