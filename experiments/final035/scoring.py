"""Grade the 0.35.0 study using bench 6 and a separate, fixed access sample."""

from collections import defaultdict
from functools import cache
import gzip
import hashlib
import json
from pathlib import Path

from training import bench, common, data

ACCESS = Path(__file__).with_name("access.json")
ACCESS_SHA = "3297ba4833373790beb6816bba0b167188f42a0dd4db0db1df0d0d7a2903e216"
REPLIES = "answers.json.gz"
BATCH = 128


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _inventory():
    """Choose one unambiguous answer per held prompt, away from access rotation."""
    from training import access_pool

    stats = common.stats()
    if stats["version"] != "0.35.0":
        raise ValueError("expected dataset 0.35.0")
    selected = []
    for lang, info in sorted(stats["languages"].items()):
        # Exclude both the full access training pool and text in the release.
        seen = set(common.dataset_file(lang, "train.txt").splitlines())
        held = defaultdict(set)
        with access_pool.ensure(lang, info["access_pool"]).open(encoding="utf-8") as pool:
            for line in pool:
                part, _, _, op, _, _, text = json.loads(line)
                question, sep, answer = text.partition("\n< ")
                if part == "train":
                    seen.add(question)
                elif sep and question.startswith("> ") and "\n" not in question + answer:
                    held[question].add((op, answer))
        groups = defaultdict(list)
        for question, solutions in held.items():
            if question not in seen and len(solutions) == 1:
                op, answer = next(iter(solutions))
                key = (op, answer if op == "verify" else "")
                groups[key].append(dict(lang=lang, op=op, question=question[2:], gold=answer))

        # In each language give unknown, affirmative and negative an equal
        # number of chances. Sample by hash to avoid source-order effects.
        checks = [k for k in sorted(groups) if k[0] == "verify"]
        if len(checks) != 2:
            raise ValueError(f"{lang}: expected binary verification")
        for key, n in [(("multiply", ""), 16), (("unknown", ""), 16),
                       (checks[0], 16), (checks[1], 16),
                       (("recognize", ""), 6), (("complete", ""), 10)]:
            if len(groups[key]) < n:
                raise ValueError(f"{lang}: too few held {key} questions")
            selected.extend(sorted(groups[key], key=_digest)[:n])
    return selected


def write_inventory(path=ACCESS):
    """Run locally and ship the resulting access.json beside this module."""
    rows = _inventory()
    if _digest(rows) != ACCESS_SHA:
        raise ValueError("access sample has changed")
    Path(path).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return ACCESS_SHA

@cache
def _cases():
    items = bench.items()
    b = bench.runner()
    release = common.read_json(b.HERE / "versions.json")["6.0.0"]
    # Same grading sections as bench.test_run.Versions, ignoring CRLF.
    source = (b.HERE / "run.py").read_text(encoding="utf-8")
    rules = "".join(source[source.index(start):source.index(end)] for start, end in [
        ("WORD =", "def load_cases"), ("@lru_cache", "def marked"),
        ("def flat", "def check("), ("def answer_text", "def ask(")])
    if (b.VERSION != "6.0.0" or len(items) != 2098 or _digest(items) != release["items_sha256"]
            or hashlib.sha256(rules.encode()).hexdigest() != release["grader_sha256"]):
        raise ValueError("expected bench 6.0.0 checks and grading rules")
    prompts = [data.chat_prompt(bench.chat_messages(i)) for i in items]
    return items, prompts


def _prompts(access):
    if _digest(access) != ACCESS_SHA:
        raise ValueError("unexpected access sample")
    _, prompts = _cases()
    return prompts + [data.chat_prompt([dict(role="user", content=i["question"])]) for i in access]


def _grade(packet):
    items, _ = _cases()
    access, answers, ended = packet["access"], packet["answers"], packet["ended"]
    n = len(items)
    if len(answers) != n + len(access) or len(ended) != len(answers):
        raise ValueError("incomplete replies")
    if any(type(x) is not bool for x in ended) or any(type(a) is not str for a in answers):
        raise ValueError("invalid replies")
    totals = bench.totals(bench.score(items, answers[:n], ended[:n]))
    diagnostics = {f"bench_{k}": totals["by_skill"][k] for k in ("count", "unknown", "access", "belief", "logic")}
    for name, ops in (("multiply", {"multiply"}), ("unknown", {"unknown"}),
                      ("verify", {"verify"}), ("concepts", {"recognize", "complete"})):
        hits = [a.strip() == i["gold"] for i, a in zip(access, answers[n:], strict=True) if i["op"] in ops]
        diagnostics[f"access_{name}"] = dict(passed=sum(hits), total=len(hits))
    return dict(bench_version=totals["bench_version"], **totals["all"], ended=sum(ended[:n]),
                diagnostics=diagnostics, prompts_sha256=packet["prompts_sha256"], access_sha256=ACCESS_SHA)


def score(model, tok, eos, out):
    """Use production greedy chat and grade only the 2098 main checks in passed."""
    access = common.read_json(ACCESS) if ACCESS.exists() else _inventory()
    prompts = _prompts(access)
    end = tok.token_to_id(common.END)
    if end is None or end == eos:
        raise ValueError("expected distinct chat end and EOS tokens")
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        answers, ended = bench.generate_chat(model, tok, eos, end, prompts, batch=BATCH)
    finally:
        for module, mode in modes:
            module.training = mode
    packet = dict(access=access, prompts_sha256=_digest(prompts), answers=answers, ended=ended)
    result = _grade(packet)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / REPLIES, "wt", encoding="utf-8") as file:
        json.dump(packet, file, ensure_ascii=False)
    return result


def verify(out):
    """Regrade with the same code and bench release, no model or datasets."""
    with gzip.open(Path(out) / REPLIES, "rt", encoding="utf-8") as file:
        packet = json.load(file)
    if packet["prompts_sha256"] != _digest(_prompts(packet["access"])):
        raise ValueError("chat prompts have changed")
    return _grade(packet)
