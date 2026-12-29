"""Run one standard seeded C training, then score its final checkpoint like the 0.33.0 controls."""
import hashlib
import json
from pathlib import Path
import sys

from training import bench, common

CHAT = "a1d9f41872deebdcbb6f42120ecdf464e9129bcbd7d5f1f66caddcf65dbd200f"
CONCEPTS = "db4090d34b4d9c49d42d8d49ba12b78ffb85164f79c8668bc7790bacaa4d0c5e"
PROMPTS = "f7ae723219c5e0c0f9e90cbb16e8c7427435757fb06ba72fe4a9c3522a3b70a9"
TOKENIZER = "d0d1a98212597dca2dc5ad52a78b24bd0bbfc538721c1537b79e3509409cc896"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def cases():
    from training import data
    items = bench.items()
    prompts = [data.chat_prompt(bench.chat_messages(i)) for i in items]
    concepts = common.read_json(Path(__file__).with_name("access.json"))
    if (len(items), len(concepts), digest(items), digest(concepts), digest(prompts)) != (
            977, 882, CHAT, CONCEPTS, PROMPTS):
        raise ValueError("the benchmark differs from the original 0.33.0 evaluation")
    return items, prompts, concepts


def evaluate(run):
    from tokenizers import Tokenizer
    from training import data
    from training.model import load_model
    meta = common.read_json(run/"run.json")
    if (meta["status"], meta["steps"], meta["chat_steps"], meta["seed"], meta["text_backend"],
            meta["dataset"]["version"], meta["config"]["model"]["arch_version"]) != (
            "done", 29784, 1489, 0, "inductor", "0.33.0", 2):
        raise ValueError("unexpected run")
    path = common.CHECKPOINTS / run.name / "final"
    token_file = common.TOKENIZERS / meta["tokenizer"]["name"] / "tokenizer.json"
    if common.sha256(token_file) != TOKENIZER:
        raise ValueError("unexpected tokenizer")
    tok = Tokenizer.from_file(str(token_file))
    net = load_model(path, local_files_only=True).cuda().eval()
    if net.config.ffn_activation != "gelu":
        raise ValueError("wrong activation")
    items, prompts, concepts = cases()
    out = run / "eval" / "d0.33.0"
    eos, end = data.eos_id(tok), tok.token_to_id(common.END)
    answers, ended = bench.generate_chat(net, tok, eos, end, prompts)
    chat = bench.score(items, answers, ended)
    bench.write(out / "chat.jsonl", chat)
    prompts = [data.chat_prompt([{"role": "user", "content": c["question"]}]) for c in concepts]
    answers, ended = bench.generate_chat(net, tok, eos, end, prompts)
    access = [dict(**c, answer=a.strip(), passed=a.strip() == c["gold"], ended=e)
              for c, a, e in zip(concepts, answers, ended, strict=True)]
    bench.write(out / "access.jsonl", access)
    result = dict(bench_sha256=CHAT, prompts_sha256=PROMPTS, access_sha256=CONCEPTS,
                  weights_sha256=common.sha256(path / "model.safetensors"), tokenizer_sha256=TOKENIZER,
                  run=run.name, chat=bench.totals(chat), access=sum(x["passed"] for x in access))
    common.write_json(out / "scores.json", result)
    print("Chat", result["chat"]["all"]["passed"], "/977, concepts", result["access"], "/882", flush=True)


def main():
    from training import train
    config = Path(sys.argv[1]).stem
    if config not in {f"qwen3-{s}-c-e10" for s in "sml"} or "geglu033" not in sys.argv:
        raise ValueError("unexpected cloud command")
    pattern = f"*_{config}-*-vg2-geglu033_d0.33.0_s0"
    runs = list(common.RUNS.glob(pattern))
    if not runs or common.read_json(runs[0] / "run.json")["status"] != "done":
        train.main()
    run, = common.RUNS.glob(pattern)
    evaluate(run)


if __name__ == "__main__":
    main()
