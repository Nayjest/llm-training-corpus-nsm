"""Publish to the Hugging Face Hub, privately: a run's weights, or a version of the datasets.

    python -m training.publish <run> [<run> ...]    # final/ and any best/ to Nayjest/nsm-lm/<run>/
    python -m training.publish --dataset            # datasets/ to Nayjest/nsm-corpus, tagged v<version>

The token is read from training/.env (HF_TOKEN). Where a run's weights
went is written to `runs/<run>/weights.json`: the repository, the folder
and the commit, so the exact files can be fetched again.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.common import CHECKPOINTS, DATASETS, END, EOS, RUNS, load_env, read_json, stats, write_json

MODEL_REPO = "Nayjest/nsm-lm"
DATA_REPO = "Nayjest/nsm-corpus"
MODEL_CARD = """# nsm-lm

Small language models trained on the NSM corpus (llm-training-corpus-nsm).
Each run has final weights in `<run>/final/` and training details in
`<run>/run.json`. When available, `<run>/best/` contains the checkpoint
with the lowest validation loss.

Use `training.model.load_model` from the training repository for both
Qwen3 and Value + Gated Attention. It reads the checkpoint type and uses the matching
local implementation. Run the example from the repository root with its
training dependencies installed and access to this private model repository.
Choose a checkpoint with a chat template. Its generation settings stop
at either `<|end|>` or `<|endoftext|>`.

```python
from transformers import PreTrainedTokenizerFast
from training.model import load_model

repo, folder = "Nayjest/nsm-lm", "<run>/final"
tok = PreTrainedTokenizerFast.from_pretrained(repo, subfolder=folder)
model = load_model(repo, subfolder=folder).eval()
messages = [{"role": "user", "content": "Kate had a cat. She gave it to Tom.\\nWho has the cat?"}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""


def api():
    from huggingface_hub import HfApi
    load_env()
    return HfApi()


def generation_config(folder: Path) -> dict | None:
    """What a published folder needs to stop: where the tokenizer carries
    a chat template, `<|end|>` (its own turn) and `<|endoftext|>` (the
    record) as eos ids; None where it has no template to stop by."""
    tok, cfg = folder / "tokenizer.json", folder / "tokenizer_config.json"
    if not tok.exists() or not cfg.exists():
        return None
    if not (folder / "chat_template.jinja").is_file() and not json.loads(cfg.read_text("utf-8")).get("chat_template"):
        return None
    ids = {t["content"]: t["id"] for t in json.loads(tok.read_text("utf-8")).get("added_tokens", [])}
    if END not in ids or EOS not in ids:
        return None
    return {"eos_token_id": [ids[END], ids[EOS]], "pad_token_id": ids[EOS], "bos_token_id": ids[EOS]}


def publish_run(hf, run: str) -> None:
    root = CHECKPOINTS / run
    if not (root / "final").is_dir():
        raise SystemExit(f"no final weights for {run}")
    # Standalone chat phases only export final weights.
    exports = ["final", "best"] if (root / "best").is_dir() else ["final"]
    hf.create_repo(MODEL_REPO, repo_type="model", private=True, exist_ok=True)
    files = hf.list_repo_files(MODEL_REPO)
    if "README.md" not in files:
        hf.upload_file(path_or_fileobj=MODEL_CARD.encode("utf-8"), path_in_repo="README.md", repo_id=MODEL_REPO,
                       commit_message="README")
    for weights in exports:
        folder = root / weights
        gc = generation_config(folder)
        if gc:
            write_json(folder / "generation_config.json", gc)
        hf.upload_folder(folder_path=folder, path_in_repo=f"{run}/{weights}",
                         repo_id=MODEL_REPO, commit_message=f"{run}: {weights}")
    done = hf.upload_file(path_or_fileobj=str(RUNS / run / "run.json"), path_in_repo=f"{run}/run.json",
                          repo_id=MODEL_REPO, commit_message=f"{run}: run.json")
    revision = done.oid if hasattr(done, "oid") else str(done)
    write_json(RUNS / run / "weights.json", {"repo": MODEL_REPO, "folder": run, "revision": revision,
                                            "files": [*exports, "run.json"], "private": True})
    print(f"{run} → {MODEL_REPO}/{run} @ {revision[:12]}")


def publish_dataset(hf) -> None:
    version = stats()["version"]
    tag = f"v{version}"
    hf.create_repo(DATA_REPO, repo_type="dataset", private=True, exist_ok=True)
    tags = {t.name for t in hf.list_repo_refs(DATA_REPO, repo_type="dataset").tags}
    if tag in tags:
        print(f"{DATA_REPO} has {tag} already")
        return
    hf.upload_folder(folder_path=DATASETS, repo_id=DATA_REPO, repo_type="dataset",
                     commit_message=f"datasets {version}")
    hf.create_tag(DATA_REPO, tag=tag, repo_type="dataset", tag_message=f"datasets {version}")
    print(f"datasets {version} → {DATA_REPO} @ {tag}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--dataset", action="store_true")
    a = ap.parse_args()
    hf = api()
    if a.dataset:
        publish_dataset(hf)
    for run in a.runs:
        if read_json(RUNS / run / "run.json").get("status") != "done":
            raise SystemExit(f"{run} has not finished")
        publish_run(hf, run)


if __name__ == "__main__":
    main()
