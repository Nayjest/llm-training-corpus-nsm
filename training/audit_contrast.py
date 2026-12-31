"""Check exported chat splits, release prompts and paired context limits without a model."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tomllib

from nsm.chat import messages_of, system_lines_for
from nsm.core.contrast import SPLITS
from nsm.core.contrast.read import validate
from nsm.core.contrast.world import Family
from training import check_contrast, common, tokenizer


def claim(owners, key, split):
    if owners.setdefault(key, split) != split:
        raise ValueError(f"{split} overlaps {owners[key]}: {key!r}")


def audit(paths, tok, context):
    groups, prompts, stories = {}, {}, {}
    codes, train, multi = set(), set(), set()
    report = {}
    for split in SPLITS:
        stats = Counter()
        with paths[split].open(encoding="utf-8") as file:
            for item in map(json.loads, file):
                if split == "train":
                    rows = [item]
                    validate(item["code"], item["messages"])
                    Family.from_record(item)
                else:
                    both = check_contrast.inputs(item, tok)
                    stats["pairs"] += 1
                    stats["over_budget"] += int(not check_contrast.fits(both, tok, context))
                    stats["change" if item["changed"] else "same"] += 1
                    rows = [item["left"], item["right"]]
                for row in rows:
                    if row["split"] != split:
                        raise ValueError("wrong file")
                    code = row["code"]
                    codes.add(code)
                    claim(groups, row["family"], split)
                    chat = row["messages"]
                    prompt = chat[0]["content"]
                    story, q = prompt.rsplit("\n", 1)
                    claim(prompts, (code, prompt), split)
                    claim(stories, (code, story), split)
                    if split == "train":
                        for i in range(0, len(chat), 2):
                            question = chat[i]["content"] if i else q
                            key = (code, story, question, chat[i+1]["content"])
                            (train if len(chat) == 2 else multi).add(key)
                    stats["chats"] += 1
        if not stats["chats"] or multi - train:
            raise ValueError(f"empty {split} or missing standalone question")
        report[split] = dict(stats, sha256=common.sha256(paths[split]),
                             families=sum(s == split for s in groups.values()),
                             prompts=sum(s == split for s in prompts.values()))
    # Existing release files have no contrast keys. Compare first user turns
    # regardless of the answer or of a separate system line.
    checked = 0
    for code in sorted(codes):
        system = system_lines_for(code)
        for part in SPLITS:
            for record in common.records(code, part):
                chat = messages_of(record, system)
                if chat:
                    first = next(m["content"] for m in chat if m["role"] == "user")
                    if (code, first) in prompts:
                        claim(prompts, (code, first), part)
                    checked += 1
    return dict(splits=report, release_chats=checked, standalone=len(train), repeated_in_multi=len(multi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/configs/experiments/contrast/l-families.toml"))
    for split in SPLITS:
        parser.add_argument("--"+split, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = tomllib.loads(common.config_path(args.config).read_text("utf-8"))
    version = common.stats()["version"]
    name = tokenizer.for_config(cfg, version)
    result = audit({s: getattr(args, s) for s in SPLITS}, tokenizer.load(name), cfg["model"]["context"])
    result.update(release=version, tokenizer=name, context=cfg["model"]["context"])
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(result)


if __name__ == "__main__":
    main()
