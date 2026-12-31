"""Replay and measure just the exported pilot (no need to load release corpora or PyTorch)."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from nsm.core.contrast import SPLITS
from nsm.core.contrast.read import validate
from nsm.core.contrast.world import Family
from training import common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("nsm/out/pilot"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("audit.json"))
    args = parser.parse_args()
    name = "bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits"
    tok = Tokenizer.from_file(str(common.TOKENIZERS/name/"tokenizer.json"))
    owners = {}
    report = dict(tokenizer=name, context=512, response_budget=80)
    baseline = []
    for label in (*SPLITS, "mixed"):
        split = "train" if label == "mixed" else label
        root = args.root/("roles-"+split)
        path = root/("chats.jsonl" if split == "train" else "pairs.jsonl")
        if label == "mixed":
            path = args.root/"roles-mixed.jsonl"
        families, languages = set(), set()
        longest, reply, count = 0, 0, 0
        with path.open(encoding="utf-8") as file:
            for record in map(json.loads, file):
                count += 1
                rows = (record,) if split == "train" else (record["left"], record["right"])
                if split != "train":
                    left, right = rows
                    assert left["family"] == right["family"] and left["code"] == right["code"]
                    assert left["messages"][0] != right["messages"][0]
                    assert (left["messages"][1] != right["messages"][1]) == record["changed"]
                for row in rows:
                    family = Family.from_record(row)
                    code, chat = row["code"], row["messages"]
                    assert family.split == split and family.key[0] == "dependency"
                    validate(code, chat)
                    languages.add(code)
                    families.add(family.id)
                    signature = (code, family.id, row["member"], row["queries"],
                                 [m["content"] for m in chat[1::2]])
                    if label == "train":
                        baseline.append(signature)
                    if label == "mixed":
                        assert signature == baseline[count-1]
                    for key in (family.id, chat[0]["content"], chat[0]["content"].split("\n")[0]):
                        if owners.setdefault(key, split) != split:
                            raise ValueError(f"split leak: {key}")
                    if split == "train":
                        text = "".join(common.ROLE_TOKENS[m["role"]] + "\n" + m["content"]
                                       + common.END + "\n" for m in chat)
                    else:
                        text = (common.ROLE_TOKENS["user"] + "\n" + chat[0]["content"] + common.END
                                + "\n" + common.ROLE_TOKENS["assistant"] + "\n")
                        reply = max(reply, len(tok.encode(chat[1]["content"], add_special_tokens=False).ids))
                    ids = tok.encode(text, add_special_tokens=False).ids
                    assert tok.decode(ids, skip_special_tokens=False) == text
                    longest = max(longest, 1 + len(ids))
        budget = longest + (0 if split == "train" else report["response_budget"])
        assert count and budget <= report["context"] and reply < report["response_budget"]
        if label == "mixed":
            assert count == len(baseline)
        report[label] = dict(rows=count, families=len(families), languages=sorted(languages),
                             max_tokens_including_bos=longest, max_reply=reply, sha256=common.sha256(path))
    text = json.dumps(report, indent=2)
    print(text)
    args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
