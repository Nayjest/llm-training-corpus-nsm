"""Replay and measure just the exported pilot (no need to load release corpora or PyTorch)."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path

from tokenizers import Tokenizer

from nsm.core.contrast import SPLITS, dependency, equivalent, stream
from nsm.core.contrast.read import validate
from nsm.core.contrast.surface import CODES, words
from nsm.core.contrast.world import Family
from training import common


def balance():
    """Count printed clauses once per independent first-wins question in a full draw."""
    clauses = [p + "_" + rule for p in ("always", "never") for rule in equivalent.RULES]
    reference = None
    for code in CODES:
        counts = {form: Counter() for form in dependency.FORMS}
        families = Counter()
        texts = {k: words(code)[k][0] for k in clauses}
        for batch in islice(stream(code, "dependency", 7), 64):
            form = batch.surface.form
            direct = bool(batch.surface.reading)
            families[form, direct] += 1
            if direct:
                answers = Counter()
                for case in batch.cases:
                    if len(case.turns) != 1 or case.queries[0].kind != "first_wins":
                        continue
                    source = case.story.splitlines()[0]
                    key, = [k for k, text in texts.items() if source.endswith(" " + text)]
                    counts[form][key] += 1
                    answers[case.turns[0][1]] += 1
                assert sorted(answers.values()) == [4, 4]
        assert families == {(f, d): 8 for f in dependency.FORMS for d in (False, True)}
        for counter in counts.values():
            assert counter == {k: 8 for k in clauses}
        if reference is None:
            reference = counts
        assert counts == reference
    return dict(seed=7, languages=sorted(CODES), families_per_language=64,
                induced_per_language=32, explicit_per_language=32,
                first_wins_questions_per_language=reference)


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
    for label in (*SPLITS, "mixed", "equivalent"):
        split = {"mixed": "train", "equivalent": "probe"}.get(label, label)
        root = args.root/("roles-"+split)
        path = root/("chats.jsonl" if split == "train" else "pairs.jsonl")
        if label == "mixed":
            path = args.root/"roles-mixed.jsonl"
        if label == "equivalent":
            path = root/"equivalent.jsonl"
        families, languages = set(), set()
        longest, reply, count = 0, 0, 0
        with path.open(encoding="utf-8") as file:
            for record in map(json.loads, file):
                count += 1
                rows = (record,) if split == "train" else (record["left"], record["right"])
                if split != "train":
                    assert record["axis"].startswith("polarity_") == (label == "equivalent")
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
    report["balance"] = balance()
    text = json.dumps(report, indent=2)
    print(text)
    args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
