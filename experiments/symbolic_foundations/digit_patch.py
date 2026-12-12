"""Tokenizer patch experiment: stop digits sticking together inside BPE
tokens, without retraining the tokenizer or changing its vocabulary.

    python -m experiments.symbolic_foundations.digit_patch

The corpus BPE (training/tokenizers/bpe8k-d0.1.0) merges digit pairs:
`1234567890` encodes as `12|45|6|7|8|9|0`, and byte values merge too
(`104` -> `10|4`). The patch removes exactly those merges whose result
would contain more than one ASCII digit; every other merge, token and
id stays identical, so a model comparing the two tokenizers differs
only in digit tokenisation. A space before a digit still merges
(`" 2"` is one token), one-digit tokens stay, and words are untouched.

Digit counting is over ASCII `0-9` in the byte-level alphabet strings:
byte-level characters like `²` (byte 0xB2) satisfy str.isdigit() but
are not digits and must not be filtered.

Output: tokenizers/bpe8k-nodigitmerge/tokenizer.json (+ meta.json) and
results/tokenizer_patch.json with probe pieces and token inflation on
NSM and symbolic samples.

Data: DATA.md section 6. Verify: VERIFY.md step 5. Results: REPORT.md section 10.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer

from experiments.symbolic_foundations.cases import CASES, make_record

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "training" / "tokenizers" / "bpe8k-d0.1.0" / "tokenizer.json"
OUT = HERE / "tokenizers" / "bpe8k-nodigitmerge"
DIGITS = set("0123456789")

SAMPLES = {
    "packed digits": "1234567890",
    "spaced digits": "1 2 3 4 5 6 7 8 9 0",
    "byte values": "104, 105, 232, 240",
    "large product": "12*34=408",
    "year and counts": "In 2026 there were 104 items and 7 boxes.",
    "ukrainian words": "Київ і Львів: 12 вулиць",
    "english words": "The quick brown fox jumps over 13 lazy dogs",
}


def ndigits(token: str) -> int:
    return sum(c in DIGITS for c in token)


def patched(src: Path, dst_dir: Path) -> dict:
    data = json.loads(src.read_text(encoding="utf-8"))
    merges = data["model"]["merges"]
    kept, dropped = [], []
    for pair in merges:
        a, b = pair
        (dropped if ndigits(a + b) > 1 else kept).append(pair)
    data["model"]["merges"] = kept
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "tokenizer.json"
    dst.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    unreachable = [t for t in data["model"]["vocab"] if ndigits(t) > 1]
    return {"src": str(src), "merges_total": len(merges),
            "merges_dropped": len(dropped), "merges_kept": len(kept),
            "vocab_tokens_over_1_digit": len(unreachable),
            "dropped_examples": dropped[:10]}


def probes(orig: Tokenizer, pat: Tokenizer) -> dict:
    out = {}
    for name, text in SAMPLES.items():
        o = orig.encode(text).ids
        p = pat.encode(text).ids
        out[name] = {"text": text,
                     "orig_tokens": len(o), "patched_tokens": len(p),
                     "orig_pieces": [orig.decode([i]) for i in o],
                     "patched_pieces": [pat.decode([i]) for i in p]}
        print(f"{name:20} orig {len(o):3} patched {len(p):3}  "
              f"{[pat.decode([i]) for i in p]}")
    return out


def inflation(orig: Tokenizer, pat: Tokenizer) -> dict:
    rng = random.Random(0)
    train_text = (ROOT / "datasets" / "en" / "train.txt").read_text(encoding="utf-8")
    nsm = [r for r in train_text.split("\n\n") if r.strip()]
    rng.shuffle(nsm)
    nsm = nsm[:2000]
    sym = [make_record(case, "en", "md", i, "train").text()
           for i in range(30) for case in CASES]
    out = {}
    for name, texts in (("nsm_en_train2000", nsm), ("symbolic_en", sym)):
        o = sum(len(orig.encode(t).ids) for t in texts)
        p = sum(len(pat.encode(t).ids) for t in texts)
        out[name] = {"records": len(texts), "orig_tokens": o, "patched_tokens": p,
                     "inflation_pct": round(100 * (p - o) / max(1, o), 2)}
        print(name, out[name])
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    stats = patched(SRC, OUT)
    orig = Tokenizer.from_file(str(SRC))
    pat = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    stats["probes"] = probes(orig, pat)
    stats["inflation"] = inflation(orig, pat)
    (OUT / "meta.json").write_text(json.dumps(
        {k: v for k, v in stats.items() if k not in ("probes", "inflation")}, indent=2),
        encoding="utf-8")
    res = HERE / "results" / "tokenizer_patch.json"
    res.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"dropped {stats['merges_dropped']} merges; -> {OUT / 'tokenizer.json'}, {res}")


if __name__ == "__main__":
    main()
