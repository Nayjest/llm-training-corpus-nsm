"""How the corpus's own BPE tokenizer treats digit and letter sequences.

    python -m experiments.symbolic_foundations.probe_tokenizer
    python -m experiments.symbolic_foundations.probe_tokenizer --tokenizer bpe8k-nonames-d0.1.0

Answers experiment question 1 with the tokenizer the trained models in
`training/` actually use (byte-level BPE, so the text encoding is UTF-8
and latin-1 appears only as byte values 0-255 inside UTF-8 text): does a
sequence stick together into multi-digit tokens, and how much of it fits
the 512-token context the configs train with?

Data: DATA.md section 6. Verify: VERIFY.md step 4.
"""

from __future__ import annotations

import argparse
import json
import sys

SAMPLES = {
    "packed digits": "1234567890",
    "spaced digits": "1 2 3 4 5 6 7 8 9 0",
    "comma digits": "1,2,3,4,5,6,7,8,9,0",
    "comma+space digits": "1, 2, 3, 4, 5, 6, 7, 8, 9, 0",
    "newline digits": "1\n2\n3\n4\n5\n6\n7\n8\n9\n0",
    "dash digits": "1 - 2 - 3 - 4 - 5 - 6 - 7 - 8 - 9 - 0",
    "bullet digits": "- 1\n- 2\n- 3\n- 4\n- 5\n- 6\n- 7\n- 8\n- 9\n- 0",
    "arrow spaced digits": "1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 9 -> 0",
    "arrow tight digits": "1->2->3->4->5->6->7->8->9->0",
    "arrow long digits": "1-->2-->3-->4-->5-->6-->7-->8-->9-->0",
    "numbered digits": "1. 1\n2. 2\n3. 3\n4. 4\n5. 5\n6. 6\n7. 7\n8. 8\n9. 9\n10. 0",
    "packed letters": "abcdefghij",
    "spaced letters": "a b c d e f g h i j",
    "ones packed": "1+1+1+1+1+1+1+1",
    "ones spaced": "1 + 1 + 1 + 1 + 1 + 1 + 1 + 1",
    "product packed": "12*34=408",
    "product spaced digits": "1 2 * 3 4 = 4 0 8",
    "ukrainian words": "Київ і Львів",
    "utf8 byte values": "104, 105, 232, 240",
}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", default="bpe8k-d0.1.0")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--out", help="also write the table as JSON here")
    a = ap.parse_args()

    from training.tokenizer import load
    tok = load(a.tokenizer)
    rows = []
    for name, text in SAMPLES.items():
        ids = tok.encode(text).ids
        pieces = [tok.decode([i]) for i in ids]
        rows.append({"sample": name, "text": text, "tokens": len(ids),
                     "utf8_bytes": len(text.encode("utf-8")),
                     "tokens_per_symbol": round(len(ids) / max(1, sum(c.isalnum() for c in text)), 2),
                     "pieces": pieces})
        print(f"{name:22} {len(ids):3} tokens  {pieces}")
    per_digit = len(tok.encode("1 2 3 4 5 6 7 8 9 0").ids) / 10
    fit_prompt = len(tok.encode("Repeat exactly: The digits are ").ids)
    fit = int((a.context - fit_prompt) // (2 * per_digit)) if per_digit else 0
    # a copy record carries the sequence twice (question and answer)
    note = (f"at {per_digit:.1f} tokens per spaced digit, a {a.context}-token context "
            f"holds about {a.context // per_digit:.0f} spaced digits in one line, and a "
            f"copy record (sequence in the question and again in the answer, plus a "
            f"{fit_prompt}-token prompt) about {fit} digits. Packed digits merge "
            f"({rows[0]['pieces']}), so position inside a number is not one token per digit.")
    print(note)
    out = {"tokenizer": a.tokenizer, "context": a.context, "rows": rows, "note": note}
    if a.out:
        from pathlib import Path
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
