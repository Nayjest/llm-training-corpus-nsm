"""CLI for the lexicon closure check (data model: `model.py`).

A text of layer k may use content words only from layers ≤ k, plus
function words and names. This is the one mechanical check for every
text type in the corpus.

    python -m nsm.lexicon.closure --layer 0 "Хтось хоче щось зробити."
    python -m nsm.lexicon.closure --layer 3 --file text.txt
    python -m nsm.lexicon.closure --audit      # words without a paradigm
    python -m nsm.lexicon.closure --stats
"""

import argparse
import sys
from pathlib import Path

from nsm.lexicon.model import Kind, Lexicon


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("text", nargs="?")
    ap.add_argument("--file")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--audit", action="store_true",
                    help="allowed words without a paradigm")
    ap.add_argument("--stats", action="store_true", help="lexicon composition")
    a = ap.parse_args()

    lex = Lexicon.load()
    if a.stats:
        forms = sum(len(w.forms) for w in lex.words.values())
        for kind in Kind:
            print(f"{kind.value:6} {len(lex.of_kind(kind)):4}")
        print(f"phrase {len(lex.phrases):4}\nforms  {forms:4}")
        layers = sorted({w.layer for w in lex.of_kind(Kind.MOLECULE)})
        for l in layers:
            print(f"  layer {l}: {len(lex.at_layer(l))} molecules")
        return
    if a.audit:
        missing = lex.without_forms(a.layer)
        print(f"no paradigm ({len(missing)}): {', '.join(missing)}"
              if missing else "all allowed words have forms")
        return

    if not (a.file or a.text):
        ap.error("give a text: TEXT or --file PATH (also --stats, --audit)")
    text = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    bad = lex.check(text, a.layer)
    print("closed" if not bad else "outside the layer: " + ", ".join(bad))


if __name__ == "__main__":
    main()
