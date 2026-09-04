"""CLI перевірки замкненості лексикону (модель даних — `lex.py`).

Текст шару k має право на змістовні слова лише з шарів ≤ k, плюс
службові слова та імена. Це єдина механічна перевірка для всіх типів
текстів у корпусі.

    python nsm_ua/closure.py --layer 0 "Хтось хоче щось зробити."
    python nsm_ua/closure.py --layer 3 --file text.txt
    python nsm_ua/closure.py --audit          # слова без парадигми
    python nsm_ua/closure.py --stats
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
    ap.add_argument("--audit", action="store_true", help="дозволені слова без парадигми")
    ap.add_argument("--stats", action="store_true", help="склад лексикону")
    a = ap.parse_args()

    lex = Lexicon.load()
    if a.stats:
        forms = sum(len(w.forms) for w in lex.words.values())
        for kind in Kind:
            print(f"{kind.value:6} {len(lex.of_kind(kind)):4}")
        print(f"вирази {len(lex.phrases):4}\nформи  {forms:4}")
        layers = sorted({w.layer for w in lex.of_kind(Kind.MOLECULE)})
        for l in layers:
            print(f"  шар {l}: {len(lex.at_layer(l))} молекул")
        return
    if a.audit:
        missing = lex.without_forms(a.layer)
        print(f"без парадигми ({len(missing)}): {', '.join(missing)}"
              if missing else "усі дозволені слова мають форми")
        return

    if not (a.file or a.text):
        ap.error("дайте текст: --text ... або --file шлях (ще є --stats, --audit)")
    text = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    bad = lex.check(text, a.layer)
    print("замкнено" if not bad else "поза шаром: " + ", ".join(bad))


if __name__ == "__main__":
    main()
