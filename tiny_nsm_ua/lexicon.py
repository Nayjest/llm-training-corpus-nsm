"""Побудова лексикону молекул: LLM означує слова через уже відомі шари.

Єдиний крок усього підходу, де потрібна мовна модель. Для кожної
молекули з `ltwf.json` (у порядку уроків) модель пропонує українське
слово, означення лише через дозволені слова і приклад;
`Lexicon.check` з пакета `nsm` повертає порушників, і модель отримує
їх як помилку до `TRIES` разів. Рядок дописується в
`../nsm/lexicon/sources/molecules.tsv` — файл можна зупиняти й продовжувати.

Шар молекули = номер її уроку LTWF (3..12); примітиви — шар 0.
Після поповнення словника перезберіть словник:
`python -m nsm.lexicon.build`.

    python tiny_nsm_ua/lexicon.py --limit 10   # перші 10 молекул
    python tiny_nsm_ua/lexicon.py              # усі, з продовженням
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import microcore as mc

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))          # щоб бачити пакет nsm
CORE = ROOT.parent / "nsm" / "lexicon"

from nsm.lexicon.model import Kind, Lexicon, normalize  # noqa: E402

mc.configure(DOT_ENV_FILE=ROOT / ".env", PROMPT_TEMPLATES_PATH=ROOT / "tpl",
             STORAGE_PATH=ROOT / "storage")

OUT = CORE / "sources" / "molecules.tsv"
COLUMNS = ("word", "layer", "pos", "kind", "definition", "example", "ltwf_id")
TRIES = 4


class Rejected(ValueError):
    """Означення не замкнулось за відведені спроби."""


@dataclass(slots=True)
class Entry:
    """Готовий рядок лексикону."""

    word: str
    layer: int
    pos: str
    kind: str            # molecule | function
    definition: str
    example: str
    ltwf_id: str

    def row(self) -> str:
        clean = lambda s: s.replace("\t", " ").replace("\n", " ").strip()
        return "\t".join([self.word, str(self.layer), self.pos, self.kind,
                          clean(self.definition), clean(self.example), self.ltwf_id])


def done_ids() -> set[str]:
    if not OUT.exists():
        return set()
    return {line.split("\t")[-1].strip()
            for line in OUT.read_text(encoding="utf-8").splitlines()[1:]}


def content_words(lex: Lexicon, layer: int) -> list[str]:
    """Дозволені змістовні слова шару — те, чим можна означувати."""
    free = {w.lemma for w in lex.words.values() if w.free}
    return sorted(lex.allowed(layer) - free)


def define(source: dict, lex: Lexicon, layer: int) -> Entry | None:
    """Одна молекула: питаємо модель, поки означення не замкнеться."""
    prompt = mc.tpl("define.j2", entry=source,
                    allowed=", ".join(content_words(lex, layer - 1)),
                    function=", ".join(w.lemma for w in lex.of_kind(Kind.FUNCTION)))
    messages = [mc.UserMsg(prompt)]
    outside: list[str] = []
    for _ in range(TRIES):
        answer = mc.llm(messages, retries=2, file_cache=True)
        try:
            got = answer.parse_json(
                required_fields=["word", "pos", "definition", "example"])
        except mc.BadAIAnswer as e:
            messages += [answer.as_message(),
                         mc.UserMsg(f"Помилка: {e}. Поверни коректний JSON.")]
            continue

        word = normalize(got["word"])
        if got.get("function"):
            if not word:
                return None                    # артикль тощо — відповідника нема
            return Entry(word, layer, got["pos"], "function", "", "", source["id"])

        # саме заголовне слово дозволене у власному прикладі
        stem = word[:5]
        outside = [w for w in lex.check(f"{got['definition']} {got['example']}", layer - 1)
                   if not w.startswith(stem)]
        if not outside:
            return Entry(word, layer, got["pos"], "molecule",
                         got["definition"], got["example"], source["id"])
        messages += [answer.as_message(), mc.UserMsg(
            f"В означенні або прикладі є слова поза дозволеним списком: "
            f"{', '.join(outside)}. Перепиши без них (можна лише слова зі списку, "
            f"службові слова та імена). Поверни повний JSON.")]
    raise Rejected(f"{source['id']} {source['word']}: {TRIES} спроби, лишились {outside}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ltwf", default=ROOT / "ltwf.json")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    sources = [e for e in json.loads(Path(a.ltwf).read_text(encoding="utf-8"))
               if e["kind"] == "molecule"]
    skip = done_ids()
    queue = [e for e in sources if e["id"] not in skip]
    if a.limit:
        queue = queue[:a.limit]
    if not OUT.exists():
        OUT.write_text("\t".join(COLUMNS) + "\n", encoding="utf-8")
    print(f"готово {len(skip)}, у черзі {len(queue)} → {OUT}")

    for source in queue:
        lex = Lexicon.load(CORE)      # нові слова одразу стають дозволеними
        try:
            entry = define(source, lex, layer=source["lesson"])
        except Rejected as err:
            print("✗", err)
            continue
        if entry is None:
            print(f"· {source['id']} {source['word']}: відповідника нема")
            continue
        with OUT.open("a", encoding="utf-8") as f:
            f.write(entry.row() + "\n")
        print(f"✓ {source['id']} {source['word']} → {entry.word}: "
              f"{entry.definition[:70] or '(службове)'}")


if __name__ == "__main__":
    main()
