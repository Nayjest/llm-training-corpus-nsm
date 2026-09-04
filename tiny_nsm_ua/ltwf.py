"""Розбір NonCircularEnglish-LessonData.txt (Learn These Words First, Bullock).

Файл © David Bullock, без ліцензії — тут він лише як ДОВІДКА: порядок
300 молекул за уроками та їхні англійські означення, на які спирається
LLM, пишучи власні українські. Українські означення — наш новий текст.

Формат рядка:  3-02. {and}. [J is true, {and} K is true.] = These two ... [example]
  {…}        — заголовне слово та його форми
  [frame] =  — рамка вживання, після «=» означення через попередні слова
  [[…]]      — приклади без означення (уроки 1-2: примітиви)

    python tiny_nsm_ua/ltwf.py            # data/NonCircularEnglish-LessonData.txt → ltwf.json
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LINE = re.compile(r"^(\d+)-(\d+)\.\s+(.*)$")
FORMS = re.compile(r"\{([^}]*)\}")


def parse(path: Path) -> list[dict]:
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = LINE.match(raw)
        if not m:
            continue
        lesson, num, body = int(m.group(1)), int(m.group(2)), m.group(3)
        head_part, _, rest = body.partition(". ")
        forms = [f.replace("_", " ").strip() for f in FORMS.findall(head_part)]
        # означення: фрагменти «[frame] = text» до наступної «[»
        defs = re.findall(r"\[([^\[\]]*)\]\s*=\s*([^\[]*)", rest)
        examples = re.findall(r"\[\[([^\]]*)\]\]", rest)
        clean = lambda s: s.replace("{", "").replace("}", "").replace("_", " ").strip()
        out.append({
            "lesson": lesson, "n": num, "id": f"{lesson}-{num:02d}",
            "word": forms[0] if forms else clean(head_part),
            "forms": forms,
            "defs": [{"frame": clean(f), "text": clean(t)} for f, t in defs],
            "examples": [clean(e) for e in examples],
            "kind": "prime" if lesson <= 2 else "molecule",
        })
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "NonCircularEnglish-LessonData.txt"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "ltwf.json"
    entries = parse(src)
    dst.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    primes = sum(e["kind"] == "prime" for e in entries)
    print(f"{len(entries)} статей: {primes} примітивів, {len(entries) - primes} молекул → {dst}")
    for e in entries[61:66]:
        print(f"  {e['id']} {e['word']}: {e['defs'][0]['frame'] if e['defs'] else ''} = "
              f"{e['defs'][0]['text'][:70] if e['defs'] else ''}")


if __name__ == "__main__":
    main()
