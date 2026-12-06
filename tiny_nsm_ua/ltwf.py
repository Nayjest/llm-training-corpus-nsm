"""Parse NonCircularEnglish-LessonData.txt (Learn These Words First, Bullock).

The file is © David Bullock, with no license — here it serves only as a
REFERENCE: the order of the 300 molecules by lesson and their English
definitions, which the LLM leans on while writing its own Ukrainian
ones. The Ukrainian definitions are our own new text.

Line format:  3-02. {and}. [J is true, {and} K is true.] = These two ... [example]
  {…}        — the headword and its forms
  [frame] =  — usage frame; after «=», a definition in earlier words
  [[…]]      — examples without a definition (lessons 1-2: primes)

    python tiny_nsm_ua/ltwf.py   # data/NonCircularEnglish-LessonData.txt → ltwf.json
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
        # definitions: `[frame] = text` fragments up to the next `[`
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
    print(f"{len(entries)} entries: {primes} primes, "
          f"{len(entries) - primes} molecules → {dst}")
    for e in entries[61:66]:
        print(f"  {e['id']} {e['word']}: {e['defs'][0]['frame'] if e['defs'] else ''} = "
              f"{e['defs'][0]['text'][:70] if e['defs'] else ''}")


if __name__ == "__main__":
    main()
