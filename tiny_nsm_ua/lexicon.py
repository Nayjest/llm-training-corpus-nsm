"""Build the molecule lexicon: an LLM defines words via known layers.

The only step of the whole approach that needs a language model. For
each molecule from `ltwf.json` (in lesson order) the model proposes a
Ukrainian word, its semantic classes, a definition, a short rule and an
example, all using only allowed words; `Lexicon.check` from the `nsm`
package returns the offenders, and the model gets them back as an
error, up to `TRIES` times.

A molecule is appended to `nsm/lexicon/sources/molecules.tsv` in the
column order `nsm.lexicon.build` reads (`MOLECULE_COLUMNS`); a function
word goes to `sources/function.txt`. Every handled LTWF id is recorded
in `done.tsv`, so the run can be stopped and resumed.

A molecule's layer = its LTWF lesson number; primes are layer 0. A
lesson may use only earlier lessons, so the dictionary (`words.yaml`)
is rebuilt before each new lesson and at the end: that is what makes
the new words, with all their forms, allowed.

    python tiny_nsm_ua/lexicon.py --limit 10   # first 10 molecules
    python tiny_nsm_ua/lexicon.py              # all of them, resuming
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import microcore as mc

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))          # to see the nsm package
CORE = ROOT.parent / "nsm" / "lexicon"

from nsm.lexicon.build import MOLECULE_COLUMNS, build  # noqa: E402
from nsm.lexicon.model import Kind, Lexicon, normalize  # noqa: E402

mc.configure(DOT_ENV_FILE=ROOT / ".env", PROMPT_TEMPLATES_PATH=ROOT / "tpl",
             STORAGE_PATH=ROOT / "storage")

MOLECULES = CORE / "sources" / "molecules.tsv"
FUNCTION = CORE / "sources" / "function.txt"
DONE = ROOT / "done.tsv"           # ltwf_id, outcome, word
TRIES = 4


class Rejected(ValueError):
    """The definition did not close within the allotted tries."""


@dataclass(slots=True)
class Entry:
    """A finished word; the molecule fields are named as `MOLECULE_COLUMNS`."""

    word: str
    layer: int
    classes: str = ""        # comma-separated, only classes the lexicon knows
    definition: str = ""
    example: str = ""
    rule: str = ""           # follows «значить» directly, no final full stop
    action: str = ""         # the world action the word names: not the LLM's call
    function: bool = False   # a function word: goes to function.txt instead

    def row(self) -> str:
        clean = lambda s: str(s).replace("\t", " ").replace("\n", " ").strip()
        return "\t".join(clean(getattr(self, column)) for column in MOLECULE_COLUMNS)


def done_ids() -> set[str]:
    if not DONE.exists():
        return set()
    return {line.split("\t")[0]
            for line in DONE.read_text(encoding="utf-8").splitlines()[1:] if line}


def append(path: Path, line: str) -> None:
    """Add a line, even if the file does not end with a newline."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(("\n" if text and not text.endswith("\n") else "") + line + "\n")


def save(entry: Entry | None, ltwf_id: str, known: set[str]) -> str:
    """Write the entry to its source file and mark the id done."""
    if entry is None:
        outcome, word = "none", ""             # an article etc. — no equivalent
    elif entry.word in known:
        outcome, word = "known", entry.word    # the dictionary has it already
    elif entry.function:
        append(FUNCTION, f"{entry.word}  # LTWF {ltwf_id}")
        outcome, word = "function", entry.word
    else:
        append(MOLECULES, entry.row())
        outcome, word = "molecule", entry.word
    if word:
        known.add(word)
    if not DONE.exists():
        append(DONE, "ltwf_id\toutcome\tword")
    append(DONE, f"{ltwf_id}\t{outcome}\t{word}")
    return outcome


def content_words(lex: Lexicon, layer: int) -> list[str]:
    """Allowed content words of a layer — what definitions may use."""
    free = {w.lemma for w in lex.words.values() if w.free}
    return sorted(lex.allowed(layer) - free)


def define(source: dict, lex: Lexicon, layer: int) -> Entry | None:
    """One molecule: ask the model until the definition closes."""
    classes = sorted({c for w in lex.words.values() for c in w.classes})
    prompt = mc.tpl("define.j2", entry=source,
                    allowed=", ".join(content_words(lex, layer - 1)),
                    function=", ".join(w.lemma for w in lex.of_kind(Kind.FUNCTION)),
                    classes=", ".join(classes))
    messages = [mc.UserMsg(prompt)]
    outside: list[str] = []
    for _ in range(TRIES):
        answer = mc.llm(messages, retries=2, file_cache=True)
        try:
            got = answer.parse_json(
                required_fields=["word", "definition", "rule", "example"])
        except mc.BadAIAnswer as e:
            messages += [answer.as_message(),
                         mc.UserMsg(f"Помилка: {e}. Поверни коректний JSON.")]
            continue

        word = normalize(got["word"])
        if got.get("function"):
            return Entry(word, layer, function=True) if word else None

        # the headword may open its own definition and example («Дім — це
        # місце»), but the rule is what «значить» explains it with
        stem = word[:5]
        rule = got["rule"].strip().rstrip(".")
        outside = [w for w in lex.check(f"{got['definition']} {got['example']}",
                                        layer - 1) if not w.startswith(stem)]
        outside += [w for w in lex.check(rule, layer - 1) if w not in outside]
        if not outside:
            raw = got.get("classes") or []
            raw = raw.split(",") if isinstance(raw, str) else raw
            kinds = [c.strip() for c in raw if c.strip() in classes]
            return Entry(word, layer, ", ".join(kinds), got["definition"],
                         got["example"], rule)
        messages += [answer.as_message(), mc.UserMsg(
            f"В означенні, правилі або прикладі є слова поза дозволеним списком: "
            f"{', '.join(outside)}. Перепиши без них (можна лише слова зі списку, "
            f"службові слова та імена). Поверни повний JSON.")]
    raise Rejected(f"{source['id']} {source['word']}: {TRIES} tries, "
                   f"still outside: {outside}")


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
    queue = sorted((e for e in sources if e["id"] not in skip),
                   key=lambda e: e["lesson"])
    if a.limit:
        queue = queue[:a.limit]
    print(f"done {len(skip)}, queued {len(queue)} → {MOLECULES}")

    lesson, dirty = None, False
    lex = Lexicon.load(CORE)
    known = set(lex.words)
    for source in queue:
        if source["lesson"] != lesson and dirty:
            build()                    # the finished lesson becomes allowed
            lex, dirty = Lexicon.load(CORE), False
        lesson = source["lesson"]
        try:
            entry = define(source, lex, layer=lesson)
        except Rejected as err:
            print("✗", err)            # not marked done: retried next run
            continue
        outcome = save(entry, source["id"], known)
        dirty |= outcome in ("molecule", "function")
        shown = entry.definition[:70] if entry and entry.definition else outcome
        print(f"✓ {source['id']} {source['word']} → "
              f"{entry.word if entry else '—'}: {shown}")
    if dirty:
        build()


if __name__ == "__main__":
    main()
