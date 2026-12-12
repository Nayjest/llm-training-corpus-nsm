"""How well the LLM reader reads stories: bAbI and ToMi, as given and retold in other words.

    python graph/meaning_stories.py make BABI_DIR TOMI_DIR   # write out/meaning_stories.jsonl
    python graph/meaning_stories.py --split dev --llm         # read what is not in the cache yet, then score
    python graph/meaning_stories.py --split test --fails 3    # score offline, with three failures per kind

BABI_DIR holds bAbI's English test files (qa1_..._test.txt ...), TOMI_DIR ToMi's
fb_all_test.txt and .trace (from tomi_balanced_story_types.zip); REPORT.md says where
both come from. The questions are those the knowledge answers about places:

    babi 1, 2, 11, 12, 13   where is someone, where is a thing (bAbI tasks 1, 2, 11, 12, 13)
    tomi                    where will A look for O (first order), where does A think B
                            will look (second order), where is O really, where was O at
                            the beginning; with true and false beliefs

Each question is one message: the story up to the question, then the question. It is
told in three styles, written here by templates, not by the reader's LLM:

    original  the dataset's sentences as they are (with a full stop where one is missing)
    retold    each sentence in other words ("Mary headed to the kitchen.", "Aria walked
              into the den.", "Where is Mary now?", "Where was the apple at first?")
    joined    retold, and a person's consecutive actions joined into one sentence,
              with pronouns for people already named ("Mary went to the kitchen and
              then picked the milk up. After that, she ...")

The expected answer is the dataset's. An answer is right when it names the same place,
case, "_" and a leading "the" aside. "templates" is the template reader (KG.hear) on
the same sentences: the score without an LLM.

The stories are split by question: 4 of each bAbI task and 2 of each ToMi kind are
the development split, on which the prompt was tuned; the rest is the test split. The
stories come from the datasets, so this file and its readings are kept under graph/out/
(not committed): out/meaning_stories.jsonl and out/meaning_stories_cache.json.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from babi import stories  # noqa: E402
from kg import KG  # noqa: E402
from meaning import Reader, norm  # noqa: E402
from meaning_eval import cost, read_missing  # noqa: E402
from tomi import kind as tomi_kind  # noqa: E402

OUT = HERE / "out"
EVAL = OUT / "meaning_stories.jsonl"
CACHE = OUT / "meaning_stories_cache.json"
TASKS = {1: "single-supporting-fact", 2: "two-supporting-facts", 11: "basic-coreference",
         12: "conjunction", 13: "compound-coreference"}
TOMI_KINDS = ("memory", "reality", "first order, true belief", "first order, false belief",
              "second order, true belief", "second order, false belief")
STYLES = ("original", "retold", "joined")
PER = {"babi": (4, 12), "tomi": (2, 8)}        # questions per task or kind: dev, test
MAX_SENTENCES = 20                            # longer stories are left out

FEMALE = set("Mary Sandra Julie Abigail Amelia Aria Ava Chloe Elizabeth Ella Hannah Isabella Isla Mia Mila "
             "Olivia Sophia".split())
MALE = set("John Daniel Fred Bill Jeff Aiden Carter Ethan Hunter Jack James Jayden Liam Logan Mason Nathan "
           "Noah Oliver Owen William".split())


# --- what a sentence says ----------------------------------------------------------------

CONNECT = r"(?:(?:Then|After that|Following that|Afterwards|Later),? )?"
PATTERNS = [
    ("go", CONNECT + r"(?P<x>\w+(?: and \w+)?) (?:moved|went|journeyed|travelled|traveled) (?P<back>back )?to the (?P<p>\w+)\.$"),
    ("take", CONNECT + r"(?P<x>\w+) (?:got|took|grabbed|picked up) the (?P<o>\w+)(?: there)?\.$"),
    ("drop", CONNECT + r"(?P<x>\w+) (?:dropped|discarded|left|put down) the (?P<o>\w+)(?: there)?\.$"),
    ("enter", r"(?P<x>\w+) entered the (?P<p>\w+)\.$"),
    ("exit", r"(?P<x>\w+) exited the (?P<p>\w+)\.$"),
    ("in", r"The (?P<o>\w+) is in the (?P<c>\w+)\.$"),
    ("move", r"(?P<x>\w+) moved the (?P<o>\w+) to the (?P<c>\w+)\.$"),
    ("feel", r"(?P<x>\w+) (?P<f>likes|dislikes|loves|hates) the (?P<o>\w+)\.?$"),
    ("where", r"Where is (?P<x>[A-Z]\w+)\?$"),
    ("where-thing", r"Where is the (?P<o>\w+)\?$"),
    ("look", r"Where will (?P<x>\w+) look for the (?P<o>\w+)\?$"),
    ("look2", r"Where does (?P<x>\w+) think that (?P<y>\w+) searches for the (?P<o>\w+)\?$"),
    ("first", r"Where was the (?P<o>\w+) at the beginning\?$"),
    ("really", r"Where is the (?P<o>\w+) really\?$"),
]

# other words for each: the clause after the subject ({pos}: his, her, their), or a whole
# sentence (the ones with no subject of their own)
SAY = {
    "go": ["went to the {p}", "walked over to the {p}", "headed to the {p}", "made {pos} way to the {p}",
           "went off to the {p}"],
    "go-back": ["went back to the {p}", "returned to the {p}", "came back to the {p}"],
    "take": ["picked up the {o}", "took the {o}", "grabbed the {o}", "picked the {o} up", "took hold of the {o}"],
    "drop": ["put down the {o}", "dropped the {o}", "set the {o} down", "let go of the {o}", "put the {o} down"],
    "enter": ["entered the {p}", "walked into the {p}", "went into the {p}", "came into the {p}"],
    "exit": ["exited the {p}", "left the {p}", "walked out of the {p}", "went out of the {p}"],
    "move": ["moved the {o} to the {c}", "put the {o} into the {c}", "moved the {o} over to the {c}",
             "took the {o} and put it in the {c}"],
    "likes": ["likes the {o}", "is fond of the {o}"], "loves": ["loves the {o}", "adores the {o}"],
    "dislikes": ["dislikes the {o}", "does not like the {o}"], "hates": ["hates the {o}", "can't stand the {o}"],
    "in": ["The {o} is in the {c}.", "The {o} is inside the {c}.", "The {o} lies in the {c}."],
    "where": ["Where is {x} now?", "In which room is {x}?", "Where's {x}?", "What room is {x} in at the moment?",
              "Can you tell me where {x} is?"],
    "where-thing": ["Where is the {o} now?", "Where's the {o}?", "In which room is the {o}?",
                    "Where can the {o} be found?", "Where is the {o} at the moment?"],
    "look": ["Where will {x} look for the {o}?", "Where is {x} going to look for the {o}?",
             "Where does {x} think the {o} is?", "Where would {x} search for the {o}?"],
    "look2": ["Where does {x} think that {y} searches for the {o}?", "Where does {x} think {y} will look for the {o}?",
              "Where would {x} expect {y} to look for the {o}?", "In {x}'s opinion, where will {y} look for the {o}?"],
    "first": ["Where was the {o} at the beginning?", "Where was the {o} at first?", "Where was the {o} originally?",
              "Where was the {o} when the story began?"],
    "really": ["Where is the {o} really?", "Where is the {o} actually?", "Where is the {o} right now?",
               "Where is the {o} at the moment?"],
}
THEN = ["Then", "After that,", "Later,", "Next,", "Afterwards,"]
PRONOUN = {"he": "his", "she": "her", "they": "their"}


def parse(sentence: str) -> tuple[str, dict] | None:
    for kind, pat in PATTERNS:
        m = re.match(pat, sentence)
        if m:
            return kind, {k: v for k, v in m.groupdict().items() if v is not None}
    return None


def spaced(word: str) -> str:
    return word.replace("_", " ")


def pronoun(subject: str) -> str | None:
    """he, she or they for a subject, or None when it is not known."""
    if subject.lower() in PRONOUN:
        return subject.lower()
    if " and " in subject:
        return "they"
    return "she" if subject in FEMALE else "he" if subject in MALE else None


class Teller:
    """Retells a story's sentences in other words: one style, one random generator."""

    def __init__(self, style: str, rng: random.Random):
        self.style, self.rng = style, rng

    def clause(self, kind: str, a: dict) -> tuple[str, str] | None:
        """(subject, the rest) of a sentence with a subject, or None."""
        x = a.get("x")
        if x is None or kind not in ("go", "take", "drop", "enter", "exit", "move", "feel"):
            return None
        key = {"go": "go-back" if a.get("back") else "go", "feel": a.get("f")}.get(kind, kind)
        pos = PRONOUN.get(pronoun(x) or "", None)
        options = [o for o in SAY[key] if pos or "{pos}" not in o]
        words = {k: spaced(v) for k, v in a.items()}
        return x, self.rng.choice(options).format(pos=pos, **words)

    def question(self, kind: str, a: dict) -> str:
        return self.rng.choice(SAY[kind]).format(**{k: spaced(v) for k, v in a.items()})

    def tell(self, sentences: list[str], question: str) -> tuple[str, list[str]]:
        """The message, and its sentences (for the template reader)."""
        if self.style == "original":
            told = [s if s.endswith((".", "?", "!")) else s + "." for s in sentences]   # ToMi's "likes" lines
            return " ".join(told + [question]), sentences + [question]
        out, last, joined = [], None, False             # last: whom the sentence before was about
        for s in sentences:
            parsed = parse(s)
            if parsed is None:
                raise ValueError(f"no pattern reads: {s!r}")
            kind, a = parsed
            if kind == "in":
                out.append(self.question("in", a))
                last = None
                continue
            subject, rest = self.clause(kind, a)
            again = last is not None and (subject == last or subject.lower() in PRONOUN)
            connected = s.split(" ")[0] in ("Then", "After", "Following", "Afterwards", "Later")
            if self.style == "joined" and again and not joined:
                out[-1] = out[-1][:-1] + self.rng.choice([" and then ", " and ", ", and then "]) + rest + "."
                joined = True
                continue
            if self.style == "joined" and again and pronoun(last):
                out.append(f"{self.rng.choice(THEN)} {pronoun(last)} {rest}.")
            elif connected:
                out.append(f"{self.rng.choice(THEN)} {subject} {rest}.")
            else:
                out.append(f"{subject[:1].upper() + subject[1:]} {rest}.")
            if subject.lower() not in PRONOUN:
                last = subject
            joined = False
        kind, a = parse(question)
        q = self.question(kind, a)
        return " ".join(out + [q]), out + [q]


# --- the questions ---------------------------------------------------------------------

def questions(text: str):
    """(sentences before it, question, answer) for every question of a file."""
    for story in stories(text):
        told = []
        for line, answer in story:
            if answer is None:
                told.append(line)
            else:
                yield list(told), line, answer


def make(babi_dir: Path, tomi_dir: Path, seed: int = 269) -> list[dict]:
    rng = random.Random(seed)
    rows = []

    def add(source, kind, n, sentences, question, answer):
        dev, _ = PER[source]
        split = "dev" if n < dev else "test"
        for style in STYLES:
            text, lines = Teller(style, random.Random(f"{seed}/{source}/{kind}/{n}/{style}")).tell(sentences, question)
            rows.append({"id": f"{source}-{kind}-{n}-{style}", "split": split, "source": source, "kind": kind,
                         "style": style, "text": text, "lines": lines, "expect": answer})

    for task in TASKS:
        path = next(babi_dir.glob(f"qa{task}_*_test.txt"))
        found = [q for q in questions(path.read_text(encoding="utf-8")) if len(q[0]) <= MAX_SENTENCES]
        for n, (sentences, question, answer) in enumerate(rng.sample(found, sum(PER["babi"]))):
            add("babi", f"babi {task}", n, sentences, question, answer)
    txt = next(tomi_dir.glob("*test.txt"))
    traces = [line.strip().split(",") for line in txt.with_suffix(".trace").read_text(encoding="utf-8").splitlines()]
    by_kind = defaultdict(list)
    for (sentences, question, answer), trace in zip(questions(txt.read_text(encoding="utf-8")), traces):
        by_kind[tomi_kind(trace[-2])].append((sentences, question, answer))
    for kind in TOMI_KINDS:
        for n, (sentences, question, answer) in enumerate(rng.sample(by_kind[kind], sum(PER["tomi"]))):
            add("tomi", kind, n, sentences, question, answer)
    return rows


# --- scoring ---------------------------------------------------------------------------

def same(got: str | None, want: str) -> bool:
    def plain(s):
        s = s.lower().strip().rstrip(".").replace("_", " ")
        return re.sub(r"^the ", "", " ".join(s.split()))
    return got is not None and plain(got) == plain(want)


def templates(kg: KG, lines: list[str]) -> str | None:
    s = kg.story()
    got = None
    for line in lines:
        got = kg.hear(s, line)
    return got


def run(reader: Reader, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        entry = reader.cache.get(norm(r["text"]))
        res = reader.ask(r["text"]) if entry else None
        got = res["answer"] if res else None
        out.append({**r, "asked": entry is not None, "read": bool(entry) and entry.get("meaning") is not None,
                    "valid": bool(res) and res["meaning"] is not None and not res["errors"],
                    "got": got, "right": same(got, r["expect"]), "errors": res["errors"] if res else [],
                    "shown": res["lines"] if res else [], "entry": entry,
                    "template_right": same(templates(reader.kg, r["lines"]), r["expect"])})
    return out


def table(results: list[dict], key: str, order) -> list[str]:
    groups = defaultdict(list)
    for r in results:
        groups[r[key]].append(r)
    pct = lambda n, d: f"{100 * n / d:5.1f}%" if d else "    -"         # noqa: E731
    lines = [f"  {key:27} {'n':>4} {'read':>7} {'valid':>7} {'answered':>9} {'right':>7} {'wrong':>6} {'templates':>10}"]
    for k in [k for k in order if k in groups] + ["all"]:
        g = results if k == "all" else groups[k]
        n = len(g)
        lines.append(f"  {k:27} {n:4} {pct(sum(r['read'] for r in g), n):>7} {pct(sum(r['valid'] for r in g), n):>7} "
                     f"{pct(sum(r['got'] is not None for r in g), n):>9} {pct(sum(r['right'] for r in g), n):>7} "
                     f"{sum(r['got'] is not None and not r['right'] for r in g):6} "
                     f"{pct(sum(r['template_right'] for r in g), n):>10}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("score", "make"), default="score")
    ap.add_argument("dirs", nargs="*", type=Path, help="make: the bAbI and the ToMi directory")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="all")
    ap.add_argument("--llm", action="store_true", help="read with the LLM the messages not in the cache")
    ap.add_argument("--stale", action="store_true", help="with --llm: also read again what an older prompt read")
    ap.add_argument("--jobs", type=int, default=4, help="LLM calls at once")
    ap.add_argument("--fails", type=int, default=0, help="show this many failures per kind")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--price", help="USD per million tokens: input,cached input,output (e.g. 0.10,0.01,0.50)")
    args = ap.parse_args()
    if args.cmd == "make":
        rows = make(*args.dirs)
        OUT.mkdir(exist_ok=True)
        EVAL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} messages -> {EVAL}")
        return
    rows = [json.loads(line) for line in EVAL.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if args.split == "all" or r["split"] == args.split]
    reader = Reader(KG(), offline=not args.llm, cache=args.cache)
    if args.llm:
        read_missing(reader, rows, args.stale, args.jobs)
    t0 = time.perf_counter()
    results = run(reader, rows)
    missing = sum(not r["asked"] for r in results)
    print(f"{args.split}: {len(rows)} messages" + (f"; {missing} not read yet (run with --llm)" if missing else "")
          + f"; answered in {time.perf_counter() - t0:.0f} s")
    for key, order in (("style", STYLES), ("kind", [f"babi {t}" for t in TASKS] + list(TOMI_KINDS))):
        print(f"\nby {key}")
        print("\n".join(table(results, key, order)))
    price = tuple(float(x) for x in args.price.split(",")) if args.price else None
    lines = cost(results, price)
    if lines:
        print("\n" + "\n".join(lines))
    if args.fails:
        print("\nfailures")
        for kind in [f"babi {t}" for t in TASKS] + list(TOMI_KINDS):
            fails = [r for r in results if r["kind"] == kind and r["asked"] and not r["right"]]
            for r in fails[:args.fails]:
                print(f"  [{r['style']}/{kind}] {r['text']}\n      want {r['expect']}, got {r['got']}")
                for e in r["errors"][:3]:
                    print(f"      not read: {e}")
                for line in r["shown"]:
                    print(f"      {line}")


if __name__ == "__main__":
    main()
