"""Reproducible, language-aligned variations. All cases in a pair share the same draw."""

import os
import random
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from nsm.chat import prompt_of
from nsm.core.realize import Language
from nsm.core.story import Concept, Entity
from training import books, common, data
from training.check_instructions import normalize

ROOT = common.REPO / "bench/books"
LANGS = ("en", "uk", "pl", "es", "de", "fr")
KINDS = ("concept", "apply", "reverse")
SEED = 431
CONTAINERS = ("box", "basket", "bag")
OBJECTS = ("ball", "book", "cup", "pencil")
COLORS = ("red", "green", "blue", "yellow", "black", "white")
WITH_NAMES = {"exit", "observe", "planning", "exception", "debt", "belief"}


@lru_cache(maxsize=6)
def language(lang):
    return Language.load(lang)


def draw(lang, topic, seed, places):
    rng = random.Random(f"book-concepts-v2:{seed}:{topic}")
    g = language(lang)
    values = {}
    if topic in WITH_NAMES:
        if topic != "planning":
            values["woman"] = rng.choice([n for n in g.names if n["gender"] == "f"])["name"]
        if topic in ("planning", "debt", "belief"):
            man = rng.choice([n for n in g.names if n["gender"] == "m"])
            values.update(man=man["name"], man_gen=man["gen"], man_dat=man["dat"])
    if topic == "planning":
        total = rng.randint(5, 10)
        need = rng.randint(2, total - 1)
        low = rng.randint(1, total - need)
        high = rng.randint(total - need + 1, total)
        values.update(total=total, need=need, low=low, high=high)
    if topic == "majority":
        votes = rng.choice((7, 9, 11, 13, 15))
        minority = rng.randint(2, votes // 2)
        values.update(votes=votes, against=minority, for_count=votes - minority)
    if topic == "exception":
        key = rng.choice(CONTAINERS)
        c = Entity("c", Concept.CONTAINER, object=key)
        values.update(container_id=key, container=g.noun(c, "nom", bare=True),
                      container_obj=g.noun(c, "obj", bare=True), container_def=g.noun(c, "nom"),
                      container_obj_def=g.noun(c, "obj"))
    if topic == "map":
        a, b = rng.sample(range(len(places)), 2)
        values.update(a=places[a], b=places[b], map_indices=[a, b])
    if topic == "reversal":
        key = rng.choice(OBJECTS)
        x, y = rng.sample(COLORS, 2)
        left = Entity("l", Concept.THING, object=key, trait=x, alike=True)
        right = Entity("r", Concept.THING, object=key, trait=y, alike=True)
        values.update(object_id=key, colors=[x, y], left=g.noun(left, "nom", known=False),
                      right=g.noun(right, "nom", known=False), target=g.noun(left, "nom"))
    return values


@dataclass(frozen=True)
class Item:
    lang: str
    topic: str
    kind: str
    question: str
    correct: str
    other: str
    case_id: int
    provenance: dict
    instruction: str

    def prompt(self, gold: str, layout: str = "chat") -> str:
        a, b = (self.correct, self.other) if gold == "A" else (self.other, self.correct)
        content = f"A. {a}\nB. {b}\n{self.question}\n{self.instruction}"
        messages = [{"role": "user", "content": content}]
        return prompt_of(messages) if layout == "corpus" else data.chat_prompt(messages)


def fields(path: Path):
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = line.split("\t")
        if any(not x or x.strip() != x or any(t in x for t in common.SPECIALS) for x in row):
            raise ValueError(f"{path}:{n}: empty field, outer whitespace or template token")
        yield row


def load(root: Path = ROOT, langs=LANGS, seed=SEED):
    sources = {}
    for topic, key, anchor, base, title, author, original, motivation, book in fields(root / "sources.tsv"):
        doc, _, index = key.rpartition(":")
        if topic in sources or not doc or not index.isdigit() or original not in LANGS:
            raise ValueError(f"duplicate topic or invalid chunk for {topic}")
        sources[topic] = dict(base=int(base), title=title, author=author, language=original,
                              book_id=book, document_id=doc, reference_chunk=key,
                              anchor=anchor, connection=motivation)
    if sorted(s["base"] for s in sources.values()) != list(range(1, 65, 4)):
        raise ValueError("missing or duplicate original case numbers")
    places = {lang: names for lang, *names in fields(root / "landmarks.tsv")}
    instructions = dict(fields(root / "instructions.tsv"))
    items = []
    for lang in langs:
        if lang not in LANGS or lang not in instructions or len(set(places.get(lang, ()))) != 8:
            raise ValueError(f"{lang}: missing instructions or map labels")
        seen, questions = set(), set()
        for topic, kind, *parts in fields(root / f"{lang}.tsv"):
            if (topic, kind) in seen or topic not in sources or kind not in ("concept", "pair"):
                raise ValueError(f"{lang}/{topic}/{kind}: unknown or duplicate row")
            seen.add((topic, kind))
            params = draw(lang, topic, seed, places[lang]) if kind == "pair" else {}
            if kind == "pair":
                q, changed, a, b = [v.format(**params) for v in parts]
                cases = [("apply", q, a, b), ("reverse", changed, b, a)]
            else:
                q, a, b = parts
                cases = [(kind, q, a, b)]
            for label, text, good, foil in cases:
                if text in questions or normalize(good) == normalize(foil) or not text.endswith("?"):
                    raise ValueError(f"{lang}/{topic}/{label}: repeated question, missing ? or equal options")
                questions.add(text)
                case_id = sources[topic]["base"] + KINDS.index(label) + 1
                provenance = dict(source=sources[topic], origin="authored analogy" if kind == "pair" else "authored principle",
                                  case_seed=seed, parameters=params, names_from=(
                                      f"nsm/langs/{lang}/names.yaml" if "woman" in params or "man" in params else None))
                items.append(Item(lang, topic, label, text, good, foil, case_id, provenance, instructions[lang]))
        expected = {(k, t) for k in sources for t in ("concept", "pair")
                    if t == "pair" or k not in ("exit", "exception", "map")}
        if seen != expected:
            raise ValueError(f"{lang}: incomplete translation or retired question")
    return sources, items


def check(sources, items, datasets=common.DATASETS):
    """Check verbatim questions in same-language training files and anchors in eligible text."""
    root = Path(os.environ.get("NSM_BOOKS_ROOT", common.REPO / "civilization_books")).resolve()
    todo = dict(sources)
    questions = defaultdict(list)
    for item in items:
        questions[item.lang].append(" ".join(item.question.split()).casefold())

    def scan(lang, path):
        text = " ".join(path.read_text(encoding="utf-8-sig").split())
        folded = text.casefold()
        for question in questions[lang]:
            if question in folded:
                raise ValueError(f"{path}: training overlap with {question}")
        return text

    for lang in list(questions):
        scan(lang, datasets / lang / "train.txt")
    stats = datasets / "stats.json"
    supplement = common.read_json(stats).get("book_supplement") if stats.exists() else None
    names = common.training_manifests(root, {"supplement": supplement})
    for row in (r for name in names for r in common.read_jsonl(root / name)):
        if not row["selected_for_training"] or row["training_eligibility"] != "eligible":
            raise ValueError(f"ineligible source {row['document_id']}")
        path = books.inside(root, row["clean_path"])
        if common.sha256(path) != row["clean_sha256"]:
            raise ValueError(f"{path}: clean_sha256 mismatch")
        text = scan(row["language"], path)
        for topic, source in list(todo.items()):
            if source["document_id"] != row["document_id"]:
                continue
            for name in ("book_id", "title", "author", "language"):
                if source[name] != str(row[name]):
                    raise ValueError(f"{topic}: {name} differs from training manifest")
            if source["anchor"] in text:
                del todo[topic]
    if todo:
        raise ValueError(f"missing sources or anchors: {sorted(todo)}")
