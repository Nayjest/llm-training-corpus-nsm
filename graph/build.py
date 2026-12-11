"""Turn the NSM concept cards of nsm/concepts into a semantic graph.

Two layers:

* skeleton (no LLM): primes, areas, cards, which cards a card builds on
  (its molecules) and which primes its explication says.
* statements (LLM, with prompt.md): each explication as reified
  statements, links between them and recognize/infer rules.

    python graph/build.py export               # out/cards.jsonl + out/skeleton/*.jsonl
    python graph/build.py batches --size 10    # out/batches/batch_NNN.txt: prompts to send to an LLM
    python graph/build.py validate             # check out/results/batch_NNN.json
    python graph/build.py merge                # out/graph/{nodes,edges}.jsonl from skeleton + valid results

Answers go to out/results/ under the batch's name (batch_007.txt ->
batch_007.json). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from nsm.concepts import CONTRACTIONS, MOLECULE, WORD, Concepts  # noqa: E402
from nsm.core import yamlio  # noqa: E402

OUT = HERE / "out"
PROMPT = HERE / "prompt.md"

LENSES = {"emotion", "mental", "motive", "perception", "speech", "action", "event", "cause",
          "condition", "time_past", "time_future", "evaluation", "social", "body", "space",
          "existence", "quantity", "similarity", "life", "possession", "kinship"}
LINK_RELS = {"BECAUSE", "IF", "WHEN", "BEFORE", "AFTER", "OR", "LIKE", "THE SAME", "PART"}
RELATED_RELS = {"KIND_OF", "PART_OF", "OPPOSITE", "SIMILAR"}
ROLES = {"subj", "obj", "content", "to", "with", "place", "about"}
MOD_VALUES = {
    "polarity": {"pos", "neg"},
    "modality": {"CAN", "MAYBE", None},
    "degree": {"VERY", "MORE", None},
    "time": {"NOW", "BEFORE", "AFTER", None},
    "duration": {"A LONG TIME", "A SHORT TIME", "FOR SOME TIME", "MOMENT", None},
    "place_rel": {"INSIDE", "ABOVE", "BELOW", "NEAR", "FAR", "SIDE", "HERE", None},
}
ENTITY_ID = re.compile(r"^(R|X|Y|Z|e\d+)$")
STATEMENT_ID = re.compile(r"^s\d+$")
BE_WORDS = {"be", "is", "are", "was", "were", "been", "being"}
BE_PRIMES = ("BE (SOMEWHERE)", "BE (SOMEONE/SOMETHING)")


def load() -> Concepts:
    concepts = Concepts.load()
    if concepts.errors:
        sys.exit("nsm.concepts reports errors:\n  " + "\n  ".join(concepts.errors))
    return concepts


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- skeleton ---------------------------------------------------------------

def prime_lexicon() -> tuple[dict[str, str], list[tuple[str, str]]]:
    """English word -> prime, and phrases (longest first) -> prime."""
    words: dict[str, str] = {}
    phrases: list[tuple[str, str]] = []
    for r in yamlio.loads((REPO / "nsm/concepts/english.yaml").read_text(encoding="utf-8")):
        if "prime" not in r:
            continue
        for w in r.get("words", []):
            words.setdefault(w, r["prime"])
        for p in r.get("phrases", []):
            phrases.append((p, r["prime"]))
    phrases.sort(key=lambda x: len(x[0]), reverse=True)
    return words, phrases


def primes_said(lines, words, phrases) -> Counter:
    """How often an explication says each prime. «is» counts half for each BE."""
    said: Counter = Counter()
    for line in lines:
        text = MOLECULE.sub(" ", line.lower().replace("’", "'"))
        for short, full in CONTRACTIONS:
            text = text.replace(short, full)
        for phrase, prime in phrases:
            text, n = re.subn(rf"\b{re.escape(phrase)}\b", " ", text)
            said[prime] += n
        for w in WORD.findall(text):
            w = w.removesuffix("'s")
            if w in BE_WORDS:
                for p in BE_PRIMES:
                    said[p] += 0.5
            elif w in words:
                said[words[w]] += 1
    return +said


def prime_table() -> list[dict]:
    rows = []
    path = REPO / "nsm/lexicon/sources/primes.tsv"
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            prime, uk, allo, group = (line.split("\t") + ["", "", ""])[:4]
            rows.append({"prime": prime, "uk": uk, "uk_allolexes": [a.strip() for a in allo.split(";") if a.strip()],
                         "group": group})
    return rows


def skeleton(concepts: Concepts | None = None) -> tuple[list, list, list]:
    """(cards, nodes, edges) of the skeleton, made from the cards with no LLM."""
    concepts = concepts or load()
    order = sorted(concepts.cards.values(), key=lambda c: (concepts.levels.get(c.id, 0), c.area, c.id))
    cards = [{"id": c.id, "area": c.area, "level": concepts.levels.get(c.id),
              "draft": c.draft, "molecules": list(c.needs), "lexicon_uk": list(c.lexicon),
              "explication": list(c.explication)} for c in order]
    words, phrases = prime_lexicon()
    nodes, edges = [], []
    for p in prime_table():
        nodes.append({"id": f"prime:{p['prime']}", "type": "prime", "label": p["prime"], "level": 0,
                      "group": p["group"], "uk": p["uk"], "uk_allolexes": p["uk_allolexes"]})
    for a in concepts.areas.values():
        nodes.append({"id": f"area:{a.id}", "type": "area", "label": a.title, "circle": a.circle})
    for c in cards:
        nodes.append({"id": f"concept:{c['id']}", "type": "concept", "label": c["id"], "area": c["area"],
                      "level": c["level"], "draft": c["draft"], "uk": c["lexicon_uk"],
                      "explication": c["explication"]})
        edges.append({"from": f"concept:{c['id']}", "rel": "IN_AREA", "to": f"area:{c['area']}", "weight": 1.0})
        for m in c["molecules"]:
            edges.append({"from": f"concept:{c['id']}", "rel": "NEEDS" if c["draft"] else "USES",
                          "to": f"concept:{m}", "weight": 1.0})
        said = primes_said(c["explication"], words, phrases)
        total = sum(said.values())
        for prime, count in sorted(said.items()):
            edges.append({"from": f"concept:{c['id']}", "rel": "SAYS", "to": f"prime:{prime}",
                          "count": count, "weight": round(count / total, 3)})
    return cards, nodes, edges


def export() -> None:
    cards, nodes, edges = skeleton()
    n = write_jsonl(OUT / "cards.jsonl", cards)
    write_jsonl(OUT / "skeleton/nodes.jsonl", nodes)
    write_jsonl(OUT / "skeleton/edges.jsonl", edges)
    drafts = sum(c["draft"] for c in cards)
    print(f"{n} cards ({n - drafts} with an explication, {drafts} drafts) -> out/cards.jsonl")
    print(f"skeleton: {len(nodes)} nodes, {len(edges)} edges -> out/skeleton/")


# --- batches ----------------------------------------------------------------

def card_block(c: dict) -> str:
    lines = [f"- id: {c['id']}", f"  area: {c['area']}", f"  level: {c['level']}",
             f"  molecules: [{', '.join(c['molecules'])}]", "  explication:"]
    lines += [f"    {i}. {line}" for i, line in enumerate(c["explication"], 1)]
    return "\n".join(lines)


def batches(size: int) -> None:
    cards = [c for c in read_jsonl(OUT / "cards.jsonl") if not c["draft"]]
    template = PROMPT.read_text(encoding="utf-8")
    folder = OUT / "batches"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("batch_*"):
        old.unlink()
    for k in range(0, len(cards), size):
        part = cards[k:k + size]
        name = f"batch_{k // size + 1:03d}"
        body = "\n".join(card_block(c) for c in part)
        (folder / f"{name}.txt").write_text(template.replace("{{CARDS}}", body), encoding="utf-8")
        (folder / f"{name}.ids").write_text("\n".join(c["id"] for c in part) + "\n", encoding="utf-8")
    print(f"{len(cards)} cards -> {-(-len(cards) // size)} prompts in out/batches/ "
          f"(answers go to out/results/<batch>.json)")


# --- validation -------------------------------------------------------------

def parse_answer(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n|\n```$", "", text)
    return json.loads(text)


def check_card(g: dict, card: dict, primes: set[str]) -> list[str]:
    errs: list[str] = []
    cid = card["id"]
    own = {f"concept:{m}" for m in card["molecules"]}
    allowed_heads = primes | own

    def e(msg):
        errs.append(f"{cid}: {msg}")

    if g.get("kind") not in {"thing", "scene"}:
        e(f"kind {g.get('kind')!r}")
    ents = {x.get("id"): x for x in g.get("entities", [])}
    stmts = {x.get("id"): x for x in g.get("statements", [])}
    if len(ents) != len(g.get("entities", [])):
        e("duplicate entity ids")
    if len(stmts) != len(g.get("statements", [])):
        e("duplicate statement ids")
    if g.get("kind") == "thing" and "R" not in ents:
        e("thing card without entity R")
    if g.get("kind") == "scene" and "R" in ents:
        e("scene card with entity R")

    for x in ents.values():
        if not ENTITY_ID.match(str(x.get("id"))):
            e(f"entity id {x.get('id')!r}")
        if x.get("head") not in allowed_heads:
            e(f"entity {x.get('id')}: head {x.get('head')!r} is neither a prime nor a molecule of the card")
        for m in x.get("mods") or []:
            if m not in primes:
                e(f"entity {x.get('id')}: mod {m!r} is not a prime")
        if x.get("quant") not in primes | {None}:
            e(f"entity {x.get('id')}: quant {x.get('quant')!r}")
        for ref in ("of", "same_as", "count"):
            if x.get(ref) is not None and x[ref] not in ents:
                e(f"entity {x.get('id')}: {ref} -> unknown {x[ref]!r}")

    lines = set()
    for s in stmts.values():
        sid = s.get("id")
        if not STATEMENT_ID.match(str(sid)):
            e(f"statement id {sid!r}")
        if s.get("pred") not in allowed_heads:
            e(f"{sid}: pred {s.get('pred')!r} is neither a prime nor a molecule of the card")
        line = s.get("line")
        if not isinstance(line, int) or not 1 <= line <= len(card["explication"]):
            e(f"{sid}: line {line!r}")
        lines.add(line)
        for role, ref in (s.get("args") or {}).items():
            if role not in ROLES:
                e(f"{sid}: role {role!r}")
            elif role == "content":
                if ref not in stmts or ref == sid:
                    e(f"{sid}: content -> {ref!r} is not another statement")
            elif role == "about":
                if ref not in ents and ref not in stmts:
                    e(f"{sid}: about -> unknown {ref!r}")
            elif ref not in ents:
                e(f"{sid}: {role} -> unknown entity {ref!r}")
        mods = s.get("mods") or {}
        for key, value in mods.items():
            if key == "frequency":
                if not isinstance(value, (int, float)) or not 0 < value <= 1:
                    e(f"{sid}: frequency {value!r}")
            elif key not in MOD_VALUES:
                e(f"{sid}: mod {key!r}")
            elif value not in MOD_VALUES[key]:
                e(f"{sid}: {key} {value!r}")
        sal = s.get("salience")
        if not isinstance(sal, (int, float)) or not 0 <= sal <= 1:
            e(f"{sid}: salience {sal!r}")
        lens = s.get("lens") or []
        if not 1 <= len(lens) <= 3 or set(lens) - LENSES:
            e(f"{sid}: lens {lens!r}")
    missing = set(range(1, len(card["explication"]) + 1)) - lines
    if missing:
        e(f"no statement for line(s) {sorted(missing)}")

    # content must not loop back on itself
    for sid in stmts:
        seen, cur = set(), sid
        while cur in stmts and "content" in (stmts[cur].get("args") or {}):
            if cur in seen:
                e(f"content cycle through {sid}")
                break
            seen.add(cur)
            cur = stmts[cur]["args"]["content"]

    for ln in g.get("links", []):
        if ln.get("rel") not in LINK_RELS:
            e(f"link rel {ln.get('rel')!r}")
        if ln.get("from") not in stmts or ln.get("to") not in stmts:
            e(f"link {ln.get('from')}->{ln.get('to')}: unknown statement")
    recognize = 0
    for r in g.get("rules", []):
        bad = [x for x in r.get("if", []) if x not in stmts]
        if bad or not r.get("if"):
            e(f"rule {r.get('id')}: if {r.get('if')!r}")
        if r.get("type") == "recognize":
            recognize += 1
            if r.get("then") != f"concept:{cid}":
                e(f"rule {r.get('id')}: recognize must conclude concept:{cid}")
        elif r.get("type") == "infer":
            then = r.get("then")
            if not isinstance(then, list) or not then or any(x not in stmts for x in then):
                e(f"rule {r.get('id')}: then {then!r}")
        else:
            e(f"rule {r.get('id')}: type {r.get('type')!r}")
        st = r.get("strength")
        if not isinstance(st, (int, float)) or not 0 < st <= 1:
            e(f"rule {r.get('id')}: strength {st!r}")
    if recognize == 0:
        e("no recognize rule")
    for rel in g.get("related", []):
        if rel.get("to") not in own or rel.get("rel") not in RELATED_RELS:
            e(f"related {rel!r}")

    used = {s.get("pred") for s in stmts.values()} | {x.get("head") for x in ents.values()} \
        | {r.get("to") for r in g.get("related", [])}
    for m in sorted(own - used):
        e(f"molecule {m} is not used")
    return errs


def validate(quiet: bool = False, cards: list | None = None) -> dict[str, dict]:
    """Valid card graphs by card id; prints what fails. `cards` as skeleton() makes them
    (default: out/cards.jsonl)."""
    cards = {c["id"]: c for c in (cards if cards is not None else read_jsonl(OUT / "cards.jsonl"))}
    primes = {p["prime"] for p in prime_table()}
    good: dict[str, dict] = {}
    errors: list[str] = []
    expected = {p.stem: p.read_text(encoding="utf-8").split() for p in sorted((OUT / "batches").glob("*.ids"))}
    results = sorted((OUT / "results").glob("*.json"))
    for path in results:
        try:
            answer = parse_answer(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}: not JSON ({exc})")
            continue
        if not isinstance(answer, list):
            answer = [answer]
        got = [g.get("card") for g in answer if isinstance(g, dict)]
        if path.stem in expected and sorted(got) != sorted(expected[path.stem]):
            errors.append(f"{path.name}: cards {sorted(set(expected[path.stem]) ^ set(got))} missing or extra")
        for g in answer:
            if not isinstance(g, dict) or g.get("card") not in cards:
                errors.append(f"{path.name}: unknown card {g.get('card') if isinstance(g, dict) else g!r}")
                continue
            errs = check_card(g, cards[g["card"]], primes)
            if errs:
                errors.extend(f"{path.name}: {x}" for x in errs)
            else:
                good[g["card"]] = g
    todo = [c for c in cards.values() if not c["draft"]]
    if not quiet:
        for x in errors:
            print(x)
        print(f"{len(results)} result files, {len(good)} valid cards of {len(todo)}, {len(errors)} problems")
    return good


# --- merge ------------------------------------------------------------------

def graph(cards: list | None = None, nodes: list | None = None, edges: list | None = None):
    """(nodes, edges, valid card graphs by id): the skeleton with the converted statements.
    With no arguments, the skeleton is read from out/ (as `export` wrote it)."""
    if cards is None:
        cards = read_jsonl(OUT / "cards.jsonl")
        nodes = read_jsonl(OUT / "skeleton/nodes.jsonl")
        edges = read_jsonl(OUT / "skeleton/edges.jsonl")
    good = validate(quiet=True, cards=cards)
    cards = {c["id"]: c for c in cards}

    def ref(card: str, local: str) -> str:
        if local.startswith(("concept:", "prime:")):
            return local
        if local.startswith("s"):
            return f"stmt:{card}#{local}"
        return f"ent:{card}#{local}"

    def node_of(value: str) -> str:
        return value if value.startswith("concept:") else f"prime:{value}"

    for cid, g in good.items():
        concept = f"concept:{cid}"
        for n in nodes:
            if n["id"] == concept:
                n.update(kind=g["kind"], frame=g.get("frame"))
        for x in g["entities"]:
            eid = ref(cid, x["id"])
            nodes.append({"id": eid, "type": "entity", "card": cid, "local": x["id"],
                          "kind": x.get("kind"), "quant": x.get("quant"), "word": x.get("word")})
            edges.append({"from": eid, "rel": "HEAD", "to": node_of(x["head"]), "weight": 1.0})
            for m in x.get("mods") or []:
                edges.append({"from": eid, "rel": "MOD", "to": f"prime:{m}", "weight": 1.0})
            if x.get("quant"):
                edges.append({"from": eid, "rel": "QUANT", "to": f"prime:{x['quant']}", "weight": 1.0})
            for key, rel in (("of", "OF"), ("same_as", "SAME_AS"), ("count", "COUNT")):
                if x.get(key):
                    edges.append({"from": eid, "rel": rel, "to": ref(cid, x[key]), "weight": 1.0})
        for s in g["statements"]:
            sid = ref(cid, s["id"])
            mods = {k: v for k, v in (s.get("mods") or {}).items() if v not in (None, "pos", 1.0, 1)}
            nodes.append({"id": sid, "type": "statement", "card": cid, "local": s["id"], "line": s["line"],
                          "text": cards[cid]["explication"][s["line"] - 1],
                          "mods": mods, "quoted": bool(s.get("quoted")), "salience": s["salience"],
                          "lens": s["lens"]})
            edges.append({"from": concept, "rel": "DEFINED_BY", "to": sid, "weight": s["salience"]})
            edges.append({"from": sid, "rel": "PRED", "to": node_of(s["pred"]), "weight": 1.0})
            for role, target in (s.get("args") or {}).items():
                edges.append({"from": sid, "rel": f"ARG:{role}", "to": ref(cid, target), "weight": 1.0})
            for key in ("modality", "degree", "time", "duration", "place_rel"):
                if mods.get(key):
                    edges.append({"from": sid, "rel": f"MOD:{key}", "to": f"prime:{mods[key]}", "weight": 1.0})
            if mods.get("polarity") == "neg":
                edges.append({"from": sid, "rel": "MOD:polarity", "to": "prime:NOT", "weight": 1.0})
        for ln in g.get("links", []):
            edges.append({"from": ref(cid, ln["from"]), "rel": ln["rel"], "to": ref(cid, ln["to"]),
                          "weight": ln.get("weight", 1.0)})
        for r in g.get("rules", []):
            rid = f"rule:{cid}#{r['id']}"
            nodes.append({"id": rid, "type": "rule", "card": cid, "rule_type": r["type"], "strength": r["strength"]})
            for x in r["if"]:
                edges.append({"from": rid, "rel": "RULE_IF", "to": ref(cid, x), "weight": 1.0})
            for x in ([r["then"]] if isinstance(r["then"], str) else r["then"]):
                edges.append({"from": rid, "rel": "RULE_THEN", "to": ref(cid, x), "weight": r["strength"]})
        for rel in g.get("related", []):
            edges.append({"from": concept, "rel": rel["rel"], "to": rel["to"], "weight": rel["weight"]})
    return nodes, edges, good


def merge() -> None:
    nodes, edges, good = graph()
    write_jsonl(OUT / "graph/nodes.jsonl", nodes)
    write_jsonl(OUT / "graph/edges.jsonl", edges)
    types = Counter(n["type"] for n in nodes)
    rels = Counter(e["rel"] for e in edges)
    stats = {"cards_with_statements": len(good), "nodes": dict(types), "edges": dict(rels.most_common())}
    (OUT / "graph/stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(good)} cards with statements; {len(nodes)} nodes, {len(edges)} edges -> out/graph/")
    print("nodes:", dict(types))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export")
    b = sub.add_parser("batches")
    b.add_argument("--size", type=int, default=10)
    sub.add_parser("validate")
    sub.add_parser("merge")
    args = ap.parse_args()
    if args.cmd == "export":
        export()
    elif args.cmd == "batches":
        batches(args.size)
    elif args.cmd == "validate":
        validate()
    else:
        merge()


if __name__ == "__main__":
    main()
