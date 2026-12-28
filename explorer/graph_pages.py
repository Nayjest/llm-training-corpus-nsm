"""The Graph tab: graph/ (the rule engine and the card graph) as a research bench.

Every page answers one question, explains its terms in place, and links each thing
to where it comes from. The page's URL is the whole experiment, so a finding can be
shared as a link; `?format=json` gives the same data for a notebook. The work is
done by graph/ (see graph_data.py); this module only routes and renders.
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlencode

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from explorer import graph_data as gd

ROOT = Path(__file__).resolve().parent
router = APIRouter()
templates = Jinja2Templates(ROOT / "templates")
WINDOW = 400                       # lines of a .kg file per page (cards.kg has 90,000)


# ---- helpers for the templates -------------------------------------------------------

def q(x) -> str:
    return quote(str(x), safe="")


def term(key: str, label: str | None = None) -> Markup:
    """A kernel term: one line on hover, its KG.md section on click."""
    text, anchor = gd.GLOSSARY[key]
    return Markup(f'<a class="term" href="{gd.KGMD}{anchor}" title="{escape(text)}">{escape(label or key)}</a>')


def plink(pred: str) -> Markup:
    return Markup(f'<a class="pred" href="/graph/pred/{q(pred)}">{escape(pred)}</a>')


def rlink(name: str) -> Markup:
    return Markup(f'<a class="rule" href="/graph/rule/{q(name)}">{escape(name)}</a>')


def at(file: str, line: int) -> str:
    """The URL of a line of a .kg file."""
    return f"/graph/kg/{q(file)}?at={line}#L{line}" if line else f"/graph/kg/{q(file)}"


def wlink(where: str) -> Markup:
    """A file:line, linked."""
    if not where:
        return Markup("")
    file, _, line = where.partition(":")
    if file not in gd.files():
        return Markup(f'<span class="muted">{escape(where)}</span>')
    return Markup(f'<a class="where" href="{at(file, int(line or 0))}">{escape(where)}</a>')


def url_with(request: Request, **change) -> str:
    """This page's URL with some parameters changed (a list value repeats the parameter)."""
    params = [(k, v) for k, v in request.query_params.multi_items() if k not in change]
    for k, v in change.items():
        for x in (v if isinstance(v, (list, tuple)) else [v]):
            if x not in (None, "", False):
                params.append((k, x))
    return str(request.url.path) + ("?" + urlencode(params) if params else "")


for name, fn in (("q", q), ("term", term), ("plink", plink), ("rlink", rlink), ("at", at), ("wlink", wlink),
                 ("url_with", url_with)):
    templates.env.globals[name] = fn


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if hasattr(x, "pieces") and hasattr(x, "text"):          # a Template
        return {"template": x.text, "where": gd.where(x)}
    if hasattr(x, "body") and hasattr(x, "name"):             # a Rule
        return {"rule": x.name, "where": gd.where(x)}
    if dataclasses.is_dataclass(x):
        return jsonable(dataclasses.asdict(x))
    return str(x)


def show(request: Request, name: str, data: dict, fmt: str = ""):
    if fmt == "json":
        return JSONResponse(jsonable(data))
    return templates.TemplateResponse(request, name, {**data, "json_url": url_with(request, format="json")})


# ---- Overview ------------------------------------------------------------------------

FALSE_BELIEF = {
    "text": "Sally entered the kitchen. Anne entered the kitchen. The marble is in the basket. "
            "Sally exited the kitchen. Anne moved the marble to the box.",
    "questions": "Where will Sally look for the marble?\nWhere is the marble really?\n"
                 "Where does Anne think that Sally searches for the marble?",
}

EXAMPLES = [
    ("Arithmetic in words", "question", {"questions": "What is four hundred and twelve minus three hundred and eighty-nine?"}),
    ("A mirror image", "question", {"questions": "Reflect box horizontally."}),
    ("A new ability as a file", "question", {"questions": "Turn hello upside down.", "with": "upside_down.kg"}),
    ("Things carried move with the carrier", "story",
     {"text": "Mary went to the kitchen. Mary picked up the milk. Mary went to the garden. Where is the milk?"}),
    ("Changing its mind (a default)", "story",
     {"text": "Tweety is a bird. Can Tweety fly? Tweety is a penguin. Can Tweety fly?", "with": "defaults.kg"}),
    ("What others believe (Sally–Anne)", "story", FALSE_BELIEF),
    ("Rules told in English, with a proof", "theory",
     {"text": "The cat likes the bald eagle. The cat chases the mouse. "
              "If something likes the bald eagle then it is blue. If something is blue then it chases the tiger. "
              "If something chases the mouse then it visits the cat. "
              "If something visits the cat and the cat chases the tiger then the tiger likes the bald eagle.",
      "questions": "The tiger likes the bald eagle.\nThe bald eagle visits the cat.", "open": "1"}),
    ("Abduction: the missing fact", "theory",
     {"text": "Fiona is round. Smart, round things are nice. Red things are nice. "
              "If something is red and nice then it is cold.",
      "questions": "What one fact would make it true that Fiona is cold?", "open": "1"}),
    ("A question with no answer", "why not", {"text": "Mary went to the kitchen. Where is the milk?"}),
]


def example_url(params: dict) -> str:
    return "/graph/ask?" + urlencode(params)


@router.get("/graph")
def overview(request: Request, format: str = ""):
    got = gd.default()
    if got.kg is None:
        raise HTTPException(500, got.error)
    ix = gd.index(got.names)
    k = got.kg
    files = []
    for name in got.names + tuple(gd.more_names()):
        rules = ix.by_file.get(name, []) if name in got.names else gd.default_index().by_file.get(name, [])
        files.append({"name": name, "more": name not in got.names, "desc": gd.file_desc(gd.files()[name]),
                      "rules": len(rules), "soft": sum(r.min is not None for r in rules),
                      "templates": sum(t.source == name for t in gd.default_index().templates)})
    cg = gd.card_graph()
    data = {"stats": {"files": len(got.names), "facts": len(k.kb.facts), "rules": len(k.kb.rules),
                      "soft": sum(r.min is not None for r in k.kb.rules), "templates": len(k.kb.templates),
                      "strata": len(k.strata), "saturated": len(k.base.w), "load_s": round(got.seconds, 2)},
            "files": files, "strata": gd.strata(ix),
            "nodes": cg["node_types"].most_common(), "edges": cg["edges"].__len__(),
            "edge_types": cg["edge_types"].most_common(), "cards": len(cg["good"]),
            "examples": [(t, kind, example_url(p)) for t, kind, p in EXAMPLES],
            "glossary": [(k_, v[0], v[1]) for k_, v in gd.GLOSSARY.items()]}
    return show(request, "graph.html", data, format)


# ---- Ask -----------------------------------------------------------------------------

@router.get("/graph/ask")
def ask(request: Request, text: str = "", questions: str = "", open: str = "",
        with_: list[str] = Query([], alias="with"), without: list[str] = Query([]),
        extra: str = "", skip: list[int] = Query([]), format: str = ""):
    names = gd.chosen(with_, without)
    extra = extra[:gd.MAX_EXTRA]
    result = gd.run_ask(names, extra, text, questions, bool(open), set(skip)) if (text or questions) else None
    checked = [x for x in (result["sentences"] + result["questions"] if result else [])
               if x["question"] and x.get("expect")]
    data = {"text": text, "questions": questions, "open": bool(open), "with": with_, "without": without,
            "extra": extra, "skip": skip, "result": result,
            "core": [(n, gd.file_desc(gd.files()[n])) for n in gd.core_names()],
            "more": [(n, gd.file_desc(gd.files()[n])) for n in gd.more_names()],
            "examples": [(t, kind, example_url(p)) for t, kind, p in EXAMPLES],
            "score": (sum((x.get("answer") or "").lower() == x["expect"].lower() for x in checked), len(checked))}
    return show(request, "graph_ask.html", data, format)


# ---- Situations ----------------------------------------------------------------------

@router.get("/graph/situation")
def situation(request: Request, file: str = "", text: str = "", suppose: str = "", format: str = ""):
    if file and not text:
        text = gd.scenario_text(file)
    result = gd.run_situation(text, suppose) if text.strip() else None
    data = {"file": file, "text": text, "suppose": suppose, "files": gd.scenario_files(), "result": result}
    return show(request, "graph_situation.html", data, format)


# ---- Knowledge -----------------------------------------------------------------------

@router.get("/graph/kg/{name}")
def kg_file(request: Request, name: str, at: int = 1, format: str = ""):
    if name not in gd.files():
        raise HTTPException(404, f"no knowledge file {name}")
    ix = gd.default_index()
    rows = gd.highlight(name, ix)
    start = max(0, ((max(at, 1) - 1) // WINDOW) * WINDOW)
    window = rows[start:start + WINDOW]
    known = set(ix.preds)
    for row in window:
        row["tokens"] = gd.code_tokens(row["text"], known)
    rules = ix.by_file.get(name, [])
    data = {"name": name, "desc": gd.file_desc(gd.files()[name]), "more": name in gd.more_names(),
            "rows": window, "start": start, "total": len(rows), "window": WINDOW,
            "rules": [(r.name, r.line, ix.stratum[id(r)], r.min is not None) for r in rules],
            "templates": [(t.kind, t.text, t.line) for t in ix.templates if t.source == name],
            "facts": sum(pr.given.get(name, 0) for pr in ix.preds.values()),
            "files": list(gd.files())}
    return show(request, "graph_kg.html", data, format)


@router.get("/graph/rule/{name:path}")
def rule(request: Request, name: str, format: str = ""):
    ix = gd.default_index()
    rules = ix.by_name.get(name)
    if not rules:
        raise HTTPException(404, f"no rule {name}")
    fired = gd.gallery()["fired"][name] if gd.gallery.cache_info().currsize else None
    out = []
    for r in rules:
        out.append({"name": r.name, "where": gd.where(r), "file": r.source, "line": r.line, "text": gd.rule_text(r),
                    "stratum": ix.stratum[id(r)], "soft": r.min is not None, "weight": r.weight, "min": r.min,
                    "gate": r.gate, "reads": sorted(ix.reads[id(r)]), "negs": sorted(ix.negs[id(r)]),
                    "writes": sorted(ix.writes[id(r)]),
                    "feeds": sorted({x.name for w in ix.writes[id(r)] for x in ix.preds[w].used_by + ix.preds[w].negated_by
                                     if x is not r})[:30],
                    "fed_by": sorted({x.name for p in ix.reads[id(r)] | ix.negs[id(r)] for x in ix.preds[p].made_by
                                      if x is not r})[:30]})
    card = name.split(":", 1)[1].split("#")[0] if ":" in name else ""
    data = {"name": name, "rules": out, "fired": fired, "card": card if gd.has_card(card) else ""}
    return show(request, "graph_rule.html", data, format)


@router.get("/graph/pred/{name:path}")
def pred(request: Request, name: str, format: str = ""):
    ix = gd.default_index()
    pr = ix.preds.get(name)
    if pr is None:
        raise HTTPException(404, f"no predicate {name}")
    k = gd.everything().kg
    sample = sorted(gd.fact_text((name, a)) for a in list(k.base.facts_of(name))[:400])[:25]
    by = lambda rs: [(r.name, gd.where(r), ix.stratum[id(r)]) for r in rs]  # noqa: E731
    data = {"name": name, "made_by": by(pr.made_by), "used_by": by(pr.used_by), "negated_by": by(pr.negated_by),
            "given": sorted(pr.given.items()), "held": pr.held, "sample": sample,
            "read_by": [(t.text, gd.where(t)) for t in pr.read_by],
            "asked_by": [(t.text, gd.where(t)) for t in pr.asked_by],
            "phrased_by": [(t.text, gd.where(t)) for t in pr.phrased_by],
            "origin": gd.origin(name, ix), "around": gd.neighbours(name, ix),
            "kernel": gd.KERNEL_MADE.get(name, "")}
    return show(request, "graph_pred.html", data, format)


# ---- Cards ---------------------------------------------------------------------------

@router.get("/graph/cards")
def cards(request: Request, format: str = ""):
    cg = gd.card_graph()
    rows = []
    for cid, raw in sorted(cg["good"].items()):
        concept = cg["by_id"].get(f"concept:{cid}", {})
        rows.append({"id": cid, "kind": raw.get("kind"), "area": concept.get("area"), "level": concept.get("level"),
                     "statements": len(raw["statements"]), "rules": len(raw.get("rules", [])),
                     "links": len(raw.get("links", [])), "issues": len(raw.get("issues") or [])})
    kinds = Counter(r["kind"] for r in rows)
    data = {"rows": rows, "kinds": kinds.most_common(), "issues": sum(1 for r in rows if r["issues"]),
            "nodes": cg["node_types"].most_common(), "edge_types": cg["edge_types"].most_common()}
    return show(request, "graph_cards.html", data, format)


@router.get("/graph/card/{cid}")
def card(request: Request, cid: str, format: str = ""):
    view = gd.card_view(cid)
    if view is None:
        raise HTTPException(404, f"no converted card {cid}")
    view["expanded"] = gd.expand_card(cid)
    view["svg"] = arc_svg(view)
    return show(request, "graph_card.html", view, format)


def arc_svg(view: dict) -> Markup:
    """A card's statements, one per row, and the links between them as arcs on the left."""
    stmts = view["statements"]
    if not view["links"]:
        return Markup("")
    row = {s["id"]: i for i, s in enumerate(stmts)}
    h, top, gap = 24, 16, 260
    links = [x for x in view["links"] if x[0] in row and x[2] in row]
    width = gap + 560
    height = top * 2 + h * len(stmts)
    parts = [f'<svg class="arcs" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-label="links between the statements of {escape(view["id"])}">']
    lines = {ln["n"]: ln["text"] for ln in view["lines"]}
    for i, s in enumerate(stmts):
        y = top + i * h
        label = f'{s["id"]}  {s["pred"]}'
        text = lines.get(s["line"], "")
        text = text if len(text) < 70 else text[:68] + "…"
        parts.append(f'<circle cx="{gap - 8}" cy="{y}" r="3.5" class="dot-s"/>'
                     f'<text x="{gap}" y="{y + 4}" class="s-label">{escape(label)}</text>'
                     f'<text x="{gap + 120}" y="{y + 4}" class="s-text">{escape(text)}</text>')
    placed = []                                    # label boxes so far: (x0, x1, y)
    for a, rel, b, w in links:
        ya, yb = top + row[a] * h, top + row[b] * h
        d = 20 + 14 * abs(row[a] - row[b])
        x = gap - 8
        cls = "arc-content" if rel == "content" else "arc"
        parts.append(f'<path d="M {x} {ya} C {x - d} {ya}, {x - d} {yb}, {x} {yb}" class="{cls}" '
                     f'marker-end="url(#arrow)"><title>{escape(a)} {escape(rel)} {escape(b)}</title></path>')
        if rel != "content":                       # the dashed arcs say it by their look
            lx, ly = x - d * 0.75 - 4, (ya + yb) / 2 + 4
            while any(abs(ly - py) < 12 and lx - 7 * len(rel) < px1 and px0 < lx for px0, px1, py in placed):
                ly += 13                           # below a label already there
            placed.append((lx - 7 * len(rel), lx, ly))
            parts.append(f'<text x="{lx}" y="{ly}" class="arc-label" text-anchor="end">{escape(rel)}</text>')
    parts.append('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
                 'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" class="arrowhead"/></marker></defs>')
    parts.append("</svg>")
    return Markup("".join(parts))


def around_svg(name: str, around: dict) -> Markup:
    """One step around a predicate: what it is made from (left), what is made from it (right)."""
    left, right = around["inputs"], around["outputs"]
    n = max(len(left), len(right), 1)
    h, top, width = 22, 14, 760
    height = top * 2 + h * n
    cy = height / 2
    parts = [f'<svg class="around" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-label="predicates around {escape(name)}">']
    for side, items, x_text, x_line, anchor in (("in", left, 230, 240, "end"), ("out", right, 530, 520, "start")):
        off = (n - len(items)) * h / 2
        for i, p in enumerate(items):
            y = top + off + i * h
            parts.append(f'<path d="M {x_line} {y} C {(x_line + 380) / 2} {y}, {(x_line + 380) / 2} {cy}, 380 {cy}" '
                         f'class="edge-{side}"/>')
            parts.append(f'<a href="/graph/pred/{q(p)}"><text x="{x_text}" y="{y + 4}" text-anchor="{anchor}" '
                         f'class="p-label">{escape(p)}</text></a>')
    parts.append(f'<rect x="300" y="{cy - 13}" width="160" height="26" rx="13" class="p-centre"/>'
                 f'<text x="380" y="{cy + 5}" text-anchor="middle" class="p-centre-label">{escape(name)}</text>')
    parts.append("</svg>")
    return Markup("".join(parts))


templates.env.globals["around_svg"] = around_svg


# ---- Lab -----------------------------------------------------------------------------

@router.get("/graph/lab")
def lab(request: Request, run: str = "", text: str = "", questions: str = "", open: str = "",
        b_with: list[str] = Query([]), b_without: list[str] = Query([]), format: str = ""):
    ix = gd.default_index()
    data = {"run": run, "lint": gd.lint(ix), "text": text, "questions": questions, "open": bool(open),
            "b_with": b_with, "b_without": b_without, "core": gd.core_names(), "more": gd.more_names(),
            "gallery": None, "selftest": None, "compare": None}
    if run == "gallery" or gd.gallery.cache_info().currsize:
        g = gd.gallery()
        top = g["fired"].most_common(15)
        data["gallery"] = {**{k: v for k, v in g.items() if k != "fired"}, "top": top}
    if run == "self" or gd.self_recognition.cache_info().currsize:
        data["selftest"] = gd.self_recognition()
    if run == "compare" and (text or questions):
        data["compare"] = gd.compare(text, questions, gd.chosen(), gd.chosen(b_with, b_without), bool(open))
    return show(request, "graph_lab.html", data, format)


# ---- sources: KG.md, README, scenario files ------------------------------------------

@router.get("/graph/source/{path:path}")
def source(request: Request, path: str):
    target = (gd.GRAPH / path).resolve()
    if gd.GRAPH not in target.parents or not target.is_file():
        raise HTTPException(404, path)
    if target.suffix == ".kg":
        return RedirectResponse(f"/graph/kg/{q(target.name)}")
    if target.suffix not in (".md", ".txt"):
        raise HTTPException(404, path)
    rows = []
    for n, line in enumerate(target.read_text(encoding="utf-8").splitlines(), 1):
        anchor = ""
        if line.startswith("#") and target.suffix == ".md":
            anchor = gd_slug(line.lstrip("#").strip())
        rows.append((n, line, anchor))
    return templates.TemplateResponse(request, "graph_source.html", {"path": path, "rows": rows,
                                                                     "md": target.suffix == ".md"})


def gd_slug(title: str) -> str:
    """The anchor GitHub gives a Markdown heading."""
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
