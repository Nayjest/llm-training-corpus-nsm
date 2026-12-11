"""Questions in free English, read by an LLM into a meaning graph, answered by the kernel.

    python graph/kg.py ask --llm "1 + 1 ="
    python graph/meaning.py "What's 412 take away 389?"         # the same, and the graph shown
    python graph/meaning.py --offline "1 + 1 ="                # the cache only, no LLM

The templates of the .kg files read one fixed sentence each. Here an LLM reads the
question instead, and writes what it means as a graph: entities and statements made of
the 65 NSM primes and the concepts of the cards, the same vocabulary as the situations
of nsm_kg.py. The LLM never answers. The graph is checked against that closed
vocabulary, told to the kernel as facts, and the kernel answers it with the rules it
has. Bridge rules (knowledge/meaning.kg) join a statement such as [subtract] to the
ability that computes it (arithmetic.kg).

What the LLM wrote is shown back ("read as: ..."), so a wrong reading is seen. A reading
the kernel has no rules for gives no answer, as before: the LLM reads, it does not know.

Every reading is kept in meaning_cache.json, keyed by the question. A question in the
cache is not sent again, and the tests replay the cache without a network. Entries
whose source is "hand-written" were written by hand to the same prompt; run with an API
key and --refresh to replace them with the LLM's own.

The LLM call needs the `anthropic` package and a credential (ANTHROPIC_API_KEY, or
`ant auth login`). Nothing else here needs anything outside the standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build import prime_table  # noqa: E402
from engine import Ent, Graphlet, Stmt  # noqa: E402
from kg import KG, WORLD, Store, load  # noqa: E402

CACHE = HERE / "meaning_cache.json"
PROMPT = HERE / "meaning_prompt.md"
MODEL = os.environ.get("NSM_MEANING_MODEL", "claude-opus-5-5")

KINDS = ("question", "request", "statement", "none")
ROLES = ("subj", "obj", "content", "to", "with", "place", "about", "from", "by", "result")
STMT_MODS = {"polarity": ("pos", "neg"), "modality": ("CAN", "MAYBE"), "degree": ("VERY", "MORE"),
             "time": ("NOW", "BEFORE", "AFTER"),
             "duration": ("A LONG TIME", "A SHORT TIME", "FOR SOME TIME", "MOMENT"),
             "place_rel": ("INSIDE", "ABOVE", "BELOW", "NEAR", "FAR", "SIDE", "HERE")}
SHOWN = ("subj", "from", "obj", "to", "by", "with", "place", "about", "content", "result")
LINKS = ("BECAUSE", "IF", "WHEN", "BEFORE", "AFTER", "OR", "LIKE", "THE SAME", "PART")
NO_ANSWER = "(no answer: the knowledge has no rules for what the question asks)"


def norm(question: str) -> str:
    return " ".join(question.split())


# --- the vocabulary ----------------------------------------------------------------

class Vocabulary:
    """The closed set a meaning graph may use: primes, and the concepts of the cards."""

    def __init__(self, kg: KG):
        self.primes = [p["prime"] for p in prime_table()]
        self.by_upper = {p.upper(): p for p in self.primes}
        self.concepts = sorted(a[1] for a, _ in kg.base.query("concept", None, None))
        self.concept_set = set(self.concepts)

    def term(self, x) -> str | None:
        """A prime or "concept:<id>", or None when x is neither."""
        if not isinstance(x, str) or not x:
            return None
        if x.isupper() and x in self.by_upper:
            return x
        c = x[8:] if x.startswith("concept:") else x
        return f"concept:{c}" if c in self.concept_set else None

    def concept(self, x) -> str | None:
        if not isinstance(x, str):
            return None
        c = x[8:] if x.startswith("concept:") else x
        return c if c in self.concept_set else None


# --- checking a reading --------------------------------------------------------------

def validate(m: dict, vocab: Vocabulary) -> list[str]:
    """Everything wrong with a meaning graph; [] when it can be told to the kernel."""
    if not isinstance(m, dict):
        return ["the reading is not a JSON object"]
    errs = []
    kind = m.get("kind")
    if kind not in KINDS:
        errs.append(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    if kind == "none":
        return errs
    ents = m.get("entities") or []
    stmts = m.get("statements") or []
    if not isinstance(ents, list) or not isinstance(stmts, list):
        return errs + ["entities and statements must be lists"]
    ids = set()
    for e in ents:
        eid = e.get("id") if isinstance(e, dict) else None
        if not isinstance(eid, str) or not re.fullmatch(r"\w+", eid):
            errs.append(f"an entity needs an id of letters and digits: {e!r}")
            continue
        if eid in ids:
            errs.append(f"{eid}: the id is used twice")
        ids.add(eid)
        if vocab.term(e.get("head", "")) is None:
            errs.append(f"{eid}: head {e.get('head')!r} is neither a prime nor a concept")
        if e.get("is") is not None and vocab.concept(e["is"]) is None:
            errs.append(f"{eid}: is={e['is']!r} is not a concept")
        for mod in e.get("mods") or []:
            if mod not in vocab.by_upper.values():
                errs.append(f"{eid}: mod {mod!r} is not a prime")
        if e.get("quant") is not None and e["quant"] not in ("ONE", "TWO", "SOME", "ALL", "MUCH", "LITTLE"):
            errs.append(f"{eid}: quant {e['quant']!r} is not ONE, TWO, SOME, ALL, MUCH or LITTLE")
        if e.get("value") is not None and not re.fullmatch(r"\d+", str(e["value"])):
            errs.append(f"{eid}: value {e['value']!r} is not written with digits")
    for s in stmts:
        sid = s.get("id") if isinstance(s, dict) else None
        if not isinstance(sid, str) or not re.fullmatch(r"\w+", sid):
            errs.append(f"a statement needs an id of letters and digits: {s!r}")
            continue
        if sid in ids:
            errs.append(f"{sid}: the id is used twice")
        ids.add(sid)
    for s in stmts:
        if not isinstance(s, dict) or "id" not in s:
            continue
        sid = s["id"]
        if vocab.term(s.get("pred", "")) is None:
            errs.append(f"{sid}: pred {s.get('pred')!r} is neither a prime nor a concept")
        roles = s.get("roles") or {}
        if not isinstance(roles, dict):
            errs.append(f"{sid}: roles must be an object")
            roles = {}
        for r, t in roles.items():
            if r not in ROLES:
                errs.append(f"{sid}: role {r!r} is not one of {', '.join(ROLES)}")
            elif t not in ids:
                errs.append(f"{sid}: {r}={t!r} names no entity or statement")
        for k, v in (s.get("mods") or {}).items():
            if k not in STMT_MODS:
                errs.append(f"{sid}: mod {k!r} is not one of {', '.join(STMT_MODS)}")
            elif v is not None and v not in STMT_MODS[k]:
                errs.append(f"{sid}: {k}={v!r} is not one of {', '.join(STMT_MODS[k])}")
    for link in m.get("links") or []:
        if not (isinstance(link, dict) and link.get("from") in ids and link.get("to") in ids and link.get("rel") in LINKS):
            errs.append(f"a link needs from, rel ({', '.join(LINKS)}) and to: {link!r}")
    asked = m.get("asked")
    if kind in ("question", "request"):
        if asked not in {e["id"] for e in ents if isinstance(e, dict) and "id" in e}:
            errs.append(f"a {kind} must name the entity it asks for in `asked`, not {asked!r}")
    elif asked is not None:
        errs.append("only a question or a request asks for something")
    return errs


# --- a reading as facts, and back as text ---------------------------------------------

def to_graphlet(m: dict, vocab: Vocabulary) -> Graphlet:
    """The meaning graph as a situation of nsm_kg.py. Ids get the prefix u_, so that they
    cannot meet the kernel's own nodes."""
    u = "u_{}".format
    g = Graphlet()
    for e in m.get("entities") or []:
        ent = Ent(u(e["id"]), vocab.term(e["head"]), frozenset(e.get("mods") or []), e.get("quant"),
                  name=e.get("name"))
        if e.get("is"):
            ent.types = {vocab.concept(e["is"])}
        g.ents[ent.id] = ent
    for s in m.get("statements") or []:
        mods = {k: v for k, v in (s.get("mods") or {}).items() if v is not None}
        g.stmts[u(s["id"])] = Stmt(u(s["id"]), vocab.term(s["pred"]),
                                   {r: u(t) for r, t in (s.get("roles") or {}).items()}, mods)
    for link in m.get("links") or []:
        g.links.add((u(link["from"]), link["rel"], u(link["to"])))
    return g


def show(m: dict) -> list[str]:
    """What the reading says, one line per statement: "[subtract] from 412, obj 389, result ?"."""
    if m.get("kind") == "none":
        return ["(nothing to compute: " + (m.get("note") or "the LLM found no question") + ")"]
    ents = {e["id"]: e for e in m.get("entities") or []}

    def ent(i):
        e = ents.get(i)
        if e is None:
            return f"[{i}]"
        if i == m.get("asked"):
            return "?" + (f" ({e['is']})" if e.get("is") else "")
        if e.get("value") is not None:
            return str(e["value"])
        if e.get("name"):
            return e["name"]
        word = e["is"] if e.get("is") else e["head"].lower()
        words = " ".join(x for x in ((e.get("quant") or "").lower(), *[x.lower() for x in e.get("mods") or []], word) if x)
        return f"{words} [{i}]"

    out = []
    for s in m.get("statements") or []:
        pred = s["pred"][8:] if s["pred"].startswith("concept:") else s["pred"]
        given = s.get("roles") or {}
        roles = ", ".join(f"{r} {ent(given[r])}" for r in SHOWN if r in given)
        mods = "".join(f" {v}" for v in (s.get("mods") or {}).values() if v and v != "pos")
        out.append(f"{s['id']}: [{pred}]{mods} {roles}".rstrip())
    return out


# --- the LLM ----------------------------------------------------------------------

def system_prompt(vocab: Vocabulary) -> str:
    return (PROMPT.read_text(encoding="utf-8")
            + "\n\n# PRIMES\n\n" + ", ".join(vocab.primes)
            + "\n\n# CONCEPTS\n\n" + ", ".join(vocab.concepts) + "\n")


def first_json(text: str):
    """The first JSON object in text (the reply may wrap it in a code fence)."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    return json.JSONDecoder().raw_decode(text[start:])[0]


def ask_llm(question: str, vocab: Vocabulary, errors: list[str] | None = None, previous: str | None = None) -> dict:
    """The LLM's reading of a question. With errors, it is shown its previous reply and
    what was wrong with it, and asked again."""
    import anthropic                                 # only this mode needs it

    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": question}]
    if errors:
        messages += [{"role": "assistant", "content": previous},
                     {"role": "user", "content": "The reading is not valid:\n- " + "\n- ".join(errors)
                      + "\nWrite the whole reading again, as one JSON object."}]
    try:
        response = _create(client, messages, vocab)
    except TypeError as e:                           # how the SDK says that it found no credential
        if "authentication" not in str(e):
            raise
        raise RuntimeError("no credential: run `ant auth login` or set ANTHROPIC_API_KEY") from e
    if response.stop_reason == "refusal":
        raise RuntimeError("the LLM declined to read the question")
    text = "".join(b.text for b in response.content if b.type == "text")
    reading = first_json(text)
    reading["_reply"] = text
    return reading


def _create(client, messages: list, vocab: Vocabulary):
    return client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "low"},
        system=[{"type": "text", "text": system_prompt(vocab), "cache_control": {"type": "ephemeral"}}],
        messages=messages,
    )


# --- the cache ------------------------------------------------------------------------

def load_cache(path: Path = CACHE) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_cache(cache: dict, path: Path = CACHE) -> None:
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


# --- answering --------------------------------------------------------------------------

class Reader:
    """Reads a question into a meaning graph (cache, then LLM) and answers it with the kernel."""

    def __init__(self, kg: KG | None = None, offline: bool = False, refresh: bool = False, cache: Path = CACHE):
        self.kg = kg or KG(load())
        self.vocab = Vocabulary(self.kg)
        self.offline, self.refresh, self.cache_path = offline, refresh, cache
        self.cache = load_cache(cache)

    def reading(self, question: str) -> tuple[dict | None, str]:
        """(the meaning graph, where it came from); (None, why) when there is none."""
        key = norm(question)
        if key in self.cache and not self.refresh:
            entry = self.cache[key]
            return entry["meaning"], entry.get("source", "cache")
        if self.offline:
            return None, "not in the cache, and --offline"
        m, errs = None, None
        for _ in range(2):                          # one more try, with the errors shown
            try:
                m = ask_llm(key, self.vocab, errs, m and m.get("_reply"))
            except ImportError:
                return None, "the LLM needs the anthropic package (pip install anthropic); or use --offline"
            except (RuntimeError, ValueError) as e:  # a refusal, or a reply with no JSON in it
                return None, f"the LLM gave no reading: {e}"
            except Exception as e:                   # the SDK's own errors: credentials, network, limits
                if not type(e).__module__.startswith("anthropic"):
                    raise
                return None, f"the LLM could not be reached: {type(e).__name__}: {e}"
            errs = validate(m, self.vocab)
            if not errs:
                break
        if errs:
            return None, "the LLM's reading is not valid: " + "; ".join(errs)
        m.pop("_reply", None)
        self.cache[key] = {"source": f"llm:{MODEL}", "meaning": m}
        save_cache(self.cache, self.cache_path)
        return m, f"llm:{MODEL}"

    def answer(self, m: dict) -> tuple[str | None, Store | None]:
        """The kernel's answer to a valid meaning graph, and the store it reasoned in."""
        if m.get("kind") not in ("question", "request"):
            return None, None
        from nsm_kg import situation_text          # the situation format of the cards

        store = self.kg.session(situation_text(to_graphlet(m, self.vocab)))
        q = store.fresh("q")
        facts = [("question", (q,)), ("asked", (q, f"u_{m['asked']}"))]
        for e in m.get("entities") or []:
            if e.get("value") is not None:
                row = self.kg.row(store, list(str(e["value"])), facts)
                facts.append(("written", (f"u_{e['id']}", row)))
        self.kg.tell(store, facts=[(p, a, 1.0, WORLD) for p, a in facts])
        self.kg.settle(store)
        self.kg.last = store, q
        return self.kg._answer(store, q, SimpleNamespace(as_is=False, as_set=False)), store

    def ask(self, question: str) -> dict:
        """{"meaning", "source", "errors", "lines", "answer"} for a question."""
        m, source = self.reading(question)
        if m is None:
            return {"meaning": None, "source": source, "errors": [source], "lines": [], "answer": None}
        errs = validate(m, self.vocab)
        if errs:
            return {"meaning": m, "source": source, "errors": errs, "lines": [], "answer": None}
        answer, _ = self.answer(m)
        return {"meaning": m, "source": source, "errors": [], "lines": show(m), "answer": answer}


def report(r: dict, graph: bool = False) -> list[str]:
    """The lines kg.py ask --llm prints."""
    out = []
    if r["meaning"] is not None and not r["errors"]:
        out += [f"read as ({r['source']}):"] + [f"  {line}" for line in r["lines"]]
        if graph:
            out.append("  graph: " + json.dumps(r["meaning"], ensure_ascii=False, sort_keys=True))
    else:
        out += [f"not read: {e}" for e in r["errors"]]
    if r["answer"] is not None:
        out.append(r["answer"])
    elif r["meaning"] is not None and not r["errors"] and r["meaning"].get("kind") != "none":
        out.append(NO_ANSWER)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="+")
    ap.add_argument("--offline", action="store_true", help="use only meaning_cache.json")
    ap.add_argument("--refresh", action="store_true", help="ask the LLM again, even for a question in the cache")
    ap.add_argument("--graph", action="store_true", help="print the reading as JSON too")
    ap.add_argument("--prompt", action="store_true", help="print the system prompt and stop")
    args = ap.parse_args()
    reader = Reader(offline=args.offline, refresh=args.refresh)
    if args.prompt:
        print(system_prompt(reader.vocab))
        return
    for q in args.question:
        print(q)
        for line in report(reader.ask(q), graph=args.graph):
            print("  " + line)


if __name__ == "__main__":
    main()
