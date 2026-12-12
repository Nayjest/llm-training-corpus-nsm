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
whose source is "hand-written" were written by hand to the same prompt; run with an
LLM configured and --refresh to replace them with the LLM's own.

The LLM is called through ai-microcore (`pip install ai-microcore`), configured by the
.env file at the root of the repository (or the file named by NSM_MEANING_ENV):
LLM_API_TYPE, LLM_API_KEY, MODEL and the rest of microcore's settings. Any provider microcore supports will do. Nothing else here
needs anything outside the standard library. See MEANING.md for the whole approach.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build import prime_table  # noqa: E402
from engine import Ent, Graphlet, Stmt  # noqa: E402
from kg import KG, WORLD, Knowledge, Store, load, parse  # noqa: E402

CACHE = HERE / "meaning_cache.json"
PROMPT = HERE / "meaning_prompt.md"
# the LLM's settings, for ai-microcore: the .env at the repository root, or another file
# named by NSM_MEANING_ENV (a relative path is from the directory the command is run in)
ENV_FILE = Path(os.environ.get("NSM_MEANING_ENV") or HERE.parent / ".env").resolve()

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
    errs += time_line(m)
    errs += rule_links(m)
    asked = m.get("asked")
    stmt_ids = {s["id"] for s in stmts if isinstance(s, dict) and isinstance(s.get("id"), str)}
    if kind == "question" and asked in stmt_ids:
        pass                                         # a yes/no question: is that statement so?
    elif kind in ("question", "request"):
        if asked not in {e["id"] for e in ents if isinstance(e, dict) and "id" in e}:
            errs.append(f"a {kind} must name the entity it asks for in `asked` (or, for a yes/no "
                        f"question, the statement it asks about), not {asked!r}")
        elif not any(asked in (s.get("roles") or {}).values() for s in stmts if isinstance(s, dict)
                     and isinstance(s.get("roles"), dict)):
            errs.append(f"the entity asked for, {asked!r}, must have a role in a statement: "
                        "say what it is or what is done with it")
        if any(isinstance(e, dict) and e.get("id") == asked and e.get("value") is not None for e in ents):
            errs.append(f"the entity asked for, {asked!r}, has a value: the reading must not answer")
    elif asked is not None:
        errs.append("only a question or a request asks for something")
    return errs


def time_line(m: dict) -> list[str]:
    """What is wrong with the time links. "s2 AFTER s1" and "s1 BEFORE s2" both say that s2
    happens right after s1 (each is a moment of time.kg), so the links must make one line:
    no statement right after two others, or right before two, and no circle."""
    stmts = {s.get("id") for s in m.get("statements") or [] if isinstance(s, dict)}
    prev, nxt, errs = {}, {}, []
    for link in m.get("links") or []:
        if not isinstance(link, dict) or link.get("rel") not in ("BEFORE", "AFTER"):
            continue
        a, b = link.get("from"), link.get("to")
        if a not in stmts or b not in stmts:
            errs.append(f"a {link.get('rel')} link joins two statements: {link!r}")
            continue
        if link["rel"] == "AFTER":
            a, b = b, a                              # a is right before b
        if prev.get(b, a) != a:
            errs.append(f"{b} comes right after both {prev[b]} and {a}: link each statement "
                        "only to the one just before it in time")
        elif nxt.get(a, b) != b:
            errs.append(f"{a} comes right before both {nxt[a]} and {b}: link each statement "
                        "only to the one just after it in time")
        prev[b], nxt[a] = a, b
    for start in nxt:
        seen, x = set(), start
        while x in nxt and x not in seen:
            seen.add(x)
            x = nxt[x]
        if x == start:
            errs.append(f"the time links go round in a circle through {start}")
            break
    return errs


def rule_links(m: dict) -> list[str]:
    """What is wrong with the IF links: "c IF a" says that c is so if a is, so both ends
    are statements, and a statement is not a condition of itself."""
    stmts = {s.get("id") for s in m.get("statements") or [] if isinstance(s, dict)}
    errs = []
    for link in m.get("links") or []:
        if not isinstance(link, dict) or link.get("rel") != "IF":
            continue
        if link.get("from") not in stmts or link.get("to") not in stmts:
            errs.append(f"an IF link joins two statements, the conclusion (from) and a condition (to): {link!r}")
        elif link["from"] == link["to"]:
            errs.append(f"{link['from']} is linked IF to itself: a statement is not its own condition")
    return errs


# --- a reading as facts, and back as text ---------------------------------------------

def to_graphlet(m: dict, vocab: Vocabulary, prefix: str = "u_") -> Graphlet:
    """The meaning graph as a situation of nsm_kg.py. Ids get a prefix (u_ for the question,
    g1_, g2_ ... for what was told before it), so that they cannot meet the kernel's own
    nodes or another reading's."""
    u = (prefix + "{}").format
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
            kind = " ".join([x.lower() for x in e.get("mods") or []] + ([e["is"]] if e.get("is") else []))
            return "?" + (f" ({kind})" if kind else "")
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
        asked = "?" if s["id"] == m.get("asked") else ""          # a yes/no question: is it so?
        out.append(f"{s['id']}{asked}: [{pred}]{mods} {roles}".rstrip())
    conditions = {}                                  # the rules: "if: s1, s2 -> s3"
    for link in m.get("links") or []:
        if isinstance(link, dict) and link.get("rel") == "IF":
            conditions.setdefault(link.get("from"), []).append(link.get("to"))
    for c, cs in conditions.items():
        out.append(f"if: {', '.join(cs)} -> {c}")
    nxt = {}                                         # the time line: "time: s1 > s2 > s3"
    for link in m.get("links") or []:
        if isinstance(link, dict) and link.get("rel") in ("BEFORE", "AFTER"):
            a, b = link.get("from"), link.get("to")
            nxt.update({a: b} if link["rel"] == "BEFORE" else {b: a})
    for start in [a for a in nxt if a not in nxt.values()]:
        line, x = [start], start
        while x in nxt and len(line) <= len(nxt):
            x = nxt[x]
            line.append(x)
        out.append("time: " + " > ".join(line))
    return out


# --- the LLM ----------------------------------------------------------------------

def system_prompt(vocab: Vocabulary) -> str:
    return (PROMPT.read_text(encoding="utf-8")
            + "\n\n# PRIMES\n\n" + ", ".join(vocab.primes)
            + "\n\n# CONCEPTS\n\n" + ", ".join(vocab.concepts) + "\n")


def prompt_id(vocab: Vocabulary) -> str:
    """A short hash of the system prompt. A cached reading keeps the one it was read with,
    so readings made with an older prompt can be found and read again."""
    return hashlib.sha256(system_prompt(vocab).encode("utf-8")).hexdigest()[:8]


def first_json(text: str):
    """The first JSON object in text (the reply may wrap it in a code fence)."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    return json.JSONDecoder().raw_decode(text[start:])[0]


class LLMUnavailable(Exception):
    """The LLM cannot be asked: no ai-microcore, no settings, or the call failed."""


_configured: Path | None = None


def configure(env_file: Path = ENV_FILE) -> str:
    """Set up ai-microcore from env_file, once; the model's name."""
    global _configured
    try:
        import microcore as mc
    except ImportError as e:
        raise LLMUnavailable("the LLM is called through ai-microcore: pip install ai-microcore") from e
    if _configured != env_file:
        if not env_file.is_file():
            raise LLMUnavailable(f"no {env_file}: write LLM_API_TYPE, LLM_API_KEY and MODEL there "
                                 "(see graph/MEANING.md), or use --offline")
        try:
            # microcore's request log would print the whole system prompt on every call;
            # the reading is shown back here instead
            mc.configure(USE_DOT_ENV=True, DOT_ENV_FILE=str(env_file), USE_LOGGING=False)
        except mc.LLMConfigError as e:
            raise LLMUnavailable(f"{env_file}: {e}") from e
        _configured = env_file
    return mc.config().MODEL or str(mc.config().LLM_API_TYPE)


def ask_llm(question: str, vocab: Vocabulary, errors: list[str] | None = None, previous: str | None = None,
            env_file: Path = ENV_FILE) -> tuple[str, dict]:
    """The LLM's reply to a question, and what the call cost. With errors, it is shown its
    previous reply and what was wrong with it, and asked again."""
    configure(env_file)
    import microcore as mc

    messages = [mc.SysMsg(system_prompt(vocab)), mc.UserMsg(question)]
    if errors:
        messages += [mc.AssistantMsg(previous),
                     mc.UserMsg("The reading is not valid:\n- " + "\n- ".join(errors)
                                + "\nWrite the whole reading again, as one JSON object.")]
    t0 = time.perf_counter()
    try:
        response = mc.llm(messages, retries=1)
    except Exception as e:                           # the provider's errors: credentials, network, limits
        raise LLMUnavailable(f"{type(e).__name__}: {e}") from e
    return str(response), usage_of(response, time.perf_counter() - t0)


def parse_reply(text: str) -> dict | None:
    """The reading in a reply; None when it holds no JSON object."""
    try:
        reading = first_json(text)
    except ValueError:
        return None
    return reading if isinstance(reading, dict) else None


USAGE = ("prompt_tokens", "cache_read_input_tokens", "completion_tokens", "reasoning_tokens")


def usage_of(response, seconds: float) -> dict:
    """What one call cost: its tokens as the provider counts them, and its time."""
    got = getattr(response, "usage", None) or {}
    out = {k: int(got[k]) for k in USAGE if isinstance(got, dict) and got.get(k) is not None}
    out.update(calls=1, seconds=round(seconds, 2))
    return out


def add_usage(a: dict | None, b: dict) -> dict:
    out = dict(a or {})
    for k, v in b.items():
        out[k] = round(out.get(k, 0) + v, 2)
    return out


# --- the cache ------------------------------------------------------------------------

def load_cache(path: Path = CACHE) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_cache(cache: dict, path: Path = CACHE) -> None:
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


# --- answering --------------------------------------------------------------------------

class Reader:
    """Reads a question into a meaning graph (cache, then LLM) and answers it with the kernel."""

    def __init__(self, kg: KG | None = None, offline: bool = False, refresh: bool = False, cache: Path = CACHE,
                 env_file: Path = ENV_FILE):
        self.kg = kg or KG(load())
        self.vocab = Vocabulary(self.kg)
        self.offline, self.refresh, self.cache_path, self.env_file = offline, refresh, cache, env_file
        self.cache = load_cache(cache)
        self.last_usage = None                      # what the last call to the LLM cost

    def read_llm(self, question: str) -> dict:
        """A new cache entry for a question: the LLM's reading, checked, with one more try
        when it is refused. A reading that is still refused is kept too, with its errors
        (and "meaning": null when the reply held no JSON object), so that a rerun asks
        nothing again. Raises LLMUnavailable when the LLM cannot be asked. Touches no
        state, so several questions can be read at once (meaning_eval.py)."""
        key = norm(question)
        model = configure(self.env_file)
        reply, m, errs, usage = None, None, None, None
        for _ in range(2):                          # one more try, with the errors shown
            reply, cost = ask_llm(key, self.vocab, errs, reply, self.env_file)
            usage = add_usage(usage, cost)
            m = parse_reply(reply)
            errs = ["the reply holds no JSON object"] if m is None else validate(m, self.vocab)
            if not errs:
                break
        entry = {"source": f"llm:{model}", "prompt": prompt_id(self.vocab), "meaning": m, "usage": usage}
        if errs:
            entry["errors"] = errs
        return entry

    def keep(self, question: str, entry: dict) -> None:
        self.cache[norm(question)] = entry
        save_cache(self.cache, self.cache_path)

    def entry(self, question: str) -> tuple[dict | None, str]:
        """(the cache entry of a question, read by the LLM if it is not there yet, ""),
        or (None, why) when there is none."""
        key = norm(question)
        if key in self.cache and not self.refresh:
            return self.cache[key], ""
        if self.offline:
            return None, "not in the cache, and --offline"
        self.last_usage = None
        try:
            entry = self.read_llm(key)
        except LLMUnavailable as e:
            return None, f"the LLM gave no reading: {e}"
        self.last_usage = entry["usage"]
        self.keep(key, entry)
        return entry, ""

    def told(self, given=(), facts=()) -> Store:
        """A store with readings told in it (statements: a theory, say), each with its own
        prefix, and more facts (("assume", ("open",)), say); thought through."""
        from nsm_kg import situation_text          # the situation format of the cards

        store = self.kg.session("".join(situation_text(to_graphlet(g, self.vocab, f"g{i}_"))
                                        for i, g in enumerate(given, 1)))
        written = []
        for i, g in enumerate(given, 1):
            written += self.written(store, g, f"g{i}_")
        self.kg.tell(store, facts=[(p, a, 1.0, WORLD) for p, a in list(facts) + written])
        self.kg.settle(store)
        return store

    def written(self, store: Store, m: dict, prefix: str) -> list:
        """The facts of the numbers a reading writes with digits: each is a row (digits.kg)."""
        facts = []
        for e in m.get("entities") or []:
            if e.get("value") is not None:
                row = self.kg.row(store, list(str(e["value"])), facts)
                facts.append(("written", (f"{prefix}{e['id']}", row)))
        return facts

    def answer(self, m: dict, given=(), facts=(), store: Store | None = None) -> tuple[str | None, Store | None]:
        """The kernel's answer to a valid meaning graph, and the store it reasoned in. What
        was told before it (given readings and facts, or a store made by `told`) is
        thought through with it."""
        if m.get("kind") not in ("question", "request"):
            return None, None
        from nsm_kg import situation_text

        # As a template's question is asked (KG.read): its facts are added to a copy of
        # what was told, and thought through from there. They are about the question's own
        # nodes, so nothing concluded before rests on their absence, and the store need
        # not be thought over from the start (KG.tell would).
        store = (store or self.told(given, facts)).copy()
        kb = Knowledge()
        parse(situation_text(to_graphlet(m, self.vocab)), "question", kb)
        q = store.fresh("q")
        more = [("question", (q,)), ("asked", (q, f"u_{m['asked']}"))] + self.written(store, m, "u_")
        for f in kb.facts + [(p, (WORLD, *a), 1.0) for p, a in more]:
            store.add(*f)
        self.kg._run(store)
        self.kg.settle(store)
        self.kg.last = store, q
        return self.kg._answer(store, q, SimpleNamespace(as_is=False, as_set=False)), store

    def reading(self, text: str) -> tuple[dict | None, str, list[str]]:
        """(a valid meaning graph of a text, its source, []), or (None or the invalid
        graph, source, errors)."""
        entry, why = self.entry(text)
        if entry is None:
            return None, why, [why]
        m, source = entry["meaning"], entry.get("source", "cache")
        if m is None:                               # the LLM's reply held no reading
            return None, source, entry.get("errors") or ["no reading"]
        return m, source, validate(m, self.vocab)  # (checked again: the vocabulary may have changed)

    def ask(self, question: str, given=(), facts=()) -> dict:
        """{"meaning", "source", "errors", "lines", "answer"} for a question; given: texts
        told before it (a theory), each read the same way."""
        before = []
        for text in given:
            g, source, errs = self.reading(text)
            if errs:
                return {"meaning": None, "source": source, "errors": [f"(told before) {e}" for e in errs],
                        "lines": [], "answer": None}
            before.append(g)
        m, source, errs = self.reading(question)
        if errs:
            return {"meaning": m, "source": source, "errors": errs, "lines": [], "answer": None}
        answer, _ = self.answer(m, before, facts)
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
    ap.add_argument("question", nargs="*")
    ap.add_argument("--offline", action="store_true", help="use only meaning_cache.json")
    ap.add_argument("--refresh", action="store_true", help="ask the LLM again, even for a question in the cache")
    ap.add_argument("--graph", action="store_true", help="print the reading as JSON too")
    ap.add_argument("--prompt", action="store_true", help="print the system prompt and stop")
    ap.add_argument("--given", action="append", default=[],
                    help="a text told before the questions (a theory of facts and rules), read the same way")
    ap.add_argument("--open", action="store_true",
                    help="open world: what the theory does not say is unknown, not false")
    args = ap.parse_args()
    reader = Reader(offline=args.offline, refresh=args.refresh)
    if args.prompt:
        print(system_prompt(reader.vocab))
        return
    if not args.question:
        ap.error("give a question")
    for text in args.given:
        g, source, errs = reader.reading(text)
        print(text)
        print("\n".join(f"  not read: {e}" for e in errs) if errs else
              "\n".join([f"  read as ({source}):"] + [f"    {line}" for line in show(g)]))
    facts = [("assume", ("open",))] if args.open else []
    for q in args.question:
        print(q)
        for line in report(reader.ask(q, args.given, facts), graph=args.graph):
            print("  " + line)


if __name__ == "__main__":
    main()
