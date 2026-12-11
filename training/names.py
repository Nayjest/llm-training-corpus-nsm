"""Can a model give back a name it has never seen? A direct test.

    python -m training.names                  # every finished run, on the CPU
    python -m training.names <run> [<run> ...]

Each language has one short story: a person had a book and gave it to a
woman of that language's names, then the question who gave it. The person
is, in turn, a name of that language, a name of another language (in
`train` only in that language's texts), a held-out name of names.yaml
(never in `train`), a name of the language's lists held out by the hash
(`nsm.core.names`: never in `train`, nor in 0.1.0's, which named only
the 50), and an invented one. A run is grouped by its configuration and
its dataset version. A model passes when its greedy answer is
exactly the name; the probability it gives that answer is kept too, and
whether its answer starts with the name's first token. The tokenizers'
view of the names comes first: how many tokens a name takes.
Writes `paper/tables/names.md`.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from training.common import TOKENIZERS

LANGS = ("en", "es", "pl", "uk")
HERE = Path(__file__).resolve().parent
TABLE = HERE / "paper" / "tables" / "names.md"

# The story by the giver's gender; {x} is the giver, {r} the woman who gets
# the book (the language's second name), {r_dat} her dative form.
STORY = {
    "en": {"m": "{x} had a book and gave it to {r_dat}. {r} was happy.",
           "f": "{x} had a book and gave it to {r_dat}. {r} was happy.",
           "q": "Who gave the book to {r_dat}?"},
    "es": {"m": "{x} tenía un libro y se lo dio {r_dat}. {r} se alegró.",
           "f": "{x} tenía un libro y se lo dio {r_dat}. {r} se alegró.",
           "q": "¿Quién le dio el libro {r_dat}?"},
    "pl": {"m": "{x} miał książkę i dał ją {r_dat}. {r} się ucieszyła.",
           "f": "{x} miała książkę i dała ją {r_dat}. {r} się ucieszyła.",
           "q": "Kto dał książkę {r_dat}?"},
    "uk": {"m": "{x} мав книжку й дав її {r_dat}. {r} зраділа.",
           "f": "{x} мала книжку й дала її {r_dat}. {r} зраділа.",
           "q": "Хто дав книжку {r_dat}?"},
}
# Names no language of the corpus has, in its script.
INVENTED = {
    "en": [("Zorbin", "m"), ("Kalvia", "f"), ("Tremon", "m")],
    "es": [("Zorbin", "m"), ("Kalvia", "f"), ("Tremon", "m")],
    "pl": [("Zorbin", "m"), ("Kalvia", "f"), ("Tremon", "m")],
    "uk": [("Зорбин", "m"), ("Калвія", "f"), ("Тремон", "m")],
}
GROUPS = ("a name of this language", "a name of another language", "a held-out name",
          "a held-out name of the lists", "an invented name")
OWN, OTHER = 10, 3          # names of this language; of each other language
LISTED = 3                  # held-out names of the lists, of each gender


def languages():
    from nsm.core.realize import Language
    return {lang: Language.load(lang) for lang in LANGS}


def cases(langs) -> list[tuple[str, str, str, str, str]]:
    """(language, group, text, question, answer) for every test."""
    from nsm.core import names as naming
    out = []
    for lang, L in langs.items():
        r = L.names[1]
        assert r["gender"] == "f", f"{lang}: the story's second person is a woman"
        # a name of names.yaml that the lists hold out (John) is no known one
        held = naming.held_forms(L)
        own = [n for n in L.names[2:] if n["name"] not in held][:OWN]
        # held out by the hash, and not one of names.yaml, which 0.1.0's train had
        known = {n["name"] for n in L.names}
        listed = {g: [n for n in naming.pools(L)[1].first[g] if n["name"] not in known] for g in "mf"}
        givers = {GROUPS[0]: [(n["name"], n["gender"]) for n in own],
                  GROUPS[1]: [(n["name"], n["gender"]) for other in LANGS if other != lang
                              for n in langs[other].names[2:2 + OTHER]],
                  GROUPS[2]: [(n["name"], n["gender"]) for L2 in langs.values() for n in L2.held_names],
                  GROUPS[3]: [(n["name"], g) for g in "mf"
                              for n in sorted(listed[g], key=lambda n: n["name"])[::len(listed[g]) // LISTED][:LISTED]],
                  GROUPS[4]: INVENTED[lang]}
        s = STORY[lang]
        for group, names in givers.items():
            for x, gender in names:
                fill = {"x": x, "r": r["name"], "r_dat": r["dat"]}
                out.append((lang, group, s[gender].format(**fill), s["q"].format(**fill), f"{x}."))
    return out


def tokens_table(langs) -> list[str]:
    toks = {name: Tokenizer.from_file(str(TOKENIZERS / name / "tokenizer.json"))
            for name in sorted(p.name for p in TOKENIZERS.iterdir() if (p / "tokenizer.json").exists())}

    def size(tok, name):
        return len(tok.encode(" " + name, add_special_tokens=False).ids)

    lines = ["| tokenizer | language | its names: tokens each | held-out names: tokens each |",
             "|---|---|---:|---:|"]
    for tname, tok in toks.items():
        for lang, L in langs.items():
            own = [size(tok, n["name"]) for n in L.names]
            held = [size(tok, n["name"]) for n in L.held_names]
            span = f"{min(own)}" if min(own) == max(own) else f"{min(own)}–{max(own)} (mean {sum(own) / len(own):.1f})"
            lines.append(f"| {tname} | {lang} | {span} | "
                         f"{', '.join(map(str, held))} |")
    return lines


@torch.no_grad()
def ask(run: str, tests) -> dict[tuple[str, str], list[tuple[bool, float, bool]]]:
    from training.ask import Model
    m = Model.load(run, device="cpu")
    found = defaultdict(list)
    for lang, group, text, question, gold in tests:
        prompt = f"{text}\n> {question}\n<"
        ids = [m.eos] + m.tok.encode(prompt, add_special_tokens=False)
        gold_ids = m.tok.encode(" " + gold, add_special_tokens=False)
        logp = torch.log_softmax(m.model(torch.tensor([ids + gold_ids])).logits[0].float(), -1)
        lp = sum(logp[len(ids) - 1 + i, t].item() for i, t in enumerate(gold_ids))
        first = logp[len(ids) - 1].argmax().item() == gold_ids[0]
        found[(lang, group)].append((m.answer(text, question) == gold, math.exp(lp), first))
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="*", help="run ids (default: every finished run)")
    a = ap.parse_args()
    from training.report import runs as finished
    found = a.runs or [r["id"] for r in finished()]
    done = finished()
    config = {r["id"]: f'{r["config"]["name"]} d{r["dataset"]["version"]}' for r in done}
    size = {config[r["id"]]: r["parameters"]["total"] for r in done}
    langs = languages()
    tests = cases(langs)
    per = defaultdict(list)          # (config, group) -> one share of right answers per run
    prob = defaultdict(list)
    first = defaultdict(list)       # (config, group) -> share whose answer starts with the name's first token
    for run in found:
        res = ask(run, tests)
        for group in GROUPS:
            rows = [x for lang in LANGS for x in res[(lang, group)]]
            per[(config.get(run, run), group)].append(sum(ok for ok, _, _ in rows) / len(rows))
            prob[(config.get(run, run), group)].append(sum(p for _, p, _ in rows) / len(rows))
            first[(config.get(run, run), group)].append(sum(f for _, _, f in rows) / len(rows))
        print(run, {g: f"{per[(config.get(run, run), g)][-1]:.0%}" for g in GROUPS}, flush=True)
    configs = sorted({config.get(r, r) for r in found}, key=lambda c: (size.get(c, 0), c))
    n = {g: sum(1 for t in tests if t[1] == g) for g in GROUPS}
    lines = ["# Names: can a model give back a name it never saw?", "",
             "Written by `python -m training.names`. The story, in each language: a person had a book "
             "and gave it to a woman; the question asks who gave it, and the answer is the person's "
             "name. A name of another language is in `train` only in that language's texts; a held-out "
             "name is never in `train`, nor is a held-out name of the lists (three of each gender of a "
             "language's first_names.yaml that the hash holds out); an invented one is in no text. "
             "A column is a configuration on a dataset version. Answers given exactly by greedy "
             "decoding, and the mean probability of the right answer, mean over the seeds of each "
             "configuration.", "", "## Tokens per name", "", *tokens_table(langs), "",
             "## Answers", "",
             "| giver | tests (four languages) | " + " | ".join(configs) + " |",
             "|---|---:|" + "---:|" * len(configs)]
    for g in GROUPS:
        cells = []
        for c in configs:
            share, p = per[(c, g)], prob[(c, g)]
            cells.append(f"{100 * sum(share) / len(share):.0f}% (p {sum(p) / len(p):.2f})")
        lines.append(f"| {g} | {n[g]} | " + " | ".join(cells) + " |")
    lines += ["", "## The first token of the name", "",
              "The share of answers that start with the name's first token, whatever follows it. "
              "A name that is one token of its own counts here as it does above.", "",
              "| giver | tests (four languages) | " + " | ".join(configs) + " |",
              "|---|---:|" + "---:|" * len(configs)]
    for g in GROUPS:
        cells = [f"{100 * sum(first[(c, g)]) / len(first[(c, g)]):.0f}%" for c in configs]
        lines.append(f"| {g} | {n[g]} | " + " | ".join(cells) + " |")
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(TABLE)


if __name__ == "__main__":
    main()
