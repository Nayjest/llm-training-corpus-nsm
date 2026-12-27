"""The probe's held-out facts asked in chat, as the probe asks them and with the digits first.

    python -m training.skills_over_text.held_facts <run> [<run> ...] [--weights best]

The release holds 3 + 4 = 7, 2 + 6 = 8 and 6 × 7 = 42 out of its train
records (`nsm/release.py`, `PROBE`); the probe asks them, 80 `arithmetic`
records a language, 26 in digits and 54 in words. They are not held out
of training altogether: before #426 the skill stream drew them
(`add_small`, `mul_table`, `sub_small` and their kinds in words), and the
release's train shows them inside the steps of other records (about 70 a
language in 0.17.0), so those runs are asked facts they have seen. The
stream now draws such a problem again (`data.PROBE_FACTS`). Each is asked in the chat
template twice: as the probe asks it, and with the sentence that asks
for the problem in digits first after the question (datasets 0.18.0's
`via` form: «Помнож десять на чотири. Спершу запиши цифрами.» →
«10*4=40, тобто сорок.»). A reply is right when the last part of it
(after its last comma, semicolon, colon or equals sign) says the fact's
answer, in digits or in words (`number_words.read`); `in kind` counts
the right replies that say it in the notation the question was asked in.

Into the run's summary.json as `held_facts` (`held_facts_best` with
`--weights best`), by the notation of the question and the way it was
asked: [right, right in kind, asked]; the replies in `held_facts.jsonl`.
"""

from __future__ import annotations

import argparse
import re

from nsm.chat import messages_of, system_lines_for
from nsm.core import number_words
from nsm.core.realize import Language
from training import data, tokenizer
from training.bench import generate_chat
from training.common import CHECKPOINTS, END, RUNS, read_json, write_json

# the sentence the `via` form adds to a question in words, in each language: of the grammar's
# `symbolic.words.via`, the one that asks to write the digits (German and French since 0.19.0)
VIA = {"uk": "Спершу запиши цифрами.", "en": "Write it in digits first.",
       "es": "Escríbelo primero con cifras.", "pl": "Zapisz to najpierw cyframi.",
       "de": "Schreib es zuerst in Ziffern.", "fr": "Écris-le d'abord en chiffres."}
DIGIT = re.compile(r"\d+")


def said(lang: Language, text: str) -> tuple[list[int], list[int]]:
    """The numbers the last part of a reply says, in digits and in words."""
    last = re.split(r"[,;:=]", text)[-1]
    return [int(x) for x in DIGIT.findall(last)], number_words.read(lang, last)


def asked(langs: list[str], tok) -> list[dict]:
    """The probe's held-out facts: each record's question, its answer, its notation."""
    found = []
    for lang in langs:
        for rec in data.encode(tok, lang, "probe", data.types(lang)):
            if rec.type != "arithmetic":
                continue
            messages = messages_of(rec.text, system_lines_for(lang)) or []
            user = next((i for i, m in enumerate(messages) if m["role"] == "user"), None)
            if user is None or user + 1 >= len(messages):
                continue
            answer = messages[user + 1]["content"]
            digits, words = said(Language.load(lang), answer)
            value = (digits or words or [None])[-1]
            if value is None:
                continue
            found.append({"lang": lang, "head": messages[:user], "question": messages[user]["content"],
                          "answer": answer, "value": value,
                          "notation": "digits" if DIGIT.search(messages[user]["content"]) else "words"})
    return found


def main() -> None:
    from transformers import Qwen3ForCausalLM

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--weights", default="final", choices=("final", "best"))
    a = ap.parse_args()
    end = "" if a.weights == "final" else f"_{a.weights}"
    for run in a.runs:
        info = read_json(RUNS / run / "run.json")
        tok = tokenizer.load(info["tokenizer"]["name"])
        eos, stop = data.eos_id(tok), tok.token_to_id(END)
        model = Qwen3ForCausalLM.from_pretrained(CHECKPOINTS / run / a.weights).cuda()
        langs = info["config"]["data"]["languages"]
        facts = asked(langs, tok)
        rows, totals = [], {}
        for how in ("plain", "via"):
            prompts = [data.chat_prompt(f["head"] + [{"role": "user", "content": f["question"] if how == "plain"
                                                      else f"{f['question']} {VIA[f['lang']]}"}]) for f in facts]
            replies, ended = generate_chat(model, tok, eos, stop, prompts)
            for f, reply, done in zip(facts, replies, ended):
                digits, words = said(Language.load(f["lang"]), reply)
                right = f["value"] in (digits[-1:] + words[-1:])
                in_kind = right and f["value"] in (digits[-1:] if f["notation"] == "digits" else words[-1:])
                t = totals.setdefault(f["notation"], {}).setdefault(how, [0, 0, 0])
                t[0], t[1], t[2] = t[0] + right, t[1] + in_kind, t[2] + 1
                rows.append({"lang": f["lang"], "notation": f["notation"], "how": how, "question": f["question"],
                             "answer": f["answer"], "reply": reply, "ended": done, "right": right,
                             "in_kind": in_kind})
        out = RUNS / run / "eval" / f"d{info['dataset']['version']}"
        with (out / f"held_facts{end}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(__import__("json").dumps(r, ensure_ascii=False) + "\n")
        summary = read_json(out / "summary.json")
        summary[f"held_facts{end}"] = totals
        write_json(out / "summary.json", summary)
        print(f"{run} ({a.weights}): " + "; ".join(
            f"{n} {h} {v[0]}/{v[2]}" for n, by in sorted(totals.items()) for h, v in by.items()), flush=True)
        del model


if __name__ == "__main__":
    main()
