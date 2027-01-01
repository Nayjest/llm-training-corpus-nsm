"""English branch worlds in a fixed-width event notation. Run from repository root."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from nsm import branches, branch_release
from nsm.core import story
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved
from nsm.core.realize import Language

STEPS, BATCH = 1024, 64
SEEDS = (11, 29, 47)
TRAIN = STEPS*BATCH//8
PLOTS = branches.SCENARIOS
CHECKS = (128, 256, 512, 768, STEPS)
LABELS = ["No.", "Yes.", "First.", "Second."]
ASK = ["Same-move?", "Item-move?", "Target-move?"]


def write(name, data):
    p = HERE/name
    assert p.resolve().parent == HERE
    tmp = p.with_suffix(".writing")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(p)


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(lang, scene):
    """Names and objects, never X/Y or scenario roles, are the entity tokens."""
    opening = scene.props[0]
    owner = lang.noun(opening.arg("holder"), "nom")
    x, y = (opening.arg(k).object for k in ("theme", "second"))
    context = [owner, "left", x, "and", y, ".", owner, "went", "away", "."]
    for move in scene.props[-2:]:
        target = (lang.noun(move.arg("agent"), "nom") if move.action == "take_from_place"
                  else move.rel+"."+move.arg("place").object)
        context.extend([move.arg("patient").object, "to", target, "."])
    out = []
    for q in scene.questions:
        prop = q.about
        item = prop.arg("theme").object
        target = (lang.noun(prop.arg("holder"), "nom") if prop.pred == "be_at"
                  else prop.rel+"."+prop.arg("place").object)
        a = (context[10], context[14]).index(item)
        b = (context[12], context[16]).index(target)
        assert bool(q.yes) == (a == b)
        out.append((context+["Item", item, "Target", target, ASK[0]], int(q.yes), 2+a, 2+b))
    return out


def generate():
    lang = Language.load("en")
    held = reserved("en")
    quota = {"train": TRAIN*3//4, "valid": 64, "probe": 64}
    split = {k: [] for k in quota}
    seen = set()
    vocab = {t: i for i, t in enumerate(LABELS+ASK)}
    for plot in PLOTS:
        count = Counter()
        for i in range(50000):
            salt = f"pilot-40/{plot}/{i}"
            a = branches.draw(plot, "XY", salt)
            pair = tuple(sorted(a.props[0].arg(k).object for k in ("theme", "second")))
            part = branch_release.split(*pair)
            if count[part] == quota[part]:
                continue
            scenes = [a, branches.draw(plot, "YX", salt)]
            sides, why = branches.render(lang, scenes, salt)
            if why:
                continue
            tags = story.shown_traits(a.props) | {f"scene:{plot}"}
            if any(held.shows(Item("branch", text=t+"\n"+"\n".join(q for q, _ in qa), tags=tags, plain=t))
                   for t, qa in sides):
                continue
            left, right = [project(lang, s) for s in scenes]
            key = tuple(left[0][0][:18])
            if key in seen:
                continue
            seen.add(key)
            rows = []
            for l, r in zip(left, right, strict=True):
                assert l[0][18:] == r[0][18:] and l[1] != r[1]
                for prompt, *answers in (l, r):
                    rows.append([vocab.setdefault(t, len(vocab)) for t in prompt]+answers)
            split[part].append((i, pair, rows))
            count[part] += 1
            if count == quota:
                break
        assert count == quota, count
        print(plot, count, flush=True)
    arrays = {}
    for k, entries in split.items():
        arrays[k] = np.asarray([t[2] for t in entries], np.int16).reshape(2, -1, 8, 26)
        arrays[k+"_salts"] = np.asarray([t[0] for t in entries], np.int32).reshape(2, -1)
        arrays[k+"_pairs"] = np.asarray([[vocab[x] for x in t[1]] for t in entries], np.int16).reshape(2, -1, 2)
    arrays["vocab"] = np.asarray(list(vocab))
    return arrays


def signatures(arrays):
    return {k: hashlib.sha256(arrays[k].tobytes()).hexdigest() for k in sorted(arrays)}


if __name__ == "__main__":
    data = generate()
    print(len(data["vocab"]), data["train"].shape)
    np.savez_compressed(HERE/"worlds.npz", **data)
    write("worlds.json", dict(arrays=signatures(data), generator=sha(HERE/"worlds.py"),
                              nsm={p: sha(HERE.parents[1]/"nsm"/p) for p in ("branches.py", "branch_release.py")}))
