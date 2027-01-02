"""Reproduce the two tables directly from frozen predictions and schedules on CPU."""
from collections import Counter

import numpy as np
import release
import train as t
from worlds import HERE, PLOTS, SEEDS, STEPS, BATCH, CHECKS, sha, signatures, read


def verify(pred, labels, score):
    correct = np.asarray(pred) == labels
    assert len(pred) == len(labels)
    for metric, n in t.counts(correct).items():
        assert score[metric] == n
    if "plots" in score:
        for plot, hits in zip(PLOTS, np.split(correct, 2), strict=True):
            assert score["plots"][plot] == t.counts(hits)
    return correct


def pairs(rows, release_text=False):
    # For the compact format drop only the two exchanged item positions.
    # In full text, identify a pair by the two original row IDs.
    if release_text:
        # A question appears twice per 1,024-row epoch.
        ids = rows.reshape(-1).astype(int)
        distinct = (ids//2)+(np.arange(len(ids))//1024)*512
        batch = np.arange(len(ids))//BATCH
    else:
        x = rows.reshape(-1, 24)
        batch = np.arange(len(x))//BATCH
        direct = x[:, 22] == 4
        key = np.ascontiguousarray(np.delete(x[direct, :23], [10, 14], axis=1))
        distinct = key.view(np.dtype((np.void, key.strides[0]))).ravel()
        batch = batch[direct]
    sort = np.argsort(distinct)
    together = distinct[sort[:-1]] == distinct[sort[1:]]
    same = batch[sort[:-1]] == batch[sort[1:]]
    assert not (together[1:] & together[:-1]).any()
    return np.array([int(together.sum())*2, int((together & same).sum())*2, len(sort)])


def verify_schedule(run, source):
    rows, _ = t.schedule(source, run["seed"], run["settings"])
    assert run["positions"] == STEPS*BATCH*23 and run["answers"] == STEPS*BATCH
    assert Counter(map(str, rows[:, :, 23].ravel())) == run["labels"]
    return pairs(rows)


def aggregate(group, part, field):
    return sum(row[part][field] for row in group)


def join(values):
    return " / ".join(map(str, values))


def format_pairs(totals):
    return f"{100*totals[0]/totals[2]:.1f}% / {100*totals[1]/totals[2]:.1f}%"


def canonical(lines):
    result, decision = read("results.json"), read("selection.json")
    data = dict(np.load(HERE/"worlds.npz"))
    assert signatures(data) == read("worlds.json")["arrays"]
    assert t.manifest() == read("manifest.json")
    scores = result["scores"]
    assert list(scores) == list(t.ARMS)
    final = {arm: sum(r["checkpoints"][str(STEPS)]["both"] for r in group) for arm, group in scores.items()}
    assert decision["validation_pairs"] == {arm: final[arm] for arm in t.ARMS[:-1]}
    assert decision["choice"] == t.choose(decision["validation_pairs"])
    lines.extend(["## Canonical prompts",
        "",
        "Each run used 1,507,328 non-padding input positions and 65,536 answer tokens.",
        "All six arms use a small answer-only decoder. E40 approximates shuffling",
        "in the main trainer. E44 and E45 spent 16,384 of the answers on roles.",
        "The twins column gives the percentage of direct rows with an opposite prompt in",
        "the run and in the same batch. The control reorders the opening list.",
        "Stable counts unchanged predictions, including unchanged errors.",
        "",
        "| Arm | Twins, any / batch | Valid pairs /1,536 | Probe exact /3,072 | Pairs /1,536 | Both wrong /1,536 | All 8 /384 | Control pairs /1,536 | Stable /3,072 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    detail = []
    for arm, group in scores.items():
        assert [r["seed"] for r in group] == list(SEEDS)
        match = np.zeros(3, np.int64)
        stable = miss = 0
        best = {k: [] for k in PLOTS}
        for row in group:
            assert row["manifest"] == sha(HERE/"manifest.json") and row["params"] == 113884
            assert row["settings"] == t.treatment(arm, decision["choice"])
            match += verify_schedule(row, data["train"])
            history = row["checkpoints"]
            assert list(map(int, history)) == list(CHECKS)
            verify(row["valid"], data["valid"].reshape(-1, 26)[:, 23], history[str(STEPS)])
            for k in PLOTS:
                best[k].append(max(step["plots"][k]["exact"] for step in history.values()))
                assert best[k][-1] < .9*512
            for part in ("probe", "control"):
                guesses = row[part]["predictions"]
                correct = verify(guesses, data["probe"].reshape(-1, 26)[:, 23], row[part])
                if part == "probe":
                    miss += int((~correct).reshape(-1, 2).all(axis=1).sum())
            stable += int((np.array(row["probe"]["predictions"]) == row["control"]["predictions"]).sum())
        lines.append(f"| {arm} | {format_pairs(match)} | {final[arm]} | {aggregate(group, 'probe', 'exact')} "
                     f"| {aggregate(group, 'probe', 'both')} | {miss} | {aggregate(group, 'probe', 'full')} "
                     f"| {aggregate(group, 'control', 'both')} | {stable} |")
        detail.append(f"| {arm} | {join(best[PLOTS[0]])} | {join(best[PLOTS[1]])} "
                      f"| {join(r['probe']['exact'] for r in group)} | {join(r['probe']['both'] for r in group)} |")
    lines.extend(["", "No seed reached 90% on either plot at steps 128, 256, 512, 768",
        "or 1,024. The table gives best validation by plot, then final probe",
        "counts over both plots, in seed order 11 / 29 / 47.",
        "",
        "| Arm | Holder /512 | Position /512 | Probe exact /1,024 | Probe pairs /512 |",
        "|---|---|---|---|---|", *detail, "",
        "The validation tie between E40 and E41 selected full exposure. E43",
        "tied E42, so E45 used paired batches and role practice without the",
        "extra loss. E45 won on validation pairs. On probe its 58 jointly",
        "correct pairs came with 53 jointly wrong pairs. A constant answer",
        "already gets 1,536 individual answers right. E45 added five and",
        "changed 440 answers when only the initial list order changed.",
        "No arm solved a whole group. There are only 12 probe object pairs,",
        "shared across templates and seeds. These counts are dependent.",
        "",
        f"Elapsed {result['seconds']:.1f} s on {result['device']}, peak allocated {result['peak_mib']} MiB.", ""])


def full_text(lines):
    data = dict(np.load(HERE/"release.npz"))
    result = read("release_results.json")
    assert result["manifest"] == sha(HERE/"release_manifest.json")
    assert signatures(data) == read("release_manifest.json")["arrays"]
    scores = result["scores"]
    lines.extend(["## Full English texts, datasets-v0.37.0",
        "", "Each arm used the same 1,024 training records in 64 passes per seed.",
        "Each run had 4,421,504 non-padding input positions, 559,232 padding",
        "positions and 65,536 answers. Both arms include all twins each pass.",
        "Entries give exact answers, jointly correct pairs and complete groups.",
        "Extra uses full English versions of the canonical probe setups.",
        "",
        "| Arm | Twins, any / batch | Train /3,072 /1,536 /384 | Valid /192 /96 /24 | Probe /192 /96 /24 | Extra /3,072 /1,536 /384 |",
        "|---|---|---|---|---|---|"])
    assert list(scores) == list(release.ARMS)
    parts = ("train", "valid", "probe", "extra")
    for arm, group in scores.items():
        assert [r["seed"] for r in group] == list(SEEDS)
        match = np.zeros(3, np.int64)
        tracked = data["train"].copy()
        tracked[:, -3] = np.arange(len(tracked))
        for row in group:
            assert row["positions"] == 4421504 and row["padding"] == 559232 and row["answers"] == STEPS*BATCH
            start = t.ROLE_STEPS if arm == "E45" else 0
            ids = release.schedule(tracked, row["seed"], arm)[start:, :, -3]
            match += pairs(ids, release_text=True)
            for part in parts:
                verify(row[part]["predictions"], data[part][:, -3], row[part])
            for part, runs in row["roles"].items():
                for i, stats in enumerate(runs):
                    verify(stats["predictions"], data[part][:, -2+i], stats)
        cells = [join(aggregate(group, part, field) for field in ("exact", "both", "full")) for part in parts]
        lines.append(f"| {arm} | {format_pairs(match)} | "+" | ".join(cells)+" |")
    lines.extend(["", "Role questions at step 256 in E45, by seed. The two tasks ask",
        "which of the last two actions mentions the object or the target.",
        "The final columns show direct answers at step 1,024.",
        "",
        "| Seed | Train object /1,024 | Train target /1,024 | Valid object /64 | Valid target /64 | Train E45 exact /1,024 | Extra E45 exact /1,024 | Extra E40 pairs /512 | Extra E45 pairs /512 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for left, right in zip(*scores.values(), strict=True):
        hits = [str(x["exact"]) for p in ("train", "valid") for x in right["roles"][p]]
        lines.append(f"| {right['seed']} | "+" | ".join(hits)+f" | {right['train']['exact']} | "
                     f"{right['extra']['exact']} | {left['extra']['both']} | {right['extra']['both']} |")
    lines.extend(["", f"Elapsed {result['seconds']:.1f} s on {result['device']}, peak allocated {result['peak_mib']} MiB.", ""])


def report():
    lines = ["# E40–E45 · Matched-token results", "",
             "**Keep the current trainer.** E45 led on validation pairs but gained",
             "little on individual answers. No arm solved an entire eight-question",
             "group on either probe. The release runs struggled to learn the",
             "training questions themselves. This leaves transfer unresolved.", ""]
    canonical(lines)
    full_text(lines)
    repeat = read("repeat.json")
    assert repeat["weights"] == read("results.json")["scores"]["E43"][0]["weights"]
    assert repeat["identical_predictions_and_losses"]
    lines.extend(["E45 got 95 of 192 published probe questions right against E40's 96.",
        "On the larger set seed 47 supplied 85 of the 89 successful pairs.",
        "The object role stayed within one answer of half even on train.",
        "First establish reliable learning of that role in the training format",
        "before testing transfer or spending more on pair losses.",
        "",
        f"A separate seed-11 replay ({repeat['seconds']:.1f} s) reproduced the canonical E43 weights",
        "bit for bit and all full-text E45 logged losses and predictions. Paid cost $0.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    (HERE/"RESULTS.md").write_text(report(), encoding="utf-8", newline="\n")
