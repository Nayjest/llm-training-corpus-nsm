"""Pre-registration and power, before any cloud run (experiments/README.md, rule 15).

A pre-registration is a Markdown file whose first line is the sha256 of every line
after it:

    sha256 of every line after this one: <hex> · written <time>, before any run of this launch

`seal` writes that line, `check` tests it, so a plan cannot change after its runs
begin without the change showing. `power` says what a paired design can see: the
smallest mean effect it finds with the given power (the MDE), and the power for an
effect, under the exact one-sided sign-flip test over all sign patterns of the
paired differences. A launch file may name its pre-registration (`prereg:`), and
`training.cloud up` then refuses to rent while `check` fails.

    python -m experiments.prereg seal experiments/x/PREREG.md
    python -m experiments.prereg check experiments/x/PREREG.md
    python -m experiments.prereg power --sd 5.6 --seeds 12
    python -m experiments.prereg power --diffs -5,-7,-5,-3,6,7,4,0,10,1,2,-5 --seeds 12 --effect 4
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import random
import re
import statistics
import sys
from pathlib import Path

HEAD = "sha256 of every line after this one: "
LINE = re.compile(r"^sha256 of every line after this one: ([0-9a-f]{64}) · written (.+), before any run")
EXACT_UP_TO = 16          # seeds: above this, the sign-flip p comes from random patterns


def body_hash(text: str) -> str:
    """The sha256 of every line after the first, as the file holds them (LF ends)."""
    rest = text.replace("\r\n", "\n").split("\n", 1)
    return hashlib.sha256((rest[1] if len(rest) > 1 else "").encode("utf-8")).hexdigest()


def sealed(text: str) -> tuple[str, str] | None:
    """(hash, time) of a file's line 1, or None when it has none."""
    found = LINE.match(text.replace("\r\n", "\n").split("\n", 1)[0])
    return (found.group(1), found.group(2)) if found else None


def seal(path: Path, now: dt.datetime | None = None) -> str:
    """Write line 1 over the file's body: a new line 1 when it has none, a fresh one
    when it has one (`check` first: a sealed plan that changed is a deviation)."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    body = text.split("\n", 1)[1] if sealed(text) else text
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    when = (now or dt.datetime.now().astimezone()).isoformat(timespec="minutes").replace("T", " ")
    path.write_bytes(f"{HEAD}{digest} · written {when}, before any run of this launch\n{body}".encode("utf-8"))
    return digest


def check(path: Path) -> tuple[bool, str]:
    """Whether line 1 is the hash of the rest, and what to say of it."""
    text = path.read_text(encoding="utf-8")
    found = sealed(text)
    if not found:
        return False, f"{path}: line 1 is no hash line; `seal` it"
    want, got = found[0], body_hash(text)
    if want != got:
        return False, f"{path}: the plan changed after it was sealed ({got[:12]} against line 1's {want[:12]})"
    return True, f"{path}: sealed {found[1]}, sha256 {want}"


def flip_p(diffs: list[float], rng: random.Random | None = None, draws: int = 20000) -> float:
    """The one-sided p of the paired mean being above 0: the share of sign patterns
    whose sum is at least the one observed, all 2^n of them up to `EXACT_UP_TO`
    seeds, else `draws` random ones."""
    observed = sum(diffs)
    n = len(diffs)
    if n <= EXACT_UP_TO:
        hits = sum(sum(s * d for s, d in zip(signs, diffs)) >= observed - 1e-12
                   for signs in itertools.product((1, -1), repeat=n))
        return hits / 2 ** n
    rng = rng or random.Random(0)
    hits = sum(sum(d if rng.random() < 0.5 else -d for d in diffs) >= observed - 1e-12 for _ in range(draws))
    return (hits + 1) / (draws + 1)


def power(effect: float, sd: float, seeds: int, alpha: float = 0.05, sims: int = 4000,
          seed: int = 0) -> float:
    """The share of simulated designs (paired differences drawn normal with this mean
    and sd) whose sign-flip p (as `flip_p`) is below `alpha`."""
    import numpy as np
    rng = np.random.default_rng(seed)
    if seeds <= EXACT_UP_TO:
        signs = np.array(list(itertools.product((1, -1), repeat=seeds)), dtype=np.float64)
    else:
        signs = rng.choice((1.0, -1.0), size=(20000, seeds))
    found = 0
    for start in range(0, sims, 256):
        d = rng.normal(effect, sd, size=(min(256, sims - start), seeds))
        p = ((d @ signs.T) >= d.sum(axis=1, keepdims=True) - 1e-12).mean(axis=1)
        found += int((p < alpha).sum())
    return found / sims


def mde(sd: float, seeds: int, alpha: float = 0.05, want: float = 0.8, sims: int = 4000) -> float:
    """The smallest mean effect found with power `want`, by bisection on `power`."""
    lo, hi = 0.0, 6 * sd
    for _ in range(14):
        mid = (lo + hi) / 2
        if power(mid, sd, seeds, alpha, sims) >= want:
            hi = mid
        else:
            lo = mid
    return hi


def pooled_sd(diffs: list[float]) -> float:
    """The sd of paired differences about their own mean."""
    return statistics.stdev(diffs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("seal", "check"):
        sub.add_parser(name).add_argument("path", type=Path)
    p = sub.add_parser("power", help="the MDE of a paired design, and its power for an effect")
    p.add_argument("--sd", type=float, help="sd of the paired differences")
    p.add_argument("--diffs", help="past paired differences, comma-separated: their sd is used")
    p.add_argument("--seeds", type=int, required=True)
    p.add_argument("--effect", type=float, help="also the power for this true mean effect")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--want", type=float, default=0.8, help="the power the MDE is for")
    p.add_argument("--sims", type=int, default=4000)
    a = ap.parse_args()
    if a.cmd == "seal":
        print(f"{a.path}: sealed, sha256 {seal(a.path)}")
    elif a.cmd == "check":
        ok, said = check(a.path)
        print(said)
        sys.exit(0 if ok else 1)
    else:
        if (a.sd is None) == (a.diffs is None):
            ap.error("give --sd or --diffs")
        sd = a.sd if a.sd is not None else pooled_sd([float(x) for x in a.diffs.split(",")])
        print(f"sd {sd:.3f}, {a.seeds} seeds, one-sided sign-flip test at alpha {a.alpha}")
        print(f"MDE at power {a.want:.0%}: {mde(sd, a.seeds, a.alpha, a.want, a.sims):.2f}")
        if a.effect is not None:
            print(f"power for an effect of {a.effect}: {power(a.effect, sd, a.seeds, a.alpha, a.sims):.2f}")


if __name__ == "__main__":
    main()
