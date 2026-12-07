"""Generator capacity: how many unique stories so many draws give.

    python -m nsm.capacity
    python -m nsm.capacity --no-speed      # the curve alone (`nsm.check`)

First the speed: 3,000 scenes per language, the four languages in
parallel, in scenes per second — it depends on the machine and on its
load, so it means something only when nothing else runs.
Then the uniqueness curve: each language's stories are drawn in chunks
of `STEP`, one seed per chunk (`nsm.release.closed`), and the unique
texts are counted at each of `MARKS` — the table in README §4
"Generator capacity". The chunks of all languages share one pool.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from nsm.core.realize import Language
from nsm.release import closed

MARKS = (1000, 5000, 20000, 50000, 100000, 200000)
STEP = 1000                 # scenes per chunk, one seed each
SPEED = 3000                # scenes per language for the speed
SPEED_SEED = 10 ** 7


def texts(code: str, seed: int) -> list[str]:
    """One chunk's story texts. Runs in a worker process."""
    return [item.text for item in closed(["stories"], code, STEP, [seed])]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-speed", action="store_true", help="the uniqueness curve only")
    a = ap.parse_args()
    codes = Language.available()
    with ProcessPoolExecutor() as pool:
        start = time.time()
        futures = {code: pool.submit(closed, ["stories"], code, SPEED, [SPEED_SEED])
                   for code in codes} if not a.no_speed else {}
        for code, future in futures.items():
            future.result()
            print(code, "speed", round(SPEED / (time.time() - start)), flush=True)
        # every chunk at once: no language waits for the last chunks of the one before
        chunks = {code: [pool.submit(texts, code, seed) for seed in range(0, MARKS[-1], STEP)]
                  for code in codes}
        for code in codes:
            seen: set[str] = set()
            row = []
            for n, future in enumerate(chunks[code], 1):
                seen.update(future.result())
                chunks[code][n - 1] = None      # counted: let its texts go
                if n * STEP in MARKS:
                    row.append(len(seen))
            print(code, row, flush=True)


if __name__ == "__main__":
    main()
