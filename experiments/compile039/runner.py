"""Isolate the cold caches. Reuse each only on the same host, in a fresh process."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def main(size):
    dst = Path(__file__).parent / "results" / size
    dst.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as root:
        failed = set()
        for policy, phase in [("static", "cold"), ("rows", "cold"), ("rows", "cached"), ("static", "cached")]:
            if policy in failed or time.monotonic()-start > 1040:
                continue
            env = os.environ.copy()
            for var in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
                path = Path(root) / policy / var
                path.mkdir(exist_ok=True, parents=True)
                env[var] = str(path)
            print("begin", size, policy, phase, flush=True)
            result = subprocess.run([sys.executable, "-u", "-m", "experiments.compile039.bench",
                                     size, policy, phase, root], env=env)
            if result.returncode:
                failed.add(policy)
                (dst/f"{policy}-{phase}.error").write_text(str(result.returncode))
                if policy == "static":
                    break


if __name__ == "__main__":
    main(sys.argv[1])
