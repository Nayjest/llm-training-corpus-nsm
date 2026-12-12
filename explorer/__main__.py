"""Start the explorer on localhost: python -m explorer [--port 8765]."""

import argparse
from threading import Thread

import uvicorn

from explorer.app import app, concepts_core, library


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    # the Concepts page samples scenes on first use (~30 s); warm both caches
    # in the background so the first visit is not a blank page
    def warm() -> None:
        try:
            concepts_core()
            library()
        except Exception as e:  # a failed warm-up must not stop the server
            print(f"nsm explorer: warm-up failed: {e}", flush=True)

    Thread(target=warm, daemon=True).start()
    print(f"nsm explorer: http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
