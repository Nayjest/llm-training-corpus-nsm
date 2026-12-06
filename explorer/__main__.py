"""Start the explorer on localhost: python -m explorer [--port 8765]."""

import argparse

import uvicorn

from explorer.app import app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print(f"nsm explorer: http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
