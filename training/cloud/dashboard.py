"""A local page of the launches: machines, runs, progress, losses and costs.

    python -m training.cloud dashboard          # http://127.0.0.1:8790, read-only

It reads training/checkpoints/_cloud/*/launch.json on every request, so
it shows what a `watch` running anywhere on this computer last wrote;
`watch` serves it too. It only listens on 127.0.0.1.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from training import common

PAGE = Path(__file__).with_name("dashboard.html")


def launches(home: Path, limit: int = 12) -> list[dict]:
    out = []
    for path in sorted(home.glob("*/launch.json"), reverse=True)[:limit]:
        try:
            state = common.read_json(path)
        except (OSError, ValueError):
            continue                               # being written: the next request has it
        state.pop("bad_offers", None)
        for m in state.get("machines", []):
            m.pop("error", None)
        out.append(state)
    return out


def serve(home: Path, port: int, background: bool = False) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/launches"):
                body, kind = json.dumps(launches(home)).encode(), "application/json"
            elif self.path in ("/", "/index.html"):
                body, kind = PAGE.read_bytes(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"dashboard: http://127.0.0.1:{port}", flush=True)
    if background:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    else:
        server.serve_forever()
    return server
