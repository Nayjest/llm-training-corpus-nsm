"""The few calls of the vast.ai REST API the launcher needs, with the standard library only.

https://docs.vast.ai/api-reference/introduction: requests carry
`Authorization: Bearer <key>`; offers are searched with a flat JSON of
filters (`{"gpu_name": {"in": [...]}}`), an interruptible one is rented
by sending a `price` (the bid), and the new instance's id comes back as
`new_contract`.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request

BASE = "https://console.vast.ai/api"


class VastError(RuntimeError):
    pass


class Vast:
    def __init__(self, key: str | None = None):
        self.key = key or os.environ.get("VAST_API_KEY", "")
        if not self.key:
            raise SystemExit("no vast.ai key: put VAST_API_KEY=... in training/.env "
                             "(console.vast.ai, Account, API Keys)")

    def call(self, method: str, path: str, body: dict | None = None, query: dict | None = None):
        url = BASE + path
        if query:
            url += "?" + "&".join(f"{k}={urllib.request.quote(str(v))}" for k, v in query.items())
        data = None if body is None else json.dumps(body).encode()
        for attempt in range(5):
            request = urllib.request.Request(url, data=data, method=method, headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                "Accept": "application/json", "User-Agent": "nsm-training-cloud"})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    text = response.read().decode()
                return json.loads(text) if text else {}
            except urllib.error.HTTPError as e:
                text = e.read().decode(errors="replace")
                if e.code == 429 and attempt < 4:          # rate limited: wait as told
                    time.sleep(min(60, float(e.headers.get("Retry-After") or 2 ** attempt)))
                    continue
                raise VastError(f"{method} {path}: {e.code} {text[:300]}") from None
            except (OSError, http.client.HTTPException) as e:   # no answer, or cut off while it came
                if attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise VastError(f"{method} {path}: {e}") from None

    # offers and instances

    def offers(self, filters: dict, interruptible: bool, disk: float, limit: int = 200) -> list[dict]:
        body = {**filters, "type": "bid" if interruptible else "ondemand",
                "allocated_storage": disk, "order": [["dph_total", "asc"]], "limit": limit}
        return self.call("POST", "/v0/bundles/", body).get("offers", [])

    def create(self, offer_id: int, body: dict) -> int:
        done = self.call("PUT", f"/v0/asks/{offer_id}/", body)
        if not done.get("success") or "new_contract" not in done:
            raise VastError(f"offer {offer_id} not rented: {done}")
        return int(done["new_contract"])

    def instances(self) -> list[dict]:
        found, token = [], None
        while True:
            query = {"limit": 25}
            if token:
                query["after_token"] = token
            page = self.call("GET", "/v1/instances/", query=query)
            found += page.get("instances", [])
            token = page.get("next_token")
            if not token or not page.get("instances"):
                return found

    def destroy(self, instance_id: int) -> None:
        try:
            self.call("DELETE", f"/v0/instances/{instance_id}/")
        except VastError as e:
            if " 404 " not in str(e):                        # already gone is fine
                raise

    def set_state(self, instance_id: int, state: str) -> None:
        """'stopped' keeps the disk (and its storage charge); 'running' asks for the GPU again."""
        self.call("PUT", f"/v0/instances/{instance_id}/", {"state": state})

    # the account

    def user(self) -> dict:
        return self.call("GET", "/v0/users/current/")

    def balance(self) -> float | None:
        u = self.user()
        for field in ("credit", "balance"):
            if isinstance(u.get(field), (int, float)):
                return float(u[field])
        return None

    def ssh_keys(self) -> list[str]:
        keys = self.call("GET", "/v0/ssh/")
        rows = keys if isinstance(keys, list) else keys.get("keys", [])
        return [(row.get("key") or row.get("public_key") or "").strip() for row in rows]

    def add_ssh_key(self, public_key: str) -> None:
        self.call("POST", "/v0/ssh/", {"ssh_key": public_key})
