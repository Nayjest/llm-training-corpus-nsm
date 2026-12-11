"""Fetch the page titles of Wiktionary name categories, one request a second.

    python -I wikt_fetch.py <out dir>
"""
import json
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "nsm-corpus-names/0.1 (research script)"}
JOBS = [
    ("es.wiktionary.org", "Categoría:ES:Apellidos", "es_wikt_surnames.json"),
]


def members(site, cat):
    params = {"action": "query", "list": "categorymembers", "cmtitle": cat, "cmnamespace": 0,
              "cmlimit": 500, "format": "json"}
    out = []
    while True:
        url = f"https://{site}/w/api.php?" + urllib.parse.urlencode(params)
        for attempt in range(8):
            try:
                d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))
                break
            except Exception as e:          # rate limit or a network hiccup: wait longer
                print("retry", attempt, e, flush=True)
                time.sleep(60 * (attempt + 1))
        else:
            raise SystemExit(f"gave up on {cat}")
        out += [m["title"] for m in d["query"]["categorymembers"]]
        time.sleep(5)
        if "continue" not in d:
            return out
        params.update(d["continue"])


out_dir = sys.argv[1]
for site, cat, name in JOBS:
    titles = members(site, cat)
    with open(f"{out_dir}/{name}", "w", encoding="utf-8") as f:
        json.dump(titles, f, ensure_ascii=False)
    print(cat, len(titles), flush=True)
