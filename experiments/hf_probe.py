"""Probe: the public Hugging Face dataset syncster-data/historical-market-data (no account, read-only)."""
import json
import urllib.request

API = "https://huggingface.co/api/datasets/syncster-data/historical-market-data"


def get(url, n=None):
    req = urllib.request.Request(url, headers={"User-Agent": "research-probe"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(n) if n else r.read()


info = json.loads(get(API))
print("RESULT keys", list(info.keys()), flush=True)
for k in ("id", "author", "lastModified", "createdAt", "gated", "private", "disabled", "downloads", "likes", "tags"):
    print("RESULT", k, json.dumps(info.get(k))[:600], flush=True)
print("RESULT cardData", json.dumps(info.get("cardData"))[:1500], flush=True)
sib = info.get("siblings") or []
print("RESULT siblings", len(sib), flush=True)
for s in sib[:60]:
    print("RESULT file", s.get("rfilename"), flush=True)
try:
    tree = json.loads(get(API + "/tree/main"))
    for t in tree[:60]:
        print("RESULT tree", t.get("type"), t.get("path"), t.get("size"), flush=True)
except Exception as e:
    print("RESULT tree error", e, flush=True)
try:
    rd = get("https://huggingface.co/datasets/syncster-data/historical-market-data/raw/main/README.md").decode("utf-8", "replace")
    for line in rd.splitlines()[:150]:
        print("RESULT readme |", line[:300], flush=True)
except Exception as e:
    print("RESULT readme error", e, flush=True)
