"""Map the Hugging Face dataset: README text after the file lists, folder tree, sizes of sample files, delisted names."""
import json
import re
import urllib.request

REPO = "syncster-data/historical-market-data"
API = f"https://huggingface.co/api/datasets/{REPO}"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-probe"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


rd = get(f"https://huggingface.co/datasets/{REPO}/raw/main/README.md").decode("utf-8", "replace")
parts = rd.split("\n---", 2)
body = rd[rd.find("\n---", 4) + 4:]
print("RESULT readme body chars", len(body), flush=True)
for line in body.splitlines()[:260]:
    if line.strip():
        print("RESULT body |", line[:400], flush=True)
for kw in ("license", "License", "LICENSE", "commercial", "source", "Source", "adjust", "split", "timezone", "UTC", "Eastern", "pre-market", "premarket", "extended", "delist"):
    for m in re.finditer(kw, body):
        s = body[max(0, m.start() - 150): m.end() + 250].replace("\n", " ")
        print("RESULT kw", kw, "|", s, flush=True)
        break
info = json.loads(get(API))
files = [s["rfilename"] for s in info["siblings"]]
tops = {}
for f in files:
    k = "/".join(f.split("/")[:3])
    tops[k] = tops.get(k, 0) + 1
for k, v in sorted(tops.items()):
    print("RESULT folder", k, v, flush=True)
fs = set(files)
for s in ["SPY", "QQQ", "IWM", "AAPL", "TSLA", "RIVN", "AFRM", "AAL", "DAL", "SIVB", "FRC", "BBBY", "TWTR", "ATVI", "SPLK", "XLNX", "CELG", "LEH", "WAMUQ", "GME", "MULN"]:
    hits = [f for f in files if f.endswith(f"/{s}.parquet")]
    print("RESULT has", s, hits[:3], flush=True)
other = [f for f in files if f.startswith("groups/")][:20]
print("RESULT groups sample", other, flush=True)
try:
    pi = json.loads(get(f"{API}/paths-info/main?" + "&".join("paths=" + p for p in [f for f in files if f.endswith(("/SPY.parquet", "/QQQ.parquet", "/AAPL.parquet"))][:5])))
except Exception as e:
    pi = str(e)
print("RESULT paths-info", json.dumps(pi)[:800], flush=True)
