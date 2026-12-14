"""Why does the desk review nothing today? Runs agents.run on a temp copy of today's published Tel Aviv rows with the
real provider and key, and prints every log line. Writes nothing to the lab; read-only."""
import json
import os
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import agents  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

h = tempfile.mkdtemp()
for f in ("tase.json", "ml_tase.json", "ml_us.json", "ml_regime.json"):
    for base in ("https://raw.githubusercontent.com/ShamirAbramov/Trading-lab/gh-pages/data/",
                 "https://raw.githubusercontent.com/ShamirAbramov/Trading-lab/main/lab/"):
        try:
            data = urllib.request.urlopen(base + f, timeout=30).read()
            open(os.path.join(h, f), "wb").write(data)
            print("RESULT got", f, "from", base.split("/")[-3], len(data), flush=True)
            break
        except Exception as e:
            print("RESULT miss", f, base.split("/")[-3], type(e).__name__, flush=True)
now = datetime.now(timezone.utc)
print("RESULT candidates", [c["key"] for c in agents.candidates(h, now)], flush=True)
r = agents.run(h, now=now, log=lambda m: print("RESULT log", m, flush=True), provider=YahooProvider(HttpClient()))
print("RESULT run", json.dumps(r), flush=True)
d = json.load(open(os.path.join(h, "agents.json")))
for k, v in d["reviews"].items():
    print("RESULT review", k, v.get("verdict"), (v.get("buy") or {}).get("tier"), (v.get("risk_plan") or {}).get("size_ils"), flush=True)
