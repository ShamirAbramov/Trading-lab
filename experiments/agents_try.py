"""Try the AI review desk on real signals from Friday 11.12 (Tel Aviv), in a copy of lab/. Never commits.
Prints each verdict; the key is read from the environment and never printed."""
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import agents  # noqa: E402

d = tempfile.mkdtemp()
home = os.path.join(d, "lab")
shutil.copytree("lab", home, ignore=shutil.ignore_patterns("cache"))
now = datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc)
from tradinglab.cloud import Cloud  # noqa: E402
print("RESULT run", json.dumps(agents.run(home, now=now, news_fn=Cloud(home).news.report), ensure_ascii=False), flush=True)
doc = json.load(open(os.path.join(home, "agents.json"), encoding="utf-8"))
for k, r in doc["reviews"].items():
    print("RESULT", k, r["verdict"], r.get("confidence"), r.get("ret_pct"), "|", r.get("reason_he"), flush=True)
    for a in r["reports"].values():
        print("   ", a["role_he"], a["stance"], a.get("confidence"), "|", a.get("reason_he"), flush=True)
    print("    bull |", r["debate"].get("bull"), flush=True)
    print("    bear |", r["debate"].get("bear"), flush=True)
os.makedirs("out", exist_ok=True)
shutil.copy(os.path.join(home, "agents.json"), "out/agents.json")
