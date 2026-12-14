"""Run the Knowledge Center's research ingestion (arXiv + Crossref) on GitHub Actions and print each new item as a
line 'KI {json}' (the job cannot write to the repository; the items are reviewed and added from the log)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.knowledge import ingest  # noqa: E402

if __name__ == "__main__":
    r = ingest.run("lab", since=os.environ.get("KI_SINCE", "2023-01-01"))
    for it in r["items"]:
        print("KI " + json.dumps(it, ensure_ascii=False), flush=True)
    print("KS " + json.dumps(dict(new=len(r["items"]), errors=r["errors"])), flush=True)
