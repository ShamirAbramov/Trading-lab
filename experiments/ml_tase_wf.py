"""Walk-forward check of the Tel Aviv ML model (tradinglab/ml_tase.py) on ~5 years of real daily data.
Read-only research: prints the out-of-sample numbers, trades nothing."""
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402


def main():
    t0 = time.time()
    now = datetime.now(timezone.utc)
    D = ml_tase.fetch(YahooProvider(HttpClient()), now.date())
    print("RESULT bars", {k: len(v) for k, v in D.items()}, flush=True)
    doc = ml_tase.build(D, now)
    wf = doc["walk_forward"]
    print("RESULT samples", doc["n_samples"], doc["first_day"], doc["last_day"], "active", doc["active"], flush=True)
    print("RESULT wf", {k: v for k, v in wf.items() if k != "folds"}, flush=True)
    for f in wf.get("folds", []):
        print("RESULT fold", f, flush=True)
    m = doc.get("model") or {}
    print("RESULT weights", dict(zip(doc["features"], [round(w, 3) for w in m.get("w", [])])), flush=True)
    print("RESULT stocks", doc["stocks"], flush=True)
    print("RESULT seconds", round(time.time() - t0), flush=True)
    os.makedirs("out", exist_ok=True)
    json.dump(doc, open("out/ml_tase.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
