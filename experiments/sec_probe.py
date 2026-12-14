"""Check that the SEC_CONTACT_EMAIL secret is set and SEC answers, without printing the address.
Makes at most 2 requests: the ticker map and one company's filing index. Prints 'SP {json}'."""
import json
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy"], check=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.replay import sec_events  # noqa: E402

if __name__ == "__main__":
    present = bool(os.environ.get(sec_events.CONTACT_ENV, "").strip())
    out = dict(secret_set=present)
    if present:
        try:
            tmap = sec_events.ticker_map()
            out["tickers"] = len(tmap)
            out["aapl_releases_since_2023"] = len(sec_events.releases(tmap["AAPL"], "2023-01-01"))
            out["ok"] = True
        except Exception as e:  # noqa: BLE001
            out.update(ok=False, error=type(e).__name__ + ": " + str(e)[:120].replace(os.environ.get(sec_events.CONTACT_ENV, "@@"), "[hidden]"))
    print("SP " + json.dumps(out), flush=True)
