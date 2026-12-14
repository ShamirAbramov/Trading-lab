"""Probe FirstRate Data's free-sample links on the sample and product pages (no sign-up)."""
import re
import urllib.request


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


for u in ("https://firstratedata.com/free-intraday-data", "https://firstratedata.com/i/etf/SPY", "https://firstratedata.com/i/stock/AAPL"):
    html = get(u)
    print("RESULT page", u, len(html), flush=True)
    for m in re.finditer(r"(?i)(onclick|data-url|data-file|data-ticker|\.zip|\.csv|\.txt|sample)", html):
        s = html[max(0, m.start() - 160): m.end() + 200].replace("\n", " ")
        print("RESULT ctx", s[:380], flush=True)
    for l in sorted(set(re.findall(r'(https?://[^"\'\s<>]+|/[a-z0-9_\-/]+\.(?:zip|csv|txt))', html))):
        if "firstrate" in l or l.endswith((".zip", ".csv", ".txt")):
            print("RESULT url", l, flush=True)
