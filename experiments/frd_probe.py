"""Probe FirstRate Data's free-sample page (no sign-up): which download links it offers."""
import re
import urllib.request


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


html = get("https://firstratedata.com/free-intraday-data")
print("RESULT len", len(html), flush=True)
links = sorted(set(re.findall(r'(?:href|src|data-[a-z-]+)="([^"]+)"', html)))
for l in links:
    if any(k in l.lower() for k in ("sample", "free", "download", ".zip", ".csv", "spy", "aapl", "msft", "tsla")):
        print("RESULT link", l, flush=True)
for m in re.finditer(r"(?i)(sample|download)", html):
    print("RESULT ctx", html[max(0, m.start() - 200): m.end() + 200].replace("\n", " ")[:400], flush=True)
    break
scripts = re.findall(r'<script[^>]*src="([^"]+)"', html)
print("RESULT scripts", scripts[:10], flush=True)
