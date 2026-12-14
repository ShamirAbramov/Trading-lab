"""Item 1 and 8 of the 41-item list: does live SEC ingestion work, and how late is it?
Polls EDGAR's 'latest filings' feed once a minute for LIVE_MIN minutes (default 30). For every new filing it records
the acceptance time EDGAR states and the time we first saw it (feed latency). For up to 25 new 8-Ks it then checks the
company's submissions JSON every 2 minutes until the filing appears there (API latency). About 1 request a second at
most, far under SEC's 10 per second. The contact address comes only from the SEC_CONTACT_EMAIL secret and is never
printed. Prints 'SL {json}'."""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy"], check=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.replay import sec_events  # noqa: E402

FEED = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=&company=&dateb=&owner=include"
        "&start=0&count=100&output=atom")
NS = {"a": "http://www.w3.org/2005/Atom"}
LIVE_MIN = float(os.environ.get("LIVE_MIN", "30"))
_last = [0.0]


def out(tag, data):
    print("SL " + json.dumps(dict(tag=tag, data=data)), flush=True)


def get(url):
    w = 1.0 - (time.time() - _last[0])
    if w > 0:
        time.sleep(w)
    _last[0] = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": sec_events.user_agent()})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read()
    return body, time.time() - t0


def now():
    return datetime.now(timezone.utc)


def pctl(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1) if xs else None


if __name__ == "__main__":
    seen, recs, watch, errors, polls, resp = {}, [], {}, 0, 0, []
    start = time.time()
    first = True
    while time.time() - start < LIVE_MIN * 60:
        try:
            body, dt = get(FEED)
            resp.append(dt)
            polls += 1
        except Exception as e:  # noqa: BLE001
            errors += 1
            out("error", dict(where="feed", kind=type(e).__name__))
            time.sleep(30)
            continue
        t_seen = now()
        for e in ET.fromstring(body).findall("a:entry", NS):
            acc = (e.findtext("a:id", "", NS) or "").rsplit("=", 1)[-1]
            if not acc or acc in seen:
                continue
            title = e.findtext("a:title", "", NS) or ""
            form = title.split(" - ")[0].strip()
            m = re.search(r"\((\d{10})\)", title)
            upd = datetime.fromisoformat(e.findtext("a:updated", "", NS))
            seen[acc] = 1
            if first:            # filings already in the feed when we started: no latency measurable
                continue
            lat = (t_seen - upd).total_seconds()
            recs.append(dict(form=form, feed_latency_s=round(lat, 1)))
            if form in ("8-K", "8-K/A") and m and len(watch) < 25:
                watch[acc] = dict(cik=int(m.group(1)), accepted=upd, found=None, checks=0)
        first = False
        for acc, w in watch.items():         # submissions API: has the filing arrived yet?
            if w["found"] is not None or w["checks"] >= 10:
                continue
            if w.get("next", 0) > time.time():
                continue
            try:
                body, _ = get(sec_events.SUBS.format(cik=w["cik"]))
                w["checks"] += 1
                w["next"] = time.time() + 120
                if acc in body.decode("utf-8", "ignore"):
                    w["found"] = (now() - w["accepted"]).total_seconds()
            except Exception as e:  # noqa: BLE001
                errors += 1
                w["checks"] += 1
                w["next"] = time.time() + 120
        time.sleep(max(0, 60 - (time.time() - _last[0])))
    lat = [r["feed_latency_s"] for r in recs]
    api = [w["found"] for w in watch.values() if w["found"] is not None]
    forms = {}
    for r in recs:
        forms[r["form"]] = forms.get(r["form"], 0) + 1
    out("result", dict(minutes=LIVE_MIN, polls=polls, errors=errors, new_filings=len(recs),
                       feed_response_s=dict(p50=pctl(resp, 0.5), p95=pctl(resp, 0.95)),
                       feed_latency_s=dict(n=len(lat), p50=pctl(lat, 0.5), p90=pctl(lat, 0.9), max=max(lat) if lat else None),
                       api_8k=dict(watched=len(watch), found=len(api), p50=pctl(api, 0.5), max=max(api) if api else None,
                                   note="first check up to 2 minutes after the feed, so this is an upper bound"),
                       top_forms=sorted(forms.items(), key=lambda z: -z[1])[:12]))
