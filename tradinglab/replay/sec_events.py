"""Earnings dates from SEC EDGAR, point in time (free, no account, no key).

A company's earnings release is furnished on Form 8-K under Item 2.02 ("Results of Operations and Financial
Condition"). EDGAR's submissions API gives each filing's acceptance time, which is when it became public on EDGAR:
  accepted before 09:30 ET           -> that day is an earnings day from the open   (earn_pre = 1)
  accepted 09:30-16:00 ET            -> known from that minute of the session        (earn_min = minute)
  accepted after 16:00 ET            -> the NEXT trading day is an earnings day      (earn_pre = 1)
Limits: a company may also put out its release on a newswire minutes before the 8-K is accepted, so this is a
slightly LATE (conservative) clock, never an early one. Companies without a CIK mapping get no dates.
SEC fair access: <= 10 requests per second and a User-Agent that names the tool. This module waits 0.25 s between
calls (about 4 per second)."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

CONTACT_ENV = "SEC_CONTACT_EMAIL"     # GitHub encrypted secret; never committed (the repository is public)


def user_agent() -> str:
    """SEC asks automated tools to declare who they are with a contact address. The address comes only from the
    SEC_CONTACT_EMAIL secret (a dedicated project address chosen by the owner); without it no request is made."""
    mail = os.environ.get(CONTACT_ENV, "").strip()
    if not mail or "@" not in mail:
        raise RuntimeError(f"{CONTACT_ENV} is not set: SEC requests need a declared contact address")
    return f"TradingLab-Research {mail}"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
SUBS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBS_PAGE = "https://data.sec.gov/submissions/{name}"
ET = ZoneInfo("America/New_York")
_last = [0.0]


STATS = dict(requests=0, retries=0, failures=0, cache_hits=0, bytes=0, seconds=0.0)


def _get(url: str, tries: int = 3, raw_bytes: bool = False):
    """One SEC request: paced (0.25 s), retried with a growing wait, counted in STATS (item 8). With the env
    SEC_CACHE set to a folder, answers are cached there for the run."""
    cdir = os.environ.get("SEC_CACHE")
    cp = os.path.join(cdir, hashlib.sha1(url.encode()).hexdigest()) if cdir else None
    if cp and os.path.exists(cp):
        STATS["cache_hits"] += 1
        with open(cp, "rb") as f:
            raw = f.read()
        return raw if raw_bytes else json.loads(raw)
    for k in range(tries):
        wait = 0.25 - (time.time() - _last[0])  # about 4 requests a second, well under SEC's 10
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        t0 = time.time()
        try:
            STATS["requests"] += 1
            req = urllib.request.Request(url, headers={"User-Agent": user_agent(), "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
            STATS["bytes"] += len(raw)
            STATS["seconds"] += time.time() - t0
            if cp:
                os.makedirs(cdir, exist_ok=True)
                with open(cp, "wb") as f:
                    f.write(raw)
            return raw if raw_bytes else json.loads(raw)
        except urllib.error.HTTPError as e:
            STATS["seconds"] += time.time() - t0
            if e.code == 404 or k == tries - 1:
                STATS["failures"] += 1
                raise
            STATS["retries"] += 1
            time.sleep(2 * (k + 1))
        except Exception:
            STATS["seconds"] += time.time() - t0
            if k == tries - 1:
                STATS["failures"] += 1
                raise
            STATS["retries"] += 1
            time.sleep(2 * (k + 1))
    raise RuntimeError("unreachable")


def ticker_map() -> Dict[str, int]:
    js = _get(TICKERS)
    return {v["ticker"].upper().replace("-", "."): int(v["cik_str"]) for v in js.values()}


def _rows(block: dict) -> List[Tuple[str, str, str]]:
    return list(zip(block.get("form", []), block.get("items", []), block.get("acceptanceDateTime", [])))


FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"


def all_rows(cik: int, since: str = "2022-09-01") -> List[dict]:
    """Every filing row of a company since `since` (recent block plus the older pages that reach back that far)."""
    from .sec_filings import rows
    js = _get(SUBS.format(cik=cik))
    out = rows(js.get("filings", {}).get("recent", {}))
    for page in js.get("filings", {}).get("files", []):
        if page.get("filingTo", "9999") >= since:
            out += rows(_get(SUBS_PAGE.format(name=page["name"])))
    return [r for r in out if (r["accept"] or "")[:10] >= since]


def releases(cik: int, since: str = "2022-09-01") -> List[str]:
    """Acceptance times (raw EDGAR strings) of 8-K filings with Item 2.02 since `since`."""
    js = _get(SUBS.format(cik=cik))
    rows = _rows(js.get("filings", {}).get("recent", {}))
    for page in js.get("filings", {}).get("files", []):
        if page.get("filingTo", "9999") >= since:
            rows += _rows(_get(SUBS_PAGE.format(name=page["name"])))
    return sorted({a for f, it, a in rows if f in ("8-K", "8-K/A") and "2.02" in (it or "") and a[:10] >= since})


def parse_accept(s: str, tz_is_utc: bool) -> datetime:
    """EDGAR writes acceptanceDateTime with a trailing 'Z'. Whether the clock is really UTC is checked on known
    after-the-close reporters by `detect_clock` instead of being assumed."""
    d = datetime.fromisoformat(s.replace("Z", "").split(".")[0])
    return (d.replace(tzinfo=ZoneInfo("UTC")) if tz_is_utc else d.replace(tzinfo=ET)).astimezone(ET)


def detect_clock(samples: List[str]) -> bool:
    """True if the strings look like UTC. After-the-close reporters file around 16:00-17:00 ET, which is 20:00-22:00
    UTC; the median hour tells which clock the strings use."""
    hrs = sorted(int(s[11:13]) for s in samples if len(s) >= 13)
    if not hrs:
        return False
    return hrs[len(hrs) // 2] >= 19


def flags(accepts_et: List[datetime], dates: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per trading day (dates: datetime64[D], ascending): earn_pre (0/1) and earn_min (-1 or session minute)."""
    D = len(dates)
    pre = np.zeros(D)
    mins = np.full(D, -1.0)
    for a in accepts_et:
        day = np.datetime64(a.date())
        m = a.hour * 60 + a.minute - 570
        i = int(np.searchsorted(dates, day))
        if m >= 390:                     # after the close -> next trading day
            i = int(np.searchsorted(dates, day, side="right"))
            if i < D:
                pre[i] = 1
        elif m < 0:                      # before the open (or a non-trading day -> next trading day)
            if i < D:
                pre[i] = 1
        elif i < D and dates[i] == day:
            mins[i] = m if mins[i] < 0 else min(mins[i], m)
        elif i < D:                      # during the day on a non-trading day -> next trading day's open
            pre[i] = 1
    return pre, mins
