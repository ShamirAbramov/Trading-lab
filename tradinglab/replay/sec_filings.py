"""SEC filings beyond earnings, point in time (items 2-8 of the 41-item list). Pure functions; the network calls
live in sec_events (one User-Agent, one pace) and in the experiment that uses them.

Event types (fixed before any result was read, 14.12.2026):
  earnings        8-K or 8-K/A with Item 2.02
  periodic_10q    10-Q, 10-Q/A
  periodic_10k    10-K, 10-K/A
  material_8k     8-K with any of Items 1.01 1.02 1.03 2.01 2.03 2.05 2.06 3.01 4.01 4.02 5.01 5.02
  offering        registration or prospectus that can sell new shares: S-1 S-3 S-3ASR F-1 F-3 (and /A), 424B1-424B5
  unregistered    8-K Item 3.02 (unregistered sale of equity)
  share_growth    shares outstanding (XBRL dei:EntityCommonStockSharesOutstanding) up 5% or more against the previous
                  reported value, known when the filing that reports it is accepted
  insider_buy     Form 4 open-market purchases (code P), 100,000 USD or more per issuer and acceptance day
  insider_sell    Form 4 open-market sales (code S), 1,000,000 USD or more per issuer and acceptance day
Availability: an event is known at its EDGAR acceptance time. A trade can act on it at the first session open after
that time: accepted before 09:30 ET -> that day's open; otherwise -> the next trading day's open. In-session events are
therefore acted on a day late, never early."""
from __future__ import annotations

import csv
import io
import zipfile
from datetime import datetime
from typing import Dict, Iterable, List, Tuple

import numpy as np

MATERIAL = {"1.01", "1.02", "1.03", "2.01", "2.03", "2.05", "2.06", "3.01", "4.01", "4.02", "5.01", "5.02"}
OFFERING = {"S-1", "S-3", "S-3ASR", "F-1", "F-3", "S-1/A", "S-3/A", "F-1/A", "F-3/A",
            "424B1", "424B2", "424B3", "424B4", "424B5"}
EVENT_TYPES = ("earnings", "periodic_10q", "periodic_10k", "material_8k", "offering", "unregistered", "share_growth",
               "insider_buy", "insider_sell")
INSIDER_BUY_USD = 100_000
INSIDER_SELL_USD = 1_000_000
SHARE_GROWTH = 0.05


def rows(block: dict) -> List[dict]:
    """Filing rows of one submissions block (the 'recent' block or an extra page)."""
    keys = ("accessionNumber", "form", "items", "acceptanceDateTime", "filingDate")
    cols = [block.get(k, []) for k in keys]
    n = min((len(c) for c in cols), default=0)
    return [dict(zip(("acc", "form", "items", "accept", "filed"), (c[i] for c in cols))) for i in range(n)]


def classify(form: str, items: str) -> List[str]:
    f = (form or "").upper()
    its = {x.strip() for x in (items or "").split(",") if x.strip()}
    out = []
    if f in ("8-K", "8-K/A"):
        if "2.02" in its:
            out.append("earnings")
        if its & MATERIAL:
            out.append("material_8k")
        if "3.02" in its:
            out.append("unregistered")
    elif f in ("10-Q", "10-Q/A"):
        out.append("periodic_10q")
    elif f in ("10-K", "10-K/A"):
        out.append("periodic_10k")
    elif f in OFFERING:
        out.append("offering")
    return out


def entry_index(accept_et: datetime, dates: np.ndarray) -> int:
    """Index of the first trading day whose open comes after the acceptance time (len(dates) if none)."""
    day = np.datetime64(accept_et.date())
    before_open = accept_et.hour * 60 + accept_et.minute < 570
    i = int(np.searchsorted(dates, day, side="left" if before_open else "right"))
    return i


def share_growth_events(facts: dict, accept_by_acc: Dict[str, str]) -> List[Tuple[str, float]]:
    """(acceptance string, growth) for each reported share count 5%+ above the previous one, in filing order."""
    try:
        units = facts["facts"]["dei"]["EntityCommonStockSharesOutstanding"]["units"]["shares"]
    except (KeyError, TypeError):
        return []
    seen, series = set(), []
    for u in sorted(units, key=lambda u: (u.get("filed", ""), u.get("end", ""))):
        acc = u.get("accn")
        if not acc or acc in seen or not u.get("val"):
            continue
        seen.add(acc)
        series.append((acc, float(u["val"])))
    out = []
    for (a0, v0), (a1, v1) in zip(series, series[1:]):
        if v0 > 0 and v1 / v0 - 1 >= SHARE_GROWTH and a1 in accept_by_acc:
            out.append((accept_by_acc[a1], v1 / v0 - 1))
    return out


def _tsv(z: zipfile.ZipFile, name: str) -> Iterable[dict]:
    hit = [n for n in z.namelist() if n.upper().endswith(name)]
    if not hit:
        return []
    return csv.DictReader(io.TextIOWrapper(z.open(hit[0]), encoding="utf-8", errors="replace"), delimiter="\t")


def insider_trades(zip_bytes: bytes) -> Dict[str, Dict[str, float]]:
    """From one SEC Insider Transactions Data Set (quarterly form345 zip): per accession number, the issuer CIK and
    the dollar value of open-market purchases (P) and sales (S) in non-derivative securities."""
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    issuer = {r["ACCESSION_NUMBER"]: r.get("ISSUERCIK", "") for r in _tsv(z, "SUBMISSION.TSV")}
    out: Dict[str, Dict[str, float]] = {}
    for r in _tsv(z, "NONDERIV_TRANS.TSV"):
        code = (r.get("TRANS_CODE") or "").strip().upper()
        if code not in ("P", "S"):
            continue
        try:
            usd = float(r.get("TRANS_SHARES") or 0) * float(r.get("TRANS_PRICEPERSHARE") or 0)
        except ValueError:
            continue
        acc = r["ACCESSION_NUMBER"]
        d = out.setdefault(acc, dict(cik=issuer.get(acc, ""), P=0.0, S=0.0))
        d[code] += usd
    return out


def insider_events(trades: Dict[str, Dict[str, float]], accept_by_acc: Dict[str, str]) -> List[Tuple[str, str, float]]:
    """(event type, acceptance string, USD) per acceptance day above the thresholds, for ONE issuer's trades."""
    day: Dict[str, Dict[str, object]] = {}
    for acc, t in trades.items():
        a = accept_by_acc.get(acc)
        if not a:
            continue
        d = day.setdefault(a[:10], dict(P=0.0, S=0.0, first=a))
        d["P"] += t["P"]
        d["S"] += t["S"]
        d["first"] = min(d["first"], a)
    out = []
    for _, d in sorted(day.items()):
        if d["P"] >= INSIDER_BUY_USD:
            out.append(("insider_buy", d["first"], d["P"]))
        if d["S"] >= INSIDER_SELL_USD:
            out.append(("insider_sell", d["first"], d["S"]))
    return out


def window_return(O: np.ndarray, C: np.ndarray, i: int, k: int) -> float:
    """Return from the open of day i to the close of day i+k-1 (k trading days held), NaN if out of range."""
    j = i + k - 1
    if i >= len(O) or j >= len(C) or not (np.isfinite(O[i]) and np.isfinite(C[j])) or O[i] <= 0:
        return float("nan")
    return float(C[j] / O[i] - 1)
