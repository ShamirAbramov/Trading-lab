"""Analyst forecasts and earnings track record per stock (free, nasdaq.com), turned into plain Hebrew analysis.

Per stock:
  * analysts' consensus rating and price target (low / mean / high) -> upside to the mean target;
  * EPS forecasts for the next quarter and year, and how many analysts raised / lowered them in 4 weeks;
  * change of the consensus EPS over the last month (estimate momentum);
  * the last 4 earnings reports: actual vs forecast (% surprise) -> beats / misses.

Professional use, honestly: analyst targets are slow and usually optimistic, so they are CONTEXT, not a signal.
The parts with research behind them (estimate revisions, earnings-surprise drift) are tagged and recorded with
every live signal, and only get a score weight after our own test (experiments/earnings_drift.py) supports it.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional

from .context import H
from .core.io import read_json, write_json

TTL = 12 * 3600
BASE = "https://api.nasdaq.com/api"
# Score weights for parts our own tests have supported. Empty until a test passes: tags are still recorded.
WEIGHTS: Dict[str, float] = {}


def _get(http, url) -> Optional[dict]:
    try:
        j = json.loads(http.get(url, headers=H, ttl=TTL).decode())
    except Exception:
        return None
    return j.get("data") if isinstance(j, dict) else None


def _num(x) -> Optional[float]:
    try:
        s = str(x).replace("$", "").replace(",", "").replace("%", "").strip()
        neg = s.startswith("(") and s.endswith(")")
        v = float(s.strip("()"))
        return -v if neg else v
    except (TypeError, ValueError):
        return None


def fetch(http, sym: str) -> dict:
    s = sym.lower()
    return dict(target=_get(http, f"{BASE}/analyst/{s}/targetprice"),
                ratings=_get(http, f"{BASE}/analyst/{s}/ratings"),
                forecast=_get(http, f"{BASE}/analyst/{s}/earnings-forecast"),
                momentum=_get(http, f"{BASE}/analyst/{s}/estimate-momentum"),
                surprise=_get(http, f"{BASE}/company/{s}/earnings-surprise"))


def analyze(raw: dict, price: Optional[float]) -> dict:
    """Pure function: raw nasdaq payloads -> numbers, tags and Hebrew lines. Missing parts are skipped."""
    out: dict = dict(lines=[], tags=[])
    co = ((raw.get("target") or {}).get("consensusOverview")) or {}
    tgt, lo, hi = _num(co.get("priceTarget")), _num(co.get("lowPriceTarget")), _num(co.get("highPriceTarget"))
    buy, hold, sell = (int(_num(co.get(k)) or 0) for k in ("buy", "hold", "sell"))
    n = buy + hold + sell
    if n:
        out.update(analysts=n, buy=buy, hold=hold, sell=sell, buy_pct=round(100 * buy / n))
        verdict = "קנייה" if buy / n >= 0.6 else "מכירה" if sell / n >= 0.4 else "החזקה"
        out["consensus"] = verdict
        out["lines"].append(f"אנליסטים: {buy} ממליצים לקנות, {hold} להחזיק, {sell} למכור — קונצנזוס {verdict}")
        out["tags"].append("analysts_buy" if verdict == "קנייה" else "analysts_sell" if verdict == "מכירה" else "analysts_hold")
    if tgt and price:
        up = round(100 * (tgt / price - 1), 1)
        out.update(target=tgt, target_low=lo, target_high=hi, upside_pct=up)
        rng = f" (טווח ${lo:,.0f}–${hi:,.0f})" if lo and hi else ""
        out["lines"].append(f"מחיר יעד ממוצע ${tgt:,.2f}{rng} — {'+' if up >= 0 else ''}{up}% מהמחיר הנוכחי")
        out["tags"].append("target_up20" if up >= 20 else "target_below" if up < 0 else "target_mid")
    rows = (((raw.get("forecast") or {}).get("quarterlyForecast") or {}).get("rows") or [])[:1] + \
           (((raw.get("forecast") or {}).get("yearlyForecast") or {}).get("rows") or [])[:1]
    ups = sum(int(_num(r.get("up")) or 0) for r in rows)
    downs = sum(int(_num(r.get("down")) or 0) for r in rows)
    if rows:
        out.update(revisions_up=ups, revisions_down=downs)
        if ups or downs:
            out["lines"].append(f"ב-4 השבועות האחרונים: {ups} אנליסטים העלו תחזית רווח, {downs} הורידו")
        out["tags"].append("revisions_up" if ups > downs else "revisions_down" if downs > ups else "revisions_flat")
    cc = ((raw.get("momentum") or {}).get("changeInConsensus")) or {}
    q_now, q_1m = _num((cc.get("currentData") or {}).get("qtrMean")), _num((cc.get("monthData") or {}).get("qtrMean"))
    if q_now is not None and q_1m:
        ch = round(100 * (q_now / q_1m - 1), 1) if q_1m > 0 else None
        if ch is not None:
            out["eps_change_1m_pct"] = ch
            if abs(ch) >= 1:
                out["lines"].append(f"תחזית הרווח לרבעון {'עלתה' if ch > 0 else 'ירדה'} ב-{abs(ch)}% בחודש האחרון")
    srows = ((((raw.get("surprise") or {}).get("earningsSurpriseTable")) or {}).get("rows")) or []
    sur = [v for v in (_num(r.get("percentageSurprise")) for r in srows[:4]) if v is not None]
    if sur:
        beats = sum(v > 0 for v in sur)
        out.update(surprises=sur, beats=beats, last_surprise=sur[0], last_report=srows[0].get("dateReported"))
        out["lines"].append(f"דוחות: הרווח עקף את התחזית ב-{beats} מתוך {len(sur)} הדוחות האחרונים"
                            f" (האחרון: {'+' if sur[0] >= 0 else ''}{sur[0]}%)")
        out["tags"].append("last_beat_big" if sur[0] >= 20 else "last_beat" if sur[0] >= 5 else
                           "last_miss_big" if sur[0] <= -20 else "last_miss" if sur[0] <= -5 else "last_inline")
    if not out["lines"]:
        out["lines"].append("אין כיסוי אנליסטים למניה הזו (נפוץ במניות קטנות) — אין תחזיות לבדוק")
        out["tags"].append("no_coverage")
    out["summary"] = _summary(out)
    return out


def _summary(a: dict) -> str:
    pos, neg = [], []
    if a.get("consensus") == "קנייה":
        pos.append("רוב האנליסטים ממליצים לקנות")
    elif a.get("consensus") == "מכירה":
        neg.append("הרבה אנליסטים ממליצים למכור")
    if (a.get("upside_pct") or 0) >= 15:
        pos.append(f"מחיר היעד גבוה ב-{a['upside_pct']}%")
    elif a.get("upside_pct") is not None and a["upside_pct"] < 0:
        neg.append("המחיר כבר מעל מחיר היעד")
    if (a.get("revisions_up") or 0) > (a.get("revisions_down") or 0):
        pos.append("תחזיות הרווח עולות")
    elif (a.get("revisions_down") or 0) > (a.get("revisions_up") or 0):
        neg.append("תחזיות הרווח יורדות")
    if a.get("beats") is not None and a.get("surprises"):
        if a["beats"] >= 3:
            pos.append("מכה את התחזיות באופן עקבי")
        elif a["beats"] <= 1:
            neg.append("מפספס את התחזיות")
    if not pos and not neg:
        return "תמונה ניטרלית / חסרה"
    return " · ".join([f"👍 {p}" for p in pos] + [f"👎 {n}" for n in neg])


def apply(opps: List[dict], http, max_n: int = 12) -> Dict[str, dict]:
    """Attach `forecast` to the top opportunities (in place); returns {sym: analysis}. Never raises."""
    got = {}
    for o in opps[:max_n]:
        try:
            a = analyze(fetch(http, o["symbol"]), o.get("ref_price") or o.get("price"))
        except Exception:
            continue
        o["forecast"] = a
        got[o["symbol"]] = a
        adj = sum(WEIGHTS.get(t, 0.0) for t in a["tags"])
        if adj:
            o["score"] = round(max(0.0, min(100.0, o["score"] + adj)), 1)
    return got


def save(home: str, items: Dict[str, dict], now: datetime) -> None:
    """Merge into forecasts.json (kept 3 days per symbol) for the app."""
    p = os.path.join(home, "forecasts.json")
    doc = read_json(p) or {}
    cur = doc.get("stocks") or {}
    for s, a in items.items():
        cur[s] = dict(a, updated=now.isoformat())
    cutoff = now.timestamp() - 3 * 86400
    cur = {s: a for s, a in cur.items() if datetime.fromisoformat(a["updated"]).timestamp() >= cutoff}
    write_json(p, dict(updated=now.isoformat(), stocks=cur), indent=None)
