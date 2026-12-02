"""Whole-market US universe (beyond the S&P 500), from free sources.

* nasdaqtrader.com symbol directories: every NASDAQ / NYSE / NYSE American / Arca listing (~13k lines).
  We keep common stocks only (no ETFs, test issues, warrants, units, rights, preferreds, notes).
* A weekly liquidity screen (median 20-day dollar volume and price) keeps what can actually be traded.
* Yahoo's predefined screeners (most actives, gainers, small-cap gainers) give the stocks moving TODAY
  across the whole market — added to the day universe on every scan.
"""
from __future__ import annotations

import os
import re
from statistics import median
from typing import Dict, List, Optional

LISTS = ("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
         "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt")
SCREENS = ("most_actives", "day_gainers", "small_cap_gainers", "aggressive_small_caps")
_BAD_NAME = re.compile(r"\b(warrant|warrants|unit|units|right|rights|preferred|depositary shares? representing|"
                       r"notes? due|debentures?|% |acquisition corp|etn|trust units)\b", re.I)


def parse_directory(text: str, nasdaq_format: bool) -> Dict[str, str]:
    """symbol -> security name, common stocks only."""
    lines = [l for l in text.splitlines() if "|" in l and not l.startswith("File Creation")]
    if not lines:
        return {}
    head = lines[0].split("|")
    col = {h: i for i, h in enumerate(head)}
    sym_col = col.get("Symbol", col.get("ACT Symbol", 0))
    out = {}
    for l in lines[1:]:
        r = l.split("|")
        if len(r) < len(head):
            continue
        sym, name = r[sym_col].strip(), r[col["Security Name"]].strip()
        if r[col["Test Issue"]] == "Y" or r[col["ETF"]] == "Y":
            continue
        if nasdaq_format and r[col.get("Financial Status", 0)] not in ("N", ""):   # deficient / delinquent / bankrupt
            continue
        if not re.fullmatch(r"[A-Z]{1,5}", sym) or _BAD_NAME.search(name):
            continue
        out[sym] = re.sub(r"\s*-\s*(Common Stock|Class [A-Z] Common Stock|Ordinary Shares?|American Depositary Shares?).*$",
                          "", name).strip()
    return out


def fetch_directory(http) -> Dict[str, str]:
    out = {}
    for i, url in enumerate(LISTS):
        txt = http.get(url, headers={"User-Agent": "Mozilla/5.0"}).decode("utf-8", "replace")
        out.update(parse_directory(txt, nasdaq_format=(i == 0)))
    return out


def liquidity_screen(provider, symbols: List[str], end, min_price: float = 1.0, min_dollar_vol: float = 2e6,
                     log=print) -> Dict[str, dict]:
    """Median 20-day dollar volume and last price per symbol; keeps tradable names only."""
    from datetime import timedelta

    from ..core.parallel import pmap
    keep = {}
    res = pmap(lambda s: provider.daily(s, end - timedelta(days=45), end), symbols, workers=6)
    for sym, (ok, s) in res.items():
        if not ok or not getattr(s, "bars", None) or len(s.bars) < 10:
            continue
        b = s.bars[-20:]
        dv = median(x.close * x.volume for x in b)
        if b[-1].close >= min_price and dv >= min_dollar_vol:
            keep[sym] = dict(dv=round(dv), price=round(b[-1].close, 4))
    log(f"whole-market screen: {len(keep)}/{len(symbols)} tradable (price >= ${min_price}, median $vol >= ${min_dollar_vol:,.0f})")
    return keep


def movers(http, min_price: float = 1.0, min_dollar_vol: float = 5e6, cap: int = 40) -> List[dict]:
    """Stocks moving today across the whole market (Yahoo predefined screeners)."""
    seen = {}
    for scr in SCREENS:
        try:
            j = http.get_json(f"https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds={scr}&count=100",
                              headers={"User-Agent": "Mozilla/5.0"}, ttl=120)
            quotes = j["finance"]["result"][0]["quotes"]
        except Exception:
            continue
        for q in quotes:
            sym, px, vol = q.get("symbol"), q.get("regularMarketPrice"), q.get("regularMarketVolume")
            if not sym or not re.fullmatch(r"[A-Z]{1,5}", sym) or not px or not vol:
                continue
            if q.get("quoteType") not in (None, "EQUITY"):
                continue
            if px >= min_price and px * vol >= min_dollar_vol and sym not in seen:
                seen[sym] = dict(symbol=sym, price=px, dollar_vol=round(px * vol), screen=scr,
                                 change_pct=q.get("regularMarketChangePercent"), name=q.get("shortName"))
    return sorted(seen.values(), key=lambda m: -m["dollar_vol"])[:cap]


def small_cap_note(price: Optional[float], dollar_vol: Optional[float]) -> Optional[str]:
    if price is not None and price < 5:
        return "מניה זולה (מתחת ל-$5) — תנודתית מאוד"
    if dollar_vol is not None and dollar_vol < 20e6:
        return "מחזור מסחר נמוך — קשה לצאת במחיר טוב"
    return None
