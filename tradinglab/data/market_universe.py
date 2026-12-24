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
from datetime import datetime, timedelta, timezone
from collections import Counter
from typing import Dict, List, Optional

LISTS = ("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
         "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt")
SCREENS = ("most_actives", "day_gainers", "small_cap_gainers", "aggressive_small_caps")
_BAD_NAME = re.compile(r"\b(warrant|warrants|unit|units|right|rights|preferred|depositary shares? representing|"
                       r"notes? due|debentures?|% |acquisition corp|etn|trust units)\b", re.I)


def _stock_symbol(sym: str) -> Optional[str]:
    # Nasdaq Trader ACT common share classes use a dot; Yahoo uses a dash.
    # Never normalize $, preferred/rights/warrant suffixes to ordinary shares.
    if re.fullmatch(r"[A-Z]{1,5}", sym):
        return sym
    if re.fullmatch(r"[A-Z]{1,5}\.[A-Z]", sym):
        return sym.replace(".", "-")
    return None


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
        sym = _stock_symbol(sym)
        if sym is None or _BAD_NAME.search(name):
            continue
        out[sym] = re.sub(r"\s*-\s*(Common Stock|Class [A-Z] Common Stock|Ordinary Shares?|American Depositary Shares?).*$",
                          "", name).strip()
    return out


def _directory_footer(text: str, now: datetime, nasdaq_format: bool):
    """The official generation timestamp is an ET file clock, not a trade clock."""
    from ..core import calendar as cal
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    if len(lines)<1002:
        raise ValueError("directory unexpectedly short")
    head=set(lines[0].split("|"))
    required={"Security Name","ETF","Test Issue","Symbol" if nasdaq_format else "ACT Symbol"}
    if nasdaq_format:
        required.add("Financial Status")
    if not required <= head:
        raise ValueError("directory schema incomplete")
    m=re.fullmatch(r"File Creation Time: (\d{8}\d{2}:\d{2})\|+",lines[-1])
    if not m:
        raise ValueError("directory has no valid end-of-file timestamp")
    stamp=datetime.strptime(m.group(1),"%m%d%Y%H:%M").replace(tzinfo=cal.ET)
    current=now.astimezone(cal.ET).date()
    if stamp>now or stamp.date()<cal.prev_trading_day(current):
        raise ValueError("directory stale or future")
    return stamp


def fetch_directory(http, now=None) -> Dict[str, str]:
    out = {}
    now=now or datetime.now(timezone.utc)
    if now.utcoffset() is None:
        raise ValueError("directory check requires aware time")
    for i,url in enumerate(LISTS):
        txt=http.get(url,headers={"User-Agent":"Mozilla/5.0"}).decode("utf-8","replace")
        _directory_footer(txt,now,nasdaq_format=(i==0))
        parsed=parse_directory(txt,nasdaq_format=(i==0))
        if not parsed:
            raise ValueError("empty eligible directory")
        for key,value in parsed.items():
            if key in out and out[key]!=value:
                raise ValueError("duplicate conflicting listing identity")
            out[key]=value
    return out


def liquidity_screen(provider, symbols: List[str], end, min_price: float = 1.0, min_dollar_vol: float = 2e6,
                     log=print, *, expected_session=None, return_stats=False):
    """Evaluate current common-share universe using only completed, measured daily history."""
    from ..core import calendar as cal
    from ..core.parallel import pmap
    expected_session=expected_session or end
    expected=list(cal.trading_days(expected_session-timedelta(days=45),expected_session))[-20:]
    keep={};counts=Counter()
    res=pmap(lambda s:provider.daily(s,end-timedelta(days=45),end),symbols,workers=6)
    for sym,(ok,s) in res.items():
        if not ok or not getattr(s,"bars",None) or getattr(s,"synthetic",False):
            counts["missing"]+=1;continue
        b=[x for x in s.bars if cal.to_et(x.time).date()<=expected_session][-20:]
        if not b or cal.to_et(b[-1].time).date()!=expected_session:
            counts["stale"]+=1;continue
        days=[cal.to_et(x.time).date() for x in b]
        if len(b)<20:
            # Explicit short history only if consecutive through the latest completed day.
            counts["short_history" if days==expected[-len(days):] else "gapped_history"]+=1
            continue
        if days!=expected:
            counts["gapped_history"]+=1;continue
        dv=median(x.close*x.volume for x in b)
        if b[-1].close>=min_price and dv>=min_dollar_vol:
            keep[sym]=dict(dv=round(dv),price=round(b[-1].close,4))
            counts["eligible"]+=1
        else:
            counts["threshold_rejected"]+=1
    evaluated=counts["eligible"]+counts["threshold_rejected"]
    stats=dict(requested=len(symbols),evaluated=evaluated,counts=dict(counts),
               coverage_pct=100*evaluated/len(symbols) if symbols else 0,
               market_as_of=expected_session.isoformat())
    log(f"whole-market screen: {len(keep)}/{len(symbols)} eligible; {evaluated} fully evaluated")
    return (keep,stats) if return_stats else keep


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
            if not sym or not re.fullmatch(r"[A-Z]{1,5}(?:-[A-Z])?", sym) or not px or not vol:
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
