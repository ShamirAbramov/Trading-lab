"""The entry agent: which 1-minute candle to enter a Tel Aviv gap trade on (owner 14.12).

Test 14.12 (experiments/entry_1m.py, the ~21 days of 1-minute bars Yahoo gives, 106 signals): entering on the FIRST
candle (the open) beat every other rule in both halves of the period: waiting 1-30 minutes, waiting for 1-2 candles in
the trade's direction, or a limit 0.3%/0.5% further away. So the agent says "enter on the first candle", and every day
it records what each other rule would have made on today's trades (record-only). Each day's 1-minute bars are kept
(lab/bars_1m/), so the test grows; a rule gets the robot's entry only if it beats the open on enough new trades.
"""
from __future__ import annotations

import gzip
import json
import os
from typing import Dict, List, Optional, Tuple

RULE_NOW = "open"
ADVICE_HE = "להיכנס בנר הראשון (הפתיחה). בבדיקה על נרות של דקה, כל המתנה הייתה גרועה יותר."


def run_trade(bars, i: int, e: float, long: bool, tgt_px: float, stop_pct: float, cost: float = 0.0) -> Optional[float]:
    sgn = 1 if long else -1
    sp = e * (1 - sgn * stop_pct / 100)
    if (long and tgt_px <= e) or (not long and tgt_px >= e):
        return None
    for b in bars[i:]:
        if (long and b.low <= sp) or (not long and b.high >= sp):
            return -stop_pct - cost
        if (long and b.high >= tgt_px) or (not long and b.low <= tgt_px):
            return sgn * 100 * (tgt_px / e - 1) - cost
    return sgn * 100 * (bars[-1].close / e - 1) - cost


def entries(bars, long: bool) -> Dict[str, Optional[Tuple[int, float]]]:
    """{rule: (candle index, entry price)} using only candles up to that point; None = no trade."""
    o = bars[0].open
    sgn = 1 if long else -1
    out: Dict[str, Optional[Tuple[int, float]]] = {"open": (0, o)}
    for k in (1, 3, 5, 10, 15, 30):
        out[f"delay_{k}"] = (k, bars[k].open) if len(bars) > k else None
    for need, name in ((1, "confirm"), (2, "confirm2")):
        run, hit = 0, None
        for j, b in enumerate(bars[:60]):
            run = run + 1 if sgn * (b.close - b.open) > 0 else 0
            if run >= need and j + 1 < len(bars):
                hit = (j + 1, bars[j + 1].open)
                break
        out[name] = hit
    for x in (0.3, 0.5):
        lim = o * (1 - sgn * x / 100)
        hit = None
        for j, b in enumerate(bars[:30]):
            if (long and b.low <= lim) or (not long and b.high >= lim):
                hit = (j, min(lim, b.open) if long else max(lim, b.open))
                break
        out[f"pullback_{x}"] = hit
    return out


def compare(bars, long: bool, tgt_px: float, stop_pct: float) -> Dict[str, Optional[float]]:
    """What each entry rule would have made today on one trade (% before cost)."""
    out = {}
    for rule, en in entries(bars, long).items():
        out[rule] = None if en is None else (lambda v: None if v is None else round(v, 3))(
            run_trade(bars, en[0], en[1], long, tgt_px, stop_pct))
    return out


def archive(home: str, day: str, provider, tickers: List[str]) -> int:
    """Keep today's 1-minute bars of every Tel Aviv pair, so the entry test grows past Yahoo's ~30 days."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    il = ZoneInfo("Asia/Jerusalem")
    out = {}
    for ta in tickers:
        try:
            bars = [b for b in provider.intraday(ta, "1m", 1).bars if b.time.astimezone(il).date().isoformat() == day]
        except Exception:
            continue
        if bars:
            out[ta] = [[b.time.isoformat(), b.open, b.high, b.low, b.close, b.volume] for b in bars]
    if out:
        d = os.path.join(home, "bars_1m")
        os.makedirs(d, exist_ok=True)
        with gzip.open(os.path.join(d, f"{day}.json.gz"), "wt", encoding="utf-8") as f:
            json.dump(dict(day=day, saved=datetime.now(il).isoformat(timespec="seconds"), bars=out), f)
    return len(out)


def load_day(home: str, day: str, ta: str):
    from datetime import datetime
    from .core.bars import Bar
    p = os.path.join(home, "bars_1m", f"{day}.json.gz")
    if not os.path.exists(p):
        return []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        rows = (json.load(f).get("bars") or {}).get(ta) or []
    return [Bar(datetime.fromisoformat(t), o, h, lo, c, v) for t, o, h, lo, c, v in rows]
