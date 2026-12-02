"""Volume-surge detector: a stock that was quiet suddenly trades many times its normal dollar volume.

Example that motivated it — DOGZ, Nov 2026: ~$9K/day for weeks, then $7.3M on 25/11 (before any news),
$32M on 27/11 (+54%) when a weak, two-week-late press release appeared, +152% in five days.

What it does on every day-mode scan (whole-market movers + watchlist):
  * ratio = today's dollar volume / median daily dollar volume of the previous 60 sessions,
  * surge when ratio >= 10 and the price is up >= 10% today (or ratio >= 50 regardless of direction),
  * stage: "early" (first surge day after a quiet period) vs "late" (already ran: up >= 80% in 5 days),
  * news check: are there headlines from the last 3 days? "no news" is a red flag.
It ALERTS immediately and records every surge in the live track record (mode "surge") so we learn,
with real outcomes, whether entering such moves pays — before anyone trusts it.
"""
from __future__ import annotations

from statistics import median
from typing import List, Optional

from .core import calendar as cal

MIN_RATIO = 10.0
MIN_UP_PCT = 10.0
HUGE_RATIO = 50.0
LATE_RUN_PCT = 80.0


def evaluate(symbol: str, daily_bars, today_price: float, today_dollar_vol: float, change_pct: Optional[float],
             today_low: Optional[float] = None) -> Optional[dict]:
    """daily_bars: completed sessions BEFORE today (oldest first)."""
    hist = list(daily_bars or [])[-60:]
    if len(hist) < 15 or not today_price:
        return None
    base = median(b.close * b.volume for b in hist) or 1.0
    ratio = today_dollar_vol / base
    prev = hist[-1].close
    chg = change_pct if change_pct is not None else 100 * (today_price / prev - 1)
    if not ((ratio >= MIN_RATIO and chg >= MIN_UP_PCT) or ratio >= HUGE_RATIO):
        return None
    run5 = 100 * (today_price / hist[-5].close - 1) if len(hist) >= 5 and hist[-5].close else chg
    prior_surge = any(b.close * b.volume >= MIN_RATIO * base for b in hist[-5:])
    stage = "late" if run5 >= LATE_RUN_PCT or prior_surge else "early"
    return dict(symbol=symbol, price=round(today_price, 4), change_pct=round(chg, 1), ratio=round(ratio, 1),
                dollar_vol=round(today_dollar_vol), base_dollar_vol=round(base), run5_pct=round(run5, 1),
                stage=stage, low=today_low, day=cal.to_et(hist[-1].time).date().isoformat())


def risk_notes(s: dict) -> List[str]:
    out = []
    if s["price"] < 1:
        out.append("מתחת לדולר")
    if s["base_dollar_vol"] < 1e6:
        out.append("מניה דלילה בדרך כלל")
    if not s.get("has_news"):
        out.append("בלי חדשות שמסבירות")
    if s["stage"] == "late":
        out.append("כבר רצה חזק — כניסה מאוחרת")
    return out


def alert_text(s: dict) -> str:
    st = "שלב מוקדם" if s["stage"] == "early" else "שלב מאוחר"
    news = "יש חדשות" if s.get("has_news") else "בלי חדשות"
    return (f"{s['symbol']} {s['change_pct']:+.0f}% · מחזור פי {s['ratio']:,.0f} מהרגיל "
            f"(${s['dollar_vol'] / 1e6:,.1f}M) · {st} · {news}. "
            f"⚠️ סיכון קיצוני: {', '.join(risk_notes(s)) or 'תנודתיות גבוהה'}. מעקב בלבד — לא המלצה.")


def as_opportunity(s: dict, signal_time: str) -> dict:
    """Shape for tracking.record (mode 'surge'): entry = next session open; stop = surge-day low."""
    stop = s.get("low") or s["price"] * 0.8
    return dict(symbol=s["symbol"], strategy=f"surge_{s['stage']}", signal_time=signal_time, ref_price=s["price"],
                strategy_he="זינוק מחזור — " + ("מוקדם" if s["stage"] == "early" else "מאוחר"),
                stop=round(min(stop, s["price"] * 0.95), 4), target=None, proven=False, evidence_grade="untested",
                score=None)
