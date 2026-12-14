"""Data-quality agent (rules, no AI): may the system decide on this data?

Checks one bar series (and optionally a second source for the same symbol):
- stale       the newest bar is older than allowed for this interval (during the session)
- gaps        bars missing inside the session (holes bigger than 2 intervals)
- broken      high < low, open/close outside [low, high], price <= 0, non-increasing times, duplicates
- spike       a one-bar jump of more than SPIKE_ATR x the typical bar range that comes straight back (a bad print)
- zero_volume too many bars with no volume (a quote, not trades)
- cross       a second source disagrees with the first on the last price by more than CROSS_TOL_PCT

Verdict: "ok" (use it), "warn" (use it, say so), "block" (do not decide on it). Every issue says what and where,
so the reason can be shown in the app and kept in the journal. Owner: "מניעת החלטות המבוססות על נתונים שלא ניתן לאמת".
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from statistics import median
from typing import List, Optional, Sequence

SPIKE_ATR = 8.0           # one bar range more than 8x the median bar range, then reverted
CROSS_TOL_PCT = 1.0       # two sources disagree on the last price by more than 1%
ZERO_VOL_SHARE = 0.5
BLOCK = {"stale", "broken", "cross", "empty"}


def _issue(kind: str, he: str, at=None, **kw) -> dict:
    d = dict(kind=kind, he=he)
    if at is not None:
        d["at"] = at.isoformat() if isinstance(at, datetime) else str(at)
    d.update(kw)
    return d


def check_bars(bars: Sequence, now: Optional[datetime] = None, interval_min: float = 5.0,
               max_age_min: Optional[float] = None, in_session: bool = True, other: Optional[Sequence] = None) -> dict:
    """bars: objects with time/open/high/low/close/volume (core.bars.Bar or the like), oldest first."""
    now = now or datetime.now(timezone.utc)
    issues: List[dict] = []
    if not bars:
        return dict(verdict="block", issues=[_issue("empty", "אין נתונים")], n=0)
    # broken bars
    prev_t = None
    for b in bars:
        px = (b.open, b.high, b.low, b.close)
        if any(x is None or x <= 0 for x in px):
            issues.append(_issue("broken", "מחיר אפס או שלילי", b.time))
        elif b.high < b.low or not (b.low <= b.open <= b.high) or not (b.low <= b.close <= b.high):
            issues.append(_issue("broken", "נר לא תקין (גבוה/נמוך לא מסתדרים)", b.time))
        if prev_t is not None and b.time <= prev_t:
            issues.append(_issue("broken", "זמנים כפולים או לא בסדר", b.time))
        prev_t = b.time
    # stale
    limit = max_age_min if max_age_min is not None else interval_min * 3
    age = (now - bars[-1].time).total_seconds() / 60 - interval_min      # a bar is stamped at its open
    if in_session and age > limit:
        issues.append(_issue("stale", f"הנתון האחרון בן {age:.0f} דקות", bars[-1].time, age_min=round(age, 1)))
    # holes inside the series (same day only)
    holes = 0
    for a, b in zip(bars, bars[1:]):
        if a.time.date() == b.time.date() and b.time - a.time > timedelta(minutes=interval_min * 2.01):
            holes += 1
            if holes <= 3:
                issues.append(_issue("gaps", "חסרים נרות", a.time, missing_min=round((b.time - a.time).total_seconds() / 60)))
    # spikes that revert
    rng = [b.high - b.low for b in bars if b.high > 0 and b.low > 0]
    med = median(rng) if rng else 0
    if med > 0:
        for i in range(1, len(bars) - 1):
            a, b, c = bars[i - 1], bars[i], bars[i + 1]
            up = b.high - max(a.close, c.close)
            dn = min(a.close, c.close) - b.low
            if max(up, dn) > SPIKE_ATR * med and abs(c.close - a.close) < 2 * med:
                issues.append(_issue("spike", "קפיצת מחיר שחזרה מיד (כנראה הדפסה שגויה)", b.time,
                                     size=round(max(up, dn) / med, 1)))
    # volume
    zv = sum(1 for b in bars if not b.volume)
    if len(bars) >= 6 and zv / len(bars) > ZERO_VOL_SHARE:
        issues.append(_issue("zero_volume", "רוב הנרות בלי מחזור", share=round(zv / len(bars), 2)))
    # second source
    if other:
        a, b = bars[-1].close, other[-1].close
        if a and b:
            diff = abs(a / b - 1) * 100
            if diff > CROSS_TOL_PCT:
                issues.append(_issue("cross", f"שני מקורות לא מסכימים ({diff:.1f}%)", bars[-1].time, diff_pct=round(diff, 2)))
    kinds = {i["kind"] for i in issues}
    verdict = "block" if kinds & BLOCK else ("warn" if issues else "ok")
    return dict(verdict=verdict, issues=issues, n=len(bars), last=bars[-1].time.isoformat())


def check_quote(price: Optional[float], at: Optional[datetime], now: Optional[datetime] = None,
                max_age_min: float = 10.0, ref: Optional[float] = None, max_move_pct: float = 40.0) -> dict:
    """One price (e.g. a live quote): present, fresh, and not an impossible jump from a reference."""
    now = now or datetime.now(timezone.utc)
    issues = []
    if price is None or price <= 0:
        issues.append(_issue("empty", "אין מחיר"))
    if at is None:
        issues.append(_issue("stale", "אין זמן למחיר"))
    elif (now - at).total_seconds() / 60 > max_age_min:
        issues.append(_issue("stale", f"המחיר בן {(now - at).total_seconds() / 60:.0f} דקות", at))
    if price and ref and abs(price / ref - 1) * 100 > max_move_pct:
        issues.append(_issue("broken", f"קפיצה של {abs(price / ref - 1) * 100:.0f}% מול מחיר הייחוס"))
    kinds = {i["kind"] for i in issues}
    return dict(verdict="block" if kinds & BLOCK else ("warn" if issues else "ok"), issues=issues)


def gate(verdicts: Sequence[dict]) -> dict:
    """Combine several checks: one block blocks the decision."""
    vs = [v.get("verdict") for v in verdicts]
    out = "block" if "block" in vs else ("warn" if "warn" in vs else "ok")
    return dict(verdict=out, issues=[i for v in verdicts for i in v.get("issues") or []])
