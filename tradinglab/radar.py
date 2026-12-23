"""Breakout radar — catch intraday breakouts as they START, minute by minute (not a historical study).

Every 5-minute scan "arms" each watched stock with today's levels: high of day, opening-range high,
VWAP, 5-minute ATR, previous close and normal daily volume. Then every minute (between scans) the live
price + today's volume are checked. A breakout is flagged the first minute that:
  * price makes a NEW HIGH OF DAY above the armed high (by >= 0.1%), after the first 15 minutes,
  * the stock is up >= 2% on the day and trading ABOVE VWAP (buyers in control),
  * relative volume for this time of day >= 1.5x (real participation, not a thin drift).
It gets a quality score, a suggested stop (below VWAP / the broken level) and a 2R target, an instant
alert, and is followed in the live track record (mode "radar": entry = next 5-minute bar, exit at stop,
target or the close) — so we learn from REAL outcomes, day by day, which breakouts follow through.
"""
from __future__ import annotations

from typing import Optional

from .core import calendar as cal

# A-grade = the only breakouts the "breakouts only" book takes (and the only ones that alert):
A_MIN_SCORE = 70.0
A_MIN_RVOL = 2.0
A_LAST_MINUTE = 120            # only the first two hours (later breakouts lost heavily in the 60-day replay)
# "Breakout day" confirmation: A-grade requires that the most recent radar breakout of TODAY that has already
# CLOSED was a winner — breakouts cluster: on a breakout day they keep working, on a chop day they keep failing.
# Causal 60-day replay (experiments/radar_backtest.py, run 47568030175; entry at the break, 1.5-ATR stop, 2R):
#   first 2h, last closed breakout today was a WIN : n=102, +0.46R/trade, 56% win, both halves (+0.66R / +0.29R)
#   first 2h, last closed was a LOSS               : n=687, -0.06R (second half -0.23R)
#   first 2h, nothing closed yet (first of the day): n=713, -0.09R
# Across days there was NO persistence (a good day did not predict the next day).
# Earlier rule (relative strength vs SPY) did not hold on the last month of 1-minute bars -> recorded, not required.
RISK_ILS = 500.0               # risk per trade = 2.5% of the 20,000 ILS book (owner's choice, 2026-12-06)
MAX_POSITION_ILS = 20000.0     # never more than the whole book in one breakout (wide stop -> smaller risk)
STOP_ATR = 1.5
MIN_UP_PCT = 2.0
MIN_RVOL = 1.5
MIN_MINUTES = 15
BREAK_MARGIN = 0.001


def expected_volume_fraction(minutes_from_open: float) -> float:
    """Share of a normal day's volume traded by this minute (front-loaded: ~12% in the first minutes)."""
    m = max(0.0, min(390.0, minutes_from_open))
    return min(1.0, 0.12 + 0.88 * m / 390.0)


def arm_levels(today_bars, prev_close: Optional[float], avg_daily_volume: Optional[float]) -> Optional[dict]:
    if len(today_bars) < 3:
        return None
    pv = sum(((b.high + b.low + b.close) / 3) * b.volume for b in today_bars)
    v = sum(b.volume for b in today_bars)
    trs = [max(today_bars[i].high - today_bars[i].low, abs(today_bars[i].high - today_bars[i - 1].close),
               abs(today_bars[i].low - today_bars[i - 1].close)) for i in range(1, len(today_bars))][-14:]
    return dict(hod=max(b.high for b in today_bars), orb_high=max(b.high for b in today_bars[:3]),
                vwap=round(pv / v, 4) if v else None, atr5=round(sum(trs) / len(trs), 4) if trs else None,
                prev_close=prev_close, adv=avg_daily_volume, last=today_bars[-1].close, bars=len(today_bars))


def check(sym: str, lv: dict, q: dict, minutes_from_open: float, min_minutes: float = MIN_MINUTES,
          market_weak: Optional[bool] = None, day_on: Optional[bool] = None, min_rvol: float = MIN_RVOL) -> Optional[dict]:
    """lv: armed levels; q: live quote {price, day_volume, prev_close}. Returns a breakout event or None."""
    price = q.get("price")
    if not price or minutes_from_open < min_minutes or minutes_from_open > 375:
        return None
    hod = lv.get("hod")
    if not hod or price < hod * (1 + BREAK_MARGIN):
        return None
    prev = lv.get("prev_close") or q.get("prev_close")
    chg = 100 * (price / prev - 1) if prev else None
    if chg is None or chg < MIN_UP_PCT:
        return None
    vwap = lv.get("vwap")
    if vwap and price <= vwap:
        return None
    rvol = None
    if q.get("day_volume") and lv.get("adv"):
        rvol = q["day_volume"] / (lv["adv"] * expected_volume_fraction(minutes_from_open))
    if min_rvol > 0 and (rvol is None or rvol < min_rvol):
        return None
    rvol = rvol or 0.0
    atr = lv.get("atr5") or price * 0.004
    # stop with room to breathe: 1.5 five-minute ATRs below the broken level (60-day replay with entry AT the
    # break: tighter 1-ATR/VWAP stops got shaken out; 1.5 ATR + 2R was the best of 9 stop/target combos)
    stop = hod - STOP_ATR * atr
    stop = min(stop, price * 0.995)                      # at least 0.5% room
    stop = max(stop, price * 0.94)                       # never more than 6% away
    risk = price - stop
    above_vwap = 100 * (price / vwap - 1) if vwap else 0.0
    score = min(100.0, 30 + 12 * min(rvol, 5) + 2.5 * min(chg, 12) - 4 * max(0.0, above_vwap - 3)
                + (10 if minutes_from_open <= 120 else 0))
    grade_a = minutes_from_open <= A_LAST_MINUTE and day_on is True
    return dict(symbol=sym, price=round(price, 4), level=round(hod, 4), change_pct=round(chg, 2),
                rvol=round(rvol, 1), vwap=vwap, above_vwap_pct=round(above_vwap, 2), stop=round(stop, 4),
                target=round(price + 2 * risk, 4), risk_pct=round(100 * risk / price, 2), score=round(score, 1),
                minutes=int(minutes_from_open), grade="A" if grade_a else "B", market_weak=market_weak, day_on=day_on)


def size(price: float, stop: float, fx: float, risk_ils: float = RISK_ILS, max_pos_ils: float = MAX_POSITION_ILS) -> dict:
    """How many shares: lose at most `risk_ils` if the stop is hit, and never put more than `max_pos_ils` in one trade."""
    per_share_risk = (price - stop) * fx
    if price <= 0 or per_share_risk <= 0 or fx <= 0:
        return dict(shares=0, cost_ils=0, risk_ils=0)
    n = int(min(risk_ils / per_share_risk, max_pos_ils / (price * fx)))
    return dict(shares=n, cost_ils=round(n * price * fx), risk_ils=round(n * per_share_risk))


def alert_text(e: dict) -> str:
    """Phone alert body: 3 short lines a person can act on in seconds. The details live in the app."""
    fx = (e.get("cost_ils") / (e["shares"] * e["price"])) if e.get("shares") and e.get("cost_ils") else None
    cost = f" (≈₪{e['cost_ils']:,})" if e.get("cost_ils") else ""
    loss = f" (-₪{e['risk_ils']})" if e.get("risk_ils") else ""
    gain = f" (+₪{round(e['shares'] * (e['target'] - e['price']) * fx):,})" if fx else ""
    return (f"מחיר: ${e['price']:.2f}{cost}\n"
            f"יוצאים בהפסד: ${e['stop']:.2f}{loss}\n"
            f"יוצאים ברווח: ${e['target']:.2f}{gain}\n"
            f"לא הגיע לאף אחד? מוכרים בסוף היום.")


def alert_title(e: dict) -> str:
    return f"👀 {e['symbol']} · למעקב בלבד"


def observation_timing(quote: dict, observed_at) -> dict:
    """Record feed time separately from local detection; don't assume fresh when missing."""
    t = quote.get("time")
    if t is None or getattr(t, "tzinfo", None) is None or t.utcoffset() is None:
        return dict(observed_at=observed_at.isoformat(), quote_at=None,
                    quote_age_seconds=None, quote_freshness="unknown")
    age = (observed_at - t).total_seconds()
    return dict(observed_at=observed_at.isoformat(), quote_at=t.isoformat(),
                quote_age_seconds=round(age, 1),
                quote_freshness="fresh" if 0 <= age <= 90 else "stale" if age > 90 else "invalid")


def entry_notice(candidate: dict, result: dict) -> tuple[str, str]:
    """Describe the actual decision; a candidate is never an executed order."""
    sym = candidate["symbol"]
    if result.get("ok") is not True:
        reason = result.get("reason") or "לא התקבל אישור כניסה"
        quality = {"stale": " · הציטוט באיחור", "invalid": " · זמן ציטוט לא תקין",
                   "unknown": " · זמן הציטוט לא אומת"}.get(candidate.get("quote_freshness"), "")
        return alert_title(candidate), (f"מחיר בזיהוי: ${candidate['price']:.4g}{quality} · לא נפתחה עסקה.\n"
                                        f"סיבה: {reason}")
    order = result["order"]
    return (f"🧪 {sym} · נפתחה עסקה מדומה",
            f"{order['shares']:,} מניות במחיר מדומה ${order['price']:.4g} · בלי כסף אמיתי.")


def alert_extras(sym: str) -> dict:
    """Tap (or the button) opens THIS stock's page and chart in our app — never a third-party symbol lookup."""
    from .alerts import SITE
    return dict(click=f"{SITE}#{sym}", actions=[dict(label=f"גרף {sym}", url=f"{SITE}#{sym}")])


def trade_risk(r: dict) -> float:
    """ILS actually at risk in this trade (the size cap can make it smaller than RISK_ILS)."""
    return float(r.get("risk_ils") or RISK_ILS)


def r_multiple(r: dict) -> Optional[float]:
    """Net R of a closed radar trade: net return / initial risk (both in %)."""
    if r.get("ret_final") is None or not r.get("ref_price") or not r.get("stop"):
        return None
    risk = 100 * (r["ref_price"] - r["stop"]) / r["ref_price"]
    return round(r["ret_final"] / risk, 2) if risk > 0 else None


def exit_alert(r: dict) -> Optional[tuple]:
    """(title, body) for a closed A trade, or None."""
    R = r_multiple(r)
    if R is None:
        return None
    ils = round(R * trade_risk(r))
    money = f"{'+' if ils >= 0 else '-'}₪{abs(ils)}"
    head = {"target": f"🎯 {r['symbol']} הגיעה ליעד", "stop": f"🛑 {r['symbol']} ירדה לסטופ",
            "time": f"⏰ {r['symbol']} — סוף היום"}.get(r.get("outcome"), f"{r['symbol']} נסגרה")
    return f"{head}: {money}", f"מוכרים את כל המניות של {r['symbol']}."


NOVOL_HE = "פריצה בלי סינון נפח יחסי (רק מעקב)"
NV_MIN_DOLLARS = 20e6     # owner 14.12 "לא חייב נפח פי 2, רק שיהיה נפח גדול": at least $20M traded today so far


def new_events(events: list[dict], previous: list[dict], day: str) -> list[dict]:
    """Deduplicate one session's observed levels without suppressing a later A qualification.

    A prior B/N/watch is observation, not a qualified A. Preserve the original
    suppression of repeated watches and weaker events after A, while allowing
    the first actual A at that level to enter the independent paper journal.
    """
    def key(e):
        return e["symbol"], round(e["level"], 2)

    prior = [e for e in previous if e.get("time", "")[:10] == day]
    seen = {key(e) for e in prior}
    seen_a = {key(e) for e in prior if e.get("grade") == "A"}
    out = []
    for e in events:
        k = key(e)
        is_a = e.get("grade") == "A"
        if k in seen_a or (k in seen and not is_a):
            continue
        out.append(e)
        seen.add(k)
        if is_a:
            seen_a.add(k)
    return out


def as_opportunity(e: dict, time_iso: str) -> dict:
    if e.get("grade") == "N":                 # owner 14.12: breakouts the volume rule rejected, measured on their own
        return dict(symbol=e["symbol"], strategy="radar_nv", strategy_he=NOVOL_HE, signal_time=time_iso,
                    ref_price=e["price"], stop=e["stop"], target=e["target"], proven=False, evidence_grade="untested",
                    risk_ils=e.get("risk_ils"), shares=e.get("shares"), score=e["score"], agree_n=1)
    a = e.get("grade") == "A"
    return dict(symbol=e["symbol"], strategy="radar_a" if a else "radar_b",
                strategy_he="פריצה A (נכנסים)" if a else "פריצה B (רק מעקב)", signal_time=time_iso,
                ref_price=e["price"], stop=e["stop"], target=e["target"], proven=False, evidence_grade="untested",
                risk_ils=e.get("risk_ils"), shares=e.get("shares"),
                score=e["score"], agree_n=1)


def book(records, start_day: str, today: str, strategies=("radar_a",)) -> dict:
    """'Breakouts only' book: every A-grade breakout risks up to RISK_ILS (its real sized risk); days without one are no-trade days.
    P&L per trade = R multiple x the ILS at risk, R = net return / initial risk (from the live track record)."""
    from datetime import date, timedelta
    days, d = [], date.fromisoformat(start_day)
    while d <= date.fromisoformat(today):
        if cal.is_trading_day(d):
            days.append(d.isoformat())
        d += timedelta(days=1)
    per = {k: dict(day=k, trades=0, pnl_ils=0.0, open=0) for k in days}
    trades = []
    for r in records:
        if r.get("strategy") not in strategies:
            continue
        k = r["signal_time"][:10]
        risk_pct = 100 * (r["ref_price"] - r["stop"]) / r["ref_price"] if r.get("stop") and r.get("ref_price") else None
        if k not in per or not risk_pct or risk_pct <= 0:
            continue
        if r.get("status") == "closed":
            R = r["ret_final"] / risk_pct
            per[k]["trades"] += 1
            per[k]["pnl_ils"] += R * trade_risk(r)
            trades.append(R)
        elif r.get("status") == "open":
            per[k]["open"] += 1
    rows = [dict(v, pnl_ils=round(v["pnl_ils"], 0)) for v in per.values()]
    traded = [x for x in rows if x["trades"]]
    return dict(start=start_day, risk_ils=RISK_ILS, days=len(rows), days_traded=len(traded),
                days_no_trade=len(rows) - len(traded), trades=len(trades), total_ils=round(sum(x["pnl_ils"] for x in rows)),
                win_rate_pct=round(100 * sum(1 for R in trades if R > 0) / len(trades), 1) if trades else None,
                avg_R=round(sum(trades) / len(trades), 2) if trades else None,
                green_days=sum(1 for x in traded if x["pnl_ils"] > 0), red_days=sum(1 for x in traded if x["pnl_ils"] < 0),
                recent=rows[-15:][::-1])


def day_on(records, today_iso: str, now_iso: str) -> Optional[bool]:
    """'Breakout day': True once ANY radar breakout of today has already closed (by exit time) as a winner; False if
    some closed but none won; None if none closed yet.
    experiments/radar_dayon.py (58 sessions, 1,493 first-2h breakouts, 2R exit): ANY +0.246R x 196 trades (both halves
    positive) vs the earlier 'last one won' +0.290R x 75 — slightly less per trade, 2.6x the trades, ~2.2x the total."""
    done = [r for r in records if r.get("signal_time", "")[:10] == today_iso and r.get("status") == "closed"
            and r.get("exit_time") and r["exit_time"] <= now_iso and r.get("ret_final") is not None]
    if not done:
        return None
    return any(r["ret_final"] > 0 for r in done)


def minutes_from_open(now) -> float:
    et = now.astimezone(cal.ET)
    s = cal.session(et.date())
    return (et - s[0]).total_seconds() / 60 if s else -1
