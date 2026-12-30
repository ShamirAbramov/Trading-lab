"""The trading robot: ONE virtual account of ₪20,000 for everything it trades (New York breakouts and Tel Aviv
catch-up trades), sized per trade from the same cash. Paper money only.

The trading robot: a virtual account that executes the tested breakout strategy by itself. Paper money only.

What it does, every minute of the session (called from Cloud.watch):
  * enters every A-grade breakout (sized to RISK_ILS, limited by the cash it has), with a stop and a 2R target;
  * sells at the stop, at the target, or 5 minutes before the close — never holds overnight;
  * logs every order with time and price, and reports each fill to the phone.
Safety rules (a professional robot stops itself):
  * from 23.12, at most two unique paper entries per day in each exchange: two in Tel Aviv and two in New York
    (owner 22.12 "שתיים בכל בורסה");
    existing cash and loss limits remain in force; one position per stock;
  * daily loss limit: after DAILY_LOSS_ILS lost today it stops entering until tomorrow;
  * the KILL_SWITCH file (control workflow kill-on) blocks all new entries, Tel Aviv included;
  * money guards (owner 19.12 "תוסיף עוד מערכות הגנה על הכסף"), for the whole account, Tel Aviv included:
    the daily loss stop also counts Tel Aviv results; a weekly loss of WEEKLY_LOSS_ILS stops new entries until the
    next week; a fall of MAX_DRAWDOWN_FRACTION below the account's highest equity locks all new entries until the
    owner resumes (control workflow kill-off); each guard that trips sends one phone alert;
  * costs: max($0.01/share, 0.10% of price), or more for a verified spread; unchanged commission.
  * sub-$2 candidates require fresh, timestamped bid/ask; prices alone do not qualify.
"""
from __future__ import annotations

import os
import math
from datetime import datetime, timedelta
from math import isfinite
from typing import Dict, List, Optional

from . import radar
from .paper_audit import payoff, reconciled
from .core import calendar as cal
from .core.io import read_json, write_json

START_ILS = 20000.0
DAILY_ENTRY_CAP = 2          # per exchange per day (owner 22.12 "שתיים בכל בורסה"): Tel Aviv 2, New York 2
DAILY_ENTRY_CAP_SINCE = "2026-12-23"  # prospective only: do not rewrite historical paper books
DEFAULT_FX = 3.3
RISK_FRACTION = 0.025      # risk per trade = 2.5% of the robot's CURRENT equity: grows with profits, shrinks with losses
MAX_POSITION_FRACTION = 1 / 3   # one breakout may use at most a third of the account, so 3 can run at once
MIN_FILL_FRACTION = 0.5    # skip a leftover position smaller than half of what the rule asks for
DAILY_LOSS_ILS = 400.0         # review 30.12 (proposal): 2% of ILS 20,000, below the weekly ILS 600 so it can fire first (was 1000)
WEEKLY_LOSS_ILS = 600.0        # 3% of ₪20,000, the old engine's weekly limit (engine/risk.py)
MAX_DRAWDOWN_FRACTION = 0.10   # 10% below the highest equity, the old engine's drawdown halt
DAY_TARGET_ILS = 200.0         # owner 20.12 "מגיעים ליעד שלנו ומפסיקים לאותו היום", amount "₪200": once today's booked
                               # profit reaches it, no new entries today (Tel Aviv closes its open trades at the same
                               # point: tase.DAY_TARGET_ILS)
DAY_TARGET_SINCE = "2026-12-21"
# owner 20.12 "כל כמה ימים מוצלחים היעד עולה": the daily target climbs a step after TARGET_STREAK days that reached the
# target since the last change, up to TARGET_CAP_ILS. A losing day (or the daily loss stop) takes it one step down, and
# an account 5%+ below its peak sends it back to the start. Only the stopping point moves: position sizes and every
# loss limit stay exactly as they are (owner rule: no extra risk to reach an income goal).
TARGET_STEP_ILS = 50.0
TARGET_STREAK = 3
TARGET_CAP_ILS = 400.0
TARGET_RESET_DRAWDOWN = 0.05
TARGET_LADDER_SINCE = "2026-12-21"   # owner 21.12 picked "בינוני": 3 days, +₪50, up to ₪400
SLIPPAGE_FLOOR_USD = .01
SLIPPAGE_FRACTION = .001
PENNY_PRICE_USD = 2.0
MAX_QUOTE_AGE_SEC = 60
COST_MODEL_VERSION = "us-paper-measured-or-spread-v2"
FEE_PER_SHARE, FEE_MIN = 0.005, 1.0
EXIT_BEFORE_CLOSE_MIN = 5
MIN_MINUTES_AFTER_OPEN = 0    # owner 22.12: "הקנייה הראשונה לא צריכה להיות בחמש וחצי, הבורסה נפתחת ב-4 וחצי": entries from
                              # the open (paper). Was 60: experiments/win_filters.py (10.12) found confirmed breakouts in the
                              # first 60 min: 24 trades, 38% win, -0.77%/trade; after: 162 trades, 66% win, +0.44%/trade.
                              # The paper book now measures the first hour forward; the owner decides from that.
TARGET_R = 2.0             # reward:risk 2 (owner 14.12: "R2-2.5"). experiments/rr.py, confirmed New York breakouts after
                           # the first hour (158): 1R +0.43%/trade 66% win, 2R +0.56% 51% win, 2.5R +0.50%, 3R +0.28%.
US_TRADING = False         # 27.12 (owner "אנחנו רוצים כמה שפחות הפסדים"): New York breakouts back to tracking only.
                           # Live paper 9-22.12: 5 trades, -₪682; Codex's 2025-26 replay of intraday breakouts on the daily
                           # S&P universe: PF 0.82 at 3 bp a side, 0.61 at 10 bp. Signals and alerts go on as tracking.
                           # Before: New York breakouts traded in the PAPER account: owner 21.12 "תבצע עסקאות, זה גם ככה כסף
                           # וירטואלי". (Tracking only from 13.12: A 2 of 11 in profit, avg -0.76R; B 51 of 133, -0.32R.)
                           # Every limit still applies (entries from the open since 22.12): the daily ₪200 target and its rising
                           # rule (one shared day with Tel Aviv), the daily and weekly loss caps, the 10% drawdown stop.
TASE_RESERVE_UNTIL_MIN = 16 * 60   # Israel time: Tel Aviv holds the whole account only until 16:00 (owner 22.12 "תל אביב
                                   # מחזיקה את כל הכסף עד 16:00"). New York may enter from its 16:30 open (22.12).
MAX_FEE_SHARE_OF_RISK = 0.25   # skip a trade whose round-trip fees would eat over a quarter of its risk (9.12: 1 share
                               # of NU, ₪0.4 of risk and ₪6 of fees -> -16.8R)
# Owner 24.12 "רק מעקב": Yahoo's Tel Aviv bars come ~17 minutes late, so the 10:05-10:15 admission window never saw
# the opening bar (no Tel Aviv entry from 23.12 on). Until a real-time source exists, Tel Aviv records candidates
# only: no cash is reserved and nothing is admitted or booked.
TASE_TRACK_ONLY_SINCE = "2026-12-24"
TASE_TRACK_ONLY_UNTIL = "2026-12-24"   # owner 24.12 15:08 "תל אביב תסחר": tracking only was that one day
# From 25.12 Tel Aviv trades again with a late, honest entry: the robot decides once the delayed feed shows the
# opening bar (10:05-10:40 Israel time) and the paper fill is the open of the first 5-minute bar that starts at or
# after that decision, never the 10:00 opening price it could not have traded at.
TASE_LATE_SINCE = "2026-12-25"
TASE_LATE_UNTIL_MIN = 10 * 60 + 40
TASE_TRACK_ONLY_WHY = "תל אביב במעקב בלבד: הנתונים מגיעים באיחור של כ-17 דקות (החלטה 24.12)"
# Owner 29.12 "כן, למעקב בלבד": from this day Tel Aviv records its signals only (no cash reserved, nothing admitted or
# booked), because the method lost after costs: 118 entries over 59 sessions, -0.16% a trade, -ILS 576 at ILS 3,000
# (experiments/ta_exit_5m.py). It goes back to paper trading only on the owner's word after 40 tracked trades whose
# average is positive after 0.2% costs (measured from the saved 5-minute bars with the same entry and exit rules).
TASE_WATCH_ONLY_SINCE = "2026-12-30"
TASE_WATCH_ONLY_WHY = "תל אביב במעקב בלבד: השיטה הפסידה אחרי עלויות ב-59 ימים (החלטה 29.12)"


def tase_track_only(day: str) -> bool:
    return TASE_TRACK_ONLY_SINCE <= day <= TASE_TRACK_ONLY_UNTIL or day >= TASE_WATCH_ONLY_SINCE
TASE_FRACTION = 1.0        # Tel Aviv may use the whole free cash (New York is tracking-only); each trade a fixed
                           # tase.TRADE_ILS. (Was 0.5 while New York shared the cash. A 1.0 test on 9.12 looked great
                           # only because of thin stocks, which tase.MIN_TURNOVER_ILS now filters out.)


def _path(home):
    return os.path.join(home, "robot.json")


def _fee(shares):
    return max(FEE_MIN, FEE_PER_SHARE * shares)


def _verified_quote(q, now):
    """Validate a timestamp for the bid/ask itself, never the last-trade timestamp."""
    if not isinstance(q, dict):
        return None
    bid, ask, t = q.get("bid"), q.get("ask"), q.get("bid_ask_at")
    if not (isinstance(bid, (int, float)) and not isinstance(bid, bool)
            and isinstance(ask, (int, float)) and not isinstance(ask, bool)
            and isfinite(bid) and isfinite(ask) and 0 < bid < ask):
        return None
    try:
        stamp = datetime.fromisoformat(t.replace("Z", "+00:00")) if isinstance(t, str) else t
        if not isinstance(stamp, datetime) or stamp.utcoffset() is None:
            return None
        age = (now - stamp).total_seconds()
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return (bid, ask, stamp) if 0 <= age <= MAX_QUOTE_AGE_SEC else None


# Measured 22.12 (owner "קודם למדוד"): Alpaca SIP bid/ask, 62 stocks of the day universe, 10 sessions 8-21.12, 4,273
# quotes. Half-spread (one side against the mid), median / 75th percentile in bps, by minutes after the open:
# 1: 10.6/27.8, 5: 6.1/16.7, 15: 3.9/10.0, 30: 3.6/8.9, 60: 2.5/6.4, 90: 2.3/5.5, 120: 2.1/5.0. The floor below is
# about the 75th percentile of its window (the flat $0.02 was under the real spread 71% of the time, the flat 0.10%
# over it 77% of the time).
MEASURED_SLIPPAGE = ((5, .0015), (15, .0010), (60, .0006), (None, .0004))   # (minutes after the open below, fraction)


def _slippage_fraction(minutes_from_open=None):
    if minutes_from_open is None:
        return SLIPPAGE_FRACTION
    for until, frac in MEASURED_SLIPPAGE:
        if until is None or minutes_from_open < until:
            return frac
    return SLIPPAGE_FRACTION


def _adverse_slippage(price, side, quote=None, minutes_from_open=None):
    """Paper fill allowance. The quote may worsen a fill, never improve the modeled floor."""
    if not isinstance(price, (int, float)) or isinstance(price, bool) or not isfinite(price) or price <= 0:
        raise ValueError("invalid paper reference price")
    floor = max(SLIPPAGE_FLOOR_USD, _slippage_fraction(minutes_from_open) * price)
    if quote is None:
        return floor
    bid, ask, _ = quote
    side_distance = (ask - price) if side == "buy" else (price - bid)
    return max(floor, (ask - bid) / 2, side_distance)


def _minutes_from_open(now):
    try:
        sess = cal.session(now.astimezone(cal.ET).date())
    except Exception:
        return None
    return (now - sess[0]).total_seconds() / 60 if sess and now >= sess[0] else None


class Robot:
    def __init__(self, home: str, kill_switch: Optional[str] = None):
        self.home, self.kill_switch = home, kill_switch
        self.s = read_json(_path(home)) or dict(start=None, start_ils=START_ILS, cash_ils=START_ILS, positions={},
                                                orders=[], days={}, trades=[])

    # ------------------------------------------------------------------ helpers
    def save(self, now):
        self.s["updated"] = now.isoformat()
        self.s["orders"] = self.s["orders"][-200:]
        self.s["trades"] = self.s["trades"][-300:]
        write_json(_path(self.home), self.s, indent=None)

    def _day(self, now):
        return now.astimezone(cal.ET).date().isoformat()

    def today(self, now) -> dict:
        return self.s["days"].setdefault(self._day(now), dict(entries=0, pnl_ils=0.0, halted=None))

    @staticmethod
    def valid_fx(rate) -> bool:
        return isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(rate) and rate > 0

    def set_fx_mark(self, rate, at, source):
        """Retain the latest observed valuation rate, rather than a hard-coded USD/ILS value."""
        if not self.valid_fx(rate) or at.tzinfo is None:
            return False
        old = self.s.get("fx_mark") or {}
        try:
            if old.get("observed_at") and datetime.fromisoformat(old["observed_at"]) > at:
                return False
        except (TypeError, ValueError):
            pass
        self.s["fx_mark"] = dict(rate=float(rate), observed_at=at.isoformat(), source=source)
        return True

    def fresh_fx_mark(self, now) -> bool:
        mark = self.s.get("fx_mark") or {}
        if not self.valid_fx(mark.get("rate")) or mark.get("source") not in {"yahoo USD/ILS quote", "bank-of-israel paper valuation"}:
            return False
        try:
            return timedelta(0) <= now - datetime.fromisoformat(mark["observed_at"]) <= timedelta(days=3)
        except (KeyError, TypeError, ValueError):
            return False

    def valuation_fx(self, fallback=DEFAULT_FX) -> float:
        mark = self.s.get("fx_mark") or {}
        if self.valid_fx(mark.get("rate")):
            return mark["rate"]
        # Legacy open paper positions know their entry FX; do not manufacture a newer quote.
        positions = sorted(self.s["positions"].values(), key=lambda p: p.get("opened") or "", reverse=True)
        for p in positions:
            if self.valid_fx(p.get("fx")):
                return p["fx"]
        return fallback if self.valid_fx(fallback) else DEFAULT_FX

    def equity(self, prices: Dict[str, float], fx: Optional[float] = None) -> float:
        fx = fx if self.valid_fx(fx) else self.valuation_fx()
        return self.s["cash_ils"] + sum(p["shares"] * prices.get(sym, p["last"]) * fx for sym, p in self.s["positions"].items())

    def tase_admissions(self, day):
        return (self.s["days"].get(day) or {}).get("tase_admissions")

    def _earnings_soon(self, sym, now) -> bool:
        """Owner 22.12 ("תוסיף את כולם", item 3): no New York entry when the stock reports today (after a morning
        report too) or on the next trading session. Calendar: nasdaq.com's free earnings calendar that the scan already
        saves (context.json, the same rule the paper books use). No calendar, no block."""
        try:
            from .context import earnings_blackout_fn
            return bool(earnings_blackout_fn(self.home)(sym, now.astimezone(cal.ET).date()))
        except Exception:
            return False

    def remaining_entries(self, day, market="us"):
        """Slots left today in one exchange ("us" or "tase"). US entries include closed trades; TASE slots count on
        admission, not at end-of-day booking. The two exchanges do not share slots (owner 22.12 "שתיים בכל בורסה")."""
        if day < DAILY_ENTRY_CAP_SINCE:
            return None
        d = self.s["days"].get(day) or {}
        if market == "tase":
            booked = {t["symbol"] for t in self.s["trades"] if t.get("day") == day and t.get("market") == "תל אביב"}
            return max(0, DAILY_ENTRY_CAP - len(set(d.get("tase_admissions") or {}) | booked))
        us = {t["symbol"] for t in self.s["trades"] if t.get("day") == day and t.get("market") != "תל אביב"}
        us.update(sym for sym, p in self.s["positions"].items() if p.get("day") == day)
        return max(0, DAILY_ENTRY_CAP - max(len(us), int(d.get("entries") or 0)))

    def admit_tase(self, day, rows, now):
        """Freeze the paper opening selection before notifications. This ledger survives reruns."""
        d = self.s["days"].setdefault(day, dict(entries=0, pnl_ils=0.0, halted=None))
        if d.get("tase_admissions") is not None:
            return d["tase_admissions"]
        if tase_track_only(day):                                    # owner 24.12 and from 30.12: tracking only
            d["tase_admissions"], d["tase_admission_refs"], d["tase_admission_at"] = {}, {}, now.isoformat()
            return d["tase_admissions"]
        slots = self.remaining_entries(day, "tase")
        if slots is None:
            raise ValueError("admission ledger is prospective only")
        candidates = {} if self.guard(now, day) else {s: r for s, r in rows.items() if r.get("size_ils", 0) > 0}
        # Tie-break uses information available at detection, never the day's eventual return.
        selected = sorted(candidates, key=lambda s: (-abs(candidates[s].get("gap_diff", 0)), s))[:slots]
        d["tase_admissions"] = {s: int(candidates[s]["size_ils"]) for s in selected}
        d["tase_admission_refs"] = {s: {k: candidates[s].get(k) for k in ("open", "opened", "side")} for s in selected}
        if day >= TASE_LATE_SINCE:                         # the paper fill is the first bar from the decision on
            for s in selected:
                d["tase_admission_refs"][s]["entry_after"] = now.isoformat()
        d["tase_admission_at"] = now.isoformat()
        return d["tase_admissions"]

    def free_cash(self, now=None) -> float:
        """Cash not already used: minus what today's Tel Aviv trades are holding, until 16:00 Israel time (owner
        22.12) or on a later day. The evening run that books Tel Aviv starts only at 17:40, and New York may enter
        from 17:30, so without this New York found no cash. In winter New York's first entry (17:30) comes after
        Tel Aviv's 17:25 close, so the money is never used twice; when the US clocks move first (March) it is 16:30."""
        r = self.s.get("tase_reserved") or {}
        held = r.get("ils", 0.0)
        if held and now is not None:
            from zoneinfo import ZoneInfo
            il = now.astimezone(ZoneInfo("Asia/Jerusalem"))
            if (r.get("day") or "") < il.date().isoformat() or il.hour * 60 + il.minute >= TASE_RESERVE_UNTIL_MIN:
                held = 0.0
                if r.get("day") == il.date().isoformat():
                    # Release the unused reserve at 16:00 but not capital already committed to TASE.
                    held = sum((self.tase_admissions(r["day"]) or {}).values())
        return self.s["cash_ils"] - held

    # ------------------------------------------------------------------ Tel Aviv (same account)
    def reserve_tase(self, day: str, fraction: float = TASE_FRACTION, now=None) -> float:
        """Morning: set aside part of the free cash for today's Tel Aviv open-to-close trades (₪0 while a guard
        blocks new entries: the whole day then trades nothing, so later runs cannot size anything either)."""
        r = self.s.get("tase_reserved") or {}
        if r.get("day") == day:
            return r["ils"]
        if tase_track_only(day):
            why = TASE_WATCH_ONLY_WHY if day >= TASE_WATCH_ONLY_SINCE else TASE_TRACK_ONLY_WHY
            self.s["tase_reserved"] = dict(day=day, ils=0.0, blocked=why)
            return 0.0
        why = self.guard(now or datetime.now(cal.ET), day)
        if why:
            self.s["tase_reserved"] = dict(day=day, ils=0.0, blocked=why)
            return 0.0
        amt = round(max(0.0, min(self.free_cash(), self.equity({}) * fraction)), 2)
        self.s["tase_reserved"] = dict(day=day, ils=amt)
        return amt

    def book_tase(self, day: str, trades: List[dict], now) -> float:
        """Evening: release the reserve and book the Tel Aviv results into the one account."""
        self.s["tase_reserved"] = None
        tot = 0.0
        d = self.s["days"].setdefault(day, dict(entries=0, pnl_ils=0.0, halted=None))
        booked = set(d.get("tase_booked_symbols") or ())
        booked.update(t["symbol"] for t in self.s["trades"] if t.get("day") == day and t.get("market") == "תל אביב")
        admitted = self.tase_admissions(day)
        for t in trades:
            if not t.get("size_ils") or t["symbol"] in booked:
                continue
            if day >= DAILY_ENTRY_CAP_SINCE and (not admitted or admitted.get(t["symbol"]) != t["size_ils"]):
                continue  # no late retrospective allocation or duplicate settlement
            late = bool(t.get("entry_after"))
            if late and (t.get("exit") == "no_fill" or not t.get("entry") or not t.get("entry_at")):
                continue  # Dot #50: no modeled fill = no cash, no order, no trade
            px_in = t["entry"] if late else t["open"]
            self.s["cash_ils"] += t["pnl_ils"]
            booked.add(t["symbol"])
            tot += t["pnl_ils"]
            sh = round(t["size_ils"] / px_in) if px_in else 0
            why, px = _tase_exit(t)
            if why and why != "close":               # Codex 19.12: the note showed the close also when the exit was earlier
                from .tase import EXIT_HE
                out = f"יציאה ₪{px} ({EXIT_HE.get(why, why)})"
            else:
                out = f"סגירה ₪{t['close']}"
            self.s["orders"].append(dict(time=(t.get("entry_at") if late else None) or now.isoformat(), side=t["side"],
                                         symbol=t["symbol"], shares=sh, price=px_in,
                                         note=f"תל אביב · {'כניסה מאוחרת' if late else 'פתיחה'} ₪{px_in} → {out} · {'+' if t['pnl_ils'] >= 0 else '-'}₪{abs(t['pnl_ils']):,.0f}",
                                         market="תל אביב"))
            self.s["trades"].append(dict(symbol=t["symbol"], name=t.get("name"), day=day,
                                         opened=(t.get("entry_at") if late else t.get("opened_at")) or now.isoformat(),
                                         closed=t.get("exited_at") or now.isoformat(),
                                         shares=sh, entry=px_in, exit=px, outcome=TASE_OUTCOME.get(why, "time"),
                                         exit_reason=why or "close", pnl_ils=t["pnl_ils"],
                                         detection_time=t.get("detection_time"), execution_basis=t.get("execution_basis"),
                                         R=None, market="תל אביב", size_ils=t["size_ils"]))
        d["tase_booked_symbols"] = sorted(booked)
        d["pnl_ils"] = round(d["pnl_ils"] + tot, 2)
        return round(tot, 2)

    # ------------------------------------------------------------------ money guards
    def _week(self, day: str) -> tuple:
        return datetime.fromisoformat(day).date().isocalendar()[:2]

    def week_pnl(self, day: str) -> float:
        wk = self._week(day)
        return round(sum(v.get("pnl_ils", 0.0) for k, v in self.s["days"].items() if self._week(k) == wk), 2)

    def guard(self, now, day: Optional[str] = None) -> Optional[str]:
        """Why new entries are blocked right now (None = allowed). `day`: the trading day's key (Tel Aviv passes
        its Israel date; default = today's New York date)."""
        day = day or self._day(now)
        if self.kill_switch and os.path.exists(self.kill_switch):
            return "מתג חירום פעיל"
        g = self.s.get("guard") or {}
        if g.get("locked"):
            return g["locked"]
        d = self.s["days"].get(day) or {}
        if d.get("halted"):
            return d["halted"]
        if self.week_pnl(day) <= -WEEKLY_LOSS_ILS:
            return f"נעצר עד השבוע הבא: הפסד שבועי של ₪{abs(self.week_pnl(day)):,.0f}"
        if self._target_hit(day, d):
            return f"הגענו ליעד היומי (₪{d.get('pnl_ils', 0):,.0f}): אין עסקאות חדשות היום"
        return None

    def day_target(self, day: str) -> Optional[float]:
        """Today's profit target in ₪ (None before the target starts). Built only from the days before `day`, so it
        is fixed for the whole day and the same for New York and Tel Aviv."""
        if day < DAY_TARGET_SINCE or not DAY_TARGET_ILS:
            return None
        level, streak = DAY_TARGET_ILS, 0
        for k in sorted(self.s["days"]):
            if k >= day:
                break
            if k < max(DAY_TARGET_SINCE, TARGET_LADDER_SINCE):
                continue
            v = self.s["days"][k]
            pnl = v.get("pnl_ils") or 0.0
            if pnl >= v.get("target_ils", level):
                streak += 1
                if streak >= TARGET_STREAK:
                    level, streak = min(TARGET_CAP_ILS, level + TARGET_STEP_ILS), 0
            elif pnl < 0 or v.get("halted"):
                level, streak = max(DAY_TARGET_ILS, level - TARGET_STEP_ILS), 0
        g = self.s.get("guard") or {}
        peak = g.get("peak_ils")
        if day >= TARGET_LADDER_SINCE and peak and self.equity({}) <= peak * (1 - TARGET_RESET_DRAWDOWN):
            level = DAY_TARGET_ILS
        return level

    def _target_hit(self, day: str, d: dict) -> bool:
        tgt = self.day_target(day)
        if tgt is None:
            return False
        return (d.get("pnl_ils") or 0.0) >= tgt

    def check_guards(self, day: str, now) -> List[str]:
        """After results are booked: trip the guards that the new results crossed. Returns the NEW trips (each once),
        for one phone alert each. Equity here is cash-based plus open positions at their last price."""
        g = self.s.setdefault("guard", {})
        out = []
        eq = self.equity({})
        g["peak_ils"] = round(max(g.get("peak_ils") or self.s.get("start_ils") or START_ILS, eq), 2)
        if not g.get("locked") and eq <= g["peak_ils"] * (1 - MAX_DRAWDOWN_FRACTION):
            g["locked"] = (f"נעצר עד אישור שלך: החשבון ירד ₪{g['peak_ils'] - eq:,.0f} "
                           f"({(1 - eq / g['peak_ils']):.0%}) מהשיא")
            g["locked_at"] = now.isoformat()
            out.append(g["locked"])
        d = self.s["days"].setdefault(day, dict(entries=0, pnl_ils=0.0, halted=None))
        if d["pnl_ils"] <= -DAILY_LOSS_ILS and not d.get("halted"):
            d["halted"] = f"נעצר להיום: הפסד יומי של ₪{abs(d['pnl_ils']):,.0f}"
            out.append(d["halted"])
        if self.day_target(day) is not None:
            d.setdefault("target_ils", self.day_target(day))    # the target the day was judged against
        if self._target_hit(day, d) and not d.get("target_hit"):
            d["target_hit"] = f"הגענו ליעד היומי (₪{d['target_ils']:,.0f}): ₪{d['pnl_ils']:,.0f}. אין עסקאות חדשות היום"
            out.append(d["target_hit"])
        wk = "%d-W%02d" % self._week(day)
        if self.week_pnl(day) <= -WEEKLY_LOSS_ILS and g.get("week_tripped") != wk:
            g["week_tripped"] = wk
            out.append(f"נעצר עד השבוע הבא: הפסד שבועי של ₪{abs(self.week_pnl(day)):,.0f}")
        return out

    def resume(self, now) -> None:
        """The owner's resume (control kill-off): lift the drawdown lock; the peak restarts at today's equity."""
        g = self.s.setdefault("guard", {})
        if g.get("locked"):
            g["resumed_at"] = now.isoformat()
        g["locked"] = None
        g["peak_ils"] = round(self.equity({}), 2)

    def status(self, now) -> str:
        d = self.today(now)
        if self.kill_switch and os.path.exists(self.kill_switch):
            return "עצור (מתג חירום)"
        if d.get("halted"):
            return d["halted"]
        why = self.guard(now)
        if why:
            return why
        return "בפוזיציה" if self.s["positions"] else "ממתין לפריצה A"

    # ------------------------------------------------------------------ entries
    def enter(self, ev: dict, fx: float, now, quote=None) -> dict:
        """Try to buy an A breakout. Returns {ok, reason|order}."""
        self.s["start"] = self.s["start"] or self._day(now)
        d = self.today(now)
        if not self.valid_fx(fx):
            return dict(ok=False, reason="שער דולר חסר או לא תקין")
        # Every accepted entry must use a valid FX; cloud marks carry explicit source/time.
        if not self.s.get("fx_mark") or self.valuation_fx() != fx:
            self.set_fx_mark(fx, now, "paper entry valuation")
        sym = ev["symbol"]
        if self.kill_switch and os.path.exists(self.kill_switch):
            return dict(ok=False, reason="מתג חירום פעיל")
        if not US_TRADING:
            return dict(ok=False, reason="ניו יורק במעקב בלבד, בלי כסף, עד שהפריצות יראו רווח במעקב")
        if d.get("halted"):
            return dict(ok=False, reason=d["halted"])
        why = self.guard(now)
        if why:
            return dict(ok=False, reason=why)
        sess = cal.session(now.astimezone(cal.ET).date())
        if sess and now < sess[0] + timedelta(minutes=MIN_MINUTES_AFTER_OPEN):
            return dict(ok=False, reason="בשעה הראשונה של המסחר הרובוט לא נכנס (בבדיקה הפסיד שם)")
        if sym in self.s["positions"]:
            return dict(ok=False, reason="כבר בפוזיציה במניה הזו")
        if self.remaining_entries(self._day(now), "us") == 0:
            return dict(ok=False, reason="הגענו למכסה היומית בניו יורק: שתי עסקאות")
        if self._earnings_soon(sym, now):
            return dict(ok=False, reason="דוח רבעוני היום או ביום המסחר הבא: לא נכנסים")
        if self._day(now) >= DAILY_ENTRY_CAP_SINCE and sym in (self.tase_admissions(self._day(now)) or {}):
            return dict(ok=False, reason="אותה מניה כבר הוקצתה היום בתל אביב")
        if any(t["symbol"] == sym and t["day"] == self._day(now) for t in self.s["trades"]):
            return dict(ok=False, reason="כבר נסחרה היום")
        from . import manager
        mult = manager.multiplier(self.home, "robot")      # the manager sizes the robot by its live record
        if mult <= 0:
            return dict(ok=False, reason="המנהל השהה את הרובוט (הפסד מובהק בזמן אמת)")
        ref = ev["price"]
        if not isinstance(ref, (int, float)) or isinstance(ref, bool) or not isfinite(ref) or ref <= 0:
            return dict(ok=False, reason="מחיר ייחוס לא תקין")
        bidask = _verified_quote(quote, now)
        if ref < PENNY_PRICE_USD and bidask is None:
            return dict(ok=False, reason="מתחת ל־$2: חסר ציטוט Bid/Ask טרי ומתוזמן")
        slip = _adverse_slippage(ref, "buy", bidask, _minutes_from_open(now))
        px = round(ref + slip, 4)
        # [DOT] Revalidate the actual adverse paper fill against the original stop
        # and target before sizing or touching cash/entry admissions.
        stop = ev.get("stop")
        if not isinstance(stop, (int, float)) or isinstance(stop, bool) or not isfinite(stop) or not 0 < stop < ref:
            return dict(ok=False, reason="סטופ לא תקין ביחס למחיר הייחוס")
        target = round(ref + TARGET_R * (ref - stop), 4)
        if not isfinite(px) or not isfinite(target) or not stop < px < target:
            return dict(ok=False, reason="מחיר המילוי לאחר החלקה הגיע ליעד או חרג מרמות העסקה")
        eq = self.equity({}, fx)                            # compounding: size follows the account, not a fixed sum
        risk = eq * RISK_FRACTION * mult
        want = int(radar.size(px, ev["stop"], fx, risk_ils=risk, max_pos_ils=eq * MAX_POSITION_FRACTION)["shares"])
        fit = int((self.free_cash(now) / fx - FEE_MIN) // px)
        n = min(want, fit)
        if n < 1 or n < want * MIN_FILL_FRACTION:
            return dict(ok=False, reason="אין מספיק מזומן פנוי (3 עסקאות פתוחות כבר)" if n < want * MIN_FILL_FRACTION and n >= 1
                        else "אין מזומן פנוי (פוזיציות אחרות פתוחות)")
        if 2 * _fee(n) > MAX_FEE_SHARE_OF_RISK * n * (px - ev["stop"]):
            return dict(ok=False, reason="עסקה קטנה מדי: העמלות היו אוכלות את רוב הסיכון")
        cost = n * px + _fee(n)
        self.s["cash_ils"] -= cost * fx
        self.s["positions"][sym] = dict(shares=n, entry=round(px, 4), stop=ev["stop"], target=target, last=px,
                                        opened=now.isoformat(), day=self._day(now), fx=fx, cost_model=COST_MODEL_VERSION,
                                        risk_ils=round(n * (px - ev["stop"]) * fx, 2))
        d["entries"] += 1
        o = dict(time=now.isoformat(), side="קנייה", symbol=sym, shares=n, price=round(px, 4),
                 simulated=True, cost_model=COST_MODEL_VERSION, slippage_usd_per_share=round(slip, 6),
                 bid_ask_at=bidask[2].isoformat() if bidask else None,
                 note=f"פריצה A · סטופ {ev['stop']:.2f} · יעד {target:.2f}" + (f" · מזומן ל-{n}/{want}" if n < want else ""))
        self.s["orders"].append(o)
        return dict(ok=True, order=o, partial=n < want, target=target)

    # ------------------------------------------------------------------ exits
    def manage(self, prices: Dict[str, float], now, quotes=None) -> List[dict]:
        """Sell at stop / target / near the close (or a stale position from an earlier day). Returns closed trades."""
        closed = []
        et = now.astimezone(cal.ET)
        sess = cal.session(et.date())
        near_close = bool(sess) and et >= sess[1] - timedelta(minutes=EXIT_BEFORE_CLOSE_MIN)
        for sym, p in list(self.s["positions"].items()):
            q = prices.get(sym)
            if q is not None:
                p["last"] = q
            why = None
            if p["day"] != self._day(now):
                why = "time"                                   # the job missed the close: sell at the last price
            elif q is not None and q <= p["stop"]:
                why = "stop"
            elif q is not None and q >= p["target"]:
                why = "target"
            elif near_close:
                why = "time"
            if why:
                closed.append(self._sell(sym, p, p["last"], why, now, (quotes or {}).get(sym)))
        return closed

    def _sell(self, sym, p, price, why, now, quote=None) -> dict:
        bidask = _verified_quote(quote, now)
        # A missing quote must never prevent an existing simulated position from exiting.
        slip = _adverse_slippage(price, "sell", bidask, _minutes_from_open(now))
        px = round(max(0., price - slip), 4)
        fx = p["fx"] if self.valid_fx(p.get("fx")) else self.valuation_fx()   # was a fixed 3.6 (review 30.12)
        proceeds = p["shares"] * px - _fee(p["shares"])
        self.s["cash_ils"] += proceeds * fx
        pnl_usd = proceeds - (p["shares"] * p["entry"] + _fee(p["shares"]))
        pnl_ils = round(pnl_usd * fx, 2)
        R = round(pnl_ils / p["risk_ils"], 2) if p.get("risk_ils") else None
        d = self.s["days"].setdefault(p["day"], dict(entries=0, pnl_ils=0.0, halted=None))
        d["pnl_ils"] = round(d["pnl_ils"] + pnl_ils, 2)
        if d["pnl_ils"] <= -DAILY_LOSS_ILS and not d.get("halted"):
            d["halted"] = f"נעצר להיום: הפסד יומי של ₪{abs(d['pnl_ils']):,.0f}"
        del self.s["positions"][sym]
        label = {"stop": "סטופ", "target": "יעד", "time": "סוף היום"}[why]
        o = dict(time=now.isoformat(), side="מכירה", symbol=sym, shares=p["shares"], price=round(px, 4),
                 simulated=True, cost_model=COST_MODEL_VERSION, slippage_usd_per_share=round(slip, 6),
                 bid_ask_at=bidask[2].isoformat() if bidask else None,
                 note=f"{label} · {'+' if pnl_ils >= 0 else '-'}₪{abs(pnl_ils):,.0f}")
        self.s["orders"].append(o)
        t = dict(symbol=sym, day=p["day"], opened=p["opened"], closed=now.isoformat(), shares=p["shares"], entry=p["entry"],
                 exit=round(px, 4), outcome=why, pnl_ils=pnl_ils, R=R, simulated=True,
                 entry_cost_model=p.get("cost_model", "legacy"), exit_cost_model=COST_MODEL_VERSION)
        self.s["trades"].append(t)
        return t

    # ------------------------------------------------------------------ report
    def summary(self, prices: Dict[str, float], fx: float, now) -> dict:
        eq = self.equity(prices, fx)
        tr = self.s["trades"]
        legacy = any(r.get("market") == "תל אביב" and not r.get("exit_reason") for r in tr)
        days = (read_json(os.path.join(self.home, "tase.json")) or {}).get("days", {}) if legacy else {}
        view = reconciled(tr, days, _tase_exit, TASE_OUTCOME)
        wins = [t for t in tr if t["pnl_ils"] > 0]
        tv = tax_view(tr, self.s["positions"], prices, fx, now)
        return dict(equity_ils=round(eq, 2), ret_pct=round(100 * (eq / self.s["start_ils"] - 1), 2), **tv,
                    pnl_ils=round(eq - self.s["start_ils"], 2), trades=len(tr), by_day=by_day(tr),
                    payoff_window=payoff(tr), reconciled_trades=[r for r in view if r.get("audit")],
                    win_rate_pct=round(100 * len(wins) / len(tr), 1) if tr else None,
                    today_pnl_ils=self.today(now)["pnl_ils"], status=self.status(now))


CAPITAL_GAINS_TAX = 0.25   # Israeli tax on real capital gains (owner 22.12 "תוסיף את כולם": show what stays after tax)


def tax_view(trades: List[dict], positions: Dict[str, dict], prices: Dict[str, float], fx: float, now) -> dict:
    """Trading result split from the shekel (owner 22.12), and what is left after the 25% tax.
    Closed trades are booked at their entry rate, so their P&L is trading only; an open New York position adds its
    price move at the entry rate (trading) and the change of the dollar since entry (currency). Tax: 25% of this
    calendar year's net realized gain (losses offset gains inside the year), as if nothing else offsets it."""
    year = str(now.year)
    realized = sum(t.get("pnl_ils") or 0.0 for t in trades)
    realized_year = sum(t.get("pnl_ils") or 0.0 for t in trades if str(t.get("day", "")).startswith(year))
    open_trading = open_fx = 0.0
    for sym, p in positions.items():
        px, efx = prices.get(sym, p["last"]), p.get("fx") or fx
        open_trading += p["shares"] * (px - p["entry"]) * efx
        open_fx += p["shares"] * px * (fx - efx)
    tax = CAPITAL_GAINS_TAX * max(0.0, realized_year)
    return dict(trading_pnl_ils=round(realized + open_trading, 2), fx_pnl_ils=round(open_fx, 2),
                tax_year_ils=round(tax, 2), after_tax_pnl_ils=round(realized + open_trading + open_fx - tax, 2))


TASE_OUTCOME = {"ny_price": "target", "stop": "stop", "day_stop": "stop", "day_target": "target"}   # other exits (close, vwap, desk) read as "time"


def _tase_exit(t: dict) -> tuple:
    """The Tel Aviv trade's real exit: its reason and the price it implies. tase.evaluate keeps the reason in t["exit"]
    and the net return in ret_pct (after the round-trip COST); the day's close is only the exit when the reason is close."""
    why = t.get("exit") if isinstance(t.get("exit"), str) else None
    if not why or why == "close" or t.get("ret_pct") is None or not t.get("open"):
        return why, t["close"]
    from .tase import COST
    sign = 1 if t.get("side") == "קנייה" else -1
    base = t["entry"] if t.get("entry_after") and t.get("entry") else t["open"]   # late entry: from the fill
    return why, round(base * (1 + sign * (t["ret_pct"] + COST) / 100), 2)


def by_day(trades: List[dict]) -> List[dict]:
    """One results table for the account: per day, New York and Tel Aviv ₪, trades and wins (newest first)."""
    days: Dict[str, dict] = {}
    for t in trades:
        d = days.setdefault(t["day"], dict(day=t["day"], us_ils=0.0, tase_ils=0.0, trades=0, wins=0))
        d["tase_ils" if t.get("market") == "תל אביב" else "us_ils"] += t["pnl_ils"]
        d["trades"] += 1
        d["wins"] += t["pnl_ils"] > 0
    out = []
    for d in sorted(days.values(), key=lambda x: x["day"], reverse=True):
        d["us_ils"], d["tase_ils"] = round(d["us_ils"], 2), round(d["tase_ils"], 2)
        d["total_ils"] = round(d["us_ils"] + d["tase_ils"], 2)
        out.append(d)
    return out


def exit_alert(t: dict) -> tuple:
    head = {"target": "🎯 הרובוט מכר ביעד", "stop": "🛑 הרובוט מכר בסטופ", "time": "⏰ הרובוט מכר בסוף היום"}[t["outcome"]]
    money = f"{'+' if t['pnl_ils'] >= 0 else '-'}₪{abs(t['pnl_ils']):,.0f}"
    return f"{head}: {t['symbol']} {money}", f"{t['shares']} מניות · קנייה ${t['entry']:.2f} → מכירה ${t['exit']:.2f}"
