"""Aggregate capital guard for ALL core paper books together (Issue #47, owner Shamir).

Why this exists: until now every paper book guarded only itself. The robot has a daily/weekly
loss stop and a 10% drawdown lock (tradinglab/robot.py), the engine has its own RiskManager
(tradinglab/engine/risk.py), and the other books (mix_paper, combined, crypto_paper, opening,
smallcap) have per-trade stops but NO shared budget: five books of ₪20,000 each could all lose
at once and nothing anywhere added the losses up. This module is that one shared guard.

PAPER ONLY. No broker, no keys, no real money. It never places or cancels an order; books ask
it before a NEW ENTRY and it answers allow/deny with a reason. Exits are never blocked.

Rules (frozen by the owner, Issue #47; effective for entries from EFFECTIVE_FROM onward only —
no book's history is rewritten):
  * one shared risk budget across every registered core book;
  * risk per trade <= 1% of the aggregate risk base (the top of the owner's 0.5-1% band);
  * new entries stop at -2% on the day, -3% on the ISO week, -5% on the calendar month
    (aggregate equity vs the equity at the start of the period, deposits excluded by the caller);
  * drawdown ladder from the aggregate peak: -3% halves the per-trade risk cap,
    -5% sends aggressive sleeves to tracking-only (no new entries), -10% locks ALL new
    entries until the owner resumes (resume());
  * caps: one position <= 25% of its own book's equity; the aggressive sleeves combined
    (crypto + leveraged overnight ETF) <= 20% of the aggregate risk base;
  * no averaging down: adding to a position that is under water is denied;
  * stale or missing data = no trade (the caller must pass data_fresh=True explicitly);
  * profit protection: when a month closes at +5% or more, half of that month's profit is
    swept into protected cash and stops counting toward the risk base.

The aggressive chase book (index_books.Book 'aggressive') does NOT register here. It runs its
own AggregateGuard instance with AggressiveConfig (only its own -40% lock), so its losses can
never consume the core budget and the core's -10% lock can never stop it — the owner's
two-tracks decision of 2027-01-01.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

EFFECTIVE_FROM = "2027-01-01"   # owner decision 2027-01-01; entries before this date are untouched


def iso_week(day: str) -> str:
    """'2027-01-04' -> '2027-W01' (ISO calendar, the same week definition the robot uses)."""
    from datetime import date
    y, m, d = (int(x) for x in day.split("-"))
    iso = date(y, m, d).isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


@dataclass
class GuardConfig:
    risk_per_trade_max: float = 0.01        # top of the owner's 0.5-1% band
    daily_stop: float = 0.02
    weekly_stop: float = 0.03
    monthly_stop: float = 0.05
    ladder_half_risk: float = 0.03          # drawdown from peak that halves the risk cap
    ladder_aggressive_off: float = 0.05     # drawdown from peak: aggressive sleeves tracking-only
    ladder_lock: float = 0.10               # drawdown from peak: full lock until owner resume
    max_position_fraction_of_book: float = 0.25
    aggressive_sleeve_cap: float = 0.20     # of the aggregate risk base
    profit_sweep_month: float = 0.05        # a month at/above this return triggers the sweep
    profit_sweep_share: float = 0.50        # share of that month's profit moved to protected cash


@dataclass
class AggressiveConfig(GuardConfig):
    """The chase book's own guard: no core period stops, no ladder — only its own -40% lock."""
    daily_stop: float = 1.0
    weekly_stop: float = 1.0
    monthly_stop: float = 1.0
    ladder_half_risk: float = 1.0
    ladder_aggressive_off: float = 1.0
    ladder_lock: float = 0.40
    profit_sweep_month: float = 9.9         # no profit sweep in the chase book


REASONS_HE = {
    "kill_switch": "מתג חירום פעיל",
    "locked": "נעול: ירידה של {pct} מהשיא המצרפי — אין כניסות עד אישור שמיר",
    "stale_data": "נתון חסר או ישן — אין עסקה",
    "daily_stop": "עצירת כניסות: הפסד יומי מצרפי מעל 2%",
    "weekly_stop": "עצירת כניסות: הפסד שבועי מצרפי מעל 3%",
    "monthly_stop": "עצירת כניסות: הפסד חודשי מצרפי מעל 5%",
    "aggressive_off": "שרוול אגרסיבי במעקב בלבד: ירידה מעל 5% מהשיא המצרפי",
    "risk_cap": "סיכון לעסקה מעל התקרה המצרפית",
    "position_cap": "פוזיציה מעל 25% מהון הספר",
    "sleeve_cap": "שרוולים אגרסיביים מעל 20% מהתקציב המצרפי",
    "averaging_down": "מיצוע למטה אסור",
    "before_effective": "ההגנה המצרפית חלה רק מ-2027-01-01",
}


@dataclass
class AggregateGuard:
    cfg: GuardConfig = field(default_factory=GuardConfig)
    kill_switch: Optional[str] = None
    books: Dict[str, float] = field(default_factory=dict)        # book -> latest equity ₪ (deposits excluded)
    peak_ils: float = 0.0
    protected_cash_ils: float = 0.0
    locked: bool = False
    day: str = ""
    day_start_ils: float = 0.0
    week: str = ""
    week_start_ils: float = 0.0
    month: str = ""
    month_start_ils: float = 0.0
    last_closed_month: str = ""

    # ---------- bookkeeping ----------
    def aggregate_equity(self) -> float:
        return sum(self.books.values())

    def risk_base(self) -> float:
        """Equity that may be put at risk: aggregate equity minus swept, protected profit."""
        return max(0.0, self.aggregate_equity() - self.protected_cash_ils)

    def drawdown(self) -> float:
        if self.peak_ils <= 0:
            return 0.0
        # rounded: 1 - 36000/40000 is 0.09999999999999998 in floats, and -10% must mean -10%
        return round(max(0.0, 1.0 - self.aggregate_equity() / self.peak_ils), 10)

    def _period_pnl(self, start: float) -> float:
        if start <= 0:
            return 0.0
        return round(self.aggregate_equity() / start - 1.0, 10)

    def record_equity(self, book: str, equity_ils: float, day: str, week: str = "", month: str = "") -> None:
        """One book reports its current equity. Prefer record_snapshot when several books
        report together: period starts latch on the FIRST report of a period, so a partial
        snapshot would latch a half-updated aggregate."""
        self.record_snapshot({book: equity_ils}, day, week=week, month=month)

    def record_snapshot(self, equities: Dict[str, float], day: str, week: str = "", month: str = "") -> None:
        """All core books report together (same day may be reported many times; the period
        start is latched the first time a period is seen, so intra-period deposits must be
        excluded by the caller, exactly like the books' own per-unit NAV)."""
        for b, e in equities.items():
            self.books[b] = float(e)
        agg = self.aggregate_equity()
        if agg > self.peak_ils:
            self.peak_ils = agg
        if day != self.day:
            self.day, self.day_start_ils = day, agg
        if week and week != self.week:
            self.week, self.week_start_ils = week, agg
        mo = month or day[:7]
        if mo != self.month:
            if self.month and self.month != self.last_closed_month:
                self._sweep_month_profit()
            self.month, self.month_start_ils = mo, agg
        if self.drawdown() >= self.cfg.ladder_lock and agg > 0:
            self.locked = True

    def _sweep_month_profit(self) -> None:
        """Month changed: if the month that just ended returned >= +5%, protect half its profit."""
        self.last_closed_month = self.month
        if self.month_start_ils <= 0:
            return
        ret = self.aggregate_equity() / self.month_start_ils - 1.0
        if ret >= self.cfg.profit_sweep_month:
            profit = self.aggregate_equity() - self.month_start_ils
            self.protected_cash_ils += self.cfg.profit_sweep_share * profit

    def risk_scale(self) -> float:
        """1.0 normally, 0.5 once the aggregate is 3% below its peak."""
        return 0.5 if self.drawdown() >= self.cfg.ladder_half_risk else 1.0

    def max_risk_ils(self) -> float:
        return self.cfg.risk_per_trade_max * self.risk_scale() * self.risk_base()

    def resume(self) -> None:
        """Owner resume after a lock: the lock lifts and the peak restarts at today's equity,
        exactly like the robot's own resume (robot.py)."""
        self.locked = False
        self.peak_ils = self.aggregate_equity()

    # ---------- decisions ----------
    def entries_allowed(self, *, day: str, aggressive: bool = False,
                        data_fresh: bool = False) -> Tuple[bool, Optional[str]]:
        """State-level gate shared by every kind of book (trade-sized books via check_entry,
        allocation books like index_books directly): kill switch, lock, stale data, the
        day/week/month entry stops and the aggressive-sleeve ladder tier."""
        if day < EFFECTIVE_FROM:
            return False, "before_effective"
        if self.kill_switch and os.path.exists(self.kill_switch):
            return False, "kill_switch"
        if not data_fresh:
            return False, "stale_data"
        if self.locked:
            return False, "locked"
        if self._period_pnl(self.day_start_ils) <= -self.cfg.daily_stop:
            return False, "daily_stop"
        if self.week and self._period_pnl(self.week_start_ils) <= -self.cfg.weekly_stop:
            return False, "weekly_stop"
        if self._period_pnl(self.month_start_ils) <= -self.cfg.monthly_stop:
            return False, "monthly_stop"
        if aggressive and self.drawdown() >= self.cfg.ladder_aggressive_off:
            return False, "aggressive_off"
        return True, None

    def check_entry(self, *, day: str, risk_ils: float, book_equity_ils: float,
                    position_ils_after: float, aggressive: bool = False,
                    aggressive_exposure_after_ils: float = 0.0,
                    averaging_down: bool = False,
                    data_fresh: bool = False) -> Tuple[bool, Optional[str]]:
        """Gate for NEW ENTRIES only, for trade-sized books (a stop defines risk_ils).
        Returns (allowed, reason_key). Exits never call this."""
        ok, reason = self.entries_allowed(day=day, aggressive=aggressive, data_fresh=data_fresh)
        if not ok:
            return ok, reason
        if averaging_down:
            return False, "averaging_down"
        if risk_ils > self.max_risk_ils():
            return False, "risk_cap"
        if book_equity_ils > 0 and position_ils_after > self.cfg.max_position_fraction_of_book * book_equity_ils:
            return False, "position_cap"
        if aggressive and aggressive_exposure_after_ils > self.cfg.aggressive_sleeve_cap * self.risk_base():
            return False, "sleeve_cap"
        return True, None

    def check_exit(self, **_kw) -> Tuple[bool, Optional[str]]:
        """Exits are NEVER blocked by this guard — a stop that cannot fire is not a stop."""
        return True, None

    # ---------- persistence ----------
    def to_dict(self) -> dict:
        return dict(books=self.books, peak_ils=self.peak_ils, protected_cash_ils=self.protected_cash_ils,
                    locked=self.locked, day=self.day, day_start_ils=self.day_start_ils,
                    week=self.week, week_start_ils=self.week_start_ils,
                    month=self.month, month_start_ils=self.month_start_ils,
                    last_closed_month=self.last_closed_month)

    @classmethod
    def from_dict(cls, d: dict, cfg: Optional[GuardConfig] = None, kill_switch: Optional[str] = None) -> "AggregateGuard":
        g = cls(cfg=cfg or GuardConfig(), kill_switch=kill_switch)
        for k, v in (d or {}).items():
            if hasattr(g, k) and k not in ("cfg", "kill_switch"):
                setattr(g, k, v)
        return g
