"""Risk configuration and the RiskManager: every new entry must pass every check.
Rejections are recorded with a reason (Hebrew text for the UI)."""
from __future__ import annotations

import os
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Callable, Dict, Optional, Tuple

from ..core import calendar as cal
from ..data.universe import sector

REASONS_HE = {
    "kill_switch": "מתג חירום פעיל",
    "halted": "המסחר נעצר: חריגה מתקרת ירידה מהשיא",
    "daily_loss": "הגעה לתקרת הפסד יומי",
    "weekly_loss": "הגעה לתקרת הפסד שבועי",
    "cooldown": "צינון אחרי רצף הפסדים",
    "max_positions": "מקסימום פוזיציות פתוחות",
    "max_trades": "מקסימום עסקאות ליום",
    "sector": "יותר מדי פוזיציות באותו סקטור",
    "min_price": "מחיר מניה נמוך מהמינימום",
    "liquidity": "מחזור מסחר נמוך מדי",
    "pdt": "כלל Pattern Day Trader (מעל 3 עסקאות יומיות ב-5 ימים)",
    "earnings": "חלון דוחות כספיים",
    "data_check": "קפיצת מחיר חריגה — חשד לשגיאת נתונים/פיצול",
    "news_risk": "סיכון גבוה בחדשות/דיווחים",
    "no_cash": "אין מספיק מזומן מסולק",
    "size_zero": "גודל פוזיציה מחושב 0",
    "bad_stop": "הסטופ מעל מחיר הכניסה (גאפ)",
    "after_cutoff": "אחרי שעת הכניסה האחרונה",
    "already_open": "כבר קיימת פוזיציה במניה",
    "heat": "הסיכון הכולל בתיק כבר בתקרה (סכום ההפסדים האפשריים עד הסטופים)",
    "shock": "בלם חירום: נפילה חדה בשוק — אין כניסות חדשות עד שירגע",
    "regime": "שוק יורד (S&P 500 מתחת לממוצע 200 יום) — כניסות סווינג חסומות",
}


@dataclass
class RiskConfig:
    risk_per_trade_pct: float = 0.005       # 0.5% of equity = 100 ILS on 20,000
    max_position_pct: float = 0.25
    max_positions: int = 4
    daily_loss_limit_pct: float = 0.015     # 300 ILS on 20,000
    weekly_loss_limit_pct: float = 0.03
    max_drawdown_halt_pct: float = 0.10
    max_consecutive_losses: int = 4
    cooldown_days: int = 1                   # trading days blocked after a losing streak (incl. today)
    max_trades_per_day: int = 6
    max_per_sector: int = 2
    min_price: float = 5.0
    min_avg_dollar_volume: float = 20e6
    pdt_rule: bool = True                    # only enforced on margin accounts under $25k
    earnings_blackout: bool = True
    block_high_news_risk: bool = True
    max_gap_pct: float = 0.25
    regime_filter: bool = False              # block new swing longs while SPY < its 200-day average
    max_heat_pct: float = 0.03               # total open risk (to every stop) <= 3% of equity
    shock_pct: float = 0.02                  # market circuit breaker: SPY down this much -> no new entries

    def validate(self):
        for k, v in asdict(self).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0:
                raise ValueError(f"{k} must be >= 0")
        if not 0 < self.risk_per_trade_pct < 0.1:
            raise ValueError("risk_per_trade_pct must be in (0, 0.1)")
        if not 0 < self.max_position_pct <= 1:
            raise ValueError("max_position_pct must be in (0, 1]")

    @staticmethod
    def for_mode(mode: str) -> "RiskConfig":
        if mode == "day":
            return RiskConfig(max_positions=3, min_avg_dollar_volume=50e6, max_trades_per_day=6)
        return RiskConfig(max_positions=5, min_avg_dollar_volume=10e6, max_trades_per_day=5,
                          max_position_pct=0.25, cooldown_days=3, regime_filter=True)


class RiskManager:
    def __init__(self, cfg: RiskConfig, start_equity_usd: float, account: str = "cash",
                 kill_switch_path: Optional[str] = None,
                 blackout_fn: Optional[Callable[[str, date], bool]] = None,
                 news_risk_fn: Optional[Callable[[str, date], str]] = None):
        cfg.validate()
        self.cfg, self.account, self.kill_path = cfg, account, kill_switch_path
        self.blackout_fn, self.news_risk_fn = blackout_fn, news_risk_fn
        self.peak = start_equity_usd
        self.start_equity = start_equity_usd
        self.halted = False
        self.day: Optional[date] = None
        self.day_pnl = 0.0
        self.week_key = None
        self.week_pnl = 0.0
        self.consec_losses = 0
        self.cooldown_until: Optional[date] = None
        self.trades_today = 0
        self.day_trades = deque()          # dates of day trades (PDT)
        self.suspect: Dict[str, date] = {}
        self.rejections: Counter = Counter()
        self.regime_ok = True
        self.shock_until: Optional[date] = None

    # ---------------------------------------------------------------- state updates
    def new_day(self, d: date, equity: float):
        self.day = d
        self.day_pnl = 0.0
        self.trades_today = 0
        wk = d.isocalendar()[:2]
        if wk != self.week_key:
            self.week_key, self.week_pnl = wk, 0.0

    def mark(self, equity: float):
        self.peak = max(self.peak, equity)
        if not self.halted and equity <= self.peak * (1 - self.cfg.max_drawdown_halt_pct):
            self.halted = True
            return True
        return False

    def on_close(self, pnl: float, day_trade: bool, d: date):
        self.day_pnl += pnl
        self.week_pnl += pnl
        if pnl < 0:
            self.consec_losses += 1
            if self.consec_losses >= self.cfg.max_consecutive_losses:
                self.cooldown_until = cal.next_trading_day(d, max(1, self.cfg.cooldown_days))
                self.consec_losses = 0
        else:
            self.consec_losses = 0
        if day_trade:
            self.day_trades.append(d)

    def on_open(self):
        self.trades_today += 1

    def flag_data(self, symbol: str, d: date):
        self.suspect[symbol] = d

    def kill_switch(self) -> bool:
        return bool(self.kill_path) and os.path.exists(self.kill_path)

    def reset_halt(self, equity: float):
        self.halted = False
        self.peak = equity

    # ---------------------------------------------------------------- the gate
    def check(self, symbol: str, d: date, equity: float, open_positions: Dict[str, object], price: float,
              avg_dollar_volume: Optional[float], intraday: bool) -> Tuple[bool, str]:
        c = self.cfg
        checks = [
            ("kill_switch", self.kill_switch()),
            ("halted", self.halted),
            ("already_open", symbol in open_positions),
            ("daily_loss", self.day_pnl <= -c.daily_loss_limit_pct * self.start_equity),
            ("weekly_loss", self.week_pnl <= -c.weekly_loss_limit_pct * self.start_equity),
            ("cooldown", self.cooldown_until is not None and d < self.cooldown_until),
            ("max_positions", len(open_positions) >= c.max_positions),
            ("max_trades", self.trades_today >= c.max_trades_per_day),
            ("sector", sector(symbol) != "other" and      # index ETFs move together: at most one at a time
             sum(1 for s in open_positions if sector(s) == sector(symbol)) >= (1 if sector(symbol) == "index" else c.max_per_sector)),
            ("min_price", price < c.min_price),
            ("liquidity", avg_dollar_volume is not None and avg_dollar_volume < c.min_avg_dollar_volume),
            ("data_check", self.suspect.get(symbol) == d),
            ("pdt", intraday and c.pdt_rule and self.account == "margin" and equity < 25000
             and self._day_trades_5d(d) >= 3),
            ("earnings", c.earnings_blackout and self.blackout_fn is not None and self.blackout_fn(symbol, d)),
            ("news_risk", c.block_high_news_risk and self.news_risk_fn is not None
             and self.news_risk_fn(symbol, d) == "high"),
            ("shock", getattr(self, "shock_until", None) is not None and d <= self.shock_until),
            ("regime", getattr(c, "regime_filter", False) and not intraday and not getattr(self, "regime_ok", True)),
        ]
        for reason, bad in checks:
            if bad:
                self.rejections[reason] += 1
                return False, reason
        return True, ""

    def _day_trades_5d(self, d: date) -> int:
        start = d
        for _ in range(4):
            start = cal.prev_trading_day(start)
        while self.day_trades and self.day_trades[0] < start:
            self.day_trades.popleft()
        return len(self.day_trades)

    def status(self) -> dict:
        c = self.cfg
        return dict(halted=self.halted, kill_switch=self.kill_switch(), day_pnl_usd=round(self.day_pnl, 2),
                    week_pnl_usd=round(self.week_pnl, 2), consecutive_losses=self.consec_losses,
                    cooldown_until=self.cooldown_until.isoformat() if self.cooldown_until else None,
                    trades_today=self.trades_today, peak_equity_usd=round(self.peak, 2),
                    regime_ok=getattr(self, "regime_ok", True),
                    shock_until=self.shock_until.isoformat() if getattr(self, "shock_until", None) else None,
                    max_heat_pct=getattr(self.cfg, "max_heat_pct", 0.03),
                    limits=dict(daily_loss_pct=c.daily_loss_limit_pct, weekly_loss_pct=c.weekly_loss_limit_pct,
                                max_drawdown_pct=c.max_drawdown_halt_pct, risk_per_trade_pct=c.risk_per_trade_pct,
                                max_positions=c.max_positions, max_per_sector=c.max_per_sector,
                                max_heat_pct=getattr(c, "max_heat_pct", 0.03), shock_pct=getattr(c, "shock_pct", 0.02),
                                start_equity_usd=round(self.start_equity, 2)),
                    rejections=dict(self.rejections))
