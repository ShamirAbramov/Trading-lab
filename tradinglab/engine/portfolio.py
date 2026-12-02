"""Multi-position portfolio accounting: ILS account, USD trading cash, T+N settlement, FX conversion."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Dict, List, Optional

from ..core import calendar as cal
from ..core.costs import CostModel
from ..core.fx import FxSeries


@dataclass
class Position:
    symbol: str
    qty: float
    entry: float                 # fill price (after spread/slippage)
    entry_fees: float            # USD
    stop: float
    target: Optional[float]
    trail_dist: Optional[float]
    time_stop: Optional[int]
    opened: datetime
    strategy: str
    tag: str
    risk_usd: float
    bars_held: int = 0
    last: float = 0.0
    mfe: float = 0.0
    mae: float = 0.0
    adv: Optional[float] = None
    be_trigger: Optional[float] = None   # close at/above this price -> stop moves up to the entry
    trail_ref: str = "close"             # "close" | "high" (chandelier: highest high since entry)

    def value(self) -> float:
        return self.qty * self.last


class Portfolio:
    def __init__(self, start_ils: float, fx: FxSeries, costs: CostModel, start_day: date,
                 account: str = "cash", t_plus: int = 1, fractional: bool = False):
        if start_ils <= 0:
            raise ValueError("start_ils must be > 0")
        self.fx, self.costs, self.account, self.t_plus, self.fractional = fx, costs, account, t_plus, fractional
        self.start_ils = start_ils
        self.start_day = start_day
        rate = fx.rate(start_day)
        usd, cost = costs.convert_ils_to_usd(start_ils, rate)
        self.start_rate = rate
        self.fx_costs_usd = cost
        self.cash = usd                       # settled USD
        self.start_usd = usd
        self.unsettled: List[list] = []       # [settle_date, usd]
        self.positions: Dict[str, Position] = {}
        self.fees_usd = 0.0

    # ---------------------------------------------------------------- cash
    def settle(self, d: date) -> float:
        released = sum(a for sd, a in self.unsettled if sd <= d)
        if released:
            self.cash += released
            self.unsettled = [[sd, a] for sd, a in self.unsettled if sd > d]
        return released

    @property
    def unsettled_total(self) -> float:
        return sum(a for _, a in self.unsettled)

    def buying_power(self) -> float:
        return self.cash if self.account == "cash" else self.cash + self.unsettled_total

    # ---------------------------------------------------------------- valuation
    def positions_value(self) -> float:
        return sum(p.value() for p in self.positions.values())

    def equity_usd(self) -> float:
        return self.cash + self.unsettled_total + self.positions_value()

    def equity_ils(self, d: date) -> float:
        return self.equity_usd() * self.fx.rate(d)

    def exposure(self) -> float:
        e = self.equity_usd()
        return self.positions_value() / e if e > 0 else 0.0

    # ---------------------------------------------------------------- trading
    def round_qty(self, q: float) -> float:
        if q <= 0:
            return 0.0
        return round(int(q * 10000) / 10000, 4) if self.fractional else float(int(q))

    def open(self, pos: Position) -> None:
        cost = pos.qty * pos.entry + pos.entry_fees
        if cost > self.buying_power() + 1e-9:
            raise ValueError("insufficient settled cash")
        if self.account == "cash" or cost <= self.cash:
            self.cash -= cost
        else:  # margin account may use unsettled proceeds
            take = cost - self.cash
            self.cash = 0.0
            self._consume_unsettled(take)
        self.fees_usd += pos.entry_fees
        pos.last = pos.entry
        pos.mfe = pos.mae = pos.entry
        self.positions[pos.symbol] = pos

    def _consume_unsettled(self, amt):
        for item in sorted(self.unsettled):
            use = min(item[1], amt)
            item[1] -= use
            amt -= use
            if amt <= 0:
                break
        self.unsettled = [x for x in self.unsettled if x[1] > 1e-12]

    def close(self, symbol: str, price: float, d: date) -> tuple:
        p = self.positions.pop(symbol)
        fees = self.costs.sell_fees(p.qty, price)
        proceeds = p.qty * price - fees
        self.fees_usd += fees
        if self.account == "cash" and self.t_plus > 0:
            self.unsettled.append([cal.settlement_date(d, self.t_plus), proceeds])
        else:
            self.cash += proceeds
        pnl = proceeds - (p.qty * p.entry + p.entry_fees)
        return p, pnl, fees

    def liquidation_value_ils(self, d: date) -> float:
        """What you'd get back in ILS if everything were sold at last prices and converted back."""
        gross = self.cash + self.unsettled_total
        for p in self.positions.values():
            px = self.costs.sell_price(p.last, p.adv)
            gross += p.qty * px - self.costs.sell_fees(p.qty, px)
        ils, _ = self.costs.convert_usd_to_ils(gross, self.fx.rate(d))
        return ils

    def snapshot(self, d: date) -> dict:
        rate = self.fx.rate(d)
        return dict(
            cash_settled_usd=round(self.cash, 2), cash_unsettled_usd=round(self.unsettled_total, 2),
            unsettled=[[sd.isoformat(), round(a, 2)] for sd, a in self.unsettled],
            positions_value_usd=round(self.positions_value(), 2), equity_usd=round(self.equity_usd(), 2),
            fx_rate=rate, fx_source=self.fx.source, equity_ils=round(self.equity_usd() * rate, 2),
            liquidation_ils=round(self.liquidation_value_ils(d), 2), exposure_pct=round(100 * self.exposure(), 1),
            fees_usd=round(self.fees_usd, 2), fx_costs_usd=round(self.fx_costs_usd, 2),
            positions=[dict(symbol=p.symbol, qty=p.qty, entry=round(p.entry, 4), last=round(p.last, 4),
                            stop=round(p.stop, 4), target=None if p.target is None else round(p.target, 4),
                            strategy=p.strategy, opened=p.opened.isoformat(), bars_held=p.bars_held,
                            unrealized_usd=round(p.qty * (p.last - p.entry) - p.entry_fees, 2),
                            risk_usd=round(p.risk_usd, 2))
                       for p in self.positions.values()],
        )
