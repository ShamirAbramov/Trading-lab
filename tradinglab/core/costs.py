"""Trading cost model for US equities traded from an ILS account.

All defaults are ASSUMPTIONS to be replaced with the terms of your actual broker.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from math import isfinite


@dataclass(frozen=True)
class Commission:
    per_share: float = 0.0
    pct: float = 0.0              # fraction of trade value (0.001 = 0.1%)
    flat: float = 0.0             # USD per order
    min_order: float = 0.0        # USD minimum per order
    max_pct: float = 0.0          # cap as fraction of trade value (0 = no cap)

    def __call__(self, qty: float, price: float) -> float:
        if qty <= 0:
            return 0.0
        value = qty * price
        c = self.flat + self.per_share * qty + self.pct * value
        c = max(c, self.min_order)
        if self.max_pct > 0:
            c = min(c, self.max_pct * value)
        return c


COMMISSIONS = {
    # Interactive Brokers "Fixed" (US stocks): $0.005/share, min $1, max 1% of value
    "ibkr_fixed": Commission(per_share=0.005, min_order=1.0, max_pct=0.01),
    # Typical Israeli bank/broker for US stocks — EXAMPLE ONLY, check your own agreement
    "israel_broker": Commission(pct=0.001, min_order=7.0),
    "zero": Commission(),
}


@dataclass(frozen=True)
class CostModel:
    commission: Commission = field(default_factory=lambda: COMMISSIONS["ibkr_fixed"])
    commission_name: str = "ibkr_fixed"
    half_spread_bps: float | None = None   # None = estimate from liquidity
    slippage_bps: float = 2.0              # adverse, on market fills
    stop_slippage_bps: float = 5.0         # extra on stop (market) exits
    sec_fee_rate: float = 0.0000278        # on sell value (rate changes yearly — approximate)
    taf_per_share: float = 0.000166        # FINRA TAF on sells (approximate), capped
    taf_max: float = 8.30
    fx_spread_bps: float = 25.0            # ILS<->USD conversion cost (assumption)
    fx_min_fee_usd: float = 0.0

    def __post_init__(self):
        for k, v in asdict(self).items():
            if isinstance(v, float) and (not isfinite(v) or v < 0):
                raise ValueError(f"{k} must be >= 0")

    @staticmethod
    def preset(name: str, **kw) -> "CostModel":
        if name not in COMMISSIONS:
            raise ValueError(f"unknown commission preset {name}; choose {sorted(COMMISSIONS)}")
        return CostModel(commission=COMMISSIONS[name], commission_name=name, **kw)

    def spread_bps(self, avg_dollar_volume: float | None) -> float:
        """Half-spread estimate by liquidity tier when not given explicitly."""
        if self.half_spread_bps is not None:
            return self.half_spread_bps
        adv = avg_dollar_volume or 0
        if adv >= 500e6:
            return 1.0
        if adv >= 50e6:
            return 3.0
        if adv >= 5e6:
            return 10.0
        return 30.0

    def buy_price(self, ref: float, adv: float | None = None) -> float:
        return ref * (1 + (self.spread_bps(adv) + self.slippage_bps) / 1e4)

    def sell_price(self, ref: float, adv: float | None = None, stop: bool = False) -> float:
        bps = self.spread_bps(adv) + self.slippage_bps + (self.stop_slippage_bps if stop else 0)
        return ref * (1 - bps / 1e4)

    def limit_sell_price(self, ref: float) -> float:
        return ref  # resting limit order at target: no spread/slippage

    def buy_fees(self, qty: float, price: float) -> float:
        return self.commission(qty, price)

    def sell_fees(self, qty: float, price: float) -> float:
        reg = self.sec_fee_rate * qty * price + min(self.taf_per_share * qty, self.taf_max)
        return self.commission(qty, price) + reg

    def convert_ils_to_usd(self, ils: float, rate: float) -> tuple[float, float]:
        """Returns (usd_received, cost_in_usd)."""
        gross = ils / rate
        cost = max(gross * self.fx_spread_bps / 1e4, self.fx_min_fee_usd if ils > 0 else 0)
        return gross - cost, cost

    def convert_usd_to_ils(self, usd: float, rate: float) -> tuple[float, float]:
        cost = max(usd * self.fx_spread_bps / 1e4, self.fx_min_fee_usd if usd > 0 else 0)
        return (usd - cost) * rate, cost * rate

    def with_(self, **kw) -> "CostModel":
        return replace(self, **{k: v for k, v in kw.items() if v is not None})
