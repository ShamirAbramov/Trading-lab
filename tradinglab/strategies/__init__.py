from .base import Buy, Context, Sell, SessionInfo, Strategy
from .intraday import INTRADAY
from .swing import SWING

STRATEGIES = {c.name: c for c in INTRADAY + SWING}
DAY_STRATEGIES = [c.name for c in INTRADAY]
SWING_STRATEGIES = [c.name for c in SWING]


def make_strategy(name: str, **params) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[name](**params)


__all__ = ["Buy", "Sell", "Context", "SessionInfo", "Strategy", "STRATEGIES", "DAY_STRATEGIES",
           "SWING_STRATEGIES", "make_strategy"]
