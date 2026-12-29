"""Low-volatility S&P 500 sleeve of the combined paper book (owner 27.12 "אנחנו רוצים כמה שפחות הפסדים", option 3:
30% of the book). PAPER ONLY. Rule (experiments/sp500_slow.py LOWVOL, fixed before any result; combo_lowvol.py):
  - once a month, on the first completed New York session of the month (and on the first session from START),
    take today's S&P 500 members (tradinglab/data/sp500.py, refreshed by refresh-universe; no list of our own),
    drop names whose last close is $5 or less or that have fewer than 50 of the last 63 daily returns,
    and pick the 20 with the lowest standard deviation of daily returns over the last 63 sessions;
  - the picks are bought at equal weight at the close of the NEXT session (a session of delay, as in the test);
  - 0.10% of the money traded is charged at every rebalance; a name with no new price keeps its last close.
In 2023-01..2026-11 the book with this sleeve made +3.0% a month, worst month -9.7%, drawdown -18% (without it +3.9%,
-16.7%, -25.4%). Past results, not a promise."""
import math
from typing import Dict, List, Optional

N_PICK, LOOKBACK, MIN_RETURNS, MIN_PRICE, COST = 20, 63, 50, 5.0, 0.001


def pick(closes: Dict[str, List[float]]) -> List[str]:
    """closes: symbol -> completed daily closes, oldest first, the last one being the signal session."""
    vols = {}
    for s, c in closes.items():
        c = [x for x in c if x and x > 0]
        if len(c) < 2 or c[-1] <= MIN_PRICE:
            continue
        r = [c[i] / c[i - 1] - 1 for i in range(max(1, len(c) - LOOKBACK), len(c))]
        if len(r) < MIN_RETURNS:
            continue
        m = sum(r) / len(r)
        vols[s] = math.sqrt(sum((x - m) ** 2 for x in r) / (len(r) - 1))
    return [s for s, _ in sorted(vols.items(), key=lambda kv: (kv[1], kv[0]))[:N_PICK]]


def empty() -> dict:
    return dict(cash=0.0, units={}, last={}, signal=None, pending=None, entries=[])


def value(sl: dict) -> float:
    return sl["cash"] + sum(u * sl["last"].get(s, 0.0) for s, u in sl["units"].items())


def scale(sl: dict, f: float) -> None:
    """Deposit/rebalance of the book: the sleeve grows or shrinks pro rata."""
    sl["cash"] *= f
    sl["units"] = {s: u * f for s, u in sl["units"].items()}


def mark(sl: dict, prices: Dict[str, float]) -> None:
    for s in sl["units"]:
        if prices.get(s) and prices[s] > 0:
            sl["last"][s] = float(prices[s])


def signal_due(sl: dict, session: str) -> bool:
    return sl["pending"] is None and (sl["signal"] is None or session[:7] > sl["signal"][:7])


def set_signal(sl: dict, session: str, picks: List[str]) -> None:
    sl["signal"] = session
    sl["pending"] = dict(signal=session, picks=picks)


def enter(sl: dict, session: str, prices: Dict[str, float]) -> Optional[dict]:
    """At the close of the first session after the signal: sell everything, buy the picks at equal weight."""
    p = sl["pending"]
    if not p or session <= p["signal"]:
        return None
    mark(sl, prices)
    picks = [s for s in p["picks"] if prices.get(s) and prices[s] > 0]
    old = {s: u * sl["last"].get(s, 0.0) for s, u in sl["units"].items()}
    total = value(sl)
    if not picks or total <= 0:
        sl["pending"] = None
        return dict(day=session, picks=[], cost_ils=0.0)
    target = total / len(picks)
    traded = sum(abs(target - old.get(s, 0.0)) for s in picks) + sum(v for s, v in old.items() if s not in picks)
    fee = COST * traded
    each = (total - fee) / len(picks)
    sl["units"] = {s: each / prices[s] for s in picks}
    sl["last"] = {s: float(prices[s]) for s in picks}
    sl["cash"] = 0.0
    sl["pending"] = None
    row = dict(day=session, signal=p["signal"], picks=picks, cost_ils=round(fee, 2), value_ils=round(total - fee, 2))
    sl["entries"].append(row)
    return row
