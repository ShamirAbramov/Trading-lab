"""Offline-only first VWAP pullback long replay, in USD. No broker or network I/O."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import timedelta, timezone
from heapq import heappop, heappush
from math import floor, isfinite

MINUTE = timedelta(minutes=1)
EXIT_VARIANTS = {"1.5R": 1.5, "2R": 2.0, "EOD": None}


def _iso(t):
    return t.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _finite_positive(x):
    return not isinstance(x, bool) and isinstance(x, (int, float)) and isfinite(x) and x > 0


def _contiguous(bars, start, close):
    return (bool(bars) and close - start == MINUTE * len(bars)
            and all(bar.time == start + MINUTE * i for i, bar in enumerate(bars)))


def _tr5(group, prev_close):
    high = max(b.high for b in group)
    low = min(b.low for b in group)
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


class _ATR5:
    def __init__(self):
        self.seed = []
        self.value = None
        self.prev = None

    def update(self, group):
        tr = _tr5(group, self.prev)
        self.prev = group[-1].close
        if self.value is None:
            self.seed.append(tr)
            if len(self.seed) == 14:
                self.value = sum(self.seed) / 14
        else:
            self.value = (self.value * 13 + tr) / 14


@dataclass(frozen=True, slots=True)
class _ExecutionSession:
    symbol: str
    session_date: object
    bars: tuple


@dataclass(frozen=True, slots=True)
class _Candidate:
    session: object
    signal_time: object
    entry_idx: int
    atr5: float
    pullback_low: float
    touch_time: object
    vwap: float
    morning_high: float

    @property
    def entry_time(self):
        return self.session.bars[self.entry_idx].time

    def row(self):
        return {"symbol": self.session.symbol, "session_date": str(self.session.session_date),
                "touch_time": _iso(self.touch_time), "signal_time": _iso(self.signal_time),
                "entry_time": _iso(self.entry_time), "atr_5m": self.atr5,
                "pullback_low": self.pullback_low, "confirmation_vwap": self.vwap,
                "morning_high": self.morning_high}


def _signal(s):
    """Scan one complete minute stream; decisions become known at bar close."""
    if s.status != "complete":
        return None, s.status, None
    if not _contiguous(s.bars, s.start, s.close):
        return None, "missing_or_noncontiguous_minutes", None
    prior_close = getattr(s, "prior_close", None)
    if not _finite_positive(prior_close) or not _finite_positive(s.atr14):
        return None, "missing_prior_daily_context", None
    atr = _ATR5()
    previous = tuple(getattr(s, "prior_bars", ()) or ())
    warmup = "session_only"
    if previous and previous[-1].time + MINUTE <= s.start:
        pstart, pend = previous[0].time, previous[-1].time + MINUTE
        if pstart.date() < s.start.date() and _contiguous(previous, pstart, pend):
            for i in range(0, len(previous) - 4, 5):
                atr.update(previous[i:i+5])
            if atr.value is not None:
                warmup = "prior_session_seeded"
    opening = s.bars[0].open
    if abs(opening - prior_close) >= s.atr14:
        return None, "gap_at_or_over_daily_atr", warmup
    dollar_volume = vol = 0.
    armed = False
    touch_time = pullback_low = None
    minute_vols = deque(maxlen=5)
    atr_available = False
    morning_high = opening
    for i, b in enumerate(s.bars):
        at = b.time + MINUTE
        if at > s.start + 120 * MINUTE:  # 11:30 NY, inclusive on observation/next open.
            break
        morning_high = max(morning_high, b.high)
        dollar_volume += ((b.high + b.low + b.close) / 3) * b.volume
        vol += b.volume
        vwap = dollar_volume / vol if vol else None
        previous_five_mean = sum(minute_vols) / 5 if len(minute_vols) == 5 else None
        minute_vols.append(b.volume)
        # Use previously completed 5m ATR for the touch tolerance. The VWAP
        # incorporates the current minute only after that minute has closed.
        # A newly closed 5m block may inform the stop for a later entry.
        prior_atr = atr.value
        if (i + 1) % 5 == 0:
            atr.update(s.bars[i-4:i+1])
        if at < s.start + 5 * MINUTE or vwap is None:
            continue
        if not _finite_positive(prior_atr):
            continue
        atr_available = True
        momentum = (b.close > 2 and dollar_volume >= 2_000_000
                    and b.close >= 1.015 * min(opening, prior_close))
        if touch_time is None:
            if armed and b.low <= vwap:
                if b.low < vwap - .25 * prior_atr:
                    return None, "first_pullback_broke_tolerance", warmup
                touch_time, pullback_low = at, b.low
            elif momentum and b.close > vwap:
                armed = True
            continue
        if b.low < vwap - .25 * prior_atr:
            return None, "first_pullback_broke_tolerance", warmup
        pullback_low = min(pullback_low, b.low)
        candle_range = b.high - b.low
        if (b.close > 2 and b.close > vwap and candle_range > 0
                and b.close - b.open >= .65 * candle_range and previous_five_mean is not None
                and b.volume > previous_five_mean):
            if i + 1 >= len(s.bars) or s.bars[i+1].time != at:
                return None, "missing_next_minute", warmup
            execution = _ExecutionSession(s.symbol, s.session_date, tuple(s.bars[i+1:]))
            return _Candidate(execution, at, 0, atr.value, pullback_low, touch_time, vwap, morning_high), "confirmed", warmup
    return None, "no_confirmation" if atr_available else "missing_5m_atr_warmup", warmup


def _commission(qty, per_share, minimum):
    return max(qty * per_share, minimum) if qty > 0 else 0.


def _size(cash, equity, entry, stop, slip, risk_fraction, per_share, minimum):
    """Max whole shares fitting both cash and modeled stop risk (including costs)."""
    risk = entry - stop * (1 - slip)
    low, high = 0, floor(min(cash / entry, equity * risk_fraction / risk))
    while low < high:
        n = (high + low + 1) // 2
        fee = _commission(n, per_share, minimum)
        if entry * n + fee <= cash and risk * n + 2 * fee <= equity * risk_fraction:
            low = n
        else:
            high = n - 1
    return low


def _exit(candidate, stop, target, slip):
    series = candidate.session.bars
    for i in range(candidate.entry_idx, len(series)):
        b = series[i]
        # An opening gap is known before intraminute highs/lows. Use strict stop
        # priority otherwise because OHLCV cannot reveal order within a minute.
        if b.open <= stop:
            return b.time, b.open * (1-slip), "stop_open"
        if b.low <= stop:
            return b.time + MINUTE, stop * (1-slip), "stop"
        if target is not None and b.open >= target:
            return b.time + MINUTE, target * (1-slip), "target_open"
        if target is not None and b.high >= target:
            return b.time + MINUTE, target * (1-slip), "target"
    return series[-1].time + MINUTE, series[-1].close * (1-slip), "eod"


def _portfolio(candidates_by_day, variant, initial, risk_fraction, per_share, minimum, slip):
    cash = initial
    peak = initial
    maximum_drawdown = 0.
    trades, curve, rejections = [], [], Counter()
    risk_eligible = 0
    for day, candidates in sorted(candidates_by_day.items()):
        pending = []
        count = 0
        cursor = candidates[0].entry_time if candidates else None
        def realize(through=None):
            nonlocal cash
            while pending and (through is None or pending[0][0] <= through):
                _, _, trade, _ = heappop(pending)
                cash += trade["qty"] * trade["exit_price"] - trade["commission"] / 2
        def equity_at(at):
            # Neither the current minute's close nor an unobserved future
            # exit can finance a position at this minute's opening.
            value = cash
            for _, _, trade, position in pending:
                age = (at - position.entry_time) // MINUTE
                bars = position.session.bars
                price = bars[0].open if age <= 0 else bars[min(age - 1, len(bars) - 1)].close
                value += trade["qty"] * price
            return value

        def mark(value):
            nonlocal peak, maximum_drawdown
            peak = max(peak, value)
            maximum_drawdown = max(maximum_drawdown, (peak-value)/peak)

        def advance(to):
            nonlocal cursor
            while pending and cursor < to:
                cursor += MINUTE
                realize(cursor)
                mark(equity_at(cursor))
            cursor = to
            realize(to)
            mark(equity_at(to))

        for c in candidates:
            # Equal-time intrabar exits are recognized only once that minute
            # closes; newly opened positions never credit same-open outcomes.
            advance(c.entry_time)
            entry = c.session.bars[c.entry_idx].open * (1+slip)
            stop = min(c.pullback_low, entry - 1.5 * c.atr5)
            risk_frac = (entry - stop) / entry
            if stop <= 0 or not .003 <= risk_frac <= .025:
                rejections["risk_outside_bounds"] += 1
                continue
            risk_eligible += 1
            if count >= 2:
                rejections["daily_entry_cap"] += 1
                continue
            equity = equity_at(c.entry_time)
            qty = _size(cash, equity, entry, stop, slip, risk_fraction, per_share, minimum)
            if qty <= 0:
                rejections["cash_or_risk_budget"] += 1
                continue
            r = EXIT_VARIANTS[variant]
            target = entry + (entry-stop)*r if r is not None else None
            xt, xp, why = _exit(c, stop, target, slip)
            fee = _commission(qty, per_share, minimum)
            buy_cost = qty * entry + fee
            cash -= buy_cost
            gross = qty * (xp-entry)
            trade = {**c.row(), "entry_price": entry, "exit_price": xp, "stop": stop, "target": target,
                     "qty": qty, "exit_time": _iso(xt), "gross_pnl": gross,
                     "commission": 2*fee, "net_pnl": gross-2*fee, "risk_usd": qty*(entry-stop*(1-slip))+2*fee,
                     "exit_reason": why, "equity_at_entry": equity, "is_simulated_fill": True}
            trades.append(trade)
            # Simultaneous open exit (entry bar stop gap) cannot finance another
            # same-clock entry, whose timestamp is indistinguishable in OHLCV.
            heappush(pending, (max(xt, c.entry_time + timedelta(microseconds=1)), count, trade, c))
            count += 1
            mark(equity_at(c.entry_time))
        if pending:
            advance(max(c.session.bars[-1].time for _, _, _, c in pending) + MINUTE)
        mark(cash)
        dd = (peak-cash)/peak if peak else 0.
        maximum_drawdown = max(maximum_drawdown, dd)
        curve.append({"session_date": day, "equity": cash, "drawdown_pct": 100*dd, "trades": count})
    net = cash - initial
    return {"trades": trades, "equity_curve": curve, "final_equity": cash, "net_pnl": net,
            "return_pct": 100*net/initial, "max_drawdown_pct": 100*maximum_drawdown,
            "drawdown_basis": "one_minute_close_mark_to_market", "entry_rejections": dict(rejections),
            "eligible_entries": risk_eligible, "trades_count": len(trades), "wins": sum(t["net_pnl"] > 0 for t in trades)}


@dataclass(frozen=True)
class PreparedReplay:
    candidates_by_day: dict
    coverage: list


def prepare(sessions):
    """Find cost-independent confirmed signals once for all exit and cost variants."""
    by_day, coverage = defaultdict(list), []
    seen = set()
    for s in sessions:
        key = str(s.session_date), s.symbol
        if key in seen:
            raise ValueError(f"duplicate replay symbol-session: {key}")
        seen.add(key)
        candidate, state, warmup = _signal(s)
        by_day[key[0]]
        observed = state in {"confirmed", "no_confirmation", "gap_at_or_over_daily_atr",
                             "first_pullback_broke_tolerance"}
        coverage.append({"session_date": key[0], "symbol": s.symbol,
                         "status": "valid" if observed else state,
                         "signal_state": state, "atr_5m_warmup": warmup})
        if candidate:
            by_day[key[0]].append(candidate)
    for candidates in by_day.values():
        candidates.sort(key=lambda x: (x.entry_time, x.session.symbol))
    coverage.sort(key=lambda x: (x["session_date"], x["symbol"]))
    return PreparedReplay(dict(by_day), coverage)


def run_replay(sessions, *, initial_equity=10_000., risk_fraction=.01,
               commission_per_share=.0035, minimum_commission=.35, slippage_bps=10.):
    """Re-run the same causal signals through independently funded portfolios.

    No leverage, at most two fills per session, deterministic (time, symbol) ordering.
    Modeled costs cannot make gap risk a guaranteed maximum. Drawdown includes marks
    at minute boundaries, not unobserved intraminute prices.
    """
    if (not _finite_positive(initial_equity) or not _finite_positive(risk_fraction)
            or risk_fraction > 1 or any(isinstance(x, bool) or not isinstance(x, (float, int))
                                        or not isfinite(x) or x < 0
                                        for x in (commission_per_share, minimum_commission, slippage_bps))
            or slippage_bps >= 10_000):
        raise ValueError("invalid replay costs, cash, or risk")
    prepared = sessions if isinstance(sessions, PreparedReplay) else prepare(sessions)
    by_day, coverage = prepared.candidates_by_day, prepared.coverage
    return {"research_only": True, "trading_enabled": False,
            "initial_equity": initial_equity, "risk_fraction": risk_fraction,
            "commission_per_share": commission_per_share, "minimum_commission": minimum_commission,
            "slippage_bps": slippage_bps, "coverage": coverage,
            "signals": [c.row() for _, cands in sorted(by_day.items()) for c in cands],
            "variants": {k: _portfolio(by_day, k, initial_equity, risk_fraction,
                                       commission_per_share, minimum_commission,
                                       slippage_bps/10_000) for k in EXIT_VARIANTS}}
