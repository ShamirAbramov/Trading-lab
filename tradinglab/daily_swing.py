"""Offline USD daily swing replay, with causal orders and an auditable cash ledger."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from math import floor, isfinite


@dataclass(slots=True)
class _Position:
    symbol: str
    signal_date: date
    entry_date: date
    entry_index: int
    entry_raw: float
    entry_price: float
    entry_commission: float
    initial_qty: int
    qty: int
    atr14: float
    breakout: float
    score: float
    initial_stop: float
    stop: float
    target: float
    planned_risk: float
    equity_at_entry: float
    last_mark: float
    price_basis: str | None = None
    half_done: bool = False
    sma_exit_pending: bool = False
    evidence_status: str = "verified_archive_path"
    legs: list = field(default_factory=list)

    def as_record(self):
        sold = self.initial_qty - self.qty
        gross = sum(x["qty"] * (x["price"] - self.entry_price) for x in self.legs)
        sell_fee = sum(x["commission"] for x in self.legs)
        realized = gross - sell_fee - self.entry_commission * sold / self.initial_qty
        return {
            "symbol": self.symbol, "signal_date": self.signal_date.isoformat(), "entry_date": self.entry_date.isoformat(),
            "entry_phase": "open", "entry_raw": self.entry_raw, "entry_price": self.entry_price,
            "price_basis": self.price_basis,
            "entry_commission": self.entry_commission, "qty": self.initial_qty, "open_qty": self.qty,
            "atr14": self.atr14, "breakout": self.breakout, "score": self.score, "initial_stop": self.initial_stop,
            "current_stop": self.stop, "target": self.target, "planned_risk": self.planned_risk,
            "equity_at_entry": self.equity_at_entry, "exit_legs": list(self.legs), "last_mark": self.last_mark,
            "exit_date": self.legs[-1]["date"] if self.legs and not self.qty else None,
            "exit_reason": self.legs[-1]["reason"] if self.legs and not self.qty else None,
            "gross_pnl": gross, "commission": self.entry_commission + sell_fee,
            "net_pnl": realized, "realized_pnl": realized,
            "unrealized_pnl": self.qty * (self.last_mark - self.entry_price - self.entry_commission / self.initial_qty),
            "return_r": realized / self.planned_risk if not self.qty else None,
            "evidence_status": self.evidence_status, "is_simulated_fill": True,
        }


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x)


def _day(x):
    return date.fromisoformat(x) if isinstance(x, str) else x


def _commission(qty, per_share, minimum):
    return max(qty * per_share, minimum)


def _size(cash, equity, entry, stop, risk_frac, fee, minimum, slip, trail):
    max_risk = equity * risk_frac
    per_share_risk = entry - stop * (1 - slip)
    a, b = 0, max(0, floor(min(cash / entry, max_risk / per_share_risk)))
    def costs(n):
        charge = _commission(n, fee, minimum)
        # Initial stop liquidates the whole quantity in one exit order.
        return charge, n * per_share_risk + 2 * charge
    while a < b:
        n = (a+b+1)//2
        buy_fee, loss = costs(n)
        if n*entry + buy_fee <= cash and loss <= max_risk:
            a = n
        else:
            b = n-1
    if not a or (trail and a < 2):
        return 0, 0.
    return a, costs(a)[1]


def _reference(bar, which):
    x = getattr(bar, which, None) if bar is not None else None
    return x if _num(x) and x > 0 else None


def _valid_bar(bar):
    vals = tuple(_reference(bar, k) for k in ("open", "high", "low", "close"))
    if any(v is None for v in vals):
        return False
    o,h,l,c = vals
    return l <= min(o,c) <= max(o,c) <= h


def _simulate(ds, sessions, *, arm, spy, dca, initial, risk_frac, per_share, minimum, slip):
    is_trail = arm == "trail"
    cash = initial
    positions, trades, curve, flows = {}, [], [], []
    rejections = Counter()
    unresolved = []
    quarantined = {}
    modeled_conversions = []
    conversions = getattr(ds, "research_settlements", {}) or {}
    basis = getattr(ds, "price_basis", None)
    actions = getattr(ds, "corp_actions_by_symbol", {}) or {}
    invested = initial
    value_last = initial
    index = peak = 1.
    max_drawdown = 0.
    twr_known = True
    def sell(p, day, raw, qty, reason, phase):
        nonlocal cash
        fill = raw * (1-slip)
        fee = _commission(qty, per_share, minimum)
        cash += fill*qty-fee
        p.qty -= qty
        p.legs.append({"date": day.isoformat(), "phase": phase, "reason": reason, "qty": qty,
                       "raw_price": raw, "price": fill, "commission": fee, "price_basis": p.price_basis,
                       "pnl_before_fees": (fill - p.entry_price)*qty})
        if not p.qty:
            trades.append(p.as_record())
            del positions[p.symbol]

    prev = None
    for i, day in enumerate(sessions):
        day_iso = day.isoformat()
        held = {sym: ds.bars_by_symbol.get(sym, {}).get(day) for sym in positions}
        first_month_day = prev is not None and (day.year, day.month) != (prev.year, prev.month)
        prior = prev
        prev = day
        for sym, bar in held.items():
            conversion = conversions.get(sym)
            if conversion and conversion["effective"] <= day <= conversion["sale_date"]:
                continue
            reason = ("corporate_action_held" if day in actions.get(sym, ())
                      else None if _valid_bar(bar) else "missing_or_invalid_held_bar")
            prior_issue = quarantined.get(sym)
            if not reason or (prior_issue is not None and
                              (prior_issue["reason"] == "corporate_action_held" or reason == prior_issue["reason"])):
                continue
            issue = {"date": day_iso, "symbol": sym, "reason": reason, "qty": positions[sym].qty,
                     "last_verified_mark": positions[sym].last_mark, "resolution": None}
            unresolved.append(issue)
            quarantined[sym] = issue
            positions[sym].evidence_status = "unresolved_mark_zero"
        def mark_open(sym, pos):
            conversion = conversions.get(sym)
            if conversion and conversion["effective"] <= day <= conversion["sale_date"]:
                return pos.qty * (conversion["value_per_share_at_open"] if day == conversion["sale_date"] else pos.last_mark)
            item = quarantined.get(sym)
            if item is not None and (item["reason"] == "corporate_action_held" or not _valid_bar(held[sym])):
                return 0.
            return pos.qty * held[sym].open
        equity_open_pre_flow = cash + sum(mark_open(sym,p) for sym,p in positions.items())
        flow = dca if first_month_day else 0.
        if flow:
            cash += flow
            invested += flow
            flows.append({"date": day_iso, "amount": flow, "timing": "open",
                          "equity_pre_flow": equity_open_pre_flow})
        # Orders already actionable at the open: gap stops or prior close's SMA signal.
        for sym, p in tuple(positions.items()):
            b = held[sym]
            conversion = conversions.get(sym)
            if conversion and conversion["effective"] <= day <= conversion["sale_date"]:
                if day == conversion["sale_date"]:
                    p.evidence_status = "corporate_conversion_sensitivity"
                    p.last_mark = conversion["value_per_share_at_open"]
                    modeled_conversions.append({"date":day_iso,"symbol":sym,
                         "successor":conversion["successor"],"qty":p.qty,"ratio":conversion["ratio"],
                         "value_per_share_at_open":p.last_mark})
                    sell(p, day, p.last_mark, p.qty, "corporate_conversion_sensitivity", "open_assumption")
                continue
            issue = quarantined.get(sym)
            if issue is not None:
                if issue["reason"] != "corporate_action_held" and _valid_bar(b):
                    p.evidence_status = "missing_path_sensitivity"
                    issue["resolution"] = {"date": day_iso, "reason": "next_available_same_symbol_open"}
                    p.last_mark = b.open
                    sell(p, day, b.open, p.qty, "missing_path_liquidation", "open")
                    del quarantined[sym]
                continue
            if b.open <= p.stop:
                sell(p, day, b.open, p.qty, "stop_gap", "open")
            elif p.sma_exit_pending:
                sell(p, day, b.open, p.qty, "sma10", "open")

        # No today's-quote-or-close evidence enters the signal rank.
        signals = ds.signals_by_date.get(prior, ()) if prior is not None else ()
        spy_ok = ds.market_by_date.get(prior) if spy and prior is not None else True
        if spy and spy_ok is not True:
            rejections["spy_unknown" if spy_ok is None else "spy_filter"] += len(signals)
            signals = ()
        signals = sorted(signals, key=lambda s: (-s.score, s.symbol))
        for s in signals:
            if s.symbol in positions:
                rejections["already_held"] += 1
                continue
            if len(positions) >= 3:
                rejections["position_cap"] += 1
                continue
            if day in actions.get(s.symbol, ()):
                rejections["corporate_action_at_entry"] += 1
                continue
            b = ds.bars_by_symbol.get(s.symbol, {}).get(day)
            if not _valid_bar(b):
                rejections["missing_or_invalid_entry_bar"] += 1
                continue
            if not _num(s.atr14) or s.atr14 <= 0 or not _num(s.breakout) or s.breakout <= 0:
                rejections["invalid_signal_levels"] += 1
                continue
            entry = b.open * (1+slip)
            stop = entry - 1.5*s.atr14
            if not 0 < stop < s.breakout:
                rejections["stop_not_below_breakout"] += 1
                continue
            current_equity = cash + sum(mark_open(sym,p) for sym,p in positions.items())
            qty, planned_risk = _size(cash, current_equity, entry, stop, risk_frac,
                                      per_share, minimum, slip, is_trail)
            if not qty:
                rejections["cash_or_risk_budget"] += 1
                continue
            commission = _commission(qty, per_share, minimum)
            cash -= entry*qty+commission
            held[s.symbol] = b
            positions[s.symbol] = _Position(
                s.symbol, prior, day, i, b.open, entry, commission, qty, qty, s.atr14, s.breakout,
                s.score, stop, stop, entry+(2 if is_trail else 2.5)*(entry-stop), planned_risk,
                current_equity, b.open, basis,
            )

        for sym, p in tuple(positions.items()):
            if sym in quarantined:
                continue
            b = held[sym]
            conversion = conversions.get(sym)
            if conversion and conversion["effective"] <= day < conversion["sale_date"]:
                continue
            last_day = i - p.entry_index + 1 >= 10
            p.last_mark = b.close
            if b.open <= p.stop:
                sell(p, day, b.open, p.qty, "stop_gap", "open")
                continue
            # Without intraday ordering always debit the stop first when both hit.
            if b.low <= p.stop:
                sell(p, day, p.stop, p.qty, "stop", "intraday")
                continue
            if i > p.entry_index and not p.half_done and b.high >= p.target:
                if not is_trail:
                    sell(p, day, p.target, p.qty, "target_2.5R", "intraday")
                    continue
                half = p.initial_qty // 2
                sell(p, day, p.target, half, "partial_2R", "intraday")
                p.half_done = True
                p.stop = p.entry_price
                # Daily ordering makes old-stop/target priority deterministic, not exact.
                # After a 2R leg conservatively stop at BE if the day also printed below BE.
                if b.low <= p.stop:
                    sell(p, day, p.stop, p.qty, "breakeven_same_bar", "intraday_assumption")
                    continue
            if last_day:
                # A ten-session time cap is known before this close (pre-scheduled MOC).
                sell(p, day, b.close, p.qty, "time_cap", "close")
                continue
            sma10 = getattr(b, "sma10", None)
            if p.half_done and _num(sma10) and b.close < sma10:
                p.sma_exit_pending = True

        equity = cash + sum(p.qty*p.last_mark for sym,p in positions.items() if sym not in quarantined)
        if value_last <= 0 or (flow and equity_open_pre_flow <= 0):
            twr_known = False
        if twr_known and flow:
            pre_flow = equity_open_pre_flow
            index *= pre_flow/value_last*equity/(pre_flow+flow)
        elif twr_known:
            index *= equity/value_last
        value_last = equity
        peak = max(peak,index)
        drawdown = 1-index/peak
        max_drawdown = max(max_drawdown,drawdown)
        curve.append({"date": day_iso, "equity": equity, "cash": cash, "equity_open_pre_flow": equity_open_pre_flow,
                      "flow": flow, "positions": len(positions), "quarantined_positions": len(quarantined),
                      "status": "sensitivity" if unresolved or modeled_conversions else "valid",
                      "drawdown_pct": 100*drawdown if twr_known else None,
                      "twr_pct": 100*(index-1) if twr_known else None})

    status = "sensitivity" if unresolved or modeled_conversions else "complete" if sessions else "no_sessions"
    final = value_last if sessions else None
    snapshot = []
    for sym, p in positions.items():
        mark = p.as_record()
        mark["valuation_mark"] = 0. if sym in quarantined else p.last_mark
        if sym in quarantined:
            mark["unrealized_pnl"] = p.qty * (0. - p.entry_price - p.entry_commission / p.initial_qty)
        snapshot.append(mark)
    last_verified = next((r["equity"] for r in reversed(curve) if r["status"] == "valid"), None)
    return {"status": status, "arm": arm, "with_spy_filter": spy, "monthly_contribution": dca, "price_basis": basis,
            "trades": trades, "open_positions": snapshot, "equity_curve": curve, "cash_flows": flows,
            "rejections": dict(rejections), "unresolved": unresolved, "final_equity": final,
            "last_verified_equity": last_verified, "metrics_are_sensitivity": bool(unresolved or modeled_conversions),
            "modeled_conversions": modeled_conversions,
            "quarantined_positions": len(quarantined), "contributed_capital": invested-initial,
            "invested_capital": invested, "net_pnl": None if final is None else final-invested,
            "twr_pct": None if final is None or not twr_known else 100*(index-1),
            "max_drawdown_pct": None if final is None or not twr_known else 100*max_drawdown,
            "drawdown_basis": "flow_adjusted_daily_close", "trades_count": len(trades)}


def run_replay(dataset, *, initial_equity=6000., risk_fraction=.015, monthly_contribution=550.,
               commission_per_share=.005, minimum_commission=1., slippage_bps=8., start=None, end=None):
    """Replay eight independent daily paper portfolios with identical signal ranking.

    Cash purchases use a no-leverage trade-date ledger (settlement lag not modeled).
    Initial stop must be below the breakout. Whole shares only.
    Carry holdings to the requested study end marked, never fabricate a forced fill.
    A held gap triggers conservative quarantine and labels all subsequent returns sensitivity-only.
    Daily OHLC does not identify intraday order or actual quotes, and slippage is modeled.
    """
    if (not all(_num(n) and n >= 0 for n in
                (initial_equity, risk_fraction, monthly_contribution, commission_per_share, minimum_commission, slippage_bps))
            or not initial_equity > 0 or not 0 < risk_fraction <= 1 or slippage_bps >= 10000):
        raise ValueError("invalid replay parameters")
    start, end = _day(start), _day(end)
    if start and end and end < start:
        raise ValueError("end precedes start")
    sessions = tuple(d for d in dataset.sessions if (start is None or d >= start) and (end is None or d <= end))
    if any(a >= b for a,b in zip(sessions,sessions[1:])):
        raise ValueError("session calendar must be sorted and unique")
    variants = {
        f"{arm}_{'spy' if spy else 'no_spy'}_{'dca' if dca else 'no_dca'}":
        _simulate(dataset, sessions, arm=arm, spy=spy, dca=monthly_contribution if dca else 0.,
                  initial=initial_equity, risk_frac=risk_fraction, per_share=commission_per_share,
                  minimum=minimum_commission, slip=slippage_bps/10000)
        for arm in ("fixed","trail") for spy in (False,True) for dca in (False,True)
    }
    return {"research_only": True, "trading_enabled": False, "variants": variants,
            "coverage": {"sessions": len(sessions), "signal_days": sum(bool(dataset.signals_by_date.get(d)) for d in sessions),
                         "first_session": sessions[0].isoformat() if sessions else None,
                         "last_session": sessions[-1].isoformat() if sessions else None},
            "initial_equity": initial_equity, "risk_fraction": risk_fraction, "slippage_bps": slippage_bps,
            "commission_per_share": commission_per_share, "minimum_commission": minimum_commission}
