"""Index paper books from the 2027-01-01 research (Issue #47 follow-up, owner Shamir).

Four new PAPER books, ₪20,000 virtual each, rules frozen here before the first step, costs
0.05% per side on every trade, decisions once a month on the last available close. They exist
to test discipline against evidence, not to promise returns — the research report
(~/workspace/research_notes/high-return-indices-drivers-20270101-0947/report.md) budgets
7-11% forward CAGR for the unlevered books, NOT 15-20%:

  * 'benchmark'  — 100% VOO buy-and-hold. The yardstick every other book must beat.
  * 'trend'      — VOO above its 10-month SMA at the monthly check, else BIL (Faber).
  * 'gem'        — dual momentum (Antonacci): 12-month return of VOO vs VXUS vs BIL;
                   if VOO does not beat BIL, hold AGG; else hold the stronger of VOO/VXUS.
  * 'aggressive' — the owner's separate chase book (two-tracks decision, 2027-01-01):
                   70% QQQ + 30% TQQQ only while QQQ is above its 10-month SMA, else BIL.
                   It runs its OWN AggregateGuard (AggressiveConfig, -40% lock) and never
                   registers in the core aggregate budget, and the core guard never sees it.

Rules apply from START onward only. A book that is missing a price or a signal input does
nothing that month (fail closed: stale/missing data = no trade). Rebalance sells are never
blocked by a guard; guard-denied buys are skipped and recorded with the reason.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from .aggregate_guard import AggregateGuard, AggressiveConfig

START = "2027-01-01"
ACCOUNT_ILS = 20000.0
COST_PER_SIDE = 0.0005          # 0.05% per side, the research report's paper cost model
SMA_MONTHS = 10
GEM_LOOKBACK_MONTHS = 12

BOOKS = ("benchmark", "trend", "gem", "aggressive")


# ---------- pure signals (monthly closes, oldest first) ----------
def sma(values: List[float], n: int) -> Optional[float]:
    if len(values) < n:
        return None
    return sum(values[-n:]) / n


def trend_target(voo_monthly_closes: List[float]) -> Optional[Dict[str, float]]:
    """Faber: hold VOO when the last close is above the 10-month SMA, else BIL."""
    m = sma(voo_monthly_closes, SMA_MONTHS)
    if m is None:
        return None
    return {"VOO": 1.0} if voo_monthly_closes[-1] > m else {"BIL": 1.0}


def _total_return(closes: List[float], months: int) -> Optional[float]:
    if len(closes) < months + 1:
        return None
    return closes[-1] / closes[-1 - months] - 1.0


def gem_target(closes: Dict[str, List[float]]) -> Optional[Dict[str, float]]:
    """GEM: if VOO's 12-month return does not beat BIL's, go defensive (AGG);
    otherwise hold whichever of VOO / VXUS has the higher 12-month return."""
    r_voo = _total_return(closes.get("VOO", []), GEM_LOOKBACK_MONTHS)
    r_vxus = _total_return(closes.get("VXUS", []), GEM_LOOKBACK_MONTHS)
    r_bil = _total_return(closes.get("BIL", []), GEM_LOOKBACK_MONTHS)
    if r_voo is None or r_vxus is None or r_bil is None:
        return None
    if r_voo <= r_bil:
        return {"AGG": 1.0}
    return {"VOO": 1.0} if r_voo >= r_vxus else {"VXUS": 1.0}


def aggressive_target(qqq_monthly_closes: List[float]) -> Optional[Dict[str, float]]:
    """Chase book gate: 70% QQQ + 30% TQQQ only above QQQ's 10-month SMA, else BIL."""
    m = sma(qqq_monthly_closes, SMA_MONTHS)
    if m is None:
        return None
    return {"QQQ": 0.70, "TQQQ": 0.30} if qqq_monthly_closes[-1] > m else {"BIL": 1.0}


def target_for(kind: str, closes: Dict[str, List[float]]) -> Optional[Dict[str, float]]:
    if kind == "benchmark":
        return {"VOO": 1.0}
    if kind == "trend":
        return trend_target(closes.get("VOO", []))
    if kind == "gem":
        return gem_target(closes)
    if kind == "aggressive":
        return aggressive_target(closes.get("QQQ", []))
    raise ValueError(f"unknown book kind {kind!r}")


# ---------- book state ----------
def empty_book(kind: str) -> dict:
    if kind not in BOOKS:
        raise ValueError(f"unknown book kind {kind!r}")
    return dict(kind=kind, start=START, cash_ils=ACCOUNT_ILS, positions={},  # symbol -> shares
                trades=[], months={}, peak_ils=ACCOUNT_ILS, guard=None)


def equity(book: dict, prices: Dict[str, float]) -> Optional[float]:
    """None when any held symbol has no price (fail closed: no valuation on stale data)."""
    total = book["cash_ils"]
    for sym, shares in book["positions"].items():
        px = prices.get(sym)
        if px is None:
            return None
        total += shares * px
    return total


def rebalance(book: dict, targets: Dict[str, float], prices: Dict[str, float], day: str,
              guard: Optional[AggregateGuard] = None, aggressive: bool = False) -> List[dict]:
    """Move the book to the target weights at the given prices. Costs 0.05% per side.
    Sells always execute; buys are skipped (and recorded) when the guard's state-level gate
    (entries_allowed: lock / period stops / ladder) denies entries. Allocation books are not
    subject to the trade-sized position caps — a 100% VOO benchmark is the point of the book;
    their protection is the guard's state gate plus their own frozen rules.
    A missing price for anything held or targeted aborts the whole rebalance unchanged."""
    eq = equity(book, prices)
    if eq is None or any(prices.get(s) is None for s in targets):
        return []
    if eq > book["peak_ils"]:
        book["peak_ils"] = eq
    want = {s: targets.get(s, 0.0) * eq for s in set(book["positions"]) | set(targets)}
    trades = []
    # sells first: they free the cash the buys need, and no guard may block an exit/reduction
    for sym in sorted(want):
        have = book["positions"].get(sym, 0.0) * prices[sym]
        diff = want[sym] - have
        if diff < -0.01:
            sell_ils = -diff
            cost = sell_ils * COST_PER_SIDE
            shares = sell_ils / prices[sym]
            left = book["positions"].get(sym, 0.0) - shares
            if left * prices[sym] < 0.01:
                book["positions"].pop(sym, None)
            else:
                book["positions"][sym] = left
            book["cash_ils"] += sell_ils - cost
            trades.append(dict(day=day, symbol=sym, side="sell", ils=round(sell_ils, 2),
                               cost_ils=round(cost, 2), price=prices[sym]))
    blocked_reason = None
    if guard is not None:
        ok, blocked_reason = guard.entries_allowed(day=day, aggressive=aggressive, data_fresh=True)
        if ok:
            blocked_reason = None
    for sym in sorted(want):
        have = book["positions"].get(sym, 0.0) * prices[sym]
        diff = want[sym] - have
        if diff > 0.01:
            if blocked_reason is not None:
                trades.append(dict(day=day, symbol=sym, side="buy_blocked", ils=round(diff, 2),
                                   reason=blocked_reason))
                continue
            buy_ils = min(diff, book["cash_ils"] / (1 + COST_PER_SIDE))
            if buy_ils <= 0.01:
                continue
            cost = buy_ils * COST_PER_SIDE
            book["positions"][sym] = book["positions"].get(sym, 0.0) + buy_ils / prices[sym]
            book["cash_ils"] -= buy_ils + cost
            trades.append(dict(day=day, symbol=sym, side="buy", ils=round(buy_ils, 2),
                               cost_ils=round(cost, 2), price=prices[sym]))
    book["trades"].extend(trades)
    m = day[:7]
    book["months"][m] = dict(equity_ils=round(equity(book, prices) or eq, 2), trades=len(trades))
    return trades


def monthly_step(book: dict, closes: Dict[str, List[float]], prices: Dict[str, float], day: str,
                 guard: Optional[AggregateGuard] = None) -> List[dict]:
    """One monthly decision for one book. The core books' caller passes the shared core guard;
    the aggressive book's caller passes its own AggressiveConfig guard (kept in book['guard'])."""
    targets = target_for(book["kind"], closes)
    if targets is None:
        return []                       # not enough history yet: no signal, no trade
    if book["kind"] == "aggressive":
        if guard is None:
            guard = AggregateGuard.from_dict(book.get("guard") or {}, cfg=AggressiveConfig())
        eq = equity(book, prices)
        if eq is not None:
            guard.record_equity(book["kind"], eq, day, month=day[:7])
            book["peak_ils"] = max(book["peak_ils"], eq)
            if guard.drawdown() >= guard.cfg.ladder_lock:
                guard.locked = True
        trades = rebalance(book, targets, prices, day, guard=guard, aggressive=True)
        book["guard"] = guard.to_dict()
        return trades
    return rebalance(book, targets, prices, day, guard=guard)


# ---------- persistence ----------
def book_path(home: str, kind: str) -> str:
    return os.path.join(home, "index_books", f"{kind}.json")


def load_book(home: str, kind: str) -> dict:
    p = book_path(home, kind)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return empty_book(kind)


def save_book(home: str, book: dict) -> str:
    p = book_path(home, book["kind"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(book, f, ensure_ascii=False, indent=1)
    return p


def summary(book: dict, prices: Dict[str, float]) -> dict:
    eq = equity(book, prices)
    return dict(kind=book["kind"], start=book["start"],
                equity_ils=None if eq is None else round(eq, 2),
                ret_pct=None if eq is None else round(100 * (eq / ACCOUNT_ILS - 1), 2),
                peak_ils=round(book["peak_ils"], 2), trades=len(book["trades"]),
                positions={s: round(sh, 6) for s, sh in book["positions"].items()},
                cash_ils=round(book["cash_ils"], 2))
