"""Walk-forward research: measure each strategy's OUT-OF-SAMPLE performance -> evidence file.

For every strategy, the history is split into time folds. For fold k, parameters are chosen
using only data before fold k (anchored), then traded on fold k with warm-up from the past only.
Only trades ENTERED inside a test fold count as evidence. With a single parameter set this
reduces to one run, discarding the first (warm-up) fold.
"""
from __future__ import annotations

import itertools
import json
import os
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from typing import Dict, List, Optional

from ..core.bars import Series
from ..engine.engine import Engine, EngineConfig
from ..engine.risk import RiskConfig
from ..strategies import STRATEGIES
from .metrics import evidence


def research_risk(base: RiskConfig) -> RiskConfig:
    """Isolate the strategy: keep per-trade sizing & tradability filters, drop portfolio-level brakes."""
    return replace(base, max_positions=50, max_trades_per_day=1000, daily_loss_limit_pct=1.0,
                   weekly_loss_limit_pct=1.0, max_drawdown_halt_pct=0.99, max_consecutive_losses=10 ** 6,
                   max_per_sector=1000, pdt_rule=False, regime_filter=False, max_position_pct=min(base.max_position_pct, 0.25))


def combos(grid: Dict[str, list]) -> List[dict]:
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*(grid[k] for k in keys))]


def _run(cfg: EngineConfig, name: str, params: dict, series: List[Series], until=None) -> List[dict]:
    e = Engine(deepcopy(cfg), [(name, params)], [s.symbol for s in series])
    e.feed(series, until=until)
    e.close_all("end_of_data")
    return e.trades


def _fold_bounds(series: List[Series], folds: int):
    times = sorted({b.time for s in series for b in s.bars})
    if len(times) < (folds + 1) * 5:
        raise ValueError("not enough data for walk-forward")
    seg = len(times) // (folds + 1)
    return [(times[seg * k], times[seg * (k + 1)] if k < folds else None) for k in range(1, folds + 1)], times[0]


def research(series: List[Series], cfg: EngineConfig, strategies: Optional[List[str]] = None,
             grids: Optional[Dict[str, Dict[str, list]]] = None, folds: int = 4, min_train_trades: int = 10,
             log=print, collect: Optional[list] = None, exclude=None) -> dict:
    """exclude(trade) -> True drops a trade from the evidence (e.g. entered before the stock joined the
    S&P 500: the universe was picked with hindsight, those trades look better than they could have been)."""
    cfg = deepcopy(cfg)
    cfg.risk = research_risk(cfg.risk)
    names = strategies or [n for n, c in STRATEGIES.items() if c.kind == cfg.mode and not n.startswith("script")]
    bounds, t0 = _fold_bounds(series, folds)
    out = dict(mode=cfg.mode, created=datetime.now().isoformat(timespec="seconds"),
               synthetic=any(s.synthetic for s in series), sources=sorted({s.source for s in series}),
               symbols=sorted(s.symbol for s in series), folds=[(a.isoformat(), b.isoformat() if b else None)
                                                                for a, b in bounds],
               period=(t0.isoformat(), max(b.time for s in series for b in s.bars).isoformat()),
               costs=cfg.costs.commission_name, strategies={})
    for name in names:
        grid = (grids or {}).get(name, {})
        cands = combos(grid)
        oos, chosen = [], []
        if len(cands) == 1:
            trades = _run(cfg, name, cands[0], series)
            oos = [t for t in trades if datetime.fromisoformat(t["entry_time"]) >= bounds[0][0]
                   and t["reason"] != "end_of_data"]
            chosen = [cands[0]] * folds
        else:
            for start, end in bounds:
                best, best_score = None, float("-inf")
                for p in cands:
                    tr = [t for t in _run(cfg, name, p, series, until=start) if t["reason"] != "end_of_data"]
                    rs = [t["r_multiple"] for t in tr if t["r_multiple"] is not None]
                    if len(rs) >= min_train_trades:
                        sc = sum(rs) / len(rs)
                        if sc > best_score:
                            best, best_score = p, sc
                best = best if best is not None else cands[0]
                chosen.append(best)
                tr = _run(cfg, name, best, series, until=end)
                oos += [t for t in tr if datetime.fromisoformat(t["entry_time"]) >= start
                        and (end is None or datetime.fromisoformat(t["entry_time"]) < end)
                        and t["reason"] != "end_of_data"]
        if exclude is not None:
            n0 = len(oos)
            oos = [t for t in oos if not exclude(t)]
            dropped = n0 - len(oos)
        else:
            dropped = 0
        if collect is not None:
            collect.extend(oos)
        scored = [t for t in oos if t["r_multiple"] is not None]
        rs = [t["r_multiple"] for t in scored]
        by_sym = defaultdict(list)
        for t in scored:
            by_sym[t["symbol"]].append(t["r_multiple"])
        # week-block bootstrap + Bonferroni over every strategy tested in this family (and every grid point)
        n_tests = sum(len(combos((grids or {}).get(n, {}))) for n in names)
        ev = evidence(rs, [t["entry_time"] for t in scored], n_tests=n_tests)
        out.setdefault("excluded_trades", {})[name] = dropped
        out["strategies"][name] = dict(
            title_he=STRATEGIES[name].title_he, kind=STRATEGIES[name].kind, params_by_fold=chosen,
            evidence=ev, net_pnl_ils=round(sum(t["pnl_ils"] for t in oos), 2),
            win_rate_pct=round(100 * sum(1 for t in oos if t["pnl_ils"] > 0) / len(oos), 1) if oos else None,
            avg_bars_held=round(sum(t["bars_held"] for t in oos) / len(oos), 1) if oos else None,
            by_symbol={s: dict(n=len(v), mean_r=round(sum(v) / len(v), 3)) for s, v in sorted(by_sym.items())},
        )
        log(f"  {name:<14} OOS trades={ev['n']:>4}  meanR={ev['mean_r']}  CI90=[{ev['ci_low']}, {ev['ci_high']}]  "
            f"adjLow={ev['ci_low_adj']} weeks={ev['n_clusters']}  {ev['grade']}")
    return out


def save_evidence(ev: dict, path: str) -> None:
    from ..core.io import write_json
    write_json(path, dict(ev, published_at=datetime.now().astimezone().isoformat()), indent=1)


def load_evidence(path: str) -> Optional[dict]:
    from ..core.io import read_json
    return read_json(path, None) if path else None
