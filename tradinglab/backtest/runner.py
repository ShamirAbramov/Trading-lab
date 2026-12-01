"""Glue: fetch series from a provider, run an engine, compute stats + Monte Carlo, write report."""
from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional, Tuple

from ..core.bars import Series
from ..data.providers import Provider, ProviderError
from ..engine.engine import Engine, EngineConfig
from ..ranking import strategy_priority
from .metrics import summarize
from .montecarlo import monte_carlo
from .report import write_outputs


def load_series(provider: Provider, symbols: List[str], mode: str, start: Optional[date] = None,
                end: Optional[date] = None, interval: str = "5m", days: int = 60,
                log=print) -> Tuple[List[Series], Dict[str, str]]:
    out, errors = [], {}
    for sym in symbols:
        try:
            s = provider.daily(sym, start, end) if mode == "swing" else provider.intraday(sym, interval, days)
            if len(s.bars) >= 2:
                out.append(s)
            else:
                errors[sym] = "too few bars"
        except ProviderError as e:
            errors[sym] = str(e)
    if errors:
        log(f"  {len(errors)} symbol(s) without data: " + ", ".join(list(errors)[:10]))
    return out, errors


def backtest(series: List[Series], cfg: EngineConfig, strategies: List, benchmark: Optional[Series] = None,
             evidence_db: Optional[dict] = None, out_dir: Optional[str] = None, title: str = "דוח בדיקה היסטורית",
             blackout_fn=None, news_risk_fn=None) -> dict:
    eng = Engine(cfg, strategies, [s.symbol for s in series], blackout_fn=blackout_fn, news_risk_fn=news_risk_fn,
                 priority_fn=strategy_priority(evidence_db) if evidence_db else None)
    res = eng.run(series)
    stats = summarize(res, benchmark, cfg.fx)
    mc = monte_carlo([t["pnl_ils"] for t in res["trades"]], cfg.start_ils)
    paths = write_outputs(res, stats, out_dir, mc, title) if out_dir else {}
    return dict(result=res, stats=stats, montecarlo=mc, paths=paths)
