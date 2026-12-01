"""Automatic stock scanner: pulls data for a universe, computes screening metrics, finds which
strategies signal on the LATEST bar, and ranks the resulting opportunities by measured evidence."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from statistics import mean
from typing import Callable, Dict, List, Optional

from .core import calendar as cal
from .core.bars import Series
from .core.indicators import ATR, RSI, SMA
from .data.providers import Provider, ProviderError
from .engine.engine import Engine, EngineConfig
from .ranking import score_opportunity
from .strategies import DAY_STRATEGIES, STRATEGIES, SWING_STRATEGIES

UTC = timezone.utc


@dataclass
class ScanFilters:
    min_price: float = 5.0
    max_price: float = 2000.0
    min_avg_dollar_volume: float = 20e6
    min_atr_pct: float = 0.8
    max_atr_pct: float = 12.0


def metrics_for(series: Series) -> Optional[dict]:
    b = series.bars
    if len(b) < 30:
        return None
    atr, rsi, s50, s200 = ATR(14), RSI(14), SMA(50), SMA(200)
    for x in b:
        atr.update(x); rsi.update(x.close); s50.update(x.close); s200.update(x.close)
    last, prev = b[-1], b[-2]
    adv = mean(x.close * x.volume for x in b[-21:-1])
    avg_v = mean(x.volume for x in b[-21:-1])
    hi252 = max(x.high for x in b[-252:])
    return dict(symbol=series.symbol, date=cal.to_et(last.time).date().isoformat(), close=last.close,
                change_pct=round(100 * (last.close / prev.close - 1), 2),
                gap_pct=round(100 * (last.open / prev.close - 1), 2),
                avg_dollar_volume=round(adv), rvol=round(last.volume / avg_v, 2) if avg_v else None,
                atr_pct=round(100 * atr.value / last.close, 2) if atr.value else None,
                rsi14=round(rsi.value, 1) if rsi.value is not None else None,
                above_sma50=None if s50.value is None else last.close > s50.value,
                above_sma200=None if s200.value is None else last.close > s200.value,
                from_52w_high_pct=round(100 * (last.close / hi252 - 1), 2),
                source=series.source, synthetic=series.synthetic)


class Scanner:
    def __init__(self, provider: Provider, universe: List[str], filters: Optional[ScanFilters] = None,
                 evidence_db: Optional[dict] = None, news_fn: Optional[Callable[[str], Optional[dict]]] = None,
                 equity_usd: float = 5400.0, risk_pct: float = 0.005, log=print):
        self.p, self.universe, self.f = provider, universe, filters or ScanFilters()
        self.evidence, self.news_fn, self.log = evidence_db, news_fn, log
        self.equity_usd, self.risk_pct = equity_usd, risk_pct

    def fetch_daily(self, end: Optional[date] = None, days: int = 420) -> Dict[str, Series]:
        end = end or datetime.now(cal.ET).date()
        out, errors = {}, {}
        for sym in self.universe:
            try:
                out[sym] = self.p.daily(sym, end - timedelta(days=days), end)
            except ProviderError as e:
                errors[sym] = str(e)
        self.errors = errors
        return out

    def scan_swing(self, data: Dict[str, Series], strategies: Optional[List[str]] = None) -> dict:
        strategies = strategies or SWING_STRATEGIES
        rows, opps = [], []
        cfg = EngineConfig(mode="swing")
        for sym, s in data.items():
            m = metrics_for(s)
            if not m:
                continue
            m["passed"] = self._passes(m)
            rows.append(m)
            if not m["passed"]:
                continue
            e = Engine(cfg, strategies, [sym])
            e.trading = False
            e.feed([s])
            sig = e.last_signals.get(sym)
            if sig and sig[0] == s.bars[-1].time:
                opps.append(self._opportunity(sym, sig, m))
        return self._finish(rows, opps, "swing", data)

    def scan_day(self, intraday: Dict[str, Series], daily: Optional[Dict[str, Series]] = None,
                 strategies: Optional[List[str]] = None, fresh_minutes: int = 20) -> dict:
        """Signals fired on any of the bars of the last `fresh_minutes` (the cloud polls every ~15 min)."""
        strategies = strategies or DAY_STRATEGIES
        rows, opps = [], []
        cfg = EngineConfig(mode="day")
        for sym, s in intraday.items():
            if not s.bars:
                continue
            m = metrics_for(daily[sym]) if daily and sym in daily else None
            last = s.bars[-1]
            today = [b for b in s.bars if cal.to_et(b.time).date() == cal.to_et(last.time).date()]
            m = m or dict(symbol=sym, close=last.close, avg_dollar_volume=None, atr_pct=None, source=s.source,
                          synthetic=s.synthetic)
            m.update(intraday_last=last.close, intraday_time=last.time.isoformat(),
                     day_change_pct=round(100 * (last.close / today[0].open - 1), 2) if today else None)
            m["passed"] = self._passes(m)
            rows.append(m)
            if not m["passed"]:
                continue
            e = Engine(cfg, strategies, [sym])
            e.trading = False
            e.feed([s])
            sig = e.last_signals.get(sym)
            if sig and sig[0] >= last.time - timedelta(minutes=fresh_minutes):
                opps.append(self._opportunity(sym, sig, m))
        return self._finish(rows, opps, "day", intraday)

    def _passes(self, m) -> bool:
        f = self.f
        if not f.min_price <= m["close"] <= f.max_price:
            return False
        if m.get("avg_dollar_volume") is not None and m["avg_dollar_volume"] < f.min_avg_dollar_volume:
            return False
        if m.get("atr_pct") is not None and not f.min_atr_pct <= m["atr_pct"] <= f.max_atr_pct:
            return False
        return True

    def _opportunity(self, sym, sig, m) -> dict:
        t, name, act, close = sig
        entry = close
        if act.stop_price is not None:
            stop = act.stop_price
        elif act.stop_dist is not None:
            stop = entry - act.stop_dist
        else:
            stop = entry * (1 - (act.stop_pct or 0.02))
        target = act.target_price if act.target_price else (entry + act.target_r * (entry - stop)
                                                            if act.target_r else None)
        news = self.news_fn(sym) if self.news_fn else None
        level = news.get("risk_level") if news else None
        sc = score_opportunity(name, act.score, m.get("avg_dollar_volume"), level, self.evidence, sym)
        rps = entry - stop
        qty = int(self.equity_usd * self.risk_pct / rps) if rps > 0 else 0
        qty = min(qty, int(self.equity_usd * 0.25 / entry)) if entry > 0 else 0
        return dict(symbol=sym, strategy=name, strategy_he=STRATEGIES[name].title_he, tag=act.tag,
                    signal_time=t.isoformat(), ref_price=round(entry, 2), stop=round(stop, 2),
                    target=None if target is None else round(target, 2),
                    risk_per_share=round(rps, 2), reward_r=act.target_r, suggested_qty=qty,
                    trailing=act.trail_dist is not None, time_stop=act.time_stop,
                    news_level=level, news_summary=news.get("summary_he") if news else None,
                    earnings_date=news.get("earnings_date") if news else None,
                    synthetic=m.get("synthetic", False), source=m.get("source"), **sc)

    def _finish(self, rows, opps, mode, data):
        opps.sort(key=lambda o: -o["score"])
        return dict(mode=mode, created=datetime.now(UTC).isoformat(timespec="seconds"),
                    universe=len(self.universe), fetched=len(data), passed=sum(1 for r in rows if r["passed"]),
                    synthetic=any(s.synthetic for s in data.values()),
                    errors=getattr(self, "errors", {}), opportunities=opps,
                    metrics=sorted(rows, key=lambda r: r["symbol"]),
                    disclaimer="איתותים אלה מבוססים על כללים. אין בהם הבטחה לרווח. "
                               "אסטרטגיה ללא ראיה סטטיסטית חיובית מסומנת 'לא הוכח'.")


def save_scan(scan: dict, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(scan, f, ensure_ascii=False, indent=1)
