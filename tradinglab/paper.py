"""Paper trading (simulated money only): a persistent engine fed with real market data as it arrives.

Same engine as the backtests, so live paper results are comparable with historical ones.
Only COMPLETED bars are fed (a daily bar only after the close; a 5m bar only after it ends),
so a partial bar can never be locked in.
"""
from __future__ import annotations

import json
import os
import pickle
from datetime import date, datetime, timedelta, timezone
from typing import Callable, List, Optional

from .alerts import AlertHub
from .backtest.metrics import MIN_TRADES_FOR_EVIDENCE, summarize
from .backtest.research import load_evidence
from .config import Workspace
from .core.io import read_json, write_json
from .core import calendar as cal
from .core.bars import Series
from .data.providers import Provider, ProviderError
from .engine.engine import Engine
from .news.analyzer import load_cached
from .ranking import strategy_priority
from .paper_audit import proof_set, attribution, concentration

UTC = timezone.utc
PAPER_TAG = "סימולציה — כסף וירטואלי"


def completed(s: Series, now: datetime) -> Series:
    """Drop bars that are not finished yet at `now`."""
    out = []
    for b in s.bars:
        et = cal.to_et(b.time)
        if s.timeframe == "1d":
            sess = cal.session(et.date())
            if sess and now >= sess[1] + timedelta(minutes=20):
                out.append(b)
        else:
            step = int(s.timeframe.rstrip("m"))
            if b.time + timedelta(minutes=step) <= now:
                out.append(b)
    return Series(s.symbol, s.timeframe, out, s.source, s.synthetic, s.adjusted)


def news_hooks(ws: Workspace, max_age_days: int = 3):
    cache = os.path.join(ws.home, "news")

    def _rep(sym, d):
        r = load_cached(cache, sym)
        if not r:
            return None
        try:
            as_of = datetime.fromisoformat(r.as_of).date()
        except ValueError:
            return None
        return r if abs((d - as_of).days) <= max_age_days else None

    try:                                      # free earnings calendar (nasdaq.com) — works without any API key
        from .context import earnings_blackout_fn
        cal_blackout = earnings_blackout_fn(ws.home)
    except Exception:
        cal_blackout = None

    def blackout(sym, d):
        r = _rep(sym, d)
        return bool(r and r.blackout(d)) or bool(cal_blackout and cal_blackout(sym, d))

    def risk(sym, d):
        r = _rep(sym, d)
        return r.risk_level if r else None
    return blackout, risk


DROP_AFTER_RUNS = 48     # ~2 days of hourly swing steps / a few hours of day steps without any data


class PaperBook:
    def __init__(self, ws: Workspace, mode: str, *, proof=False):
        self.proof = proof
        self.ws, self.mode = ws, mode
        self.dir = os.path.join(ws.home, "paper_proof" if proof else "paper", mode)
        self.engine: Optional[Engine] = None
        self.meta: dict = {}

    # ---------------------------------------------------------------- persistence
    @property
    def exists(self) -> bool:
        return os.path.exists(os.path.join(self.dir, "engine.pkl"))

    def _attach(self):
        b, r = news_hooks(self.ws)
        ev = load_evidence(os.path.join(self.ws.home, f"evidence_{self.mode}.json"))
        e = self.engine
        e.blackout_fn, e.news_risk_fn = b, r
        e.proof_rules = proof_set(ev, self.mode, MIN_TRADES_FOR_EVIDENCE) if self.proof else None
        e.priority_fn = strategy_priority(ev) if ev and (not self.proof or e.proof_rules) else None
        if e.risk:
            e.risk.blackout_fn, e.risk.news_risk_fn = b, r
            e.risk.kill_path = self.ws.kill_switch
        e.cfg.kill_switch_path = self.ws.kill_switch

    def _detach(self):
        e = self.engine
        saved = (e.blackout_fn, e.news_risk_fn, e.priority_fn,
                 (e.risk.blackout_fn, e.risk.news_risk_fn) if e.risk else None)
        e.blackout_fn = e.news_risk_fn = e.priority_fn = None
        if e.risk:
            e.risk.blackout_fn = e.risk.news_risk_fn = None
        return saved

    def save(self):
        os.makedirs(self.dir, exist_ok=True)
        saved = self._detach()
        tmp = os.path.join(self.dir, "engine.pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(self.engine, f)
        os.replace(tmp, os.path.join(self.dir, "engine.pkl"))
        e = self.engine
        e.blackout_fn, e.news_risk_fn, e.priority_fn = saved[0], saved[1], saved[2]
        if e.risk and saved[3]:
            e.risk.blackout_fn, e.risk.news_risk_fn = saved[3]
        write_json(os.path.join(self.dir, "meta.json"), self.meta, indent=1)
        st = self.status()
        tmp = os.path.join(self.dir, "status.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(self.dir, "status.json"))

    def load(self) -> "PaperBook":
        with open(os.path.join(self.dir, "engine.pkl"), "rb") as f:
            self.engine = pickle.load(f)   # local file written by this program only
        self.meta = read_json(os.path.join(self.dir, "meta.json"), None) or \
            dict(mode=self.mode, last_seq=getattr(self.engine, "event_seq", 0), recovered_meta=True)
        rm = getattr(self.engine, "risk", None)            # books saved before the regime filter existed
        if rm is not None and self.mode == "swing" and not hasattr(rm.cfg, "regime_filter"):
            rm.cfg.regime_filter = True
        self._attach()
        self.apply_config()
        return self

    def apply_config(self):
        """Settings and the evidence gate live in config/evidence, not in the pickle: re-apply them."""
        from .strategies import make_strategy
        e, ws = self.engine, self.ws
        e.cfg.risk = ws.risk(self.mode)
        e.cfg.costs = ws.costs()
        if e.risk:
            e.risk.cfg = e.cfg.risk
        if e.portfolio:
            e.portfolio.costs = e.cfg.costs
        wanted = list(ws.strategies(self.mode))
        have = [n for n, _ in e.strategy_specs]
        if wanted != have:
            e.strategy_specs = [(n, {}) for n in wanted]
            for st in e.state.values():
                st.strats = {n: st.strats[n] if n in st.strats else make_strategy(n) for n in wanted}
            self.meta["strategies_changed"] = dict(from_=have, to=wanted, at=datetime.now(UTC).isoformat())

    # ---------------------------------------------------------------- lifecycle
    def _fetch(self, provider: Provider, symbols: List[str], now: datetime, warmup: bool) -> List[Series]:
        out, errors = [], {}
        end = cal.to_et(now).date()
        last = self.engine.last_time if (self.engine and not warmup) else None
        last_d = cal.to_et(last).date() if last else None
        from .core.parallel import pmap

        def one(sym):
            if self.mode == "swing":
                # catch up after gaps: always reach back past the last processed bar
                start = end - timedelta(days=420) if warmup else min(end - timedelta(days=20),
                                                                     (last_d or end) - timedelta(days=7))
                s = provider.daily(sym, start, end)
            else:
                n = 10 if warmup else min(59, 2 + sum(1 for _ in cal.trading_days(last_d, end)) if last_d else 2)
                s = (provider.intraday(sym, "5m", n, end=end) if getattr(provider, "synthetic", False)
                     else provider.intraday(sym, "5m", n))
            return completed(s, now)
        res = pmap(one, symbols)
        for sym in symbols:                       # keep the caller's order
            ok, r = res[sym]
            if ok:
                out.append(r)
            elif isinstance(r, ProviderError):
                errors[sym] = str(r)
            else:
                raise r
        self.meta["last_fetch_errors"] = errors
        return out

    def create(self, provider: Provider, symbols: List[str], now: Optional[datetime] = None,
               allow_synthetic: bool = False, log=print) -> dict:
        now = now or datetime.now(UTC)
        fx = self._fx(now)
        if fx is None and self.ws.config["fx"].get("source") == "boi" and not getattr(self, "offline_fx", False) \
                and not allow_synthetic:
            raise RuntimeError("Bank of Israel rate unavailable — not opening the book on a guessed rate; will retry next run")
        cfg = self.ws.engine_config(self.mode, fx)
        self.engine = Engine(cfg, self.ws.strategies(self.mode), symbols)
        self._attach()
        series = self._fetch(provider, symbols, now, warmup=True)
        synthetic = any(s.synthetic for s in series)
        if synthetic and not allow_synthetic:
            raise ValueError("the data provider returned SYNTHETIC data; refusing to start paper trading on it "
                             "(use --allow-synthetic for a clearly-labeled demo)")
        if not series or not any(s.bars for s in series):
            raise ValueError("no market data — check the provider (python -m tradinglab doctor)")
        e = self.engine
        e.trading = False
        e.feed(series)
        # fresh portfolio from the first live bar; strategies keep their warmed-up state
        e.portfolio = e.risk = None
        e.trades, e.events, e.equity, e.daily_equity = [], [], [], {}
        e.day = None
        e.trading = True
        e._init_portfolio(cal.to_et(now).date())   # show the starting balance right away
        self.meta = dict(mode=self.mode, created=now.isoformat(), synthetic=synthetic, schema=2,
                         last_seq=getattr(e, "event_seq", 0),
                         sources=sorted({s.source for s in series}), symbols=symbols,
                         warmed_up_until=e.last_time.isoformat() if e.last_time else None,
                         label=PAPER_TAG)
        self.save()
        log(f"paper book created ({self.mode}), warmed up on {sum(len(s.bars) for s in series):,} bars")
        return self.status()

    def _fx(self, now: datetime):
        """Bank of Israel series (falls back to the configured fixed rate, labeled)."""
        if self.ws.config["fx"].get("source") != "boi" or getattr(self, "offline_fx", False):
            return None
        try:
            d = cal.to_et(now).date()
            return self.ws.fx(d - timedelta(days=450), d, getattr(self, "http", None))
        except Exception:
            return None

    def add_symbols(self, provider: Provider, symbols: List[str], now: datetime, log=print) -> List[str]:
        """Bring new universe symbols into an existing book: warm their strategies on history
        (no trading) up to the book's last bar, then hand the warmed state to the live engine."""
        e = self.engine
        new = [s.upper() for s in symbols if s.upper() not in e.state]
        if not new or e.last_time is None:
            return []
        series = self._fetch(provider, new, now, warmup=True)
        series = [Series(x.symbol, x.timeframe, [b for b in x.bars if b.time <= e.last_time], x.source, x.synthetic,
                         x.adjusted) for x in series]
        tmp = Engine(e.cfg, [(n, dict(p)) for n, p in e.strategy_specs], [x.symbol for x in series])
        tmp.trading = False
        tmp.feed(series)
        added = []
        for x in series:
            if x.bars:
                e.state[x.symbol] = tmp.state[x.symbol]
                added.append(x.symbol)
        if added:
            log(f"added {len(added)} symbol(s) to the {self.mode} book: {', '.join(added)}")
            self.meta["symbols"] = sorted(e.state)
        return added

    def step(self, provider: Provider, now: Optional[datetime] = None, alerts: Optional[AlertHub] = None,
             log=print, universe: Optional[List[str]] = None) -> dict:
        now = now or datetime.now(UTC)
        e = self.engine
        if universe is not None:
            eligible = {s.upper() for s in universe}
            held = set(e.portfolio.positions) if e.portfolio else set()
            for sym in list(e.state):
                if sym not in eligible:
                    e.state[sym].pend_entry = None
                    if sym not in held:
                        e.state.pop(sym)
            self.add_symbols(provider, sorted(eligible), now, log)
            self.meta["symbols"] = sorted(e.state)
        fx = self._fx(now)
        if fx is not None and not fx.is_fixed:       # keep revaluing at the latest official rate
            e.cfg.fx = fx
            if e.portfolio:
                e.portfolio.fx = fx
        series = self._fetch(provider, sorted(e.state), now, warmup=False)
        if any(s.synthetic for s in series) and not self.meta.get("synthetic"):
            raise ValueError("synthetic data appeared in a real-data paper book — refusing")
        # Watermark: never move past a symbol whose data hasn't arrived yet (a late bar would be dropped
        # forever). A symbol that keeps failing is let go after `max_lag` runs and reported as stale.
        lag = self.meta.setdefault("lag", {})
        max_lag = 1 if self.mode == "swing" else 2
        lasts, stale = {}, []
        got = {s.symbol: s for s in series}
        for sym in sorted(e.state):
            s = got.get(sym)
            if s and s.bars and (e.last_time is None or s.bars[-1].time > e.last_time):
                lasts[sym] = s.bars[-1].time
                lag[sym] = 0
            elif s and s.bars:
                lag[sym] = 0                      # nothing new, but the source answered
            else:
                lag[sym] = lag.get(sym, 0) + 1
                if lag[sym] <= max_lag:
                    lasts[sym] = e.last_time      # hold the book back for this run
                else:
                    stale.append(sym)
        # A symbol that has failed for a long time (delisted / acquired, e.g. ROKU) is dropped from the book so it
        # stops showing as stale forever; never one the book holds or is about to enter. It comes back by itself
        # (add_symbols) if a source returns bars for it again.
        held = set(e.portfolio.positions) if e.portfolio else set()
        gone = [s for s in stale if lag.get(s, 0) >= DROP_AFTER_RUNS and s not in held
                and getattr(e.state.get(s), "pend_entry", None) is None]
        for s in gone:
            e.state.pop(s, None)
            lag.pop(s, None)
        if gone:
            stale = [s for s in stale if s not in gone]
            self.meta["symbols"] = sorted(e.state)
            self.meta.setdefault("dropped", {}).update({s: now.isoformat() for s in gone})
            log(f"dropped {len(gone)} symbol(s) with no data for {DROP_AFTER_RUNS}+ runs: {', '.join(gone)}")
        self.meta["stale_symbols"] = stale
        until = min((t for t in lasts.values() if t is not None), default=None)
        n = e.feed(series, until=until) if until is not None else 0
        seen = self.meta.get("last_seq")
        if seen is None:   # books created before sequence numbers existed
            seen = e.events[self.meta.get("events_seen", 0) - 1].get("seq", 0) if self.meta.get("events_seen") else 0
        new = [ev for ev in e.events if ev.get("seq", 0) > seen]
        self.meta["last_seq"] = getattr(e, "event_seq", 0)
        e.trim()
        self.meta["last_step"] = now.isoformat()
        self.meta["last_bars"] = n
        sent = 0
        if alerts and new and not self.proof:
            prefix = "[דמו סינתטי] " if self.meta.get("synthetic") else "[נייר] "
            sent = alerts.from_events(new, prefix)
        self.save()
        log(f"processed {n} new bars, {len(new)} events, {sent} alerts")
        return dict(bars=n, events=new, alerts_sent=sent)

    def reset_halt(self):
        e = self.engine
        if e.risk and e.portfolio:
            e.risk.reset_halt(e.portfolio.equity_usd())
            e._event(e.last_time, "start", "עצירת המסחר אופסה ידנית")
            self.save()

    def status(self) -> dict:
        e = self.engine
        if e is None:
            return dict(exists=False)
        pf = e.portfolio
        day = e.day or (getattr(pf, 'start_day', None) if pf else None) or date.today()
        res = e.result() if pf else None
        stats = None
        if res and res["daily_equity"]:
            stats = summarize(res)
            stats["by_strategy"] = {k: dict(trades=v["trades"], net_pnl_ils=v["net_pnl_ils"], win_rate_pct=v["win_rate_pct"])
                                    for k, v in (stats.get("by_strategy") or {}).items()}
        pend = [dict(symbol=s, strategy=st.pend_entry[0], created=st.pend_entry[2].isoformat(),
                     stop_hint=st.pend_entry[1].stop_price)
                for s, st in e.state.items() if st.pend_entry]
        exits = [dict(symbol=s, reason=st.pend_exit) for s, st in e.state.items()
                 if st.pend_exit and pf and s in pf.positions]
        return dict(exists=True, mode=self.mode, proof=self.proof,
                    eligible_strategies=sorted(e.proof_rules) if self.proof else None,
                    attribution=attribution(pf, e.cfg.start_ils, day) if pf else None,
                    by_entry_et=concentration(e.trades, cal.ET),
                    selection=getattr(e, "selection", []), pending_exits=exits, label=PAPER_TAG, synthetic=self.meta.get("synthetic", False),
                    sources=self.meta.get("sources"), created=self.meta.get("created"),
                    last_step=self.meta.get("last_step"), last_bar=e.last_time.isoformat() if e.last_time else None,
                    fetch_errors=self.meta.get("last_fetch_errors", {}),
                    portfolio=pf.snapshot(day) if pf else None, risk=e.risk.status() if e.risk else None,
                    pending=pend, trades=e.trades[-200:], events=e.events[-200:],
                    daily_equity=e.daily_equity, stats=stats, start_ils=e.cfg.start_ils,
                    kill_switch=os.path.exists(self.ws.kill_switch))
