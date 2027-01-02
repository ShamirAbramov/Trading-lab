"""Cloud mode: one-shot jobs for GitHub Actions + a static dashboard for GitHub Pages.

Nothing to install for the user: Actions runs these on a schedule, commits the state
(lab/) back to the repo and publishes site/ to GitHub Pages.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import date, datetime, timedelta, timezone
from typing import List, Optional

from .alerts import hub_from_config
from .backtest.research import load_evidence, research, save_evidence
from .backtest.runner import backtest, load_series
from .config import Workspace
from .core import calendar as cal
from .core.bars import Series
from .data.http import HttpClient, HttpError
from .data.providers import ProviderError, build_chain
from .data.universe import load_universe
from .news.analyzer import NewsEngine
from .news.sources import EdgarClient, FinnhubClient, RssClient
from .paper import PaperBook
from .scanner import ScanFilters, Scanner, save_scan

SWING_FETCH_SEC = 900  # leave time for screening and enrichment before the 1500s outer cap
SWING_SCAN_SEC = 1200  # network deadline; the shell timeout remains the hard backstop
DAY_ENRICH_SEC = 20
SCAN_FETCH_SEC = 180     # day scan: seconds for fetching 5-minute bars (14.12 median scan 228 s, 2 of 64 over 300 s)

UTC = timezone.utc
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "static")

# Day mode polls every ~15 min: keep the intraday list short to stay polite with free sources.
DAY_UNIVERSE = ["SPY", "QQQ", "IWM", "SMH", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD", "AVGO",
                "NFLX", "JPM", "BAC", "WFC", "GS", "MS", "C", "XOM", "CVX", "UNH", "LLY", "COST", "WMT", "CRM", "ORCL",
                "ADBE", "NOW", "PLTR", "UBER", "MU", "INTC", "QCOM", "TXN", "AMAT", "LRCX", "PANW", "CRWD", "SNOW",
                "SHOP", "ABNB", "PYPL", "COIN", "BA", "GE", "CAT", "DIS", "NKE"]


RADAR_BOOK_START = "2026-12-07"      # first session of the breakouts-only book
DEFAULT_WATCHLIST = ["DOGZ"]
WATCHLIST_MOVES = (8.0, 15.0, 25.0, 40.0)   # % up on the day: one alert per step for the owner's watchlist          # the owner's own picks (config key "watchlist" overrides)


def _log(*a):
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


class Cloud:
    def __init__(self, home: str = "lab", now: Optional[datetime] = None, provider=None, http=None):
        self.ws = Workspace(home)
        self.ws.init()
        if self.ws.config["ui"].get("token") or self.ws.config["fx"].get("fallback") == 3.7:
            self.ws.config["ui"]["token"] = None        # static site: no server, no token in the repo
            if self.ws.config["fx"].get("fallback") == 3.7:
                self.ws.config["fx"]["fallback"] = 3.3
            self.ws.save()
        self.now = now or datetime.now(UTC)
        self.http = http or HttpClient(cache_dir=os.path.join(self.ws.home, "cache"))
        self.provider = provider or build_chain(self.ws.config["providers"], self.http)
        ua = os.environ.get("SEC_USER_AGENT") or self.ws.config["news"].get("sec_user_agent") or \
            "TradingLab research tradinglab@users.noreply.github.com"
        self.news = NewsEngine(EdgarClient(self.http, ua), RssClient(self.http, self.ws.config["news"].get("rss")),
                               FinnhubClient(http=self.http), cache_dir=os.path.join(self.ws.home, "news"))

    def universe(self, mode):
        """Use dynamically screened symbols; never substitute a static trading list."""
        if mode == "day":
            from .core.io import read_json
            doc = read_json(os.path.join(self.ws.home, "day_universe.json")) or {}
            if not self._fresh_universe(doc, 4):
                return []
            eligible = set(self.whole_market())
            return list(dict.fromkeys(s for s in (doc.get("symbols") or [])
                                      if s in eligible))
        return self.whole_market()

    def paper_universe(self, mode):
        """Paper entry candidates follow the same dynamic universe."""
        return self.universe(mode)

    def _fresh_universe(self, doc, max_days):
        try:
            updated = datetime.fromisoformat(doc["updated"])
            age = (self.now - updated).total_seconds()
            return 0 <= age <= max_days * 86400
        except (KeyError, TypeError, ValueError):
            return False

    # ---------------------------------------------------------------- beyond the S&P 500
    WHOLE_MARKET_CAP = 1500

    def watchlist(self):
        """Stocks the owner asked to follow no matter what (config 'watchlist'); shown with risk warnings."""
        wl = self.ws.config.get("watchlist")
        return [s.upper() for s in (wl if wl is not None else DEFAULT_WATCHLIST)]

    def whole_market(self):
        """Most liquid US common stocks outside the S&P 500 list (weekly screen, lab/universe_all.json)."""
        from .core.io import read_json
        doc = read_json(os.path.join(self.ws.home, "universe_all.json")) or {}
        if not self._fresh_universe(doc, 8):
            return []
        rows = sorted((doc.get("symbols") or {}).items(), key=lambda kv: -kv[1].get("dv", 0))
        return [k for k, _ in rows]

    def build_universe(self) -> dict:
        """Weekly: every NASDAQ/NYSE common stock -> liquidity screen -> lab/universe_all.json (+ names)."""
        from .core.io import write_json
        from .data.market_universe import fetch_directory, liquidity_screen
        from . import swing_fetch
        names=fetch_directory(self.http,now=self.now)
        end=self.now.astimezone(cal.ET).date()
        expected=swing_fetch.completed_session(self.now)
        keep,stats=liquidity_screen(self.provider,sorted(names),end,log=_log,
                                    expected_session=expected,return_stats=True)
        write_json(os.path.join(self.ws.home,"universe_attempt.json"),
                   dict(updated=self.now.isoformat(),**stats),indent=None)
        # Do not replace the prior measured ranking with an incomplete vendor response.
        if not keep or stats["coverage_pct"]<95.0:
            raise RuntimeError(f"whole-market screen incomplete: {stats['evaluated']}/{stats['requested']} evaluated")
        for k in keep:
            keep[k]["name"]=names.get(k)
        write_json(os.path.join(self.ws.home,"universe_all.json"),
                   dict(updated=self.now.isoformat(),listed=len(names),rule="price >= $1 and median 20-day $volume >= $2M",
                        symbols=keep,coverage=stats),indent=None)
        return dict(listed=len(names),tradable=len(keep),coverage=stats)

    def _pick_day_universe(self, daily, n: int = 250, requested_symbols=None):
        """Top-n using actual completed-session turnover; tolerate at most 2% missing fetches."""
        from .core.io import write_json
        from . import swing_fetch
        import math
        finished = swing_fetch.completed_session(self.now)
        expected = list(cal.trading_days(finished - timedelta(days=45), finished))[-20:]
        daily = daily or {}
        requested = set(requested_symbols if requested_symbols is not None else daily)
        fetched = requested.intersection(daily)
        missing = sorted(requested - fetched)
        adv = {}
        for sym in sorted(fetched):
            s = daily[sym]
            b = [x for x in s.bars if cal.to_et(x.time).date() <= finished][-20:]
            if (not s.synthetic and len(b) == 20
                    and [cal.to_et(x.time).date() for x in b] == expected
                    and all(math.isfinite(x.close) and x.close > 0 and math.isfinite(x.volume) and x.volume >= 0 for x in b)):
                turnover = sum(x.close * x.volume for x in b) / 20
                if math.isfinite(turnover) and turnover > 0:
                    adv[sym] = turnover
        invalid = sorted(fetched - set(adv))
        coverage = len(fetched) / len(requested) if requested else 0.0
        status = "RANK_READY" if coverage >= .98 and len(adv) >= 60 else "RANK_BLOCKED"
        evidence = dict(updated=self.now.isoformat(), market_as_of=finished.isoformat(),
                        requested_count=len(requested), fetched_count=len(fetched),
                        fetch_coverage=coverage, missing_symbols=missing,
                        invalid_history_symbols=invalid, eligible_history=len(adv), status=status)
        # Failed refresh is visible but never overwrites a prior valid ranking.
        write_json(os.path.join(self.ws.home, "day_universe_coverage.json"), evidence)
        if status != "RANK_READY":
            return None
        top = [k for k, _ in sorted(adv.items(), key=lambda kv: (-kv[1], kv[0]))][:n]
        for etf in ("SPY", "QQQ", "IWM", "SMH"):
            if etf in adv and etf not in top:
                top.append(etf)
        from .strategylab import forward_universe
        roster = dict(evidence, rule=f"top {n} by 20 completed sessions of dollar volume",
                      symbols=top, universe_size=len(requested), adv={k: round(adv[k]) for k in top})
        write_json(os.path.join(self.ws.home, "day_universe.json"), roster)
        next_day = cal.next_trading_day(finished)
        forward_universe.freeze(self.ws.home, next_day, self.now, roster)
        return top

    def alerts(self):
        return hub_from_config(self.ws.config, os.path.join(self.ws.home, "alerts.log"),
                               os.path.join(self.ws.home, "alerts_sent.json"), self.http)

    # ------------------------------------------------------------------ jobs
    def session_state(self) -> str:
        et = self.now.astimezone(cal.ET)
        s = cal.session(et.date())
        if not s:
            return "closed_day"
        if et < s[0]:
            return "pre"
        if et <= s[1] + timedelta(minutes=10):
            return "open"
        return "post"

    def run(self, mode: str) -> dict:
        """Run one job; record health (shown in the app) and alert loudly on failure."""
        from .core.io import read_json, write_json
        hp = os.path.join(self.ws.home, "health.json")
        health = read_json(hp, {}) or {}
        h = health.setdefault(mode, {})
        try:
            out = self._run(mode)
            if mode != "day" or out.get("scan_status") == "complete":
                h.update(last_ok=self.now.isoformat(), error=None, fails=0)
            if "scan_status" in out:
                h.update(scan_status=out["scan_status"], last_scan_attempt=self.now.isoformat())
                if out.get("market_as_of"):
                    h.update(last_core_ok=self.now.isoformat(), scan_market_as_of=out["market_as_of"],
                             enrichment_status=out["enrichment_status"], error=None, fails=0)
                elif out["scan_status"] == "empty":
                    h["consecutive_empty_scans"] = (h.get("consecutive_empty_scans") or 0) + 1
                if out.get("market_as_of"):
                    h["consecutive_empty_scans"] = 0
            h.update(session=out.get("session"), fetch_errors=out.get("fetch_errors", 0),
                     stale=out.get("stale", []))
            write_json(hp, health, indent=1)
            return out
        except Exception as e:
            h.update(last_error=self.now.isoformat(), error=f"{type(e).__name__}: {str(e)[:300]}",
                     fails=h.get("fails", 0) + 1)
            write_json(hp, health, indent=1)
            try:
                self.alerts().notify("halt", "Trading Lab — תקלה בהרצה",
                                     f"הרצת {'סווינג' if mode == 'swing' else 'יומי'} נכשלה: {type(e).__name__}. "
                                     f"המערכת תנסה שוב בהרצה הבאה.", key=f"fail-{mode}-{self.now:%Y%m%d%H}")
            except Exception:
                pass
            raise

    def _run(self, mode: str) -> dict:
        """Update the paper book with new bars, scan, fetch news for the top ideas, alert."""
        state = self.session_state()
        out = dict(mode=mode, session=state, time=self.now.isoformat())
        if mode == "day" and state not in ("open", "post"):
            _log(f"market {state}: nothing to do for day mode")
            return out
        book = PaperBook(self.ws, mode)
        book.http = self.http
        hub = self.alerts()
        eligible = self.paper_universe(mode)
        if not eligible:
            out["universe_unavailable"] = True
            _log(f"{mode}: dynamic entry universe unavailable; no new entries")
            hub.notify("data_warning", "Trading Lab — dynamic universe unavailable",
                       f"{mode}: no new entries; existing positions remain monitored.",
                       key=f"universe-{mode}-{self.now:%Y%m%d%H}")
            if not book.exists:
                return out
        if not book.exists:
            _log(f"creating {mode} paper book (warm-up on real data)…")
            book.create(self.provider, eligible, now=self.now, log=_log)
            hub.notify("start", "Trading Lab", f"תיק נייר {'סווינג' if mode == 'swing' else 'יומי'} נפתח: ₪{self.ws.config['start_ils']:,} וירטואליים",
                       key=f"created-{mode}")
        else:
            book.load()
            book.http = self.http
            r = book.step(self.provider, now=self.now, alerts=hub, log=_log, universe=eligible)
            out["bars"] = r["bars"]
            out["fetch_errors"] = len(book.meta.get("last_fetch_errors", {}))
            out["stale"] = book.meta.get("stale_symbols", [])
            n_sym = max(1, len(book.engine.state))
            if out["fetch_errors"] > 0.3 * n_sym:
                hub.notify("data_warning", "Trading Lab — בעיית נתונים",
                           f"{out['fetch_errors']} מתוך {n_sym} מניות לא התקבלו מספק הנתונים בהרצה האחרונה.",
                           key=f"fetchfail-{mode}-{self.now:%Y%m%d%H}")
        _log(f"{mode} phase: paper done; scan starting")
        out["scan"] = self.scan(mode, hub)
        if mode == "day":
            out.update(scan_status=self.last_scan_status, market_as_of=self.last_scan_market_as_of,
                       enrichment_status=self.last_enrichment_status)
        if mode == "swing" and state == "post":          # trading days only (weekends sent a "+₪0" summary)
            self.daily_summary(hub)
            et_day = self.now.astimezone(cal.ET).date()
            if cal.next_trading_day(et_day).isocalendar()[1] != et_day.isocalendar()[1]:   # last trading day of the week
                self.weekly_summary(hub)
        return out

    def scan(self, mode: str, hub=None) -> int:
        if mode == "swing":
            with self.http.with_deadline(time.monotonic() + SWING_SCAN_SEC):
                return self._scan(mode, hub)
        if mode != "day":
            return self._scan(mode, hub)
        self.last_scan_market_as_of = None
        self.last_enrichment_status = None
        with self.http.with_deadline(time.monotonic() + SCAN_FETCH_SEC + 65):
            return self._scan(mode, hub)

    def _scan(self, mode: str, hub=None) -> int:
        started = time.monotonic()
        def phase(name):
            _log(f"{mode} phase: {name} ({time.monotonic() - started:.1f}s)")

        ev = load_evidence(os.path.join(self.ws.home, f"evidence_{mode}.json"))
        rk = self.ws.risk(mode)
        news_dir = os.path.join(self.ws.home, "news")
        from .news.analyzer import load_cached

        def news_fn(sym):
            r = load_cached(news_dir, sym)
            return r.__dict__ if r else None
        from .paper import completed
        syms = self.universe(mode)
        eq_usd = self.ws.config["start_ils"] / self.ws.config["fx"].get("fallback", 3.3)
        b = PaperBook(self.ws, mode)
        if b.exists:
            try:
                pf = b.load().engine.portfolio
                eq_usd = pf.equity_usd() if pf else eq_usd
            except Exception:
                pass
        # signals: the whole liquid market from $1 and $2M/day (small caps get a risk warning);
        # the automatic paper books keep their own stricter risk rules (min price, liquidity).
        flt = ScanFilters(min_price=1.0, min_avg_dollar_volume=2e6 if mode == "swing" else 5e6)
        sc = Scanner(self.provider, syms, flt, ev, news_fn,
                     equity_usd=eq_usd, risk_pct=rk.risk_per_trade_pct, log=_log)
        session_date = self.now.astimezone(cal.ET).date()
        daily, intra = {}, {}
        sc.errors = {}
        if mode == "swing":
            from . import swing_fetch
            resume_path = os.path.join(self.ws.home, "cache", "swing-daily-resume.json")
            expected = swing_fetch.completed_session(self.now)
            if hasattr(self.provider, "hint"):
                self.provider.hint(syms)
            resume_context = swing_fetch.cache_context(syms, self.ws.config["providers"], self.provider)
            daily = swing_fetch.load_resume(resume_path, syms, expected, resume_context)
            pending = [sym for sym in syms if sym not in daily]
            phase(f"daily fetch starting ({len(pending)} remaining; {len(daily)} cached)")
            fetch_deadline = time.monotonic() + SWING_FETCH_SEC
            with self.http.with_deadline(fetch_deadline):
                fetched = sc.fetch_daily(session_date, deadline=fetch_deadline, symbols=pending)
            for sym, series in fetched.items():
                series = completed(series, self.now)
                if swing_fetch.valid_series(sym, series, expected):
                    daily[sym] = series
                else:
                    sc.errors[sym] = "latest completed daily bar unavailable"
            capped = sum("deadline" in str(e).lower() or "scan time cap" in str(e).lower()
                         for e in sc.errors.values())
            coverage = f"{len(daily)}/{len(syms)} fetched, {capped} capped"
            phase(f"daily fetch done ({coverage})")
            # Never advance heartbeat or replace the prior complete scan with a
            # cap-truncated universe (or a largely unavailable feed). In particular,
            # do not rerank day_universe or update portfolio tracking from such a batch.
            if capped or not daily or len(daily) < 0.7 * len(syms):
                swing_fetch.save_resume(resume_path, daily, expected, resume_context)
                raise RuntimeError(f"swing daily fetch incomplete: {coverage}")
            swing_fetch.clear_resume(resume_path)
            phase("swing screening starting")
            res = sc.scan_swing(daily, always=set(self.watchlist()))
            res["coverage_status"] = "complete" if len(daily) == len(syms) else "partial"
            res["market_as_of"] = expected.isoformat()
            if self._pick_day_universe(daily, requested_symbols=syms) is None:
                phase("dynamic rank blocked: see day_universe_coverage.json; retain last dated ranking")
            phase("swing screening done")
        else:
            from .core.parallel import pmap
            try:                                       # what is moving today across the WHOLE market
                from .data.market_universe import movers
                with self.http.with_deadline(time.monotonic() + 15):
                    mv = movers(self.http, cap=80)
                from .core.io import write_json
                write_json(os.path.join(self.ws.home, "market", "movers.json"), dict(updated=self.now.isoformat(), movers=mv))
                # scan time cap (owner 15.12): the most important names first, so a cut drops the least important
                first = list(self.watchlist()) + [m["symbol"] for m in mv]
                from .core.io import read_json as _rj
                ow = _rj(os.path.join(self.ws.home, "market", "open_watch.json")) or {}
                if ow.get("for") == self.now.astimezone(cal.ET).date().isoformat():   # pre/after-hours movers
                    first += list(ow.get("symbols") or {})
                syms = list(dict.fromkeys(first + list(syms)))
            except Exception as e:
                _log(f"movers failed: {type(e).__name__}: {e}")
            # Scan time cap (owner 15.12; 14.12 a day scan took up to 7.9 min and the next 5-minute candles were
            # skipped): symbols not fetched by the deadline are left out of THIS scan (logged, counted as fetch
            # errors) instead of the whole scan running past the next candle. The paper book's own fetch is not cut.
            try:                                       # open radar trades are followed first of all
                from . import tracking as _tr0
                hot = [r.get("symbol") for r in _tr0.load(self.ws.home, "radar") if r.get("status") != "closed"]
                syms = list(dict.fromkeys([h for h in hot if h] + list(syms)))
            except Exception:
                pass
            budget = float(os.environ.get("TRADINGLAB_SCAN_FETCH_SEC") or SCAN_FETCH_SEC)
            deadline = time.monotonic() + budget
            phase("intraday fetch starting")

            def _fetch(x):
                if time.monotonic() >= deadline:
                    raise ProviderError("scan time cap")
                return completed(self.provider.intraday(x, "5m", 3), self.now)

            sess = cal.session(session_date)
            floor = max(sess[0], min(self.now, sess[1]) - timedelta(minutes=25)) if sess else self.now
            def fresh(series):
                return not series.synthetic and sess and any(
                    floor <= b.time < sess[1] for b in series.bars[-32:])

            with self.http.with_deadline(deadline):
                for sym, (ok, r) in pmap(_fetch, syms, workers=10).items():
                    if ok and fresh(r):
                        # Strip pre/post-market bars from the current regular session.
                        intra[sym] = Series(r.symbol, r.timeframe, [b for b in r.bars
                            if b.time < sess[1]], r.source, r.synthetic, r.adjusted)
                    elif ok:
                        sc.errors[sym] = "no fresh completed regular-session bar"
                    elif isinstance(r, (ProviderError, HttpError)):
                        sc.errors[sym] = ("scan time cap" if ("deadline" in str(r) or "scan time cap" in str(r))
                                          else "intraday data unavailable")
                    else:
                        raise r
            capped = sum(1 for e in sc.errors.values() if "deadline" in str(e) or "scan time cap" in str(e))
            if capped:
                _log(f"scan time cap: {capped} of {len(syms)} symbols left out of this scan ({budget:.0f} s)")
            self.last_scan_capped = capped
            self.last_scan_status = "empty" if not intra else "partial" if sc.errors else "complete"
            phase(f"intraday fetch done ({len(intra)}/{len(syms)} fresh)")
            if not intra:
                return 0  # retain the last valid publication, not a newly dated empty scan
            # A short/stale daily history caused the scanner to fall back to intraday-only metrics
            # and silently bypass the configured liquidity/ATR screens.
            final_daily = (session_date if sess and self.now >= sess[1] + timedelta(minutes=20)
                           else cal.prev_trading_day(session_date))
            def valid_daily(r):
                return (r.timeframe == "1d" and not r.synthetic and len(r.bars) >= 30
                        and cal.to_et(r.bars[-1].time).date() == final_daily
                        and all(cal.to_et(cur.time).date() == cal.next_trading_day(cal.to_et(prev.time).date())
                                for prev, cur in zip(r.bars[-30:-1], r.bars[-29:])))

            def fetch_daily(sym):
                if time.monotonic() >= daily_deadline:
                    raise ProviderError("daily scan time cap")
                return completed(self.provider.daily(sym, session_date - timedelta(days=420), session_date), self.now)
            daily_deadline = time.monotonic() + 35
            if hasattr(self.provider, "hint"):
                self.provider.hint(list(intra))
            with self.http.with_deadline(daily_deadline):
                for sym, (ok, r) in pmap(fetch_daily, intra, workers=10).items():
                    if ok and valid_daily(r):
                        daily[sym] = r
                    else:
                        sc.errors[sym] = "daily context unavailable"
            if sc.errors:
                self.last_scan_status = "partial"
            phase(f"daily context done ({len(daily)}/{len(intra)})")
            scored = {sym: r for sym, r in intra.items() if sym in daily}
            res = sc.scan_day(scored, daily, always=set(self.watchlist()))
            if not daily:
                self.last_scan_status = "empty"
                return 0
            res["scan_status"] = self.last_scan_status
            res["coverage"] = dict(requested=len(syms), fresh=len(intra), daily=len(daily), capped=capped)
            res["market_as_of"] = max(x.bars[-1].time for x in scored.values()).isoformat()
            res["enrichment_status"] = "pending"
            if not self._save_day_checkpoint(res):
                self.last_scan_status = "superseded"
                phase("candidate older or lower coverage than published core; left current scan untouched")
                return 0
            self.last_scan_market_as_of = res["market_as_of"]
            phase("core scan checkpoint saved; enrichment starting")
            self._enrich_day(res, daily, intra, hub, news_fn)
            self.last_enrichment_status = res["enrichment_status"]
            return len(res["opportunities"])
        self._snapshot(daily, intra if mode == "day" else None)
        if mode == "day":
            self._arm(intra, daily)
        self._ai(mode, res, daily if mode == "swing" else intra)
        for o in res["opportunities"][:8]:          # news only for the top ideas (rate limits)
            try:
                rep = self.news.report(o["symbol"], self.now)
                o["news_level"], o["news_summary"], o["earnings_date"] = rep.risk_level, rep.summary_he, rep.earnings_date
            except Exception as e:  # news is optional
                o["news_summary"] = f"שגיאת חדשות: {e}"
        try:                                          # live context: earnings / macro calendar, today's news
            from . import context
            ctx = context.load(self.ws.home)
            if not ctx or ctx.get("day") != self.now.astimezone(cal.ET).date().isoformat() or \
                    (self.now - datetime.fromisoformat(ctx["updated"])).total_seconds() > 3 * 3600:
                ctx = context.refresh(self.http, self.ws.home, self.now)
            context.apply(res["opportunities"], mode, ctx, news_fn, self.now)
        except Exception as e:
            _log(f"live context failed: {type(e).__name__}: {e}")
        try:                                          # analyst forecasts & earnings record for the top ideas
            from . import forecasts
            got = forecasts.apply(res["opportunities"], self.http)
            if mode == "swing":                        # and for what the momentum book holds
                mb = _read(os.path.join(self.ws.home, "momentum_book.json")) or {}
                for sym, h in list((mb.get("holdings") or {}).items())[:20]:
                    if sym not in got:
                        got[sym] = forecasts.analyze(forecasts.fetch(self.http, sym), h.get("last"))
            forecasts.save(self.ws.home, got, self.now)
        except Exception as e:
            _log(f"forecasts failed: {type(e).__name__}: {e}")
        save_scan(res, os.path.join(self.ws.home, "scans", f"latest_{mode}.json"))
        try:                                          # live track record of every published signal
            from . import tracking
            tracking.record(self.ws.home, mode, res["opportunities"], self.now)
            tracking.update(self.ws.home, mode, daily if mode == "swing" else intra, self.now)
            if mode == "swing":
                from .data.universe import sector
                try:                                    # monthly momentum book (whole liquid market)
                    from . import momentum
                    momentum.update(self.ws.home, daily, self.now)
                except Exception as e:
                    _log(f"momentum book failed: {type(e).__name__}: {e}")
                try:                                    # combined book: half momentum, half calm S&P 500 stocks
                    from . import combined
                    from .data.universe import SP500
                    combined.update(self.ws.home, daily, SP500, self.now)
                except Exception as e:
                    _log(f"combined book failed: {type(e).__name__}: {e}")
                br = tracking.breadth(daily, sector)
                if br:
                    from . import ai_market
                    br["anomalies"] = ai_market.anomalies(daily, sector)
                    rg = _read(os.path.join(self.ws.home, "ai_regimes.json"))
                    if rg and daily.get("SPY"):
                        br["regime"] = ai_market.classify(rg, daily["SPY"].bars)
                    from .core.io import write_json
                    write_json(os.path.join(self.ws.home, "breadth.json"), dict(updated=self.now.isoformat(), **br))
        except Exception as e:
            _log(f"tracking failed: {type(e).__name__}: {e}")
        _log(f"scan {mode}: {res['passed']}/{res['fetched']} passed, {len(res['opportunities'])} opportunities, "
             f"{len(res['errors'])} data errors")
        if hub and res["opportunities"]:
            top = res["opportunities"][:5]
            body = "\n".join(f"{o['symbol']} · {o['strategy_he']} · ציון {o['score']} · {'הוכח' if o['proven'] else 'לא הוכח'}"
                             for o in top)
            hub.notify("scan", f"הזדמנויות {'סווינג' if mode == 'swing' else 'יומי'} ({len(res['opportunities'])})", body,
                       key=f"scan-{mode}-{res['opportunities'][0]['signal_time']}-{len(res['opportunities'])}")
        return len(res["opportunities"])

    def _save_day_checkpoint(self, res: dict) -> bool:
        """Publish only a non-regressing market watermark, atomically across local writers."""
        from .core.io import locked, read_json
        path = os.path.join(self.ws.home, "scans", "latest_day.json")
        with locked(path):
            old = read_json(path, {}) or {}
            try:
                old_time = datetime.fromisoformat(old["market_as_of"])
                if old_time.utcoffset() is None or old_time > self.now:
                    old_time = None
            except (KeyError, TypeError, ValueError):
                old_time = None
            new_time = datetime.fromisoformat(res["market_as_of"])
            if old_time and new_time < old_time:
                return False
            if old_time == new_time:
                def coverage(doc):
                    scored = (doc.get("coverage") or {}).get("daily", doc.get("fetched", 0))
                    return (scored or 0, doc.get("scan_status") == "complete")
                if coverage(res) < coverage(old):
                    return False
                if old.get("created"):
                    res["created"] = old["created"]
            save_scan(res, path)
        return True

    def _enrich_day(self, res: dict, daily: dict, intra: dict, hub, news_fn) -> None:
        """Bound optional stages independently of the scored core; retain cached fields on failure."""
        from . import context, forecasts, tracking
        deadline = time.monotonic() + DAY_ENRICH_SEC
        incomplete = []

        def stage(name, action):
            if time.monotonic() >= deadline:
                incomplete.append(name)
                return
            try:
                action()
            except Exception as exc:
                incomplete.append(name)
                _log(f"day enrichment {name} failed: {type(exc).__name__}")

        def radar_tracking():
            if any(r.get("status") != "closed" for r in tracking.load(self.ws.home, "radar")):
                tracking.update(self.ws.home, "radar", intra, self.now)

        def update_news():
            for o in res["opportunities"][:8]:
                if time.monotonic() >= deadline:
                    raise TimeoutError("news budget exhausted")
                rep = self.news.report(o["symbol"], self.now)
                o.update(news_level=rep.risk_level, news_summary=rep.summary_he, earnings_date=rep.earnings_date)

        def update_context():
            ctx = context.load(self.ws.home)
            if not ctx or ctx.get("day") != self.now.astimezone(cal.ET).date().isoformat() or \
                    (self.now - datetime.fromisoformat(ctx["updated"])).total_seconds() > 3 * 3600:
                ctx = context.refresh(self.http, self.ws.home, self.now)
            context.apply(res["opportunities"], "day", ctx, news_fn, self.now)

        def record_signals():
            tracking.record(self.ws.home, "day", res["opportunities"], self.now)
            tracking.update(self.ws.home, "day", intra, self.now)

        def notify():
            if not hub or not res["opportunities"]:
                return
            top = res["opportunities"][:5]
            body = "\n".join(f"{o['symbol']} · {o['strategy_he']} · ציון {o['score']} · "
                             f"{'הוכח' if o['proven'] else 'לא הוכח'}" for o in top)
            hub.notify("scan", f"הזדמנויות יומי ({len(res['opportunities'])})", body,
                       key=f"scan-day-{top[0]['signal_time']}-{len(res['opportunities'])}")

        with self.http.with_deadline(deadline):
            stage("charts", lambda: self._snapshot(daily, intra))
            stage("levels", lambda: self._arm(intra, daily))
            stage("radar", radar_tracking)
            stage("ai", lambda: self._ai("day", res, intra))
            stage("tracking", record_signals)
            if res["opportunities"]:
                stage("news", update_news)
                stage("context", update_context)
                stage("alerts", notify)
                stage("forecasts", lambda: forecasts.save(self.ws.home, forecasts.apply(res["opportunities"], self.http),
                                                          self.now))
            stage("surges", lambda: self._surges(intra, hub, daily=daily))
        res["enrichment_status"] = "partial" if incomplete else "complete"
        res["enrichment_incomplete"] = incomplete
        self._save_day_checkpoint(res)
        _log(f"scan day: {res['passed']}/{res['fetched']} passed, {len(res['opportunities'])} opportunities, "
             f"{len(res['errors'])} data errors, enrichment {res['enrichment_status']}")

    def _surges(self, intra, hub, daily=None):
        """Volume surges among today's whole-market movers + watchlist: alert, publish, track outcomes."""
        from datetime import timedelta as _td

        from . import surge, tracking
        from .core.io import read_json, write_json
        md = os.path.join(self.ws.home, "market")
        mv = {m["symbol"]: m for m in (read_json(os.path.join(md, "movers.json")) or {}).get("movers", [])}
        cands = [s for s in dict.fromkeys(list(mv) + self.watchlist()) if s in intra and intra[s].bars]
        today = self.now.astimezone(cal.ET).date()
        found, daily_cache = [], {}
        for sym in cands:
            bars = [b for b in intra[sym].bars if cal.to_et(b.time).date() == cal.to_et(intra[sym].bars[-1].time).date()]
            if not bars:
                continue
            if daily is not None:
                d = daily.get(sym)
                if d is None:
                    continue
            else:
                try:
                    d = self.provider.daily(sym, today - _td(days=120), today)
                except Exception:
                    continue
            day0 = cal.to_et(bars[0].time).date()
            hist = [b for b in d.bars if cal.to_et(b.time).date() < day0]
            daily_cache[sym] = d
            price = bars[-1].close
            dv = sum(b.close * b.volume for b in bars)
            chg = 100 * (price / hist[-1].close - 1) if hist else None
            s = surge.evaluate(sym, hist, price, dv, chg, today_low=min(b.low for b in bars))
            if not s:
                continue
            try:
                rep = self.news.report(sym, self.now)
                s["has_news"] = bool([h for h in rep.headlines if h.get("time", "") >= (self.now - _td(days=3)).isoformat()])
                s["headline"] = rep.headlines[0].get("title") if rep.headlines else None
            except Exception:
                s["has_news"] = None
            s["risks"] = surge.risk_notes(s)
            s["time"] = bars[-1].time.isoformat()
            found.append(s)
            if hub:
                hub.notify("signal", "🚀 זינוק מחזור חריג", surge.alert_text(s), key=f"surge-{sym}-{day0}")
        prev = read_json(os.path.join(md, "surges.json")) or {}
        keep = [x for x in prev.get("surges", []) if x.get("day") and x["symbol"] not in {f["symbol"] for f in found}]
        allx = sorted(found + keep, key=lambda x: x.get("time", ""), reverse=True)[:30]
        write_json(os.path.join(md, "surges.json"), dict(updated=self.now.isoformat(), surges=allx))
        if found:
            tracking.record(self.ws.home, "surge", [surge.as_opportunity(s, s["time"]) for s in found], self.now)
        open_syms = {r["symbol"] for r in tracking.load(self.ws.home, "surge") if r.get("status") != "closed"}
        for sym in open_syms - set(daily_cache):
            if daily is not None:
                if sym in daily:
                    daily_cache[sym] = daily[sym]
                continue
            try:
                daily_cache[sym] = self.provider.daily(sym, today - _td(days=60), today)
            except Exception:
                pass
        if open_syms:
            from .paper import completed
            tracking.update(self.ws.home, "surge", {k: completed(v, self.now) for k, v in daily_cache.items()}, self.now)
        return found

    def _ai(self, mode, res, series):
        """AI probability for every opportunity; re-ranks only when the model proved itself out-of-sample."""
        from . import ml
        doc = ml.load(self.ws.home, mode)
        if not doc or not doc.get("model"):
            return
        spy = getattr(series.get("SPY"), "bars", None)
        base = doc.get("base_rate") or 0.5
        for o in res["opportunities"]:
            s = series.get(o["symbol"])
            try:
                r = ml.evaluate(doc, s.bars if s else None, o["strategy"], spy)
            except Exception:
                r = None
            if r is None:
                continue
            p = r["prob"]
            o["ai_prob"], o["ai_active"], o["ai_analogs"] = round(p, 3), bool(doc.get("active")), r["analogs"]
            if doc.get("active"):
                o["score"] = round(max(0.0, min(100.0, o["score"] + 60 * (p - base))), 1)
        if doc.get("active"):
            res["opportunities"].sort(key=lambda o: -o["score"])

    def _snapshot(self, daily, intra):
        """Price data for the app's charts (not committed; merged with the previous site at publish)."""
        d = os.path.join(self.ws.home, "market")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "daily.json")
        bars = (_read(path) or {}).get("bars") or {}
        for sym, s in (daily or {}).items():
            if s.bars:
                bars[sym] = [[cal.to_et(b.time).date().isoformat(), round(b.open, 4), round(b.high, 4), round(b.low, 4),
                              round(b.close, 4), int(b.volume)] for b in s.bars[-160:]]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(updated=self.now.isoformat(), bars=bars), f)
        if intra:
            old = _read(os.path.join(d, "intraday.json")) or {}
            last_day = self.now.astimezone(cal.ET).date()
            out = dict(old.get("bars") or {}) if old.get("day") == last_day.isoformat() else {}
            for sym, s in intra.items():
                if not s.bars or cal.to_et(s.bars[-1].time).date() != last_day:
                    continue
                out[sym] = [[cal.to_et(b.time).strftime("%H:%M"), round(b.open, 4), round(b.high, 4), round(b.low, 4),
                             round(b.close, 4), int(b.volume)] for b in s.bars if cal.to_et(b.time).date() == last_day]
            with open(os.path.join(d, "intraday.json"), "w", encoding="utf-8") as f:
                json.dump(dict(updated=self.now.isoformat(),
                               day=last_day.isoformat() if last_day else None, bars=out), f)

    # ------------------------------------------------------------------ fast watch (every ~60s)
    def _arm(self, intra, daily=None):
        """Levels worth watching between bar closes (breakout radar): high of day, opening range, VWAP, ATR,
        previous close and normal daily volume."""
        from .radar import arm_levels
        armed = {}
        for sym, s in (intra or {}).items():
            if not s.bars:
                continue
            day = cal.to_et(s.bars[-1].time).date()
            today = [b for b in s.bars if cal.to_et(b.time).date() == day]
            d = getattr((daily or {}).get(sym), "bars", None) or []
            if not d:                                   # today's whole-market movers: fetch (cached) history
                try:
                    d = self.provider.daily(sym, day - timedelta(days=45), day).bars
                except Exception:
                    d = []
            prior = [b for b in d if cal.to_et(b.time).date() < day]
            prev_close = prior[-1].close if prior else None
            vols = sorted(b.volume for b in prior[-20:])
            adv = (vols[len(vols) // 2] if len(vols) % 2 else (vols[len(vols) // 2 - 1] + vols[len(vols) // 2]) / 2) if vols else None
            lv = arm_levels(today, prev_close, adv)
            if lv:
                armed[sym] = dict(day=day.isoformat(), **lv)
        from .core.io import write_json
        write_json(os.path.join(self.ws.home, "market", "armed.json"), dict(updated=self.now.isoformat(), levels=armed))

    def _fast_arm(self, armed: dict, max_new: int = 10) -> dict:
        """Between the 5-minute scans, pick up stocks that just started moving (Yahoo movers, cached 2 min) and arm
        them right away, so their breakout is caught at the break and not minutes later."""
        from .core.io import write_json
        from .data.market_universe import movers
        from .radar import arm_levels
        day = self.now.astimezone(cal.ET).date()
        # Yesterday's levels do not mean the symbol is armed for today's opening.
        armed = {sym: levels for sym, levels in armed.items() if levels.get("day") == day.isoformat()}
        new = list(dict.fromkeys(m["symbol"] for m in movers(self.http) if m["symbol"] not in armed))[:max_new]
        if not new:
            return armed
        for sym in new:
            try:
                bars = self.provider.intraday(sym, "5m", 2).bars
                today = [b for b in bars if cal.to_et(b.time).date() == day]
                d = self.provider.daily(sym, day - timedelta(days=45), day).bars
            except Exception:
                continue
            prior = [b for b in d if cal.to_et(b.time).date() < day]
            vols = sorted(b.volume for b in prior[-20:])
            adv = vols[len(vols) // 2] if vols else None
            lv = arm_levels(today, prior[-1].close if prior else None, adv)
            if lv:
                armed[sym] = dict(day=day.isoformat(), fast=True, **lv)
        write_json(os.path.join(self.ws.home, "market", "armed.json"), dict(updated=self.now.isoformat(), levels=armed))
        return armed

    def _mark_robot_fx(self, bot, quote=None):
        """Use an actual observed USD/ILS quote or the newest genuine paper book rate.
        Keep the timestamp/source and carry a known mark forward if a source is unavailable.
        The configured fallback is not falsely labelled a market observation.
        """
        from .core.io import read_json
        if quote:
            at = quote.get("time")
            if isinstance(at, datetime) and at.tzinfo is not None and timedelta(0) <= self.now - at <= timedelta(days=3):
                if bot.valid_fx(quote.get("price")):
                    bot.set_fx_mark(quote["price"], at, "yahoo USD/ILS quote")
                    return bot.valuation_fx(self.ws.config["fx"].get("fallback", 3.3))
        for mode in ("day", "swing"):
            st = read_json(os.path.join(self.ws.home, "paper", mode, "status.json")) or {}
            portfolio = st.get("portfolio") or {}
            if portfolio.get("fx_source") != "bank-of-israel":
                continue
            try:
                at = datetime.fromisoformat(st["last_step"])
                if at.tzinfo is not None and timedelta(0) <= self.now - at <= timedelta(days=3):
                    # last_step is the valuation observation, not the underlying FX quote timestamp.
                    bot.set_fx_mark(portfolio.get("fx_rate"), at, "bank-of-israel paper valuation")
            except (KeyError, TypeError, ValueError):
                continue
        return bot.valuation_fx(self.ws.config["fx"].get("fallback", 3.3))

    def watch(self) -> dict:
        """1-minute check between full scans: stop/target hits on the auto portfolios and live breakouts
        above armed levels. Alerts immediately; the full strategy check still happens at the bar close."""
        from .core.io import read_json, write_json
        from .data.providers import YahooProvider
        if self.session_state() != "open":
            return dict(skipped="market closed")
        armed = (read_json(os.path.join(self.ws.home, "market", "armed.json")) or {}).get("levels") or {}
        try:                                                   # fast arming: new whole-market movers within a minute
            armed = self._fast_arm(armed)
        except Exception as e:
            _log(f"fast arm failed: {type(e).__name__}: {e}")
        positions = []
        for mode in ("day", "swing"):
            st = read_json(os.path.join(self.ws.home, "paper", mode, "status.json")) or {}
            for p in (st.get("portfolio") or {}).get("positions") or []:
                positions.append((mode, p))
        wl = self.watchlist()
        from . import radar
        from .robot import Robot, exit_alert as robot_exit_alert
        bot = Robot(self.ws.home, self.ws.kill_switch)
        syms = sorted(set(armed) | {p["symbol"] for _, p in positions} | set(wl) | set(bot.s["positions"]))
        if not syms:
            return dict(watched=0)
        yp = next((p for p in getattr(self.provider, "providers", [self.provider]) if isinstance(p, YahooProvider)), None)
        prices = yp.spark(syms + ["ILS=X"]) if yp else {}
        fx_rate = self._mark_robot_fx(bot, prices.pop("ILS=X", None))
        hub, sent = self.alerts(), 0
        closed = bot.manage({k: v["price"] for k, v in prices.items() if v}, self.now, quotes=prices)
        if closed:
            bot.save(self.now)  # commit paper state before emitting exit alerts: reruns cannot sell twice
        for t in closed:   # robot exits first
            a, b = robot_exit_alert(t)
            sent += hub.notify("exit", a, b, key=f"robot-exit-{t['symbol']}-{t['opened']}", priority=4,
                               extras=radar.alert_extras(t["symbol"]), phone=True)
        et = self.now.astimezone(cal.ET)
        sess = cal.session(et.date())
        mins = (et - sess[0]).total_seconds() / 60 if sess else 0
        day = et.date().isoformat()
        for mode, p in positions:
            q = prices.get(p["symbol"])
            if not q:
                continue
            if p.get("stop") and q["price"] <= p["stop"]:
                sent += hub.notify("exit", f"⚠️ {p['symbol']} ירדה לסטופ", f"מחיר {q['price']:.2f} ≤ סטופ {p['stop']:.2f} · "
                                   f"התיק האוטומטי ({'יומי' if mode == 'day' else 'סווינג'}) ייצא בבר הבא",
                                   key=f"w-stop-{mode}-{p['symbol']}-{p.get('opened')}")
            elif p.get("target") and q["price"] >= p["target"]:
                sent += hub.notify("exit", f"🎯 {p['symbol']} הגיעה ליעד", f"מחיר {q['price']:.2f} ≥ יעד {p['target']:.2f}",
                                   key=f"w-tgt-{mode}-{p['symbol']}-{p.get('opened')}")
        breakouts = []
        from . import radar, tracking
        events = []
        # Risk checks use the same current mark as sizing/reporting and run even outside TASE booking.
        for why in bot.check_guards(day, self.now):
            sent += bool(hub.notify("halt", "🛑 Trading Lab — הגנה על הכסף", why,
                                    key=f"guard-{day}-{why}", priority=5, phone=True))
        today_on = radar.day_on([r for r in tracking.load(self.ws.home, "radar") if r.get("strategy") != "radar_nv"],
                                day, self.now.isoformat())
        spy_lv, spy_q = armed.get("SPY"), prices.get("SPY")
        market_weak = (spy_q["price"] < spy_lv["vwap"]) if (spy_lv and spy_q and spy_lv.get("vwap")
                                                             and spy_lv.get("day") == day) else None
        for sym, lv in armed.items():
            q = prices.get(sym)
            if not q or lv.get("day") != day:
                continue
            if sym in ("SPY", "QQQ", "IWM", "DIA"):
                continue
            ev = radar.check(sym, lv, q, mins, market_weak=market_weak, day_on=today_on)
            if not ev:                                 # owner 14.12 ("עזוב את הנפח"): the same breakout without the
                nv = radar.check(sym, lv, q, mins, market_weak=market_weak, day_on=today_on, min_rvol=0)
                if nv and nv["minutes"] <= radar.A_LAST_MINUTE and \
                        (q.get("day_volume") or 0) * q["price"] >= radar.NV_MIN_DOLLARS:   # volume rule, record-only
                    _eq = bot.equity({}, fx_rate)
                    from .robot import RISK_FRACTION, MAX_POSITION_FRACTION
                    nv.update(radar.size(nv["price"], nv["stop"], fx_rate, risk_ils=_eq * RISK_FRACTION,
                                         max_pos_ils=_eq * MAX_POSITION_FRACTION), grade="N", time=self.now.isoformat())
                    events.append(nv)
            if ev:
                _eq = bot.equity({}, fx_rate)              # the alert shows the robot's real size (1/3 cap)
                from .robot import RISK_FRACTION, MAX_POSITION_FRACTION
                ev.update(radar.size(ev["price"], ev["stop"], fx_rate, risk_ils=_eq * RISK_FRACTION,
                                     max_pos_ils=_eq * MAX_POSITION_FRACTION))
                ev.update(time=self.now.isoformat(), **radar.observation_timing(q, self.now))
                events.append(ev)
                breakouts.append(sym)
                # alerts only for A-grade breakouts (the ones the breakouts-only book takes); one per level
                if ev.get("grade") == "A":
                    try:                                  # analysts & earnings record: context for the alert
                        from . import forecasts
                        fa = forecasts.analyze(forecasts.fetch(self.http, sym), ev["price"])
                        ev["forecast"], ev["forecast_summary"] = fa, fa["summary"]
                        forecasts.save(self.ws.home, {sym: fa}, self.now)
                    except Exception as e:
                        _log(f"forecast failed for {sym}: {type(e).__name__}: {e}")
                    # The internal paper book decides; the alert must describe that decision.
                    from .robot import DAILY_ENTRY_CAP_SINCE
                    if day >= DAILY_ENTRY_CAP_SINCE and not bot.fresh_fx_mark(self.now):
                        res = dict(ok=False, reason="שער דולר עדכני לא אומת — מעקב בלבד")
                    else:
                        res = bot.enter(ev, fx_rate, self.now, quote=q)
                    if res["ok"]:
                        bot.save(self.now)  # persist each accepted paper entry before its notification
                        o = res["order"]
                        ev.update(robot=dict(ok=True, shares=o["shares"], price=o["price"]))
                    else:
                        ev.update(robot=dict(ok=False, reason=res["reason"]))
                    title, body = radar.entry_notice(ev, res)
                    sent += hub.notify("signal", title, body, key=f"radar-{sym}-{day}",
                                       priority=5, tags=["zap"], extras=radar.alert_extras(sym), phone=True)
                continue
            if 15 <= mins <= 120 and lv.get("orb_high") and q["price"] > lv["orb_high"] * 1.001:
                breakouts.append(sym)
                mine = sym in wl                      # unproven rule: to the phone only for the owner's own picks
                sent += hub.notify("signal", f"{'👀 ' if mine else '⚡ '}{sym} פורצת את טווח הפתיחה",
                                   f"מחיר {q['price']:.4g} מעל {lv['orb_high']:.4g} · בזמן אמת, לפני סגירת הנר — "
                                   f"השיטה לא הוכחה בבדיקות, למעקב", key=f"w-orb-{sym}-{day}", priority=4 if mine else 2, phone=mine)
            elif mins >= 60 and lv.get("hod") and q["price"] > lv["hod"] * 1.003:
                breakouts.append(sym)
                mine = sym in wl
                sent += hub.notify("signal", f"{'👀 ' if mine else '⚡ '}{sym} בשיא יומי חדש",
                                   f"מחיר {q['price']:.4g} מעל השיא הקודם {lv['hod']:.4g} · בזמן אמת — למעקב",
                                   key=f"w-hod-{sym}-{day}", priority=4 if mine else 2, phone=mine)
        for sym in wl:                                   # the owner's own picks: alert on a big move, whatever the volume
            q = prices.get(sym)
            lv = armed.get(sym) or {}
            pc = (lv.get("prev_close") if lv.get("day") == day else None) or (q or {}).get("prev_close")
            if not q or not pc or mins < 1:
                continue
            chg = 100 * (q["price"] / pc - 1)
            hit = [t for t in WATCHLIST_MOVES if chg >= t]
            if not hit:
                continue
            th = hit[-1]
            rv = None
            if q.get("day_volume") and lv.get("adv"):
                rv = round(q["day_volume"] / (lv["adv"] * radar.expected_volume_fraction(mins)), 2)
            thin = rv is not None and rv < radar.MIN_RVOL
            ev = dict(symbol=sym, price=round(q["price"], 4), level=float(th), change_pct=round(chg, 2), rvol=rv,
                      grade="W", time=self.now.isoformat(), thin=thin, **radar.observation_timing(q, self.now))
            events.append(ev)
            breakouts.append(sym)
            vol_txt = (f"נפח נמוך (פי {rv} מהרגיל לשעה הזו) — תנועה דלילה, לא איתות כניסה" if thin else
                       f"נפח פי {rv} מהרגיל" if rv is not None else "נפח לא ידוע")
            sent += hub.notify("signal", f"👀 {sym} ברשימה שלך: +{chg:.1f}% היום",
                               f"מחיר ${q['price']:.4g} (סגירה קודמת ${pc:.4g}) · {vol_txt}. למעקב.",
                               key=f"wl-{sym}-{day}-{th}", priority=5, tags=["eyes"], phone=True)
        prev = read_json(os.path.join(self.ws.home, "market", "radar.json")) or {}
        new = radar.new_events(events, prev.get("events", []), self.now.isoformat()[:10])
        allev = (new + [e for e in prev.get("events", []) if e.get("time", "")[:10] == self.now.isoformat()[:10]])[:200]
        for e in allev:                                   # live move since detection
            q = prices.get(e["symbol"])
            if q:
                e["now"] = round(q["price"], 4)
                e["since_pct"] = round(100 * (q["price"] / e["price"] - 1), 2)
        write_json(os.path.join(self.ws.home, "market", "radar.json"), dict(updated=self.now.isoformat(), events=allev))
        try:                                                   # robot snapshot for the app
            bot.s["summary"] = bot.summary({k: v["price"] for k, v in prices.items() if v}, fx_rate, self.now)
            bot.s["live"] = {k: prices[k]["price"] for k in bot.s["positions"] if prices.get(k)}
            bot.save(self.now)
        except Exception as e:
            _log(f"robot save failed: {type(e).__name__}: {e}")
        new_trades = [e for e in new if e.get("grade") in ("A", "B", "N")]   # watchlist moves are not trades
        if new_trades:
            tracking.record(self.ws.home, "radar", [radar.as_opportunity(e, e["time"]) for e in new_trades], self.now)
        write_json(os.path.join(self.ws.home, "market", "live.json"),
                   dict(updated=self.now.isoformat(), prices={k: round(v["price"], 4) for k, v in prices.items()},
                        breakouts=breakouts))
        push_live(self.ws.home, prices, breakouts, allev, self.now)
        return dict(watched=len(syms), priced=len(prices), alerts=sent, breakouts=breakouts)

    # ------------------------------------------------------------------ pre-market (2.5h before the open)
    # ---------------------------------------------------------------- extended hours (pre-market / after-hours)
    def _ext_symbols(self, when: str) -> List[str]:
        """Day universe + watchlist + liquid stocks reporting earnings in that window (they move the most)."""
        from . import context
        syms = list(self.universe("day")) + self.watchlist()
        liquid = set(self.whole_market()) | set(self.universe("day"))
        try:
            er = (context.load(self.ws.home) or {}).get("earnings") or {}
            et = self.now.astimezone(cal.ET).date()
            for sym, e in er.items():
                d = date.fromisoformat(e["date"])
                if sym in liquid and ((when == "pre" and d == et and e["when"] != "after") or
                                      (when == "after" and d == et and e["when"] != "pre")):
                    syms.append(sym)
        except Exception as e:
            _log(f"earnings symbols failed: {e}")
        return list(dict.fromkeys(syms))

    def _ext_rows(self, snap: dict, chg_key: str, min_move: float) -> List[dict]:
        from . import context
        er = (context.load(self.ws.home) or {}).get("earnings") or {}
        d0 = self.now.astimezone(cal.ET).date().isoformat()
        rows = []
        for k, v in snap.items():
            dv = v["price"] * v["volume"]
            if abs(v[chg_key]) < min_move or v["volume"] <= 0:
                continue
            e = er.get(k)
            rows.append(dict(symbol=k, price=round(v["price"], 4), chg_pct=v[chg_key], volume=v["volume"],
                             dollar_vol=round(dv), time=v.get("time"),
                             earnings=bool(e and e.get("date") == d0),
                             in_play=abs(v[chg_key]) >= 3 and dv >= 1e6))
        rows.sort(key=lambda x: (-x["in_play"], -abs(x["chg_pct"]) * min(x["dollar_vol"], 5e7)))
        return rows

    def _open_watch(self, rows: List[dict], source: str):
        """In-play names (big move + real volume) are armed by the next session's opening breakout radar."""
        from .core.io import read_json, write_json
        p = os.path.join(self.ws.home, "market", "open_watch.json")
        doc = read_json(p) or {}
        d0 = self.now.astimezone(cal.ET).date()
        day = (d0 if source == "pre" and cal.is_trading_day(d0) else cal.next_trading_day(d0)).isoformat()
        cur = doc.get("symbols") if doc.get("for") == day else {}
        for r in rows:
            if r["in_play"]:
                cur[r["symbol"]] = dict(source=source, chg_pct=r["chg_pct"], earnings=r["earnings"])
        write_json(p, dict(updated=self.now.isoformat(), **{"for": day}, symbols=dict(list(cur.items())[:40])))

    # ---------------------------------------------------------------- Tel Aviv catch-up (Israeli dual listings)
    def tase_morning(self) -> dict:
        """~09:20-09:55 Israel time on weekdays: plan + one phone message with the 'buy below' prices."""
        from zoneinfo import ZoneInfo
        from . import tase
        from .data.providers import YahooProvider
        il = self.now.astimezone(ZoneInfo("Asia/Jerusalem"))
        if il.weekday() > 4 or not (9 * 60 + 15 <= il.hour * 60 + il.minute <= 9 * 60 + 58):
            return dict(skipped="not Tel Aviv pre-open")
        day = il.date().isoformat()
        doc = _read(os.path.join(self.ws.home, "tase.json")) or {}
        if (doc.get("days") or {}).get(day, {}).get("plan"):
            return dict(skipped="already planned")
        yp = next((p for p in getattr(self.provider, "providers", [self.provider]) if isinstance(p, YahooProvider)), None)
        if not yp:
            return dict(skipped="no yahoo provider")
        fxq = yp.spark(["ILS=X"]).get("ILS=X")
        if not fxq:
            return dict(skipped="no fx")
        pairs = None
        if day >= tase.PAIRS_DAILY_SINCE:                  # owner 25.12 "כן, להחליף": no fixed list
            roster = (_read(os.path.join(self.ws.home, "tase_universe.json")) or {}).get("symbols") or []
            pairs = tase.pairs_for_day(self.ws.home, day, yp, roster, il.date() + timedelta(days=1))
        rows = tase.plan(yp, self.now, fxq["price"], pairs=pairs)
        if day >= tase.IMPROVED_SINCE:
            rows = tase.mark_bad(rows, tase.bad_stocks(self.ws.home))
        tase.save_plan(self.ws.home, day, rows, self.now)
        try:                                               # record-only agent: how nervous the market is
            from . import desk
            desk.run_morning(self.ws.home, yp, day)
        except Exception:
            pass
        try:                                               # record-only news agent: each planned stock before the open
            from . import desk
            desk.run_news(self.ws.home, day, self.news.report, rows)
        except Exception:
            pass
        from .robot import Robot
        bot = Robot(self.ws.home, self.ws.kill_switch)
        blocked = None
        if rows:
            self._mark_robot_fx(bot, fxq)
            bot.reserve_tase(day, now=self.now)            # one account: today's Tel Aviv money comes out of the same ₪20,000
            blocked = (bot.s.get("tase_reserved") or {}).get("blocked")
            bot.save(self.now)
        a = tase.morning_alert(rows, day)
        if blocked:                                        # a money guard is on: the plan is shown, nothing is traded
            a = (a[0], a[1] + f"\n🛑 הרובוט לא נכנס היום: {blocked}")
        try:                                               # Tel Aviv indices at yesterday's close (record + one line)
            from . import ta_index
            snap = ta_index.snapshot(yp, il.date() - timedelta(days=1))
            ta_index.save(self.ws.home, "morning", snap, self.now)
            tase.save_market(self.ws.home, day, "market_morning", snap)
            ln = ta_index.line_he(snap)
            if ln:
                a = (a[0], a[1] + "\n" + ln.replace("מדדים:", "מדדים אתמול:", 1))
        except Exception:
            pass
        sent = self.alerts().notify("summary", a[0], a[1], key=f"tase-{day}", priority=4, phone=True,
                                    extras=dict(click="https://shamirabramov.github.io/Trading-lab/"))
        return dict(planned=len(rows), sent=bool(sent))

    def tase_live(self) -> dict:
        """Tel Aviv session, 10:00-17:30 Israel time: which planned stocks really opened in a gap -> the robot's
        trades, a phone alert for each new one, and the live price / P&L for the app (open positions)."""
        from zoneinfo import ZoneInfo
        from . import manager, tase
        from .data.providers import YahooProvider
        from .robot import Robot
        il = self.now.astimezone(ZoneInfo("Asia/Jerusalem"))
        if il.weekday() > 4 or not (10 * 60 + 2 <= il.hour * 60 + il.minute <= 17 * 60 + 35):
            return dict(skipped="Tel Aviv closed")
        day = il.date().isoformat()
        doc = _read(os.path.join(self.ws.home, "tase.json")) or {}
        dd = (doc.get("days") or {}).get(day) or {}
        if not dd.get("plan") or dd.get("evaluated_at"):
            return dict(skipped="no plan / already scored")
        yp = next((p for p in getattr(self.provider, "providers", [self.provider]) if isinstance(p, YahooProvider)), None)
        if not yp:
            return dict(skipped="no yahoo provider")
        bot = Robot(self.ws.home, self.ws.kill_switch)
        res = bot.s.get("tase_reserved") or {}
        budget = res["ils"] if res.get("day") == day else (0.0 if bot.guard(self.now, day) else bot.free_cash() * 0.5)
        from . import authority
        try:                                               # agents that earned authority on their own record
            auth = dict(manage=authority.manager(self.ws.home), reviews=authority.desk_reviews(self.ws.home, day),
                        desk_active=authority.active(self.ws.home, "desk"))
        except Exception:
            auth = {}
        fx = self._mark_robot_fx(bot, yp.spark(["ILS=X"]).get("ILS=X"))
        eq = bot.equity({}, fx)
        from .robot import TASE_LATE_SINCE, TASE_LATE_UNTIL_MIN, tase_track_only
        if tase_track_only(day):            # owner 24.12 "רק מעקב" and 29.12 "כן, למעקב בלבד": record, trade nothing
            watch = tase.live_rows(yp, day, dd["plan"], 0.0, 0.0, 1.0, equity=eq)
            tase.save_watch(self.ws.home, day, watch, self.now)
            return dict(track_only=True, watch=len(watch), new_alerts=0)
        old = dd.get("live") or {}
        from .robot import DAILY_ENTRY_CAP_SINCE
        fixed = bot.tase_admissions(day) if day >= DAILY_ENTRY_CAP_SINCE else None
        if day >= DAILY_ENTRY_CAP_SINCE and fixed is None:
            # Admit only during the opening window. Do not manufacture late paper fills from the daily close.
            minute = il.hour * 60 + il.minute
            until = TASE_LATE_UNTIL_MIN if day >= TASE_LATE_SINCE else 10 * 60 + 15   # the feed is ~17 min late
            if minute >= until or bot.guard(self.now, day):
                fixed = bot.admit_tase(day, {}, self.now)
            elif minute < 10 * 60 + 5 or not bot.fresh_fx_mark(self.now):
                return dict(skipped="waiting for opening observation and verified FX")
        def late_entries():
            if day < TASE_LATE_SINCE or fixed is None:
                return None
            refs = (bot.s["days"].get(day) or {}).get("tase_admission_refs") or {}
            return {s: (refs.get(s) or {}).get("entry_after") or bot.s["days"][day].get("tase_admission_at") for s in fixed}
        live = tase.live_rows(yp, day, dd["plan"], budget, eq / 3, manager.multiplier(self.ws.home, "tase"),
                              equity=eq, target_ils=bot.day_target(day),
                              max_entries=bot.remaining_entries(day, "tase") if fixed is None and day >= DAILY_ENTRY_CAP_SINCE else None,
                              fixed_sizes=fixed, entries=late_entries(), **auth)
        if day >= DAILY_ENTRY_CAP_SINCE:
            if fixed is None and any(row.get("size_ils", 0) > 0 for row in live.values()):
                if day >= TASE_LATE_SINCE:                 # keep the candidates the robot saw at its decision
                    tase.save_watch(self.ws.home, day, live, self.now)
                fixed = bot.admit_tase(day, live, self.now)
                if day >= TASE_LATE_SINCE and fixed:       # re-price from the late fill, not the 10:00 open
                    live = tase.live_rows(yp, day, dd["plan"], budget, eq / 3, manager.multiplier(self.ws.home, "tase"),
                                          equity=eq, target_ils=bot.day_target(day), fixed_sizes=fixed,
                                          entries=late_entries(), **auth)
            if fixed is not None:
                live = {sym: row for sym, row in live.items() if sym in fixed}
                refs = bot.s["days"][day].get("tase_admission_refs") or {}
                for sym, row in list(live.items()):
                    ref = refs.get(sym) or {}
                    if any(ref.get(k) is not None and ref[k] != row.get(k) for k in ("open", "opened", "side")):
                        live.pop(sym)
                        continue
                    row["data_status"] = "observed"
                    row["detection_time"] = bot.s["days"][day].get("tase_admission_at")
                    row["execution_basis"] = "late_fill_after_decision" if day >= TASE_LATE_SINCE else "simulated_open_model"
                # Temporarily missing price data cannot erase an admitted position or reopen its slot.
                for sym in fixed:
                    if sym not in live and sym in old:
                        live[sym] = dict(old[sym], data_status="stale_or_missing")
            else:
                live = {}
            bot.save(self.now)
        live = tase.freeze_exits(day, live, old)
        tase.save_live(self.ws.home, day, live, self.now)
        try:                                               # record-only agent: concentration of today's trades
            from . import desk
            desk.run_live(self.ws.home, day, live, yp, dd["plan"])
        except Exception:
            pass
        from .entry import ADVICE_HE as ENTRY_ADVICE_HE
        sent = 0
        for key, title, body in tase.live_alerts(day, live, old, ENTRY_ADVICE_HE):
            sent += bool(self.alerts().notify("signal", title, body, key=key, priority=4, phone=True,
                                              extras=dict(click="https://shamirabramov.github.io/Trading-lab/")))
        return dict(live=len(live), new_alerts=sent)

    TASE_SETTLE_BACK_DAYS = 7

    def _tase_unsettled(self, today) -> Optional[str]:
        """The oldest recent Tel Aviv day with admitted robot trades that tase.json never marked evaluated."""
        from .robot import Robot
        doc = _read(os.path.join(self.ws.home, "tase.json")) or {}
        days = (Robot(self.ws.home, self.ws.kill_switch).s.get("days") or {})
        for d in sorted(days):
            if not (today - timedelta(days=self.TASE_SETTLE_BACK_DAYS) <= date.fromisoformat(d) < today):
                continue
            dd = (doc.get("days") or {}).get(d) or {}
            if days[d].get("tase_admissions") and dd.get("plan") and not dd.get("evaluated_at"):
                return d
        return None

    def tase_evening(self, day: Optional[str] = None) -> dict:
        """After the Tel Aviv close (from 17:40 Israel time): score the day's plan from the real open/close.
        A past day whose admitted paper trades were never booked (25.12: the evening check dropped them) is settled
        first, one per call, up to TASE_SETTLE_BACK_DAYS back."""
        from zoneinfo import ZoneInfo
        from . import tase
        from .data.providers import YahooProvider
        il = self.now.astimezone(ZoneInfo("Asia/Jerusalem"))
        if day is None:
            past = self._tase_unsettled(il.date())
            if past:
                return dict(self.tase_evening(day=past), settled_past_day=past)
            if il.weekday() > 4 or il.hour * 60 + il.minute < 17 * 60 + 40:
                return dict(skipped="Tel Aviv not closed yet")
            day = il.date().isoformat()
        doc = _read(os.path.join(self.ws.home, "tase.json")) or {}
        dd = (doc.get("days") or {}).get(day) or {}
        if not dd.get("plan") or dd.get("evaluated_at"):
            return dict(skipped="nothing to score")
        yp = next((p for p in getattr(self.provider, "providers", [self.provider]) if isinstance(p, YahooProvider)), None)
        if not yp:
            return dict(skipped="no yahoo provider; retry settlement")
        from . import manager
        from .robot import Robot
        bot = Robot(self.ws.home, self.ws.kill_switch)
        res = bot.s.get("tase_reserved") or {}
        budget = res["ils"] if res.get("day") == day else (0.0 if bot.guard(self.now, day) else bot.free_cash() * 0.5)
        fx = self._mark_robot_fx(bot, yp.spark(["ILS=X"]).get("ILS=X"))
        eq = bot.equity({}, fx)
        from .robot import DAILY_ENTRY_CAP_SINCE
        fixed = (bot.tase_admissions(day) or {}) if day >= DAILY_ENTRY_CAP_SINCE else None
        trades = tase.evaluate(yp, day, dd["plan"], manager.multiplier(self.ws.home, "tase"),
                               budget=budget, cap=eq / 3, equity=eq, live=dd.get("live"), fixed_sizes=fixed)
        if fixed is not None:
            refs = (bot.s["days"].get(day) or {}).get("tase_admission_refs") or {}
            trades = [t for t in trades if all((refs.get(t["symbol"]) or {}).get(k) is None or refs[t["symbol"]][k] == t.get(k)
                                               for k in ("open", "side"))]
        if fixed is not None and set(fixed) != {t["symbol"] for t in trades}:
            return dict(skipped="admitted TASE trade data incomplete; retry settlement", missing=sorted(set(fixed) - {t["symbol"] for t in trades}))
        if not trades and not dd["plan"]:
            return dict(skipped="no data")
        # Save the idempotent shared-account settlement before marking the TASE report evaluated.
        bot.book_tase(day, trades, self.now)
        guard_notices = bot.check_guards(day, self.now)
        try:                                               # 26.12: the app's account line waited for the next NY scan
            bot.s["summary"] = bot.summary({}, fx, self.now)   # open NY positions keep their last price
        except Exception:
            pass
        bot.save(self.now)
        tase.save_trades(self.ws.home, day, trades, self.now)
        try:                                               # keep today's 1-minute bars (the entry agent's test grows)
            from . import entry
            entry.archive(self.ws.home, day, yp, list(tase.PAIRS.values()))
        except Exception:
            pass
        try:                                               # record-only agents: other trade managers + the day's lesson
            from . import agents, desk
            desk.run_evening(self.ws.home, yp, day, dd["plan"], dd.get("live") or {}, trades, agents.Gemini(usage={}, cap=3))
        except Exception:
            pass
        try:                                               # who earned (or lost) authority: from tomorrow
            from . import authority
            for ch in authority.update(self.ws.home, self.now):
                won = ch["status"] == "active"
                self.alerts().notify("summary", f"🎓 {ch['name_he']} {'קיבל סמכות על הרובוט' if won else 'איבד את הסמכות'}",
                                     (f"ב-{authority.GRAD_MIN} העסקאות האחרונות הוא היה טוב מהרובוט ב-{ch['edge_pct']:+.2f}% לעסקה. "
                                      "מחר הוא מחליט (כסף וירטואלי, עם כל מגבלות הסיכון)." if won else
                                      "הוא נהיה פחות טוב מהרובוט. מחר הוא חוזר רק לייעץ."),
                                     key=f"authority-{day}-{ch['agent']}", priority=4, phone=True)
        except Exception:
            pass
        for why in guard_notices:       # money guards: one phone alert per new trip
            self.alerts().notify("halt", "🛑 Trading Lab — הגנה על הכסף", why + "\nהרובוט לא ייכנס לעסקאות חדשות עד שזה ישתחרר.",
                                 key=f"guard-{day}-{why}", priority=5, phone=True)
        mline = ""
        try:                                               # Tel Aviv indices at today's close (record + one line)
            from . import ta_index
            snap = ta_index.snapshot(yp, date.fromisoformat(day))
            if snap.get("day") == day:
                ta_index.save(self.ws.home, "evening", snap, self.now)
                tase.save_market(self.ws.home, day, "market", snap)
                mline = ta_index.line_he(snap)
        except Exception:
            pass
        if trades:
            tot = sum(t["pnl_ils"] for t in trades)
            body = "\n".join(f"{t['name']} {t['side']}: {'+' if t['ret_pct'] >= 0 else ''}{t['ret_pct']:.2f}%" for t in trades)
            body += ("\n" + mline) if mline else ""
            self.alerts().notify("summary", f"🇮🇱 תל אביב היום: {'+' if tot >= 0 else '-'}₪{abs(tot):,.0f} ({len(trades)} עסקאות וירטואליות)",
                                 body, key=f"tase-eve-{day}", priority=4, phone=True)
        return dict(trades=len(trades))

    def opening(self) -> dict:
        """Opening momentum in New York (virtual money, its own account; opening.py): pre-market scan from 90 min
        before the open, then entries/exits on closed 5-minute candles until the close."""
        from . import opening
        from .core.io import read_json
        from .data.providers import YahooProvider
        yp = next((p for p in getattr(self.provider, "providers", [self.provider]) if isinstance(p, YahooProvider)), None)
        if not yp:
            return dict(skipped="no yahoo provider")
        et = self.now.astimezone(cal.ET)
        sess = cal.session(et.date())
        if not sess:
            return dict(skipped="no session today")
        hub = self.alerts()
        notify = lambda t, b, k: hub.notify("summary", t, b, key=k, priority=4, phone=True,   # noqa: E731
                                            extras=dict(click="https://shamirabramov.github.io/Trading-lab/"))
        if sess[0] - timedelta(minutes=90) <= et < sess[0] - timedelta(minutes=1):
            dd = opening.load(self.ws.home)["days"].get(et.date().isoformat()) or {}
            last = dd.get("scanned_at")
            due_brief = et.hour * 60 + et.minute >= 9 * 60 + 15 and not dd.get("brief_sent")
            if last and (self.now - datetime.fromisoformat(last)).total_seconds() < 600 and not due_brief:
                return dict(skipped="scanned recently")
            pm = read_json(os.path.join(self.ws.home, "market", "premarket.json")) or {}
            syms = list(dict.fromkeys([g["symbol"] for g in pm.get("gappers", [])] + self._ext_symbols("pre")
                                      + self.whole_market()[:700]))
            ua = read_json(os.path.join(self.ws.home, "universe_all.json")) or {}
            liq = {k: v.get("dv", 0) for k, v in (ua.get("symbols") or {}).items()}
            for k in self.universe("day"):
                liq.setdefault(k, 1e9)                    # the day universe is liquid by construction
            return opening.scan(self.ws.home, yp, syms, self.now, notify, liq)
        if sess[0] <= et <= sess[1] + timedelta(minutes=10):
            fx = self.ws.config["fx"].get("fallback", 3.3)
            try:
                st = read_json(os.path.join(self.ws.home, "paper", "day", "status.json")) or {}
                fx = (st.get("portfolio") or {}).get("fx_rate") or fx
            except Exception:
                pass
            res = opening.live(self.ws.home, yp, self.now, fx, notify, self.ws.kill_switch)
            try:                                   # owner 14.12 "עזוב את הנפח": parallel account without the RVOL gate
                nv = opening.live(self.ws.home, yp, self.now, fx, notify, self.ws.kill_switch, variant="novol")
                res = dict(res, novol=nv, new_alerts=(res.get("new_alerts") or 0) + (nv.get("new_alerts") or 0))
            except Exception as e:
                res = dict(res, novol_error=f"{type(e).__name__}: {e}")
            return res
        return dict(skipped="outside the New York pre-market and session")

    def strategy_track(self) -> dict:
        """Strategy lab forward record (tradinglab/strategylab/track.py): once per New York session, from 45 min
        after the close: every strategy's signal and outcome today, same rules as the research run. Record-only."""
        try:
            import numpy  # noqa: F401  (installed by live.yml; without it this action is skipped)
        except ImportError:
            return dict(skipped="numpy not installed")
        from .core.io import read_json
        from .data.providers import YahooProvider
        from .strategylab import track
        yp = next((p for p in getattr(self.provider, "providers", [self.provider]) if isinstance(p, YahooProvider)), None)
        if not yp:
            return dict(skipped="no yahoo provider")
        et = self.now.astimezone(cal.ET)
        sess = cal.session(et.date())
        if not sess or et < sess[1] + timedelta(minutes=45):
            return dict(skipped="not after the close")
        # After-close movers are a hindsight analysis, not prospective universe selection.
        from .strategylab import forward_universe
        cohort = forward_universe.load(self.ws.home, et.date())
        if cohort is None:
            return dict(skipped="no pre-open dynamic research cohort", new_alerts=0)
        syms = cohort["symbols"]
        res = {}
        if not os.path.exists(os.path.join(self.ws.home, "strategy_track", f"{et.date().isoformat()}.json")):
            try:
                res = track.run(self.ws.home, yp, et.date(), syms, self.now.isoformat(), budget_sec=420,
                                roster_digest=cohort["digest"])
            except Exception as e:  # noqa: BLE001  (counted as an attempt in the partial file; closes the day after 6)
                return dict(skipped="error", error=str(e)[:120], new_alerts=0)
            if "partial" in res or "skipped" in res:
                return dict(res, new_alerts=0)
            try:
                from .strategylab import report
                report.add_forward(self.ws.home)
            except Exception as e:  # noqa: BLE001
                res["report_error"] = str(e)[:120]
            return dict(res, new_alerts=0)
        # second part, on the next passes: daily-bar swings and index rules (track_daily.py), also record-only
        if os.path.exists(os.path.join(self.ws.home, "strategy_track_daily", f"{et.date().isoformat()}.json")):
            return dict(skipped="done today", new_alerts=0)
        try:
            from .strategylab import track_daily
            res = dict(daily=track_daily.run(self.ws.home, yp, et.date(), syms, self.now.isoformat(), budget_sec=240,
                                              roster_digest=cohort["digest"]))
        except Exception as e:  # noqa: BLE001
            res = dict(daily_error=str(e)[:120])
        return dict(res, new_alerts=0)

    def missed(self) -> dict:
        """Daily "missed moves" report, once per market per day: Tel Aviv from 17:40 Israel time, New York from
        30 min after its close. Record-only (missed.py)."""
        from zoneinfo import ZoneInfo
        from . import missed, tase
        from .core.io import read_json
        from .data.providers import YahooProvider
        yp = next((p for p in getattr(self.provider, "providers", [self.provider]) if isinstance(p, YahooProvider)), None)
        if not yp:
            return dict(skipped="no yahoo provider")
        il = self.now.astimezone(ZoneInfo("Asia/Jerusalem"))
        et = self.now.astimezone(cal.ET)
        done = []
        d = il.date()
        if il.weekday() <= 4 and il.hour * 60 + il.minute >= 17 * 60 + 40 and \
                not os.path.exists(os.path.join(self.ws.home, "missed", f"{d.isoformat()}-tase.json")):
            dd = ((read_json(os.path.join(self.ws.home, "tase.json")) or {}).get("days") or {}).get(d.isoformat()) or {}
            robot = {}
            for sym, x in (dd.get("live") or {}).items():
                robot[sym] = f"{x.get('side')} {x.get('ret_pct', 0):+.2f}%" + (" (נסגרה בעצירה יומית)" if x.get("exit_reason") == "day_stop" else "")
            syms = sorted(set(missed.tase_tickers(self.ws.home)) | set(tase.PAIRS.values()))
            notes = []
            try:                                           # the indices first: how the whole market moved today
                from . import ta_index
                snap = ta_index.snapshot(yp, d)
                if snap.get("day") == d.isoformat():
                    ta_index.save(self.ws.home, "evening", snap, self.now)
                    if ta_index.line_he(snap):
                        notes.append(ta_index.line_he(snap))
            except Exception:
                pass
            dk = ((read_json(os.path.join(self.ws.home, "agents.json")) or {}).get("reviews") or {})
            rej = [r for r in dk.values() if r.get("market") == "tase" and r.get("day") == d.isoformat() and r.get("verdict") == "reject"]
            if rej:
                notes.append(f"השופט של הסוכנים דחה היום {len(rej)} עסקאות פער (רק רושם, עוד אין לו סמכות).")
            doc = missed.run(self.ws.home, "tase", yp, d, syms, robot, tase.NAMES_HE, notes, self.now)
            t, b = missed.phone_text(doc)
            self.alerts().notify("summary", t, b, key=f"missed-tase-{d}", priority=4, phone=True)
            done.append("tase")
        sess = cal.session(et.date())
        if sess and et >= sess[1] + timedelta(minutes=30) and \
                not os.path.exists(os.path.join(self.ws.home, "missed", f"{et.date().isoformat()}-us.json")):
            rb = read_json(os.path.join(self.ws.home, "robot.json")) or {}
            robot = {t["symbol"]: f"{t.get('outcome')} {t.get('pnl_ils', 0):+.0f}₪" for t in rb.get("trades", [])
                     if t.get("day") == et.date().isoformat()}
            syms = list(dict.fromkeys(self.universe("day") + self.whole_market()[:800]))
            doc = missed.run(self.ws.home, "us", yp, et.date(), syms, robot, None, [], self.now)
            t, b = missed.phone_text(doc)
            self.alerts().notify("summary", t, b, key=f"missed-us-{et.date()}", priority=4, phone=True)
            done.append("us")
        return dict(done=done) if done else dict(skipped="nothing due")

    def premarket(self, window_min: int = 330, brief_at_min: int = 45) -> dict:
        """Pre-market 04:00-09:30 ET (11:00-16:30 Israel): gaps with volume, earnings reactions -> watchlist
        for the opening radar; one morning brief ~45 min before the open."""
        from .core.io import read_json, write_json
        from .core.parallel import pmap
        from .data.providers import YahooProvider
        et = self.now.astimezone(cal.ET)
        sess = cal.session(et.date())
        if not sess or et >= sess[0]:
            return dict(skipped="not pre-market")
        to_open = (sess[0] - et).total_seconds() / 60
        if to_open > window_min:
            return dict(skipped=f"{to_open:.0f} min to open")
        from .strategylab import forward_universe
        forward_universe.freeze(self.ws.home, et.date(), self.now,
                                read_json(os.path.join(self.ws.home, "day_universe.json")))
        yp = next((p for p in getattr(self.provider, "providers", [self.provider]) if isinstance(p, YahooProvider)), None)
        if not yp:
            return dict(skipped="no yahoo provider")
        syms = self._ext_symbols("pre")
        snap = {k: r for k, (ok, r) in pmap(yp.premarket, syms).items() if ok and r}
        rows = self._ext_rows(snap, "gap_pct", 2.5)
        gappers = [dict(r, gap_pct=r["chg_pct"]) for r in rows]
        write_json(os.path.join(self.ws.home, "market", "premarket.json"),
                   dict(updated=self.now.isoformat(), minutes_to_open=round(to_open), checked=len(snap), gappers=gappers[:30]))
        self._open_watch(rows, "pre")
        sent = 0
        if to_open <= brief_at_min:
            hub = self.alerts()
            ip = [g for g in gappers if g["in_play"]][:6]
            lines = [f"{g['symbol']} {g['gap_pct']:+.1f}%{' (דוחות)' if g['earnings'] else ''}" for g in ip]
            body = ("מועמדים לפריצה בפתיחה: " + (", ".join(lines) if lines else "אין גאפים חריגים עם נפח")
                    + "\nהמערכת תעקוב אחריהם מהדקה הראשונה. נכנסים רק בפריצה A.")
            sent = hub.notify("summary", f"☀️ לפני הפתיחה — עוד {to_open:.0f} דק'", body,
                              key=f"brief-{et.date().isoformat()}", priority=4, phone=True, extras=dict(click="https://shamirabramov.github.io/Trading-lab/"))
        return dict(checked=len(snap), gappers=len(gappers), in_play=sum(g["in_play"] for g in gappers), brief_sent=bool(sent))

    def afterhours(self, window_min: int = 240, brief_after_min: int = 75) -> dict:
        """After-hours 16:00-20:00 ET (23:00-03:00 Israel): who moves after the close (mostly earnings) ->
        tomorrow's opening watchlist; one evening summary ~75 min after the close."""
        from .core.io import write_json
        from .core.parallel import pmap
        from .data.providers import YahooProvider
        et = self.now.astimezone(cal.ET)
        sess = cal.session(et.date())
        if not sess or et <= sess[1]:
            return dict(skipped="not after-hours")
        since = (et - sess[1]).total_seconds() / 60
        if since > window_min:
            return dict(skipped=f"{since:.0f} min after close")
        yp = next((p for p in getattr(self.provider, "providers", [self.provider]) if isinstance(p, YahooProvider)), None)
        if not yp:
            return dict(skipped="no yahoo provider")
        syms = self._ext_symbols("after")
        snap = {k: r for k, (ok, r) in pmap(yp.afterhours, syms).items() if ok and r}
        rows = self._ext_rows(snap, "chg_pct", 2.5)
        write_json(os.path.join(self.ws.home, "market", "afterhours.json"),
                   dict(updated=self.now.isoformat(), minutes_since_close=round(since), checked=len(snap), movers=rows[:30]))
        self._open_watch(rows, "after")
        sent = 0
        if since >= brief_after_min:
            ip = [r for r in rows if r["in_play"]][:6]
            if ip:
                body = ("זזות אחרי הסגירה: " + ", ".join(f"{r['symbol']} {r['chg_pct']:+.1f}%{' (דוחות)' if r['earnings'] else ''}" for r in ip)
                        + "\nנכנסות לרשימת המעקב של הפתיחה מחר. לא סוחרים עכשיו — הנזילות דלילה.")
                sent = self.alerts().notify("summary", "🌙 אחרי הסגירה — מועמדים למחר", body,
                                            key=f"after-{et.date().isoformat()}", priority=4, phone=True, extras=dict(click="https://shamirabramov.github.io/Trading-lab/"))
        return dict(checked=len(snap), movers=len(rows), in_play=sum(r["in_play"] for r in rows), brief_sent=bool(sent))

    def weekly_summary(self, hub, week_end=None):
        """Last trading day of the week: one short phone message with the week in numbers (paper only)."""
        from .core.io import read_json
        from . import radar as _rd
        end = week_end or self.now.astimezone(cal.ET).date()
        start = end - timedelta(days=end.weekday())                 # Monday of this week
        days = {(start + timedelta(days=k)).isoformat() for k in range(7)}
        lines = []
        rb = read_json(os.path.join(self.ws.home, "robot.json")) or {}
        rows = [r for r in ((rb.get("summary") or {}).get("by_day") or []) if r["day"] in days]
        if rows:
            us, ta = sum(r["us_ils"] for r in rows), sum(r["tase_ils"] for r in rows)
            n, w = sum(r["trades"] for r in rows), sum(r["wins"] for r in rows)
            sg = lambda v: f"{'+' if v >= 0 else '-'}₪{abs(v):,.0f}"      # noqa: E731
            lines.append(f"🤖 החשבון השבוע: {sg(us + ta)} · {n} עסקאות, {w} ברווח")
            lines.append(f"🇮🇱 תל אביב {sg(ta)} · 🇺🇸 ניו יורק {sg(us)}")
        sm = (rb.get("summary") or {})
        if sm.get("equity_ils"):
            lines.append(f"שווי החשבון: ₪{sm['equity_ils']:,.0f} ({sm.get('ret_pct', 0):+.2f}% מההתחלה)")
        tr = [s for s in (read_json(os.path.join(self.ws.home, "signals", "track_radar.json")) or {}).get("signals") or []
              if (s.get("signal_time") or "")[:10] in days and s.get("status") == "closed"]
        rs = [x for x in (_rd.r_multiple(s) for s in tr) if x is not None]
        if rs:
            lines.append(f"📡 פריצות ניו יורק (מעקב בלבד): {len(rs)}, {sum(x > 0 for x in rs)} ברווח")
        ag = read_json(os.path.join(self.ws.home, "agents.json")) or {}
        av = [r for r in (ag.get("reviews") or {}).values() if r.get("day") in days and r.get("ret_pct") is not None]
        if av:
            ok = [r for r in av if r["verdict"] == "approve"]
            no = [r for r in av if r["verdict"] == "reject"]
            avg = lambda xs: f"{sum(r['ret_pct'] for r in xs) / len(xs):+.2f}%" if xs else "—"   # noqa: E731
            lines.append(f"🧠 סוכני AI: אישרו {len(ok)} (ממוצע {avg(ok)}) · דחו {len(no)} (ממוצע {avg(no)})")
        if not lines:
            return False
        lines.append("כסף וירטואלי בלבד.")
        return hub.notify("summary", "📅 סיכום שבוע", "\n".join(lines), key=f"weekly-{start.isoformat()}", priority=4, phone=True)

    def daily_summary(self, hub):
        lines = []
        try:                                              # today's breakouts-only book first: the main strategy
            from . import radar as _rd, tracking as _tr
            d0 = self.now.astimezone(cal.ET).date().isoformat()
            done = [r for r in _tr.load(self.ws.home, "radar") if r.get("strategy") == "radar_a"
                    and r["signal_time"][:10] == d0 and _rd.r_multiple(r) is not None]
            if done:
                tot = sum(round(_rd.r_multiple(r) * _rd.trade_risk(r)) for r in done)
                lines.append(f"⚡ פריצות היום: {len(done)} עסקאות, {sum(_rd.r_multiple(r) > 0 for r in done)} ברווח · "
                             f"{'+' if tot >= 0 else '-'}₪{abs(tot)}")
            else:
                lines.append("⚡ פריצות היום: לא הייתה פריצה A — יום בלי מסחר (זה בסדר)")
            from .core.io import read_json as _rj
            _ag = [r for r in ((_rj(os.path.join(self.ws.home, "agents.json")) or {}).get("reviews") or {}).values()
                   if r.get("day") == d0 or (r.get("market") == "tase" and (r.get("signal_time") or "")[:10] == d0)]
            if _ag:
                lines.append(f"🧠 סוכני AI היום: אישרו {sum(r['verdict'] == 'approve' for r in _ag)}, "
                             f"דחו {sum(r['verdict'] == 'reject' for r in _ag)} (ניסוי, לא משנה עסקאות)")
            from . import manager
            mdoc = manager.decide(self.ws.home, self.now)       # the manager re-grades every engine once a day
            lines.extend(manager.summary_lines(mdoc))
            from .robot import Robot
            rbt = Robot(self.ws.home).s
            dd = (rbt.get("days") or {}).get(d0)
            sm = rbt.get("summary") or {}
            if sm:
                lines.insert(0, f"🤖 הרובוט: היום {'+' if (dd or {}).get('pnl_ils', 0) >= 0 else '-'}₪{abs((dd or {}).get('pnl_ils', 0)):,.0f}"
                                f" · מתחילת הדרך {sm.get('ret_pct', 0):+.2f}% (₪{sm.get('equity_ils', 20000):,.0f})")
        except Exception as e:
            _log(f"radar summary failed: {e}")
        for mode in ("swing", "day"):
            b = PaperBook(self.ws, mode)
            if not b.exists:
                continue
            st = b.load().status()
            pf = st.get("portfolio") or {}
            if pf:
                ch = pf["equity_ils"] - st["start_ils"]
                lines.append(f"{'סווינג' if mode == 'swing' else 'יומי'}: ₪{pf['equity_ils']:,.0f} ({'+' if ch >= 0 else ''}{ch:,.0f}) · "
                             f"{len(pf['positions'])} פוזיציות")
        if lines:
            d = self.now.astimezone(cal.ET).date().isoformat()
            hub.notify("summary", "סיכום יום — תיק נייר", "\n".join(lines), key=f"summary-{d}", priority=4, phone=True)

    def research(self, mode: str, years: int = 8) -> dict:
        end = self.now.astimezone(cal.ET).date()
        syms = self.universe(mode)
        series, errors = load_series(self.provider, syms, mode, end - timedelta(days=365 * years), end, days=59, log=_log)
        if not series or len(errors) > 0.2 * len(syms):
            raise RuntimeError(f"research data incomplete ({len(errors)}/{len(syms)} symbols failed) — keeping previous "
                               f"evidence: {list(errors.items())[:3]}")
        cfg = self.ws.engine_config(mode, self.ws.fx(end - timedelta(days=365 * years), end, self.http))
        oos_trades: list = []
        excl = None
        if mode == "swing":
            try:                                       # remove index-inclusion (hindsight) bias
                from .data.sp500_history import date_added, pre_inclusion_filter
                added = date_added(self.http)
                if len(added) > 300:
                    excl = pre_inclusion_filter(added)
                    _log(f"index-inclusion filter: {len(added)} join dates")
            except Exception as e:
                _log(f"index-inclusion filter unavailable: {type(e).__name__}: {e}")
        ev = research(series, cfg, None, None, 4, log=_log, collect=oos_trades, exclude=excl)
        ev["inclusion_filter"] = excl is not None
        save_evidence(ev, os.path.join(self.ws.home, f"evidence_{mode}.json"))
        try:                                            # AI layer: learn which signals tend to work
            from . import ml
            by_sym = {s.symbol: s for s in series}
            doc = ml.train(oos_trades, by_sym, mode, spy=by_sym.get("SPY"), log=_log)
            ml.save(doc, self.ws.home)
            if mode == "swing" and by_sym.get("SPY"):
                from . import ai_market
                from .core.io import write_json
                rg = ai_market.train_regimes(by_sym["SPY"].bars, oos_trades, log=_log)
                if rg:
                    write_json(os.path.join(self.ws.home, "ai_regimes.json"), rg, indent=1)
        except Exception as e:
            _log(f"AI training failed: {type(e).__name__}: {e}")
        bench = None
        if mode == "swing":
            try:
                bench = self.provider.daily("SPY", end - timedelta(days=365 * years), end)
            except ProviderError:
                pass
        name = f"{mode}-latest"
        backtest(series, cfg, self.ws.strategies(mode), bench, ev, os.path.join(self.ws.home, "reports", name),
                 title="בדיקה היסטורית — " + ("סווינג" if mode == "swing" else "מסחר יומי") + " (נתוני שוק)")
        return dict(symbols=len(series), errors=len(errors))


# ---------------------------------------------------------------------- static site
def _radar_first2h(r) -> bool:
    """A radar record signalled within the first two hours of the New York session."""
    try:
        t = datetime.fromisoformat(r["signal_time"]).astimezone(cal.ET)
    except Exception:
        return False
    return 0 <= (t.hour * 60 + t.minute) - (9 * 60 + 30) <= 120


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def recent_alerts(log_path: str, hours: float = 72, limit: int = 60, now: Optional[datetime] = None) -> List[dict]:
    """The alerts the phone received (alerts.log), newest first, so the app shows every alert that was sent."""
    now = now or datetime.now(timezone.utc)
    out = []
    try:
        with open(log_path, encoding="utf-8") as f:
            lines = f.readlines()[-2000:]
    except OSError:
        return out
    for ln in lines:
        try:
            r = json.loads(ln)
            t = datetime.fromisoformat(r["time"])
        except (ValueError, KeyError, TypeError):
            continue
        if t.tzinfo is None:                       # older lines: naive, written on the (UTC) cloud runner
            t = t.replace(tzinfo=timezone.utc)
        if r.get("phone") is False or (now - t).total_seconds() > hours * 3600:
            continue
        out.append(dict(time=t.isoformat(), title=r.get("title", ""), body=r.get("body", ""),
                        priority=r.get("priority", 3)))
    out.sort(key=lambda r: r["time"], reverse=True)
    return out[:limit]


def live_url() -> Optional[str]:
    u = (os.environ.get("FIREBASE_DB_URL") or "").strip().rstrip("/")
    return u or None


def push_live(home: str, prices: dict, breakouts: list, events: list, now: datetime) -> bool:
    """Every watch (~20 s): put live prices, today's breakouts and the latest phone alerts in a Firebase
    Realtime Database (free tier) that the app reads every 20 seconds. GitHub Pages can only be rebuilt a few
    times an hour, so this is the live channel; Pages keeps the full data. Off unless both secrets are set."""
    url, secret = live_url(), os.environ.get("FIREBASE_SECRET")
    if not (url and secret):
        return False
    import urllib.parse
    import urllib.request
    body = dict(updated=now.isoformat(), prices={k: round(v["price"], 4) for k, v in prices.items()},
                breakouts=list(dict.fromkeys(breakouts)), events=events[:40],
                alerts=recent_alerts(os.path.join(home, "alerts.log"), hours=24, limit=15, now=now))
    req = urllib.request.Request(f"{url}/live.json?auth={urllib.parse.quote(secret)}", method="PUT",
                                 data=json.dumps(body, ensure_ascii=False, default=str).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return 200 <= r.status < 300
    except Exception as e:
        _log(f"live push failed: {type(e).__name__}: {str(e)[:120]}")
        return False


def publish_if_alerted(home: str, min_gap: int = 90) -> bool:
    """In the cloud loop: an alert just went to the phone → republish the app now, so the phone and the app agree
    within ~1-2 minutes instead of up to the next 7-10 minute publish. No-op outside GitHub Actions."""
    import subprocess
    import time as _t
    script = os.path.join(".github", "scripts", "publish_site.sh")
    if not (os.environ.get("GITHUB_ACTIONS") and os.environ.get("GITHUB_TOKEN") and os.path.exists(script)):
        return False
    try:
        with open(os.path.join(home, "alerts.log"), encoding="utf-8") as f:
            n = sum(1 for _ in f)
    except OSError:
        return False
    # GitHub Actions uses GNU timeout on Linux. Bound the entire subprocess group, not only bash:
    # the publish may be waiting on its shell lock or on a slow git process.
    import fcntl
    from .core.io import write_json
    mp = os.path.join(home, "market", "alerts_published.json")
    os.makedirs(os.path.dirname(mp), exist_ok=True)
    with open(mp + ".lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        m = _read(mp) or {}
        now = _t.time()
        if "n" not in m:
            write_json(mp, dict(n=n, t=now))
            return False
        if n <= m["n"] or now - m.get("attempted", m.get("t", 0)) < min_gap:
            return False
        try:
            ok = subprocess.run(["timeout", "--kill-after=3", "25s", "bash", script],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=32).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        # Never consume alerts on a failed/timed-out publish. Back off retries independently.
        m["attempted"] = now
        if ok:
            m.update(n=n, t=now)
        write_json(mp, m)
        _log(f"new alert → app republish ({'ok' if ok else 'failed; will retry'})")
        return ok


def build_site(home: str, out: str, repo: Optional[str] = None) -> str:
    from .ui.server import list_reports, overview, settings_view
    ws = Workspace(home)
    if os.path.exists(out):
        shutil.rmtree(out)
    data = os.path.join(out, "data")
    os.makedirs(os.path.join(data, "news"), exist_ok=True)

    def dump(name, obj):
        with open(os.path.join(data, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, default=str)

    ov = overview(ws)
    from .core.io import read_json as _rj
    ov["health"] = _rj(os.path.join(ws.home, "health.json"), {})
    ov["built"] = datetime.now(UTC).isoformat()
    ov["repo"] = repo
    dump("overview.json", ov)
    for mode in ("swing", "day"):
        for src, dst in ((os.path.join(ws.home, "paper", mode, "status.json"), f"paper_{mode}.json"),
                         (os.path.join(ws.home, "scans", f"latest_{mode}.json"), f"scan_{mode}.json"),
                         (os.path.join(ws.home, f"evidence_{mode}.json"), f"evidence_{mode}.json")):
            if os.path.exists(src):
                shutil.copy(src, os.path.join(data, dst))
    dump("reports.json", list_reports(ws))
    dump("alerts.json", dict(updated=datetime.now(UTC).isoformat(),
                             alerts=recent_alerts(os.path.join(ws.home, "alerts.log"))))
    # NYSE sessions for the app (holidays, early closes, DST handled by core.calendar)
    today = datetime.now(UTC).astimezone(cal.ET).date()
    sess = []
    d = today - timedelta(days=3)
    while len(sess) < 12:
        s_ = cal.session(d)
        if s_:
            sess.append(dict(day=d.isoformat(), open=s_[0].astimezone(UTC).isoformat(), close=s_[1].astimezone(UTC).isoformat()))
        d += timedelta(days=1)
    dump("calendar.json", dict(sessions=sess))
    md = os.path.join(ws.home, "market")
    lv = _read(os.path.join(md, "live.json"))
    if lv:
        dump("market_live.json", lv)
    for mode in ("swing", "day"):
        ai = _read(os.path.join(ws.home, f"ai_{mode}.json"))
        if ai:
            ai.pop("model", None)                       # the page needs the test results only
            ai.pop("examples", None)
            dump(f"ai_{mode}.json", ai)
    ua = _read(os.path.join(ws.home, "universe_all.json")) or {}
    mv = _read(os.path.join(md, "movers.json"))
    names = {k: v.get("name") for k, v in (ua.get("symbols") or {}).items() if v.get("name")}
    for m in (mv or {}).get("movers", []):
        if m.get("name"):
            names.setdefault(m["symbol"], m["name"])
    try:
        from .data.universe import company_name, full_universe
        for k in full_universe():
            n = company_name(k)
            if n:
                names.setdefault(k, n)
    except Exception:
        pass
    wl = (ws.config.get("watchlist") if ws.config.get("watchlist") is not None else DEFAULT_WATCHLIST)
    dump("names.json", dict(names=names, watchlist=[s.upper() for s in wl], listed=ua.get("listed"),
                            tradable=len(ua.get("symbols") or {})))
    if mv:
        dump("market_movers.json", mv)
    br = _read(os.path.join(ws.home, "breadth.json"))
    if br:
        dump("market_breadth.json", br)
    from . import tracking
    cx = _read(os.path.join(md, "context.json"))
    if cx:
        dump("market_context.json", cx)
    mo = _read(os.path.join(ws.home, "momentum_book.json"))
    if mo:
        mo["holdings_list"] = sorted(({"symbol": k, **v, "pnl_pct": round(100 * (v["last"] / v["entry"] - 1), 2)}
                                      for k, v in (mo.get("holdings") or {}).items()), key=lambda x: -x["pnl_pct"])
        mo.pop("holdings", None)
        dump("momentum.json", mo)
    rb_ = _read(os.path.join(ws.home, "robot.json"))
    if rb_:
        dump("robot.json", rb_)
    mg_ = _read(os.path.join(ws.home, "manager.json"))
    if mg_:
        dump("manager.json", mg_)
    ti_ = _read(os.path.join(ws.home, "tase_indices.json"))
    if ti_:
        dump("tase_indices.json", ti_)
    ta_ = _read(os.path.join(ws.home, "tase.json"))
    if ta_:
        dump("tase.json", ta_)
    au_ = _read(os.path.join(ws.home, "authority.json"))
    if au_:
        dump("authority.json", au_)
    dk_ = _read(os.path.join(ws.home, "desk.json"))
    if dk_:
        dump("desk.json", dk_)
    op_ = _read(os.path.join(ws.home, "opening.json"))
    if op_:
        dump("opening.json", op_)
    opn_ = _read(os.path.join(ws.home, "opening_novol.json"))
    if opn_:
        dump("opening_novol.json", opn_)
    sl_ = _read(os.path.join(ws.home, "strategy_lab.json"))
    if sl_:
        dump("strategy_lab.json", sl_)
    try:                                     # 27.12 owner "תמשיך לעבוד על מערכת הבינה המלאכותית": record vs zero, refreshed
        from . import scoreboard as _sb      # on every publish (read-only), and the ledger of every tested idea
        dump("scoreboard.json", _sb.build(ws.home))
    except Exception:
        pass
    lg_ = _read(os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_ledger.json"))
    if lg_:
        dump("research_ledger.json", lg_)
    std_ = _read(os.path.join(ws.home, "strategy_track_daily.json"))
    if std_:
        dump("strategy_track_daily.json", std_)
    if os.path.isdir(os.path.join(ws.home, "missed")):
        from . import missed as _missed
        mi_ = _missed.latest(ws.home)
        if mi_["reports"]:
            dump("missed.json", mi_)
    ag_ = _read(os.path.join(ws.home, "agents.json"))
    if ag_:
        ag_.pop("usage", None)
        dump("agents.json", ag_)
    cb = _read(os.path.join(ws.home, "combined_book.json"))
    if cb:
        cb["holdings_list"] = sorted(({"symbol": k, **v, "pnl_pct": round(100 * (v["last"] / v["entry"] - 1), 2),
                                       "value": round(v["shares"] * v["last"], 2)}
                                      for k, v in (cb.get("holdings") or {}).items()), key=lambda x: -x["value"])
        cb.pop("holdings", None)
        dump("combined.json", cb)
    rd = _read(os.path.join(md, "radar.json"))
    if rd:
        dump("market_radar.json", rd)
    # The event radar is a different, read-only surface from the legacy radar.
    from .radar_aggregator import aggregate as aggregate_event_radar
    def approved_event_batch(market):
        data = _rj(os.path.join(md, f"event_radar_{market}.json"), None)
        if isinstance(data, dict) and data.get("visibility") == "public_approved":
            return data
        return None

    try:
        dump("live_radar.json", aggregate_event_radar(now=datetime.now(UTC),
             tase=approved_event_batch("tase"), us=approved_event_batch("us"),
             previous=_rj(os.path.join(md, "prev_live_radar.json"), None)))
    except Exception as e:
        # An optional observation feed must not stop the main dashboard.
        # The new site has no stale radar payload; the UI displays unavailable.
        _log(f"event radar build failed: {type(e).__name__}")
        radar_path = os.path.join(data, "live_radar.json")
        if os.path.isfile(radar_path):
            os.unlink(radar_path)
    fc = _read(os.path.join(ws.home, "forecasts.json"))
    if fc:
        dump("forecasts.json", fc)
    try:
        from . import radar as _radar
        recs = tracking.load(ws.home, "radar")
        start = min([r["signal_time"][:10] for r in recs] + [RADAR_BOOK_START])
        today_ = datetime.now(timezone.utc).astimezone(cal.ET).date().isoformat()
        rb_ = _radar.book(recs, start, today_)
        # every breakout of the first 2 hours, with or without the volume rule (owner 14.12), from 14.12
        rb_["all_breakouts"] = _radar.book([r for r in recs if r.get("signal_time", "")[:10] >= "2026-12-14"
                                            and _radar_first2h(r)], "2026-12-14", today_,
                                           strategies=("radar_a", "radar_b", "radar_nv"))
        dump("radar_book.json", rb_)
    except Exception as e:
        _log(f"radar book failed: {type(e).__name__}: {e}")
    sg = _read(os.path.join(md, "surges.json"))
    if sg:
        dump("market_surges.json", sg)
    for mode in ("swing", "day", "surge", "radar"):
        recs = tracking.load(ws.home, mode)
        if recs:
            dump(f"track_{mode}.json", dict(summary=tracking.summary(recs), recent=recs[-60:][::-1],
                                            disabled=ws.live_disabled(mode)))
    pm = _read(os.path.join(md, "premarket.json"))
    if pm:
        dump("market_premarket.json", pm)
    ah = _read(os.path.join(md, "afterhours.json"))
    if ah:
        dump("market_afterhours.json", ah)
    ow = _read(os.path.join(md, "open_watch.json"))
    if ow:
        dump("market_open_watch.json", ow)
    # daily bars: compact file (last 30 bars, every symbol — list, % change, sparklines) +
    # one full file per symbol (charts, loaded only when a stock is opened). Merged with the previous site.
    cur_d = ((_read(os.path.join(md, "daily.json")) or {}).get("bars")) or {}
    prev_d = ((_read(os.path.join(md, "prev_daily.json")) or {}).get("bars")) or {}
    bars_dir = os.path.join(data, "bars")
    os.makedirs(bars_dir, exist_ok=True)
    prev_bars = os.path.join(md, "prev_bars")
    if os.path.isdir(prev_bars):
        for fn in os.listdir(prev_bars):
            if fn.endswith(".json"):
                shutil.copy(os.path.join(prev_bars, fn), os.path.join(bars_dir, fn))
    for sym, b in cur_d.items():
        with open(os.path.join(bars_dir, f"{sym}.json"), "w", encoding="utf-8") as f:
            json.dump(b, f, separators=(",", ":"))
    compact = {**prev_d, **{k: v[-30:] for k, v in cur_d.items()}}
    if compact:
        upd = (_read(os.path.join(md, "daily.json")) or _read(os.path.join(md, "prev_daily.json")) or {}).get("updated")
        dump("market_daily.json", dict(updated=upd, bars=compact, full="bars/"))
    cpd = os.path.join(ws.home, "crypto_paper")             # crypto paper books (virtual money)
    if os.path.isdir(cpd):
        mix = None
        mp = os.path.join(ws.home, "mix_paper", "book.json")
        if os.path.exists(mp):
            from . import mix_paper
            mx = mix_paper.load(mp)
            mix = dict(mix_paper.summary(mx), start=mx["start"], weights=mx["weights"], etf=mx["etf"],
                       nights=mx["nights"][-5:])
        dump("crypto_paper.json", dict(flush=_read(os.path.join(cpd, "book.json")), limit=_read(os.path.join(cpd, "limit.json")),
                                       mix=mix))
    scb = _read(os.path.join(ws.home, "smallcap_book.json"))   # small-cap breakout paper book (agents screen)
    if scb:
        scb.pop("adv_cache", None)
        dump("smallcap_book.json", scb)
    chd = os.path.join(md, "charts")                       # candle charts (charts.py), one file per symbol
    if os.path.isdir(chd):
        shutil.copytree(chd, os.path.join(data, "charts"), dirs_exist_ok=True)
    cur_i, prev_i = _read(os.path.join(md, "intraday.json")), _read(os.path.join(md, "prev_intraday.json"))
    if cur_i or prev_i:
        dump("market_intraday.json", cur_i or prev_i)
    sv = settings_view(ws)
    for k in ("telegram_token", "telegram_chat_id", "ntfy_topic"):   # public site: never publish channel secrets
        sv["alerts"].pop(k, None)
    sv["live_url"] = live_url() if os.environ.get("FIREBASE_SECRET") else None   # public read-only live channel
    sv["alerts"]["channels"] = [c for c, env in (("ntfy", "NTFY_TOPIC"), ("telegram", "TELEGRAM_BOT_TOKEN"))
                                if os.environ.get(env)]
    dump("settings.json", sv)
    nd = os.path.join(ws.home, "news")
    if os.path.isdir(nd):
        for fn in os.listdir(nd):
            if fn.endswith(".json"):
                shutil.copy(os.path.join(nd, fn), os.path.join(data, "news", fn))
    rd = os.path.join(ws.home, "reports")
    if os.path.isdir(rd):
        shutil.copytree(rd, os.path.join(out, "reports"))
    with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as f:
        page = f.read()
    meta = f'<meta name="tl-static" content="1"><meta name="tl-repo" content="{repo or ""}">'
    page = page.replace("<title>", meta + "\n<title>", 1)
    with open(os.path.join(out, "full.html"), "w", encoding="utf-8") as f:   # advanced view
        f.write(page)
    shutil.copy(os.path.join(STATIC, "app.html"), os.path.join(out, "index.html"))      # default: the app
    shutil.copy(os.path.join(STATIC, "agents.html"), os.path.join(out, "agents.html"))   # read-only agents screen
    for fn in ("manifest.webmanifest", "icon-180.png", "icon-192.png", "icon-512.png", "lwc.js"):
        shutil.copy(os.path.join(STATIC, fn), out)
    with open(os.path.join(out, ".nojekyll"), "w") as f:
        f.write("")
    return out
