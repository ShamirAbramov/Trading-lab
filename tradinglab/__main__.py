"""Trading Lab CLI.   python -m tradinglab <command> --help

Everything is simulation. No broker connection exists in this codebase.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import date, datetime, timedelta, timezone

from . import __version__
from .alerts import hub_from_config
from .backtest.research import load_evidence, research, save_evidence
from .backtest.runner import backtest, load_series
from .config import Workspace
from .core import calendar as cal
from .data.http import HttpClient
from .data.providers import CsvDirProvider, ProviderError, SyntheticProvider, build_chain, save_series
from .data.universe import load_universe
from .news.analyzer import NewsEngine
from .news.sources import EdgarClient, FinnhubClient, RssClient
from .paper import PaperBook
from .scanner import ScanFilters, Scanner, save_scan
from .strategies import DAY_STRATEGIES, STRATEGIES, SWING_STRATEGIES

UTC = timezone.utc


def _utf8():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass


# ------------------------------------------------------------------ services
class Services:
    def __init__(self, ws: Workspace, synthetic: bool = False, offline: bool = False):
        self.ws, self.synthetic = ws, synthetic
        self.http = HttpClient(cache_dir=os.path.join(ws.home, "cache"))
        if synthetic:
            self.provider = SyntheticProvider(seed=7)
        elif offline:
            self.provider = CsvDirProvider(os.path.join(ws.home, "data"))
        else:
            self.provider = build_chain(ws.config["providers"], self.http, os.path.join(ws.home, "data"))

    def news_engine(self) -> NewsEngine:
        ua = self.ws.config["news"].get("sec_user_agent")
        return NewsEngine(EdgarClient(user_agent=ua), RssClient(feeds=self.ws.config["news"].get("rss")),
                          FinnhubClient(), cache_dir=os.path.join(self.ws.home, "news"))

    def alerts(self):
        return hub_from_config(self.ws.config, os.path.join(self.ws.home, "alerts.log"),
                               os.path.join(self.ws.home, "alerts_sent.json"))

    def universe(self, override=None):
        return load_universe(override or self.ws.config.get("universe"))


def _ws(a) -> Workspace:
    ws = Workspace(a.home)
    if ws.init():
        print(f"created workspace {ws.home}")
    return ws


def _svc(a, ws) -> Services:
    return Services(ws, synthetic=getattr(a, "synthetic", False), offline=getattr(a, "offline", False))


def _dates(a):
    end = date.fromisoformat(a.to) if getattr(a, "to", None) else date.today()
    start = date.fromisoformat(a.date_from) if getattr(a, "date_from", None) else end - timedelta(days=365 * 8)
    return start, end


def _banner(synthetic: bool):
    if synthetic:
        print("\n" + "!" * 72 + "\n  SYNTHETIC DATA (random walk) — NOT MARKET DATA. System demo only.\n" + "!" * 72 + "\n")


# ------------------------------------------------------------------ commands
def cmd_init(a):
    ws = _ws(a)
    print(f"workspace: {ws.home}\nUI token : {ws.config['ui']['token']}\nedit {ws.cfg_path} to change providers/alerts/risk")


def cmd_doctor(a):
    ws = _ws(a)
    svc = Services(ws)
    rows = []

    def check(name, fn):
        t = time.time()
        try:
            info = fn()
            rows.append((name, "OK", f"{info} ({time.time() - t:.1f}s)"))
        except Exception as e:
            rows.append((name, "FAIL", f"{type(e).__name__}: {str(e)[:110]}"))

    from .data.providers import AlphaVantageProvider, StooqProvider, YahooProvider
    from .data.fx_boi import fetch_usd_ils
    end = date.today()
    check("python", lambda: platform.python_version())
    check("stooq daily SPY", lambda: f"{len(StooqProvider(svc.http).daily('SPY', end - timedelta(days=30), end))} bars")
    check("yahoo daily SPY", lambda: f"{len(YahooProvider().daily('SPY', end - timedelta(days=30), end))} bars")
    check("yahoo 5m SPY", lambda: f"{len(YahooProvider().intraday('SPY', '5m', 2))} bars")
    av = AlphaVantageProvider(http=svc.http)
    if av.available():
        check("alphavantage SPY", lambda: f"{len(av.daily('SPY', end - timedelta(days=30), end))} bars")
    else:
        rows.append(("alphavantage", "SKIP", "no ALPHAVANTAGE_API_KEY (optional, free)"))

    def boi():
        s = fetch_usd_ils(end - timedelta(days=20), end, svc.http)
        return f"USD/ILS {s.rate(end)} ({s.source})"
    check("bank of israel fx", boi)
    check("sec edgar AAPL", lambda: f"{len(EdgarClient(user_agent=ws.config['news'].get('sec_user_agent')).filings('AAPL', end - timedelta(days=90)))} filings")
    check("rss AAPL", lambda: f"{len(RssClient().headlines('AAPL'))} headlines")
    fh = FinnhubClient()
    rows.append(("finnhub", "SKIP", "no FINNHUB_API_KEY (optional, free)") if not fh.available() else
                ("finnhub", "OK?", "key present"))
    hub = svc.alerts()
    rows.append(("alerts", "OK" if len(hub.notifiers) > 1 else "SKIP",
                 ", ".join(n.name for n in hub.notifiers) + ("" if len(hub.notifiers) > 1 else " (set alerts.ntfy_topic)")))
    w = max(len(r[0]) for r in rows)
    for n, s, info in rows:
        print(f"  {n:<{w}}  {s:<5} {info}")
    with open(os.path.join(ws.home, "doctor.json"), "w", encoding="utf-8") as f:
        json.dump(dict(time=datetime.now().isoformat(), rows=rows), f, ensure_ascii=False, indent=1)


def cmd_fetch(a):
    ws = _ws(a)
    svc = _svc(a, ws)
    start, end = _dates(a)
    syms = svc.universe(a.symbols)
    folder = os.path.join(ws.home, "data")
    ok = 0
    for sym in syms:
        try:
            s = svc.provider.daily(sym, start, end) if a.mode == "swing" else svc.provider.intraday(sym, "5m", a.days)
            save_series(s, folder)
            ok += 1
            print(f"  {sym:<6} {len(s):>6} bars  {s.source}{'  [SYNTHETIC]' if s.synthetic else ''}")
        except ProviderError as e:
            print(f"  {sym:<6} FAILED  {e}")
    print(f"{ok}/{len(syms)} saved to {folder}  (use --offline to run from these files)")


def _series(a, ws, svc):
    start, end = _dates(a)
    syms = svc.universe(a.symbols)
    print(f"loading {len(syms)} symbols ({a.mode}) …")
    series, errors = load_series(svc.provider, syms, a.mode, start, end, days=getattr(a, "days", 59))
    if not series:
        sys.exit("no data loaded — run `python -m tradinglab doctor`")
    _banner(any(s.synthetic for s in series))
    return series


def cmd_research(a):
    ws = _ws(a)
    svc = _svc(a, ws)
    series = _series(a, ws, svc)
    grids = {}
    for g in a.grid or []:
        name, spec = g.split(":", 1)
        k, vals = spec.split("=", 1)
        grids.setdefault(name, {})[k] = [float(v) if "." in v else int(v) for v in vals.split(",")]
    cfg = ws.engine_config(a.mode, ws.fx(http=svc.http) if not a.synthetic else None)
    ev = research(series, cfg, a.strategies or None, grids, a.folds)
    path = os.path.join(ws.home, f"evidence_{a.mode}.json")
    save_evidence(ev, path)
    print(f"\nevidence saved: {path}")
    print("proven (90% CI of expectancy > 0, OOS): " +
          (", ".join(n for n, s in ev["strategies"].items() if s["evidence"]["grade"] == "positive") or "none"))


def cmd_backtest(a):
    ws = _ws(a)
    svc = _svc(a, ws)
    series = _series(a, ws, svc)
    start, end = _dates(a)
    bench = None
    try:
        bench = svc.provider.daily("SPY", start, end) if a.mode == "swing" else None
    except ProviderError:
        pass
    cfg = ws.engine_config(a.mode, ws.fx(start, end, svc.http) if not a.synthetic else None)
    ev = load_evidence(os.path.join(ws.home, f"evidence_{a.mode}.json"))
    name = a.name or f"{a.mode}-{datetime.now():%Y%m%d-%H%M%S}" + ("-SYNTHETIC" if a.synthetic else "")
    out = backtest(series, cfg, a.strategies or ws.strategies(a.mode), bench, ev,
                   os.path.join(ws.home, "reports", name),
                   title="דוח בדיקה היסטורית — " + ("סווינג" if a.mode == "swing" else "מסחר יומי"))
    s = out["stats"]
    for k in ("trades", "return_pct", "cagr_pct", "max_drawdown_pct", "sharpe", "win_rate_pct", "profit_factor"):
        print(f"  {k:<18} {s[k]}")
    print(f"  {'evidence':<18} {s['evidence']['grade']}  n={s['evidence']['n']} meanR={s['evidence']['mean_r']} "
          f"CI90=[{s['evidence']['ci_low']}, {s['evidence']['ci_high']}]")
    if s.get("benchmark"):
        print(f"  {'benchmark SPY':<18} {s['benchmark']['return_ils_pct']}% (ILS)")
    print(f"report: {out['paths']['html']}")


def cmd_scan(a):
    ws = _ws(a)
    svc = _svc(a, ws)
    syms = svc.universe(a.symbols)
    ev = load_evidence(os.path.join(ws.home, f"evidence_{a.mode}.json"))
    news_cache = os.path.join(ws.home, "news")
    from .news.analyzer import load_cached

    def news_fn(sym):
        r = load_cached(news_cache, sym)
        return r.__dict__ if r else None
    rk = ws.risk(a.mode)
    sc = Scanner(svc.provider, syms, ScanFilters(min_avg_dollar_volume=rk.min_avg_dollar_volume), ev, news_fn,
                 equity_usd=ws.config["start_ils"] / ws.config["fx"].get("fallback", 3.7),
                 risk_pct=rk.risk_per_trade_pct)
    daily = sc.fetch_daily()
    if a.mode == "swing":
        res = sc.scan_swing(daily)
    else:
        intra = {}
        for s in syms:
            try:
                intra[s] = svc.provider.intraday(s, "5m", 5)
            except ProviderError as e:
                sc.errors[s] = str(e)
        res = sc.scan_day(intra, daily)
    _banner(res["synthetic"])
    if a.news:
        ne = svc.news_engine()
        for o in res["opportunities"][:10]:
            rep = ne.report(o["symbol"])
            o["news_level"], o["news_summary"] = rep.risk_level, rep.summary_he
    save_scan(res, os.path.join(ws.home, "scans", f"latest_{a.mode}.json"))
    save_scan(res, os.path.join(ws.home, "scans", f"{a.mode}_{datetime.now():%Y%m%d_%H%M}.json"))
    print(f"{res['passed']}/{res['fetched']} passed filters · {len(res['opportunities'])} opportunities")
    for o in res["opportunities"][:15]:
        print(f"  {o['score']:>5}  {o['symbol']:<6} {o['strategy']:<13} ref {o['ref_price']:>9.2f} stop {o['stop']:>9.2f}"
              f"  {'PROVEN' if o['proven'] else 'not proven'}")
    if a.alert and res["opportunities"]:
        hub = svc.alerts()
        top = res["opportunities"][:5]
        body = "\n".join(f"{o['symbol']} · {o['strategy_he']} · ציון {o['score']} · {'הוכח' if o['proven'] else 'לא הוכח'}"
                         for o in top)
        hub.notify("scan", ("[דמו סינתטי] " if res["synthetic"] else "") + f"סורק {a.mode}: {len(res['opportunities'])} הזדמנויות", body)
    return res


def cmd_news(a):
    ws = _ws(a)
    rep = Services(ws).news_engine().report(a.symbol)
    print(json.dumps(rep.__dict__, ensure_ascii=False, indent=1)[:6000])


def cmd_paper(a):
    ws = _ws(a)
    svc = _svc(a, ws)
    book = PaperBook(ws, a.mode)
    if a.action == "init":
        if book.exists and not a.force:
            sys.exit("paper book exists (use --force to recreate)")
        st = book.create(svc.provider, svc.universe(a.symbols), allow_synthetic=a.synthetic)
        _banner(st["synthetic"])
        print(json.dumps(dict(mode=a.mode, sources=st["sources"], synthetic=st["synthetic"]), ensure_ascii=False))
        return
    if not book.exists:
        sys.exit("no paper book — run: python -m tradinglab paper init --mode " + a.mode)
    book.load()
    if book.meta.get("synthetic") and not a.synthetic:
        svc = Services(ws, synthetic=True)
    if a.action == "step":
        book.step(svc.provider, alerts=svc.alerts())
    elif a.action == "premarket":
        print(json.dumps(c.premarket(), ensure_ascii=False))
    elif a.action == "afterhours":
        print(json.dumps(c.afterhours(), ensure_ascii=False))
    elif a.action == "tase-morning":
        print(json.dumps(c.tase_morning(), ensure_ascii=False))
    elif a.action == "tase-evening":
        print(json.dumps(c.tase_evening(), ensure_ascii=False))
    elif a.action == "missed":
        print(json.dumps(c.missed(), ensure_ascii=False))
    elif a.action == "scoreboard":                         # read-only: every paper book's record vs zero
        from . import scoreboard
        print(json.dumps(scoreboard.build(c.ws.home), ensure_ascii=False))
    elif a.action == "strategy-track":
        print(json.dumps(c.strategy_track(), ensure_ascii=False))
    elif a.action == "opening":
        print(json.dumps(c.opening(), ensure_ascii=False))
    elif a.action == "tase-live":
        print(json.dumps(c.tase_live(), ensure_ascii=False))
    elif a.action == "watch":
        print(f"watching ({a.mode}) every {a.interval}s — Ctrl+C to stop")
        while True:
            now = datetime.now(UTC)
            et = now.astimezone(cal.ET)
            sess = cal.session(et.date())
            active = sess and sess[0] - timedelta(minutes=10) <= et <= sess[1] + timedelta(minutes=30)
            if active or a.mode == "swing":
                try:
                    book.step(svc.provider, alerts=svc.alerts())
                except Exception as e:
                    print("step failed:", e)
            time.sleep(a.interval)
    elif a.action == "reset-halt":
        book.reset_halt()
        print("halt reset")
    st = book.status()
    pf = st.get("portfolio") or {}
    _banner(st["synthetic"])
    print(f"equity ₪{pf.get('equity_ils')} · settled ${pf.get('cash_settled_usd')} · unsettled ${pf.get('cash_unsettled_usd')}"
          f" · positions {len(pf.get('positions') or [])} · trades {len(st['trades'])} · last bar {st['last_bar']}")


def cmd_ui(a):
    from .ui.server import serve
    ws = _ws(a)
    svc = _svc(a, ws)

    def paper_step(mode):
        b = PaperBook(ws, mode).load()
        s = Services(ws, synthetic=bool(b.meta.get("synthetic")))
        r = b.step(s.provider, alerts=s.alerts())
        return dict(bars=r["bars"], events=len(r["events"]))

    def paper_reset(mode):
        PaperBook(ws, mode).load().reset_halt()
        return "ok"

    def scan(mode):
        ns = argparse.Namespace(home=a.home, mode=mode, symbols=None, synthetic=a.synthetic, offline=a.offline,
                                news=False, alert=True)
        r = cmd_scan(ns)
        return dict(opportunities=len(r["opportunities"]))

    def news(sym):
        svc.news_engine().report(sym)
        return "ok"

    def alert(kind, title, body):
        return svc.alerts().notify(kind, title, body, key=f"{kind}{time.time()}")
    httpd = serve(ws, dict(paper_step=paper_step, paper_reset_halt=paper_reset, scan=scan, news=news, alert=alert),
                  a.host, a.port)
    port = httpd.server_address[1]
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
    except OSError:
        ip = "127.0.0.1"
    print(f"Trading Lab UI\n  on this PC : http://127.0.0.1:{port}/?token={ws.config['ui']['token']}\n"
          f"  on phone   : http://{ip}:{port}/?token={ws.config['ui']['token']}  (same Wi-Fi)\nCtrl+C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_alert_test(a):
    ws = _ws(a)
    hub = Services(ws).alerts()
    ok = hub.notify("test", "Trading Lab", "בדיקת התראה ✅", key=str(time.time()))
    print("sent via: " + ", ".join(n.name for n in hub.notifiers) if ok else "not sent", hub.errors or "")


def cmd_strategies(a):
    for kind, names in (("day (5m)", DAY_STRATEGIES), ("swing (1d)", SWING_STRATEGIES)):
        print(kind)
        for n in names:
            c = STRATEGIES[n]
            print(f"  {n:<14} {c.title_he}   {c.params}")


def cmd_demo(a):
    """End-to-end demo on SYNTHETIC data in its own workspace — clearly labeled everywhere."""
    home = a.home if a.home != "lab" else "lab-demo"
    base = dict(home=home, synthetic=True, offline=False, symbols=",".join(load_universe()[:30]), strategies=None,
                folds=4, grid=None, date_from=None, to=None, name="demo-SYNTHETIC", days=40)
    for mode in ("swing", "day"):
        print(f"\n=== {mode}: research (walk-forward) ===")
        cmd_research(argparse.Namespace(mode=mode, **base))
        print(f"\n=== {mode}: backtest ===")
        cmd_backtest(argparse.Namespace(mode=mode, **{**base, "name": f"demo-{mode}-SYNTHETIC"}))
        print(f"\n=== {mode}: scan ===")
        cmd_scan(argparse.Namespace(mode=mode, news=False, alert=False, **{k: v for k, v in base.items()
                                                                         if k in ("home", "synthetic", "offline", "symbols")}))
        print(f"\n=== {mode}: paper book — replaying the last 30 sessions (synthetic) ===")
        ws = Workspace(home)
        book = PaperBook(ws, mode)
        prov = SyntheticProvider(seed=7)
        days = []
        d = cal.prev_trading_day(datetime.now(cal.ET).date())
        while len(days) < 30:
            days.append(d)
            d = cal.prev_trading_day(d)
        days.reverse()
        at_close = lambda day: cal.session(day)[1].astimezone(UTC) + timedelta(minutes=30)  # noqa: E731
        book.create(prov, load_universe()[:30], now=at_close(days[0]), allow_synthetic=True)
        hub = Services(ws).alerts()
        for day in days[1:]:
            book.step(prov, now=at_close(day), alerts=hub, log=lambda *x: None)
        st = book.status()
        pf = st["portfolio"]
        print(f"  equity ₪{pf['equity_ils']:,.0f} · trades {len(st['trades'])} · open positions {len(pf['positions'])}")
    print(f"\nDemo workspace ready: {os.path.abspath(home)}\nOpen the UI:  python -m tradinglab ui --home {home} --synthetic")


def cmd_cloud(a):
    """GitHub Actions entry point (see .github/workflows)."""
    from .cloud import Cloud, build_site, publish_if_alerted
    if a.action == "site":
        out = build_site(a.home, a.out, os.environ.get("GITHUB_REPOSITORY"))
        print(f"site built: {out}")
        return
    c = Cloud(a.home)
    if a.action == "run":
        r = c.run(a.mode)
        publish_if_alerted(c.ws.home)
        print(json.dumps(r, ensure_ascii=False))
    elif a.action == "research":
        print(json.dumps(c.research(a.mode), ensure_ascii=False))
    elif a.action == "kill":
        ws = Workspace(a.home)
        if a.on:
            open(ws.kill_switch, "w").write(datetime.now().isoformat())
        else:
            if os.path.exists(ws.kill_switch):
                os.remove(ws.kill_switch)
            from .robot import Robot                       # resume also lifts the drawdown lock (owner's decision)
            bot = Robot(ws.home)
            bot.resume(datetime.now().astimezone())
            bot.save(datetime.now().astimezone())
        c.alerts().notify("kill", "מתג חירום", "הופעל — הפוזיציות ייסגרו בהרצה הבאה" if a.on else "כובה",
                          key=f"kill-{time.time()}")
        print("kill switch", "ON" if a.on else "OFF")
    elif a.action == "premarket":
        print(json.dumps(c.premarket(), ensure_ascii=False))
    elif a.action == "afterhours":
        print(json.dumps(c.afterhours(), ensure_ascii=False))
    elif a.action == "tase-morning":
        print(json.dumps(c.tase_morning(), ensure_ascii=False))
    elif a.action == "tase-evening":
        print(json.dumps(c.tase_evening(), ensure_ascii=False))
    elif a.action == "missed":
        print(json.dumps(c.missed(), ensure_ascii=False))
    elif a.action == "strategy-track":
        print(json.dumps(c.strategy_track(), ensure_ascii=False))
    elif a.action == "opening":
        print(json.dumps(c.opening(), ensure_ascii=False))
    elif a.action == "tase-live":
        print(json.dumps(c.tase_live(), ensure_ascii=False))
    elif a.action == "charts":                       # owner 22.12: candle charts with the robot's entries and targets
        from . import charts
        from .data.providers import YahooProvider
        yp = next((p for p in getattr(c.provider, "providers", [c.provider]) if isinstance(p, YahooProvider)), None)
        print(json.dumps(charts.run(c.ws.home, yp or YahooProvider()), ensure_ascii=False))
    elif a.action == "ml-train":                     # research only: New York ML archive (Yahoo weekly + Alpaca back-fill)
        import time as _t
        from . import ml_us
        from .data.alpaca import AlpacaData
        out = {}
        doc = ml_us.update(c.ws.home, c.provider)
        out["yahoo_rows"] = doc.get("n_samples") if doc else None
        data = AlpacaData()
        t0 = _t.time()
        while data.available and _t.time() - t0 < 40 * 60:  # at most ~40 minutes per run, one quarter at a time
            try:
                r = ml_us.backfill(c.ws.home, data)
            except Exception as e:
                out["backfill_error"] = f"{type(e).__name__}: {str(e)[:100]}"
                break
            out["backfill"] = {k: v for k, v in r.items() if k != "note"}
            if r.get("done") or not r.get("added") and r.get("backfilled_to") is None:
                break
        print(json.dumps(out, ensure_ascii=False))
    elif a.action == "agents":                       # AI review desk, shadow mode (changes no trade)
        from . import agents
        print(json.dumps(agents.run(c.ws.home, news_fn=c.news.report, provider=c.provider), ensure_ascii=False))
    elif a.action == "watch":
        r = c.watch()
        publish_if_alerted(c.ws.home)
        print(json.dumps(r, ensure_ascii=False))
    elif a.action == "universe":
        print(json.dumps(c.build_universe(), ensure_ascii=False))
    elif a.action == "session":
        print(c.session_state())
    elif a.action == "demo-signal":
        # Example alert on a REAL stock at its REAL last price, so the chart button matches; clearly marked as a demo.
        from datetime import date as _d, timedelta as _td
        from . import radar
        from .data.http import HttpClient
        from .data.providers import YahooProvider
        sym = "AAPL"
        bars = YahooProvider(HttpClient()).daily(sym, _d.today() - _td(days=10), _d.today()).bars
        price = round(bars[-1].close, 2)
        stop = round(price * 0.97, 2)
        fx = 3.3
        for m in ("swing", "day"):
            st = (__import__("json").load(open(p_)) if os.path.exists(p_ := os.path.join(c.ws.home, "paper", m, "status.json")) else {})
            fx = (st.get("portfolio") or {}).get("fx_rate") or fx
        ev = dict(symbol=sym, price=price, stop=stop, target=round(price + 2 * (price - stop), 2), **radar.size(price, stop, fx))
        hub = c.alerts()
        ok = hub.notify("signal", "[דוגמה] " + radar.alert_title(ev),
                        "דוגמה בלבד — לא איתות אמיתי.\n" + radar.alert_text(ev), key=f"demo{time.time()}",
                        priority=5, tags=["zap"], extras=radar.alert_extras(sym), phone=True)
        r = dict(symbol=sym, outcome="target", ref_price=price, stop=stop, ret_final=round(2 * 3.0 - 0.25, 2))
        t, body = radar.exit_alert(r)
        hub.notify("exit", "[דוגמה] " + t, "דוגמה בלבד.\n" + body, key=f"demo-exit{time.time()}", priority=4,
                   extras=radar.alert_extras(sym), phone=True)
        print("alert sent" if ok else "alert NOT sent (set the NTFY_TOPIC secret)")
    elif a.action == "test-alert":
        ok = c.alerts().notify("test", "Trading Lab", "בדיקת התראה מהענן ✅", key=f"t{time.time()}")
        print("alert sent" if ok else "alert NOT sent (set the NTFY_TOPIC secret)")


def main(argv=None):
    _utf8()
    ap = argparse.ArgumentParser(prog="python -m tradinglab", description=f"Trading Lab {__version__} — simulation only")
    ap.add_argument("--home", default="lab", help="workspace folder (default ./lab)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, mode=True, data=True):
        if mode:
            p.add_argument("--mode", choices=["swing", "day"], default="swing")
        if data:
            p.add_argument("--symbols", help="comma list or file (default: universe)")
            p.add_argument("--synthetic", action="store_true", help="use SYNTHETIC data (labeled demo)")
            p.add_argument("--offline", action="store_true", help="use files saved by `fetch`")
        p.add_argument("--home", default=argparse.SUPPRESS)

    p = sub.add_parser("init", help="create workspace + config"); common(p, False, False); p.set_defaults(fn=cmd_init)
    p = sub.add_parser("doctor", help="check every free data source / alert channel"); common(p, False, False); p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("strategies", help="list the 16 strategies"); common(p, False, False); p.set_defaults(fn=cmd_strategies)
    p = sub.add_parser("fetch", help="download and store data for offline use"); common(p)
    p.add_argument("--from", dest="date_from"); p.add_argument("--to"); p.add_argument("--days", type=int, default=59)
    p.set_defaults(fn=cmd_fetch)
    p = sub.add_parser("research", help="walk-forward evidence per strategy"); common(p)
    p.add_argument("--from", dest="date_from"); p.add_argument("--to"); p.add_argument("--days", type=int, default=59)
    p.add_argument("--strategies", nargs="*"); p.add_argument("--folds", type=int, default=4)
    p.add_argument("--grid", action="append", help="strategy:param=v1,v2 (repeatable)")
    p.set_defaults(fn=cmd_research)
    p = sub.add_parser("backtest", help="portfolio backtest + HTML report"); common(p)
    p.add_argument("--from", dest="date_from"); p.add_argument("--to"); p.add_argument("--days", type=int, default=59)
    p.add_argument("--strategies", nargs="*"); p.add_argument("--name"); p.set_defaults(fn=cmd_backtest)
    p = sub.add_parser("scan", help="scan the universe for opportunities"); common(p)
    p.add_argument("--news", action="store_true", help="fetch news for top opportunities")
    p.add_argument("--alert", action="store_true", help="send top opportunities to phone"); p.set_defaults(fn=cmd_scan)
    p = sub.add_parser("news", help="news & filings report for a symbol"); common(p, False, False)
    p.add_argument("symbol"); p.set_defaults(fn=cmd_news)
    p = sub.add_parser("paper", help="paper trading: init | step | status | watch | reset-halt"); common(p)
    p.add_argument("action", choices=["init", "step", "status", "watch", "reset-halt"])
    p.add_argument("--force", action="store_true"); p.add_argument("--interval", type=int, default=300)
    p.set_defaults(fn=cmd_paper)
    p = sub.add_parser("ui", help="Hebrew management UI (phone-friendly)"); common(p, False)
    p.add_argument("--port", type=int); p.add_argument("--host", default="0.0.0.0"); p.set_defaults(fn=cmd_ui)
    p = sub.add_parser("research-vwap-pullback", help="offline A/B replay on a verified local minute archive")
    from .research_vwap_pullback import add_arguments as add_vwap_research_arguments
    add_vwap_research_arguments(p)
    p = sub.add_parser("research-daily-swing", help="offline daily momentum A/B replay")
    from .research_daily_swing import add_arguments as add_daily_swing_arguments
    add_daily_swing_arguments(p)
    p = sub.add_parser("research-daily-mean-reversion", help="offline RSI-2 versus pullback A/B replay")
    from .research_daily_mean_reversion import add_arguments as add_daily_mean_arguments
    add_daily_mean_arguments(p)
    p = sub.add_parser("research-rsi2-limit", help="offline strict RSI-2 open versus one-day limit dip A/B")
    from .research_rsi2_limit import add_arguments as add_rsi2_limit_arguments
    add_rsi2_limit_arguments(p)
    p = sub.add_parser("alert-test", help="send a test notification"); common(p, False, False); p.set_defaults(fn=cmd_alert_test)
    p = sub.add_parser("cloud", help="GitHub Actions jobs: run | research | site | kill | test-alert"); common(p, True, False)
    p.add_argument("action", choices=["run", "research", "site", "kill", "test-alert", "demo-signal", "session", "watch", "premarket", "afterhours", "tase-morning", "tase-evening", "tase-live", "missed", "strategy-track", "opening", "universe", "agents", "ml-train", "charts", "scoreboard"])
    p.add_argument("--out", default="site"); p.add_argument("--on", action="store_true")
    p.set_defaults(fn=cmd_cloud)
    from .brain.cli import add_parser as _brain
    _brain(sub, common)
    from .opening_watch_replay import add_parser as _opening_watch_replay
    _opening_watch_replay(sub)
    p = sub.add_parser("demo", help="full end-to-end demo on SYNTHETIC data (separate workspace)"); common(p, False, False)
    p.set_defaults(fn=cmd_demo)
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, ProviderError, FileNotFoundError) as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
