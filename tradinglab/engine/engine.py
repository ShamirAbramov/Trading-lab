"""Event-driven multi-symbol portfolio engine (shared core of DayEngine and SwingEngine).

Timeline per timestamp t (all symbols that have a bar at t):
  1. new trading day -> settle cash (T+1), reset daily risk counters, day mode drops stale entry orders
  2. per symbol, at the bar OPEN: data sanity check, forced session exit (day mode),
     pending exits, pending entries (risk gate -> sizing -> fill with spread+slippage+commission)
  3. per symbol, INTRABAR exits, pessimistic stop-first: gap stop, gap target, stop, target
  4. per symbol, at the bar CLOSE: strategies update and may emit Buy/Sell for the NEXT bar;
     trailing stops and time stops are updated
  5. candidate entries across symbols are ranked and queued within free position slots
  6. mark-to-market, drawdown halt check, equity point recorded
No component ever reads a bar after the current one.
"""
from __future__ import annotations

import heapq
from ..paper_audit import eligible, tie_key
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..core import calendar as cal
from ..core.bars import Bar, Series
from ..core.costs import CostModel
from ..core.fx import FxSeries
from ..strategies import STRATEGIES, Buy, Context, Sell, SessionInfo, make_strategy
from .portfolio import Portfolio, Position
from .risk import REASONS_HE, RiskConfig, RiskManager

EXIT_HE = {"stop": "סטופ", "gap_stop": "סטופ בגאפ", "target": "יעד", "gap_target": "יעד בגאפ",
           "session_flat": "סגירה לפני סוף המסחר", "session_flat_late": "סגירה באיחור (חוסר נתונים)",
           "signal_exit": "אות יציאה", "time_stop": "סטופ זמן", "earnings_exit": "יציאה לפני דוחות",
           "kill_switch": "מתג חירום", "end_of_data": "סוף נתונים"}


@dataclass
class EngineConfig:
    mode: str = "swing"                        # "day" | "swing"
    start_ils: float = 20000.0
    costs: CostModel = field(default_factory=CostModel)
    fx: FxSeries = field(default_factory=lambda: FxSeries(fixed=3.7, source="fixed 3.7 (assumption)"))
    risk: Optional[RiskConfig] = None
    account: str = "cash"                      # "cash" (settled funds only) | "margin"
    t_plus: int = 1
    fractional: bool = False
    last_entry_min: int = 30                   # day: no entries in the last N minutes
    flat_min: int = 5                          # day: flatten N minutes before the close
    exit_before_earnings: bool = True          # swing: exit at the open when entering earnings window
    kill_switch_path: Optional[str] = None
    kill_flatten: bool = True

    def __post_init__(self):
        if self.mode not in ("day", "swing"):
            raise ValueError("mode must be 'day' or 'swing'")
        if self.account not in ("cash", "margin"):
            raise ValueError("account must be 'cash' or 'margin'")
        if self.risk is None:
            self.risk = RiskConfig.for_mode(self.mode)


def _split_ratio(prev_close: float, open_: float):
    """If the jump looks like a stock split (n:1 or 1:n), return the share multiplier, else None."""
    r = prev_close / open_
    for n in (2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50):
        for k in (n, 1 / n):
            if abs(r / k - 1) < 0.06:
                return k
    return None


class _SymState:
    __slots__ = ("strats", "day", "open", "prev_close", "last_close", "high", "low", "cum_v", "pv", "idx",
                 "rv_hist", "dollar_days", "cur_dollar", "pend_entry", "pend_exit", "bars", "sess")

    def __init__(self, strats):
        self.strats = strats
        self.day = None
        self.open = self.prev_close = self.last_close = None
        self.high = self.low = None
        self.cum_v = self.pv = 0.0
        self.idx = 0
        self.rv_hist: Dict[int, deque] = {}
        self.dollar_days = deque(maxlen=20)
        self.cur_dollar = 0.0
        self.pend_entry = None
        self.pend_exit = None
        self.bars = 0
        self.sess = None

    def adv(self):
        return sum(self.dollar_days) / len(self.dollar_days) if self.dollar_days else None


class Engine:
    def __init__(self, cfg: EngineConfig, strategies: Iterable, symbols: Iterable[str],
                 blackout_fn: Optional[Callable[[str, date], bool]] = None,
                 news_risk_fn: Optional[Callable[[str, date], str]] = None,
                 priority_fn: Optional[Callable[[str, str], float]] = None):
        self.cfg = cfg
        self.strategy_specs: List[Tuple[str, dict]] = []
        for s in strategies:
            name, params = (s, {}) if isinstance(s, str) else s
            cls = STRATEGIES.get(name)
            if cls is None:
                raise ValueError(f"unknown strategy {name}")
            if cls.kind != cfg.mode:
                raise ValueError(f"strategy {name} is a {cls.kind} strategy; engine mode is {cfg.mode}")
            self.strategy_specs.append((name, dict(params)))
        if not self.strategy_specs:
            raise ValueError("no strategies")
        self.state: Dict[str, _SymState] = {}
        for sym in symbols:
            self.add_symbol(sym)
        self.blackout_fn, self.news_risk_fn, self.priority_fn = blackout_fn, news_risk_fn, priority_fn
        self.portfolio: Optional[Portfolio] = None
        self.risk: Optional[RiskManager] = None
        self.day: Optional[date] = None
        self.last_time: Optional[datetime] = None
        self.trading = True
        self.trades: List[dict] = []
        self.events: List[dict] = []
        self.equity: List[tuple] = []
        self.daily_equity: Dict[str, float] = {}
        self.signals = 0
        self.last_signals: Dict[str, tuple] = {}   # symbol -> (time, strategy, Buy, close) of latest signal
        self.synthetic = False
        self.sources = set()

    # ---------------------------------------------------------------- setup
    def add_symbol(self, sym: str):
        sym = sym.upper()
        if sym not in self.state:
            self.state[sym] = _SymState({n: make_strategy(n, **p) for n, p in self.strategy_specs})

    def _init_portfolio(self, d: date):
        c = self.cfg
        self.portfolio = Portfolio(c.start_ils, c.fx, c.costs, d, c.account, c.t_plus, c.fractional)
        self.risk = RiskManager(c.risk, self.portfolio.equity_usd(), c.account, c.kill_switch_path,
                                self.blackout_fn, self.news_risk_fn)
        self._event(None, "start", f"תיק נפתח: ₪{c.start_ils:,.0f} → ${self.portfolio.cash:,.2f} "
                                   f"(שער {self.portfolio.start_rate}, עלות המרה ${self.portfolio.fx_costs_usd:,.2f})")

    def _event(self, t, kind, msg, symbol=None, **data):
        self.event_seq = getattr(self, "event_seq", len(self.events)) + 1
        self.events.append(dict(seq=self.event_seq, time=(t or self.last_time).isoformat() if (t or self.last_time) else None,
                                kind=kind, symbol=symbol, message=msg, **data))

    def trim(self, events: int = 3000, equity: int = 3000):
        """Bound memory/pickle size for long-running paper books (daily_equity and trades are kept)."""
        self.events = self.events[-events:]
        self.equity = self.equity[-equity:]

    # ---------------------------------------------------------------- main entry points
    def run(self, series: List[Series], until: Optional[datetime] = None, close_at_end: bool = True) -> dict:
        self.feed(series, until)
        if close_at_end:
            self.close_all("end_of_data")
        return self.result()

    def feed(self, series: List[Series], until: Optional[datetime] = None) -> int:
        """Process every bar newer than the last processed timestamp (paper trading uses this)."""
        streams = []
        for s in series:
            self.add_symbol(s.symbol)
            self.synthetic |= s.synthetic
            self.sources.add(s.source)
            bars = [b for b in s.bars if (self.last_time is None or b.time > self.last_time)
                    and (until is None or b.time <= until)]
            if bars:
                streams.append([(b.time, s.symbol, b) for b in bars])  # list, not a lazy genexpr (late binding)
        n = 0
        group_t, group = None, {}
        for t, sym, b in heapq.merge(*streams, key=lambda x: (x[0], x[1])):
            if t != group_t and group:
                self.process(group_t, group)
                n += len(group)
                group = {}
            group_t = t
            group[sym] = b
        if group:
            self.process(group_t, group)
            n += len(group)
        return n

    # ---------------------------------------------------------------- one timestamp
    def process(self, t: datetime, bars: Dict[str, Bar]):
        et = cal.to_et(t)
        d = et.date()
        if self.portfolio is None:
            self._init_portfolio(d)
        self.last_time = t
        if d != self.day:
            self._new_day(d)
        pf, risk, cfg = self.portfolio, self.risk, self.cfg
        sess_bounds = cal.session(d)
        kill = risk.kill_switch()

        # --- opens
        for sym in sorted(bars):
            b, st = bars[sym], self.state[sym]
            self._session_update(st, b, et, d, sess_bounds)
            if st.prev_close and abs(b.open / st.prev_close - 1) > cfg.risk.max_gap_pct and st.idx == 0:
                k = _split_ratio(st.prev_close, b.open)
                pos0 = pf.positions.get(sym)
                if k and pos0:
                    # split-adjusted data: rescale the open position instead of a fake gap stop
                    pos0.qty, pos0.entry, pos0.stop = pos0.qty * k, pos0.entry / k, pos0.stop / k
                    pos0.target = None if pos0.target is None else pos0.target / k
                    pos0.trail_dist = None if pos0.trail_dist is None else pos0.trail_dist / k
                    if getattr(pos0, "be_trigger", None) is not None:
                        pos0.be_trigger /= k
                    pos0.mfe, pos0.mae, pos0.last = pos0.mfe / k, pos0.mae / k, pos0.last / k
                    self._event(t, "data_warning", f"{sym}: זוהה פיצול מניה ({k:g}:1) — הפוזיציה הותאמה", sym)
                risk.flag_data(sym, d)
                self._event(t, "data_warning", f"{sym}: פער פתיחה חריג {100 * (b.open / st.prev_close - 1):.1f}% "
                                               f"— כניסות נחסמו היום (בדוק פיצול/שגיאת נתונים)", sym)
            pos = pf.positions.get(sym)
            if pos and kill and cfg.kill_flatten:
                self._exit(sym, b.open, "kill_switch", t, d, market=True)
                pos = None
            if pos and cfg.mode == "day" and st.sess.minutes_to_close <= cfg.flat_min:
                self._exit(sym, b.open, "session_flat", t, d, market=True)
                pos = None
            if pos and st.pend_exit:
                self._exit(sym, b.open, st.pend_exit, t, d, market=True)
                pos = None
            st.pend_exit = None
            if st.pend_entry is not None and pos is None:
                self._try_entry(sym, st, b, t, d)
            st.pend_entry = None

        # --- intrabar exits
        for sym in sorted(bars):
            pos = pf.positions.get(sym)
            if not pos:
                continue
            b = bars[sym]
            if b.open <= pos.stop:
                self._exit(sym, b.open, "gap_stop", t, d, market=True, stop=True)
            elif pos.target is not None and b.open >= pos.target and pos.opened != t:
                self._exit(sym, b.open, "gap_target", t, d, market=False)
            elif b.low <= pos.stop:
                self._exit(sym, pos.stop, "stop", t, d, market=True, stop=True)
            elif pos.target is not None and b.high >= pos.target:
                self._exit(sym, pos.target, "target", t, d, market=False)
            else:
                pos.mfe, pos.mae = max(pos.mfe, b.high), min(pos.mae, b.low)

        # --- closes: strategies, trailing/time stops
        candidates = []
        for sym in sorted(bars):
            b, st = bars[sym], self.state[sym]
            st.last_close = b.close
            st.bars += 1
            if sym == "SPY" and cfg.mode == "swing":           # market regime: SPY vs its 200-day average
                if getattr(self, "_regime_sma", None) is None:
                    from ..core.indicators import SMA
                    self._regime_sma = SMA(200)
                m200 = self._regime_sma.update(b.close)
                if m200 is not None:
                    ok_now = b.close > m200
                    if ok_now != getattr(risk, "regime_ok", True):
                        self._event(t, "regime", "השוק חזר מעל ממוצע 200 — כניסות סווינג מותרות" if ok_now
                                    else "S&P 500 ירד מתחת לממוצע 200 יום — כניסות סווינג חדשות נחסמות", "SPY")
                    risk.regime_ok = ok_now
            if sym == "SPY":                                     # circuit breaker on a market shock
                ref = st.sess.prev_close if cfg.mode == "day" else getattr(self, "_spy_prev", None)
                lim = getattr(cfg.risk, "shock_pct", 0.02) * (1.0 if cfg.mode == "day" else 1.5)
                if ref and b.close <= ref * (1 - lim) and getattr(risk, "shock_until", None) != (
                        d if cfg.mode == "day" else cal.next_trading_day(d, 1)):
                    risk.shock_until = d if cfg.mode == "day" else cal.next_trading_day(d, 1)
                    self._event(t, "shock", f"בלם חירום: S&P 500 ירד {100 * (b.close / ref - 1):.1f}% — "
                                            f"אין כניסות חדשות {'עד סוף היום' if cfg.mode == 'day' else 'עד מחר'}", "SPY")
                self._spy_prev = b.close
            pos = pf.positions.get(sym)
            if pos:
                pos.last = b.close
                pos.bars_held += 1
                if pos.trail_dist:
                    ref = max(pos.mfe, b.high) if getattr(pos, "trail_ref", "close") == "high" else b.close
                    pos.stop = max(pos.stop, ref - pos.trail_dist)
                be = getattr(pos, "be_trigger", None)
                if be is not None and b.close >= be:
                    pos.stop = max(pos.stop, pos.entry)
                if pos.time_stop and pos.bars_held >= pos.time_stop:
                    st.pend_exit = "time_stop"
            best = None
            for name, strat in st.strats.items():
                ctx = Context(sym, b, et, st.sess, pos is not None, pos.entry if pos else None,
                              pos.bars_held if pos else 0)
                act = strat.on_bar(ctx)
                if isinstance(act, Sell) and pos and pos.strategy == name:
                    st.pend_exit = st.pend_exit or "signal_exit"
                elif isinstance(act, Buy) and not pos:
                    self.signals += 1
                    log = getattr(self, "signal_log", None)
                    if log is None:
                        log = self.signal_log = {}
                    log.setdefault(sym, deque(maxlen=60)).append((t, name))   # every strategy that fired (confluence)
                    if not eligible(self, name, t):
                        continue
                    pri = act.score + (self.priority_fn(sym, name) if self.priority_fn else 0.0)
                    if (best is None or pri > best[0] or
                            (pri == best[0] and getattr(self, "proof_rules", None) is not None
                             and tie_key(t, sym, name) < tie_key(t, sym, best[1]))):
                        best = (pri, name, act)
            if best:
                self.last_signals[sym] = (t, best[1], best[2], b.close)
            if best and self.trading:
                candidates.append((best[0], sym, best[1], best[2], b))
        if candidates and self.trading:
            free = cfg.risk.max_positions - len(pf.positions) - sum(
                1 for s in self.state.values() if s.pend_entry is not None)
            proof = getattr(self, "proof_rules", None) is not None
            ranked = sorted(candidates, key=lambda x: (-x[0], tie_key(t, x[1], x[2]) if proof else b""))
            for pri, sym, name, act, b in ranked:
                if getattr(self, "proof_rules", None) is not None:   # proof book only (Claude review 22.12)
                    if not hasattr(self, "selection"):
                        self.selection = []
                    self.selection.append(dict(time=t.isoformat(), symbol=sym, strategy=name,
                                               priority=pri, score=act.score, decision="max_positions"))
                    if len(self.selection) > 500:
                        del self.selection[:-500]
                if free <= 0:
                    risk.rejections["max_positions"] += 1
                    continue
                if cfg.mode == "day":
                    st = self.state[sym]
                    bar_min = self._bar_minutes(st)
                    if st.sess.minutes_to_close - bar_min < cfg.last_entry_min:
                        if getattr(self, "proof_rules", None) is not None:
                            self.selection[-1]["decision"] = "after_cutoff"
                        risk.rejections["after_cutoff"] += 1
                        continue
                if getattr(self, "proof_rules", None) is not None:
                    self.selection[-1]["decision"] = "queued"
                self.state[sym].pend_entry = (name, act, t)
                free -= 1
                self._event(t, "signal", f"איתות קנייה {sym} — {STRATEGIES[name].title_he} ({act.tag})", sym,
                            strategy=name, price=b.close, score=round(act.score, 2))

        # --- mark to market
        eq = pf.equity_usd()
        if risk.mark(eq):
            self._event(t, "halt", f"המסחר נעצר: ירידה של {100 * cfg.risk.max_drawdown_halt_pct:.0f}% מהשיא")
        eq_ils = eq * cfg.fx.rate(d)
        self.equity.append((t.isoformat(), round(eq_ils, 2), round(eq, 2)))
        self.daily_equity[d.isoformat()] = round(eq_ils, 2)

    # ---------------------------------------------------------------- helpers
    def _bar_minutes(self, st) -> float:
        return 390.0 if self.cfg.mode == "swing" else 5.0

    def _new_day(self, d: date):
        self.day = d
        pf, risk = self.portfolio, self.risk
        released = pf.settle(d)
        risk.new_day(d, pf.equity_usd())
        for sym, st in self.state.items():
            if self.cfg.mode == "day":
                st.pend_entry = None
                if sym in pf.positions:
                    st.pend_exit = "session_flat_late"
            elif (sym in pf.positions and self.cfg.exit_before_earnings and self.blackout_fn
                  and self.blackout_fn(sym, d)):
                st.pend_exit = "earnings_exit"
        if released:
            self._event(None, "settlement", f"סליקה: ${released:,.2f} הפכו לזמינים")

    def _session_update(self, st: _SymState, b: Bar, et: datetime, d: date, bounds):
        if st.day != d:
            if st.day is not None:
                st.dollar_days.append(st.cur_dollar)
                st.prev_close = st.last_close
            st.day, st.open, st.high, st.low = d, b.open, b.high, b.low
            st.cum_v = st.pv = st.cur_dollar = 0.0
            st.idx = 0
        else:
            st.idx += 1
            st.high, st.low = max(st.high, b.high), min(st.low, b.low)
        st.cum_v += b.volume
        st.pv += b.volume * (b.high + b.low + b.close) / 3
        st.cur_dollar += b.volume * b.close
        if self.cfg.mode == "day" and bounds:
            mfo = (et - bounds[0]).total_seconds() / 60
            mtc = (bounds[1] - et).total_seconds() / 60
        else:
            mfo, mtc = 0.0, 390.0
        key = int(mfo // 5)
        hist = st.rv_hist.setdefault(key, deque(maxlen=10))
        rvol = (st.cum_v / (sum(hist) / len(hist))) if len(hist) >= 3 and sum(hist) > 0 else None
        hist.append(st.cum_v)
        vwap = st.pv / st.cum_v if st.cum_v > 0 else b.close
        st.sess = SessionInfo(d, st.open, st.prev_close, mfo, mtc, st.high, st.low, vwap, st.cum_v, st.idx, rvol)

    def _try_entry(self, sym, st: _SymState, b: Bar, t, d):
        name, act, created = st.pend_entry
        pf, risk, cfg = self.portfolio, self.risk, self.cfg
        adv = st.adv()

        def reject(reason):
            risk.rejections[reason] += 1
            self._event(t, "rejected", f"{sym}: כניסה נדחתה — {REASONS_HE.get(reason, reason)}", sym,
                        strategy=name, reason=reason)

        if not self.trading:
            return
        if not eligible(self, name, created):
            return reject("evidence")
        if cfg.mode == "day" and st.sess.minutes_to_close < cfg.last_entry_min:
            return reject("after_cutoff")
        ok, reason = risk.check(sym, d, pf.equity_usd(), pf.positions, b.open, adv, cfg.mode == "day")
        if not ok:
            return self._event(t, "rejected", f"{sym}: כניסה נדחתה — {REASONS_HE.get(reason, reason)}", sym,
                               strategy=name, reason=reason)
        costs = cfg.costs
        fill = costs.buy_price(b.open, adv)
        if act.stop_price is not None:
            stop = act.stop_price
        elif act.stop_dist is not None:
            stop = fill - act.stop_dist
        else:
            stop = fill * (1 - (act.stop_pct or 0.02))
        if not 0 < stop < fill:
            return reject("bad_stop")
        stop_fill = costs.sell_price(stop, adv, stop=True)
        per_share = fill - stop_fill
        equity = pf.equity_usd()
        budget = equity * cfg.risk.risk_per_trade_pct
        day_left = cfg.risk.daily_loss_limit_pct * risk.start_equity + risk.day_pnl
        budget = min(budget, day_left)
        if budget <= 0:
            return reject("daily_loss")
        q = budget / per_share
        for _ in range(3):
            fees = costs.buy_fees(q, fill) + costs.sell_fees(q, stop_fill)
            q = max(0.0, (budget - fees) / per_share)
        heat = sum(max(0.0, p.qty * ((p.last or p.entry) - p.stop)) for p in pf.positions.values())
        heat_left = getattr(cfg.risk, "max_heat_pct", 0.03) * equity - heat
        if heat_left <= 0:
            return reject("heat")
        q = min(q, heat_left / per_share)                       # never exceed the portfolio-wide risk cap
        q_cap = cfg.risk.max_position_pct * equity / fill
        bp = pf.buying_power()
        q_cash = max(0.0, (bp - costs.buy_fees(min(q, q_cap), fill)) / fill)
        qty = pf.round_qty(min(q, q_cap, q_cash))
        if qty <= 0:
            return reject("no_cash" if q_cash < 1 and q >= 1 else "size_zero")
        efee = costs.buy_fees(qty, fill)
        if qty * fill + efee > bp:
            qty = pf.round_qty((bp - efee) / fill)
            if qty <= 0:
                return reject("no_cash")
            efee = costs.buy_fees(qty, fill)
        if act.target_price is not None and act.target_price > fill:
            target = act.target_price
        elif act.target_r:
            target = fill + act.target_r * (fill - stop)
        else:
            target = None
        risk_usd = qty * per_share + efee + costs.sell_fees(qty, stop_fill)
        be_trigger = fill + act.breakeven_r * (fill - stop) if act.breakeven_r else None
        pos = Position(sym, qty, fill, efee, stop, target, act.trail_dist, act.time_stop, t, name, act.tag,
                       risk_usd, adv=adv, be_trigger=be_trigger, trail_ref=act.trail_ref or "close")
        pf.open(pos)
        risk.on_open()
        self._event(t, "entry", f"נכנסנו ל-{sym}: {qty:g} מניות ב-${fill:,.2f}, סטופ ${stop:,.2f}"
                                + (f", יעד ${target:,.2f}" if target else ""), sym, strategy=name,
                    qty=qty, price=round(fill, 4), stop=round(stop, 4), target=target and round(target, 4),
                    risk_usd=round(risk_usd, 2))

    def _exit(self, sym, ref_price, reason, t, d, market=True, stop=False):
        pf, costs = self.portfolio, self.cfg.costs
        pos = pf.positions[sym]
        price = costs.sell_price(ref_price, pos.adv, stop=stop) if market else costs.limit_sell_price(ref_price)
        p, pnl, fees = pf.close(sym, price, d)
        rate = self.cfg.fx.rate(d)
        day_trade = cal.to_et(p.opened).date() == d
        self.risk.on_close(pnl, day_trade, d)
        tr = dict(symbol=sym, strategy=p.strategy, tag=p.tag, entry_time=p.opened.isoformat(), exit_time=t.isoformat(),
                  qty=p.qty, entry=round(p.entry, 4), exit=round(price, 4), stop=round(p.stop, 4),
                  target=None if p.target is None else round(p.target, 4), pnl_usd=round(pnl, 2),
                  pnl_ils=round(pnl * rate, 2), fees_usd=round(p.entry_fees + fees, 2),
                  r_multiple=round(pnl / p.risk_usd, 3) if p.risk_usd > 0 else None,
                  ret_pct=round(100 * pnl / (p.qty * p.entry), 3), bars_held=p.bars_held, reason=reason,
                  mfe_pct=round(100 * (max(p.mfe, price) / p.entry - 1), 3),
                  mae_pct=round(100 * (min(p.mae, price) / p.entry - 1), 3), day_trade=day_trade)
        self.trades.append(tr)
        icon = "✅" if pnl > 0 else "❌"
        self._event(t, "exit", f"{icon} יצאנו מ-{sym} ({EXIT_HE.get(reason, reason)}): ${pnl:,.2f} "
                               f"(₪{pnl * rate:,.0f}, {tr['r_multiple']}R)", sym, strategy=p.strategy,
                    reason=reason, pnl_usd=tr["pnl_usd"], pnl_ils=tr["pnl_ils"])

    def close_all(self, reason: str):
        if not self.portfolio:
            return
        for sym in list(self.portfolio.positions):
            st = self.state[sym]
            self._exit(sym, st.last_close, reason, self.last_time, self.day, market=True)
        if self.equity:
            eq = self.portfolio.equity_usd()
            self.equity[-1] = (self.equity[-1][0], round(eq * self.cfg.fx.rate(self.day), 2), round(eq, 2))
            self.daily_equity[self.day.isoformat()] = self.equity[-1][1]

    # ---------------------------------------------------------------- output
    def result(self) -> dict:
        pf = self.portfolio
        return dict(
            mode=self.cfg.mode,
            strategies=[STRATEGIES[n](**p).describe() for n, p in self.strategy_specs],
            symbols=sorted(self.state),
            synthetic=self.synthetic,
            sources=sorted(self.sources),
            start=self.equity[0][0] if self.equity else None,
            end=self.equity[-1][0] if self.equity else None,
            start_ils=self.cfg.start_ils,
            start_usd=pf.start_usd if pf else None,
            start_fx=pf.start_rate if pf else None,
            trades=self.trades,
            equity=self.equity,
            daily_equity=self.daily_equity,
            signals=self.signals,
            events=self.events[-2000:],
            portfolio=pf.snapshot(self.day or getattr(pf, 'start_day', None) or date.today()) if pf else None,
            risk=self.risk.status() if self.risk else None,
            config=dict(mode=self.cfg.mode, account=self.cfg.account, t_plus=self.cfg.t_plus,
                        fractional=self.cfg.fractional, costs=asdict(self.cfg.costs), risk=asdict(self.cfg.risk),
                        fx_source=self.cfg.fx.source, last_entry_min=self.cfg.last_entry_min,
                        flat_min=self.cfg.flat_min),
        )


# ---------------------------------------------------------------- the two engines
class DayEngine(Engine):
    """Intraday: 5-minute bars, flat before the close, no entries in the last 30 min, PDT aware."""
    def __init__(self, cfg: Optional[EngineConfig] = None, strategies=None, symbols=(), **kw):
        cfg = cfg or EngineConfig(mode="day")
        if cfg.mode != "day":
            raise ValueError("DayEngine needs mode='day'")
        from ..strategies import DAY_STRATEGIES
        super().__init__(cfg, strategies or DAY_STRATEGIES, symbols, **kw)


class SwingEngine(Engine):
    """Swing: daily bars, multi-day holds, trailing/time stops, exits before earnings."""
    def __init__(self, cfg: Optional[EngineConfig] = None, strategies=None, symbols=(), **kw):
        cfg = cfg or EngineConfig(mode="swing")
        if cfg.mode != "swing":
            raise ValueError("SwingEngine needs mode='swing'")
        from ..strategies import SWING_STRATEGIES
        super().__init__(cfg, strategies or SWING_STRATEGIES, symbols, **kw)
