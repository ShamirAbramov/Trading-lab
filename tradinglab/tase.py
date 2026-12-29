"""Tel Aviv catch-up strategy for Israeli dual-listed stocks (paper). Our own research, not a known indicator.

Idea: the same company trades in New York every evening while Tel Aviv is closed. Next morning Tel Aviv opens.
'Implied' Tel Aviv price = last New York close x ratio x USD/ILS (ratio = median relation of the two listings).
If Tel Aviv OPENS at least 1% BELOW the implied price -> buy at the open, sell at the close (it tends to catch up);
1% ABOVE -> the opposite (short; many retail brokers can't short in Tel Aviv, so the long side is shown first).
experiments/tase_daily.py, 5 years, 13 stocks, 4,150 trades with |gap| >= 1%: +0.31% per trade after a 0.2% cost,
56% winners, both halves positive (+0.37% / +0.26%). Long side only: +0.26% (2nd half +0.12%).

Morning (~09:30 Israel time): plan with the implied price and the 'buy below' / 'short above' prices per stock.
Evening (after the Tel Aviv close): evaluates each stock from the day's real open/close and books the paper result.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from statistics import median, pstdev
from typing import Dict, List, Optional

from .core.io import read_json, write_json

PAIRS = {"FORTY": "FORTY.TA", "TEVA": "TEVA.TA", "NICE": "NICE.TA", "ESLT": "ESLT.TA", "ICL": "ICL.TA", "TSEM": "TSEM.TA",
         "NVMI": "NVMI.TA", "CAMT": "CAMT.TA", "PERI": "PERI.TA", "ORA": "ORA.TA", "AUDC": "AUDC.TA",
         "ENLT": "ENLT.TA", "ALLT": "ALLT.TA", "GILT": "GILT.TA"}
NAMES_HE = {"TEVA": "טבע", "NICE": "נייס", "ESLT": "אלביט מערכות", "ICL": "כיל", "TSEM": "טאואר", "NVMI": "נובה",
            "CAMT": "קמטק", "PERI": "פריון", "ORA": "אורמת", "AUDC": "אודיוקודס", "ENLT": "אנלייט", "ALLT": "אלוט",
            "GILT": "גילת", "FORTY": "פורמולה מערכות"}
THRESHOLD = 1.0          # % gap between the implied price and the open
TUNED_SINCE = "2026-12-15"   # owner 14.12 "תשפר את כל הפרמטרים": honest yearly re-tuning (experiments/tase_params.py)
TUNED_MIN_GAP = 0.75         # picked on the earlier years in each of 2023-2026; out of sample +156% vs +124% (sum/trade)
TUNED_MAX_GAP = 4.0          # gaps of 4-6% did worse; same walk-forward
TUNED_STOP_MULT = 3.0        # 2x stopped too many trades that came back; 3x better in 3 of 4 unseen years


def gap_range(day: str):
    """(min, max) % gap the robot trades on that Tel Aviv day."""
    if day >= TUNED_SINCE:
        return TUNED_MIN_GAP, TUNED_MAX_GAP
    return THRESHOLD, (IMPROVED_MAX_GAP if day >= IMPROVED_SINCE else MAX_GAP)
MAX_GAP = 15.0           # a bigger "gap" is a data error / corporate action, not a trade (live and evening alike)
TRADE_ILS = 3000.0       # fixed paper amount per Tel Aviv trade (owner's choice 13.12, was "split the morning money":
                         # on the best day, 7 signals, each got only ₪1,401). Less only if the account lacks the cash.
COST = 0.2               # % round trip
POSITION_ILS = 10000.0   # starting paper position per trade
MIN_TURNOVER_ILS = 5e6   # skip thin stocks: their Yahoo "open" is not a price we could really trade at.
                         # experiments/tase_stale.py (9.12): Perion ~₪9k/day, Allot ~₪5k/day, AudioCodes ~₪8k/day on
                         # the Tel Aviv board — their big paper wins are not tradeable; the liquid names alone ≈ 0.
ACCOUNT_SINCE = "2026-12-10"   # first Tel Aviv day booked into the robot's one account (earlier days: tracking only)
START_ILS = 20000.0      # the Tel Aviv book; each trade uses half of its CURRENT value (grows with profits)


def _path(home):
    return os.path.join(home, "tase.json")


def ratio(us_bars, ta_bars, fx_bars, n: int = 250) -> Optional[float]:
    U = {b.time.date(): b.close for b in us_bars}
    F = {b.time.date(): b.close for b in fx_bars}
    ks = [b.close / F[b.time.date()] / U[b.time.date()] for b in ta_bars[-n:]
          if b.time.date() in U and b.time.date() in F and U[b.time.date()] and F[b.time.date()]]
    return median(ks) if len(ks) >= 30 else None


def last_us_session(now: datetime) -> date:
    """The New York trading day whose close is the latest one before `now`."""
    from .core import calendar as cal
    d = now.astimezone(cal.ET).date()
    sess = cal.session(d) if cal.is_trading_day(d) else None
    return d if sess and now >= sess[1] else cal.prev_trading_day(d)


def fresh_us_close(bar_day: date, now: datetime) -> bool:
    """Money guard (owner 19.12): plan a stock only when its New York close is the latest session's. A missing
    day in the data made 16.12's plan use 14.12's close, so the 'gap' was partly a day of New York news."""
    return bar_day >= last_us_session(now)


# Owner 25.12 "כן, להחליף" (his 23.12 rule: no fixed stock lists): from PAIRS_DAILY_SINCE the robot re-picks its Tel
# Aviv pairs every morning from the roster (lab/tase_universe.json): a share counts when the same ticker trades in New
# York and TA close / (US close x USD/ILS) stays within 10% of its own 250-day median on 95% of the days (a real dual
# listing, not a ticker clash; experiments/ta_dual.py). PAIRS stays only for older days and research scripts.
PAIRS_DAILY_SINCE = "2026-12-28"
PAIRS_MAX_AGE_DAYS = 3
PAIRS_HISTORY_DAYS = 600


def dual_pairs(provider, roster: List[str], end: date) -> Dict[str, str]:
    """{New York ticker: Tel Aviv ticker} for every roster share that is a stable dual listing (see above)."""
    try:
        fx = {b.time.date(): b.close for b in provider.daily("ILS=X", end - timedelta(days=PAIRS_HISTORY_DAYS), end).bars}
    except Exception:
        return {}
    out = {}
    for ta in roster:
        if not ta.endswith(".TA"):
            continue
        us = ta[:-3]
        try:
            u = {b.time.date(): b.close for b in provider.daily(us, end - timedelta(days=PAIRS_HISTORY_DAYS), end).bars}
            if len(u) < 300:
                continue
            t = provider.daily(ta, end - timedelta(days=PAIRS_HISTORY_DAYS), end).bars
        except Exception:
            continue
        r = [b.close / (u[b.time.date()] * fx[b.time.date()]) for b in t
             if b.time.date() in u and b.time.date() in fx and u[b.time.date()] and fx[b.time.date()] and b.close]
        if len(r) < 300:
            continue
        for unit in (1.0, 100.0):
            rr = [x / unit for x in r]
            if not 0.5 < median(rr) < 2.0:
                continue
            ok = [abs(rr[i] / median(rr[i - 250:i + 1]) - 1) < 0.10 for i in range(250, len(rr))]
            if ok and sum(ok) / len(ok) >= 0.95:
                out[us] = ta
                break
    return out


def pairs_for_day(home: str, day: str, provider, roster: List[str], end: date) -> Dict[str, str]:
    """Today's pairs, picked once a day (lab/tase_pairs.json). If the pick fails, a pick at most PAIRS_MAX_AGE_DAYS
    old is kept; older than that, no pairs (no Tel Aviv plan, so no Tel Aviv trades) rather than a fixed list."""
    path = os.path.join(home, "tase_pairs.json")
    doc = read_json(path) or {}
    if doc.get("day") == day and doc.get("pairs"):
        return doc["pairs"]
    picked = dual_pairs(provider, roster, end)
    if picked:
        write_json(path, dict(day=day, picked_at=datetime.now(timezone.utc).isoformat(), pairs=picked, roster=len(roster),
                              rule="same ticker in New York; TA/(US x USD/ILS) within 10% of its 250-day median on 95% of days"))
        return picked
    if doc.get("pairs") and doc.get("day") and (date.fromisoformat(day) - date.fromisoformat(doc["day"])).days <= PAIRS_MAX_AGE_DAYS:
        return doc["pairs"]
    return {}


def plan(provider, now: datetime, fx_now: float, pairs: Optional[Dict[str, str]] = None) -> List[dict]:
    """Morning plan: implied Tel Aviv price per stock from the last New York close."""
    end = now.date() + timedelta(days=1)
    fxd = provider.daily("ILS=X", end - timedelta(days=400), end).bars
    out = []
    for us, ta in (PAIRS if pairs is None else pairs).items():
        try:
            u = provider.daily(us, end - timedelta(days=400), end).bars
            t = provider.daily(ta, end - timedelta(days=400), end).bars
        except Exception:
            continue
        k = ratio(u, t, fxd)
        if not k or not u or not t:
            continue
        if not fresh_us_close(u[-1].time.date(), now):
            continue                                       # stale New York close -> a fake gap (16.12 used 14.12's)
        thr = gap_range(now.date().isoformat())[0]
        implied = u[-1].close * k * fx_now                 # in Tel Aviv quote units (Yahoo: agorot for most)
        unit = 100.0 if k > 20 else 1.0                    # agorot -> shekels for display
        turnover = median([b.close * b.volume / unit for b in t[-20:]]) if len(t) >= 5 else 0.0
        vol = _vol20(t)
        if turnover < MIN_TURNOVER_ILS:
            continue
        out.append(dict(symbol=us, ta=ta, name=NAMES_HE.get(us, us), us_close=round(u[-1].close, 2),
                        us_day=u[-1].time.date().isoformat(), unit=unit, implied_raw=implied,
                        ta_prev_close=round(t[-1].close / unit, 2), implied=round(implied / unit, 2),
                        buy_below=round(implied / unit / (1 + thr / 100), 2),
                        short_above=round(implied / unit / (1 - thr / 100), 2),
                        expected_gap_pct=round(100 * (implied / t[-1].close - 1), 2), vol20=vol))
    out.sort(key=lambda r: -abs(r["expected_gap_pct"]))
    return out


def position_ils(home: str) -> float:
    """Half of the Tel Aviv book's current value: 10,000 at the start, then it compounds with the results."""
    doc = read_json(_path(home)) or {}
    return max(0.0, (START_ILS + ((doc.get("summary") or {}).get("pnl_ils") or 0.0)) / 2)


# Owner 26.12 "להקטין ולהכניס": from 28.12 each Tel Aviv trade is at most ₪3,000 (it was ~₪9,100: the whole account
# over the day's 2 trades) until the paper scoreboard shows the method winning (since 14.12: 28 trades, +0.08% a trade,
# 95% range -0.30% to +0.46%).
SMALL_TRADE_SINCE = "2026-12-28"
SMALL_TRADE_ILS = 3000.0
WHOLE_ACCOUNT_SINCE = "2026-12-14"   # owner's yes 14.12: the whole account each day, split over the day's trades,
WHOLE_MAX_STOCK = 0.5                # at most half the account in one stock (5 years: CAGR +24%, worst drop -13%)


def eff_mult(day: str, mult: float) -> float:
    """The manager's multiplier. From TUNED_SINCE it can only shrink a trade: with the whole account already split over
    the day's trades, x1.5 would spend more than the account (found 14.12: x1.5 after 15 lucky trades)."""
    return min(1.0, mult) if day >= WHOLE_ACCOUNT_SINCE else mult    # 14.12 live: x1.5 made ₪25,450 out of ₪19,838


def day_size(day: str, budget: float, n: int, cap: Optional[float], equity: Optional[float] = None) -> float:
    """₪ per Tel Aviv trade for that day: from WHOLE_ACCOUNT_SINCE the day's money split over its trades, at most half
    the account each; before it the fixed TRADE_ILS rule."""
    if day >= WHOLE_ACCOUNT_SINCE:
        if n <= 0:
            return 0.0
        half = WHOLE_MAX_STOCK * (equity if equity else budget)
        size = max(0.0, min(budget / n, half))
        if day >= SMALL_TRADE_SINCE:                    # owner 26.12 "להקטין ולהכניס": until the record shows an edge
            size = min(size, SMALL_TRADE_ILS)
        return size
    return trade_size(budget, n, cap)


def trade_size(budget: float, n: int, cap: Optional[float] = None) -> float:
    """₪ per Tel Aviv trade: the fixed TRADE_ILS, less only when the morning's money can't cover n of them
    (then split evenly), and never above `cap` (a third of the account)."""
    if n <= 0:
        return 0.0
    return max(0.0, min(TRADE_ILS, budget / n, cap if cap else TRADE_ILS))


def half_gap_exit(provider, ta: str, d: date, entry: float, implied_raw: float, long: bool) -> Optional[float]:
    """Shadow test of another exit (experiments/tase_exits.py, 205 signals 15.9-11.12: open->close -0.17%/trade,
    take profit at half the gap +0.06%, 76% in profit, both halves positive): sell when the price has covered half
    the way to the New York implied price, else at the close. Returns % before cost, or None without 5-minute bars."""
    from zoneinfo import ZoneInfo
    try:
        bars = [b for b in provider.intraday(ta, "5m", 3).bars if b.time.astimezone(ZoneInfo("Asia/Jerusalem")).date() == d]
    except Exception:
        return None
    if not bars or not entry:
        return None
    tgt = entry + (implied_raw - entry) / 2
    for b in bars:
        if (long and b.high >= tgt) or (not long and b.low <= tgt):
            return (1 if long else -1) * 100 * (tgt / entry - 1)
    return (1 if long else -1) * 100 * (bars[-1].close / entry - 1)


def evaluate(provider, day: str, p: List[dict], mult: float = 1.0, position: float = POSITION_ILS,
             budget: Optional[float] = None, cap: Optional[float] = None, equity: Optional[float] = None,
             live: Optional[dict] = None, fixed_sizes: Optional[dict] = None) -> List[dict]:
    """After the close: which plans triggered at the real open, and what the paper trade made.
    mult = the manager's size multiplier (0 = paused: trades are recorded at size 0 so the record keeps growing).
    From RISK_SINCE the protective stop and the day's loss stop are enforced: a live row's stop/day_stop/target exit
    (seen on 5-minute bars) wins; without one, a daily low/high through the stop counts as stopped (pessimistic)."""
    trades = []
    d = date.fromisoformat(day)
    improved = day >= IMPROVED_SINCE
    for r in p:
        if fixed_sizes is not None and r["symbol"] not in fixed_sizes:
            continue
        if improved and r.get("skip"):
            continue
        lv = (live or {}).get(r["symbol"]) or {}
        if fixed_sizes is not None and lv.get("entry_after"):
            # Late entry (from 25.12): the robot traded what it saw on the 5-minute bars, so the booking is that row.
            # Yahoo's daily .TA bar can differ from the 10:00 bar (25.12: ICL open=close=1481 vs 1502 at 10:00) and
            # must not re-test the gap or drop an admitted trade.
            pend = bool(lv.get("entry_pending"))
            t = dict(symbol=r["symbol"], name=r["name"], side=lv["side"], open=lv["open"], close=lv.get("last"),
                     implied=r["implied"], gap_diff=lv.get("gap_diff"), stop_pct=lv.get("stop_pct"),
                     entry_after=lv["entry_after"], entry=lv.get("entry"), entry_at=lv.get("entry_at"),
                     ret_pct=0.0 if pend else round(lv.get("ret_pct", 0.0) - COST, 3),
                     exit="no_fill" if pend else (lv.get("exit_reason") or "close"))
            for k in ("review_at", "desk_mult", "ret_at_review", "manage", "detection_time", "execution_basis", "exited_at"):
                if lv.get(k) is not None:
                    t[k] = lv[k]
            if lv.get("opened"):
                t["opened_at"] = lv["opened"]
            if lv.get("size_after_ils") is not None:
                t["desk_active"] = True
            trades.append(t)
            continue
        try:
            bars = provider.daily(r["ta"], d - timedelta(days=5), d + timedelta(days=1)).bars
        except Exception:
            continue
        b = next((x for x in bars if x.time.date() == d), None)
        if not b or not b.open:
            continue
        diff = 100 * (r["implied_raw"] / b.open - 1)
        unit = r.get("unit", 1.0)
        lo_gap, hi_gap = gap_range(day)
        if not (lo_gap <= abs(diff) < hi_gap):
            continue
        side = "קנייה" if diff > 0 else "שורט"
        ret = (100 * (b.close / b.open - 1) if diff > 0 else -100 * (b.close / b.open - 1)) - COST
        t = dict(symbol=r["symbol"], name=r["name"], side=side, open=round(b.open / unit, 2), close=round(b.close / unit, 2),
                 implied=r["implied"], gap_diff=round(diff, 2), ret_pct=round(ret, 3))
        tgt_hit = b.high >= r["implied_raw"] if diff > 0 else b.low <= r["implied_raw"]
        full = (100 * (r["implied_raw"] / b.open - 1) * (1 if diff > 0 else -1)) if tgt_hit else ret + COST
        t["full_gap_pct"] = round(full - COST, 3)   # sell when it reaches the New York price, else at the close
        if improved:                                 # from 14.12 this IS the robot's exit; the close is kept to compare
            t["close_pct"], t["ret_pct"], t["exit"] = t["ret_pct"], t["full_gap_pct"], ("ny_price" if tgt_hit else "close")
        if day >= RISK_SINCE:
            stop = stop_pct(provider, r, d)
            t["stop_pct"] = stop
            lv = (live or {}).get(r["symbol"]) or {}
            for k in ("review_at", "desk_mult", "ret_at_review", "manage", "detection_time", "execution_basis"):
                if lv.get(k) is not None:
                    t[k] = lv[k]
            if lv.get("size_after_ils") is not None:
                t["desk_active"] = True
            if lv.get("entry_after"):                # late entry: only the intraday path from the fill counts
                t["entry_after"], t["entry"], t["entry_at"] = lv["entry_after"], lv.get("entry"), lv.get("entry_at")
                t["ret_pct"] = round((0.0 if lv.get("entry_pending") else lv.get("ret_pct", 0.0)) - COST, 3)
                t["exit"] = lv.get("exit_reason") or ("no_fill" if lv.get("entry_pending") else "close")
                if lv.get("entry_pending"):
                    t["ret_pct"] = 0.0               # never filled: no trade, no cost
                if lv.get("exited_at"):
                    t["exited_at"] = lv["exited_at"]
            elif lv.get("exit_reason"):                # the intraday bars know the order of events
                t["ret_pct"], t["exit"] = round(lv["ret_pct"] - COST, 3), lv["exit_reason"]
                if lv.get("opened"):                 # the robot's log shows the real entry and exit times
                    t["opened_at"] = lv["opened"]
                if lv.get("exited_at"):
                    t["exited_at"] = lv["exited_at"]
            elif (b.low <= b.open * (1 - stop / 100)) if diff > 0 else (b.high >= b.open * (1 + stop / 100)):
                t["ret_pct"], t["exit"] = round(-stop - COST, 3), "stop"
        alt = half_gap_exit(provider, r["ta"], d, b.open, r["implied_raw"], diff > 0)
        if alt is not None:
            t["half_gap_pct"] = round(alt - COST, 3)          # shadow only: what "take profit at half the gap" would have made
        trades.append(t)
    if budget is not None and trades:
        position = day_size(day, budget, len(trades), cap, equity)
    for t in trades:
        size = position * eff_mult(day, mult)
        if t.get("stop_pct"):
            size = risk_size(size, t["stop_pct"], equity, day)
        if fixed_sizes is not None:
            size = fixed_sizes[t["symbol"]]  # use the actual recorded paper admission, never rescale retrospectively
        t["size_ils"] = round(size)
        t["pnl_ils"] = round(size * t["ret_pct"] / 100, 2)
        if t.pop("desk_active", None) and t.get("ret_at_review") is not None:   # the desk's size after its decision
            after = (int((live or {})[t["symbol"]]["size_after_ils"]) if fixed_sizes is not None else
                     desk_size(size, t["desk_mult"], t.get("stop_pct"), equity, day))
            t["size_after_ils"] = after
            t["pnl_ils"] = round((size * t["ret_at_review"] + after * (t["ret_pct"] - t["ret_at_review"])) / 100, 2)
    return trades


def save_plan(home, day, rows, now):
    doc = read_json(_path(home)) or dict(days={})
    doc["days"].setdefault(day, {})["plan"] = rows
    doc["days"][day]["planned_at"] = now.isoformat()
    doc["updated"] = now.isoformat()
    _finish(home, doc)


def save_market(home, day, key, snap):
    """The Tel Aviv indices next to the day (key 'market_morning' = yesterday's close, 'market' = today's). Record-only."""
    if not (snap or {}).get("indices"):
        return
    doc = read_json(_path(home)) or dict(days={})
    doc["days"].setdefault(day, {})[key] = {k: snap.get(k) for k in ("day", "regime", "regime_he", "indices")}
    _finish(home, doc)


def save_watch(home, day, rows, now):
    """Tracking only (owner 24.12): the planned stocks that opened inside the gap range, with the open and the latest
    price the delayed feed shows, and when they were first seen. Nothing is sized, admitted or booked."""
    doc = read_json(_path(home)) or dict(days={})
    dd = doc["days"].setdefault(day, {})
    w = dd.setdefault("watch", {})
    for sym, row in (rows or {}).items():
        keep = {k: row.get(k) for k in ("side", "open", "last", "gap_diff", "ret_pct", "opened") if k in row}
        first = (w.get(sym) or {}).get("first_seen") or now.isoformat()
        w[sym] = dict(keep, first_seen=first, seen_at=now.isoformat())
    dd["watch_at"] = now.isoformat()
    doc["updated"] = now.isoformat()
    _finish(home, doc)


FREEZE_EXITS_SINCE = "2026-12-30"   # 29.12: the ICL exit was alerted at -0.39% and booked at -0.33% minutes later, because
# Yahoo revised the 10:25 bar after it had ended (27.12: ~4% of stored 5-minute bars were revised within 15 minutes).
# From this day a trade that has exited keeps the exit it was first given; later bar revisions no longer change it.


def freeze_exits(day: str, live: Dict[str, dict], old: Dict[str, dict]) -> Dict[str, dict]:
    """A row that already exited (same side and fill as before) keeps its first exit, price and result."""
    if day < FREEZE_EXITS_SINCE:
        return live
    out = dict(live)
    for sym, row in live.items():
        o = (old or {}).get(sym) or {}
        if o.get("exited_at") and o.get("side") == row.get("side") and o.get("entry_at") == row.get("entry_at"):
            out[sym] = dict(o)
    return out


def save_live(home, day, live, now):
    """During the Tel Aviv session: the trades the robot opened at the open, with their latest price."""
    doc = read_json(_path(home)) or dict(days={})
    dd = doc["days"].setdefault(day, {})
    dd["live"] = live
    dd["live_at"] = now.isoformat()
    doc["updated"] = now.isoformat()
    _finish(home, doc)


RISK_SINCE = "2026-12-14"    # owner 14.12 "שיעצור באמת": the risk manager now really stops the Tel Aviv robot (paper)
STOP_VOL_MULT = 2.0          # protective stop = 2 x the stock's normal daily move (last 20 days), kept between 2% and 8%
STOP_MIN, STOP_MAX = 2.0, 8.0
RISK_TRADE = 0.02            # one trade may lose at most 2% of the account at its stop: the size is cut to fit
RISK_TRADE_3 = 0.03          # owner 14.12 "סיכון 3%": 3% of the account per trade from RISK_3_SINCE (days before keep 2%)
RISK_3_SINCE = "2026-12-15"
DAY_LOSS_STOP = 0.02         # if the day's trades together are down 2% of the account, everything still open is closed
DAY_TARGET_ILS = 200.0       # owner 20.12 "מגיעים ליעד שלנו ומפסיקים לאותו היום", amount "₪200": when the day's trades
                             # together are up ₪200, everything still open is closed and nothing new starts today
TARGET_SINCE = "2026-12-21"  # first Tel Aviv day with the daily profit target


def _vol20(bars) -> Optional[float]:
    """Normal daily move in %: spread of the last 20 daily returns."""
    c = [b.close for b in bars[-21:] if b.close]
    r = [100 * (c[i] / c[i - 1] - 1) for i in range(1, len(c))]
    return round(pstdev(r), 3) if len(r) >= 10 else None


def stop_pct(provider, r: dict, d: date) -> float:
    """The trade's protective stop in % from the entry. Uses the plan's vol20, or reads the daily bars if missing."""
    vol = r.get("vol20")
    if vol is None:
        try:
            bars = [b for b in provider.daily(r["ta"], d - timedelta(days=45), d).bars if b.time.date() < d]
            vol = _vol20(bars)
        except Exception:
            vol = None
    k = TUNED_STOP_MULT if d.isoformat() >= TUNED_SINCE else STOP_VOL_MULT
    return round(min(STOP_MAX, max(STOP_MIN, k * (vol if vol else 2.5))), 2)


def risk_rate(day: Optional[str] = None) -> float:
    """Share of the account one trade may lose at its stop: 2%, and 3% from RISK_3_SINCE."""
    return RISK_TRADE_3 if day and day >= RISK_3_SINCE else RISK_TRADE


def risk_size(size: float, stop: float, equity: Optional[float], day: Optional[str] = None) -> float:
    """Cut a trade's ₪ so that hitting its stop loses at most risk_rate(day) of the account."""
    if not equity or not stop:
        return size
    return max(0.0, min(size, risk_rate(day) * equity / (stop / 100)))


def live_rows(provider, il_day, plan_rows, budget, cap, mult=1.0, equity=None, manage=None, reviews=None,
              desk_active=False, target_ils=None, max_entries=None, fixed_sizes=None, entries=None):
    """Which planned stocks really opened 1%+ away from the New York price, from today's intraday bars
    (Yahoo .TA; prices in agorot for most). Returns {symbol: row} with open/last/return and the robot's size.
    manage: an exit method that earned authority (authority.py: "break_even" / "trailing"), else None.
    reviews: {symbol: {"at": iso time, "mult": size vs normal}} from the AI desk. The price at the first 5-minute
    bar that starts 5+ minutes after the review is recorded (ret_at_review), so the desk is judged only on what came
    after its decision. With desk_active (it earned authority) the size from that bar on is the desk's.
    entries: {symbol: iso decision time} for a late entry (owner 24.12 "תל אביב תסחר", from TASE_LATE_SINCE): the gap
    is still judged at the 10:00 open, but the paper fill is the open of the first 5-minute bar starting at or after
    the decision, and returns, stop and exits are measured from that fill. Until that bar shows up the row is pending."""
    from zoneinfo import ZoneInfo
    il = ZoneInfo("Asia/Jerusalem")
    trig = {}
    improved = il_day >= IMPROVED_SINCE
    for r in plan_rows:
        if fixed_sizes is not None and r["symbol"] not in fixed_sizes:
            continue
        if improved and r.get("skip"):
            continue                                       # a stock with a negative own record: not traded
        try:
            bars = provider.intraday(r["ta"], "5m", 2).bars
        except Exception:
            continue
        today = [b for b in bars if b.time.astimezone(il).date().isoformat() == il_day
                 and (il_day < PREOPEN_FIX_SINCE or b.time.astimezone(il).hour >= 10)]
        if il_day >= COMPLETE_BARS_SINCE:
            today = complete_bars(today, _now())
        if not today:          # 22.12: Yahoo now adds a 09:55 pre-open bar with no volume, which made the guard
            continue           # below drop every stock (21-22.12). From 23.12 bars before 10:00 are ignored.
        unit = r.get("unit") or 1.0
        o, last = today[0].open, today[-1].close
        if not o or not (today[0].volume or 0):
            continue                                       # money guard: no trade in the first bar = no real open price
        diff = 100 * ((r.get("implied_raw") or r["implied"] * unit) / o - 1)
        lo_gap, hi_gap = gap_range(il_day)
        if not (lo_gap <= abs(diff) < hi_gap):
            continue
        long = diff > 0
        sign = 1 if long else -1
        k0, sig_open, pending = 0, o, False
        when = (entries or {}).get(r["symbol"])
        if when:
            at = datetime.fromisoformat(when)
            k0 = next((k for k, b in enumerate(today) if b.time >= at), None)
            if k0 is None:
                k0, pending = len(today), True
            elif not today[k0].open:
                k0, pending = len(today), True             # Dot #50: a bar with no open is no fill evidence
            else:
                o = today[k0].open                         # the late fill: first bar from the decision on
        ret = 0.0 if pending else 100 * (last / o - 1) * sign
        exited, reason, path, stop = None, None, [], None
        if improved:                                       # sell when the price reaches the New York price
            tgt = r.get("implied_raw") or r["implied"] * unit
            risk = il_day >= RISK_SINCE
            if risk:
                stop = stop_pct(provider, r, date.fromisoformat(il_day))
                sp = o * (1 - sign * stop / 100)           # protective stop price
            floor, best = (-stop if risk else -1e9), 0.0     # % from the entry at which the trade is closed
            vw_on = il_day >= VWAP_EXIT_SINCE
            pv = vv = 0.0
            for k, b in enumerate(today):
                pv += (b.high + b.low + b.close) / 3 * (b.volume or 0)
                vv += b.volume or 0
                if k < k0:
                    continue                               # before the late fill: no position yet
                lo = 100 * ((b.low if long else b.high) / o - 1) * sign
                if lo <= floor:                            # same bar as target: count the stop (pessimistic)
                    ret, exited = floor, b.time.isoformat()
                    reason = "stop" if risk and floor <= -stop else "manager"
                    break
                if (long and b.high >= tgt) or (not long and b.low <= tgt):
                    ret, exited, reason = 100 * (tgt / o - 1) * sign, b.time.isoformat(), "ny_price"
                    break
                if vw_on and k >= 3 and vv and (b.close - pv / vv) * sign < 0:
                    # owner 14.12 "היינו צריכים לצאת הרבה לפני ולא לחכות לסטופ": out at the first 5-min close on
                    # the wrong side of VWAP after the first 15 min (experiments/early_exit.py: the only early exit
                    # that was better in both halves of 59 sessions, -0.10% -> 0.00% a trade at 0.2% cost)
                    ret, exited, reason = 100 * (b.close / o - 1) * sign, (b.time + timedelta(minutes=5)).isoformat(), "vwap"
                    break
                path.append((b.time.isoformat(), 100 * (b.close / o - 1) * sign))
                if manage:
                    best = max(best, 100 * ((b.high if long else b.low) / o - 1) * sign)
                    if best >= MANAGE_START:
                        floor = max(floor, 0.0 if manage == "break_even" else best / 2)
        trig[r["symbol"]] = dict(symbol=r["symbol"], ta=r["ta"], name=r["name"], side="קנייה" if long else "שורט",
                                 open=round(sig_open / unit, 2), last=round(last / unit, 2), implied=r["implied"],
                                 gap_diff=round(diff, 2), ret_pct=round(ret, 3),
                                 opened=today[0].time.isoformat(), last_time=today[-1].time.isoformat(),
                                 exited_at=exited, exit_reason=reason, stop_pct=stop, manage=manage, _path=path,
                                 spark=[round(b.close / unit, 2) for b in today][:100])   # the app's chart
        if when:
            trig[r["symbol"]].update(entry_after=when, entry_pending=pending,
                                     entry=None if pending else round(o / unit, 2),
                                     entry_at=None if pending else today[k0].time.isoformat())
        rv = (reviews or {}).get(r["symbol"])
        if rv and improved:
            at = datetime.fromisoformat(rv["at"]) + timedelta(minutes=5)
            sw = next((b for b in today if b.time >= at), None)
            if sw and (not exited or exited >= sw.time.isoformat()):
                trig[r["symbol"]].update(review_at=sw.time.isoformat(), desk_mult=rv["mult"],
                                         ret_at_review=round(100 * (sw.open / o - 1) * sign, 3))
    if max_entries is not None and fixed_sizes is None:
        selected = sorted(trig, key=lambda sym: (-abs(trig[sym]["gap_diff"]), sym))[:max(0, max_entries)]
        trig = {sym: trig[sym] for sym in selected}
    if trig:
        pos = day_size(il_day, budget, len(trig), cap, equity) * eff_mult(il_day, mult)
        for t in trig.values():
            t["size_ils"] = (fixed_sizes[t["symbol"]] if fixed_sizes is not None else
                             round(risk_size(pos, t["stop_pct"], equity, il_day) if t["stop_pct"] else pos))
        if il_day >= RISK_SINCE and equity:
            tgt = target_ils if target_ils is not None else DAY_TARGET_ILS
            _day_stop(trig, equity, tgt / equity if il_day >= TARGET_SINCE else None)
        for t in trig.values():
            t.pop("_path", None)
            t["pnl_ils"] = round(t["size_ils"] * t["ret_pct"] / 100, 2)
            if desk_active and t.get("ret_at_review") is not None:
                after = desk_size(t["size_ils"], t["desk_mult"], t["stop_pct"], equity, il_day)
                if fixed_sizes is not None or max_entries is not None:
                    after = min(t["size_ils"], after)  # the shared-cap ledger never admits extra capital later
                t["size_after_ils"] = after
                t["pnl_ils"] = round((t["size_ils"] * t["ret_at_review"] + after * (t["ret_pct"] - t["ret_at_review"])) / 100, 2)
    return trig


MANAGE_START = 1.0     # % gain after which a trade manager with authority starts protecting the trade


def desk_size(size: float, m: float, stop: Optional[float], equity: Optional[float], day: Optional[str] = None) -> int:
    """The desk's size from its decision on: the robot's size x its multiple (0 to 1.5), within the hard limits."""
    s = size * max(0.0, min(1.5, m))
    if equity:
        s = min(s, WHOLE_MAX_STOCK * equity)
    if stop:
        s = risk_size(s, stop, equity, day)
    return round(s)


def _day_stop(trig: Dict[str, dict], equity: float, target: Optional[float] = None) -> Optional[str]:
    """Walk the day bar by bar: when the trades together (closed at their exit, open at the bar's close) are down
    DAY_LOSS_STOP of the account, close every trade still open at that bar's close. With `target` (a share of the
    account), the same when they are UP that much: the day's goal is reached, the rest is closed (exit "day_target").
    Returns that time, if any."""
    times = sorted({tm for t in trig.values() for tm, _ in t["_path"]})
    for tm in times:
        tot, still = 0.0, []
        for t in trig.values():
            done = t["exited_at"] and t["exited_at"] <= tm
            if done:
                tot += t["size_ils"] * t["ret_pct"] / 100
                continue
            seen = [r for x, r in t["_path"] if x <= tm]
            if seen:
                tot += t["size_ils"] * seen[-1] / 100
                still.append((t, seen[-1]))
        if tot <= -DAY_LOSS_STOP * equity and still:
            for t, r in still:
                t["ret_pct"], t["exited_at"], t["exit_reason"] = round(r, 3), tm, "day_stop"
            return tm
        if target and tot >= target * equity and still:
            for t, r in still:
                t["ret_pct"], t["exited_at"], t["exit_reason"] = round(r, 3), tm, "day_target"
            return tm
    return None


COMPLETE_BARS_SINCE = "2026-12-29"   # 28.12: Yahoo's newest 5-minute bar is still forming and carries the time of its
# last trade (10:17, 10:18), not 10:15. The live book took it as the late-entry fill and as a VWAP exit ("out at
# 10:22"), then, once the real 10:20 bar came, moved the entry and undid the exit (+₪0 became +₪4). From this day only
# bars that start on a 5-minute mark and have ended count, so a decision once shown is never redone with later data.


def _now() -> datetime:
    return datetime.now(timezone.utc)


def complete_bars(bars, now: datetime):
    """The 5-minute bars that have ended by `now` and start on a 5-minute mark (Yahoo's forming bar dropped)."""
    out = []
    for b in bars:
        t = b.time.astimezone(timezone.utc)
        if t.minute % 5 or t.second or t.microsecond:
            continue
        if t + timedelta(minutes=5) > now:
            continue
        out.append(b)
    return out


VWAP_EXIT_SINCE = "2026-12-15"   # early exit when the price loses VWAP (see live_rows)
PREOPEN_FIX_SINCE = "2026-12-23"   # merged 22.12 mid-session (owner "תמזג עכשיו"): from the next day, so no late
                                  # alerts for trades that opened at 10:00 today
IMPROVED_SINCE = "2026-12-14"   # owner's yes 13.12: the robot trades the improved rule from this Tel Aviv day
IMPROVED_MAX_GAP = 6.0      # 5-year test (experiments/tase_improve.py, 13.12): gaps over 6% are news, they rarely close
BAD_MIN_SIGNALS = 20        # a stock is "bad" when its own past open->close record (>= 20 signals) is negative


def bad_stocks(home) -> set:
    """Stocks whose RECENT record on this signal is negative: the average of their last 20 signals (from
    lab/ml_tase.json, earlier days only). 5-year test (experiments/tase_rolling.py + tase_sizing.py): choosing the
    window honestly each year from the years before picked 20 every time: +0.216%/trade, every year positive (2026
    +0.22%), vs +0.13% and 2026 -0.06% with the whole-history record. Falls back to the whole history if the model
    file is older."""
    st = (read_json(os.path.join(home, "ml_tase.json")) or {}).get("stocks") or {}
    out = set()
    for k, v in st.items():
        if v.get("recent_avg_pct") is not None:
            if (v.get("recent_n") or 0) >= BAD_MIN_SIGNALS and v["recent_avg_pct"] < 0:
                out.add(k)
        elif (v.get("n") or 0) >= BAD_MIN_SIGNALS and v.get("avg_pct") is not None and v["avg_pct"] < 0:
            out.add(k)
    return out


def improved_ok(t: dict, bad: set) -> bool:
    """Shadow 'improved rule': the same trade, but skip gaps over 6% and stocks with a negative own record."""
    return abs(t.get("gap_diff") or 0) < IMPROVED_MAX_GAP and t.get("symbol") not in bad


def save_trades(home, day, trades, now):
    bad = bad_stocks(home)
    for t in trades:
        t["improved_ok"] = improved_ok(t, bad)
    doc = read_json(_path(home)) or dict(days={})
    dd = doc["days"].setdefault(day, {})
    dd["trades"] = trades
    dd["pnl_ils"] = round(sum(t["pnl_ils"] for t in trades), 2)
    dd["evaluated_at"] = now.isoformat()
    doc["updated"] = now.isoformat()
    _finish(home, doc)


def _finish(home, doc):
    days = dict(sorted(doc["days"].items())[-120:])
    doc["days"] = days
    allt = [t for d in days.values() for t in d.get("trades", [])]
    longs = [t for t in allt if t["side"] == "קנייה"]
    acct = [t for k, d in days.items() if k >= ACCOUNT_SINCE for t in d.get("trades", [])]
    before = [t for k, d in days.items() if k < ACCOUNT_SINCE for t in d.get("trades", [])]
    doc["summary"] = dict(trades=len(allt), pnl_ils=round(sum(t["pnl_ils"] for t in allt), 2),
                          equity_ils=round(START_ILS + sum(t["pnl_ils"] for t in allt), 2),
                          win_rate_pct=round(100 * sum(t["ret_pct"] > 0 for t in allt) / len(allt), 1) if allt else None,
                          long_trades=len(longs), long_pnl_ils=round(sum(t["pnl_ils"] for t in longs), 2),
                          # the same numbers split by where they count: in the robot's one account, or tracking only
                          account_since=ACCOUNT_SINCE, account_trades=len(acct),
                          account_wins=sum(t["ret_pct"] > 0 for t in acct),
                          account_pnl_ils=round(sum(t["pnl_ils"] for t in acct), 2),
                          tracking_trades=len(before), tracking_wins=sum(t["ret_pct"] > 0 for t in before),
                          tracking_pnl_ils=round(sum(t["pnl_ils"] for t in before), 2))
    imp = [t for t in allt if t.get("improved_ok") is not None]
    if imp:                                               # shadow: the improved rule on the same days
        kept = [t for t in imp if t["improved_ok"]]
        doc["summary"].update(improved_n=len(kept), improved_of=len(imp),
                              improved_avg_pct=round(sum(t["ret_pct"] for t in kept) / len(kept), 3) if kept else None,
                              improved_skipped_avg_pct=round(sum(t["ret_pct"] for t in imp if not t["improved_ok"])
                                                             / max(1, len(imp) - len(kept)), 3) if len(imp) > len(kept) else None,
                              all_avg_pct=round(sum(t["ret_pct"] for t in imp) / len(imp), 3))
        kf = [t for t in kept if t.get("full_gap_pct") is not None]
        if kf:                                            # the full improved rule: filters + sell at the New York price
            doc["summary"]["improved_full_gap_avg_pct"] = round(sum(t["full_gap_pct"] for t in kf) / len(kf), 3)
    fg = [t for t in allt if t.get("full_gap_pct") is not None]
    if fg:
        doc["summary"].update(full_gap_n=len(fg), full_gap_avg_pct=round(sum(t["full_gap_pct"] for t in fg) / len(fg), 3),
                              full_gap_close_avg_pct=round(sum(t["ret_pct"] for t in fg) / len(fg), 3))
    by = {}                                               # trades by the TA-125 direction known that morning
    for d in days.values():
        rg = (d.get("market_morning") or {}).get("regime")
        if rg:
            for t in d.get("trades", []):
                b = by.setdefault(rg, dict(n=0, wins=0, sum_pct=0.0))
                b["n"] += 1
                b["wins"] += t["ret_pct"] > 0
                b["sum_pct"] += t["ret_pct"]
    if by:
        doc["summary"]["by_regime"] = {k: dict(n=v["n"], wins=v["wins"], avg_pct=round(v["sum_pct"] / v["n"], 3))
                                       for k, v in by.items()}
    alt = [t for t in allt if t.get("half_gap_pct") is not None]
    if alt:                                               # shadow exit vs the real one, on the same trades
        doc["summary"].update(half_gap_n=len(alt), half_gap_avg_pct=round(sum(t["half_gap_pct"] for t in alt) / len(alt), 3),
                              close_avg_pct=round(sum(t["ret_pct"] for t in alt) / len(alt), 3))
    write_json(_path(home), doc, indent=None)


def mark_bad(rows: List[dict], bad: set) -> List[dict]:
    """Improved rule: stocks with a negative own record stay in the plan (to watch) but are marked not to trade."""
    for r in rows:
        if r["symbol"] in bad:
            r["skip"] = "עבר שלילי"
    return rows


def morning_alert(rows: List[dict], day: Optional[str] = None) -> Optional[tuple]:
    lo_gap, hi_gap = gap_range(day or IMPROVED_SINCE)
    rows = [r for r in rows if not r.get("skip")]
    big = [r for r in rows if abs(r["expected_gap_pct"]) >= lo_gap][:6]
    # both directions: the robot also sells short when a stock opens above New York (11.12: Gilat short, +2%)
    lines = [f"{r['name']}: מתחת ₪{r['buy_below']:,.2f} → קונים · מעל ₪{r['short_above']:,.2f} → שורט"
             if r.get("short_above") else f"{r['name']}: אם נפתחת מתחת ₪{r['buy_below']:,.2f} → קונים בפתיחה"
             for r in rows[:6]]
    body = "\n".join(lines) + (f"\nמוכרים כשהמחיר מגיע למחיר של ניו יורק, או בסגירה (17:25). פער מעל {hi_gap:g}% → לא נכנסים."
                                "\nמחיר צפוי לפי ניו יורק אתמול בערב.")
    title = "🇮🇱 תל אביב — תוכנית לפתיחה" + (f" · {len(big)} עם פער צפוי" if big else "")
    return title, body


# ---------------------------------------------------------------- phone alerts for the live Tel Aviv trades
EXIT_HE = {"ny_price": "הגיע למחיר של ניו יורק", "vwap": "עבר לצד הלא נכון של ממוצע היום (VWAP)",
           "stop": "סטופ מגן", "manager": "נעילת רווח", "day_stop": "עצירה יומית (הפסד 2% מהחשבון)",
           "day_target": "יעד יומי הושג, נסגר הכול להיום"}


def _il_hm(iso: Optional[str]) -> str:
    if not iso:
        return ""
    from zoneinfo import ZoneInfo
    try:
        return datetime.fromisoformat(iso).astimezone(ZoneInfo("Asia/Jerusalem")).strftime("%H:%M")
    except ValueError:
        return ""


def _pnl(t: dict) -> str:
    p = t.get("pnl_ils") or 0.0
    return f"{'+' if p >= 0 else '-'}₪{abs(p):,.0f} ({t.get('ret_pct', 0):+.2f}%)"


def live_alerts(il_day: str, live: Dict[str, dict], old: Dict[str, dict], advice: str = "") -> List[tuple]:
    """(key, title, body) for each phone alert this pass owes. Owner 15.12 "לתקן הלילה":
    - a trade that is already closed when the robot first sees it gets ONE message with entry and exit (it used to
      say "we exit when..." about a trade that had already exited);
    - a trade seen open before and closed now gets an exit message with the result;
    - when a new trade changes the size of trades already announced (the day's money is split between all the
      trades of the open), the new message lists the corrected sizes, so the alerts match the account."""
    out = []
    improved = il_day >= IMPROVED_SINCE
    resized = [t for s, t in live.items() if s in old and old[s].get("size_ils") and t.get("size_ils") != old[s]["size_ils"]]
    fix = ("\nהסכומים עודכנו (כסף היום מתחלק בין כל העסקאות של הפתיחה): "
           + " · ".join(f"{t['name']} ₪{t['size_ils']:,}" for t in resized)) if resized else ""
    close_hm = "13:50" if date.fromisoformat(il_day).weekday() == 4 else "17:25"   # Friday session (Dot #50)
    for sym, t in live.items():
        verb = "קנה" if t["side"] == "קנייה" else "מכר בחסר"
        simulated = t.get("execution_basis") == "simulated_open_model"
        if t.get("entry_after"):
            # Late entry (Dot #50): no "bought" while the fill is pending; one paper-only message at the modeled fill
            # (entry price and time), also when first seen already exited; the exit message uses the same entry.
            if t.get("entry_pending") or not t.get("entry"):
                continue
            was = old.get(sym) or {}
            if not was.get("entry") or was.get("entry_pending"):
                head = (f"כניסה מדומה: ₪{t['entry']:,.2f} ב-{_il_hm(t.get('entry_at'))} (פתיחה ₪{t['open']:,.2f}) · סכום ₪{t['size_ils']:,}\n"
                        f"לפי ניו יורק המחיר צריך להיות ₪{t['implied']:,.2f} (פער בפתיחה {abs(t['gap_diff']):.1f}%)")
                if t.get("exited_at"):
                    body = (head + f"\nכבר יצא ב-{_il_hm(t['exited_at'])}: {EXIT_HE.get(t.get('exit_reason'), t.get('exit_reason') or '')}"
                            f" · תוצאה {_pnl(t)}")
                    title = f"🇮🇱 הרובוט {verb} {t['name']} ויצא · {_pnl(t)} (נייר)"
                else:
                    body = (head + f"\nיוצאים לבד כשהמחיר מגיע ל-₪{t['implied']:,.2f}, או בסגירה ({close_hm})"
                            + (f"\nסטופ מגן: {t['stop_pct']:.1f}% מהכניסה" if t.get("stop_pct") else "")
                            + f" · עכשיו: ₪{t['last']:,.2f} ({t['ret_pct']:+.2f}%)")
                    title = f"🇮🇱 הרובוט {verb} {t['name']} · ₪{t['size_ils']:,} (נייר)"
                body += f"\nכניסה מאוחרת: הוחלט ב-{_il_hm(t.get('entry_after'))}, מילוי מודל מהנר הראשון אחרי ההחלטה. לא בוצעה פקודה אמיתית."
                out.append((f"tase-live-{il_day}-{sym}", title, body + fix))
                fix = ""
            elif t.get("exited_at") and not was.get("exited_at"):
                body = (f"יציאה ב-{_il_hm(t['exited_at'])}: {EXIT_HE.get(t.get('exit_reason'), t.get('exit_reason') or '')}\n"
                        f"כניסה ₪{t['entry']:,.2f} ב-{_il_hm(t.get('entry_at'))} · סכום ₪{t['size_ils']:,} · תוצאה {_pnl(t)}")
                out.append((f"tase-exit-{il_day}-{sym}", f"🇮🇱 הרובוט יצא מ{t['name']} · {_pnl(t)} (נייר)", body))
            continue
        if sym not in old:
            head = (f"מחיר פתיחה: ₪{t['open']:,.2f} · סכום ₪{t['size_ils']:,}\n"
                    f"לפי ניו יורק המחיר צריך להיות ₪{t['implied']:,.2f} (פער {abs(t['gap_diff']):.1f}%)")
            if t.get("exited_at"):
                body = (head + f"\nכבר יצא ב-{_il_hm(t['exited_at'])}: {EXIT_HE.get(t.get('exit_reason'), t.get('exit_reason') or '')}"
                        f" · תוצאה {_pnl(t)}")
                title = f"🇮🇱 הרובוט {verb} {t['name']} ויצא · {_pnl(t)}"
            else:
                body = (head + "\n"
                        + (f"יוצאים לבד כשהמחיר מגיע ל-₪{t['implied']:,.2f}, או בסגירה ({close_hm})" if improved
                           else f"יוצאים לבד בסגירה ({close_hm})")
                        + (f"\nסטופ מגן: {t['stop_pct']:.1f}% מהכניסה · עצירה לכל היום בהפסד 2% מהחשבון"
                           if t.get("stop_pct") else "")
                        + f" · עכשיו: ₪{t['last']:,.2f} ({t['ret_pct']:+.2f}%)"
                        + (("\n🕯️ סוכן הכניסה: " + advice) if advice else ""))
                title = f"🇮🇱 הרובוט {verb} {t['name']} · ₪{t['size_ils']:,}"
            if simulated:
                title = f"🇮🇱 סימולציית פתיחה — {t['name']} · ₪{t['size_ils']:,}"
                body += f"\nמחיר פתיחה מודל בלבד; זוהה ב-{_il_hm(t.get('detection_time'))}. לא בוצעה פקודה אמיתית."
            out.append((f"tase-live-{il_day}-{sym}", title, body + fix))
            fix = ""                                       # the correction goes once, on the first new message
        elif t.get("exited_at") and not old[sym].get("exited_at"):
            body = (f"יציאה ב-{_il_hm(t['exited_at'])}: {EXIT_HE.get(t.get('exit_reason'), t.get('exit_reason') or '')}\n"
                    f"כניסה ₪{t['open']:,.2f} · סכום ₪{t['size_ils']:,} · תוצאה {_pnl(t)}")
            out.append((f"tase-exit-{il_day}-{sym}", f"🇮🇱 הרובוט יצא מ{t['name']} · {_pnl(t)}", body))
    return out
