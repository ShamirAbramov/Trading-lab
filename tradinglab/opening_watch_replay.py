"""Offline research only. Compare an early watchlist + confirmation to fixed baselines.
Input is explicit one-minute regular-session OHLCV; optional as-of quotes have their own timestamp.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import re
from statistics import mean, median
from .core import calendar as cal
from .core.bars import Bar
from . import market_eligibility

M = timedelta(minutes=1)
ARMS = ("threshold_1m", "threshold_5m", "vwap_reclaim_5m", "watch_confirm_ohlcv", "watch_confirm_quotes")


@dataclass(frozen=True)
class Candle:
    bar: Bar
    bid: float | None = None
    ask: float | None = None
    quote_time: datetime | None = None


def timestamp(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.utcoffset() is None:
        raise ValueError("timestamp must include UTC offset")
    return t


def parse_rows(rows, universe, begin, end):
    days, premarket = defaultdict(dict), defaultdict(dict)
    bad = set()
    for r in rows:
        sym = r["symbol"].strip().upper()
        if sym not in universe:
            continue
        t = timestamp(r["timestamp"])
        d = cal.to_et(t).date()
        session = cal.session(d)
        if not (begin <= d <= end and session and session[0].replace(hour=4, minute=0) <= t < session[1]):
            continue
        k = sym, d
        live_session = t >= session[0]
        bucket = days[k] if live_session else premarket[k]
        if t.second or t.microsecond or t in bucket:
            if live_session:
                bad.add(k)
            continue
        try:
            b = Bar(t, *(float(r[c]) for c in ("open", "high", "low", "close", "volume")))
        except (ValueError, TypeError):
            if live_session:
                bad.add(k)
            continue
        try:
            qtime = timestamp(r["quote_timestamp"]) if r.get("quote_timestamp") else None
            bid, ask = (float(r[c]) if r.get(c) else None for c in ("bid", "ask"))
        except (ValueError, TypeError):
            qtime = bid = ask = None
        bucket[t] = Candle(b, bid, ask, qtime)
    return days, bad, premarket


def read(path, universe, begin, end):
    with open(path, encoding="utf-8-sig", newline="") as source:
        return parse_rows(csv.DictReader(source), universe, begin, end)


def read_series_dir(folder, universe, begin, end, allow_synthetic=False):
    """Read the canonical save_series artifacts only; no provider, fallback, resampling or quotes."""
    if not folder.is_dir():
        raise ValueError("series directory does not exist")
    manifest = {}
    classes = set()

    def rows():
        for sym in sorted(universe):
            if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}", sym):
                manifest[sym] = {"status": "invalid_symbol_for_cache"}
                continue
            path = folder / f"{sym}_1m.csv"
            meta = path.with_name(path.name + ".meta.json")
            if path.is_symlink() or meta.is_symlink():
                manifest[sym] = {"status": "linked_file_not_read"}
                continue
            if not path.is_file():
                status = ("only_five_minute_cache_available" if (folder / f"{sym}_5m.csv").is_file()
                          else "one_minute_file_missing")
                manifest[sym] = {"status": status}
                continue
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                if not isinstance(m, dict) or type(m.get("synthetic")) is not bool \
                        or not isinstance(m.get("source"), str) or not m["source"].strip() \
                        or type(m.get("adjusted")) is not bool:
                    raise ValueError("invalid sidecar fields")
            except (OSError, ValueError, TypeError):
                manifest[sym] = {"status": "provenance_missing_or_invalid"}
                continue
            if any(m[k] != "1m" for k in ("interval", "timeframe") if k in m):
                manifest[sym] = {"status": "sidecar_interval_not_one_minute"}
                continue
            if m["synthetic"] and not allow_synthetic:
                manifest[sym] = {"status": "synthetic_disallowed"}
                continue
            with path.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                required = {"time", "open", "high", "low", "close", "volume"}
                if not required.issubset(reader.fieldnames or []):
                    manifest[sym] = {"status": "canonical_ohlcv_header_missing"}
                    continue
                classes.add(m["synthetic"])
                if len(classes) > 1:
                    raise ValueError("refusing to mix real-declared and synthetic series in one evaluation")
                manifest[sym] = dict(status="read", source=m["source"], adjusted=m["adjusted"],
                                     synthetic=m["synthetic"], quotes="not_recorded",
                                     live_arrival_times="not_recorded")
                for r in reader:
                    yield dict(symbol=sym, timestamp=r["time"], **{k: r[k] for k in required - {"time"}})

    data, bad, premarket = parse_rows(rows(), set(universe), begin, end)
    if not data and not premarket:
        reasons = ", ".join(f"{sym}={x['status']}" for sym, x in sorted(manifest.items()))
        raise ValueError("no eligible saved one-minute observations in requested date range (" + reasons + ")")
    return data, bad, premarket, manifest

def quote_gate(c, at, spread_max_bps):
    b, a, t = c.bid, c.ask, c.quote_time
    if b is None or a is None or t is None:
        return "unknown"
    if not (math.isfinite(b) and math.isfinite(a) and 0 < b <= a and at - timedelta(seconds=15) <= t <= at):
        return "invalid_or_stale"
    return "wide" if 10000 * (a - b) / ((a + b) / 2) > spread_max_bps else "pass"


def prior_context(prior, day):
    want = cal.prev_trading_day(day)
    if not prior or prior[-1]["day"] != want:
        return None
    contiguous = [prior[-1]]
    for row in reversed(prior[:-1]):
        if row["day"] != cal.prev_trading_day(contiguous[-1]["day"]):
            break
        contiguous.append(row)
    days = contiguous[::-1]
    tr = [max(b["high"] - b["low"], abs(b["high"] - a["close"]), abs(b["low"] - a["close"]))
          for a, b in zip(days, days[1:])]
    atr = mean(tr[:14]) if len(tr) >= 14 else None
    if atr is not None:
        for x in tr[14:]:
            atr = (13 * atr + x) / 14
    return dict(high=days[-1]["high"], low=days[-1]["low"], close=days[-1]["close"],
                atr14=atr if atr and atr > 0 else None)


def before_open(rows, op, prior, feed_lag):
    known = [c.bar for t, c in sorted(rows.items()) if t + M * (1 + feed_lag) < op]
    doc = dict(as_of=op - M, prior_levels=prior, premarket_status="observed" if known else "no_available_prints",
               direction="unclassified")
    if not known:
        return doc
    b = known[-1]
    observed_at = b.time + M * (1 + feed_lag)
    age = (op - observed_at).total_seconds()
    doc.update(last_price=b.close, observed_at=observed_at, age_seconds_at_open=age,
               observed_high=max(x.high for x in known), observed_low=min(x.low for x in known),
               observed_volume=sum(x.volume for x in known))
    if age > 1800:
        doc["premarket_status"] = "stale_observation"
        return doc
    if not prior:
        return doc
    gap = b.close - prior["close"]
    side = "above_prior_high_long_watch" if b.close > prior["high"] else (
           "below_prior_low_short_monitor_no_borrow" if b.close < prior["low"] else "inside_prior_range_no_entry")
    doc.update(direction=side, gap_usd=gap, gap_pct=gap / prior["close"],
               gap_atr=gap / prior["atr14"] if prior["atr14"] else None)
    return doc


def possible_basis_break(previous, opening):
    """Conservative quarantine, not a diagnosis of corporate actions."""
    if not previous or opening <= 0:
        return False
    last = previous["close"]
    ratio = max(last/opening, opening/last)
    # Include reverse splits as well as common forward splits. An organic gap can also be withheld.
    return any(abs(ratio / n - 1) <= .06 for n in (1.5, 2, 3, 4, 5, 8, 10, 15, 20, 25, 50))


def level_features(prior, b, prev, opening, hi, lo, c, at):
    if not prior:
        return {"prior_status": "prior_session_missing"}
    ph, pl, atr = prior["high"], prior["low"], prior["atr14"]
    def scaled(d):
        return d / atr if atr else None
    h_state = ("held_above" if prev > ph else "breakout") if b.close > ph else (
               "failed_at_high" if b.high > ph else "not_above")
    if b.close > ph and prev > ph and b.low <= ph:
        h_state = "reclaimed_high_intrabar"
    l_state = ("reclaim_previous_low" if prev < pl and b.close >= pl else
               "breakdown_previous_low" if prev >= pl and b.close < pl else
               "above_previous_low" if b.close >= pl else "below_previous_low")
    spread = (c.ask - c.bid) if quote_gate(c, at, float("inf")) == "pass" else None
    return dict(prior_status="ready" if atr else "atr_history_missing", prior_high=ph,
                prior_low=pl, atr14=atr, prior_high_state=h_state, prior_low_state=l_state,
                from_prior_high_usd=b.close-ph, from_prior_low_usd=b.close-pl,
                from_prior_high_atr=scaled(b.close-ph), from_prior_low_atr=scaled(b.close-pl),
                from_open_atr=scaled(b.close-opening), remaining_to_observed_hod_atr=scaled(hi-b.close),
                observed_range_atr=scaled(hi-lo), spread_atr=scaled(spread) if spread is not None else None)


def closed_candle(b, direction, args):
    r = b.high - b.low
    if r <= 0:
        return None
    body = direction * (b.close - b.open) / r
    wick = ((b.high - b.close) if direction > 0 else (b.close - b.low)) / r
    full = body >= args.full_body
    small_wick = body >= args.min_body and wick <= args.max_breakout_wick
    if not (full or small_wick):
        return None
    return {"body_fraction": body, "directional_wick_fraction": wick,
            "qualification": "full_body" if full else "small_breakout_wick"}


def planned_target(prior, mark, direction, args):
    if not prior or not prior["atr14"]:
        return None
    atr = prior["atr14"]
    target = prior["close"] + direction * atr * args.target_atr
    remain = direction * (target - mark)
    return dict(target=target, target_ref_prior_close=prior["close"], target_atr=atr,
                target_room_at_signal=remain, target_room_at_signal_atr=remain / atr)


def sufficient_room(plan, mark, direction, args):
    if not plan or plan["target"] <= 0 or mark <= 0:
        return False
    slip = args.slip_bps / 10000
    n = shares_for(args.capital * args.max_alloc, mark * (1 + slip), args)
    if not n:
        return False
    directional_gross_room = direction * (plan["target"] - mark)
    estimated_cost = (mark + plan["target"]) * slip + 2 * fee(n, args) / n
    return directional_gross_room - estimated_cost >= plan["target_atr"] * args.min_room_atr


def signal(candles, history, args, prior=None):
    x = [c.bar for c in candles]
    op = x[0].open
    vol, value, hi, lo = 0., 0., op, op
    watch = None
    hits = {}
    prev5 = None
    strength_run, bearish_run = 0, 0
    short_seen = False
    diag = Counter()
    for j, b in enumerate(x):
        at = b.time + M * (1 + args.feed_lag)
        if at > x[0].time + M * args.window:
            break
        vol += b.volume
        value += ((b.high + b.low + b.close) / 3) * b.volume
        hi, lo = max(hi, b.high), min(lo, b.low)
        vwap = value / vol if vol > 0 else None
        pct = b.close / op - 1
        prev = x[j-1].close if j else op
        info = dict(index=j, at=at, close=b.close, move=pct,
                    levels=level_features(prior, b, prev, op, hi, lo, candles[j], at))
        if watch is None and b.close >= op * 1.01:
            watch = j
            hits["threshold_1m"] = info
        if (j + 1) % 5 == 0:
            if b.close >= op * 1.01:
                hits.setdefault("threshold_5m", info)
            above = vwap is not None and b.close > vwap
            if prev5 is False and above:
                hits.setdefault("vwap_reclaim_5m", info)
            prev5 = above
        if not prior:
            if watch is not None:
                diag["prior_regular_session_missing"] += 1
            continue
        samples = [v[j] for v in history[-args.history:] if j < len(v)]
        normal = median(samples) if len(samples) >= args.min_history else 0.
        rvol = vol / normal if normal > 0 else None
        bearish = (vwap is not None and b.close < prior["low"] and b.close <= vwap
                   and b.close <= lo * 1.005 and b.close <= op * .99)
        bearish_run = bearish_run + 1 if bearish else 0
        short_candle = closed_candle(b, -1, args) if bearish_run >= 2 else None
        short_plan = planned_target(prior, b.close, -1, args) if short_candle else None
        if (short_candle and sufficient_room(short_plan, b.close, -1, args)
                and rvol is not None and rvol >= args.min_rvol and value >= args.min_dollars and not short_seen):
            short_seen = True
            diag["short_monitor_confirmed_no_borrow_no_fill"] += 1
            hits["short_monitor"] = dict(info, rvol=rvol, vwap=vwap, dollars=value, borrow_status="not_verified",
                                         candle=short_candle, planned_exit=short_plan)
        if watch is None:
            continue
        strong = (vwap is not None and b.close >= vwap and b.close >= hi * .995
                  and b.close >= op * 1.01 and b.close > prior["high"])
        if b.close <= prior["high"]:
            diag["watch_only_at_or_below_prior_high"] += 1
        strength_run = strength_run + 1 if strong else 0
        if j == watch or strength_run < 2:
            continue
        if rvol is None:
            diag["insufficient_prior_volume_observations"] += 1
            continue
        if rvol < args.min_rvol or value < args.min_dollars:
            diag["volume_or_liquidity_not_confirmed"] += 1
            continue
        candle = closed_candle(b, 1, args)
        if not candle:
            diag["closed_candle_body_or_wick_not_confirmed"] += 1
            continue
        plan = planned_target(prior, b.close, 1, args)
        if not plan:
            diag["atr_target_not_available"] += 1
            continue
        if not sufficient_room(plan, b.close, 1, args):
            diag["atr_target_room_insufficient_for_costs"] += 1
            continue
        # The OHLCV arm is explicitly exploratory, never a quote-verified candidate.
        q = quote_gate(candles[j], at, args.max_spread_bps)
        info.update(rvol=rvol, vwap=vwap, dollars=value, quote=q, candle=candle, planned_exit=plan)
        hits.setdefault("watch_confirm_ohlcv", info)
        if q == "pass":
            hits.setdefault("watch_confirm_quotes", info)
        else:
            diag["quote_" + q] += 1
    return hits, dict(diag)


def cumulative(candles):
    total = 0.
    out = []
    for c in candles:
        total += c.bar.volume
        out.append(total)
    return out


def outcome(candles, sig, args, hard_floor=None):
    """One predeclared trailing exit; no idealized +1% fills or hindsight sells."""
    x = [c.bar for c in candles]
    earliest = sig["at"] + M * args.entry_lag
    k = next((i for i in range(sig["index"] + 1, len(x) - 1) if x[i].time >= earliest), None)
    if k is None:
        return None
    if hard_floor is not None and x[k].open <= hard_floor:
        return {"cancelled": "lost_prior_high_at_fill"}
    plan = sig.get("planned_exit") if hard_floor is not None else None
    if plan and not sufficient_room(plan, x[k].open, 1, args):
        return {"cancelled": "insufficient_atr_room_at_fill"}
    target = plan["target"] if plan else None
    slip = args.slip_bps / 10000
    e = x[k].open * (1 + slip)
    trail = e * (1 - args.trail_pct / 100)
    exit_price, exit_time, why = x[-1].open, x[-1].time, "session_close_window"
    for b in x[k:-1] if args.exit_style == "trailing" or target else ():
        # Unknown intrabar order: stop wins if both levels are touched.
        if args.exit_style == "trailing" and b.low <= trail:
            exit_price, exit_time, why = min(b.open, trail), b.time + M, "trailing_stop"
            break
        if target is not None and b.high >= target:
            exit_price, exit_time, why = target, b.time + M, "planned_atr_target"
            break
        trail = max(trail, b.close * (1 - args.trail_pct / 100))
    oracle = max(b.high for b in x[k:])   # after entry only; not executable or used to choose the exit
    return dict(entry_time=x[k].time, entry=e, exit_time=exit_time, exit=exit_price * (1 - slip),
                why=why, oracle=oracle, post_entry_extension=oracle / x[k].open - 1,
                entry_gap=x[k].open / sig["close"] - 1, sig=sig)


def fee(shares, args):
    return max(args.min_fee, shares * args.per_share_fee)


def pnl(row, shares, args):
    paid = row["entry"] * shares + fee(shares, args)
    cash_out = row["exit"] * shares - fee(shares, args)
    return paid, cash_out, cash_out / paid - 1


def shares_for(budget, price, args):
    n = max(0, math.floor((budget - args.min_fee) / price))
    while n and n * price + fee(n, args) > budget:
        n -= 1
    return n


def summarize(rows, args):
    returns, exposure, oracle = [], [], []
    for r in rows:
        n = shares_for(args.capital * args.max_alloc, r["entry"], args)
        if n:
            returns.append(pnl(r, n, args)[2])
            paid, _, _ = pnl(r, n, args)
            oracle.append((r["oracle"] * (1 - args.slip_bps / 10000) * n - fee(n, args)) / paid - 1)
            exposure.append(r["post_entry_extension"])
    return dict(signals_with_price=len(rows), signal_returns_n=len(returns),
                signal_mean=mean(returns) if returns else None,
                signal_loss=sum(x < 0 for x in returns),
                post_entry_failed_to_extend_one_pct=sum(x < .01 for x in exposure),
                average_hindsight_hod_ceiling=mean(oracle) if oracle else None,
                mean_entry_vs_signal=mean(r["entry_gap"] for r in rows) if rows else None,
                median_open_to_detection_minutes=median((r["sig"]["at"] - cal.session(r["day"])[0]).total_seconds() / 60
                                                       for r in rows) if rows else None,
                mean_move_from_open_at_detection=mean(r["sig"]["move"] for r in rows) if rows else None,
                prior_high_context_counts=dict(Counter(r["sig"]["levels"].get("prior_high_state", "missing")
                                                       for r in rows)),
                median_entry_signal_move_atr=median(moves) if (moves := [
                    r["sig"]["levels"]["from_open_atr"] for r in rows
                    if r["sig"]["levels"].get("from_open_atr") is not None]) else None)


def constrained(rows, args):
    cash, equity = args.capital, args.capital
    peak = equity
    dd = 0.
    skips = Counter()
    fills, losers = 0, 0
    pending = []
    fill_dates = set()
    cohort = defaultdict(list)
    for r in rows:
        cohort[r["day"]].append(r)
    for day, batch in sorted(cohort.items()):
        cash += sum(value for d, value in pending if d <= day)
        pending = [(d, value) for d, value in pending if d > day]
        open_positions = []
        entries_today = 0
        events = sorted(batch, key=lambda r: (r["entry_time"], r["symbol"]))
        def close(to):
            nonlocal equity, peak, dd, losers
            remain = []
            for t, paid, value in sorted(open_positions):
                if t <= to:
                    pending.append((cal.settlement_date(day), value))
                    equity += value - paid
                    losers += value < paid
                    peak = max(equity, peak)
                    dd = max(dd, 1 - equity / peak)
                else:
                    remain.append((t, paid, value))
            open_positions[:] = remain
        for row in events:
            close(row["entry_time"])
            if entries_today >= getattr(args, "max_entries_per_day", 2):
                skips["daily_entry_limit"] += 1
                continue
            if len(open_positions) >= args.max_positions:
                skips["positions_limit"] += 1
                continue
            n = shares_for(min(cash, equity * args.max_alloc), row["entry"], args)
            if n <= 0:
                skips["cash_or_size_limit"] += 1
                continue
            paid, value, _ = pnl(row, n, args)
            cash -= paid
            open_positions.append((row["exit_time"], paid, value))
            fills += 1
            entries_today += 1
            fill_dates.add(day)
        close(cal.session(day)[1])
    return dict(fills=fills, sessions_with_fills=len(fill_dates), realized_losses=losers, ending_cash_plus_unsettled=equity,
                portfolio_return=equity / args.capital - 1 if fills else None,
                realized_equity_max_drawdown=dd if fills else None, skips=dict(skips))


def evaluate(data, bad, premarket, universe, args, eligibility=None):
    periods = {"development": defaultdict(list), "holdout_replay": defaultdict(list)}
    coverage = {k: Counter() for k in periods}
    diagnostics = {k: Counter() for k in periods}
    history = defaultdict(list)
    completed = defaultdict(list)
    records = []
    full_ohlcv_days = {k: set() for k in periods}
    for day in cal.trading_days(args.begin, args.end):
        op, end = cal.session(day)
        expected = int((end - op).total_seconds() / 60)
        period = "holdout_replay" if day >= args.holdout_from else "development"
        ct = coverage[period]
        ct["market_sessions_in_interval"] += 1
        complete_today = False
        eligible_today = False
        eligible_symbols = set()
        unresolved_eligibility = False
        ohlcv_evaluable_symbols = set()
        evaluable = set()
        confirmed = set()
        for sym in sorted(universe):
            k = sym, day
            doc = data.get(k, {})
            ct = coverage[period]
            ct["expected_symbol_sessions"] += 1
            market = market_eligibility.decision(eligibility.get(k), op, args.min_market_cap_usd, args.min_median_dollar_volume_usd) if eligibility is not None else {"state": "unfiltered_research"}
            in_universe = market["state"] in ("eligible", "unfiltered_research")
            eligible_today |= in_universe
            if in_universe:
                eligible_symbols.add(sym)
            unresolved_eligibility |= market["state"] in (
                "no_snapshot", "not_known_before_open", "missing_reference")
            ct["universe_" + market["state"]] += 1
            previous = prior_context(completed[sym], day)
            context = before_open(premarket.get(k, {}), op, previous, args.feed_lag)
            context["market_eligibility"] = market
            if not in_universe:
                context["direction"] = "no_eligible_watch"
            ct["premarket_" + context["direction"]] += 1
            ct["premarket_status_" + context["premarket_status"]] += 1
            opening = doc.get(op)
            if opening and previous:
                gap = opening.bar.open - previous["close"]
                context["separate_opening_observation"] = dict(
                    observed_at=op + M * (1 + args.feed_lag), price=opening.bar.open,
                    gap_usd=gap, gap_pct=gap / previous["close"],
                    gap_atr=gap / previous["atr14"] if previous["atr14"] else None)
            records.append(dict(event="symbol_session_context", symbol=sym, day=day, period=period, **context))
            if not doc:
                ct["absent_symbol_sessions"] += 1
                continue
            partial = len(doc) != expected or k in bad
            # Report all observable threshold cases, including incomplete sessions, but never
            # backfill their open or award an executable outcome that depends on absent prints.
            observable_open = doc.get(op)
            if observable_open:
                known_watch = any(c.bar.close >= observable_open.bar.open * 1.01
                                  and c.bar.time + M * (1 + args.feed_lag) <= op + M * args.window for c in doc.values())
                ct["observable_threshold_crossings_all_coverage"] += int(known_watch)
            if partial:
                ct["incomplete_or_invalid_symbol_sessions"] += 1
                continue
            candles = [doc[op + M * i] for i in range(expected)]
            ct["complete_symbol_sessions"] += 1
            if possible_basis_break(previous, candles[0].bar.open):
                ct["possible_basis_break_sessions_quarantined"] += 1
                history[sym].clear()
                completed[sym].clear()
                # Record the observed post-discontinuity session for the next day's levels, with no
                # pre-break comparison. Wilder ATR and relative volume need to warm up again.
                completed[sym].append(dict(day=day, high=max(c.bar.high for c in candles),
                                           low=min(c.bar.low for c in candles), close=candles[-1].bar.close))
                history[sym].append(cumulative(candles))
                continue
            complete_today |= in_universe
            signals, dia = signal(candles, history[sym], args, prior=previous) if in_universe else ({}, {})
            clip = max(0, args.window - 1 - args.feed_lag)
            past_volume = [row[clip] for row in history[sym][-args.history:] if clip < len(row)]
            if (in_universe and previous and previous["atr14"] and len(past_volume) >= args.min_history
                    and median(past_volume) > 0 and args.feed_lag < args.window):
                evaluable.add("watch_confirm_ohlcv")
                ohlcv_evaluable_symbols.add(sym)
                first = signals.get("watch_confirm_ohlcv")
                if ("watch_confirm_quotes" in signals
                        or (first and first["quote"] == "wide" and not dia.get("quote_unknown")
                            and not dia.get("quote_invalid_or_stale"))
                        or (not first and any(quote_gate(c, c.bar.time + M * (1 + args.feed_lag),
                                                        args.max_spread_bps) in {"pass", "wide"}
                                             for c in candles[:clip + 1]))):
                    evaluable.add("watch_confirm_quotes")
            diagnostics[period].update(dia)
            ct["short_monitor_confirmed_no_borrow_no_fill"] += dia.get("short_monitor_confirmed_no_borrow_no_fill", 0)
            history[sym].append(cumulative(candles))
            completed[sym].append(dict(day=day, high=max(c.bar.high for c in candles),
                                       low=min(c.bar.low for c in candles), close=candles[-1].bar.close))
            if previous is None:
                ct["prior_regular_session_missing"] += 1
            elif previous["atr14"] is None:
                ct["atr14_not_ready"] += 1
            if not in_universe:
                continue
            if "threshold_1m" in signals:
                ct["watchlist_sessions"] += 1
            else:
                ct["no_threshold_observed"] += 1
            for arm, s in signals.items():
                if arm == "short_monitor":
                    records.append(dict(event="short_monitor_no_borrow_no_fill", period=period, symbol=sym, day=day, sig=s))
                    continue
                ct[arm + "_signals"] += 1
                confirmed.add(arm)
                floor = previous["high"] if arm.startswith("watch_confirm_") else None
                r = outcome(candles, s, args, hard_floor=floor)
                if r and r.get("cancelled"):
                    ct[arm + "_" + r["cancelled"]] += 1
                    records.append(dict(arm=arm, period=period, symbol=sym, day=day, sig=s, **r))
                    continue
                if r is None:
                    ct[arm + "_no_executable_bar"] += 1
                    continue
                r.update(symbol=sym, day=day)
                periods[period][arm].append(r)
                records.append(dict(arm=arm, period=period, **r))
        if unresolved_eligibility:
            ct["market_sessions_incomplete_eligibility"] += 1
        if not eligible_today:
            if unresolved_eligibility:
                ct["market_sessions_unknown_eligibility_no_known_eligible"] += 1
            else:
                ct["market_sessions_no_eligible_symbols"] += 1
        elif not unresolved_eligibility and eligible_symbols == ohlcv_evaluable_symbols:
            full_ohlcv_days[period].add(day)
        if eligible_today and "watch_confirm_ohlcv" not in evaluable:
            ct["market_sessions_eligible_but_not_evaluable"] += 1
        if eligible_today and (unresolved_eligibility or eligible_symbols != ohlcv_evaluable_symbols):
            ct["market_sessions_eligible_with_incomplete_evaluation"] += 1
        if complete_today:
            ct["market_sessions_with_usable_minute_data"] += 1
        else:
            ct["market_sessions_without_usable_minute_data"] += 1
        for arm in ("watch_confirm_ohlcv", "watch_confirm_quotes"):
            if arm in evaluable:
                ct[arm + "_evaluable_market_sessions"] += 1
                if arm not in confirmed:
                    ct[arm + "_evaluable_sessions_no_confirmation"] += 1
            else:
                ct[arm + "_sessions_without_required_inputs"] += 1

    def arm_report(period, arm):
        rows = periods[period][arm]
        portfolio = constrained(rows, args)
        if arm.startswith("watch_confirm_"):
            portfolio["evaluable_market_sessions_zero_fills"] = max(
                0, coverage[period][arm + "_evaluable_market_sessions"] - portfolio["sessions_with_fills"])
        return dict(**summarize(rows, args), portfolio=portfolio)

    return {k: dict(coverage=dict(coverage[k]), confirmation_diagnostics=dict(diagnostics[k]),
                    session_summary=dict(
                        sessions=coverage[k]["market_sessions_in_interval"],
                        no_eligible_symbols=coverage[k]["market_sessions_no_eligible_symbols"],
                        unknown_eligibility_no_known_eligible=coverage[k]["market_sessions_unknown_eligibility_no_known_eligible"],
                        sessions_with_incomplete_eligibility=coverage[k]["market_sessions_incomplete_eligibility"],
                        eligible_with_incomplete_evaluation=coverage[k]["market_sessions_eligible_with_incomplete_evaluation"],
                        fully_evaluable_ohlcv_sessions=len(full_ohlcv_days[k]),
                        eligible_without_complete_or_warmed_data=coverage[k]["market_sessions_eligible_but_not_evaluable"],
                        testable_with_no_priced_confirmed_long=len(full_ohlcv_days[k] -
                            {r["day"] for r in periods[k]["watch_confirm_ohlcv"]}),
                        observed_subset_without_priced_confirmed_long=max(0, coverage[k]["watch_confirm_ohlcv_evaluable_market_sessions"]
                            - len({r["day"] for r in periods[k]["watch_confirm_ohlcv"]}))),
                    arms={arm: arm_report(k, arm) for arm in ARMS}) for k in periods}, records


def configure_args(p):
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--input", type=Path, help="combined local one-minute research CSV")
    sources.add_argument("--series-dir", type=Path, help="local canonical SYMBOL_1m.csv + sidecars only")
    p.add_argument("--allow-synthetic-cache", action="store_true",
                   help="allow an all-synthetic cache for explicit test runs only")
    p.add_argument("--output", type=Path)
    p.add_argument("--eligibility", type=Path, help="PIT large/liquid stock snapshot CSV, see research docs")
    p.add_argument("--min-market-cap-usd", type=float, default=10e9)
    p.add_argument("--min-median-dollar-volume-usd", type=float, default=100e6)
    p.add_argument("--records", type=Path, help="optional local-only per-signal research JSON")
    p.add_argument("--preplan-date", type=date.fromisoformat, help="export one session's as-of-before-open context")
    p.add_argument("--preplan-output", type=Path, help="local-only preplan with no regular-open fields")
    p.add_argument("--exit-style", choices=("trailing", "close"), default="trailing",
                   help="run both unchanged setups on the same data to compare exit policies")
    p.add_argument("--universe", required=True, help="comma-separated predeclared names; absent names count")
    for name in ("begin", "holdout-from", "end"):
        p.add_argument("--" + name, required=True, type=date.fromisoformat)
    defaults = dict(window=60, feed_lag=0, entry_lag=1, history=20, min_history=5, min_rvol=1.5,
                    min_dollars=2e6, max_spread_bps=20., trail_pct=2., slip_bps=12.,
                    capital=6000., max_alloc=.25, max_positions=3, max_entries_per_day=2, min_fee=.35, per_share_fee=.0035,
                    min_body=.55, full_body=.75, max_breakout_wick=.20, target_atr=1., min_room_atr=.15)
    for k, v in defaults.items():
        p.add_argument("--" + k.replace("_", "-"), default=v, type=type(v))
    return p


def validate_args(a):
    if a.allow_synthetic_cache and not a.series_dir:
        raise ValueError("--allow-synthetic-cache requires --series-dir")
    if not (a.begin < a.holdout_from <= a.end and 5 <= a.window <= 240 and a.feed_lag >= 0 and a.entry_lag >= 0
            and a.capital > 0 and 0 < a.max_alloc <= 1 and a.max_positions > 0 and 1 <= a.max_entries_per_day <= 2 and a.history >= a.min_history >= 1
            and 0 < a.trail_pct < 100 and 0 <= a.slip_bps < 10000 and a.min_fee >= 0 and a.per_share_fee >= 0
            and a.min_rvol > 0 and a.min_dollars >= 0 and a.max_spread_bps >= 0
            and 0 < a.min_body <= a.full_body <= 1 and 0 <= a.max_breakout_wick <= 1
            and 0 < a.min_room_atr < a.target_atr <= 1):
        raise ValueError("invalid date split, latency, history, cost or risk configuration")
    if not (math.isfinite(a.min_market_cap_usd) and math.isfinite(a.min_median_dollar_volume_usd)
            and a.min_market_cap_usd > 0 and a.min_median_dollar_volume_usd > 0):
        raise ValueError("market-cap and dollar-volume floors must be finite and positive")
    if bool(a.preplan_date) != bool(a.preplan_output) or (
            a.preplan_date and not (a.begin <= a.preplan_date <= a.end and cal.is_trading_day(a.preplan_date))):
        raise ValueError("provide both preplan arguments and a trading date inside the replay interval")


def add_parser(sub):
    p = sub.add_parser("opening-watch-replay", help="offline 1% watchlist/ATR paper replay from local CSV")
    configure_args(p)
    p.set_defaults(fn=run)


def main(argv=None):
    p = configure_args(argparse.ArgumentParser(description=__doc__))
    run(p.parse_args(argv))


def run(a):
    validate_args(a)
    universe = sorted({x.strip().upper() for x in a.universe.split(",") if x.strip()})
    if not universe:
        raise ValueError("universe cannot be empty")
    if a.series_dir:
        data, bad, premarket, manifest = read_series_dir(a.series_dir, universe, a.begin, a.end, a.allow_synthetic_cache)
        provenance = dict(format="canonical_saved_1m_csv", symbols=manifest,
                          synthetic_test=any(m.get("synthetic") for m in manifest.values()))
    else:
        data, bad, premarket = read(a.input, set(universe), a.begin, a.end)
        provenance = dict(format="combined_1m_csv_user_supplied", source_metadata="not verified by replay")
    eligible_rows, eligible_digest = market_eligibility.load_snapshot(a.eligibility, timestamp) if a.eligibility else (None, None)
    by_period, records = evaluate(data, bad, premarket, universe, a, eligibility=eligible_rows)
    parameters = {k: v for k, v in vars(a).items()
                  if k not in {"input", "series_dir", "output", "records", "universe", "preplan_output", "fn", "cmd", "home", "eligibility"}}
    report = dict(scope="paper research, no orders", universe=universe, parameters=parameters,
                  input_provenance=provenance, periods=by_period,
                  eligibility=dict(mode="point_in_time" if eligible_rows is not None else "unfiltered_research_only",
                                   snapshot_sha256=eligible_digest, research_only=True),
                  limitations=[
                      "Only complete minute sessions priced; observable crossings in incomplete sessions counted separately.",
                      "An evaluable session with no confirmation or fill is distinct from a session without required observations.",
                      "Full-session no-fill summary requires resolved eligibility and warmed complete data for every eligible symbol. Subset statistics can be partial; unfiltered runs are still unfiltered research.",
                      "Historical PIT company-size selection is not established by the supplied symbol list; do not use current constituents as a historical universe.",
                      "Premarket uses only observed available 04:00–09:30 ET bars (strictly before the bell). Opening gap is a separate observation; missing premarket prints are not inferred.",
                      "Below prior low with bearish strength and volume is monitor-only; there is no verified borrow/locate or short execution model.",
                      "Availability assumes historical intervals plus configured feed lag; not measured live.",
                      "OHLCV confirmation is an exploratory liquidity proxy. Quote arm needs a recent causal quote.",
                      "Confirms only on a real closed directional candle: full body OR small breakout wick with a meaningful body. Confirmed-arm planned target is prior close plus at most 1 ATR; gap and move reduce remaining room. Costs and room rechecked at the executable open.",
                      "Confirmed long requires price strictly above prior regular-session high on decision and modeled fill; +1% alone is watch only. Baselines do not impose this filter.",
                      "ATR14 is Wilder true range from prior consecutive complete regular sessions; missing ATR stays unknown. Daily levels/ATR are explanation, not a profitability claim.",
                      "Input needs one consistent point-in-time price/share basis. No corporate-action feed is assumed; plausible split-like opening discontinuities are quarantined, not diagnosed, and other unreported changes cannot be ruled out.",
                      "Signal statistics and hindsight high-of-day ceiling are not portfolio returns.",
                      "Portfolio uses a long-only cash ledger, costs per side, no margin, settled proceeds only; USD, no taxes/FX.",
                      "Chronological test suffix only, not necessarily globally untouched research data."
                  ])
    raw = json.dumps(report, default=str, indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(raw + "\n", encoding="utf-8")
    if a.preplan_output:
        rows = [{k: v for k, v in row.items() if k != "separate_opening_observation"}
                for row in records if row.get("event") == "symbol_session_context" and row["day"] == a.preplan_date]
        plan = dict(session=a.preplan_date, scope="before-open watchlist only; no entries or orders",
                    symbols=rows, data_cutoff="strictly before regular open, New York")
        a.preplan_output.write_text(json.dumps(plan, default=str, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if a.records:
        a.records.write_text(json.dumps(records, default=str, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(raw)


if __name__ == "__main__":
    main()
