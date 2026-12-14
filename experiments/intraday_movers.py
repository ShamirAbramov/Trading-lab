"""Day trading on charts with 5-10% targets (owner 14.12: "תמיד לכוון לעסקאות של 5-10 אחוז"), whole US market + Tel Aviv.

Universe (US): every common stock in the NASDAQ/NYSE directories, price >= $2 and median dollar volume >= $5M/day.
"In play" days: the stock opens 4%+ above yesterday's close (known at the open: no look-ahead). Tel Aviv: the index
lists (TA-35/TA-125), gap 2%+. 5-minute bars: Yahoo keeps ~60 days, so this is a short test.
Setups (long only), entry rules use only candles up to that moment:
  orb5 / orb15 / orb30 - break of the opening range high (first 5/15/30 min), stop at the range low
  hod                  - new high of the day after the first hour, on a candle with 1.5x the day's average volume,
                         stop at the low of the last 6 candles
  vwap                 - up 2%+ on the day, dips under VWAP, then a candle closes back above: enter next candle,
                         stop at the dip's low
  flag                 - a run of 4%+ from the open in the first hour, a pullback of at most half of it over 3-8
                         candles, then a break of the pullback's high; stop at the pullback low
Targets: +5%, +7.5%, +10% from the entry, and 2x the risk. Stop first if both are in one candle. Else out at the close.
Skipped when the stop is more than 6% or less than 0.5% away. Costs incl. slippage: US 0.25% / 0.5%, TASE 0.35%.
Honest check: everything is ranked on the first half of the days and judged on the second half.
ML: a model (logit / boosted stumps) ranks the 5%-target trades on what was known at entry; trained on the first half,
scored on the second (AUC, and the result of its top third vs all). Read-only research.
"""
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from math import log
from statistics import mean, median
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.market_universe import fetch_directory, liquidity_screen  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

TARGETS = (5.0, 7.5, 10.0, "2R")
SETUPS = ("orb5", "orb15", "orb30", "hod", "vwap", "flag")


def session(bars, tz, start, end):
    by = defaultdict(list)
    for b in bars:
        t = b.time.astimezone(tz)
        if start <= (t.hour, t.minute) < end:
            by[t.date()].append(b)
    return by


def vwap_series(bars):
    pv = v = 0.0
    out = []
    for b in bars:
        tp = (b.high + b.low + b.close) / 3
        pv += tp * (b.volume or 0)
        v += b.volume or 0
        out.append(pv / v if v else tp)
    return out


def signals(bars, first_hour_bars):
    """{setup: (entry_index, entry_price, stop)} using only candles up to each point."""
    out = {}
    o = bars[0].open
    for name, k in (("orb5", 1), ("orb15", 3), ("orb30", 6)):
        if len(bars) <= k:
            continue
        hi, lo = max(b.high for b in bars[:k]), min(b.low for b in bars[:k])
        for j in range(k, min(len(bars), k + 24)):
            if bars[j].high > hi:
                out[name] = (j, max(hi, bars[j].open), lo)
                break
    vols = []
    for j, b in enumerate(bars):
        vols.append(b.volume or 0)
        if j < first_hour_bars or j < 7:
            continue
        prev_hi = max(x.high for x in bars[:j])
        if b.high > prev_hi and (b.volume or 0) >= 1.5 * mean(vols[:-1] or [1]):
            out["hod"] = (j, max(prev_hi, b.open), min(x.low for x in bars[j - 6:j]))
            break
    vw = vwap_series(bars)
    dipped, dip_low = False, None
    for j in range(3, len(bars) - 1):
        b = bars[j]
        if b.close < vw[j] and b.close > o * 1.0:
            dipped, dip_low = True, min(dip_low or b.low, b.low)
        elif dipped and b.close > vw[j] and b.close >= o * 1.02:
            out["vwap"] = (j + 1, bars[j + 1].open, dip_low)
            break
        if dipped:
            dip_low = min(dip_low, b.low)
    run_hi, run_j = None, None
    for j, b in enumerate(bars[:first_hour_bars]):
        if b.high >= o * 1.04 and (run_hi is None or b.high > run_hi):
            run_hi, run_j = b.high, j
    if run_hi:
        move = run_hi - o
        for j in range(run_j + 3, min(len(bars), run_j + 9)):
            seg = bars[run_j + 1:j + 1]
            lo = min(x.low for x in seg)
            if lo < run_hi - move / 2:
                break
            fh = max(x.high for x in seg)
            if j + 1 < len(bars) and bars[j + 1].high > fh:
                out["flag"] = (j + 1, max(fh, bars[j + 1].open), lo)
                break
    return out


def trade(bars, i, e, stop, tgt):
    for b in bars[i:]:
        if b.low <= stop:
            return 100 * (min(stop, b.open) / e - 1), "stop"
        if b.high >= tgt:
            return 100 * (max(tgt, b.open if b is bars[i] else tgt) / e - 1), "target"
    return 100 * (bars[-1].close / e - 1), "close"


def feats(bars, i, e, stop, setup, gap, prev, daily_ctx):
    o = bars[0].open
    vol_so_far = sum(b.volume or 0 for b in bars[:i]) or 1
    return [gap, 100 * (e / o - 1), 100 * (e / stop - 1), log(1 + vol_so_far / max(1.0, daily_ctx["avg_vol"])), i / 78.0,
            daily_ctx["prev_chg"], daily_ctx["atr_pct"], daily_ctx["above_sma20"], log(max(e, 0.5)),
            100 * (max(b.high for b in bars[:i + 1]) / o - 1), 100 * (min(b.low for b in bars[:i + 1]) / o - 1)] + \
           [1.0 if setup == s else 0.0 for s in SETUPS]


def study(name, D5, daily, gap_min, costs, tz, start, end, first_hour_bars):
    rows = []
    for sym, bars5 in D5.items():
        dd = {b.time.date(): b for b in daily.get(sym, [])}
        dkeys = sorted(dd)
        for d, bars in session(bars5, tz, start, end).items():
            if len(bars) < 30 or d not in dd:
                continue
            k = dkeys.index(d)
            if k < 21:
                continue
            pc = dd[dkeys[k - 1]].close
            gap = 100 * (bars[0].open / pc - 1)
            if gap < gap_min:
                continue
            hist = [dd[x] for x in dkeys[k - 21:k]]
            ctx = dict(avg_vol=mean(h.volume for h in hist) / 78, prev_chg=100 * (pc / hist[-2].close - 1),
                       atr_pct=mean(100 * (h.high - h.low) / h.close for h in hist[-14:]),
                       above_sma20=100 * (pc / mean(h.close for h in hist[-20:]) - 1))
            for setup, (i, e, stop) in signals(bars, first_hour_bars).items():
                if not e or not (0.5 <= 100 * (1 - stop / e) <= 6):
                    continue
                f = feats(bars, i, e, stop, setup, gap, pc, ctx)
                for tg in TARGETS:
                    tp = e * (1 + (2 * (1 - stop / e) if tg == "2R" else tg / 100))
                    r, how = trade(bars, i, e, stop, tp)
                    rows.append(dict(day=d, sym=sym, setup=setup, tg=tg, gross=r, how=how, x=f))
    days = sorted({r["day"] for r in rows})
    print("RESULT", name, "trades", len(rows) // len(TARGETS), "days", len(days), "stocks", len({r["sym"] for r in rows}), flush=True)
    if not days:
        return
    half = days[len(days) // 2]
    for cost in costs:
        agg = defaultdict(lambda: {"a": [], "b": [], "hit": 0, "stops": 0})
        for r in rows:
            g = agg[(r["setup"], r["tg"])]
            g["a" if r["day"] < half else "b"].append(r["gross"] - cost)
            g["hit"] += r["how"] == "target"
            g["stops"] += r["how"] == "stop"
        ranked = sorted(agg, key=lambda k: -sum(agg[k]["a"]))
        for k in ranked:
            g = agg[k]
            n = len(g["a"]) + len(g["b"])
            print("RESULT", name, "cost", cost, f"{k[0]:6s} target {k[1]!s:4s}", f"n={n} hit={100 * g['hit'] / n:.0f}% stop={100 * g['stops'] / n:.0f}%",
                  f"| first avg={mean(g['a']) if g['a'] else 0:+.3f} sum={sum(g['a']):+.1f}",
                  f"| second avg={mean(g['b']) if g['b'] else 0:+.3f} sum={sum(g['b']):+.1f} n2={len(g['b'])}", flush=True)
        best = ranked[0]
        print("RESULT", name, "cost", cost, "picked on first half:", best, "second-half avg",
              round(mean(agg[best]["b"]) if agg[best]["b"] else 0, 3), flush=True)
    # ML on the 5% target trades
    data = [r for r in rows if r["tg"] == 5.0]
    tr = [r for r in data if r["day"] < half]
    te = [r for r in data if r["day"] >= half]
    if len(tr) >= 100 and len(te) >= 50:
        for kind in ("logit", "gbm"):
            mu = [mean(r["x"][j] for r in tr) for j in range(len(tr[0]["x"]))]
            sd = [max(1e-9, (mean((r["x"][j] - mu[j]) ** 2 for r in tr)) ** 0.5) for j in range(len(mu))]
            z = lambda x: [(a - m) / s for a, m, s in zip(x, mu, sd)]  # noqa: E731
            m = ml.model_fit(kind, [z(r["x"]) for r in tr], [int(r["how"] == "target") for r in tr])
            p = [ml.model_predict(m, z(r["x"])) for r in te]
            y = [int(r["how"] == "target") for r in te]
            au = ml.auc(p, y)
            order = sorted(range(len(te)), key=lambda j: -p[j])
            top = order[:len(te) // 3]
            c = costs[0]
            print("RESULT", name, "ML", kind, f"test n={len(te)} AUC={au if au is None else round(au, 3)}",
                  f"all avg={mean(r['gross'] - c for r in te):+.3f} hit={100 * mean(y):.0f}%",
                  f"top third avg={mean(te[j]['gross'] - c for j in top):+.3f} hit={100 * mean(y[j] for j in top):.0f}%", flush=True)


def main():
    http = HttpClient()
    prov = YahooProvider(http)
    end = date.today()
    # Tel Aviv first (small)
    try:
        from experiments.tase_universe import tickers
        ta = [s + ".TA" for s in tickers(http)]
        d5 = {s: ser.bars for s, (ok, ser) in pmap(lambda s: prov.intraday(s, "5m", 59), ta, workers=6).items() if ok and ser.bars}
        dl = {s: ser.bars for s, (ok, ser) in pmap(lambda s: prov.daily(s, end - timedelta(days=140), end + timedelta(days=1)), ta, workers=6).items() if ok and ser.bars}
        study("TASE", d5, dl, 2.0, (0.35, 0.5), ZoneInfo("Asia/Jerusalem"), (10, 0), (17, 25), 12)
    except Exception as e:
        print("RESULT TASE failed", type(e).__name__, str(e)[:200], flush=True)
    syms = sorted(fetch_directory(http))
    print("RESULT US directory", len(syms), flush=True)
    keep = liquidity_screen(prov, syms, end, min_price=2.0, min_dollar_vol=5e6, log=lambda m: print("RESULT", m, flush=True))
    us = sorted(keep)
    dl = {s: ser.bars for s, (ok, ser) in pmap(lambda s: prov.daily(s, end - timedelta(days=140), end + timedelta(days=1)), us, workers=8).items() if ok and ser.bars}
    cand = set()
    for s, bs in dl.items():
        for a, b in zip(bs, bs[1:]):
            if b.time.date() >= end - timedelta(days=58) and a.close and b.open / a.close - 1 >= 0.04:
                cand.add(s)
    print("RESULT US liquid", len(us), "with a 4%+ gap day in 58 days", len(cand), flush=True)
    d5 = {s: ser.bars for s, (ok, ser) in pmap(lambda s: prov.intraday(s, "5m", 59), sorted(cand), workers=8).items() if ok and ser.bars}
    study("US", d5, dl, 4.0, (0.25, 0.5), ZoneInfo("America/New_York"), (9, 30), (16, 0), 12)


if __name__ == "__main__":
    main()
