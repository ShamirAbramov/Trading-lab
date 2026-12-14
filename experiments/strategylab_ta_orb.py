"""Tel Aviv: opening-range breakout entries with the owner's exit idea (14.12: "להחזיק עד היעד או קרוב ליעד ולמקם
כל פעם סטופ בהתאם") vs the other exit methods. Yahoo 5-minute bars, the last 59 sessions (all Yahoo keeps), TA index
members from the Wikipedia pages (missed.tase_tickers), session 09:59-17:15 Israel time.
Entry: ORB5 / ORB15 = a 5-minute close above the high of the first 1 / 3 candles within the first 2 hours, above
VWAP; fill at the next candle's open + 0.05%; stop at the range low. One trade per stock per day, long only.
Exits (stop always first, never moved away; exit at the last candle's close otherwise):
  fixed2r      2R target
  be2r         stop to entry after +1R, 2R target
  trail        stop = highest close - 2 ATR5 (updated on closes)
  chand        stop = highest high - 3 ATR5, no target
  step         owner's idea: after +1R stop to entry, then under the lowest low of the last 2 candles, no target
  step_4r      the same with a 4R target
  partial_step half at 1R, rest stepped under the last 2 candles' lows
  hold         stop only, out at the close
Costs: 0.05% slippage per side + 0.2% round trip (0.3% total); also shown at 0.15%. ATR5 = average 5-minute true
range of the previous 10 sessions. Halves: first vs second half of the days (pick on the first, check the second).
Also: what each exit did on 14.12 for TSEM, ORA, ESLT, ISCN, TASE."""
import os
import sys
from collections import defaultdict
from datetime import timedelta, timezone
from statistics import mean
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.missed import tase_tickers, vwap  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")
SLIP, FEE = 0.0005, 0.002
EXITS = ["fixed2r", "be2r", "trail", "chand", "step", "step_4r", "partial_step", "hold"]
TODAY_SYMS = ["TSEM.TA", "ORA.TA", "ESLT.TA", "ISCN.TA", "TASE.TA"]


def sessions(bars):
    by = defaultdict(list)
    for b in bars:
        t = b.time.astimezone(IL)
        if (9, 59) <= (t.hour, t.minute) < (17, 15):
            by[t.date()].append(b)
    return dict(sorted(by.items()))


def simulate(bars, i, stop0, atr, exit_name):
    """Signal on candle i (closed); fill at candle i+1 open. Returns (ret, risk, reason, exit_time) or None."""
    if i + 1 >= len(bars):
        return None
    e = bars[i + 1].open * (1 + SLIP)
    rk = e - stop0
    if rk <= 0 or not 0.002 <= rk / e <= 0.08:
        return None
    st, tgt, peak, best_c = stop0, None, e, e
    if exit_name in ("fixed2r", "be2r"):
        tgt = e + 2 * rk
    if exit_name == "step_4r":
        tgt = e + 4 * rk
    half, half_px = False, None
    for k in range(i + 1, len(bars)):
        b = bars[k]
        if k > i + 1 and b.open <= st:
            px, why = b.open, "stop"
            break
        if b.low <= st:
            px, why = st, ("breakeven/step" if st > stop0 else "stop")
            break
        if exit_name == "partial_step" and not half and b.high >= e + rk:
            half, half_px = True, max(e + rk, b.open)
            st = max(st, e)
        if tgt and b.high >= tgt:
            px, why = max(tgt, b.open), "target"
            break
        peak = max(peak, b.high)
        best_c = max(best_c, b.close)
        # end-of-candle updates, used from the next candle on
        if exit_name in ("be2r", "step", "step_4r") and peak >= e + rk:
            st = max(st, e)
        if exit_name in ("step", "step_4r", "partial_step") and peak >= e + rk and k >= 1:
            st = max(st, min(bars[k].low, bars[k - 1].low))
        if exit_name == "trail" and atr:
            st = max(st, best_c - 2 * atr)
        if exit_name == "chand" and atr:
            st = max(st, peak - 3 * atr)
    else:
        px, why = bars[-1].close, "close"
    ret = (px * (1 - SLIP) - e) / e
    if half:
        ret = 0.5 * ret + 0.5 * ((half_px * (1 - SLIP) - e) / e)
    return ret, rk / e, why, bars[k].time.astimezone(IL).strftime("%H:%M") if why != "close" else "17:14"


def signals(bars, n_open):
    if len(bars) < 30:
        return None
    hi = max(b.high for b in bars[:n_open])
    lo = min(b.low for b in bars[:n_open])
    vw = vwap(bars)
    for j in range(n_open, min(len(bars) - 1, 24)):
        if bars[j].close > hi and bars[j].close > vw[j]:
            return j, lo
    return None


def one(prov, sym):
    try:
        s = prov.intraday(sym, "5m", 59)
    except Exception:
        return sym, None
    return sym, sessions(s.bars)


def main():
    prov = YahooProvider()
    syms = sorted(set(tase_tickers("lab")) | set(TODAY_SYMS))
    res = pmap(lambda s: one(prov, s)[1], syms, workers=4)
    data = {k: r for k, (ok, r) in res.items() if ok and r}
    print(f"symbols {len(syms)}, with data {len(data)}")
    rows = []
    today_rows = []
    for sym, days in data.items():
        ds = list(days)
        trs = []
        for n, d in enumerate(ds):
            bars = days[d]
            prev = []
            for x in ds[max(0, n - 10):n]:
                bb = days[x]
                prev += [max(b.high, a.close) - min(b.low, a.close) for a, b in zip(bb, bb[1:])]
            atr = mean(prev) if len(prev) > 50 else None
            for name, n_open in (("orb5", 1), ("orb15", 3)):
                sg = signals(bars, n_open)
                if not sg:
                    continue
                j, lo = sg
                res = {x: simulate(bars, j, lo, atr, x) for x in EXITS}
                if res["fixed2r"] is None:
                    continue
                rows.append(dict(sym=sym, day=d, n=n, setup=name, **{x: res[x] for x in EXITS}))
                if sym in TODAY_SYMS and d == ds[-1] and name == "orb5":
                    today_rows.append((sym, d, bars[j + 1].time.astimezone(IL).strftime("%H:%M"),
                                       round(100 * (bars[-1].close / bars[0].open - 1), 2), res))
    days_all = sorted({r["day"] for r in rows})
    mid = days_all[len(days_all) // 2] if days_all else None
    print(f"signals {len(rows)}, days {len(days_all)} ({days_all[0] if days_all else ''}..{days_all[-1] if days_all else ''}), split {mid}")
    for setup in ("orb5", "orb15"):
        print(f"\n== {setup}: average per trade after 0.3% costs (R = return / risk). first half | second half | all")
        for x in EXITS:
            out = []
            for part in ("first", "second", "all"):
                rr = [r for r in rows if r["setup"] == setup and r[x] and
                      (part == "all" or (part == "first") == (r["day"] < mid))]
                if not rr:
                    out.append("-")
                    continue
                R = [(r[x][0] - FEE) / (r[x][1] + FEE) for r in rr]
                pct = [100 * (r[x][0] - FEE) for r in rr]
                pct15 = [100 * (r[x][0] - 0.001) for r in rr]
                out.append(f"n={len(rr):4} {mean(R):+.3f}R {mean(pct):+.3f}% win {100 * sum(p > 0 for p in pct) / len(pct):.0f}% (cost .15%: {mean(pct15):+.3f}%)")
            print(f"{x:13} | " + " | ".join(out))
    print("\n== 14.12, orb5 entry on the five stocks: result per exit after 0.3% costs (exit reason, time)")
    for sym, d, at, day_pct, res in today_rows:
        line = ", ".join(f"{x} {100 * (res[x][0] - FEE):+.2f}% ({res[x][2]} {res[x][3]})" for x in EXITS if res[x])
        print(f"{sym} {d} entry {at}, day open->close {day_pct:+.2f}%: {line}")
    missing = [s for s in TODAY_SYMS if s not in {t[0] for t in today_rows}]
    if missing:
        print("no orb5 entry today (or no data):", missing)


if __name__ == "__main__":
    main()
