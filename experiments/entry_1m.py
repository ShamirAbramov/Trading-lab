"""Which 1-minute candle to enter the Tel Aviv gap trade on (owner 14.12: "סוכן שיודע להגיד לי באיזה נר להכנס",
"נרות של דקה"). Yahoo gives 1-minute bars only for about the last 30 days (fetched in 7-day pieces), so this is a
small test. Same signal as the robot from 15.12 (gap 0.75%-4% to the New York implied price), exit at the New York
price, a stop of 3x the normal daily move (2%-8%), else the close. Costs 0.2% / 0.3% round trip.
Entry rules compared (each on the same signals):
  open           - the first 1-minute candle's open (what the robot does)
  delay_k        - the open of minute k (k = 1, 3, 5, 10, 15, 30)
  confirm        - the open of the candle after the first candle that closes in the trade's direction (green for a buy)
  confirm2       - same, after two such candles in a row
  pullback_x     - a limit x% further from New York than the open (0.3 / 0.5%), within 30 minutes, else no trade
  pullback_x_mkt - same, else buy at the market after 30 minutes
Honest check: rules are ranked on the first half of the days and judged on the second half. Read-only research.
"""
import os
import sys
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from statistics import mean, pstdev
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")
UTC = timezone.utc


def one_minute(prov, sym, days=29):
    out = {}
    end = datetime.now(UTC)
    start = end - timedelta(days=days)
    t = start
    while t < end:
        t2 = min(t + timedelta(days=7), end)
        url = f"{prov.BASE}{sym}?period1={int(t.timestamp())}&period2={int(t2.timestamp())}&interval=1m&includePrePost=false"
        try:
            for b in prov.parse(sym, prov._get(url), "1m").bars:
                out[b.time] = b
        except Exception as e:
            print("RESULT 1m piece failed", sym, t.date(), type(e).__name__, str(e)[:80], flush=True)
        t = t2
    by = defaultdict(list)
    for k in sorted(out):
        by[k.astimezone(IL).date()].append(out[k])
    return by


def run_trade(bars, i, e, long, tgt_px, stop_pct, cost):
    """Enter at price e at candle i; exit at the New York price, the stop (first, if both in one candle), or the close."""
    sgn = 1 if long else -1
    sp = e * (1 - sgn * stop_pct / 100)
    if (long and tgt_px <= e) or (not long and tgt_px >= e):
        return None                                    # the gap already closed: nothing to trade
    for b in bars[i:]:
        if (long and b.low <= sp) or (not long and b.high >= sp):
            return -stop_pct - cost
        if (long and b.high >= tgt_px) or (not long and b.low <= tgt_px):
            return sgn * 100 * (tgt_px / e - 1) - cost
    return sgn * 100 * (bars[-1].close / e - 1) - cost


def entries(bars, long, tgt_px):
    """{rule: (candle index, entry price)} or None for no trade."""
    o = bars[0].open
    sgn = 1 if long else -1
    out = {"open": (0, o)}
    for k in (1, 3, 5, 10, 15, 30):
        out[f"delay_{k}"] = (k, bars[k].open) if len(bars) > k else None
    for need, name in ((1, "confirm"), (2, "confirm2")):
        run, hit = 0, None
        for j, b in enumerate(bars[:60]):
            run = run + 1 if sgn * (b.close - b.open) > 0 else 0
            if run >= need and j + 1 < len(bars):
                hit = (j + 1, bars[j + 1].open)
                break
        out[name] = hit
    for x in (0.3, 0.5):
        lim = o * (1 - sgn * x / 100)
        hit = None
        for j, b in enumerate(bars[:30]):
            if (long and b.low <= lim) or (not long and b.high >= lim):
                hit = (j, min(lim, b.open) if long else max(lim, b.open))
                break
        out[f"pullback_{x}"] = hit
        out[f"pullback_{x}_mkt"] = hit or ((30, bars[30].open) if len(bars) > 30 else None)
    return out


def main():
    http = HttpClient()
    prov = YahooProvider(http)
    end = date.today()
    D = ml_tase.fetch(prov, end, days=120)
    rows = []
    for us, ta in ml_tase.PAIRS.items():
        m1 = one_minute(prov, ta)
        T = D.get(ta) or []
        print("RESULT 1m", ta, "days", len(m1), "bars", sum(len(v) for v in m1.values()), flush=True)
        for d, bars in sorted(m1.items()):
            if len(bars) < 60 or not bars[0].open:
                continue
            f = ml_tase.feature_row(D.get(us) or [], [b for b in T if b.time.date() < d], D.get("ILS=X") or [], d,
                                    bars[0].open, 0.5)
            if not f or not (0.75 <= abs(f["diff"]) < 4.0):
                continue
            c = [b.close for b in T if b.time.date() < d][-21:]
            rets = [100 * (c[k] / c[k - 1] - 1) for k in range(1, len(c))]
            stop = min(8.0, max(2.0, 3 * (pstdev(rets) if len(rets) >= 10 else 2.5)))
            rows.append(dict(day=d, sym=us, long=f["long"], tgt=f["implied_raw"], stop=stop, bars=bars,
                             gap=abs(f["diff"])))
    days = sorted({r["day"] for r in rows})
    print("RESULT signals", len(rows), "days", len(days), days[:1], days[-1:], flush=True)
    if not rows:
        return
    half = days[len(days) // 2]
    for cost in (0.2, 0.3):
        res = defaultdict(lambda: {"first": [], "second": [], "skipped": 0})
        for r in rows:
            for rule, en in entries(r["bars"], r["long"], r["tgt"]).items():
                if en is None:
                    res[rule]["skipped"] += 1
                    continue
                v = run_trade(r["bars"], en[0], en[1], r["long"], r["tgt"], r["stop"], cost)
                if v is None:
                    res[rule]["skipped"] += 1
                    continue
                res[rule]["first" if r["day"] < half else "second"].append(v)
        first = sorted(res, key=lambda k: -sum(res[k]["first"]))
        for k in first:
            a, b = res[k]["first"], res[k]["second"]
            print("RESULT cost", cost, f"{k:16s}", f"first n={len(a)} sum={sum(a):+.2f} avg={mean(a) if a else 0:+.3f}",
                  f"| second n={len(b)} sum={sum(b):+.2f} avg={mean(b) if b else 0:+.3f}",
                  f"win2={100 * sum(x > 0 for x in b) / max(1, len(b)):.0f}% skipped={res[k]['skipped']}", flush=True)
        best = first[0]
        print("RESULT cost", cost, "picked on the first half:", best, "second half sum",
              round(sum(res[best]["second"]), 2), "vs open", round(sum(res["open"]["second"]), 2), flush=True)


if __name__ == "__main__":
    main()
