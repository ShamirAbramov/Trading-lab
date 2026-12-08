"""Catch the crypto move EARLY: enter while a coin is climbing (first time it is +X% on the UTC day, with volume
above usual for that time of day), instead of after a +10% day. Real Coinbase 15-minute candles, last 12 months.
Filters: BTC above its 50-day average (trend), optionally BTC itself up on the day.
Exits compared: hold 24h; stop -5% / target +10%; stop -4% / target +8%; trailing stop 5% from the high (max 48h).
Cost 0.2% round trip. Also the base rate: after +X%, how often did the coin reach +10% on the same day.
"""
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crypto_test as ct  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402

UTC = timezone.utc


def run_exit(path, e, kind):
    if kind == "hold24h":
        return path[min(95, len(path) - 1)]["close"] / e - 1 if path else 0
    if kind.startswith("sl"):
        sl, tp = {"sl5tp10": (0.05, 0.10), "sl4tp8": (0.04, 0.08)}[kind]
        for x in path[:96]:
            if x["low"] <= e * (1 - sl):
                return -sl
            if x["high"] >= e * (1 + tp):
                return tp
        return path[min(95, len(path) - 1)]["close"] / e - 1 if path else 0
    hi = e
    for x in path[:192]:
        if x["low"] <= hi * 0.95:
            return hi * 0.95 / e - 1
        hi = max(hi, x["high"])
    return path[min(191, len(path) - 1)]["close"] / e - 1 if path else 0


def main():
    end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    res = pmap(lambda c: ct.candles(c, 900, end - timedelta(days=365), end), ct.COINS, workers=4)
    B = {c: v for c, (ok, v) in res.items() if ok and len(v) > 5000}
    dres = pmap(lambda c: ct.candles(c, 86400, end - timedelta(days=500), end), ["BTC"], workers=1)
    btcd = {b["t"].date(): b["close"] for b in dres["BTC"][1]}
    bd = sorted(btcd)
    trend = {d: btcd[d] > mean(btcd[x] for x in bd[max(0, i - 49):i + 1]) for i, d in enumerate(bd)}
    btc15 = {b["t"]: b["close"] for b in B.get("BTC", [])}
    out = defaultdict(list)
    for c, bars in B.items():
        if c == "BTC":
            continue
        by = defaultdict(list)
        for b in bars:
            by[b["t"].date()].append(b)
        days = sorted(by)
        idx = {b["t"]: i for i, b in enumerate(bars)}
        for di, d in enumerate(days):
            if di < 21:
                continue
            day = by[d]
            prev_close = by[days[di - 1]][-1]["close"]
            prev_d = days[di - 1]
            usual = defaultdict(list)
            for dd in days[di - 20:di]:
                for k, b in enumerate(by[dd]):
                    usual[k].append(b["vol"])
            btc_open = btc15.get(day[0]["t"])
            for X in (3, 5):
                lvl = prev_close * (1 + X / 100)
                cv = cu = 0.0
                for k, b in enumerate(day):
                    cv += b["vol"]
                    cu += mean(usual[k]) if usual.get(k) else 0
                    if b["high"] >= lvl and day[0]["open"] < lvl:
                        rvol = cv / cu if cu else 0
                        if rvol < 2:
                            break
                        e = max(lvl, b["open"])
                        reached10 = max(x["high"] for x in day[k:]) >= prev_close * 1.10
                        path = bars[idx[b["t"]] + 1:]
                        btc_up = btc_open and btc15.get(b["t"]) and btc15[b["t"]] > btc_open
                        tags = ["ALL"] + (["BTC trend"] if trend.get(prev_d) else []) + \
                               (["BTC trend + BTC up today"] if trend.get(prev_d) and btc_up else [])
                        for tg in tags:
                            out[(X, tg)].append(dict(day=d, reached10=reached10,
                                                     **{kd: run_exit(path, e, kd) - 0.002 for kd in ("hold24h", "sl5tp10", "sl4tp8", "trail5")}))
                        break
    for (X, tg), v in sorted(out.items()):
        v.sort(key=lambda r: r["day"])
        h = len(v) // 2
        line = f"RESULT +{X}% {tg:26s} n={len(v):4d} reached +10% same day {100 * mean(r['reached10'] for r in v):4.0f}%"
        for kd in ("hold24h", "sl5tp10", "sl4tp8", "trail5"):
            line += f" | {kd} {100 * mean(r[kd] for r in v):+.2f}% (h1 {100 * mean(r[kd] for r in v[:h]):+.2f} h2 {100 * mean(r[kd] for r in v[h:]):+.2f})"
        print(line, flush=True)


if __name__ == "__main__":
    main()
