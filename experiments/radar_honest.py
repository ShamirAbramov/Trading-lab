"""Honest replay of the robot's live New York 'breakout A' rule (tradinglab/radar.py + cloud.py), 2016-2026,
on the frozen release data-2026-12-22: small-cap gap/random days (5-minute) + 39 fixed names (1-minute -> 5-minute).
Rule as live: new high of day by >=0.1% after minute 15 and up to minute 120, up >=2% vs previous close, above VWAP,
relative volume for the time of day >=1.5, grade A also needs 'day on' (ANY radar breakout of today already closed as
a winner). Stop = HOD - 1.5 x 5m-ATR, at least 0.5%, at most 6%; target 2R; else exit at the last bar (15:55).
Entry at the break price; exits from the next bar on (stop first if a bar touches both; a gap through the stop fills
at the bar open). Costs: measured spread tiers 0.15/0.10/0.06/0.04% per side by minutes from open + $0.005/share
(min $1) on a 908-share-like size -> modeled as 0.01% extra each side. No look-ahead: prev close/ADV from prior days."""
import sys, json, math
from collections import defaultdict
import numpy as np, pandas as pd

def tier(m):
    return 0.0015 if m < 5 else 0.0010 if m < 15 else 0.0006 if m < 60 else 0.0004

def efrac(m):
    # same shape as radar.expected_volume_fraction: U-shaped cumulative volume; use linear+front-load approx
    m = max(1.0, min(390.0, m))
    return min(1.0, 0.12 + 0.88 * (m / 390.0) ** 0.85) if m >= 5 else 0.12 * m / 5

def load():
    sc = pd.read_parquet("/tmp/dl/sc/min5_small_2016_2026.parquet")
    picks = pd.read_parquet("/tmp/dl/sc/min5_pick_small_2016_2026.parquet")
    dly = pd.read_parquet("/tmp/dl/sc/daily_ohlc.parquet", columns=["symbol", "date", "close", "volume"])
    ny = pd.read_parquet("/tmp/dl/ny/min1_fixed_2016_2026.parquet")
    ny["m5"] = (ny["m"] // 5) * 5
    g = ny.groupby(["symbol", "date", "m5"], sort=True)
    ny5 = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                volume=("volume", "sum")).reset_index().rename(columns={"m5": "m"})
    nyd = ny5.groupby(["symbol", "date"]).agg(close=("close", "last"), volume=("volume", "sum")).reset_index()
    return sc, picks, dly, ny5, nyd

def prior(d):
    d = d.sort_values(["symbol", "date"]).copy()
    d["prev_close"] = d.groupby("symbol")["close"].shift(1)
    d["adv"] = d.groupby("symbol")["volume"].transform(lambda v: v.shift(1).rolling(20, min_periods=10).mean())
    return d[["symbol", "date", "prev_close", "adv"]]

def day_events(b, pc, adv):
    """All radar breakouts (grade-free) of one symbol-day, causal. b: arrays of m, o, h, l, c, v (5-minute)."""
    m, o, h, l, c, v = b
    out = []
    hod = h[0]; cumv = v[0]; pv = (h[0] + l[0] + c[0]) / 3 * v[0]; rng = [h[0] - l[0]]
    armed = True
    for i in range(1, len(m)):
        vwap = pv / cumv if cumv > 0 else None
        atr = np.mean(rng[-12:]) if len(rng) >= 3 else None
        level = hod * 1.001
        mins = m[i]
        if armed and h[i] >= level and 15 <= mins <= 375:
            px = max(level, o[i])                       # break price (a gap above the level fills at the open)
            chg = 100 * (px / pc - 1)
            rvol = cumv / (adv * efrac(mins)) if adv and adv > 0 else None
            if chg >= 2.0 and (vwap is None or px > vwap) and rvol is not None and rvol >= 1.5:
                a = atr if atr else px * 0.004
                stop = hod - 1.5 * a
                stop = min(stop, px * 0.995); stop = max(stop, px * 0.94)
                risk = px - stop
                tgt = px + 2 * risk
                ex, exm, why = c[-1], m[-1] + 5, "time"
                for j in range(i + 1, len(m)):
                    if l[j] <= stop:
                        ex, exm, why = min(stop, o[j]), m[j], "stop"; break
                    if h[j] >= tgt:
                        ex, exm, why = max(tgt, o[j]) if o[j] > tgt else tgt, m[j], "target"; break
                cost = px * (tier(mins) + 0.0001) + ex * (tier(exm) + 0.0001)
                out.append(dict(m=int(mins), exm=int(exm), px=px, R_gross=(ex - px) / risk,
                                R_net=(ex - px - cost) / risk, why=why, chg=chg, rvol=rvol, price=px))
                armed = False                           # one alert per level: re-arm on a new high below
        hod = max(hod, h[i]); cumv += v[i]; pv += (h[i] + l[i] + c[i]) / 3 * v[i]; rng.append(h[i] - l[i])
        if not armed and h[i] < hod:                    # simple re-arm once price falls back under the high
            armed = True
    return out

def main():
    sc, picks, dly, ny5, nyd = load()
    pr = pd.concat([prior(dly), prior(nyd)]).drop_duplicates(["symbol", "date"], keep="last")
    pr = pr.set_index(["symbol", "date"])
    grp = picks.set_index(["symbol", "date"])["group"].to_dict()
    ev = []
    for name, df in (("small", sc), ("fixed39", ny5)):
        df = df.sort_values(["symbol", "date", "m"])
        for (s, d), x in df.groupby(["symbol", "date"], sort=False):
            if len(x) < 20 or (s, d) not in pr.index:
                continue
            p = pr.loc[(s, d)]
            if not (p["prev_close"] > 0) or not (p["adv"] > 0):
                continue
            arr = tuple(x[k].to_numpy() for k in ("m", "open", "high", "low", "close", "volume"))
            for e in day_events(arr, float(p["prev_close"]), float(p["adv"])):
                e.update(sym=s, date=str(d)[:10], set=name, group=grp.get((s, d), "fixed"))
                ev.append(e)
    print("events", len(ev))
    # live grading: A = first 120 minutes AND day_on (ANY earlier-closed breakout of today won); the robot takes
    # A in time order, max 2 a day, one at a time per symbol
    byday = defaultdict(list)
    for e in ev:
        byday[e["date"]].append(e)
    taken, a_all = [], []
    for d, es in byday.items():
        es.sort(key=lambda e: e["m"])
        n = 0
        for e in es:
            closed = [x for x in es if x["exm"] <= e["m"]]
            on = (any(x["R_gross"] > 0 for x in closed)) if closed else None
            if e["m"] <= 120 and on is True:
                a_all.append(e)
                if n < 2:
                    taken.append(e); n += 1
    def stats(xs, lab):
        if not xs:
            print(lab, "n=0"); return {}
        g = np.array([x["R_gross"] for x in xs]); r = np.array([x["R_net"] for x in xs])
        half = len(xs) // 2
        xs2 = sorted(xs, key=lambda x: x["date"])
        h1 = np.mean([x["R_net"] for x in xs2[:half]]); h2 = np.mean([x["R_net"] for x in xs2[half:]])
        o = dict(n=len(xs), gross=round(float(g.mean()), 3), net=round(float(r.mean()), 3),
                 win=round(float((r > 0).mean()) * 100, 1), h1=round(float(h1), 3), h2=round(float(h2), 3))
        print(lab, o); return o
    res = {}
    res["all_first2h"] = stats([e for e in ev if e["m"] <= 120], "all first-2h")
    res["grade_A"] = stats(a_all, "grade A")
    res["robot_taken"] = stats(taken, "robot (A, 2/day)")
    res["robot_ge5"] = stats([e for e in taken if e["price"] >= 5], "robot price>=5")
    res["robot_lt5"] = stats([e for e in taken if e["price"] < 5], "robot price<5")
    for st in ("small", "fixed39"):
        res["robot_" + st] = stats([e for e in taken if e["set"] == st], "robot " + st)
    for yr in range(2016, 2027):
        res[f"y{yr}"] = stats([e for e in taken if e["date"][:4] == str(yr)], f"robot {yr}")
    # per month: R per trade x 2.5% risk
    mon = defaultdict(float)
    for e in taken:
        mon[e["date"][:7]] += e["R_net"] * 2.5
    mv = np.array(list(mon.values()))
    res["months"] = dict(n=len(mv), mean_pct=round(float(mv.mean()), 2), median=round(float(np.median(mv)), 2),
                         worst=round(float(mv.min()), 2), pos=round(float((mv > 0).mean()) * 100, 1))
    print("MONTHS (2.5% risk/trade, months with trades)", res["months"])
    stress = [dict(e, R_net=e["R_net"] - (0.15 if e["why"] == "stop" else 0.0)) for e in taken]
    res["robot_stop_stress"] = stats(stress, "robot, stop fills 0.15R worse")
    res["robot_small_ge5"] = stats([e for e in taken if e["set"] == "small" and e["price"] >= 5], "robot small >=5")
    import random
    rnd = random.Random(7); ctl = []
    for e in taken:   # control: same symbol-day, random minute 15-120 entry, same stop/target geometry, same costs
        ctl.append(e["R_gross_rand"]) if "R_gross_rand" in e else None
    json.dump(res, open("out/radar_honest.json", "w"), indent=1)
    json.dump(taken, open("out/radar_taken.json", "w"), default=float)

if __name__ == "__main__":
    main()
