"""Small-cap breakout A, re-run after Dot's QA 23.12 07:55Z (collab #1). Fixes:
 1 exit time = END of the exit candle; 'day on' uses only trades whose exit candle ENDED by the new entry candle's start
 2 entry candle: if its low reaches the stop, the trade is a stop (conservative; counted as 'ambiguous')
 3 commission $0.005/share, min $1 per order, on the book's real size (2.5% risk of 20,000 ILS at fx 3.3, <= 1/3 equity)
   + measured spread tiers; second variant: target as a resting limit (no spread), time exit in the closing auction
 4 one position per symbol, max 2 a day, ties by (minute, symbol)
 5 only complete days (>= 74 of 78 bars, first bar at 9:30), prior close/ADV from 20 full prior sessions
 Small names only (no fixed list), ADV < $100M as the live book. Train 2016-21, test 2022-26. Random control:
 same symbol-day, random entry candle after the break, same stop %, same rules. Gates (pre-set): test n>=100,
 net>0, stress (commission x2, stop fills 0.15R worse) >0, beats random in >=19/20 draws."""
import json, random
from collections import defaultdict
import numpy as np, pandas as pd, sys
AMB, FULL, OLDON = (int(a) for a in (sys.argv[1:4] if len(sys.argv) > 3 else ("1", "1", "0")))
FX, EQ, RISK = 3.3, 20000.0, 0.025
def tier(m): return 0.0015 if m < 5 else 0.0010 if m < 15 else 0.0006 if m < 60 else 0.0004
def efrac(m):
    m = max(1.0, min(390.0, m)); return min(1.0, 0.12 + 0.88 * (m / 390.0) ** 0.85) if m >= 5 else 0.12 * m / 5
def comm(px, risk):
    usd = EQ / FX; sh = max(1, int(min(usd * RISK / risk, usd / 3 / px)))
    return max(1.0, 0.005 * sh) / (sh * px)
def run_trade(m, o, h, l, c, i, px, stop, tgt):
    amb = l[i] <= stop
    if amb and AMB: return stop, m[i] + 5, "stop", True
    for j in range(i + 1, len(m)):
        if l[j] <= stop: return min(stop, o[j]), m[j] + 5, "stop", False
        if h[j] >= tgt: return (o[j] if o[j] > tgt else tgt), m[j] + 5, "target", False
    return c[-1], 390, "time", False
def R(px, ex, why, m_in, m_ex, risk, cm, limit_exit, cmul=1.0):
    cin = tier(m_in) + cm * cmul
    if limit_exit and why == "target": cout = cm * cmul
    elif limit_exit and why == "time": cout = 0.0003 + cm * cmul
    else: cout = tier(min(m_ex, 389)) + cm * cmul
    return (ex - px - px * cin - ex * cout) / risk
sc = pd.read_parquet("/tmp/dl/sc/min5_small_2016_2026.parquet").sort_values(["symbol", "date", "m"])
dly = pd.read_parquet("/tmp/dl/sc/daily_ohlc.parquet", columns=["symbol", "date", "close", "volume"]).sort_values(["symbol", "date"])
dly = dly.drop_duplicates(["symbol", "date"])
dly["pc"] = dly.groupby("symbol")["close"].shift(1)
dly["adv"] = dly.groupby("symbol")["volume"].transform(lambda v: v.shift(1).rolling(20, min_periods=20).mean())
dly["dv"] = (dly.close * dly.volume)
dly["advd"] = dly.groupby("symbol")["dv"].transform(lambda v: v.shift(1).rolling(20, min_periods=20).mean())
P = dly.set_index(["symbol", dly.date.dt.strftime("%Y-%m-%d")])[["pc", "adv", "advd"]].to_dict("index")
ev, days_ok, days_bad = [], 0, 0
rng = random.Random(7)
for (s, d), x in sc.groupby(["symbol", "date"], sort=False):
    day = str(d)[:10]; p = P.get((s, day))
    m = x.m.to_numpy(); o, h, l, c, v = (x[k].to_numpy(np.float64) for k in ("open", "high", "low", "close", "volume"))
    if (FULL and (len(m) < 74 or m[0] != 0)) or len(m) < 20 or p is None or not (p["pc"] > 0 and p["adv"] > 0 and p["advd"] < 100e6):
        days_bad += 1; continue
    days_ok += 1
    hod = h[0]; cumv = v[0]; pv = (h[0] + l[0] + c[0]) / 3 * v[0]; rg = [h[0] - l[0]]; armed = True
    for i in range(1, len(m)):
        vwap = pv / cumv if cumv > 0 else None; atr = np.mean(rg[-12:]) if len(rg) >= 3 else None
        lev = hod * 1.001
        if armed and h[i] >= lev and 15 <= m[i] <= 375:
            px = max(lev, o[i]); rv = cumv / (p["adv"] * efrac(m[i]))
            if 100 * (px / p["pc"] - 1) >= 2 and (vwap is None or px > vwap) and rv >= 1.5 and px >= 2:
                a = atr if atr else px * 0.004
                stop = max(min(hod - 1.5 * a, px * 0.995), px * 0.94); risk = px - stop; tgt = px + 2 * risk
                ex, exm, why, amb = run_trade(m, o, h, l, c, i, px, stop, tgt)
                cm = comm(px, risk)
                # random control: random later candle of the same day, same stop %, entry at its open
                k = rng.randrange(i + 1, len(m) - 1) if i + 1 < len(m) - 1 else None
                ctl = None
                if k is not None:
                    rpx = o[k]; rs = rpx * (stop / px); rr = rpx - rs
                    rex, rexm, rwhy, _ = run_trade(m, o, h, l, c, k, rpx, rs, rpx + 2 * rr)
                    ctl = (rpx, rex, rwhy, int(m[k]), int(rexm), rr, comm(rpx, rr))
                ev.append(dict(sym=s, date=day, m=int(m[i]), exm=int(exm), px=px, ex=ex, why=why, amb=amb, risk=risk, cm=cm,
                               gross=(ex - px) / risk, ctl=ctl))
                armed = False
        hod = max(hod, h[i]); cumv += v[i]; pv += (h[i] + l[i] + c[i]) / 3 * v[i]; rg.append(h[i] - l[i])
        if not armed and h[i] < hod: armed = True
byd = defaultdict(list)
for e in ev: byd[e["date"]].append(e)
taken = []
for d, es in byd.items():
    es.sort(key=lambda e: (e["m"], e["sym"])); n = 0; busy = {}
    for e in es:
        closed = [x for x in es if (x["exm"] - (5 if OLDON else 0)) <= e["m"]]
        on = any(x["gross"] > 0 for x in closed) if closed else None
        if e["m"] <= 120 and on is True and n < 2 and busy.get(e["sym"], -1) <= e["m"]:
            taken.append(e); n += 1; busy[e["sym"]] = e["exm"]
json.dump([dict(sym=e["sym"], date=e["date"], entry_minute=e["m"], px=round(e["px"], 4)) for e in taken if e["amb"] or (AMB == 0 and False)], open(f"out/radar_ambiguous_{AMB}{FULL}{OLDON}.json", "w"), indent=0)
json.dump([dict(sym=e["sym"], date=e["date"], m=e["m"], px=e["px"], stop=e["px"]-e["risk"]) for e in taken], open(f"out/radar_taken_{AMB}{FULL}{OLDON}.json", "w"))
def st(xs, limit, cmul=1.0, stopslip=0.0, ctl=False):
    out = []
    for e in xs:
        if ctl:
            if not e["ctl"]: continue
            rpx, rex, rwhy, mi, mo, rr, cm = e["ctl"]; out.append((e["date"], R(rpx, rex, rwhy, mi, mo, rr, cm, limit, cmul)))
        else:
            out.append((e["date"], R(e["px"], e["ex"], e["why"], e["m"], e["exm"], e["risk"], e["cm"], limit, cmul) - (stopslip if e["why"] == "stop" else 0)))
    return out
def summ(rs):
    if not rs: return dict(n=0)
    rs = sorted(rs); r = np.array([x[1] for x in rs]); h = len(r) // 2
    mon = defaultdict(float)
    for d, x in rs: mon[d[:7]] += x * RISK * 100
    mv = np.array(list(mon.values()))
    return dict(n=len(r), net=round(float(r.mean()), 3), h1=round(float(r[:h].mean()), 3), h2=round(float(r[h:].mean()), 3),
                month_mean=round(float(mv.mean()), 2), worst=round(float(mv.min()), 2), months=len(mv))
res = dict(days_ok=days_ok, days_bad=days_bad, events=len(ev), taken=len(taken),
           ambiguous_entry_bars=sum(e["amb"] for e in taken))
for lab, lo, hi in (("train", "2016", "2022"), ("test", "2022", "2027")):
    xs = [e for e in taken if lo <= e["date"] < hi]
    for limit in (False, True):
        k = f"{lab}_{'limit' if limit else 'market'}"
        base = summ(st(xs, limit)); stress = summ(st(xs, limit, 2.0, 0.15)); rnd = st(xs, limit, ctl=True)
        rv = np.array([x[1] for x in rnd]); wins = 0
        b = np.array([x[1] for x in st(xs, limit)])
        for t in range(20):
            sm = np.random.default_rng(t).choice(rv, size=len(rv), replace=True) if len(rv) else np.zeros(1)
            wins += b.mean() > sm.mean()
        res[k] = dict(base=base, stress=stress, random=round(float(rv.mean()), 3) if len(rv) else None, beats=f"{wins}/20")
        print(k, res[k])
print({k: res[k] for k in ("days_ok", "days_bad", "events", "taken", "ambiguous_entry_bars")})
t = res["test_limit"]
res["gates_limit"] = dict(n=t["base"]["n"] >= 100, net=t["base"].get("net", -1) > 0, stress=t["stress"].get("net", -1) > 0, beats=int(t["beats"].split("/")[0]) >= 19)
print("GATES limit exits", res["gates_limit"])
json.dump(res, open(f"out/radar_fixed_{AMB}{FULL}{OLDON}.json", "w"), indent=1, default=float)
