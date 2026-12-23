"""Third method, pre-registered 23.12 07:50 UTC before looking at 2022-2026:
Candidate: the live breakout-A rule restricted to small names (20-day avg dollar volume before the day < $20M,
price >= $2). Variants chosen ONLY on train 2016-2021: price floor ($2 / $5), target (2R / 3R / close), day_on
(on / off). The best train variant (mean net R, min 60 trades) is then evaluated once on test 2022-2026, against
(a) the frozen live rule and (b) random entries on the same symbol-days after the break time. Gates on test:
>= 100 trades, mean net R > 0 with stop fills 0.3R worse and costs x3, both test halves > 0, beats random 20/20."""
import json, random
from collections import defaultdict
import numpy as np, pandas as pd
import radar_honest as rh

sc, picks, dly, ny5, nyd = rh.load()
dly = dly.sort_values(["symbol", "date"]); dly["dv"] = dly["close"] * dly["volume"]
dly["adv_dv"] = dly.groupby("symbol")["dv"].transform(lambda v: v.shift(1).rolling(20, min_periods=10).mean())
pr = rh.prior(dly).set_index(["symbol", "date"])
advdv = dly.set_index(["symbol", "date"])["adv_dv"].to_dict()
grp = picks.set_index(["symbol", "date"])["group"].to_dict()

def events(target_mode):
    ev = []
    for (s, d), x in sc.sort_values(["symbol", "date", "m"]).groupby(["symbol", "date"], sort=False):
        a = advdv.get((s, d))
        if len(x) < 20 or a is None or not (a < 20e6) or (s, d) not in pr.index:
            continue
        p = pr.loc[(s, d)]
        if not (p["prev_close"] > 0) or not (p["adv"] > 0):
            continue
        arr = tuple(x[k].to_numpy() for k in ("m", "open", "high", "low", "close", "volume"))
        for e in day_events(arr, float(p["prev_close"]), float(p["adv"]), target_mode):
            e.update(sym=s, date=str(d)[:10], group=grp.get((s, d)), bars=arr)
            ev.append(e)
    return ev

def day_events(b, pc, adv, target_mode):
    m, o, h, l, c, v = b
    out = []; hod = h[0]; cumv = v[0]; pv = (h[0] + l[0] + c[0]) / 3 * v[0]; rng = [h[0] - l[0]]; armed = True
    for i in range(1, len(m)):
        vwap = pv / cumv if cumv > 0 else None
        atr = np.mean(rng[-12:]) if len(rng) >= 3 else None
        level = hod * 1.001; mins = m[i]
        if armed and h[i] >= level and 15 <= mins <= 375:
            px = max(level, o[i]); chg = 100 * (px / pc - 1); rvol = cumv / (adv * rh.efrac(mins))
            if chg >= 2.0 and (vwap is None or px > vwap) and rvol >= 1.5:
                a = atr if atr else px * 0.004
                stop = max(min(hod - 1.5 * a, px * 0.995), px * 0.94); risk = px - stop
                tgt = px + (3 if target_mode == "3R" else 2) * risk if target_mode != "close" else None
                ex, exm, why = c[-1], m[-1] + 5, "time"
                for j in range(i + 1, len(m)):
                    if l[j] <= stop: ex, exm, why = min(stop, o[j]), m[j], "stop"; break
                    if tgt and h[j] >= tgt: ex, exm, why = max(tgt, o[j]), m[j], "target"; break
                cin = px * (rh.tier(mins) + 0.0001)
                # exit costs: a 2R target rests as a limit order (no spread, commission only); a time exit goes to the
                # closing auction (0.02%); a stop is a market order (spread tier of its minute)
                cout = ex * (0.0001 if why == "target" else 0.0003 if why == "time" else rh.tier(exm) + 0.0001)
                cost = cin + cout
                out.append(dict(i=i, m=int(mins), exm=int(exm), px=px, stop=stop, R_gross=(ex - px) / risk,
                                R_net=(ex - px - cost) / risk, cost_R=cost / risk, why=why,
                                cost_in_R=cin / risk, cost_stop_R=(cout / risk if why == "stop" else 0.0)))
                armed = False
        hod = max(hod, h[i]); cumv += v[i]; pv += (h[i] + l[i] + c[i]) / 3 * v[i]; rng.append(h[i] - l[i])
        if not armed and h[i] < hod: armed = True
    return out

def take(ev, floor, dayon):
    byday = defaultdict(list)
    for e in ev: byday[e["date"]].append(e)
    out = []
    for d, es in byday.items():
        es.sort(key=lambda e: e["m"]); n = 0
        for e in es:
            if e["m"] > 120 or e["px"] < floor: continue
            closed = [x for x in es if x["exm"] <= e["m"]]
            on = any(x["R_gross"] > 0 for x in closed) if closed else None
            if dayon and on is not True: continue
            if n < 2: out.append(e); n += 1
    return out

def S(xs):
    if not xs: return dict(n=0)
    r = np.array([x["R_net"] for x in xs]); st = np.array([x["R_net"] - 2 * (x["cost_in_R"] + x["cost_stop_R"]) - (0.3 if x["why"] == "stop" else 0) for x in xs])
    xs2 = sorted(xs, key=lambda x: x["date"]); h = len(xs2) // 2
    return dict(n=len(xs), net=round(float(r.mean()), 3), stress=round(float(st.mean()), 3),
                win=round(float((r > 0).mean() * 100), 1),
                h1=round(float(np.mean([x["R_net"] for x in xs2[:h]])), 3) if h else None,
                h2=round(float(np.mean([x["R_net"] for x in xs2[h:]])), 3) if h else None)

def rand_ctrl(xs, k=20):
    means = []
    for seed in range(k):
        rnd = random.Random(seed); rs = []
        for e in xs:
            m, o, h, l, c, v = e["bars"]
            idx = [i for i in range(1, len(m)) if e["m"] < m[i] <= max(e["m"] + 5, 120)]
            if not idx: continue
            i = rnd.choice(idx); px = o[i]; hod = h[:i].max()
            atr = np.mean(h[max(0, i - 12):i] - l[max(0, i - 12):i])
            stop = max(min(hod - 1.5 * atr, px * 0.995), px * 0.94); risk = px - stop; tgt = px + 2 * risk
            ex, exm = c[-1], m[-1] + 5
            for j in range(i + 1, len(m)):
                if l[j] <= stop: ex, exm = min(stop, o[j]), m[j]; break
                if h[j] >= tgt: ex, exm = max(tgt, o[j]), m[j]; break
            rs.append((ex - px - px * (rh.tier(m[i]) + 1e-4) - ex * (rh.tier(exm) + 1e-4)) / risk)
        means.append(np.mean(rs))
    return np.array(means)

res = {}
EV = {t: events(t) for t in ("2R",)}
grid = []
for t, ev in EV.items():
    for floor in (2.0, 5.0):
        for dayon in (True, False):
            tr = [e for e in take(ev, floor, dayon) if e["date"] < "2022-01-01"]
            s = S(tr); grid.append(((t, floor, dayon), s)); print("TRAIN", t, floor, dayon, s)
ok = [(k, s) for k, s in grid if s.get("n", 0) >= 60]
best = max(ok, key=lambda ks: ks[1]["net"])[0]
print("BEST ON TRAIN", best)
for name, key in (("best", best), ("live_rule", ("2R", 2.0, True))):
    t, floor, dayon = key
    te = [e for e in take(EV[t], floor, dayon) if e["date"] >= "2022-01-01"]
    s = S(te); rc = rand_ctrl(te)
    s.update(rand_mean=round(float(rc.mean()), 3), beats=int((s["net"] > rc).sum()))
    gates = dict(n=s["n"] >= 100, stress=s["stress"] > 0, halves=(s["h1"] or 0) > 0 and (s["h2"] or 0) > 0, random=s["beats"] == 20)
    s["gates"] = gates; s["pass"] = all(gates.values()); res[name] = dict(key=list(key), test=s); print("TEST", name, key, s)
    mon = defaultdict(float)
    for e in te: mon[e["date"][:7]] += e["R_net"] * 2.5
    mv = np.array(list(mon.values()))
    res[name]["months_with_trades"] = dict(n=len(mv), mean=round(float(mv.mean()), 2), worst=round(float(mv.min()), 2),
                                           trades_per_month=round(len(te) / max(1, len(mv)), 1))
    print("MONTHS", name, res[name]["months_with_trades"])
json.dump(dict(grid=[[list(k), s] for k, s in grid], **res), open("out/third_method_exitcost.json", "w"), indent=1, default=float)
