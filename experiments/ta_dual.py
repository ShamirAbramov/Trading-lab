"""Tel Aviv gap method, re-run without a fixed list (owner 23.12) and with Dot's QA (23.12 07:55Z) applied.
Universe: every Tel Aviv share in the robot's roster (lab/tase_universe.json, from the TA-35/90/125 memberships) whose
same ticker trades in New York, kept only if TA close / (US close x USD/ILS) stays within 10% of its own 250-day median
on 95% of shared days (a real dual listing, not a ticker clash). Each day the eligible pairs are those with prior
20-day median turnover >= ILS 5M (as live): no list is fixed in advance.
Rule as live: implied = last NY close x 250-day median ratio (prior days only) x USD/ILS; trade when 0.75% <= |gap| < 4%
toward the implied price; stop 3 x 20-day mean daily move (2-8%), stop counts if touched even when the target was
also touched; else exit at the close. Fill: the TA open is the auction price, not necessarily executable, so entry is
also tested at the open moved 0.10% and 0.25% against us (Dot item 4). Cost 0.2% round trip; stress 0.4%.
Train 2016-2022 (reported only, rule already fixed), test 2023-2026. Control: random side with the SAME target
distance, stop and close exit (matched rules), 20 draws. Months: all calendar months of the test, empty months = 0.
Data: Yahoo daily via the free chart API on the runner. Limits: today's roster only (shares delisted before 2026 are
missing: survivorship), Yahoo prints, daily bars."""
import json, os, sys, time, random, bisect, statistics as stt, urllib.request
from collections import defaultdict
from datetime import datetime, timezone, date
try:
    import numpy as np
except ImportError:
    import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy"], check=True)
    import numpy as np
MODE = sys.argv[1] if len(sys.argv) > 1 else ""
H = {"User-Agent": "Mozilla/5.0 trading-lab research"}
def daily(sym):
    u = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=1420070400&period2={int(time.time())}"
         "&interval=1d&events=split")
    for k in range(3):
        try:
            js = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=30).read())
            r = js["chart"]["result"][0]; q = r["indicators"]["quote"][0]; out = {}
            for i, ts in enumerate(r.get("timestamp") or []):
                o, h, l, c, v = (q[x][i] for x in ("open", "high", "low", "close", "volume"))
                if None in (o, h, l, c) or min(o, h, l, c) <= 0: continue
                out[datetime.fromtimestamp(ts, timezone.utc).date()] = (o, h, l, c, v or 0)
            return out
        except Exception as e:
            if "404" in str(e): return {}
            time.sleep(1 + k)
    return {}
roster = json.load(open("lab/tase_universe.json"))["symbols"]
fx = {d: x[3] for d, x in daily("ILS=X").items()}
T, U = {}, {}
for ta in roster:
    t = daily(ta); time.sleep(0.25)
    if len(t) < 400: continue
    u = daily(ta[:-3]); time.sleep(0.25)
    if len(u) < 400: continue
    T[ta], U[ta] = t, u
print("candidates with both listings", len(T), flush=True)
pairs = {}
for ta in T:
    days = sorted(d for d in T[ta] if d in U[ta] and d in fx)
    if len(days) < 300: continue
    r = np.array([T[ta][d][3] / (U[ta][d][3] * fx[d]) for d in days])
    for unit in (1.0, 100.0):
        rr = r / unit
        med = np.array([np.median(rr[max(0, i - 250):i + 1]) for i in range(len(rr))])
        ok = np.abs(rr / med - 1) < 0.10
        if ok[250:].mean() >= 0.95 and 0.5 < np.median(rr) < 2.0:
            pairs[ta] = unit; break
print("dual listings found", len(pairs), sorted(pairs), flush=True)
trades = []
for ta, unit in pairs.items():
    t, u = T[ta], U[ta]; tdays = sorted(t); udays = sorted(u)
    rd = [d for d in tdays if d in u and d in fx]; rv = [t[d][3] / unit / (u[d][3] * fx[d]) for d in rd]
    for i, day in enumerate(tdays):
        if i < 260 or day.year < 2016: continue
        j = bisect.bisect_left(rd, day)
        if j < 60: continue
        k = stt.median(rv[max(0, j - 250):j])
        ui = bisect.bisect_left(udays, day) - 1
        if ui < 0: continue
        ud = udays[ui]
        if (day - ud).days > 4 or ud not in fx: continue
        implied = u[ud][3] * k * fx[ud] * unit
        o, h, l, c, _ = t[day]
        past = [t[x] for x in tdays[i - 20:i]]
        if np.median([p[3] * p[4] / unit for p in past]) < 5e6: continue
        cl = [p[3] for p in past]; mv = np.mean([abs(cl[x] / cl[x - 1] - 1) for x in range(1, len(cl))]) * 100
        stop = min(max(3 * mv, 2.0), 8.0)
        # MODE=auction (owner idea 23.12): decide BEFORE the open from yesterday's TA close (known), enter with an order
        # in the opening auction, so the fill is the official open; no look at the open price itself
        ref = t[tdays[i - 1]][3] if MODE == "auction" else o
        gap = 100 * (implied / ref - 1)
        if not (0.75 <= abs(gap) < 4.0): continue
        trades.append(dict(day=day.isoformat(), sym=ta, long=gap > 0, implied=implied, o=o, h=h, l=l, c=c, stop=stop, gap=gap))
def run(tr, slip, cost, side=None):
    o, h, l, c = tr["o"], tr["h"], tr["l"], tr["c"]; lg = tr["long"] if side is None else side
    if MODE == "auction" and side is None and ((lg and o >= tr["implied"]) or (not lg and o <= tr["implied"])):
        return -cost          # the auction opened past the target: the resting target fills at once, about flat
    e = o * (1 + slip) if lg else o * (1 - slip)
    if side is None:
        tgt = tr["implied"]
    else:
        tgt = e * (1 + abs(tr["gap"]) / 100) if lg else e * (1 - abs(tr["gap"]) / 100)
    if (lg and tgt <= e) or (not lg and tgt >= e):
        return None                                        # the slipped fill is already past the target: no trade
    sp = e * (1 - tr["stop"] / 100) if lg else e * (1 + tr["stop"] / 100)
    if (lg and l <= sp) or (not lg and h >= sp): r = -tr["stop"]
    elif (lg and h >= tgt) or (not lg and l <= tgt): r = 100 * abs(tgt / e - 1)
    else: r = 100 * (c / e - 1) * (1 if lg else -1)
    return r - cost
def summ(rows):
    rs = [(t["day"], x) for t, x in rows if x is not None]
    if not rs: return dict(n=0)
    r = np.array([x for _, x in rs]); h2 = len(r) // 2
    byd = defaultdict(list)
    for d, x in rs: byd[d].append(x)
    mon = defaultdict(float)
    for d, xs in byd.items(): mon[d[:7]] += min(0.5, 1 / len(xs)) * sum(xs)
    return dict(n=len(r), per_trade=round(float(r.mean()), 3), h1=round(float(r[:h2].mean()), 3), h2=round(float(r[h2:].mean()), 3),
                win=round(float((r > 0).mean() * 100), 1), mon=dict(mon))
def months(mon, lo, hi):
    ms = [f"{y}-{m:02d}" for y in range(int(lo), int(hi) + 1) for m in range(1, 13) if f"{y}-{m:02d}" <= "2026-11"]
    v = np.array([mon.get(m, 0.0) for m in ms])
    return dict(n=len(v), mean=round(float(v.mean()), 2), median=round(float(np.median(v)), 2), worst=round(float(v.min()), 2), pos=round(float((v > 0).mean() * 100), 1))
res = dict(pairs=sorted(pairs), n_pairs=len(pairs), trades=len(trades))
for lab, lo, hi in (("train", "2016", "2022"), ("test", "2023", "2026")):
    xs = sorted([t for t in trades if lo <= t["day"][:4] <= hi], key=lambda t: t["day"])
    for slip in (0.0, 0.001, 0.0025):
        for cost in (0.2, 0.4):
            s = summ([(t, run(t, slip, cost)) for t in xs])
            mo = months(s.pop("mon", {}), lo, hi) if s.get("n") else {}
            means = []
            for seed in range(20):
                rnd = random.Random(seed)
                rr = summ([(t, run(t, slip, cost, side=rnd.random() < 0.5)) for t in xs])
                means.append(rr.get("per_trade", 0))
            s.update(months=mo, random=round(float(np.mean(means)), 3), beats=f"{sum(s.get('per_trade', -9) > m for m in means)}/20")
            res[f"{lab}_slip{slip}_cost{cost}"] = s
            print("MP_JSON", MODE, json.dumps({f"{lab}_slip{slip}_cost{cost}": s}), flush=True)
print("MP_JSON", json.dumps(dict(pairs=res["pairs"], n_pairs=res["n_pairs"], trades=res["trades"])))
