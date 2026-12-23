"""Crypto limit rule (tradinglab/crypto_paper.py rule 2) replayed honestly on the frozen 5-minute data
(release data-2026-12-22): buy limit 3% under the previous 5m close, fills when the bar's low goes 0.3% through;
+4% target (maker), -8% stop, out after 6h; OKX fees maker 0.08% / taker 0.10%; first 3 fills of each UTC day in
time order, one open trade per coin. Then market filters from BTC, decided causally from prior days only.
Filters chosen ONLY on train 2018-2022 (mean monthly % over months), evaluated once on test 2023-01..2026-11."""
import json
from collections import defaultdict
import numpy as np, pandas as pd
d = pd.read_parquet("/tmp/dl/cr/crypto_5m.parquet", columns=["t", "open", "high", "low", "close", "symbol"])
d = d.sort_values(["symbol", "t"])
fills = []
for sym, g in d.groupby("symbol", sort=False):
    t = g["t"].to_numpy(); o = g["open"].to_numpy(np.float64); h = g["high"].to_numpy(np.float64)
    l = g["low"].to_numpy(np.float64); c = g["close"].to_numpy(np.float64)
    dt = np.diff(t).astype("timedelta64[m]").astype(int)
    lim = c[:-1] * 0.97
    hit = np.where((l[1:] <= lim * 0.997) & (dt == 5))[0] + 1
    for i in hit:
        e = min(lim[i - 1], o[i]); stop = e * 0.92; tgt = e * 1.04
        if l[i] <= stop:
            fills.append((t[i], sym, -0.08 - 0.001 - 0.0008 - 0.001, "stop")); continue
        end = t[i] + np.timedelta64(5, "m") + np.timedelta64(360, "m")
        j = i + 1; ret = None; why = "time"; last = c[i]
        while j < len(t) and t[j] < end:
            if l[j] <= stop: ret = min(stop, o[j]) / e - 1 - 0.0008 - 0.001; why = "stop"; break
            if h[j] >= tgt: ret = 0.04 - 0.0016; why = "target"; break
            last = c[j]; j += 1
        if ret is None: ret = last / e - 1 - 0.0008 - 0.001
        fills.append((t[i], sym, ret, why, t[min(j, len(t) - 1)]))
print("fills", len(fills))
fl = sorted(fills, key=lambda x: (x[0], x[1]))
taken, perday, busy = [], defaultdict(int), {}
for f in fl:
    ts, sym = f[0], f[1]; day = str(pd.Timestamp(ts).date())
    if perday[day] >= 3: continue
    if sym in busy and busy[sym] > ts: continue
    taken.append(dict(t=pd.Timestamp(ts), day=day, sym=sym, ret=f[2], why=f[3]))
    perday[day] += 1; busy[sym] = f[4] if len(f) > 4 else ts
print("taken", len(taken))
# BTC daily features (prior day)
b = d[d.symbol == "BTCUSDT"].set_index("t")["close"].resample("1D").last().dropna()
feat = pd.DataFrame(dict(c=b))
feat["sma50"] = feat.c.rolling(50).mean(); feat["sma200"] = feat.c.rolling(200).mean()
r = np.log(feat.c).diff(); feat["vol30"] = r.rolling(30).std(); feat["volmed"] = feat.vol30.rolling(365, min_periods=180).median()
feat["r7"] = feat.c.pct_change(7); feat["r30"] = feat.c.pct_change(30)
feat = feat.shift(1)                                   # known before the day starts
F = {
    "none": lambda x: True,
    "btc>sma50": lambda x: x.c > x.sma50,
    "btc>sma200": lambda x: x.c > x.sma200,
    "btc<sma50": lambda x: x.c < x.sma50,
    "calm (vol30<median)": lambda x: x.vol30 < x.volmed,
    "wild (vol30>median)": lambda x: x.vol30 > x.volmed,
    "btc 7d up": lambda x: x.r7 > 0,
    "btc 7d down": lambda x: x.r7 < 0,
    "btc 30d up": lambda x: x.r30 > 0,
}
def monthly(xs):
    mon = defaultdict(float)
    for x in xs: mon[x["day"][:7]] += x["ret"] / 3 * 100
    return mon
def S(xs, months_all):
    mon = monthly(xs); mv = np.array([mon.get(m, 0.0) for m in months_all])
    r = np.array([x["ret"] for x in xs]) if xs else np.array([0.0])
    h = len(mv) // 2
    return dict(n=len(xs), per_trade=round(float(r.mean() * 100), 3), month_mean=round(float(mv.mean()), 2),
                median=round(float(np.median(mv)), 2), worst=round(float(mv.min()), 2),
                h1=round(float(mv[:h].mean()), 2), h2=round(float(mv[h:].mean()), 2))
for x in taken:
    day = pd.Timestamp(x["day"]).tz_localize("UTC")
    x["f"] = feat.loc[day] if day in feat.index else None
def filt(xs, name):
    out = []
    for x in xs:
        if x["f"] is None or x["f"].isna().any(): 
            if name == "none": out.append(x)
            continue
        if F[name](x["f"]): out.append(x)
    return out
months = sorted({x["day"][:7] for x in taken})
tr_m = [m for m in months if "2018-01" <= m <= "2022-12"]; te_m = [m for m in months if m >= "2023-01"]
res = {}
for name in F:
    xs = filt(taken, name)
    tr = S([x for x in xs if x["day"][:7] in tr_m], tr_m); te = S([x for x in xs if x["day"][:7] in te_m], te_m)
    res[name] = dict(train=tr, test=te); print(f"{name:22s} TRAIN {tr}  TEST {te}")
best = max((k for k in F if k != "none"), key=lambda k: res[k]["train"]["month_mean"])
print("BEST ON TRAIN", best, "-> TEST", res[best]["test"], "vs none", res["none"]["test"])
# 2026 by month, none vs best
for name in ("none", best):
    xs = filt(taken, name); mon = monthly(xs)
    print(name, "2026", {m: round(mon.get(m, 0.0), 1) for m in months if m.startswith("2026")})
    res[name]["y2026"] = {m: round(mon.get(m, 0.0), 2) for m in months if m.startswith("2026")}
res["best"] = best
for nm in ("none", "btc>sma50"):
    res["monthly_" + nm] = dict(monthly(filt(taken, nm)))
json.dump(res, open("out/crypto_regime.json", "w"), indent=1, default=float)

# Owner 23.12: Bitcoin halving cycle (2016-07-09, 2020-05-11, 2024-04-20). Phase = year since the last halving.
HALV = [pd.Timestamp(x, tz="UTC") for x in ("2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20")]
def phase(ts):
    last = max(h for h in HALV if h <= ts)
    return min(3, int((ts - last).days // 365))      # 0: first year after, 1: second, 2: third, 3: fourth+
for x in taken: x["ph"] = phase(x["t"])
months_ph = defaultdict(set)
for m in months:
    months_ph[phase(pd.Timestamp(m + "-15", tz="UTC"))].add(m)
hp = {}
for p in range(4):
    xs = [x for x in taken if x["ph"] == p]; ms = sorted(months_ph[p])
    hp[p] = S(xs, ms) if ms else {}
    cycles = sorted({str(max(h for h in HALV if h <= x["t"]).date()) for x in xs})
    print(f"phase year {p + 1} after halving: months={len(ms)} cycles={cycles} {hp[p]}")
# a filter chosen on train: which phases were positive in 2018-2022, then test 2023-26
trp = {p: S([x for x in taken if x["ph"] == p and x["day"][:7] in tr_m], sorted(m for m in months_ph[p] if m in tr_m))
       for p in range(4) if any(m in tr_m for m in months_ph[p])}
keep = [p for p, s in trp.items() if s["month_mean"] > 0]
print("TRAIN phases", {p: s["month_mean"] for p, s in trp.items()}, "keep", keep)
te = S([x for x in taken if x["ph"] in keep and x["day"][:7] in te_m], te_m)
print("TEST with halving-phase filter", te, "vs none", res["none"]["test"])
res["halving"] = dict(by_phase={str(p): v for p, v in hp.items()}, train_phases={str(p): v for p, v in trp.items()},
                      keep=keep, test=te)
json.dump(res, open("out/crypto_regime.json", "w"), indent=1, default=float)
