"""Tel Aviv: other methods than the New York gap, on the frozen TA daily data (14 dual-listed .TA stocks).
Pre-registered 23.12 08:10 UTC: pick on train 2008-2022 (mean monthly %), test once on 2023-2026, 0.2% round trip
per trade, the account split equally over the positions of a day/period (max 2 positions). Random control: the
same number of random stocks on the same days (20 draws).
  OVN     buy at the close, sell at the next open (all 14 equally; overnight premium)
  REV1    buy the 2 worst of the day (close-to-close), sell next close
  REV5    buy the 2 worst of the last 5 days, hold 5 days
  MOM20   buy the 2 best of the last 20 days, hold 5 days
  RELUS   buy the 2 that lag their US twin most over the last 5 days (TA ret - US ret in ILS), hold 5 days"""
import json, random
from collections import defaultdict
import numpy as np, pandas as pd
d = pd.read_csv("/tmp/tase/tase_daily.csv", parse_dates=["date"])
TA = sorted(s for s in d.symbol.unique() if s.endswith(".TA"))
px = {k: d[d.symbol == k].set_index("date").sort_index() for k in d.symbol.unique()}
C = pd.DataFrame({s: px[s]["close"] for s in TA}); O = pd.DataFrame({s: px[s]["open"] for s in TA})
fx = px["ILS=X"]["close"]
# Data hygiene (decided before the test): Yahoo .TA series contain unit switches (agorot <-> shekels, x100) and bad
# prints. A day whose close moved more than 30% from the day before, or whose open is more than 30% away from the
# previous close, is treated as broken for that stock: its prices are masked, so no signal or trade uses them.
bad = (C.pct_change().abs() > 0.30) | ((O / C.shift(1) - 1).abs() > 0.30)
bad = bad | bad.shift(-1, fill_value=False)
C = C.mask(bad); O = O.mask(bad)
print("masked stock-days", int(bad.values.sum()))
US = {s: s[:-3] for s in TA}
# The US twin's value known at the Tel Aviv close of day t is its New York close of the PREVIOUS US session
# (New York closes after Tel Aviv): shift by one so the signal never uses a later price.
_u = {s: (px[US[s]]["close"] * fx).dropna() for s in TA if US[s] in px}
U = pd.DataFrame({s: v.shift(1).reindex(C.index, method="ffill") for s, v in _u.items()})
COST = 0.2
def run(kind, start, end, rnd=None):
    rows = []        # (date, ret%)
    dates = C.index[(C.index >= start) & (C.index < end)]
    if kind == "OVN":
        nxt = O.shift(-1)
        r = (nxt / C - 1) * 100
        for t in dates:
            v = r.loc[t].dropna()
            if len(v): rows.append((t, float(v.mean()) - COST))
        return rows
    hold = 1 if kind == "REV1" else 5
    i = 0; idx = list(C.index)
    pos = {t: k for k, t in enumerate(idx)}
    t_list = [t for t in dates]
    k = 0
    while k < len(t_list):
        t = t_list[k]; j = pos[t]
        if j + hold >= len(idx): break
        if kind == "REV1": score = C.loc[t] / C.iloc[j - 1] - 1; pick = score.dropna().nsmallest(2).index
        elif kind == "REV5": score = C.loc[t] / C.iloc[j - 5] - 1; pick = score.dropna().nsmallest(2).index
        elif kind == "MOM20": score = C.loc[t] / C.iloc[j - 20] - 1; pick = score.dropna().nlargest(2).index
        elif kind == "RELUS":
            ta5 = C.loc[t] / C.iloc[j - 5] - 1; us5 = U.loc[t] / U.iloc[j - 5] - 1
            score = (ta5 - us5).dropna(); pick = score.nsmallest(2).index
        if rnd is not None:
            avail = C.loc[t].dropna().index.tolist(); pick = rnd.sample(avail, min(2, len(avail)))
        out = C.iloc[j + hold][list(pick)] / C.loc[t][list(pick)] - 1
        out = out.dropna(); out = out[out.abs() < 0.5]         # a >50% 5-day move here is a broken print
        if len(out): rows.append((t, float(out.mean() * 100) - COST))
        k += hold
    return rows
def M(rows):
    mon = defaultdict(float)
    for t, r in rows: mon[t.strftime("%Y-%m")] += r
    mv = np.array(list(mon.values())) if mon else np.array([0.0]); h = len(mv) // 2
    return dict(n=len(rows), per_trade=round(float(np.mean([r for _, r in rows])), 3) if rows else None,
                month_mean=round(float(mv.mean()), 2), worst=round(float(mv.min()), 2),
                h1=round(float(mv[:h].mean()), 2) if h else None, h2=round(float(mv[h:].mean()), 2) if h else None)
res = {}
for kind in ("OVN", "REV1", "REV5", "MOM20", "RELUS"):
    tr = M(run(kind, "2008-01-01", "2023-01-01")); te_rows = run(kind, "2023-01-01", "2027-01-01"); te = M(te_rows)
    res[kind] = dict(train=tr, test=te); print(f"{kind:6s} TRAIN {tr}  TEST {te}")
best = max(res, key=lambda k: res[k]["train"]["month_mean"])
if best != "OVN":
    rnds = [M(run(best, "2023-01-01", "2027-01-01", rnd=random.Random(s)))["month_mean"] for s in range(20)]
    res[best]["random_test_month_mean"] = round(float(np.mean(rnds)), 2)
    res[best]["beats_random"] = int(sum(res[best]["test"]["month_mean"] > x for x in rnds))
print("BEST ON TRAIN", best, res[best])
res["best"] = best
json.dump(res, open("out/tase_alt.json", "w"), indent=1, default=float)
