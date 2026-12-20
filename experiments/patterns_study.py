"""Chart patterns on every stock (owner 20.12: "אני רוצה ככה עם כל המניות, שימוש מקסימלי בתבניות", after a video of a
harmonic "Bat" on gold).

PRE-REGISTERED 2026-12-20 ~06:05 UTC, before any real run. Data: the survivorship-free New York daily dataset
(split-adjusted closes), 2016 .. 2026-12. Liquid at the signal day: price >= $5 and 20-day median dollar volume >= $20M.
Daily moves beyond +-75% are treated as bad prints (masked).
Turning points (zigzag), point in time: a high is confirmed only on the day the close has fallen th below it, a low on
the day it has risen th above it; th = max(5%, min(25%, 4 x the stock's 20-day daily volatility)) on that day.
A pattern is known only once its last turning point is confirmed; entry is at the NEXT day's close.
Harmonic, long (X low, A high, B low, C high, D = the current fall), ratio windows:
  BAT       AB/XA 0.382-0.50, BC/AB 0.382-0.886, D = A - 0.886 XA, stop X - 2% XA, target A.
  GARTLEY   AB/XA 0.55-0.68, BC/AB 0.382-0.886, D = A - 0.786 XA, stop X - 2% XA, target A.
  BUTTERFLY AB/XA 0.74-0.83, BC/AB 0.382-0.886, D = A - 1.27 XA, stop A - 1.414 XA, target D + 0.618 (A - D).
  CRAB      AB/XA 0.382-0.618, BC/AB 0.382-0.886, D = A - 1.618 XA, stop A - 1.75 XA, target D + 0.618 (A - D).
  CYPHER    AB/XA 0.382-0.618, C beyond A with (C-X)/XA 1.272-1.414, D = C - 0.786 (C-X), stop X - 2% (C-X),
            target D + 0.618 (C - D).
  Signal: the first close of the C->D fall at or below D x 1.01 and above the stop. Hold <= 40 days.
  (Shark is left out: it needs a sixth point that this zigzag does not keep.)
Classic, long, signal = first close beyond the level within 40 days after the last turning point, hold <= 60 days:
  DOUBLE_BOTTOM  lows L1, L2 within 3%, >= 10 days apart, the high between >= 8% above; level = that high; stop
                 below the lower low; target level + (level - low).
  INV_HS         lows L1 > L2 < L3 (head 3% under both shoulders), shoulders within 8%; level = higher of the two
                 highs; stop below L3; target level + (level - head).
  ASC_TRIANGLE   highs H1, H2 within 2%, lows L1 < L2 (by 2%); level = higher high; stop below L2; target + (level - L1).
  SYM_TRIANGLE   H1 > H2 and L1 < L2; level = the line through H1, H2 extended to the day; stop L2; target + (H1 - L1).
  FALLING_WEDGE  H1 > H2, L1 > L2, range shrinking; level = line through H1, H2; stop L2; target H1.
  BULL_FLAG      +15% or more in <= 10 days to a high P 3-15 days ago, pullback 3-50% of the pole on lower volume;
                 level = P; stop the flag low; target P + pole.
  CUP_HANDLE     close at a new 200-day high; rim 35-200 days ago, cup 12-35% deep with its low in the middle half,
                 right rim >= 95% of the left, handle 2-12% deep in the last 4-25 days; stop handle low; target + depth.
Classic, short (reported, not in the long portfolio): HEAD_SHOULDERS, DOUBLE_TOP (mirrors; signal = close under the
level; short profit = minus the move).
Exits on closes: stop, target, or the time limit. Cost 0.10% per side.
AMENDED 2026-12-20 ~06:20 UTC, before any real run, after a dry run on SYNTHETIC random data showed FALLING_WEDGE
"passing" in 2016-2018 by luck of volatility timing: the twins are drawn from days whose 20-day volatility is within
-25%/+33% of the signal day's (if at least 6 such days exist).
Random baseline (same stock): for every signal, 3 random liquid days of the SAME stock in the same calendar year,
same direction, same stop and target distances in %, same time limit.
Test per pattern: trade-level difference (signal minus the mean of its 3 random twins), averaged per week, 3-week block
bootstrap, Bonferroni x14, periods 2016-2018 (information), 2019-2022, 2023-2026. PASS: p_bonf < 0.05, positive
difference and positive own net in BOTH 2019-2022 and 2023-2026.
Portfolio: all long patterns, at most 10 positions, 10% of equity each, a day's signals ranked by reward/risk;
the random twins under the same rules as the baseline portfolio.
Writes out/patterns_study.json and out/pattern_signals.parquet; prints PT_JSON lines.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UNIVERSE_TOP", "0")
import ai_daily_edge as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COST = 0.001
OUT = {}
PERIODS = (("2016_2018", 2016, 2018), ("2019_2022", 2019, 2022), ("2023_2026", 2023, 2026))
HARM = {  # name: (AB/XA lo, hi, D ratio of XA from A, stop ratio from A or None for X-2%)
    "BAT": (0.382, 0.50, 0.886, None), "GARTLEY": (0.55, 0.68, 0.786, None),
    "BUTTERFLY": (0.74, 0.83, 1.27, 1.414), "CRAB": (0.382, 0.618, 1.618, 1.75)}
LONG = ["BAT", "GARTLEY", "BUTTERFLY", "CRAB", "CYPHER", "DOUBLE_BOTTOM", "INV_HS", "ASC_TRIANGLE", "SYM_TRIANGLE",
        "FALLING_WEDGE", "BULL_FLAG", "CUP_HANDLE"]
SHORT = ["HEAD_SHOULDERS", "DOUBLE_TOP"]


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/patterns_study.json", "w"), indent=1)
    print("PT_JSON " + json.dumps({k: v}), flush=True)


def line_at(i1, p1, i2, p2, t):
    return p2 + (p2 - p1) / (i2 - i1) * (t - i2) if i2 != i1 else p2


def scan_stock(c, v, vol, ok):
    """One stock: returns signals (t, name, dir, stop, target, hold, rr). c closes (NaN allowed), ok = liquid."""
    n = len(c)
    sig = []
    piv = []                     # (idx, price, kind 'H'/'L')
    setups = []                  # open setups waiting for their signal: dict
    d = 0
    ext = ext_i = None
    lo = hi = None
    lo_i = hi_i = None
    rmax15 = pd.Series(c).rolling(15, min_periods=10).max().shift(1).values
    rmax200 = pd.Series(c).rolling(200, min_periods=150).max().shift(1).values
    for t in range(n):
        p = c[t]
        if np.isnan(p):
            continue
        th = vol[t]
        th = 0.05 if np.isnan(th) else max(0.05, min(0.25, 4 * th))
        newp = None
        if d == 0:
            if lo is None or p < lo:
                lo, lo_i = p, t
            if hi is None or p > hi:
                hi, hi_i = p, t
            if p >= lo * (1 + th) and lo_i < t:
                newp, d, ext, ext_i = (lo_i, lo, "L"), 1, p, t
            elif p <= hi * (1 - th) and hi_i < t:
                newp, d, ext, ext_i = (hi_i, hi, "H"), -1, p, t
        elif d == 1:
            if p > ext:
                ext, ext_i = p, t
            elif p <= ext * (1 - th):
                newp, d, ext, ext_i = (ext_i, ext, "H"), -1, p, t
        else:
            if p < ext:
                ext, ext_i = p, t
            elif p >= ext * (1 + th):
                newp, d, ext, ext_i = (ext_i, ext, "L"), 1, p, t
        if newp is not None:
            piv.append(newp)
            setups = [s for s in setups if s["keep"] and t - s["born"] <= 40]
            for s in setups:
                s["keep"] = False            # a new turning point ends the old leg
            setups = []
            setups += build_setups(piv, t)
        # check open setups
        for s in setups:
            if s["done"]:
                continue
            if t - s["born"] > 40:
                s["done"] = True
                continue
            lvl = s["level"](t) if callable(s["level"]) else s["level"]
            if s["dir"] == 1:
                if p <= s["stop"]:
                    s["done"] = True
                    continue
                hit = (p <= lvl) if s["kind"] == "touch" else (p > lvl)
            else:
                if p >= s["stop"]:
                    s["done"] = True
                    continue
                hit = p < lvl
            if hit:
                s["done"] = True
                if ok[t]:
                    sig.append((t, s["name"], s["dir"], s["stop"], s["target"](p) if callable(s["target"]) else s["target"],
                                s["hold"]))
        # bull flag
        if ok[t] and not np.isnan(rmax15[t]) and p > rmax15[t] and t >= 30:
            w = c[t - 15:t]
            if not np.all(np.isnan(w)):
                pi = t - 15 + int(np.nanargmax(w))
                P = c[pi]
                if 3 <= t - pi <= 15 and pi >= 11:
                    base = np.nanmin(c[pi - 10:pi])
                    pole = P - base
                    fl = c[pi + 1:t]
                    if base > 0 and P / base - 1 >= 0.15 and len(fl) and not np.all(np.isnan(fl)):
                        flow = np.nanmin(fl)
                        vf, vp = np.nanmean(v[pi + 1:t]), np.nanmean(v[pi - 10:pi + 1])
                        if flow <= P * 0.97 and flow >= P - 0.5 * pole and vf < vp:
                            sig.append((t, "BULL_FLAG", 1, flow * 0.99, P + pole, 60))
        # cup and handle
        if ok[t] and not np.isnan(rmax200[t]) and p > rmax200[t] and t >= 200:
            seg = c[t - 200:t - 34]
            if not np.all(np.isnan(seg)):
                li = t - 200 + int(np.nanargmax(seg))
                L = c[li]
                cup = c[li:t]
                mi = li + int(np.nanargmin(cup))
                m = c[mi]
                depth = (L - m) / L
                span = t - li
                if 0.12 <= depth <= 0.35 and li + 0.25 * span <= mi <= li + 0.75 * span:
                    rs = c[t - 25:t - 3]
                    if not np.all(np.isnan(rs)):
                        ri = t - 25 + int(np.nanargmax(rs))
                        R = c[ri]
                        hd = c[ri + 1:t]
                        if R >= 0.95 * L and len(hd) and not np.all(np.isnan(hd)):
                            hl = np.nanmin(hd)
                            if R * 0.88 <= hl <= R * 0.98:
                                sig.append((t, "CUP_HANDLE", 1, hl * 0.99, p + (L - m), 60))
    return sig


def build_setups(piv, t):
    out = []
    if len(piv) < 4:
        return out
    k = piv[-1][2]

    def mk(name, dr, kind, level, stop, target, hold, born=t):
        out.append(dict(name=name, dir=dr, kind=kind, level=level, stop=stop, target=target, hold=hold, born=born,
                        done=False, keep=True))

    if k == "H":                                  # last point is a high C: harmonic (needs X L, A H, B L, C H)
        (xi, X, xk), (ai, A, ak), (bi, B, bk), (ci, Cc, ck) = piv[-4:]
        if xk == "L" and ak == "H" and bk == "L":
            XA = A - X
            if XA > 0:
                ab = (A - B) / XA
                bc = (Cc - B) / (A - B) if A > B else -1
                for name, (lo, hi, dr, sr) in HARM.items():
                    if lo <= ab <= hi and 0.382 <= bc <= 0.886:
                        D = A - dr * XA
                        stop = X - 0.02 * XA if sr is None else A - sr * XA
                        tgt = A if sr is None else D + 0.618 * (A - D)
                        if D > 0 and stop > 0 and stop < D:
                            mk(name, 1, "touch", D * 1.01, stop, tgt, 40)
                xc = (Cc - X) / XA
                if 0.382 <= ab <= 0.618 and 1.272 <= xc <= 1.414:
                    D = Cc - 0.786 * (Cc - X)
                    mk("CYPHER", 1, "touch", D * 1.01, X - 0.02 * (Cc - X), D + 0.618 * (Cc - D), 40)
        # short classic, last point a high
        if len(piv) >= 3:
            (h1i, H1, h1k), (mi_, Mv, mk_), (h2i, H2, h2k) = piv[-3:]
            if h1k == "H" and h2k == "H" and abs(H2 / H1 - 1) <= 0.03 and h2i - h1i >= 10 and Mv <= min(H1, H2) / 1.08:
                mk("DOUBLE_TOP", -1, "break", Mv, max(H1, H2) * 1.01, Mv - (max(H1, H2) - Mv), 60)
        if len(piv) >= 5:
            (a, P1, k1), (b, T1, k2), (cc, P2, k3), (dd, T2, k4), (e, P3, k5) = piv[-5:]
            if k1 == "H" and k3 == "H" and k5 == "H" and P2 > max(P1, P3) * 1.03 and abs(P3 / P1 - 1) <= 0.08:
                neck = min(T1, T2)
                mk("HEAD_SHOULDERS", -1, "break", neck, P3 * 1.01, neck - (P2 - neck), 60)
        return out
    # last point is a low: long classic
    (h0i, H0, k0), (l1i, L1, k1), (h1i, H1, k2), (l2i, L2, k3) = piv[-4:]
    if k1 == "L" and k3 == "L":
        if abs(L2 / L1 - 1) <= 0.03 and l2i - l1i >= 10 and H1 >= min(L1, L2) * 1.08:
            lo_ = min(L1, L2)
            mk("DOUBLE_BOTTOM", 1, "break", H1, lo_ * 0.99, H1 + (H1 - lo_), 60)
        if k0 == "H" and k2 == "H":
            if abs(H1 / H0 - 1) <= 0.02 and L2 >= L1 * 1.02:
                top = max(H0, H1)
                mk("ASC_TRIANGLE", 1, "break", top * 1.005, L2 * 0.99, top + (top - L1), 60)
            if H1 < H0 and L2 > L1:
                mk("SYM_TRIANGLE", 1, "break", (lambda tt, a=(h0i, H0, h1i, H1): line_at(a[0], a[1], a[2], a[3], tt)),
                   L2 * 0.99, (lambda px, h=(H0 - L1): px + h), 60)
            if H1 < H0 and L2 < L1 and (H1 - L2) < (H0 - L1):
                mk("FALLING_WEDGE", 1, "break", (lambda tt, a=(h0i, H0, h1i, H1): line_at(a[0], a[1], a[2], a[3], tt)),
                   L2 * 0.99, H0, 60)
    if len(piv) >= 5:
        (a, S1, k1), (b, N1, k2), (cc, Hd, k3), (dd, N2, k4), (e, S2, k5) = piv[-5:]
        if k1 == "L" and k3 == "L" and k5 == "L" and Hd < min(S1, S2) / 1.03 and abs(S2 / S1 - 1) <= 0.08:
            neck = max(N1, N2)
            mk("INV_HS", 1, "break", neck, S2 * 0.99, neck + (neck - Hd), 60)
    return out


def sim(cs, e_i, dr, stop_pct, tgt_pct, hold):
    """Closes cs from the entry index on; returns (net, days, hit) or None."""
    e = cs[0]
    if np.isnan(e) or e <= 0:
        return None
    last = min(len(cs) - 1, hold)
    for k in range(1, last + 1):
        x = cs[k]
        if np.isnan(x):
            continue
        r = x / e - 1
        if dr == 1 and (r <= stop_pct or r >= tgt_pct):
            return r - 2 * COST, k, int(r >= tgt_pct)
        if dr == -1 and (r >= stop_pct or r <= tgt_pct):
            return -r - 2 * COST, k, int(r <= tgt_pct)
    seg = cs[1:last + 1]
    seg = seg[~np.isnan(seg)]
    if not len(seg):
        return None
    r = seg[-1] / e - 1
    return (r if dr == 1 else -r) - 2 * COST, last, 0


def main():
    os.makedirs("out", exist_ok=True)
    d = E.load_daily()
    C = d.pivot(index="date", columns="symbol", values="close_split").sort_index()
    R = d.pivot(index="date", columns="symbol", values="close_raw").reindex_like(C)
    V = d.pivot(index="date", columns="symbol", values="volume").reindex_like(C)
    del d
    spy = E.spy_closes(C.index, C)
    for x in (C, R, V):
        if "SPY" in x.columns:
            x.drop(columns="SPY", inplace=True)
    r0 = C.pct_change(fill_method=None)
    C = C.mask((r0 > 0.75) | (r0 < -0.75))
    dates = C.index
    n = len(dates)
    vol = C.pct_change(fill_method=None).rolling(20, min_periods=15).std()
    U = ((R >= 5) & ((R * V).rolling(20, min_periods=15).median() >= 20e6)).fillna(False)
    Cv, Vv, VOLv, Uv = C.values, V.values, vol.values, U.values
    yrs = dates.year.values
    rng = np.random.default_rng(11)
    rows, twins = [], []
    for j in range(C.shape[1]):
        if not Uv[:, j].any():
            continue
        c = Cv[:, j].astype(float)
        sigs = scan_stock(c, Vv[:, j].astype(float), VOLv[:, j], Uv[:, j])
        okdays = np.where(Uv[:, j] & ~np.isnan(c))[0]
        for t, name, dr, stop, tgt, hold in sigs:
            ei = t + 1
            if ei >= n - 2:
                continue
            e = c[ei]
            if np.isnan(e) or e <= 0:
                continue
            sp, tp = stop / e - 1, tgt / e - 1
            if (dr == 1 and not (sp < 0 < tp)) or (dr == -1 and not (tp < 0 < sp)):
                continue                                   # entry day already past the stop or the target
            o = sim(c[ei:ei + hold + 1], ei, dr, sp, tp, hold)
            if o is None or abs(o[0]) > 3:
                continue
            rr = abs(tp) / abs(sp)
            rows.append((j, t, ei, name, dr, o[0], o[1], o[2], rr, sp, tp))
            pool = okdays[(yrs[okdays] == yrs[t]) & (okdays + 2 < n)]
            v0 = VOLv[t, j]
            if not np.isnan(v0) and len(pool):
                vr_ = VOLv[pool, j] / v0
                near = pool[(vr_ >= 0.75) & (vr_ <= 1.33)]
                if len(near) >= 6:
                    pool = near                          # same stock, same year, similar volatility
            got = []
            for q in rng.choice(pool, size=min(6, len(pool)), replace=False) if len(pool) else []:
                o2 = sim(c[q + 1:q + 2 + hold], q + 1, dr, sp, tp, hold)
                if o2 is not None and abs(o2[0]) <= 3:
                    got.append((q + 1, o2[0], o2[1]))
                if len(got) == 3:
                    break
            twins.append([len(rows) - 1, got])
        if j % 500 == 0:
            print(f"stock {j}/{C.shape[1]} signals {len(rows)}", flush=True)
    S = pd.DataFrame(rows, columns=["j", "t", "ei", "name", "dir", "net", "days", "hit", "rr", "sp", "tp"])
    S["date"] = dates[S["t"].values]
    S["yr"], S["wk"] = S["date"].dt.year, S["date"].dt.to_period("W")
    tw = {k: g for k, g in twins}
    S["rnd"] = [np.mean([x[1] for x in tw.get(k, [])]) if tw.get(k) else np.nan for k in range(len(S))]
    S.assign(symbol=C.columns[S["j"].values], wk=S["wk"].astype(str)).to_parquet("out/pattern_signals.parquet", index=False)
    emit("signals", {nm: int((S["name"] == nm).sum()) for nm in LONG + SHORT})
    for nm in LONG + SHORT:
        g = S[S["name"] == nm].dropna(subset=["rnd"])
        res = {}
        for pn, lo, hi in PERIODS:
            a = g[(g["yr"] >= lo) & (g["yr"] <= hi)]
            if len(a) < 30:
                res[pn] = dict(trades=int(len(a)))
                continue
            diff = (a["net"] - a["rnd"]).groupby(a["wk"]).mean().values
            ci, p = E.boot(diff, block=3, seed=19)
            r = a["net"].values
            res[pn] = dict(trades=int(len(a)), win_rate=round(float((r > 0).mean()), 3), target_hit=round(float(a["hit"].mean()), 3),
                           avg_win=round(float(r[r > 0].mean()), 4) if (r > 0).any() else None,
                           avg_loss=round(float(r[r <= 0].mean()), 4) if (r <= 0).any() else None,
                           net_per_trade=round(float(r.mean()), 4), random_same_stock=round(float(a["rnd"].mean()), 4),
                           diff=round(float((a["net"] - a["rnd"]).mean()), 4), ci90=ci, p=p,
                           p_bonf=min(1.0, p * 14) if p is not None else None, avg_days=round(float(a["days"].mean()), 1))
        res["passes"] = all(res[pp].get("p_bonf") is not None and res[pp]["p_bonf"] < 0.05 and res[pp]["diff"] > 0
                            and res[pp]["net_per_trade"] > 0 for pp in ("2019_2022", "2023_2026"))
        emit(nm, res)

    def portfolio(cands):
        by_day = {}
        for ei, j, sc, net, dd in cands:
            by_day.setdefault(int(ei), []).append((sc, int(j), net, int(dd)))
        eq, cash, pos = [], 1.0, []
        for i in range(n):
            keep = []
            for p in pos:
                if p[3] <= i:
                    cash += p[2] * (1 + p[4])
                else:
                    keep.append(p)
            pos = keep
            val = cash + sum(p[2] * (Cv[i, p[0]] / p[1] if not np.isnan(Cv[i, p[0]]) else 1.0) for p in pos)
            eq.append(val)
            for sc, j, net, dd in sorted(by_day.get(i, []), reverse=True):
                if len(pos) >= 10 or any(p[0] == j for p in pos) or np.isnan(Cv[i, j]):
                    continue
                alloc = min(cash, 0.10 * val)
                if alloc <= 0:
                    break
                cash -= alloc
                pos.append((j, Cv[i, j], alloc, i + max(dd, 1), net))
        s = pd.Series(eq, index=dates)
        res = {}
        for pn, lo, hi in PERIODS:
            x = s[(s.index.year >= lo) & (s.index.year <= hi)]
            spx = spy[(spy.index.year >= lo) & (spy.index.year <= hi)]
            y = (x.index[-1] - x.index[0]).days / 365.25
            mon = x.groupby(x.index.to_period("M")).last().pct_change().dropna()
            res[pn] = dict(yearly=round(float((x.iloc[-1] / x.iloc[0]) ** (1 / y) - 1), 4),
                           max_drawdown=round(float((x / x.cummax() - 1).min()), 4),
                           months_positive=round(float((mon > 0).mean()), 3),
                           spy_yearly=round(float((spx.iloc[-1] / spx.iloc[0]) ** (1 / y) - 1), 4),
                           spy_max_drawdown=round(float((spx / spx.cummax() - 1).min()), 4))
        return res

    L = S[S["name"].isin(LONG)]
    emit("portfolio_all_long", portfolio(zip(L["ei"], L["j"], L["rr"], L["net"], L["days"])))
    rt = []
    for k, got in twins:
        if S.loc[k, "name"] in LONG and got:
            ei, net, dd = got[0]
            rt.append((ei, S.loc[k, "j"], rng.random(), net, dd))
    emit("portfolio_random_twins", portfolio(rt))
    print("PT_DONE")


if __name__ == "__main__":
    main()
