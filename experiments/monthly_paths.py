"""Paths toward 6-7% a month (owner 21.12: "אנחנו צריכים להתמקד בהשגת תשואה ממוצעת חודשית של 6-7 אחוז";
"קדימה זאת השיטה שאתה צריך למצוא"). Every result is judged by the month: average, worst month, max drawdown,
and a ₪20,000 account with ₪2,000 deposited each month (profits reinvested) after 12 and 24 months.

PRE-REGISTERED 2026-12-21 ~19:05 UTC, before any result.
T1 crypto flush catcher (Binance 5-minute bars, top 50 coins incl. dead ones): a resting LIMIT buy x% under the last
   closed bar (x = 3, 5, 8); filled when a bar's low touches it, at the limit price (a limit fill: no slippage, 0.10%
   fee per side); exit at +t% (t = 2, 4), stop -s% (s = 4, 8) under the fill, or after h hours (h = 1, 6). At most one
   open position per coin, 3 in all, each a third of the account. Twin: same coin, same bar of a random one of its
   previous 10 days, bought at that bar's close with the same exits.
T2 overnight (1-minute data: SPY, QQQ, IWM, TQQQ, UPRO, SPXL, SOXL, TNA): buy at the close (last 1-min close),
   sell at the next open (first 1-min open); 0.05% per side. One ETF at a time, whole account. Baseline: the same ETF
   held over the day instead (open to close).
T3 turn of the month (same ETFs, daily closes from the 1-min data): hold from the close of the last trading day
   but one of the month to the close of the 3rd trading day of the next month; whole account; 0.05% per side.
   Baseline: the same number of days held at random starts in the same months (seed 0).
Each family: the variant (and ETF) with the best TRAIN 2016-2022 average month is chosen and judged on 2023-2026 only.
PASS (towards the owner's goal, not just "profitable"): hold-out average month >= 6%, AND beats its baseline
(monthly bootstrap p < 0.05, Bonferroni x3), AND worst month no worse than -20%. Otherwise the closest is reported.
Usage: monthly_paths.py --crypto-run RUN --fixed-run RUN
"""
import json
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daytrade_search as D  # noqa: E402

OUT = {}
PEN = float(D.arg("--pen", "0"))                 # ROBUSTNESS 21.12 ~19:25 UTC (pre-registered after T1 showed +10.9%/month):
SAME_BAR_STOP = bool(D.arg("--same-bar-stop"))   # a fill needs the low PEN below the limit (queue / single prints), and the
SLIP_STOP = 0.001 if SAME_BAR_STOP else 0.0      # bar that filled can also stop it out (the old code skipped that bar)
ETFS = ["SPY", "QQQ", "IWM", "TQQQ", "UPRO", "SPXL", "SOXL", "TNA"]


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/monthly_paths.json", "w"), indent=1, default=str)
    print("MP_JSON " + json.dumps({k: v}, default=str), flush=True)


def months(daily_ret, start, end):
    m = (1 + daily_ret).groupby(daily_ret.index.to_period("M")).prod() - 1
    return m.reindex(pd.period_range(start, end, freq="M"), fill_value=0.0)


def deposits(m, n=10000, seed=2):
    rng = np.random.default_rng(seed)
    x = rng.choice(m.values, size=(n, 24))
    acc, out = np.full(n, 20000.0), {}
    for k in range(24):
        acc = acc * (1 + x[:, k]) + 2000.0
        if k + 1 in (12, 24):
            out[f"m{k + 1}"] = dict(median=round(float(np.median(acc)), -2), bad10=round(float(np.quantile(acc, .1)), -2),
                                    deposited=20000 + 2000 * (k + 1))
    return out


def summary(m):
    eq = (1 + m).cumprod()
    return dict(avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4),
                best_month=round(float(m.max()), 4), losing_months=int((m < 0).sum()), months=int(len(m)),
                max_dd=round(float((eq / eq.cummax() - 1).min()), 3), with_deposits=deposits(m))


def judge(name, cands, k=3):
    """cands: {variant: (strategy daily returns, baseline daily returns)}. Choose on train, judge on hold-out."""
    tr = {v: float(months(s[s.index.year <= 2022], "2016-01", "2022-12").mean()) for v, (s, b) in cands.items()}
    best = max(tr, key=tr.get)
    s, b = cands[best]
    ms, mb = months(s[s.index.year >= 2023], "2023-01", "2026-11"), months(b[b.index.year >= 2023], "2023-01", "2026-11")
    p = D.boot((ms - mb).values)
    pb = None if p is None else min(1.0, p * k)
    allm = months(s, "2016-01", "2026-11")
    by_year = {int(y): round(float(g.mean()), 4) for y, g in allm.groupby(allm.index.year) if (g != 0).any()}
    hs = s[s.index.year >= 2023]
    top5 = float(hs.nlargest(5).sum() / hs.sum()) if hs.sum() > 0 else None
    res = dict(chosen=best, train_avg_month=round(tr[best], 4), hold=summary(ms), baseline=summary(mb),
               avg_month_by_year=by_year, hold_top5_days_share=None if top5 is None else round(top5, 3),
               hold_without_top5_avg_month=round(float(months(hs.drop(hs.nlargest(5).index), "2023-01", "2026-11").mean()), 4),
               p_bonf_vs_baseline=pb,
               passed=bool(ms.mean() >= 0.06 and pb is not None and pb < 0.05 and ms.min() >= -0.20),
               all_train={v: round(x, 4) for v, x in sorted(tr.items(), key=lambda z: -z[1])[:8]})
    emit(name, res)


def t1(cr):
    m5 = pd.read_parquet(os.path.join(cr, "crypto_5m.parquet"), columns=["symbol", "t", "open", "high", "low", "close"])
    m5 = m5.sort_values(["symbol", "t"])
    fee, rng = 0.001, np.random.default_rng(0)
    cands = {}
    for x in (0.03, 0.05, 0.08):
        for tp in (0.02, 0.04):
            for sl in (0.04, 0.08):
                for hh in (1, 6):
                    trades, twins = [], []
                    hold = hh * 12
                    for sym, g in m5.groupby("symbol", sort=False):
                        o, h, l, c = (g[k].values.astype(float) for k in ("open", "high", "low", "close"))
                        t = g["t"].values
                        n, busy = len(c), -1
                        cand = np.nonzero(l[1:] <= c[:-1] * (1 - x) * (1 - PEN))[0] + 1
                        for k in cand:
                            if k <= busy or k >= n - 1:
                                continue
                            lim = c[k - 1] * (1 - x)
                            e = min(lim, o[k])                        # a gap through the limit fills at the open
                            r, j, last = None, k + 1, min(n - 1, k + hold)
                            if SAME_BAR_STOP and l[k] <= e * (1 - sl):     # the fill bar itself went on to the stop
                                r, j = e * (1 - sl) / e - 1 - SLIP_STOP, k
                            while r is None and j <= last:
                                if l[j] <= e * (1 - sl):
                                    r = min(e * (1 - sl), o[j]) / e - 1
                                    break
                                if h[j] >= e * (1 + tp):
                                    r = tp
                                    break
                                j += 1
                            if r is None:
                                r, j = c[last] / e - 1, last
                            busy = j
                            trades.append((t[k], r - 2 * fee))
                            kk = k - 288 * int(rng.integers(1, 11))   # twin: same bar, a previous day
                            if kk > 1 and kk + hold < n:
                                ee, rr, jj = c[kk], None, kk + 1
                                while jj <= kk + hold:
                                    if l[jj] <= ee * (1 - sl):
                                        rr = min(ee * (1 - sl), o[jj]) / ee - 1
                                        break
                                    if h[jj] >= ee * (1 + tp):
                                        rr = tp
                                        break
                                    jj += 1
                                twins.append((t[k], (c[kk + hold] / ee - 1 if rr is None else rr) - 2 * fee))
                    a = pd.DataFrame(trades, columns=["t", "r"])
                    b = pd.DataFrame(twins, columns=["t", "r"])
                    if a.empty:
                        continue
                    a["d"] = pd.to_datetime(a["t"]).dt.tz_localize(None).dt.normalize() if getattr(
                        pd.to_datetime(a["t"]).dt, "tz", None) else pd.to_datetime(a["t"]).dt.normalize()
                    b["d"] = pd.to_datetime(b["t"]).dt.tz_localize(None).dt.normalize() if getattr(
                        pd.to_datetime(b["t"]).dt, "tz", None) else pd.to_datetime(b["t"]).dt.normalize()
                    sa = a.sample(frac=1, random_state=0).groupby("d").head(3).groupby("d")["r"].sum() / 3
                    sb = b.sample(frac=1, random_state=0).groupby("d").head(3).groupby("d")["r"].sum() / 3
                    cands[f"x{x}_tp{tp}_sl{sl}_h{hh}"] = (sa.clip(lower=-1), sb.clip(lower=-1))
    judge("T1_crypto_flush_catcher", cands)


def etf_daily(fx):
    m1 = pd.concat([pd.read_parquet(os.path.join(fx, f), columns=["symbol", "date", "m", "open", "close"])
                    for f in os.listdir(fx) if f.startswith("min1_fixed_")])
    m1 = m1[m1["symbol"].isin(ETFS)].sort_values(["symbol", "date", "m"])
    g = m1.groupby(["symbol", "date"])
    d = pd.DataFrame(dict(open=g["open"].first(), close=g["close"].last(), m0=g["m"].first())).reset_index()
    return d[d["m0"] <= 2]


def t2(d):
    cost, cands = 0.0005, {}
    for sym, g in d.groupby("symbol"):
        g = g.set_index("date").sort_index()
        night = g["open"].shift(-1) / g["close"] - 1 - 2 * cost
        day = g["close"] / g["open"] - 1 - 2 * cost
        cands[sym] = (night.dropna(), day.dropna())
    judge("T2_overnight", cands)


def t3(d):
    cost, cands, rng = 0.0005, {}, np.random.default_rng(0)
    for sym, g in d.groupby("symbol"):
        c = g.set_index("date")["close"].sort_index()
        r = c.pct_change().fillna(0.0)
        per = c.index.to_period("M")
        pos_in = pd.Series(0.0, index=c.index)
        rnd = pd.Series(0.0, index=c.index)
        for mo in sorted(set(per)):
            idx = np.where(per == mo)[0]
            if len(idx) < 5:
                continue
            start = idx[-2]                                       # last trading day but one: buy at its close
            nxt = np.where(per == mo + 1)[0]
            if len(nxt) < 3:
                continue
            hold = list(range(start + 1, nxt[2] + 1))             # returns earned up to the 3rd day's close
            pos_in.iloc[hold] = 1.0
            s0 = int(rng.integers(idx[0], max(idx[0] + 1, idx[-1] - len(hold))))
            rnd.iloc[s0 + 1: s0 + 1 + len(hold)] = 1.0
        strat = r * pos_in - pos_in.diff().abs().fillna(0) * cost
        base = r * rnd - rnd.diff().abs().fillna(0) * cost
        cands[sym] = (strat, base)
    judge("T3_turn_of_month", cands)


def main():
    if D.arg("--only-t1"):
        t1(D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output"))
        return
    fx = D.fetch(D.arg("--fixed-run"), "/tmp/fx")
    d = etf_daily(fx)
    d["date"] = pd.to_datetime(d["date"])
    emit("etf_days", dict(symbols=sorted(d["symbol"].unique()), first=str(d["date"].min().date()), last=str(d["date"].max().date())))
    t2(d)
    t3(d)
    t1(D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output"))


if __name__ == "__main__":
    main()
