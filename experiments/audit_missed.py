"""Audit of the reported Trading-Lab results (owner 22.12: "אני חושב שיש הרבה דברים שהתפספסו לכם").
Re-checks, on the same data, the numbers behind the crypto + New York mix (+4.4%/month, 2023-2026):
  A. crypto T1 (limit 3% under the last close, +4% target, -8% stop, 6 h, strict fills): the research added up each day's
     trades by picking 3 at RANDOM from that day. A real account with 3 slots takes the FIRST fills in time order (and
     on a crash day the first fills are the ones that keep falling). Here: a time-ordered book, max 3 open, each a third
     of equity, and fee scenarios of real exchanges (maker for the limit entry and the target, taker for stop / time exit).
     Universe check: only coins that were among the 25 most traded (trailing 30 days) at the time.
  B. New York T2 overnight (SOXL): by year, against simply holding SOXL, and the biggest single nights (split check).
  C. the 63/37 mix: by year, and the ₪20,000 + ₪2,000/month projection from (i) all hold-out months (the old way),
     (ii) only 2025-2026 months, (iii) 6-month blocks.
  D. Tel Aviv gap rule: long only (retail brokers in Tel Aviv mostly can't short) and a higher cost (minimum fees).
Read-only research. Usage: audit_missed.py --crypto-run RUN --fixed-run RUN
"""
import json
import os
import subprocess
import sys

sys.argv[1:] = sys.argv[1:] + ["--pen", "0.003", "--same-bar-stop", "1"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import monthly_paths as MP  # noqa: E402

D = MP.D
OUT = {}
X, TP, SL, HH, PEN, SLIP_STOP = 0.03, 0.04, 0.08, 6, 0.003, 0.001
FEES = dict(binance=(0.001, 0.001, 0.001), kraken=(0.0025, 0.0025, 0.004), coinbase=(0.004, 0.004, 0.006))


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/audit_missed.json", "w"), indent=1, default=str)
    print("AU_JSON " + json.dumps({k: v}, default=str), flush=True)


def mstats(m):
    eq = (1 + m).cumprod()
    return dict(avg_month=round(float(m.mean()), 4), median_month=round(float(m.median()), 4),
                worst_month=round(float(m.min()), 4), losing_months=int((m < 0).sum()), months=int(len(m)),
                max_dd=round(float((eq / eq.cummax() - 1).min()), 3))


def by_year(m):
    return {int(y): round(float(g.mean()), 4) for y, g in m.groupby(m.index.year)}


def months_of(daily, a="2023-01", b="2026-11"):
    daily = daily.copy()
    daily.index = pd.to_datetime(daily.index)
    m = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    return m.reindex(pd.period_range(a, b, freq="M"), fill_value=0.0)


def project(m_list, n=10000, seed=2, block=1):
    rng = np.random.default_rng(seed)
    v = np.asarray(m_list, dtype=float)
    acc = np.full(n, 20000.0)
    out = {}
    k = 0
    while k < 24:
        s = rng.integers(0, max(1, len(v) - block + 1), size=n)
        for j in range(block):
            if k >= 24:
                break
            acc = acc * (1 + v[(s + j) % len(v)]) + 2000.0
            k += 1
            if k in (12, 24):
                out[f"m{k}"] = dict(median=round(float(np.median(acc)), -2), bad10=round(float(np.quantile(acc, .1)), -2),
                                    deposited=20000 + 2000 * k)
    return out


# ---------------- A. crypto ----------------
def outcome(o, h, l, c, k, n, e):
    hold = HH * 12
    last = min(n - 1, k + hold)
    if l[k] <= e * (1 - SL):
        return k, -SL - SLIP_STOP, "stop"
    j = k + 1
    while j <= last:
        if l[j] <= e * (1 - SL):
            return j, min(e * (1 - SL), o[j]) / e - 1, "stop"
        if h[j] >= e * (1 + TP):
            return j, TP, "tp"
        j += 1
    return last, c[last] / e - 1, "time"


def net(r, kind, fees, stop_extra=0.0):
    fin, ftp, ftk = fees
    return r - fin - (ftp if kind == "tp" else ftk) - (stop_extra if kind == "stop" else 0.0)


def crypto(cr):
    cols = ["symbol", "t", "open", "high", "low", "close"]
    m5 = pd.read_parquet(os.path.join(cr, "crypto_5m.parquet"))
    have_vol = "qvol" in m5.columns
    m5 = m5[cols + (["qvol"] if have_vol else [])].sort_values(["symbol", "t"])
    m5["t"] = pd.to_datetime(m5["t"], utc=True)
    syms, arr, cand = [], {}, []
    rank_ok = None
    if have_vol:
        d = m5.assign(day=m5["t"].dt.floor("D")).groupby(["symbol", "day"])["qvol"].sum().unstack(0).fillna(0.0)
        trail = d.rolling(30, min_periods=10).sum().shift(1)          # known before the day
        rank = trail.rank(axis=1, ascending=False)
        rank_ok = (rank <= 25)
    for si, (sym, g) in enumerate(m5.groupby("symbol", sort=False)):
        o, h, l, c = (g[k].values.astype(float) for k in ("open", "high", "low", "close"))
        t = g["t"].values
        syms.append(sym)
        arr[si] = (o, h, l, c, t)
        ks = np.nonzero(l[1:] <= c[:-1] * (1 - X) * (1 - PEN))[0] + 1
        for k in ks:
            if k < len(c) - 1:
                cand.append((t[k], si, int(k)))
    rng = np.random.default_rng(0)
    cand.sort(key=lambda z: (z[0], rng.random()))
    emit("crypto_data", dict(symbols=len(syms), candidates=len(cand), volume_rank=have_vol,
                             first=str(min(z[0] for z in cand)), last=str(max(z[0] for z in cand))))

    # A1: research way (per-coin trades, one at a time per coin, then 3 random a day / 3)
    per = []
    for si in arr:
        o, h, l, c, t = arr[si]
        n, busy = len(c), -1
        for k in np.nonzero(l[1:] <= c[:-1] * (1 - X) * (1 - PEN))[0] + 1:
            if k <= busy or k >= n - 1:
                continue
            e = min(c[k - 1] * (1 - X), o[k])
            j, r, kind = outcome(o, h, l, c, k, n, e)
            busy = j
            per.append((pd.Timestamp(t[k]), si, r, kind))
    P = pd.DataFrame(per, columns=["t", "si", "r", "kind"])
    P["d"] = P["t"].dt.tz_localize(None).dt.normalize() if P["t"].dt.tz is not None else P["t"].dt.normalize()
    res = {}
    for fname, fees in FEES.items():
        P["rn"] = [net(r, k, fees) for r, k in zip(P["r"], P["kind"])]
        sa = P.sample(frac=1, random_state=0).groupby("d").head(3).groupby("d")["rn"].sum() / 3
        m = months_of(sa.clip(lower=-1))
        res[fname] = dict(hold=mstats(m), by_year=by_year(months_of(sa.clip(lower=-1), "2017-01", "2026-11")),
                          per_trade_net_hold=round(float(P.loc[P["t"].dt.year >= 2023, "rn"].mean()), 5),
                          trades_hold=int((P["t"].dt.year >= 2023).sum()))
    emit("A1_research_way_random3_per_day", res)
    # A3: the same per-coin trades, but the FIRST 3 of each UTC day in time order (what a rule "at most 3 a day" can
    # really do; picking 3 at random needs to know the whole day's fills in advance)
    res3 = {}
    F3 = {}
    P["rn"] = [net(r, k, FEES["binance"]) for r, k in zip(P["r"], P["kind"])]
    first = P.sort_values("t").groupby("d").head(3).groupby("d")["rn"].sum() / 3
    for fname in ("kraken", "coinbase"):
        rn2 = pd.Series([net(r, k, FEES[fname]) for r, k in zip(P["r"], P["kind"])], index=P.index)
        f2 = P.assign(rn=rn2).sort_values("t").groupby("d").head(3).groupby("d")["rn"].sum() / 3
        F3[fname] = f2.clip(lower=-1)
        res3[f"first3_by_time_{fname}"] = dict(hold=mstats(months_of(f2.clip(lower=-1))),
                                               by_year=by_year(months_of(f2.clip(lower=-1), "2017-01", "2026-11")))
    last = P.sort_values("t").groupby("d").tail(3).groupby("d")["rn"].sum() / 3
    for nm, ser in (("first3_by_time", first), ("last3_by_time", last)):
        res3[nm] = dict(hold=mstats(months_of(ser.clip(lower=-1))),
                        by_year=by_year(months_of(ser.clip(lower=-1), "2017-01", "2026-11")))
    cnt = P.groupby("d")["rn"].transform("size")
    H = P[P["t"].dt.year >= 2023].assign(n=cnt[P["t"].dt.year >= 2023])
    res3["per_trade_by_fills_that_day_hold"] = {
        b: dict(trades=int(len(g)), days=int(g["d"].nunique()), avg_net=round(float(g["rn"].mean()), 5))
        for b, g in H.groupby(pd.cut(H["n"], [0, 1, 3, 6, 12, 10000], labels=["1", "2-3", "4-6", "7-12", "13+"]), observed=True)}
    F3["binance"] = first.clip(lower=-1)
    emit("A3_same_trades_first_3_a_day", res3)

    # A2: time-ordered account, max 3 open, a third of equity each, first fills first
    def book(fees, stop_extra=0.0, pit=False, delay=False):
        eq, opened, busy_until = 1.0, [], {}
        pnl = {}
        taken = 0
        for t, si, k in cand:
            if pit and rank_ok is not None:
                day = pd.Timestamp(t).floor("D")
                if day.tzinfo is None:
                    day = day.tz_localize("UTC")
                try:
                    if not bool(rank_ok.at[day, syms[si]]):
                        continue
                except KeyError:
                    continue
            still = []
            for (te, size, rn, dd) in opened:
                if te <= t:
                    eq += size * rn
                    pnl[dd] = pnl.get(dd, 0.0) + size * rn
                else:
                    still.append((te, size, rn, dd))
            opened = still
            if len(opened) >= 3 or busy_until.get(si, np.datetime64("1970-01-01")) >= t:
                continue
            o, h, l, c, tt = arr[si]
            n = len(c)
            if delay:                       # robustness: market buy at the next bar's open, +0.2%
                if k + 1 >= n - 1:
                    continue
                e = o[k + 1] * 1.002
                j, r, kind = outcome(o, h, l, c, k + 1, n, e)
            else:
                e = min(c[k - 1] * (1 - X), o[k])
                j, r, kind = outcome(o, h, l, c, k, n, e)
            rn = net(r, kind, fees, stop_extra)
            committed = sum(s for _, s, _, _ in opened)
            size = (eq) / 3.0
            if committed + size > eq * 1.0001:
                size = max(0.0, eq - committed)
            busy_until[si] = tt[j]
            dd = pd.Timestamp(tt[j]).tz_localize(None).normalize() if pd.Timestamp(tt[j]).tzinfo is None else \
                pd.Timestamp(tt[j]).tz_convert(None).normalize()
            opened.append((tt[j], size, rn, dd))
            taken += 1
        for (te, size, rn, dd) in opened:
            pnl[dd] = pnl.get(dd, 0.0) + size * rn
        s = pd.Series(pnl).sort_index()
        eqs = 1.0 + s.cumsum()
        prev = eqs.shift(1).fillna(1.0)
        daily = s / prev
        return daily, taken

    res2, keep = {}, {}
    for name, kw in dict(binance=dict(fees=FEES["binance"]), kraken=dict(fees=FEES["kraken"]),
                         coinbase=dict(fees=FEES["coinbase"]),
                         binance_stop_slip_0_5pct=dict(fees=FEES["binance"], stop_extra=0.005),
                         binance_top25_at_the_time=dict(fees=FEES["binance"], pit=True),
                         binance_market_next_open=dict(fees=FEES["binance"], delay=True)).items():
        daily, taken = book(**kw)
        mh = months_of(daily)
        keep[name] = daily
        res2[name] = dict(hold=mstats(mh), by_year=by_year(months_of(daily, "2017-01", "2026-11")),
                          last_23_months=mstats(months_of(daily, "2025-01", "2026-11")), trades_all_years=taken)
        emit("A2_time_ordered_book", res2)
    for k, v in F3.items():
        keep["first3_" + k] = v
    return keep


# ---------------- B. New York overnight ----------------
def full_days(fx):
    m1 = pd.concat([pd.read_parquet(os.path.join(fx, f), columns=["symbol", "date", "m", "open", "close"])
                    for f in os.listdir(fx) if f.startswith("min1_fixed_")])
    m1 = m1[m1["symbol"].isin(["SOXL", "TQQQ", "QQQ", "SPY"])].sort_values(["symbol", "date", "m"])
    g = m1.groupby(["symbol", "date"])
    d = pd.DataFrame(dict(open=g["open"].first(), close=g["close"].last(), m0=g["m"].first(), m1=g["m"].last(),
                          n=g["m"].size())).reset_index()
    d["date"] = pd.to_datetime(d["date"])
    return d


def ny(fx):
    d = MP.etf_daily(fx)
    d["date"] = pd.to_datetime(d["date"])
    fd = full_days(fx)
    chk = {}
    for sym, g in fd.groupby("symbol"):
        g = g.set_index("date").sort_index()
        short = g[(g["m0"] > 2) | (g["m1"] < 380)]
        chk[sym] = dict(days=int(len(g)), first_bar_late_or_last_bar_before_1550=int(len(short)),
                        median_bars=int(g["n"].median()), last_minute_counts={str(k): int(v) for k, v in g["m1"].value_counts().head(5).items()},
                        examples=[str(x.date()) for x in short.index[-12:]])
        ok = g[(g["m0"] <= 2) & (g["m1"] >= 385)]
        nxt_ok = ok.index.to_series().shift(-1)
        # a night counts only when both its close day and the next open day are full days and consecutive in the data
        allidx = g.index.to_series()
        nxt_all = allidx.shift(-1)
        night = (g["open"].shift(-1) / g["close"] - 1 - 0.001)
        good = night[g.index.isin(ok.index) & nxt_all.isin(ok.index).values]
        chk[sym]["overnight_full_days_only_cost_0.0005"] = dict(hold=mstats(months_of(good.dropna())),
                                                               by_year=by_year(months_of(good.dropna(), "2016-01", "2026-11")),
                                                               biggest={str(k.date()): round(float(good[k]), 4) for k in good.dropna().abs().nlargest(5).index})
    emit("B0_minute_data_full_day_check", chk)
    res, keep = {}, {}
    for sym in ("SOXL", "TQQQ", "QQQ", "SPY"):
        g = d[d["symbol"] == sym].set_index("date").sort_index()
        if g.empty:
            continue
        gross = g["open"].shift(-1) / g["close"] - 1
        hold = g["close"].pct_change()
        out = {}
        for cost in (0.0005, 0.001):
            night = (gross - 2 * cost).dropna()
            if sym == "SOXL" and cost == 0.0005:
                keep["SOXL"] = night
            out[f"overnight_cost_{cost}"] = dict(hold=mstats(months_of(night)), by_year=by_year(months_of(night, "2016-01", "2026-11")))
        out["buy_and_hold"] = dict(hold=mstats(months_of(hold.dropna())), by_year=by_year(months_of(hold.dropna(), "2016-01", "2026-11")))
        out["day_open_to_close"] = dict(hold=mstats(months_of((g["close"] / g["open"] - 1).dropna())))
        if sym == "SOXL":
            w = g.loc["2026-11-16":"2026-11-27", ["open", "close"]]
            out["around_2026_11_20"] = {str(i.date()): [round(float(a), 4), round(float(b), 4)] for i, (a, b) in w.iterrows()}
            nn = (gross - 0.001).dropna()
            nn = nn[nn.abs() < 0.3]
            out["overnight_cost_0.0005_without_nights_over_30pct"] = dict(hold=mstats(months_of(nn)))
        big = gross.dropna().abs().nlargest(5)
        out["biggest_nights"] = {str(k.date()): round(float(gross[k]), 4) for k in big.index}
        res[sym] = out
    emit("B_new_york_overnight", res)
    return keep


# ---------------- D. Tel Aviv ----------------
def tase():
    subprocess.run(["git", "fetch", "-q", "origin", "main"], check=True)
    subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab"], check=True)
    sys.path.insert(0, os.getcwd())
    from datetime import datetime, timezone
    from tradinglab import ml_tase
    from tradinglab.tase import MAX_GAP, MIN_TURNOVER_ILS, PAIRS, THRESHOLD
    from tradinglab.data.http import HttpClient
    from tradinglab.data.providers import YahooProvider
    Dd = ml_tase.fetch(YahooProvider(HttpClient()), datetime.now(timezone.utc).date(), days=7300)
    FX = Dd.get("ILS=X") or []
    res = {}
    for label, sides, cost in (("both_sides_cost_0.2", (1, -1), 0.2), ("long_only_cost_0.2", (1,), 0.2),
                               ("both_sides_cost_0.5", (1, -1), 0.5), ("long_only_cost_0.5", (1,), 0.5)):
        rows, trades = [], []
        for us, ta in PAIRS.items():
            U, T, rec = Dd.get(us) or [], Dd.get(ta) or [], []
            for i in range(40, len(T)):
                b = T[i]
                d = b.time.date()
                if not b.open or not b.close or ml_tase.bad_bar(b, T[i - 1]):
                    continue
                f = ml_tase.feature_row(U, T[:i], FX, d, b.open, 0.5, 0.5)
                if not f or f["turnover"] < MIN_TURNOVER_ILS or not (THRESHOLD <= abs(f["diff"]) < MAX_GAP):
                    continue
                s = 1 if f["long"] else -1
                a = s * 100 * (b.close / b.open - 1) - cost
                hit = b.high >= f["implied_raw"] if s > 0 else b.low <= f["implied_raw"]
                bx = (s * 100 * (f["implied_raw"] / b.open - 1) - cost) if hit else a
                if s in sides and not (len(rec) >= 5 and np.mean(rec[-20:]) < 0):
                    rows.append((pd.Timestamp(d), bx / 100))
                    trades.append((d.year, bx))
                if s in sides:
                    rec.append(bx)
        sday = pd.DataFrame(rows, columns=["d", "r"]).groupby("d")["r"].mean()
        tr = pd.DataFrame(trades, columns=["y", "r"])
        res[label] = dict(hold=mstats(months_of(sday)), trades_2023_26=int((tr["y"] >= 2023).sum()),
                          per_trade_2023_26=round(float(tr.loc[tr["y"] >= 2023, "r"].mean()), 3),
                          by_year_per_trade={int(y): round(float(g["r"].mean()), 3) for y, g in tr.groupby("y")})
        emit("D_tel_aviv", res)


def main():
    cr = D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output")
    fx = D.fetch(D.arg("--fixed-run"), "/tmp/fx")
    if D.arg("--only"):
        {"tase": tase, "ny": lambda: ny(fx)}[D.arg("--only")]()
        return
    ckeep = crypto(cr)
    nkeep = ny(fx)
    res = {}
    if "SOXL" in nkeep:
        for cname in ("binance", "coinbase", "first3_binance", "first3_kraken"):
            c = ckeep[cname].copy()
            c.index = pd.to_datetime(c.index)
            n_ = nkeep["SOXL"].copy()
            n_.index = pd.to_datetime(n_.index)
            S = pd.concat(dict(crypto=c, ny=n_), axis=1).fillna(0.0).sort_index()
            day = 0.629 * S["crypto"] + 0.371 * S["ny"]
            m = months_of(day)
            m_recent = months_of(day, "2025-01", "2026-11")
            res[f"mix_63_37_crypto_{cname}"] = dict(hold=mstats(m), by_year=by_year(months_of(day, "2017-01", "2026-11")),
                                                    project_all_hold_months=project(m.values),
                                                    project_2025_26_months_only=project(m_recent.values),
                                                    project_6_month_blocks=project(m.values, block=6))
        emit("C_mix", res)
    if D.arg("--skip-tase"):
        return
    try:
        tase()
    except Exception as e:  # noqa: BLE001
        import traceback
        emit("D_tel_aviv_error", traceback.format_exc()[-1500:])


if __name__ == "__main__":
    main()
