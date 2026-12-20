"""Trend following across asset classes with ETFs (owner 20.12 "תריץ 1 ו-2", item 2).

PRE-REGISTERED 2026-12-20 ~07:10 UTC, before any result. Data: Yahoo daily closes adjusted for dividends and splits,
from each fund's start (2005 on). Assets: SPY QQQ IWM EFA EEM VNQ (stocks, property), TLT IEF LQD HYG TIP (bonds),
GLD SLV DBC USO DBA (gold, metals, commodities), UUP (dollar). Cash = SHY. An asset joins once it has 260 days.
Trades at the close of the day after the signal. Cost 0.05% of the traded amount (commission-free broker, spread).
  T1 MA200     month end: each asset above its 200-day average gets an equal share; the rest sits in SHY.
  T2 TSMOM12   month end: each asset whose 12-month return beats SHY's is held, sized by inverse 60-day volatility
               so each carries the same risk; total never above 100%; the rest in SHY.
  T3 TURTLE    daily: buy on a close above the 55-day high, sell on a close under the 20-day low; each position
               sized so 20-day volatility x weight is equal (a 2% daily-volatility asset gets half the weight of a 1%
               one), total never above 100%, the rest in SHY.
Benchmarks: SPY bought and held; 60/40 (SPY 60%, IEF 40%, monthly rebalance); static risk parity (all assets,
inverse 60-day volatility, monthly).
Periods: 2007-2012 (includes 2008), 2013-2019, 2020-2026. Reported: yearly return, volatility, Sharpe (over SHY),
max drawdown, worst year, return / max drawdown.
PASS (per rule): higher Sharpe than 60/40 in ALL three periods, AND max drawdown smaller than SPY's in all three.
AMENDED 07:20 UTC before the real run, after a dry run on RANDOM prices "passed" all three rules (they sit partly in
cash, which lowers volatility by itself): a rule must ALSO beat, in Sharpe in all three periods, static risk parity
scaled to the rule's own average invested share (rest in SHY), i.e. the same exposure with no timing.
Also: monthly (rule - 60/40) difference, 3-month block bootstrap p over the whole sample (information).
Writes out/etf_trend.json; prints ET_JSON lines.
"""
import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import subprocess  # noqa: E402

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "numpy"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RISKY = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "HYG", "TIP", "GLD", "SLV", "DBC", "USO", "DBA", "UUP"]
CASH = "SHY"
COST = 0.0005
PERIODS = (("2007_2012", "2007-01-01", "2012-12-31"), ("2013_2019", "2013-01-01", "2019-12-31"),
           ("2020_2026", "2020-01-01", "2026-12-31"))
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/etf_trend.json", "w"), indent=1)
    print("ET_JSON " + json.dumps({k: v}), flush=True)


def load():
    if os.environ.get("ETF_CSV"):
        return pd.read_csv(os.environ["ETF_CSV"], index_col=0, parse_dates=True)
    from tradinglab.data.http import HttpClient
    from tradinglab.data.providers import YahooProvider
    prov = YahooProvider(HttpClient())
    cols = {}
    for s in RISKY + [CASH]:
        try:
            bars = prov.daily(s, date(2004, 1, 1), date.today()).bars
            cols[s] = pd.Series({pd.Timestamp(b.time.date()): b.close for b in bars})
        except Exception as e:
            print("missing", s, str(e)[:80], flush=True)
    return pd.DataFrame(cols).sort_index()


def run(px, weights_fn, rebalance):
    """weights_fn(i) -> target weights (Series over px.columns) using data up to day i; applied at day i+1's close.
    rebalance: set of day indices where targets are recomputed. Returns daily net return series."""
    r = px.pct_change().fillna(0.0).values
    n, m = px.shape
    w = np.zeros(m)
    out = np.zeros(n)
    pending = None
    ci_ = list(px.columns).index(CASH)
    risky_w = []
    for i in range(n):
        out[i] = float(np.dot(w, r[i]))                          # today's return on yesterday's holdings
        if pending is not None:                                  # trade at today's close
            cost = COST * np.abs(pending - w).sum()
            out[i] -= cost
            w = pending
            pending = None
        else:                                                    # holdings drift with prices
            g = w * (1 + r[i])
            s = g.sum()
            w = g / s * w.sum() if s > 0 else w
        if i in rebalance:
            pending = weights_fn(i)
        risky_w.append(w.sum() - w[ci_])
    return pd.Series(out, index=px.index), float(np.mean(risky_w[252:])) if len(risky_w) > 300 else 1.0


def stats(ret, cash):
    if len(ret) < 50:
        return {}
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = ret.std() * np.sqrt(252)
    ex = ret - cash.reindex(ret.index).fillna(0)
    sharpe = ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    yr = (1 + ret).groupby(ret.index.year).prod() - 1
    return dict(yearly=round(float(cagr), 4), vol=round(float(vol), 4), sharpe=round(float(sharpe), 3),
                max_drawdown=round(float(dd), 4), worst_year=round(float(yr.min()), 4),
                return_per_drawdown=round(float(cagr / abs(dd)), 3) if dd < 0 else None)


def main():
    px = load()
    have = [c for c in RISKY + [CASH] if c in px.columns]
    px = px[have].ffill()
    emit("data", {c: str(px[c].first_valid_index().date()) for c in have})
    cols = list(px.columns)
    ci = cols.index(CASH)
    ret = px.pct_change()
    vol20 = ret.rolling(20, min_periods=15).std().values
    vol60 = ret.rolling(60, min_periods=40).std().values
    ma200 = px.rolling(200, min_periods=200).mean().values
    hi55 = px.rolling(55, min_periods=55).max().shift(1).values
    lo20 = px.rolling(20, min_periods=20).min().shift(1).values
    p = px.values
    age = px.notna().cumsum().values
    risky = [k for k, c in enumerate(cols) if c != CASH]
    idx = px.index
    month_end = {i for i in range(len(idx) - 1) if idx[i].month != idx[i + 1].month}
    every_day = set(range(len(idx)))
    start = px.index.searchsorted(pd.Timestamp("2006-01-01"))

    def live(i):
        return [k for k in risky if age[i, k] >= 260 and not np.isnan(p[i, k])]

    def ma200_w(i):
        w = np.zeros(len(cols))
        a = live(i)
        on = [k for k in a if not np.isnan(ma200[i, k]) and p[i, k] > ma200[i, k]]
        if a:
            for k in on:
                w[k] = 1 / len(a)
        w[ci] = 1 - w.sum()
        return w

    def tsmom_w(i):
        w = np.zeros(len(cols))
        if i < 252:
            w[ci] = 1
            return w
        cash12 = p[i, ci] / p[i - 252, ci] - 1
        a = live(i)
        on = [k for k in a if p[i - 252, k] > 0 and p[i, k] / p[i - 252, k] - 1 > cash12 and not np.isnan(vol60[i, k])]
        if a and on:
            iv = np.array([1 / max(vol60[i, k], 1e-4) for k in on])
            full = np.array([1 / max(vol60[i, k], 1e-4) for k in a if not np.isnan(vol60[i, k])]).sum()
            for k, x in zip(on, iv):
                w[k] = x / full
        w[ci] = 1 - w.sum()
        return w

    held = np.zeros(len(cols), dtype=bool)

    def turtle_w(i):
        for k in live(i):
            if not held[k] and not np.isnan(hi55[i, k]) and p[i, k] > hi55[i, k]:
                held[k] = True
            elif held[k] and not np.isnan(lo20[i, k]) and p[i, k] < lo20[i, k]:
                held[k] = False
        w = np.zeros(len(cols))
        a = live(i)
        on = [k for k in a if held[k] and not np.isnan(vol20[i, k])]
        if a and on:
            full = np.array([1 / max(vol20[i, k], 1e-4) for k in a if not np.isnan(vol20[i, k])]).sum()
            for k in on:
                w[k] = (1 / max(vol20[i, k], 1e-4)) / full
        w[ci] = 1 - w.sum()
        return w

    def spy_w(i):
        w = np.zeros(len(cols))
        w[cols.index("SPY")] = 1
        return w

    def sixty_w(i):
        w = np.zeros(len(cols))
        w[cols.index("SPY")], w[cols.index("IEF")] = 0.6, 0.4
        return w

    def rp_w(i):
        w = np.zeros(len(cols))
        a = [k for k in live(i) if not np.isnan(vol60[i, k])]
        if a:
            iv = np.array([1 / max(vol60[i, k], 1e-4) for k in a])
            for k, x in zip(a, iv / iv.sum()):
                w[k] = x
        else:
            w[ci] = 1
        return w

    sub = px.iloc[start:]
    off = start
    res = {}
    for name, fn, reb in (("SPY", spy_w, {0}), ("60_40", sixty_w, month_end), ("RISK_PARITY", rp_w, month_end),
                          ("T1_MA200", ma200_w, month_end), ("T2_TSMOM12", tsmom_w, month_end),
                          ("T3_TURTLE", turtle_w, every_day)):
        rr, avg_risky = run(sub, lambda j, f=fn: f(j + off), {j - off for j in reb if j >= off} | ({0} if name == "SPY" else set()))
        res[name] = rr
        if name.startswith("T"):                       # same average exposure, no timing: scaled risk parity
            def scaled(j, x=avg_risky):
                w = rp_w(j + off) * x
                w[ci] += 1 - w.sum()
                return w
            res[name + "_SAME_EXPOSURE_RP"], _ = run(sub, scaled, {j - off for j in month_end if j >= off})
            OUT.setdefault("avg_risky_weight", {})[name] = round(avg_risky, 3)
    emit("avg_risky_weight", OUT.get("avg_risky_weight", {}))
    cash_r = sub[CASH].pct_change().fillna(0)
    table = {}
    for name, rr in res.items():
        table[name] = {pn: stats(rr[(rr.index >= lo) & (rr.index <= hi)], cash_r) for pn, lo, hi in PERIODS}
        table[name]["all"] = stats(rr[rr.index >= "2007-01-01"], cash_r)
    for name in table:
        if name.startswith("T"):
            if name.endswith("_SAME_EXPOSURE_RP"):
                emit(name, table[name])
                continue
            ok = all(table[name][pn]["sharpe"] > table["60_40"][pn]["sharpe"]
                     and table[name][pn]["sharpe"] > table[name + "_SAME_EXPOSURE_RP"][pn]["sharpe"]
                     and table[name][pn]["max_drawdown"] > table["SPY"][pn]["max_drawdown"] for pn, _, _ in PERIODS)
            m = (res[name] - res["60_40"])
            m = m[m.index >= "2007-01-01"].groupby(m[m.index >= "2007-01-01"].index.to_period("M")).sum().values
            rng = np.random.default_rng(5)
            boots = []
            for _ in range(3000):
                s = rng.integers(0, len(m) - 3, size=len(m) // 3 + 1)
                boots.append(m[(s[:, None] + np.arange(3)).ravel()[:len(m)]].mean())
            table[name]["vs_60_40_monthly_p"] = round(float((np.array(boots) <= 0).mean()), 3)
            table[name]["passes"] = bool(ok)
        emit(name, table[name])
    print("ET_DONE")


if __name__ == "__main__":
    main()
