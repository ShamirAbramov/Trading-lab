"""Item 30b: survivorship-free US daily set (Alpaca, 2016-now, delisted included) + 12-month momentum test.

Read-only research. Alpaca keys / Tiingo token only in headers, never printed.
Universe: every row of Tiingo's public ticker list that is a US common stock (NYSE / NASDAQ / AMEX family) and
was listed at any time 2016-01-01..2026-11-30, so stocks that later died are in. Each listing is cut to its own
[startDate, endDate], so a ticker reused by another company does not glue two companies.
Prices: Alpaca daily bars, SIP, split-adjusted (adjustment=split) for returns; raw close for the $5 price filter.
Outputs (artifact): out/us_daily.parquet (date, symbol, listing_end, close_split, close_raw, volume),
out/coverage.csv, out/momentum.csv, printed summaries.

Momentum (pre-registered here, no tuning): month-end t, eligible = raw close >= $5 and 20-day median dollar
volume >= $20M at t (point in time, delisted names included while listed). Signal = return t-12m..t-1m
(skip the last month). Long the top decile, equal weight, hold one month. A stock that leaves before month end is
sold at its last close (its real loss/gain counts). Cost 0.25% per side on the traded weight. Benchmark: SPY.
Report: dev 2016-12..2023-12, test 2024-01..2026-11, and every 2-calendar-year window; monthly mean, t-stat,
total, max drawdown, months, average names; same test on survivors only (stocks still listed at the end) to show
the size of the bias.
"""
import csv
import io
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.alpaca import AlpacaData  # noqa: E402

LIST_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
US = {"NYSE", "NASDAQ", "AMEX", "NYSE ARCA", "NYSE MKT", "BATS", "NYSE AMERICAN"}
START, END = "2016-01-01", "2026-11-30"
COST = 0.0025
BATCH = 100


def listings():
    req = urllib.request.Request(LIST_URL, headers={"User-Agent": "trading-lab research"})
    with urllib.request.urlopen(req, timeout=300) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    with z.open(z.namelist()[0]) as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, "utf-8")))
    out = [r for r in rows if (r.get("assetType") or "").lower() == "stock" and r.get("exchange") in US
           and r.get("startDate") and r.get("endDate") and r["endDate"] >= START and r["startDate"] <= END
           and r.get("ticker") and r["ticker"].replace(".", "").replace("-", "").isalnum()]
    return out


def fetch(al, syms, adjustment):
    frames = []
    token = None
    while True:
        p = dict(symbols=",".join(syms), timeframe="1Day", start=START + "T00:00:00Z", end=END + "T00:00:00Z",
                 limit=10000, adjustment=adjustment, feed="sip", sort="asc")
        if token:
            p["page_token"] = token
        js = al._call(p)
        for s, bars in (js.get("bars") or {}).items():
            if bars:
                frames.append(pd.DataFrame({"symbol": s, "t": [b["t"] for b in bars], "c": [b["c"] for b in bars],
                                            "v": [b["v"] for b in bars]}))
        token = js.get("next_page_token")
        if not token:
            break
    return pd.concat(frames) if frames else pd.DataFrame(columns=["symbol", "t", "c", "v"])


def fetch_safe(al, syms, adjustment, bad):
    """Fetch a batch; on HTTP 400 split it in halves to isolate symbols Alpaca rejects (kept in `bad`)."""
    try:
        return fetch(al, syms, adjustment)
    except Exception as e:
        if "HTTP 400" not in str(e):
            raise
        if len(syms) == 1:
            bad.add(syms[0])
            return pd.DataFrame(columns=["symbol", "t", "c", "v"])
        h = len(syms) // 2
        return pd.concat([fetch_safe(al, syms[:h], adjustment, bad), fetch_safe(al, syms[h:], adjustment, bad)])


def build(al):
    rows = listings()
    df_l = pd.DataFrame(rows)[["ticker", "exchange", "startDate", "endDate"]]
    df_l["ticker"] = df_l["ticker"].str.upper().str.replace("-", ".", regex=False)   # BRK-B -> BRK.B (Alpaca)
    print(f"listings in universe: {len(df_l)} ({df_l['ticker'].nunique()} tickers); ended before 2026-11: "
          f"{(df_l['endDate'] < '2026-11-01').sum()}", flush=True)
    syms = sorted(df_l["ticker"].unique())
    parts, bad = [], set()
    t0 = time.time()
    for i in range(0, len(syms), BATCH):
        b = syms[i:i + BATCH]
        s = fetch_safe(al, b, "split", bad).rename(columns={"c": "close_split"})
        r = fetch_safe(al, b, "raw", bad).rename(columns={"c": "close_raw"})[["symbol", "t", "close_raw"]]
        if len(s):
            parts.append(s.merge(r, on=["symbol", "t"], how="left"))
        if i % 2000 == 0:
            print(f"  fetched {i + len(b)}/{len(syms)} tickers, {time.time() - t0:.0f}s, calls {al.calls}", flush=True)
    print(f"tickers Alpaca rejected: {len(bad)} (e.g. {sorted(bad)[:8]})", flush=True)
    d = pd.concat(parts)
    d["date"] = pd.to_datetime(d["t"]).dt.tz_convert("America/New_York").dt.date.astype(str)
    d = d.drop(columns="t").rename(columns={"v": "volume"})
    # cut each ticker to its listings' windows (a reused ticker = two windows, two companies)
    d = d.merge(df_l[["ticker", "startDate", "endDate"]].rename(columns={"ticker": "symbol"}), on="symbol")
    d = d[(d["date"] >= d["startDate"]) & (d["date"] <= d["endDate"])]
    d["listing"] = d["symbol"] + "@" + d["startDate"]
    d = d.drop_duplicates(["listing", "date"])
    print(f"daily rows {len(d):,}; listings with bars {d['listing'].nunique():,}", flush=True)
    return d, df_l


def coverage(d, df_l):
    got = d.groupby("symbol")["date"].agg(["min", "max", "count"])
    lst = df_l.groupby("ticker").agg(end=("endDate", "max"))
    m = lst.join(got, how="left")
    m["delisted"] = m["end"] < "2026-11-01"
    m["has_bars"] = m["count"].fillna(0) > 0
    s = m.groupby("delisted")["has_bars"].agg(["sum", "count"])
    print("coverage (has Alpaca bars / listings):", {("delisted" if k else "listed"): f"{int(v['sum'])}/{int(v['count'])}"
                                                    for k, v in s.iterrows()}, flush=True)
    for y in range(2016, 2027):
        sel = m[m["delisted"] & (m["end"].str[:4] == str(y))]
        print(f"  delisted in {y}: {int(sel['has_bars'].sum())}/{len(sel)} with bars", flush=True)
    m.to_csv("out/coverage.csv")
    sb = d[(d["symbol"] == "SBUX") & (d["date"] >= "2018-01-01") & (d["date"] <= "2020-12-31")]
    print(f"SBUX days 2018-2020 in Alpaca: {len(sb)} (the archive had a hole there)", flush=True)


def momentum(d, survivors_only=False):
    d = d.copy()
    d["date"] = pd.to_datetime(d["date"])
    if survivors_only:
        alive = d.groupby("listing")["endDate"].first()
        d = d[d["listing"].isin(alive[alive >= "2026-11-01"].index)]
    px = d.pivot_table(index="date", columns="listing", values="close_split", aggfunc="last")
    raw = d.pivot_table(index="date", columns="listing", values="close_raw", aggfunc="last")
    dv = (d.assign(dv=d["close_raw"] * d["volume"])
          .pivot_table(index="date", columns="listing", values="dv", aggfunc="last"))
    med_dv = dv.rolling(20, min_periods=15).median()
    me = px.groupby(px.index.to_period("M")).apply(lambda x: x.index.max()).values
    me = [pd.Timestamp(x) for x in me]
    last = px.ffill()
    out, prev_w = [], pd.Series(dtype=float)
    for k in range(12, len(me) - 1):
        t, t1 = me[k], me[k + 1]
        elig = (raw.loc[t] >= 5) & (med_dv.loc[t] >= 20e6) & px.loc[t].notna()
        sig = last.loc[me[k - 1]] / last.loc[me[k - 12]] - 1
        sig = sig[elig & sig.notna()]
        if len(sig) < 50:
            continue
        top = sig[sig >= sig.quantile(0.9)].index
        # held to the next month end, or to the last close if the stock left in between
        seg = px.loc[(px.index > t) & (px.index <= t1), top]
        end_px = seg.ffill().iloc[-1]
        r = (end_px / px.loc[t, top] - 1).fillna(0.0)
        w = pd.Series(1.0 / len(top), index=top)
        turn = (w.sub(prev_w, fill_value=0).abs().sum())
        gross = float((w * r).sum())
        out.append(dict(month=t1.strftime("%Y-%m"), names=len(top), gross=gross, cost=turn * COST,
                        net=gross - turn * COST, left_early=int(seg.iloc[-1].isna().sum())))
        prev_w = w * (1 + r) / (1 + gross)
    return pd.DataFrame(out)


def spy_monthly(al):
    s = fetch(al, ["SPY"], "all")
    s["date"] = pd.to_datetime(s["t"]).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    m = s.set_index("date")["c"].resample("ME").last().pct_change()
    m.index = m.index.strftime("%Y-%m")
    return m


def stats(x):
    x = x.dropna()
    if not len(x):
        return {}
    eq = (1 + x).cumprod()
    return dict(months=len(x), mean_pct=round(100 * x.mean(), 2),
                t=round(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), 2) if len(x) > 2 else None,
                total_pct=round(100 * (eq.iloc[-1] - 1), 1), max_dd_pct=round(100 * (eq / eq.cummax() - 1).min(), 1))


def report(name, m, spy):
    m = m.set_index("month")
    m["spy"] = spy.reindex(m.index)
    m["excess"] = m["net"] - m["spy"]
    periods = [("dev 2016-12..2023-12", "2016-12", "2023-12"), ("test 2024-01..2026-11", "2024-01", "2026-11")]
    periods += [(f"{y}-{y + 1}", f"{y}-01", f"{y + 1}-12") for y in range(2017, 2026, 2)]
    for lab, a, b in periods:
        s = m[(m.index >= a) & (m.index <= b)]
        print(f"{name} | {lab} | net {stats(s['net'])} | SPY {stats(s['spy'])} | excess {stats(s['excess'])} | "
              f"avg names {round(s['names'].mean(), 1) if len(s) else ''} | left early {int(s['left_early'].sum()) if len(s) else 0}",
              flush=True)
    return m


def main():
    al = AlpacaData()
    if not al.available:
        print("no Alpaca keys")
        return
    os.makedirs("out", exist_ok=True)
    d, df_l = build(al)
    d.to_parquet("out/us_daily.parquet", index=False)
    coverage(d, df_l)
    spy = spy_monthly(al)
    full = report("ALL (delisted included)", momentum(d), spy)
    surv = report("SURVIVORS ONLY", momentum(d, survivors_only=True), spy)
    full.to_csv("out/momentum.csv")
    surv.to_csv("out/momentum_survivors.csv")


if __name__ == "__main__":
    main()
