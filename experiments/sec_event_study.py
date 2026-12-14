"""Items 2-8 of the 41-item list: SEC filings as point-in-time events, their price reaction, and what they add.

PRE-REGISTERED before any result was read (14.12.2026, 22:30 Israel time):
- Universe: SP500 + NAS100 members in the HuggingFace minute set (same 517 as the replay), 2023-01-02 .. 2026-10-23.
- Events: tradinglab/replay/sec_filings.py (types and thresholds fixed in its docstring). Known at EDGAR acceptance;
  acted on at the first session open after it. Form 4 trades from SEC's quarterly Insider Transactions Data Sets.
- Reaction (item 6): abnormal return = stock minus SPY, from the entry open to the close of day k, k = 1, 5, 20.
  The untradeable jump before the entry open (last close to entry open) is reported separately.
- Rules (item 7), each against a baseline WITHOUT SEC data on non-event stock-days (no event of any type within
  3 trading days), same mechanics:
    earn_gap   earnings, |entry-open gap| >= 2%: trade in the gap's direction | baseline: same on non-event gaps
    offer_short   offering: short                          | baseline: short non-event days
    unreg_short   unregistered sale (8-K 3.02): short       | baseline: short non-event days
    growth_short  share_growth: short                       | baseline: short non-event days
    ins_buy_long  insider_buy: long                         | baseline: long non-event days
    ins_sell_short insider_sell: short                      | baseline: short non-event days
  Holding 5 and 20 days. Costs 0.10 / 0.25 / 0.50% round trip, main 0.25%. Short borrow cost not modelled.
- Periods: DEV 2023-01 .. 2025-06, TEST 2025-07 .. 2026-10 (the replay's split). A rule counts only if its TEST net
  return and its TEST edge over the baseline are both positive at 0.25% with Holm-adjusted p < 0.05 over the 12 rule
  x holding combinations (week-block bootstrap, one-sided).
- Item 8: request counts, retries, failures, bytes, coverage and missing data are reported.
Prints 'SE {json}'. Contact address only from the SEC_CONTACT_EMAIL secret; never printed."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.replay import sec_events as se  # noqa: E402
from tradinglab.replay import sec_filings as sf  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp("2022-09-01", tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
FROM = np.datetime64("2023-01-01")
HOLD = np.datetime64("2025-07-01")
KS = (1, 5, 20)
HOLDS = (5, 20)
COSTS = (0.001, 0.0025, 0.005)
GAP = 0.02
QUARTERS = [f"{y}q{q}" for y in range(2022, 2027) for q in range(1, 5)
            if (y, q) >= (2022, 4) and (y, q) <= (2026, 3)]
INSIDER = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip"
T0 = time.time()


def out(tag, obj):
    def conv(x):
        if isinstance(x, np.floating):
            return None if not np.isfinite(x) else round(float(x), 5)
        if isinstance(x, np.integer):
            return int(x)
        return str(x)
    print("SE " + json.dumps(dict(tag=tag, data=obj), default=conv), flush=True)


def hf(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}),
                                        timeout=300) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def universe():
    import csv
    syms = set()
    for g in ("SP500", "NAS100"):
        r = list(csv.reader(io.StringIO(hf(f"{BASE}groups/{g}.csv").decode())))
        h = [c.lower() for c in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        syms |= {x[col].strip().upper() for x in r[1:] if x and x[col].strip()}
    return sorted(syms - {"SPY", "QQQ"})


def daily(sym):
    """Daily open (first minute) and close (last minute) from the minute file, regular session only."""
    try:
        raw = hf(f"{BASE}data/stocks/1m/{sym[0] if sym[0].isalpha() else '0-9'}/{sym}.parquet")
    except Exception:
        return sym, None
    df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "close"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df[(df["ts"] >= START) & (df["ts"] < END)]
    et = df["ts"].dt.tz_convert("America/New_York")
    m = et.dt.hour * 60 + et.dt.minute
    df = df[(m >= 570) & (m < 960)]
    if len(df) < 5000:
        return sym, None
    g = df.groupby(et[df.index].dt.date)
    d = pd.DataFrame(dict(o=g["open"].first(), c=g["close"].last()))
    return sym, (np.array(d.index, dtype="datetime64[D]"), d["o"].to_numpy(float), d["c"].to_numpy(float))


def week_boot(vals, weeks, n=4000, seed=7):
    """Mean, 95% CI and one-sided p (mean <= 0) by resampling whole weeks."""
    vals = np.asarray(vals, float)
    if len(vals) < 10:
        return dict(n=len(vals), mean=float(np.mean(vals)) if len(vals) else None)
    wk = pd.Series(vals).groupby(np.asarray(weeks)).agg(["sum", "count"])
    s, c = wk["sum"].to_numpy(), wk["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    bm = s[idx].sum(1) / c[idx].sum(1)
    return dict(n=len(vals), weeks=len(s), mean=float(vals.mean()), ci=[float(np.quantile(bm, .025)),
                float(np.quantile(bm, .975))], p=float((bm <= 0).mean()))


def holm(ps):
    order = np.argsort(ps)
    adj, m, run = np.empty(len(ps)), len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


if __name__ == "__main__":
    syms = universe()
    tmap = se.ticker_map()
    cik = {s: tmap.get(s) or tmap.get(s.replace(".", "-")) for s in syms}
    events, acc_map, cov = [], {}, dict(symbols=len(syms), no_cik=[s for s in syms if not cik[s]], subs_err=0,
                                         facts_missing=0, rows=0)
    for s in syms:
        if not cik[s]:
            continue
        try:
            rows = se.all_rows(cik[s], "2022-09-01")
        except Exception:  # noqa: BLE001
            cov["subs_err"] += 1
            continue
        cov["rows"] += len(rows)
        acc = {r["acc"]: r["accept"] for r in rows}
        acc_map[cik[s]] = (s, acc)
        for r in rows:
            for t in sf.classify(r["form"], r["items"]):
                events.append((s, t, r["accept"], None))
        try:
            facts = se._get(se.FACTS.format(cik=cik[s]))
            for a, g in sf.share_growth_events(facts, acc):
                events.append((s, "share_growth", a, g))
        except Exception:  # noqa: BLE001
            cov["facts_missing"] += 1
    out("sec_pass1", dict(seconds=round(time.time() - T0), events=len(events), stats=dict(se.STATS), **{
        k: (len(v) if isinstance(v, list) else v) for k, v in cov.items()}))
    ins = dict(quarters=0, failed=[], accessions=0, matched=0)
    for q in QUARTERS:
        try:
            trades = sf.insider_trades(se._get(INSIDER.format(q=q), raw_bytes=True))
        except Exception as e:  # noqa: BLE001
            ins["failed"].append(f"{q}:{type(e).__name__}")
            continue
        ins["quarters"] += 1
        ins["accessions"] += len(trades)
        by_issuer = {}
        for a, t in trades.items():
            try:
                by_issuer.setdefault(int(t["cik"] or 0), {})[a] = t
            except ValueError:
                pass
        for c, tr in by_issuer.items():
            if c in acc_map:
                s, acc = acc_map[c]
                ins["matched"] += sum(1 for a in tr if a in acc)
                for t, a, usd in sf.insider_events(tr, acc):
                    events.append((s, t, a, usd))
    out("insider", ins)
    utc = se.detect_clock([a for (_, t, a, _) in events if t == "earnings"][:400])
    # prices
    with ProcessPoolExecutor(4) as pool:
        px = dict(pool.map(daily, syms + ["SPY"], chunksize=4))
    spy = px.pop("SPY")
    sd_, so, sc = spy
    spy_ix = {d: i for i, d in enumerate(sd_)}
    out("prices", dict(loaded=sum(v is not None for v in px.values()), seconds=round(time.time() - T0)))
    # events -> entry rows
    ev_days = {}
    rec = []
    for s, t, a, x in events:
        if px.get(s) is None or not a:
            continue
        dates, o, c = px[s]
        i = sf.entry_index(se.parse_accept(a, utc), dates)
        if i < 1 or i >= len(dates) or dates[i] < FROM:
            continue
        ev_days.setdefault(s, set()).add(i)
        rec.append((s, t, i))
    cnt = {}
    for s, t, i in rec:
        y = str(px[s][0][i])[:4]
        cnt.setdefault(t, {}).setdefault(y, 0)
        cnt[t][y] += 1
    out("events_by_year", cnt)                                    # item 5

    def rets(s, i, k):
        dates, o, c = px[s]
        r = sf.window_return(o, c, i, k)
        j = spy_ix.get(dates[i])
        rs = sf.window_return(so, sc, j, k) if j is not None else float("nan")
        gap = o[i] / c[i - 1] - 1 if c[i - 1] > 0 else float("nan")
        return r, rs, gap

    rows = []
    for s, t, i in rec:
        dates = px[s][0]
        row = dict(t=t, period="dev" if dates[i] < HOLD else "test", week=str(pd.Timestamp(dates[i]).to_period("W")))
        for k in KS:
            r, rs, gap = rets(s, i, k)
            row[f"r{k}"], row[f"a{k}"], row["gap"] = r, r - rs, gap
        rows.append(row)
    E = pd.DataFrame(rows)
    # baseline: non-event stock-days (no event within 3 trading days)
    base = []
    for s, v in px.items():
        if v is None:
            continue
        dates, o, c = v
        near = set()
        for i in ev_days.get(s, ()):
            near.update(range(i - 3, i + 4))
        for i in range(1, len(dates)):
            if dates[i] < FROM or i in near:
                continue
            row = dict(period="dev" if dates[i] < HOLD else "test", week=str(pd.Timestamp(dates[i]).to_period("W")))
            for k in HOLDS:
                r, rs, gap = rets(s, i, k)
                row[f"r{k}"], row[f"a{k}"], row["gap"] = r, r - rs, gap
            base.append(row)
    B = pd.DataFrame(base)
    out("sizes", dict(event_rows=len(E), baseline_rows=len(B), seconds=round(time.time() - T0)))
    # item 6: reaction by type
    react = {}
    for t, g in E.groupby("t"):
        react[t] = {}
        for per, h in g.groupby("period"):
            d = dict(jump=week_boot(h["gap"].dropna(), h.loc[h["gap"].notna(), "week"]))
            for k in KS:
                ok = h[f"a{k}"].notna()
                d[f"abn{k}"] = week_boot(h.loc[ok, f"a{k}"], h.loc[ok, "week"])
            react[t][per] = d
    out("reaction", react)
    # item 7: rules vs baseline
    RULES = dict(earn_gap=("earnings", None), offer_short=("offering", -1), unreg_short=("unregistered", -1),
                 growth_short=("share_growth", -1), ins_buy_long=("insider_buy", 1), ins_sell_short=("insider_sell", -1))
    res, ptab = [], []
    for name, (t, d) in RULES.items():
        g = E[E["t"] == t]
        for k in HOLDS:
            for per in ("dev", "test"):
                h = g[g["period"] == per]
                b = B[B["period"] == per]
                if d is None:
                    h = h[h["gap"].abs() >= GAP]
                    b = b[b["gap"].abs() >= GAP]
                    sh, sb = np.sign(h["gap"]), np.sign(b["gap"])
                else:
                    sh, sb = d, d
                rh = (sh * h[f"r{k}"]).dropna()
                rb = (sb * b[f"r{k}"]).dropna()
                for cost in COSTS:
                    netv = rh - cost
                    ev = week_boot(netv, h.loc[netv.index, "week"])
                    bl = float((rb - cost).mean()) if len(rb) else None
                    # edge: event net minus the baseline's mean net in the same week (same calendar)
                    bw = (rb - cost).groupby(b.loc[rb.index, "week"]).mean()
                    edge = netv - h.loc[netv.index, "week"].map(bw).fillna(bl if bl is not None else 0).to_numpy()
                    ed = week_boot(edge, h.loc[netv.index, "week"])
                    r = dict(rule=name, hold=k, period=per, cost=cost, net=ev, baseline_net=bl, edge=ed)
                    res.append(r)
                    if per == "test" and cost == 0.0025:
                        ptab.append((name, k, ev.get("p", 1.0), ed.get("p", 1.0), ev.get("mean"), ed.get("mean")))
    adj_n = holm(np.array([p[2] for p in ptab]))
    adj_e = holm(np.array([p[3] for p in ptab]))
    verdict = [dict(rule=p[0], hold=p[1], net=p[4], edge=p[5], p_net_holm=float(a), p_edge_holm=float(b),
                    passes=bool(p[4] and p[4] > 0 and p[5] and p[5] > 0 and a < .05 and b < .05))
               for p, a, b in zip(ptab, adj_n, adj_e)]
    out("rules", res)
    out("verdict", verdict)
    out("item8", dict(stats=dict(se.STATS), no_cik=cov["no_cik"], subs_err=cov["subs_err"],
                      facts_missing=cov["facts_missing"], insider_failed=ins["failed"], minutes=round((time.time() - T0) / 60, 1)))
