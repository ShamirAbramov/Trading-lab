"""Post-earnings swing for 5-10% (ChatGPT's proposed experiment, collab issue 1, 15.12.2026; owner's swing request).
Events: SEC EDGAR 8-K Item 2.02 acceptance times (tradinglab/replay/sec_events.py, unchanged from the replay thread).
Daily bars from the Hugging Face minute data. Universe: SP500 + NAS100 + MID_CAP + SMALL_CAP current members.

PRE-REGISTERED (15.12.2026 ~02:40 UTC, before any result is read; nothing tuned):
- Reaction day R = the first FULL session after the acceptance time (accepted before the open -> that day; during
  the session or after the close -> the next session). Reaction = stock return on R minus SPY's (close R-1 -> close R).
- Entry at the OPEN of R+1, fixed hold of 5 sessions, exit at the close of R+5 (no stop, no target: ChatGPT's design).
  Also measured, separately from the realized return: whether the high reached +5% / +10% over the entry at any time
  in the 5 sessions (the 'target hit' a 5%/10% target order would have needed).
- Buckets of the reaction (fixed, not fitted): <= -5%, -5..-2%, -2..+2%, +2..+5%, >= +5%. Long in every bucket
  (measuring the drift's direction); the candidate rules are 'long >= +5%' and 'long +2..+5%'.
- Controls on stock-days with NO 8-K 2.02 within 5 sessions either side: (A) same reaction bucket (a big move
  without earnings), (B) matched on dollar-volume decile x volatility (ATR%) decile, any reaction, sampled 3 per event.
- Universe on R: close >= $5, 20-day average dollar volume >= $5M (looser than intraday work: PEAD is said to be
  stronger in less liquid names; liquidity deciles are reported so the cost question is visible).
- Costs round trip 0.10 / 0.25 / 0.50%, main 0.25%. Returns also in excess of SPY over the same 5 sessions.
- Periods: DEV 2022-10..2025-06, TEST 2025-07..2026-10 (the replay thread's split). Week-block bootstrap,
  one-sided p, Holm over the 2 candidate rules x {vs zero, vs control A, vs control B}.
Prints 'PE {json}'. The SEC contact address comes only from the SEC_CONTACT_EMAIL secret and is never printed."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor

for _a in sys.argv[1:]:
    if "=" in _a:
        os.environ[_a.split("=", 1)[0]] = _a.split("=", 1)[1]
if not os.environ.get("PE_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.replay import sec_events as se  # noqa: E402
from tradinglab.strategylab import data as sdata  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp("2022-08-01", tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
FROM, SPLIT = np.datetime64("2022-10-01"), np.datetime64("2025-07-01")
HOLD = 5
EDGES = (-0.05, -0.02, 0.02, 0.05)
BUCKETS = ("le_-5", "-5_-2", "-2_+2", "+2_+5", "ge_+5")
COSTS = (0.0010, 0.0025, 0.0050)
MAIN = 0.0025
MAX_SYMS = int(os.environ.get("PE_MAX_SYMS", "0") or 0)
T0 = time.time()
G = {}


def out(tag, obj):
    print("PE " + json.dumps({"tag": tag, "data": obj},
                             default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)), flush=True)


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}), timeout=300) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def daily(sym):
    raw = get(f"{BASE}data/stocks/1m/{sym[0] if sym[0].isalpha() else '0-9'}/{sym}.parquet")
    df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df[(df["ts"] >= START) & (df["ts"] < END)]
    if len(df) < 20000:
        return None
    sd = sdata.from_dataframe(sym, df)
    ok = sd.quality >= 0.5
    return dict(d=sd.dates[ok], o=sd.O[ok, 0], h=np.nanmax(sd.H[ok], 1), l=np.nanmin(sd.L[ok], 1), c=sd.C[ok, -1],
                v=np.nansum(sd.V[ok], 1))


def universe():
    import csv
    rows = []
    for g in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{g}.csv").decode())))
        h = [x.lower() for x in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    s = sorted(set(rows) - {"SPY", "QQQ"})
    return s[:MAX_SYMS] if MAX_SYMS else s


def init(spy):
    G["SPY"] = spy


def bucket(x):
    return BUCKETS[int(np.searchsorted(EDGES, x, side="right"))]


def worker(args):
    sym, accepts = args
    try:
        b = daily(sym)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err=str(e)[:80])
    if b is None or len(b["c"]) < 60:
        return dict(sym=sym, err="no data")
    spy = G["SPY"]
    d, o, h, c, v = b["d"], b["o"], b["h"], b["c"], b["v"]
    si = np.searchsorted(spy["d"], d)
    ok_s = (si < len(spy["d"])) & (spy["d"][np.minimum(si, len(spy["d"]) - 1)] == d)
    sc = np.where(ok_s, spy["c"][np.minimum(si, len(spy["d"]) - 1)], np.nan)
    so = np.where(ok_s, spy["o"][np.minimum(si, len(spy["d"]) - 1)], np.nan)
    n = len(c)
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.fmax(h - b["l"], np.fmax(np.abs(h - pc), np.abs(b["l"] - pc)))
    atrp = pd.Series(tr / c).rolling(14, min_periods=14).mean().to_numpy()
    dv20 = pd.Series(c * v).rolling(20, min_periods=20).mean().to_numpy()
    spc = np.concatenate([[np.nan], sc[:-1]])
    react = (c / pc - 1) - (sc / spc - 1)
    # reaction days from acceptance times (ET datetimes)
    rday = np.zeros(n, bool)
    near = np.zeros(n, bool)
    for a in accepts:
        day = np.datetime64(a.date())
        m = a.hour * 60 + a.minute - 570
        i = int(np.searchsorted(d, day)) if m < 0 else int(np.searchsorted(d, day, side="right"))
        if 0 < i < n:
            rday[i] = True
            near[max(0, i - 5):min(n, i + 6)] = True
    rows = []
    for i in range(1, n - HOLD - 1):
        if d[i] < FROM or not (c[i] >= 5 and dv20[i] >= 5e6 and np.isfinite(react[i]) and np.isfinite(atrp[i])):
            continue
        is_ev = bool(rday[i])
        if not is_ev and near[i]:
            continue
        if not is_ev and abs(react[i]) < 0.02 and (zlib.crc32(f"{sym}{i}".encode()) % 40):   # thin out quiet control days (2.5%)
            continue
        e, x = o[i + 1], c[i + HOLD]
        if not (np.isfinite(e) and e > 0 and np.isfinite(x)):
            continue
        mx = np.nanmax(h[i + 1:i + HOLD + 1])
        spy_ret = sc[i + HOLD] / so[i + 1] - 1 if np.isfinite(so[i + 1]) and np.isfinite(sc[i + HOLD]) else np.nan
        rows.append((sym, int(d[i].astype("int64")), int(is_ev), float(react[i]), float(x / e - 1),
                     float(spy_ret), int(mx >= e * 1.05), int(mx >= e * 1.10), float(dv20[i]), float(atrp[i]),
                     int(not is_ev and abs(react[i]) < 0.02)))
    return dict(sym=sym, rows=rows, events=int(rday.sum()))


def week_boot(x, wk, iters=2000, seed=7):
    u, inv = np.unique(wk, return_inverse=True)
    s, n = np.bincount(inv, weights=x), np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(u), size=(iters, len(u)))
    return s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)


def summ(g, cost, ctl=None):
    if len(g) < 20:
        return dict(n=int(len(g)))
    net = g["ret"].to_numpy() - cost
    wk = g["week"].to_numpy()
    dist = week_boot(net, wk)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    exc = (g["ret"] - g["spy"]).to_numpy()
    r = dict(n=int(len(g)), weeks=int(len(np.unique(wk))), avg_net_pct=round(100 * float(net.mean()), 3),
             ci_pct=[round(100 * float(lo), 3), round(100 * float(hi), 3)], p=float((np.sum(dist <= 0) + 1) / (len(dist) + 1)),
             win=round(float((net > 0).mean()), 3), avg_excess_spy_pct=round(100 * float(np.nanmean(exc)), 3),
             hit5=round(float(g["hit5"].mean()), 3), hit10=round(float(g["hit10"].mean()), 3))
    if ctl is not None and len(ctl) >= 20:
        cn = ctl["ret"].to_numpy() - cost
        cd = week_boot(cn, ctl["week"].to_numpy(), seed=11)
        r["control_avg_net_pct"] = round(100 * float(cn.mean()), 3)
        r["control_hit5"] = round(float(ctl["hit5"].mean()), 3)
        r["p_vs_control"] = float((np.sum(dist - cd <= 0) + 1) / (len(dist) + 1))
    return r


def main():
    out("preregistered", dict(hold=HOLD, buckets=BUCKETS, costs=COSTS, main=MAIN, dev="2022-10..2025-06",
                              test="2025-07..2026-10", rules=["long ge_+5", "long +2_+5"]))
    syms = universe()
    tmap = se.ticker_map()
    raw, nocik, err = {}, [], 0
    for s in syms:
        k = tmap.get(s) or tmap.get(s.replace(".", "-"))
        if not k:
            nocik.append(s)
            continue
        try:
            raw[s] = se.releases(k, "2022-08-01")
        except Exception:  # noqa: BLE001
            err += 1
    samples = [a for v in raw.values() for a in v][:5000]
    utc = se.detect_clock(samples)
    acc = {s: [se.parse_accept(a, utc) for a in v] for s, v in raw.items()}
    out("sec", dict(symbols=len(syms), with_cik=len(raw), no_cik=len(nocik), errors=err, releases=sum(map(len, raw.values())),
                    clock_utc=utc, minutes=round((time.time() - T0) / 60, 1), stats={k: v for k, v in se.STATS.items()}))
    spy = daily("SPY")
    rows, evn, errs = [], 0, 0
    with ProcessPoolExecutor(4, initializer=init, initargs=(spy,)) as pool:
        for r in pool.map(worker, list(acc.items()), chunksize=4):
            if r.get("err"):
                errs += 1
            rows += r.get("rows", [])
            evn += r.get("events", 0)
    df = pd.DataFrame(rows, columns=["sym", "day", "event", "react", "ret", "spy", "hit5", "hit10", "dv20", "atrp", "quiet"])
    df["week"] = (df["day"] + 3) // 7
    df["period"] = np.where(df["day"].to_numpy().astype("datetime64[D]") < SPLIT, "dev", "test")
    df["bucket"] = [bucket(x) for x in df["react"]]
    df["dvq"] = pd.qcut(df["dv20"].rank(method="first"), 10, labels=False)
    df["vq"] = pd.qcut(df["atrp"].rank(method="first"), 10, labels=False)
    ev, ctl = df[df.event == 1], df[df.event == 0]
    out("data", dict(stocks_errors=errs, reaction_days=evn, event_rows=len(ev), control_rows=len(ctl),
                     by_bucket=ev.groupby("bucket").size().to_dict(), minutes=round((time.time() - T0) / 60, 1)))
    rng = np.random.default_rng(3)
    res, keys, pv = {}, [], []
    for per in ("dev", "test"):
        e_p, c_p = ev[ev.period == per], ctl[ctl.period == per]
        # control B: 3 matched non-event days per event (same dollar-volume decile and volatility decile)
        # quiet days were kept at 1 in 40, so they get weight 40 to restore the real mix of days
        pools = {k: (g.index.to_numpy(), np.where(g["quiet"].to_numpy() == 1, 40.0, 1.0))
                 for k, g in c_p.groupby(["dvq", "vq"])}
        for bk in BUCKETS:
            g = e_p[e_p.bucket == bk]
            ca = c_p[(c_p.bucket == bk) & (c_p.quiet == 0)] if bk != "-2_+2" else c_p[c_p.bucket == bk]
            pick = []
            for k in zip(g["dvq"], g["vq"]):
                pool = pools.get(k)
                if pool is not None and len(pool[0]):
                    pick += list(rng.choice(pool[0], size=min(3, len(pool[0])), replace=False, p=pool[1] / pool[1].sum()))
            cb = c_p.loc[pick]
            for cst in COSTS:
                res[(per, bk, cst, "A")] = summ(g, cst, ca)
                res[(per, bk, cst, "B")] = summ(g, cst, cb)
    for per in ("dev", "test"):
        for bk in BUCKETS:
            out("bucket", dict(period=per, bucket=bk, **{f"{100 * c:.2f}%": dict(vs_same_move_no_earnings=res[(per, bk, c, "A")],
                                                                                    vs_matched_stock_days=res[(per, bk, c, "B")])
                                                         for c in COSTS}))
    for bk in ("ge_+5", "+2_+5"):
        a, b = res[("test", bk, MAIN, "A")], res[("test", bk, MAIN, "B")]
        if a.get("n", 0) >= 20:
            keys += [f"{bk}:zero", f"{bk}:ctlA", f"{bk}:ctlB"]
            pv += [a["p"], a.get("p_vs_control", 1.0), b.get("p_vs_control", 1.0)]
    adj = dict(zip(keys, stats.holm(pv))) if pv else {}
    # liquidity: the >= +5% bucket by dollar-volume tercile (the cost question)
    liq = {}
    for per in ("dev", "test"):
        g = ev[(ev.period == per) & (ev.bucket == "ge_+5")]
        for t, gg in g.groupby(pd.qcut(g["dv20"].rank(method="first"), 3, labels=["low", "mid", "high"])):
            liq[f"{per}|{t}"] = dict(n=len(gg), avg_net_pct=round(100 * float((gg["ret"] - MAIN).mean()), 3),
                                     hit5=round(float(gg["hit5"].mean()), 3))
    out("by_liquidity_ge5", liq)
    passed = [k for k in keys if adj[k] < 0.05 and res[("test", k.split(":")[0], MAIN, "A")]["avg_net_pct"] > 0]
    out("verdict", dict(holm=adj, passed=passed,
                        rule="a rule counts only if all three (vs zero, vs control A, vs control B) pass"))
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
