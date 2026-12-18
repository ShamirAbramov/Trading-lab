"""Strategy lab, swing families (spec section 2, 'מסחר סווינג') on daily bars built from the Hugging Face minute data
(regular session only, split back-adjusted). Same universe and survivorship caveat as strategylab_run.py.
Development 2016-01-01..2023-12-31 (walk-forward by year), INDEPENDENT HOLD-OUT 2024-01-01..2026-10-23.
Point in time: a signal on day d uses closes up to d; the fill is day d+1's open + 0.05%; a gap through the stop
fills at the open; stop first; round-trip fees 0.15% + slippage. Price >= $5 and 20-day dollar volume >= $20M.

Strategies (long):
  sw_high52     close > previous 252-day high, volume >= 1.5x 50-day average; stop 2 ATR14 under entry
  sw_momentum   20-day return >= 15%, close > previous 20-day high, close > SMA50; stop 2 ATR14
  sw_pullback   close > SMA200, SMA50 rising over 10 days, 3 down closes in a row, close >= SMA50; stop 2.5 ATR14
  sw_pead       earnings-like event proxy (no earnings calendar in free history): gap >= 5% and volume >= 3x the
                50-day average, close in the top half of the day's range; enter next open; stop the event-day low
  sw_pead_pb    within 10 days after such an event, 2 down closes then a close above the previous high; stop event low
  sw_vcp        ATR10 <= 0.6 ATR50, close within 5% of the 252-day high, close > previous 10-day high; stop 10-day low
  sw_rs         63-day return beats SPY's by >= 15 points, close > previous 20-day high, SPY above its SMA50
                (sector momentum needs a sector map, which the free data lacks: relative strength vs SPY instead)
Exits: x3r (3R target, 20-day time stop), trail (3 ATR chandelier from the highest close, 60-day cap),
       be2r (2R target, stop to entry after +1R, 20 days), sma20 (exit when a close is under SMA20, 60 days),
       time10 (10 trading days, stop only)."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

if not os.environ.get("SL_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.strategylab import data as sdata  # noqa: E402
from tradinglab.strategylab import features as feat  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp("2015-01-01", tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
DEV_FROM, HOLD_FROM = np.datetime64("2016-01-01"), np.datetime64("2024-01-01")
SLIP, FEE = 0.0005, 0.0015
T0 = time.time()
BUDGET_MIN = float(os.environ.get("SL_BUDGET_MIN", "95"))
SIDS = ["sw_high52", "sw_momentum", "sw_pullback", "sw_pead", "sw_pead_pb", "sw_vcp", "sw_rs"]
EXITS = ["x3r", "trail", "be2r", "sma20", "time10"]
G = {}


def out(tag, obj):
    print("SL " + json.dumps({"tag": tag, "data": obj}, default=float), flush=True)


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
    df["ts"] = sdata.research_timestamps(df["ts"])
    df = df[(df["ts"] >= START) & (df["ts"] < END)]
    if len(df) < 20000:
        return None
    sd = sdata.from_dataframe(sym, df)
    if sd is None:
        return None
    ok = sd.quality >= 0.5
    return dict(d=sd.dates[ok], o=sd.O[ok, 0], h=sd.H[ok].max(1), l=sd.L[ok].min(1), c=sd.C[ok, -1],
                v=sd.V[ok].sum(1), splits=sd.splits)


def roll(x, n, fn):
    out_ = np.full(len(x), np.nan)
    from numpy.lib.stride_tricks import sliding_window_view
    if len(x) > n:
        w = sliding_window_view(x, n)
        out_[n:] = fn(w[:-1], axis=1)          # window ending the day BEFORE (previous n days)
    return out_


def sma_incl(x, n):
    out_ = np.full(len(x), np.nan)
    if len(x) >= n:
        c = np.cumsum(np.insert(x, 0, 0))
        out_[n - 1:] = (c[n:] - c[:-n]) / n
    return out_


def signals(b, spy):
    o, h, l, c, v = b["o"], b["h"], b["l"], b["c"], b["v"]
    n = len(c)
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    atr14, atr10, atr50 = sma_incl(tr, 14), sma_incl(tr, 10), sma_incl(tr, 50)
    sma20, sma50, sma200 = sma_incl(c, 20), sma_incl(c, 50), sma_incl(c, 200)
    hi252, hi20, hi10, lo10 = roll(h, 252, np.max), roll(h, 20, np.max), roll(h, 10, np.max), roll(l, 10, np.min)
    v50 = roll(v, 50, np.mean)
    adv20 = sma_incl(c * v, 20)
    c20 = np.concatenate([[np.nan] * 20, c[:-20]]) if n > 20 else np.full(n, np.nan)
    c63 = np.concatenate([[np.nan] * 63, c[:-63]]) if n > 63 else np.full(n, np.nan)
    s50_10 = np.concatenate([[np.nan] * 10, sma50[:-10]]) if n > 10 else np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        dn = (c < pc)
        dn3 = dn & np.roll(dn, 1) & np.roll(dn, 2)
        gap = o / pc - 1
        top = (c - l) / np.where(h > l, h - l, np.nan) >= 0.5
        event = (gap >= 0.05) & (v >= 3 * v50) & top
        spy_c = spy["c"]
        sp = np.searchsorted(spy["d"], b["d"])
        sp = np.minimum(sp, len(spy_c) - 1)
        hit = spy["d"][sp] == b["d"]
        spy_r63 = np.where(hit, spy["r63"][sp], np.nan)
        spy_up = np.where(hit, spy["up"][sp], np.nan)
        r63 = c / c63 - 1
        elig = (c >= 5) & (adv20 >= 20e6) & np.isfinite(atr14)
        S = {
            "sw_high52": (c > hi252) & (v >= 1.5 * v50),
            "sw_momentum": (c / c20 - 1 >= 0.15) & (c > hi20) & (c > sma50),
            "sw_pullback": (c > sma200) & (sma50 > s50_10) & dn3 & (c >= sma50),
            "sw_pead": event,
            "sw_vcp": (atr10 <= 0.6 * atr50) & (c >= 0.95 * hi252) & (c > hi10),
            "sw_rs": (r63 - spy_r63 >= 0.15) & (c > hi20) & (spy_up == 1),
        }
        pb = np.zeros(n, bool)
        ev_low = np.full(n, np.nan)
        last_ev, ev_l = -999, np.nan
        for i in range(2, n):
            if event[i]:
                last_ev, ev_l = i, l[i]
            if 1 <= i - last_ev <= 10 and dn[i - 1] and dn[i - 2] and c[i] > h[i - 1]:
                pb[i] = True
                ev_low[i] = ev_l
        S["sw_pead_pb"] = pb
    stops = {"sw_high52": c - 2 * atr14, "sw_momentum": c - 2 * atr14, "sw_pullback": c - 2.5 * atr14,
             "sw_pead": l, "sw_pead_pb": ev_low, "sw_vcp": lo10, "sw_rs": c - 2 * atr14}
    return {k: np.where(elig & np.nan_to_num(S[k], nan=0).astype(bool))[0] for k in SIDS}, stops, dict(
        atr14=atr14, sma20=sma20)


def trade(b, i, stop, ind, exit_name):
    """Signal at close of day i; fill next open. Returns (ret, risk, hold_days) or None."""
    o, h, l, c = b["o"], b["h"], b["l"], b["c"]
    n = len(c)
    if i + 1 >= n or not np.isfinite(stop):
        return None
    e = o[i + 1] * (1 + SLIP)
    rk = e - stop
    if rk <= 0 or rk / e < 0.005 or rk / e > 0.25:
        return None
    cap = {"x3r": 20, "trail": 60, "be2r": 20, "sma20": 60, "time10": 10}[exit_name]
    tgt = e + (3 if exit_name == "x3r" else 2) * rk if exit_name in ("x3r", "be2r") else np.inf
    st = stop
    best = c[i]
    for k in range(i + 1, min(n, i + 1 + cap)):
        if k > i + 1 and o[k] <= st:
            x = o[k]
            return (x * (1 - SLIP) - e) / e, rk / e, k - i
        if l[k] <= st:
            return (st * (1 - SLIP) - e) / e, rk / e, k - i
        if h[k] >= tgt:
            return (max(tgt, o[k]) * (1 - SLIP) - e) / e, rk / e, k - i
        # end-of-day updates (known at the close of day k, used from day k+1)
        best = max(best, c[k])
        if exit_name == "trail" and np.isfinite(ind["atr14"][k]):
            st = max(st, best - 3 * ind["atr14"][k])
        if exit_name == "be2r" and h[k] >= e + rk:
            st = max(st, e)
        if exit_name == "sma20" and np.isfinite(ind["sma20"][k]) and c[k] < ind["sma20"][k] and k + 1 < n:
            return (o[k + 1] * (1 - SLIP) - e) / e, rk / e, k + 1 - i
    k = min(n - 1, i + cap)
    return (c[k] * (1 - SLIP) - e) / e, rk / e, k - i


def worker(sym):
    try:
        b = daily(sym)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err=str(e)[:80])
    if b is None or len(b["c"]) < 300:
        return dict(sym=sym, err="short")
    sig, stops, ind = signals(b, G["SPY"])
    rows = []
    for k, sid in enumerate(SIDS):
        for i in sig[sid]:
            if b["d"][i] < DEV_FROM:
                continue
            r = [trade(b, i, stops[sid][i], ind, x) for x in EXITS]
            if r[0] is None:
                continue
            rows.append((sym, int(b["d"][i].astype("int64")), k, r[0][1],
                         *[x[0] if x else np.nan for x in r], *[x[2] if x else -1 for x in r]))
    return dict(sym=sym, rows=rows, splits=b["splits"])


def init(spy):
    G["SPY"] = spy


def universe():
    import csv
    rows = []
    for gname in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{gname}.csv").decode())))
        h = [c.lower() for c in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    return sorted(set(rows) - {"SPY"})


def summarize(df, label):
    res = {}
    for k, sid in enumerate(SIDS):
        for x in EXITS:
            t = df[(df.sid == k) & np.isfinite(df["ret_" + x])]
            if len(t) < 30:
                continue
            R = ((t["ret_" + x] - FEE) / (t.risk + FEE)).to_numpy()
            s = stats.summary(R, t.day.to_numpy(), t["ret_" + x].to_numpy(), iters=800)
            s["fee30"] = round(float(((t["ret_" + x] - 0.003) / (t.risk + 0.003)).mean()), 4)
            s["avg_hold_days"] = round(float(t["hold_" + x].mean()), 1)
            yrs = pd.to_datetime(t.day, unit="D").dt.year
            s["by_year"] = {int(y): round(float(R[(yrs == y).to_numpy()].mean()), 4) for y in sorted(yrs.unique())}
            res[f"{sid}|{x}"] = s
    ks = list(res)
    if ks:
        for k_, a in zip(ks, stats.bh([res[k]["p"] for k in ks])):
            res[k_]["p_fdr"] = round(a, 4)
    out(label, res)
    return res


def wf(df, years, label):
    """Per strategy: each test year uses the exit with the best mean R on all earlier development years."""
    res = {}
    for k, sid in enumerate(SIDS):
        parts, picks = [], []
        for y in years:
            lim = np.datetime64(f"{y}-01-01").astype("int64")
            end = np.datetime64(f"{y + 1}-01-01").astype("int64")
            tr = df[(df.sid == k) & (df.day < lim)]
            best, bm = None, -9
            for x in EXITS:
                t = tr[np.isfinite(tr["ret_" + x])]
                if len(t) >= 100:
                    m = float(((t["ret_" + x] - FEE) / (t.risk + FEE)).mean())
                    if m > bm:
                        best, bm = x, m
            if not best:
                continue
            picks.append(best)
            te = df[(df.sid == k) & (df.day >= lim) & (df.day < end) & np.isfinite(df["ret_" + best])]
            parts.append(pd.DataFrame(dict(day=te.day, R=(te["ret_" + best] - FEE) / (te.risk + FEE),
                                           R30=(te["ret_" + best] - 0.003) / (te.risk + 0.003))))
        if parts:
            t = pd.concat(parts)
            if len(t) >= 30:
                s = stats.summary(t.R.to_numpy(), t.day.to_numpy(), iters=1000)
                med = np.median(t.day)
                s.update(fee30=round(float(t.R30.mean()), 4), h1=round(float(t.R[t.day < med].mean()), 4),
                         h2=round(float(t.R[t.day >= med].mean()), 4), configs=sorted(set(picks)),
                         last_config=picks[-1])
                res[sid] = s
    ks = list(res)
    if ks:
        for k_, a in zip(ks, stats.bh([res[k]["p"] for k in ks])):
            res[k_]["p_fdr"] = round(a, 4)
    out(label, res)


def main():
    syms = universe()
    if os.environ.get("SL_MAX_SYMS"):
        syms = syms[:int(os.environ["SL_MAX_SYMS"])]
    s = daily("SPY")
    c = s["c"]
    c63 = np.concatenate([[np.nan] * 63, c[:-63]])
    s["r63"] = c / c63 - 1
    s["up"] = (c > sma_incl(c, 50)).astype(float)
    out("start", dict(universe=len(syms), strategies=SIDS, exits=EXITS))
    rows, errs, done = [], 0, 0
    with ProcessPoolExecutor(4, initializer=init, initargs=(s,)) as pool:
        for r in pool.map(worker, syms, chunksize=4):
            done += 1
            if r.get("err"):
                errs += 1
            rows += r.get("rows", [])
            if done % 200 == 0:
                print(f"progress {done}/{len(syms)} min {(time.time() - T0) / 60:.1f}", flush=True)
    cols = ["sym", "day", "sid", "risk"] + ["ret_" + x for x in EXITS] + ["hold_" + x for x in EXITS]
    df = pd.DataFrame(rows, columns=cols)
    out("loaded", dict(done=done, errors=errs, signals=len(df), minutes=round((time.time() - T0) / 60, 1),
                       by_strategy={SIDS[k]: int(v) for k, v in df.sid.value_counts().items()}))
    dev = df[df.day < HOLD_FROM.astype("int64")]
    hold = df[df.day >= HOLD_FROM.astype("int64")]
    summarize(dev, "swing_dev")
    wf(dev, list(range(2018, 2024)), "swing_wf_dev")
    summarize(hold, "swing_holdout_all_exits")
    wf(df, [2024, 2025, 2026], "swing_holdout")
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
