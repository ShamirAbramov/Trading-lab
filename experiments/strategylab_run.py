"""Strategy lab, full research run on the free Hugging Face minute data (one Actions job, nothing stored in the repo).

Owner's spec 14.12.2026 (docs/ENGINE_UPGRADE.md). Data: syncster-data/historical-market-data, 1-minute bars,
the dataset's SP500 + NAS100 + MID_CAP + SMALL_CAP lists (current members only = survivorship bias, flatters longs).
Period: warm-up from 2022-10, DEVELOPMENT 2023-01-01..2025-06-30 (walk-forward by quarter inside it),
INDEPENDENT HOLD-OUT 2025-07-01..2026-10-23 (rules frozen before it is read; printed last).
Per stock-day, point in time: price >= $5 (previous close), 20-day average dollar volume >= $20M, >= 90% real minutes,
SPY and QQQ data present. Every strategy of tradinglab/strategylab/strategies.py, 6 entry methods (with a 2R exit) and
12 exit methods (with the breakout entry); fills at the next minute's open + 0.05%, stop first, 15:55 exit,
round-trip fees 0.15% on top of slippage (sensitivity 0 / 0.3%).
Sections printed as JSON lines starting with 'SL ' so they survive if the job is cut short."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

# Importing research helpers must not invoke a network installer.
if __name__ == "__main__" and not os.environ.get("SL_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.strategylab import data as sdata  # noqa: E402
from tradinglab.strategylab import execution as ex  # noqa: E402
from tradinglab.strategylab import features as feat  # noqa: E402
from tradinglab.strategylab import models  # noqa: E402
from tradinglab.strategylab import phase as ph  # noqa: E402
from tradinglab.strategylab import portfolio as pf  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402
from tradinglab.strategylab import strategies as st  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp("2022-10-01", tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
DEV_FROM, HOLD_FROM = np.datetime64("2023-01-01"), np.datetime64("2025-07-01")
BUDGET_MIN = float(os.environ.get("SL_BUDGET_MIN", "85"))
MAX_SYMS = int(os.environ.get("SL_MAX_SYMS", "0") or 0)
EXITS = list(ex.EXITS)
ENTRIES = [e for e in ex.ENTRIES if e != "break"]
SIDS = [s["id"] for s in st.SPECS]
T0 = time.time()
G = {}


def out(tag, obj):
    print("SL " + json.dumps({"tag": tag, "data": obj}, default=lambda x: None if x is None else float(x)
                             if isinstance(x, (np.floating, np.integer)) else str(x)), flush=True)


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def load(sym):
    raw = get(f"{BASE}data/stocks/1m/{sym[0] if sym[0].isalpha() else '0-9'}/{sym}.parquet")
    df = pd.read_parquet(io.BytesIO(raw))  # retain symbol/ticker/padding for validation
    df["ts"] = sdata.research_timestamps(df["ts"])
    df = df[(df["ts"] >= START) & (df["ts"] < END)]
    if len(df) < 5000:
        return None
    return sdata.from_dataframe(sym, df)


class _B:
    __slots__ = ("time", "open", "high", "low", "close", "volume")

    def __init__(self, o, h, l, c, v):
        self.time, self.open, self.high, self.low, self.close, self.volume = None, o, h, l, c, v


def a_signals(f, d_idx):
    """Account A = the live opening-momentum rules unchanged (opening.py / audit stage 3): $5-100 open, gap >= 3%,
    first-candle RVOL >= 2, setups orb5/gapgo/pullback/vwap from missed.signals, SPY & QQQ above VWAP and the
    stock stronger than QQQ at the signal candle, fill before 11:30, risk 0.3-6%, 2R, one per stock-day."""
    from tradinglab.missed import signals
    v0 = f["V5"][:, 0]
    base = feat.prior_mean(np.where(f["opening_ok"], v0, np.nan), 14, 5)
    rv0 = np.divide(v0, base, out=np.full(len(base), np.nan), where=np.isfinite(base) & (base > 0))
    rows = []
    for d in d_idx:
        o = f["open"][d]
        if not (5 <= o <= 100) or not (f["gap"][d] >= 0.03) or not (rv0[d] >= 2):
            continue
        bars = [_B(f["O5"][d, j], f["H5"][d, j], f["L5"][d, j], f["C5"][d, j], f["V5"][d, j]) for j in range(78)]
        sig = dict(signals(bars))
        pmh = f["pm_high"][d]
        if np.isfinite(pmh):
            for j in range(6):
                if bars[j].high > pmh and (j or bars[0].open <= pmh):
                    sig["gapgo"] = (j, max(pmh, bars[j].open), min(b.low for b in bars[:j + 1]))
                    break
        best = None
        for name, (i, _lvl, stop) in sig.items():
            if 5 * (i + 1) >= 120:
                continue
            if not (f["spy_above"][d, i] == 1 and f["qqq_above"][d, i] == 1):
                continue
            if not (f["ret_open"][d, i] > f["qqq_ret"][d, i]):
                continue
            if best is None or i < best[0]:
                best = (i, stop, name)
        if best:
            rows.append((d, 5 * best[0] + 4, best[1], best[2]))
    return rows


def bucket(x, edges):
    return np.where(np.isfinite(x), np.digitize(x, edges), -1)


def worker(sym):
    try:
        sd = load(sym)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err=str(e)[:80])
    if sd is None:
        return dict(sym=sym, err="no data")
    splits = sd.splits
    sd = sd.raw or sd
    spy, qqq = G["SPY"], G["QQQ"]
    f = feat.build(sd, spy, qqq)
    D = sd.n
    days_i = sd.dates.astype("int64")
    q_prev = np.concatenate([[0.0], sd.quality[:-1]])           # previous day: today's share is known only at the close
    from tradinglab.core.calendar import session
    calendar_days = sd.dates.astype("datetime64[D]").tolist()
    full_session = np.array([session(day) is not None and
                             (session(day)[1] - session(day)[0]).total_seconds() == 390 * 60
                             for day in calendar_days], dtype=bool)
    q_prev[~sdata.consecutive(sd)] = 0
    elig = (full_session & f["opening_ok"] & (q_prev >= 0.9) & (np.nan_to_num(f["pc"]) >= 5) & (np.nan_to_num(f["adv20"]) >= 20e6)
            & np.isfinite(f["atr_d"]) & np.isfinite(f["atr5"]) & (sd.dates >= DEV_FROM)
            & np.isfinite(f["spy_ret"][:, 0]) & np.isfinite(f["qqq_ret"][:, 0]))
    res = dict(sym=sym, elig_days=int(elig.sum()), splits=splits, unresolved={})
    if not elig.any():
        return res
    m1 = st.minute_arrays(sd, f)
    P = ph.classify(f)
    sigs = st.run_all(f, m1)
    # ---- trades table: one row per (strategy, signal)
    cols = {k: [] for k in ("d", "sid", "side", "sig", "level", "stop")}
    for k, sid in enumerate(SIDS):
        s = sigs[sid]
        w = np.where((s["sig"] >= 0) & elig & np.isfinite(s["stop"]) & np.isfinite(s["level"]))[0]
        cols["d"].append(w)
        cols["sid"].append(np.full(len(w), k))
        cols["side"].append(np.full(len(w), st.BY_ID[sid]["side"]))
        cols["sig"].append(s["sig"][w])
        cols["level"].append(np.asarray(s["level"])[w] if np.ndim(s["level"]) else np.full(len(w), s["level"]))
        cols["stop"].append(np.asarray(s["stop"])[w])
    arows = a_signals(f, np.where(elig)[0])
    if arows:
        cols["d"].append(np.array([r[0] for r in arows]))
        cols["sid"].append(np.full(len(arows), -1))
        cols["side"].append(np.ones(len(arows), int))
        cols["sig"].append(np.array([r[1] for r in arows]))
        cols["level"].append(np.array([f["O5"][r[0], 0] for r in arows]))
        cols["stop"].append(np.array([r[2] for r in arows], dtype=float))
    T = {k: np.concatenate(v) if v else np.array([]) for k, v in cols.items()}
    n = len(T["d"])
    if n:
        d, sig, side = T["d"].astype(int), T["sig"].astype(int), T["side"].astype(int)
        lv_s, sp_s = side * T["level"], side * T["stop"]
        g = ex.gather(m1, f, d, side)
        fill_b = ex.entry_fill(g, sig, lv_s, sp_s, "break")
        resist = np.full(n, np.nan)
        cand = np.stack([f["pdh"][d], f["pm_high"][d], f["h20"][d], f["h52"][d]], 1)
        e0 = m1["O"][d, np.minimum(fill_b, 389)]
        cand = np.where(cand > e0[:, None], cand, np.nan)
        resist = np.where(side > 0, np.nanmin(np.where(np.isfinite(cand), cand, np.inf), axis=1), np.nan)
        resist = np.where(np.isfinite(resist), resist, np.nan)
        R = dict(sym=np.full(n, sym), day=days_i[d], sid=T["sid"].astype(np.int16), side=side.astype(np.int8),
                 sig=sig.astype(np.int16))
        for xn in EXITS:
            valid_fill = np.where(f["resist_ok"][d], fill_b, -1) if xn == "resist" else fill_b
            r = ex.simulate(g, valid_fill, sp_s, lv_s, xn, resist_s=resist)
            res["unresolved"]["break:" + xn] = int(np.sum(r["reason"] == "unresolved"))
            R["ret_" + xn] = r["ret"].astype(np.float32)
            R["xm_" + xn] = r["exit_min"].astype(np.int16)
            if xn == "fixed2r":
                R["risk_b"] = r["risk"].astype(np.float32)
                R["fill_b"] = r["fill_min"].astype(np.int16)
                R["mfe"] = r["mfe"].astype(np.float32)
                R["mae"] = r["mae"].astype(np.float32)
                R["why"] = r["reason"].astype("U14")
        for en in ENTRIES:
            fl = ex.entry_fill(g, sig, lv_s, sp_s, en)
            r = ex.simulate(g, fl, sp_s, lv_s, "fixed2r")
            res["unresolved"][en + ":fixed2r"] = int(np.sum(r["reason"] == "unresolved"))
            R["ret_e_" + en] = r["ret"].astype(np.float32)
            R["risk_e_" + en] = r["risk"].astype(np.float32)
            R["fill_e_" + en] = r["fill_min"].astype(np.int16)
            R["xm_e_" + en] = r["exit_min"].astype(np.int16)
        # context at the signal (last fully closed 5m bar; minute data for VWAP)
        jc = np.maximum((sig + 1) // 5 - 1, 0)
        early = (sig + 1) // 5 - 1 < 0
        c1, vw1 = m1["C"][d, sig], f["vwap1"][d, sig]
        nanif = lambda a: np.where(early, np.nan, a)  # noqa: E731
        R.update(gap=f["gap"][d].astype(np.float32), pc=f["pc"][d].astype(np.float32),
                 adv=(f["adv20"][d] / 1e6).astype(np.float32),
                 atr_pct=(f["atr_d"][d] / f["pc"][d]).astype(np.float32),
                 rvol_cum=nanif(f["rvol_cum"][d, jc]).astype(np.float32),
                 rvol_bar=nanif(f["rvol_bar"][d, jc]).astype(np.float32),
                 z=nanif(f["z_move"][d, jc]).astype(np.float32),
                 above_vwap=((side * c1) > (side * vw1)).astype(np.int8),
                 spy_above=np.nan_to_num(nanif(f["spy_above"][d, jc]), nan=-1).astype(np.int8),
                 qqq_above=np.nan_to_num(nanif(f["qqq_above"][d, jc]), nan=-1).astype(np.int8),
                 spy_trend=np.nan_to_num(f["spy_trend"][d], nan=0).astype(np.int8),
                 spy_rv=f["spy_rv20"][d].astype(np.float32),
                 rs=nanif(f["rs"][d, jc]).astype(np.float32),
                 day_ret=(c1 / f["pc"][d] - 1).astype(np.float32),
                 phase=np.where(early, 0, P[d, jc]).astype(np.int8))
        a_names = {r[0]: r[3] for r in arows}
        R["a_setup"] = np.array([a_names.get(x, "") if s_ < 0 else "" for x, s_ in zip(d, T["sid"])], dtype="U9")
        res["trades"] = R
    # ---- move-phase study: join at the first bar of each state (long), next minute open; to +30 min and to 15:55
    agg = {}
    ed = np.where(elig)[0]
    executable = np.isfinite(m1["V"]) & (m1["V"] > 0)
    for k in range(2, 11):
        hit = (P[ed] == k)
        hit[:, 71:] = False
        has = hit.any(1)
        dd = ed[has]
        j = hit[has].argmax(1)
        fm = 5 * j + 5
        ok = executable[dd, fm] & executable[dd, np.minimum(fm + 29, ex.EOD)] & executable[dd, ex.EOD]
        dd, fm = dd[ok], fm[ok]
        e = m1["O"][dd, fm] * (1 + ex.SLIP)
        x30 = m1["C"][dd, np.minimum(fm + 29, ex.EOD)] * (1 - ex.SLIP)
        xe = m1["C"][dd, ex.EOD] * (1 - ex.SLIP)
        per = np.where(sd.dates[dd] >= HOLD_FROM, "hold", "dev")
        for p_ in ("dev", "hold"):
            w = per == p_
            r30 = x30[w] / e[w] - 1 - ex.FEE_RT
            re_ = xe[w] / e[w] - 1 - ex.FEE_RT
            agg[(k, p_)] = (int(w.sum()), float(r30.sum()), float((r30 ** 2).sum()), float((r30 > 0).sum()),
                            float(re_.sum()), float((re_ ** 2).sum()), float((re_ > 0).sum()))
    res["phase"] = agg
    # ---- precursors of big moves: sampled bars, label = max high in the next 60 min >= +3%
    import zlib
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    samp = ed[rng.random(len(ed)) < 0.04]
    if len(samp):
        js = np.arange(3, 64, 3)
        dd = np.repeat(samp, len(js))
        jj = np.tile(js, len(samp))
        # A 60-minute training label requires every minute in the sampled window.
        complete = executable.reshape(sd.n, 78, 5).all(axis=2)
        ok = np.lib.stride_tricks.sliding_window_view(complete, 13, axis=1)[dd, jj].all(axis=1)
        dd, jj = dd[ok], jj[ok]
        fwdmax = np.array([f["H5"][a, b + 1:b + 13].max() for a, b in zip(dd, jj)])
        c = f["C5"][dd, jj]
        res["prec"] = dict(
            day=days_i[dd], up=(fwdmax / c - 1 >= 0.03).astype(np.int8),
            fwd60=(f["C5"][dd, jj + 12] / c - 1).astype(np.float32),
            rvol_bar=f["rvol_bar"][dd, jj].astype(np.float32), rvol_cum=f["rvol_cum"][dd, jj].astype(np.float32),
            z=f["z_move"][dd, jj].astype(np.float32),
            comp=((f["rng12_hi"][dd, jj] - f["rng12_lo"][dd, jj]) / f["atr5"][dd]).astype(np.float32),
            rs=f["rs"][dd, jj].astype(np.float32),
            dist_hod=((f["hod"][dd, jj] - c) / f["atr5"][dd]).astype(np.float32),
            slope=((c - f["C5"][dd, np.maximum(jj - 6, 0)]) / f["atr5"][dd]).astype(np.float32),
            ext=((c - f["vwap5"][dd, jj]) / f["atr5"][dd]).astype(np.float32),
            minute=(5 * jj + 5).astype(np.int16), gap=f["gap"][dd].astype(np.float32),
            day_ret=(c / f["pc"][dd] - 1).astype(np.float32), pc=f["pc"][dd].astype(np.float32),
            atr_pct=(f["atr_d"][dd] / f["pc"][dd]).astype(np.float32), phase=P[dd, jj].astype(np.int8))
    # ---- debrief of big intraday movers (>= +6% open->high, high after 10:00)
    O0 = f["open"]
    hod_i = f["H5"].argmax(1)
    gain = f["H5"].max(1) / O0 - 1
    mv = ed[(gain[ed] >= 0.06) & (hod_i[ed] >= 6)]
    rows = []
    for dd in mv:
        half = O0[dd] + 0.5 * (f["H5"][dd].max() - O0[dd])
        th = int(np.argmax(f["H5"][dd] >= half)) * 5 + 5
        on = {}
        for k in (2, 3, 4):
            w = np.where(P[dd] == k)[0]
            on[k] = int(w[0] * 5 + 5) if len(w) else -1
        first_sig, first_id = 10 ** 6, ""
        for sid in SIDS:
            if st.BY_ID[sid]["side"] > 0 and sigs[sid]["sig"][dd] >= 0 and sigs[sid]["sig"][dd] + 1 < first_sig:
                first_sig, first_id = int(sigs[sid]["sig"][dd] + 1), sid
        rows.append((sym, str(sd.dates[dd]), float(f["gap"][dd]), float(gain[dd]), float(f["pc"][dd]), th,
                     on[2], on[3], on[4], first_sig if first_id else -1, first_id))
    res["movers"] = rows
    return res


def init(spy, qqq):
    G["SPY"], G["QQQ"] = spy, qqq


def universe():
    import csv
    rows = []
    for gname in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{gname}.csv").decode())))
        h = [c.lower() for c in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    return sorted(set(rows) - {"SPY", "QQQ"})


# ------------------------------------------------------------------ analysis
def R_of(df, ret_col, risk_col, fee=ex.FEE_RT):
    return (df[ret_col].astype(float) - fee) / (df[risk_col].astype(float) + fee)


def configs():
    cf = [("b", x) for x in EXITS] + [("e", e) for e in ENTRIES]
    return cf


def cfg_cols(c):
    kind, name = c
    if kind == "b":
        return "ret_" + name, "risk_b", "fill_b", "xm_" + name
    return "ret_e_" + name, "risk_e_" + name, "fill_e_" + name, "xm_e_" + name


def strat_table(df, label):
    rows = []
    for k, sid in enumerate(SIDS):
        s = df[df.sid == k]
        for c in configs():
            rc, kc, _, _ = cfg_cols(c)
            x = s[np.isfinite(s[rc]) & np.isfinite(s[kc])]
            if len(x) < 30:
                continue
            Rv = R_of(x, rc, kc).to_numpy()
            sm = stats.summary(Rv, x.day.to_numpy(), x[rc].to_numpy(), iters=600)
            sm.update(strategy=sid, config=f"{c[0]}:{c[1]}", fee0=float(R_of(x, rc, kc, 0.0).mean()),
                      fee30=float(R_of(x, rc, kc, 0.003).mean()),
                      h1=float(Rv[x.day.to_numpy() < np.median(x.day.to_numpy())].mean()),
                      h2=float(Rv[x.day.to_numpy() >= np.median(x.day.to_numpy())].mean()))
            rows.append(sm)
    if rows:
        adj = stats.holm([r["p"] for r in rows])
        fdr = stats.bh([r["p"] for r in rows])
        for r, a, b in zip(rows, adj, fdr):
            r["p_holm"], r["p_fdr"] = round(a, 4), round(b, 4)
    out(label, dict(n_configs=len(rows), rows=rows))
    return rows


def ctx_frame(df):
    c = pd.DataFrame(index=df.index)
    c["mkt"] = df.spy_above.astype(int).astype(str)
    c["qqq"] = df.qqq_above.astype(int).astype(str)
    c["trend"] = df.spy_trend.astype(int).astype(str)
    c["volreg"] = bucket(df.spy_rv.to_numpy(), [0.12, 0.2]).astype(str)
    c["tbin"] = bucket(df.sig.to_numpy().astype(float), [30, 120, 240]).astype(str)
    c["gapbin"] = bucket(df.gap.to_numpy(), [-0.02, 0.02, 0.05]).astype(str)
    c["rvbin"] = bucket(df.rvol_cum.to_numpy(), [1, 2, 4]).astype(str)
    c["liq"] = bucket(df.adv.to_numpy(), [50, 200]).astype(str)
    c["atrb"] = bucket(df.atr_pct.to_numpy(), [0.025, 0.045]).astype(str)
    c["phase"] = df.phase.astype(int).astype(str)
    c["pxb"] = bucket(df.pc.to_numpy(), [20, 100]).astype(str)
    c["vw"] = df.above_vwap.astype(int).astype(str)
    c["sid"] = df.sid.astype(int).astype(str)
    return c


CTX = ["mkt", "qqq", "trend", "volreg", "tbin", "gapbin", "rvbin", "liq", "atrb", "phase", "pxb", "vw"]


def pick_static(train):
    """B: per strategy the best config on the training window (n >= 150), kept only if its expectancy after
    fees is > 0.05R with one-sided bootstrap p < 0.05. Returns {sid: config}."""
    chosen = {}
    for k in range(len(SIDS)):
        s = train[train.sid == k]
        best = None
        for c in configs():
            rc, kc, _, _ = cfg_cols(c)
            x = s[np.isfinite(s[rc]) & np.isfinite(s[kc])]
            if len(x) < 150:
                continue
            Rv = R_of(x, rc, kc).to_numpy()
            m = Rv.mean()
            if m <= 0.05:
                continue
            dist = stats.day_bootstrap(Rv, x.day.to_numpy(), 400)
            p = (np.sum(dist <= 0) + 1) / (len(dist) + 1)
            if p < 0.05 and (best is None or m > best[1]):
                best = (c, m)
        if best:
            chosen[k] = best[0]
    return chosen


def trades_for(df, chosen):
    parts = []
    for k, c in chosen.items():
        rc, kc, fc, xc = cfg_cols(c)
        x = df[(df.sid == k) & np.isfinite(df[rc]) & np.isfinite(df[kc])]
        parts.append(pd.DataFrame(dict(day=x.day, sym=x.sym, fill=x[fc].astype(int), xm=x[xc].astype(int),
                                       ret=x[rc].astype(float), risk=x[kc].astype(float), sid=k,
                                       cfg=f"{c[0]}:{c[1]}"), index=x.index))
    return pd.concat(parts) if parts else pd.DataFrame(columns=["day", "sym", "fill", "xm", "ret", "risk", "sid", "cfg"])


def account(tr, days):
    if len(tr) == 0:
        return dict(trades=0, net_return_pct=0.0, note="no trades")
    r = pf.run(tr.day.to_numpy(), tr.sym.to_numpy(), tr.fill.to_numpy(), tr.xm.to_numpy(), tr.ret.to_numpy(),
               tr.risk.to_numpy(), all_days=days)
    r.pop("_daily", None)
    r.pop("_days", None)
    return r


def wf_accounts(df, splits, label):
    """Walk-forward: for each (train_end, test_start, test_end) fit on trades before train_end, trade the test."""
    acc = {k: [] for k in "ABCDE"}
    picks = []
    for tr_end, te_s, te_e in splits:
        train = df[(df.day < tr_end)]
        test = df[(df.day >= te_s) & (df.day < te_e)]
        # A: existing rules, every signal
        a = test[(test.sid == -1) & np.isfinite(test.ret_fixed2r) & (test.risk_b >= 0.003) & (test.risk_b <= 0.06)]
        acc["A"].append(pd.DataFrame(dict(day=a.day, sym=a.sym, fill=a.fill_b.astype(int), xm=a.xm_fixed2r.astype(int),
                                          ret=a.ret_fixed2r.astype(float), risk=a.risk_b.astype(float), sid=-1, cfg="A")))
        # E: everything on (breakout entry, 2R) = "always on" reference
        acc["E"].append(trades_for(test[test.sid >= 0], {k: ("b", "fixed2r") for k in range(len(SIDS))}))
        chosen = pick_static(train[train.sid >= 0])
        picks.append(dict(test_from=str(np.datetime64(int(te_s), "D")), chosen={SIDS[k]: f"{c[0]}:{c[1]}" for k, c in chosen.items()}))
        b = trades_for(test, chosen)
        acc["B"].append(b)
        # C: B gated by a pooled ridge model of R on context + strategy (trained on the training window)
        trb = train[train.sid >= 0]
        trb = trb[np.isfinite(trb.ret_fixed2r) & np.isfinite(trb.risk_b)]
        if len(trb) > 400000:
            trb = trb.sample(400000, random_state=1)
        if len(b) and len(trb) > 2000:
            oh = models.OneHot(CTX + ["sid"]).fit(ctx_frame(trb))
            w = models.ridge(oh.transform(ctx_frame(trb)), R_of(trb, "ret_fixed2r", "risk_b").to_numpy())
            pred = oh.transform(ctx_frame(test.loc[b.index])) @ w
            acc["C"].append(b[pred > 0])
        # D: per strategy and exit a context model; per signal take the exit with the highest prediction if > 0.1R
        dparts = []
        for k in range(len(SIDS)):
            trk = train[(train.sid == k)]
            tek = test[(test.sid == k)]
            if len(trk) < 400 or len(tek) == 0:
                continue
            oh = models.OneHot(CTX).fit(ctx_frame(trk))
            Xtr, Xte = oh.transform(ctx_frame(trk)), oh.transform(ctx_frame(tek))
            preds = []
            for xn in EXITS:
                ok = np.isfinite(trk["ret_" + xn]) & np.isfinite(trk.risk_b)
                if ok.sum() < 300:
                    preds.append(np.full(len(tek), -9.0))
                    continue
                w = models.ridge(Xtr[ok.to_numpy()], R_of(trk[ok], "ret_" + xn, "risk_b").to_numpy())
                preds.append(Xte @ w)
            P = np.vstack(preds)
            bi = P.argmax(0)
            best = P.max(0)
            take = best > 0.1
            for i in np.where(take)[0]:
                row = tek.iloc[i]
                xn = EXITS[bi[i]]
                if not (np.isfinite(row["ret_" + xn]) and np.isfinite(row.risk_b)):
                    continue
                dparts.append(dict(day=row.day, sym=row.sym, fill=int(row.fill_b), xm=int(row["xm_" + xn]),
                                   ret=float(row["ret_" + xn]), risk=float(row.risk_b), sid=k, cfg="b:" + xn))
        if dparts:
            acc["D"].append(pd.DataFrame(dparts))
    days = np.unique(df[(df.day >= splits[0][1]) & (df.day < splits[-1][2])].day)
    res = {}
    for k, parts in acc.items():
        tr = pd.concat(parts) if parts else pd.DataFrame()
        res[k] = account(tr, days)
        if len(tr):
            Rv = ((tr.ret - ex.FEE_RT) / (tr.risk + ex.FEE_RT)).to_numpy()
            res[k]["all_signals"] = stats.summary(Rv, tr.day.to_numpy(), iters=600)
            res[k]["by_strategy"] = {("A" if s_ < 0 else SIDS[s_]): round(float(((g.ret - ex.FEE_RT) / (g.risk + ex.FEE_RT)).mean()), 4)
                                     for s_, g in tr.groupby("sid")}
            res[k]["n_by_strategy"] = {("A" if s_ < 0 else SIDS[s_]): int(len(g)) for s_, g in tr.groupby("sid")}
    out(label, dict(accounts=res, picks=picks))
    return res


def best_config(train_k, min_n=150):
    best = None
    for c in configs():
        rc, kc, _, _ = cfg_cols(c)
        x = train_k[np.isfinite(train_k[rc]) & np.isfinite(train_k[kc])]
        if len(x) < min_n:
            continue
        m = float(R_of(x, rc, kc).mean())
        if best is None or m > best[1]:
            best = (c, m)
    return best[0] if best else None


def strategy_wf(df, splits, label):
    """Per strategy: in each walk-forward step pick its best configuration on the training window only (no
    significance filter), trade the next window. Pooled out-of-sample result per strategy, FDR across strategies.
    This is what the lifecycle registry's historical gate reads."""
    rows = {}
    for k, sid in enumerate(SIDS):
        parts, cfgs = [], []
        for tr_end, te_s, te_e in splits:
            c = best_config(df[(df.sid == k) & (df.day < tr_end)])
            if c is None:
                continue
            cfgs.append(f"{c[0]}:{c[1]}")
            rc, kc, _, _ = cfg_cols(c)
            x = df[(df.sid == k) & (df.day >= te_s) & (df.day < te_e)]
            x = x[np.isfinite(x[rc]) & np.isfinite(x[kc])]
            parts.append(pd.DataFrame(dict(day=x.day, ret=x[rc].astype(float), risk=x[kc].astype(float))))
        if not parts:
            continue
        t = pd.concat(parts)
        if len(t) < 30:
            continue
        Rv = ((t.ret - ex.FEE_RT) / (t.risk + ex.FEE_RT)).to_numpy()
        sm = stats.summary(Rv, t.day.to_numpy(), t.ret.to_numpy(), iters=1000)
        med = np.median(t.day.to_numpy())
        sm.update(fee30=round(float(((t.ret - 0.003) / (t.risk + 0.003)).mean()), 4),
                  h1=round(float(Rv[t.day.to_numpy() < med].mean()), 4),
                  h2=round(float(Rv[t.day.to_numpy() >= med].mean()), 4),
                  configs=sorted(set(cfgs)), last_config=cfgs[-1] if cfgs else "")
        rows[sid] = sm
    if rows:
        ks = list(rows)
        for k_, a, b in zip(ks, stats.holm([rows[k]["p"] for k in ks]), stats.bh([rows[k]["p"] for k in ks])):
            rows[k_]["p_holm"], rows[k_]["p_fdr"] = round(a, 4), round(b, 4)
    out(label, rows)
    return rows


FILTERS = {
    "rvol_1_5": lambda x: x.rvol_cum >= 1.5,
    "vwap_side": lambda x: x.above_vwap == 1,
    "spy_with_trade": lambda x: np.where(x.side > 0, x.spy_above == 1, x.spy_above == 0),
    "price_ge_10": lambda x: x.pc >= 10,
    "price_le_100": lambda x: x.pc <= 100,
    "atr_2_8pct": lambda x: (x.atr_pct >= 0.02) & (x.atr_pct <= 0.08),
    "liq_ge_50m": lambda x: x.adv >= 50,
    "first_2h": lambda x: x.sig < 120,
    "gap_ge_2pct": lambda x: np.abs(x.gap) >= 0.02,
    "rs_with_trade": lambda x: np.where(x.side > 0, x.rs > 0, x.rs < 0),
}


def filter_study(dev):
    rows = []
    base = dev[(dev.sid >= 0) & np.isfinite(dev.ret_fixed2r) & np.isfinite(dev.risk_b)].copy()
    base["R"] = R_of(base, "ret_fixed2r", "risk_b")
    for name, fn in FILTERS.items():
        m = np.asarray(fn(base), dtype=bool)
        # missing input -> fails the filter (never counted as passed), reported separately
        miss = base[["rvol_cum", "rs"]].isna().any(axis=1).to_numpy() if name in ("rvol_1_5", "rs_with_trade") else np.zeros(len(base), bool)
        per = []
        for k in range(len(SIDS)):
            sel = (base.sid == k).to_numpy()
            a, b = base.R[sel & m], base.R[sel & ~m]
            if len(a) >= 50 and len(b) >= 50:
                per.append(dict(strategy=SIDS[k], pass_n=int(len(a)), pass_r=round(float(a.mean()), 4),
                                fail_n=int(len(b)), fail_r=round(float(b.mean()), 4)))
        diff = [p["pass_r"] - p["fail_r"] for p in per]
        da, db = base[m], base[~m]
        dist_a = stats.day_bootstrap(da.R.to_numpy(), da.day.to_numpy(), 500)
        dist_b = stats.day_bootstrap(db.R.to_numpy(), db.day.to_numpy(), 500)
        dd = dist_a - dist_b
        rows.append(dict(filter=name, pass_n=int(m.sum()), fail_n=int((~m).sum()), missing_n=int(miss.sum()),
                         pass_r=round(float(da.R.mean()), 4), fail_r=round(float(db.R.mean()), 4),
                         diff_ci=[round(float(np.percentile(dd, 2.5)), 4), round(float(np.percentile(dd, 97.5)), 4)],
                         strategies_helped=int(sum(1 for x in diff if x > 0)), strategies_tested=len(diff), per=per))
    out("filters_dev", rows)


def exit_study(df, label):
    """Owner 14.12: hold toward the target and keep moving the stop up. Every exit method on the opening-range
    entries, all signals and the 'stocks in play' subset (gap >= 2%, first 2 hours), per period."""
    rows = []
    for sid in ("orb1", "orb5", "orb15", "gap_go", "hod_break", "first_pullback"):
        k = SIDS.index(sid)
        base = df[df.sid == k]
        for sub, m in (("all", np.ones(len(base), bool)),
                       ("in_play", ((np.abs(base.gap) >= 0.02) & (base.sig < 120)).to_numpy())):
            x = base[m]
            for xn in EXITS:
                y = x[np.isfinite(x["ret_" + xn]) & np.isfinite(x.risk_b)]
                if len(y) < 30:
                    continue
                Rv = R_of(y, "ret_" + xn, "risk_b").to_numpy()
                rows.append(dict(strategy=sid, subset=sub, exit=xn, n=int(len(y)), exp_r=round(float(Rv.mean()), 4),
                                 ret_pct=round(float(100 * (y["ret_" + xn] - ex.FEE_RT).mean()), 4),
                                 win=round(float((Rv > 0).mean()), 3),
                                 hold_min=round(float((y["xm_" + xn] - y.fill_b).mean()), 1)))
    out(label, rows)


def main():
    syms = universe()
    if MAX_SYMS:
        syms = syms[:MAX_SYMS]
    spy, qqq = load("SPY"), load("QQQ")
    out("start", dict(universe=len(syms), spy_days=spy.n, qqq_days=qqq.n, strategies=SIDS, exits=EXITS,
                      entries=ENTRIES, fee_rt=ex.FEE_RT, slip=ex.SLIP))
    trades, phase_agg, prec, movers, errs, elig = [], {}, [], [], 0, 0
    from collections import Counter
    unresolved = Counter()
    with ProcessPoolExecutor(4, initializer=init, initargs=(spy, qqq)) as pool:
        futs = {}
        it = iter(syms)
        for _ in range(12):
            s = next(it, None)
            if s:
                futs[pool.submit(worker, s)] = s
        done_n = 0
        stop_submit = False
        while futs:
            from concurrent.futures import FIRST_COMPLETED, wait
            dn, _ = wait(list(futs), return_when=FIRST_COMPLETED)
            for fu in dn:
                futs.pop(fu)
                try:
                    r = fu.result()
                except Exception as e:  # noqa: BLE001
                    errs += 1
                    print("worker error", str(e)[:200], flush=True)
                    r = {}
                done_n += 1
                if r.get("err"):
                    errs += 1
                elig += r.get("elig_days", 0)
                unresolved.update(r.get("unresolved") or {})
                if "trades" in r:
                    trades.append(pd.DataFrame(r["trades"]))
                for k, v in (r.get("phase") or {}).items():
                    a = phase_agg.get(k, (0,) * 7)
                    phase_agg[k] = tuple(x + y for x, y in zip(a, v))
                if "prec" in r:
                    prec.append(pd.DataFrame(r["prec"]))
                movers += r.get("movers", [])
                if (time.time() - T0) / 60 > BUDGET_MIN:
                    stop_submit = True
                if not stop_submit:
                    s = next(it, None)
                    if s:
                        futs[pool.submit(worker, s)] = s
                if done_n % 200 == 0:
                    print(f"progress {done_n}/{len(syms)} min {(time.time() - T0) / 60:.1f}", flush=True)
    out("unresolved", dict(by_config=dict(unresolved), note="Overlapping exit/entry configurations; not unique trades"))
    if not trades:
        out("loaded", dict(stocks_done=done_n, errors=errs, eligible_stock_days=elig, signals=0,
                           stopped_early=stop_submit))
        return
    df = pd.concat(trades, ignore_index=True)
    out("loaded", dict(stocks_done=done_n, errors=errs, eligible_stock_days=elig, signals=len(df),
                       minutes=round((time.time() - T0) / 60, 1), stopped_early=stop_submit,
                       by_strategy={("A" if k < 0 else SIDS[k]): int(v) for k, v in df.sid.value_counts().items()}))
    dev = df[(df.day >= DEV_FROM.astype("int64")) & (df.day < HOLD_FROM.astype("int64"))]
    hold = df[df.day >= HOLD_FROM.astype("int64")]
    # 1. phase study
    rows = []
    for (k, p_), v in sorted(phase_agg.items()):
        n, s30, q30, w30, se, qe, we = v
        if n:
            rows.append(dict(state=k, period=p_, n=n, ret30_pct=round(100 * s30 / n, 4), win30=round(w30 / n, 3),
                             se30_pct=round(100 * np.sqrt(max(q30 / n - (s30 / n) ** 2, 0) / n), 4),
                             ret_eod_pct=round(100 * se / n, 4), win_eod=round(we / n, 3),
                             se_eod_pct=round(100 * np.sqrt(max(qe / n - (se / n) ** 2, 0) / n), 4)))
    out("phase", rows)
    # 2. strategies x configs on development data
    strat_table(dev, "strategies_dev")
    # 3. filters
    filter_study(dev)
    # 4. phase x strategy (break, 2R) on dev
    x = dev[(dev.sid >= 0) & np.isfinite(dev.ret_fixed2r) & np.isfinite(dev.risk_b)].copy()
    x["R"] = R_of(x, "ret_fixed2r", "risk_b")
    out("strategy_by_phase_dev", x.groupby(["sid", "phase"]).R.agg(["count", "mean"]).reset_index().assign(
        strategy=lambda t: [SIDS[i] for i in t.sid]).drop(columns="sid").round(4).to_dict("records"))
    out("strategy_by_hour_dev", x.assign(h=(x.sig // 60)).groupby(["sid", "h"]).R.agg(["count", "mean"]).reset_index()
        .assign(strategy=lambda t: [SIDS[i] for i in t.sid]).drop(columns="sid").round(4).to_dict("records"))
    out("strategy_by_market_dev", x.groupby(["sid", "spy_trend", "spy_above"]).R.agg(["count", "mean"]).reset_index()
        .assign(strategy=lambda t: [SIDS[i] for i in t.sid]).drop(columns="sid").round(4).to_dict("records"))
    # 5. precursors
    if prec:
        pr = pd.concat(prec, ignore_index=True)
        pd_dev = pr[pr.day < HOLD_FROM.astype("int64")]
        pd_hold = pr[pr.day >= HOLD_FROM.astype("int64")]
        if pd_dev.empty or pd_hold.empty:
            out("precursors", dict(status="insufficient_complete_windows", rows_dev=len(pd_dev), rows_hold=len(pd_hold)))
        else:
            lift = {}
            base_rate = float(pd_dev.up.mean())
            for c in ("rvol_bar", "rvol_cum", "z", "comp", "rs", "dist_hod", "slope", "ext", "minute", "gap", "day_ret",
                      "pc", "atr_pct", "phase"):
                v = pd_dev[c].astype(float)
                ok = np.isfinite(v)
                if c == "phase":
                    g = pd_dev[ok].groupby(v[ok].astype(int))
                else:
                    q = pd.qcut(v[ok], 10, duplicates="drop")
                    g = pd_dev[ok].groupby(q, observed=True)
                lift[c] = [dict(bin=str(i), n=int(len(gg)), p_up=round(float(gg.up.mean()), 4),
                                fwd60_pct=round(float(100 * gg.fwd60.mean()), 4)) for i, gg in g]
            feats = ["rvol_bar", "rvol_cum", "z", "comp", "rs", "dist_hod", "slope", "ext", "minute", "gap", "day_ret",
                     "atr_pct"]

            def X(dfx):
                M = np.column_stack([np.clip(np.nan_to_num(dfx[c].astype(float).to_numpy()), -50, 50) for c in feats])
                M = np.column_stack([M, np.log(np.clip(dfx.pc.astype(float).to_numpy(), 1, 5000))])
                return M
            Xd, Xh = X(pd_dev), X(pd_hold)
            mu, sdv = Xd.mean(0), Xd.std(0) + 1e-9
            Xd, Xh = (Xd - mu) / sdv, (Xh - mu) / sdv
            Xd, Xh = np.column_stack([np.ones(len(Xd)), Xd]), np.column_stack([np.ones(len(Xh)), Xh])
            w = models.logistic(Xd, pd_dev.up.to_numpy().astype(float))
            sh = Xh @ w
            top = sh >= np.percentile(sh, 90)
            out("precursors", dict(base_rate_dev=round(base_rate, 4), rows_dev=len(pd_dev), rows_hold=len(pd_hold),
                                   lift_dev=lift, weights=dict(zip(["const"] + feats + ["log_price"], np.round(w, 4).tolist())),
                                   auc_hold=round(models.auc(sh, pd_hold.up.to_numpy()), 4),
                                   hold_top10_p_up=round(float(pd_hold.up[top].mean()), 4),
                                   hold_base_p_up=round(float(pd_hold.up.mean()), 4),
                                   hold_top10_fwd60_pct=round(float(100 * pd_hold.fwd60[top].mean()), 4),
                                   hold_base_fwd60_pct=round(float(100 * pd_hold.fwd60.mean()), 4)))
    # 6. movers debrief
    mv = pd.DataFrame(movers, columns=["sym", "date", "gap", "gain", "pc", "t_half", "on2", "on3", "on4", "first_sig",
                                       "first_id"])
    if len(mv):
        caught = mv.first_sig.between(0, 10 ** 5) & (mv.first_sig < mv.t_half)
        out("movers", dict(n=len(mv), share_signal_before_half=round(float(caught.mean()), 4),
                           share_any_signal=round(float((mv.first_sig >= 0).mean()), 4),
                           share_unusual_before_half=round(float(((mv.on2 >= 0) & (mv.on2 < mv.t_half)).mean()), 4),
                           share_price_over_100=round(float((mv.pc > 100).mean()), 4),
                           share_gap_under_2=round(float((mv.gap < 0.02).mean()), 4),
                           median_t_half=float(mv.t_half.median()),
                           first_strategy=mv[caught].first_id.value_counts().head(10).to_dict()))
    # 7. accounts A-E walk-forward on development quarters, then the hold-out once
    q = [np.datetime64(x) for x in ("2023-07-01", "2023-10-01", "2024-01-01", "2024-04-01", "2024-07-01",
                                     "2024-10-01", "2025-01-01", "2025-04-01", "2025-07-01")]
    splits = [(a.astype("int64"), a.astype("int64"), b.astype("int64")) for a, b in zip(q[:-1], q[1:])]
    exit_study(dev, "exits_dev")
    exit_study(df[df.day >= HOLD_FROM.astype("int64")], "exits_holdout")
    strategy_wf(dev, splits, "strategy_wf_dev")
    wf_accounts(dev, splits, "accounts_dev_walkforward")
    strat_table(hold, "strategies_holdout")
    hsplit = [(HOLD_FROM.astype("int64"), HOLD_FROM.astype("int64"), np.datetime64("2026-10-24").astype("int64"))]
    strategy_wf(df, hsplit, "strategy_holdout")
    wf_accounts(df, [(HOLD_FROM.astype("int64"), HOLD_FROM.astype("int64"), np.datetime64("2026-10-24").astype("int64"))],
                "accounts_holdout")
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
