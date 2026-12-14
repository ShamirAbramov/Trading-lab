"""Issue #5 additions to the 'Stocks in Play' 5-minute ORB replication (Zarattini, Barbon, Aziz 2024, SSRN 4729284).
The paper's rules come unchanged from tradinglab/replay/policies.py (replay thread, not edited here); the replay
thread already reported them at the paper's own costs and leverage (experiments/replay_concretum.py). This adds:

  (1) Trading-Lab's orb5 and Trading-Lab execution/exits on the IDENTICAL selected stock-days (top 20 by opening
      relative volume): the paper's signal filled our way (next minute open after the level trades, 0.05% slippage
      per side), two stops (10% ATR14 as in the paper, or the far end of the first 5-minute candle) and our exits;
      plus our own orb5 rule (long only, 5-minute range, close above range and VWAP) on the same stock-days.
  (2) A round-trip cost grid: 0.10%, 0.25%, 0.50% of the position, applied to every configuration.
  (3) A 20,000-shekel cash account with Trading-Lab's caps: 0.5% risk per trade, at most 3 open positions,
      at most 50% of equity in one position, no leverage, positions taken in the order they fill.
  (4) Week-block bootstrap confidence intervals (resampling whole weeks) and Holm / Benjamini-Hochberg adjusted
      p-values over every configuration tested.

PRE-DECLARED (14.12.2026, before any result of this script is read):
- Stock-days: the paper's eligibility and top-20 cut, exactly as policies.orb_sip_candidates gives them.
- Periods: DEV 2023-01-01..2024-04-30 (overlaps the paper's own sample), TEST 2024-05-01..2026-10-23 (after
  publication). The TEST period is NOT pristine: the replay thread has already read paper-rule results on it.
  A prospective paper-trading period (the live forward record) is the only clean test left.
- Our exit is chosen on DEV only (highest mean R at 0.25% round-trip cost, at least 300 trades) and then read on TEST.
- Main cost for decisions: 0.25% round trip. Main statistic: mean R per trade, week-block 95% CI, one-sided p.
- A configuration 'passes' only if TEST mean R > 0 with Holm-adjusted p < 0.05 at 0.25% cost.
ADDED 14.12.2026 21:30 UTC (owner: "פריצה בחצי שעה הראשונה ולא דק 5"), declared before any 30-minute result is read:
  the same rules with a 30-minute opening range, on the SAME top-20 stock-days (selection by the paper's 5-minute
  relative volume, so the two are compared on identical stocks). Direction = the first 30-minute candle; entry = a stop
  at its high/low from 10:00; stop 10% ATR14 or the far end of the 30-minute range; same exits, costs, periods, account
  and pass rule; our orb30 rule (long only, close above the 30-minute range and VWAP). Holm/BH run over all 40 configs.
Data: Hugging Face syncster 1-minute bars (current index members only = survivorship bias; volume understated in
2022-2024 for many names). Prints 'SIP {json}'."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

for _a in sys.argv[1:]:
    if "=" in _a:
        os.environ[_a.split("=", 1)[0]] = _a.split("=", 1)[1]
if not os.environ.get("SIP_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.replay import policies  # noqa: E402
from tradinglab.strategylab import data as sdata  # noqa: E402
from tradinglab.strategylab import execution as ex  # noqa: E402
from tradinglab.strategylab import features as feat  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402
from tradinglab.strategylab import strategies as st  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp("2022-10-01", tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
FROM = np.datetime64("2023-01-01")
PUB = np.datetime64("2024-05-01")
MAX_SYMS = int(os.environ.get("SIP_MAX_SYMS", "0") or 0)
BUDGET_MIN = float(os.environ.get("SIP_BUDGET_MIN", "105"))
WORKERS = int(os.environ.get("SIP_WORKERS", "4"))
COSTS = (0.0010, 0.0025, 0.0050)
MAIN_COST = 0.0025
GROSS_ADD = 2 * ex.SLIP          # our simulator's returns include slippage; added back to get a gross return
ex.EXITS["eod"] = dict(he="סטופ בלבד, יציאה בסוף היום (כמו במאמר)")   # runtime only: no target, no trailing
XS = ("eod", "fixed2r", "trail", "hold_strong", "step", "partial_step")
T0 = time.time()
G = {}


def out(tag, obj):
    print("SIP " + json.dumps({"tag": tag, "data": obj},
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


def load(sym):
    raw = get(f"{BASE}data/stocks/1m/{sym[0] if sym[0].isalpha() else '0-9'}/{sym}.parquet")
    df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df[(df["ts"] >= START) & (df["ts"] < END)]
    return None if len(df) < 5000 else sdata.from_dataframe(sym, df)


def universe():
    import csv
    rows = []
    for g in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{g}.csv").decode())))
        h = [c.lower() for c in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    s = sorted(set(rows) - {"SPY", "QQQ"})
    return s[:MAX_SYMS] if MAX_SYMS else s


def init(spy, qqq):
    G["SPY"], G["QQQ"] = spy, qqq


def worker(sym):
    try:
        sd = load(sym)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err=str(e)[:80])
    if sd is None:
        return dict(sym=sym, err="no data")
    c = policies.orb_sip_candidates(sd)
    days = np.where(c["elig"] & (sd.dates >= FROM))[0]
    if not len(days):
        return dict(sym=sym, rows=None)
    f = feat.build(sd, G["SPY"], G["QQQ"])
    m1 = st.minute_arrays(sd, f)
    R = dict(day=sd.dates[days].astype("int64"), side=c["side"][days].astype(np.int8),
             rvol=c["rvol"][days].astype(np.float32))
    # paper rules exactly (gross, before costs): worst and best case for a stop touched in the entry minute
    pa = [policies.orb_sip_trade(sd, int(d), int(c["side"][d]), float(c["level"][d]), float(c["atr"][d])) for d in days]
    pn = [policies.orb_sip_trade(sd, int(d), int(c["side"][d]), float(c["level"][d]), float(c["atr"][d]),
                                 same_minute="next") for d in days]
    R["p_ret"] = np.array([x["ret"] for x in pa], np.float32)
    R["p_risk"] = np.array([x["risk"] for x in pa], np.float32)
    R["p_fill"] = np.array([x["fill"] for x in pa], np.int16)
    R["p_exit"] = np.array([x["exit"] for x in pa], np.int16)
    R["pn_ret"] = np.array([x["ret"] for x in pn], np.float32)
    R["pn_risk"] = np.array([x["risk"] for x in pn], np.float32)
    # the paper's signal, Trading-Lab execution: fill at the open of the minute after the level trades
    side = c["side"][days].astype(int)
    pf = np.array([x["fill"] for x in pa])
    fill = np.where((pf >= 0) & (pf + 1 <= ex.LAST_FILL), pf + 1, -1)
    lv = c["level"][days]
    g = ex.gather(m1, f, days, side)
    e0 = sd.O[days, np.clip(fill, 0, 389)]
    stops = dict(atr10=e0 - side * 0.1 * c["atr"][days],
                 rng=np.where(side > 0, np.nanmin(sd.L[days, :5], 1), np.nanmax(sd.H[days, :5], 1)))
    for sn, sp in stops.items():
        for xn in XS:
            r = ex.simulate(g, fill, side * sp, side * lv, xn)
            k = f"t_{sn}_{xn}"
            R[k + "_ret"] = (r["ret"] + GROSS_ADD).astype(np.float32)
            R[k + "_risk"] = r["risk"].astype(np.float32)
            R[k + "_fill"] = r["fill_min"].astype(np.int16)
            R[k + "_exit"] = r["exit_min"].astype(np.int16)
    # our own orb5 rule (long only) on the same stock-days
    s = st.run_all(f, m1, ["orb5"])["orb5"]
    sig = np.asarray(s["sig"])[days]
    ok = (sig >= 0) & np.isfinite(np.asarray(s["stop"])[days])
    d2 = days[ok]
    if len(d2):
        one = np.ones(len(d2), int)
        g2 = ex.gather(m1, f, d2, one)
        lv2, sp2 = np.asarray(s["level"])[d2], np.asarray(s["stop"])[d2]
        fl2 = ex.entry_fill(g2, sig[ok], lv2, sp2, "break")
    for xn in XS:
        k = f"o_{xn}"
        for suf, dt in (("_ret", np.float32), ("_risk", np.float32), ("_fill", np.int16), ("_exit", np.int16)):
            R[k + suf] = np.full(len(days), np.nan if dt == np.float32 else -1, dt)
        if len(d2):
            r = ex.simulate(g2, fl2, sp2, lv2, xn)
            R[k + "_ret"][ok] = r["ret"] + GROSS_ADD
            R[k + "_risk"][ok] = r["risk"]
            R[k + "_fill"][ok] = r["fill_min"]
            R[k + "_exit"][ok] = r["exit_min"]
    add_k(R, sd, f, m1, c, days, 30)
    R["sym"] = np.full(len(days), sym)
    return dict(sym=sym, rows=R)


def orb_k_trade(sd, d, side, level, atr, k, same_minute="worst"):
    """policies.orb_sip_trade with a k-minute opening range: stop-entry from minute k, stop 10% ATR14, exit at the close."""
    O, H, L, C = sd.O[d], sd.H[d], sd.L[d], sd.C[d]
    s = side
    for t in range(k, 390):
        if not ((H[t] >= level) if s > 0 else (L[t] <= level)):
            continue
        entry = max(O[t], level) if s > 0 else min(O[t], level)
        stop = entry - s * 0.1 * atr
        for u in range(t if same_minute == "worst" else t + 1, 390):
            if (L[u] <= stop) if s > 0 else (H[u] >= stop):
                px = (min(O[u], stop) if s > 0 else max(O[u], stop)) if u > t else stop
                return dict(ret=s * (px - entry) / entry, risk=0.1 * atr / entry, fill=t, exit=u)
        return dict(ret=s * (C[389] - entry) / entry, risk=0.1 * atr / entry, fill=t, exit=389)
    return dict(ret=np.nan, risk=np.nan, fill=-1, exit=-1)


def add_k(R, sd, f, m1, c, days, k):
    """k-minute opening-range variants on the same stock-days; columns prefixed with k (e.g. p30, t30_rng_eod, o30_eod)."""
    o0, ck = sd.O[days, 0], sd.C[days, k - 1]
    side = np.where(ck > o0, 1, np.where(ck < o0, -1, 0)).astype(int)
    hk, lk = np.nanmax(sd.H[days, :k], 1), np.nanmin(sd.L[days, :k], 1)
    lv = np.where(side > 0, hk, lk)
    atr = c["atr"][days]
    nan = dict(ret=np.nan, risk=np.nan, fill=-1, exit=-1)
    pa = [orb_k_trade(sd, int(d), int(s), float(l), float(a), k) if s else nan for d, s, l, a in zip(days, side, lv, atr)]
    pn = [orb_k_trade(sd, int(d), int(s), float(l), float(a), k, "next") if s else nan for d, s, l, a in zip(days, side, lv, atr)]
    P = f"p{k}"
    R[P + "_ret"] = np.array([x["ret"] for x in pa], np.float32)
    R[P + "_risk"] = np.array([x["risk"] for x in pa], np.float32)
    R[P + "_fill"] = np.array([x["fill"] for x in pa], np.int16)
    R[P + "_exit"] = np.array([x["exit"] for x in pa], np.int16)
    R[P + "n_ret"] = np.array([x["ret"] for x in pn], np.float32)
    R[P + "n_risk"] = np.array([x["risk"] for x in pn], np.float32)
    R[P + "n_fill"], R[P + "n_exit"] = R[P + "_fill"], R[P + "_exit"]
    pf_ = np.array([x["fill"] for x in pa])
    fill = np.where((pf_ >= 0) & (pf_ + 1 <= ex.LAST_FILL), pf_ + 1, -1)
    sgn = np.where(side == 0, 1, side)
    g = ex.gather(m1, f, days, sgn)
    e0 = sd.O[days, np.clip(fill, 0, 389)]
    stops = dict(atr10=e0 - sgn * 0.1 * atr, rng=np.where(sgn > 0, lk, hk))
    for sn, sp in stops.items():
        for xn in XS:
            r = ex.simulate(g, fill, sgn * sp, sgn * lv, xn)
            kk = f"t{k}_{sn}_{xn}"
            R[kk + "_ret"] = (r["ret"] + GROSS_ADD).astype(np.float32)
            R[kk + "_risk"] = r["risk"].astype(np.float32)
            R[kk + "_fill"] = r["fill_min"].astype(np.int16)
            R[kk + "_exit"] = r["exit_min"].astype(np.int16)
    so = st.orb(k)(f, m1)
    sig = np.asarray(so["sig"])[days]
    ok = (sig >= 0) & np.isfinite(np.asarray(so["stop"])[days])
    d2 = days[ok]
    if len(d2):
        g2 = ex.gather(m1, f, d2, np.ones(len(d2), int))
        lv2, sp2 = np.asarray(so["level"])[d2], np.asarray(so["stop"])[d2]
        fl2 = ex.entry_fill(g2, sig[ok], lv2, sp2, "break")
    for xn in XS:
        kk = f"o{k}_{xn}"
        for suf, dt in (("_ret", np.float32), ("_risk", np.float32), ("_fill", np.int16), ("_exit", np.int16)):
            R[kk + suf] = np.full(len(days), np.nan if dt == np.float32 else -1, dt)
        if len(d2):
            r = ex.simulate(g2, fl2, sp2, lv2, xn)
            R[kk + "_ret"][ok] = r["ret"] + GROSS_ADD
            R[kk + "_risk"][ok] = r["risk"]
            R[kk + "_fill"][ok] = r["fill_min"]
            R[kk + "_exit"][ok] = r["exit_min"]


# ------------------------------------------------------------------ analysis
def sd_unit():
    return "datetime64[%s]" % np.datetime_data(G.get("unit", np.dtype("datetime64[D]")))[0]


def configs():
    cf = [("paper_rules", "p"), ("paper_rules_best_case_intrabar", "pn")]
    cf += [(f"paper_signal_tl_exec_{sn}_{xn}", f"t_{sn}_{xn}") for sn in ("atr10", "rng") for xn in XS]
    cf += [(f"tl_orb5_{xn}", f"o_{xn}") for xn in XS]
    cf += [("orb30_paper_rules", "p30"), ("orb30_paper_rules_best_case_intrabar", "p30n")]
    cf += [(f"orb30_signal_tl_exec_{sn}_{xn}", f"t30_{sn}_{xn}") for sn in ("atr10", "rng") for xn in XS]
    cf += [(f"tl_orb30_{xn}", f"o30_{xn}") for xn in XS]
    return cf


def week_boot(R, week, iters=2000, seed=7):
    u, inv = np.unique(week, return_inverse=True)
    s, n = np.bincount(inv, weights=R), np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(u), size=(iters, len(u)))
    return s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)


def rstats(x, k, cost):
    ret, risk = x[k + "_ret"].to_numpy(float), x[k + "_risk"].to_numpy(float)
    ok = np.isfinite(ret) & np.isfinite(risk) & (risk > 0)
    if ok.sum() < 20:
        return dict(n=int(ok.sum()))
    Rr = (ret[ok] - cost) / (risk[ok] + cost)
    wk = x["week"].to_numpy()[ok]
    dist = week_boot(Rr, wk)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    return dict(n=int(ok.sum()), weeks=int(len(np.unique(wk))), exp_r=round(float(Rr.mean()), 4),
                ci_week=[round(float(lo), 4), round(float(hi), 4)], p=float((np.sum(dist <= 0) + 1) / (len(dist) + 1)),
                win=round(float((Rr > 0).mean()), 3), avg_net_ret_pct=round(float(100 * (ret[ok] - cost).mean()), 4),
                median_risk_pct=round(float(100 * np.median(risk[ok])), 3))


def account(x, k, cost, start=20000.0, risk_pct=0.005, max_open=3, max_pos=0.5):
    """Cash account: positions taken in fill order, at most max_open at once, size = 0.5% of equity at risk
    (stop distance + costs), capped at 50% of equity; equity updated at the end of each day."""
    eq, curve, n_tr, skipped = start, [], 0, 0
    cols = [k + s for s in ("_ret", "_risk", "_fill", "_exit")]
    y = x[cols + ["day"]]
    y = y[np.isfinite(y[cols[0]]) & (y[cols[2]] >= 0)]
    for _, gd in y.groupby("day", sort=True):
        gd = gd.sort_values(cols[2], kind="stable")
        open_exits, pnl = [], 0.0
        for ret, risk, fl, xt in gd[cols].itertuples(index=False):
            open_exits = [e for e in open_exits if e > fl]
            if len(open_exits) >= max_open:
                skipped += 1
                continue
            size = min(risk_pct * eq / (risk + cost), max_pos * eq)
            pnl += size * (ret - cost)
            open_exits.append(xt)
            n_tr += 1
        eq += pnl
        curve.append(eq)
    if not curve:
        return dict(trades=0)
    c = np.concatenate([[start], curve])
    dd = float(np.max((np.maximum.accumulate(c) - c) / np.maximum.accumulate(c)))
    dr = np.diff(c) / c[:-1]
    return dict(trades=n_tr, skipped_cap=skipped, days=len(curve), end_ils=round(float(c[-1]), 0),
                return_pct=round(100 * (c[-1] / start - 1), 1), max_dd_pct=round(100 * dd, 1),
                sharpe=round(float(dr.mean() / dr.std() * np.sqrt(252)), 2) if dr.std() > 0 else None)


def main():
    out("preregistered", dict(periods=dict(dev="2023-01..2024-04", test="2024-05..2026-10 (not pristine)"),
                              costs_round_trip=COSTS, main_cost=MAIN_COST, exits=XS,
                              pass_rule="TEST mean R > 0 and Holm p < 0.05 at 0.25%", account="20,000 ILS, 0.5% risk, max 3 open, max 50%"))
    syms = universe()
    spy, qqq = load("SPY"), load("QQQ")
    G["unit"] = spy.dates.dtype
    out("start", dict(universe=len(syms)))
    parts, errs, done = [], 0, 0
    with ProcessPoolExecutor(WORKERS, initializer=init, initargs=(spy, qqq)) as pool:
        it, futs, stop = iter(syms), {}, False
        for _ in range(3 * WORKERS):
            s = next(it, None)
            if s:
                futs[pool.submit(worker, s)] = s
        while futs:
            dn, _ = wait(list(futs), return_when=FIRST_COMPLETED)
            for fu in dn:
                futs.pop(fu)
                try:
                    r = fu.result()
                except Exception as e:  # noqa: BLE001
                    r = dict(err=str(e)[:120])
                done += 1
                if r.get("err"):
                    errs += 1
                elif r.get("rows"):
                    parts.append(pd.DataFrame(r["rows"]))
                if (time.time() - T0) / 60 > BUDGET_MIN:
                    stop = True
                if not stop:
                    s = next(it, None)
                    if s:
                        futs[pool.submit(worker, s)] = s
                if done % 200 == 0:
                    out("progress", dict(done=done, minutes=round((time.time() - T0) / 60, 1)))
    df = pd.concat(parts, ignore_index=True)
    d64 = df["day"].to_numpy().astype(sd_unit())
    dayn = d64.astype("datetime64[D]").astype("int64")
    df["week"] = (dayn + 3) // 7                     # Monday-to-Sunday weeks
    df["rank"] = df.groupby("day")["rvol"].rank(ascending=False, method="first")
    df["period"] = np.where(d64 < PUB, "dev", "test")
    top = df[df["rank"] <= 20]
    out("data", dict(stocks_done=done, errors=errs, eligible_stock_days=len(df), top20_stock_days=len(top),
                     days=int(df.day.nunique()), orb5_signal_share_top20=round(float(np.isfinite(top["o_eod_ret"]).mean()), 3),
                     orb30_signal_share_top20=round(float(np.isfinite(top["o30_eod_ret"]).mean()), 3),
                     orb30_paper_fill_share_top20=round(float((top["p30_fill"] >= 0).mean()), 3),
                     paper_fill_share_top20=round(float((top["p_fill"] >= 0).mean()), 3),
                     minutes=round((time.time() - T0) / 60, 1)))
    res, pkeys, pvals = {}, [], []
    for name, k in configs():
        for per in ("dev", "test"):
            x = top[top["period"] == per]
            for c in COSTS:
                r = rstats(x, k, c)
                res[(name, per, c)] = r
                if per == "test" and c == MAIN_COST and r.get("n", 0) >= 20:
                    pkeys.append(name)
                    pvals.append(r["p"])
    holm, bh = stats.holm(pvals), stats.bh(pvals)
    adj = {k: (h, b) for k, h, b in zip(pkeys, holm, bh)}
    for name, _k in configs():
        row = {per: {f"{100 * c:.2f}%": res[(name, per, c)] for c in COSTS} for per in ("dev", "test")}
        if name in adj:
            row["test_holm_p"], row["test_bh_p"] = round(adj[name][0], 4), round(adj[name][1], 4)
        out("config", dict(name=name, **row))
    # our exit chosen on DEV only, then read on TEST
    for fam, pref in (("paper_signal_tl_exec", "paper_signal_tl_exec_"), ("tl_orb5", "tl_orb5_"),
                      ("orb30_signal_tl_exec", "orb30_signal_tl_exec_"), ("tl_orb30", "tl_orb30_")):
        cands = [(res[(n, "dev", MAIN_COST)].get("exp_r", -9), n) for n, _ in configs()
                 if n.startswith(pref) and res[(n, "dev", MAIN_COST)].get("n", 0) >= 300]
        if cands:
            best = max(cands)[1]
            out("chosen_on_dev", dict(family=fam, config=best, dev=res[(best, "dev", MAIN_COST)],
                                      test=res[(best, "test", MAIN_COST)], test_holm_p=adj.get(best, (None,))[0]))
    # 20,000 ILS cash accounts with Trading-Lab caps
    kmap = dict(configs())
    acc = {}
    for name in ("paper_rules", "paper_rules_best_case_intrabar", "paper_signal_tl_exec_atr10_eod",
                 "paper_signal_tl_exec_rng_step", "tl_orb5_eod", "tl_orb5_step", "tl_orb5_trail",
                 "orb30_paper_rules", "orb30_signal_tl_exec_rng_eod", "orb30_signal_tl_exec_rng_step",
                 "orb30_signal_tl_exec_atr10_eod", "tl_orb30_eod", "tl_orb30_step", "tl_orb30_trail"):
        k = kmap[name]
        if k == "pn":          # best case shares fill/exit minutes with the paper rules
            top_k = top.assign(pn_fill=top["p_fill"], pn_exit=top["p_exit"])
        else:
            top_k = top
        for per in ("dev", "test"):
            for c in COSTS:
                acc[f"{name}|{per}|{100 * c:.2f}%"] = account(top_k[top_k["period"] == per], k, c)
    out("accounts", acc)
    passed = [n for n in pkeys if res[(n, "test", MAIN_COST)]["exp_r"] > 0 and adj[n][0] < 0.05]
    out("verdict", dict(passed=passed, tested=len(pkeys),
                        note="nothing passed" if not passed else "check the TEST numbers; TEST is not pristine"))
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
