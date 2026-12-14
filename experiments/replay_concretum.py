"""Replay test of a published strategy: 5-minute Opening Range Breakout on 'Stocks in Play'
(Zarattini, Barbon, Aziz 2024, SSRN 4729284; rules in tradinglab/replay/policies.py, taken from the paper).

PRE-REGISTERED before any result is read (14.12.2026):
- Rules exactly as published (top 20 by relative volume >= 100%, first-candle direction, stop-entry at the first
  5-minute high/low, stop 10% of ATR14, exit at the close, 1% risk per position, total leverage <= 4x, $25,000 start).
- Three cost settings, all reported: A = the paper's ($0.0035 per share per side, no slippage);
  B = A + $0.01 adverse slippage on every fill; C = Trading-Lab's model (0.05% slippage per side + 0.15% fees).
- Periods: 2023-01..2024-04 (overlaps the paper's own sample, which ended 2023-12) and 2024-05..2026-10 (after
  publication: a true out-of-sample test). Also the paper's 'base' version (all eligible stocks, no top-20).
- Added after the first run (14.12, before reading this variant): D = paper costs with the stop checked only from the
  minute after the entry (best case for 1-minute data; the first run counted a stop touched in the entry minute).
- A no-leverage account (total exposure <= 1x) is reported beside the 4x one, because Trading-Lab trades cash only.
Data: Hugging Face syncster minute bars, the dataset's SP500 + NAS100 + MID_CAP + SMALL_CAP lists (current members
only = survivorship bias; the paper used all stocks incl. delisted). Volume in this dataset is understated in
2022-2024 for many names, which makes the 1,000,000-share filter stricter in those years. Prints 'CR {json}'."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

for _a in sys.argv[1:]:
    if "=" in _a:
        os.environ[_a.split("=", 1)[0]] = _a.split("=", 1)[1]
if not os.environ.get("RP_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.replay import policies  # noqa: E402
from tradinglab.strategylab import data as sdata  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp("2022-10-01", tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
FROM = np.datetime64("2023-01-01")
PUB = np.datetime64("2024-05-01")
GROUPS = os.environ.get("CR_GROUPS", "SP500,NAS100,MID_CAP,SMALL_CAP").split(",")
MAX_SYMS = int(os.environ.get("CR_MAX_SYMS", "0") or 0)
WORKERS = int(os.environ.get("CR_WORKERS", "4"))
BUDGET_MIN = float(os.environ.get("CR_BUDGET_MIN", "100"))
COMM = 0.0035
T0 = time.time()


def out(tag, obj):
    print("CR " + json.dumps({"tag": tag, "data": obj}, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)), flush=True)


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
    for g in GROUPS:
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{g.strip()}.csv").decode())))
        h = [c.lower() for c in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    s = sorted(set(rows) - {"SPY", "QQQ"})
    return s[:MAX_SYMS] if MAX_SYMS else s


def worker(sym):
    try:
        sd = load(sym)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err=str(e)[:80])
    if sd is None:
        return dict(sym=sym, err="no data")
    c = policies.orb_sip_candidates(sd)
    rows = []
    for d in np.where(c["elig"] & (sd.dates >= FROM) & (sd.quality >= 0.0))[0]:
        s, lv, atr = int(c["side"][d]), float(c["level"][d]), float(c["atr"][d])
        a = policies.orb_sip_trade(sd, d, s, lv, atr, 0.0)
        b = policies.orb_sip_trade(sd, d, s, lv, atr, 0.01)
        p = policies.orb_sip_trade(sd, d, s, lv, atr, 0.0005 * lv)
        n = policies.orb_sip_trade(sd, d, s, lv, atr, 0.0, same_minute="next")
        rows.append((sym, int(sd.dates[d].astype("int64")), s, float(c["rvol"][d]), float(c["open"][d]), atr,
                     a["ret"], a["risk"], a["fill"], a["exit"], a["why"], a["entry"], b["ret"], b["risk"], p["ret"], p["risk"],
                     n["ret"], n["risk"], int(a["fill"] >= 0 and a["exit"] == a["fill"])))
    return dict(sym=sym, rows=rows)


def account(df, ret_col, risk_col, cost_col, lev, start=25000.0):
    eq, curve, daily = start, [], []
    for day, g in df.groupby("day", sort=True):
        g = g[np.isfinite(g[ret_col])]
        sizes = np.minimum(0.01 * eq / g[risk_col].to_numpy(), lev * eq / 20)
        tot = sizes.sum()
        if tot > lev * eq:                       # total exposure never above the leverage cap
            sizes = sizes * (lev * eq / tot)
        pnl = float((sizes * (g[ret_col].to_numpy() - g[cost_col].to_numpy())).sum())
        daily.append(pnl / eq)
        eq += pnl
        curve.append(eq)
        if eq <= 0:
            break
    curve = np.array(curve)
    dr = np.array(daily)
    peak = np.maximum.accumulate(np.concatenate([[start], curve]))
    mdd = float(np.max((peak - np.concatenate([[start], curve])) / peak)) if len(curve) else 0
    return dict(end=round(float(curve[-1]), 0) if len(curve) else start,
                total_return_pct=round(100 * (curve[-1] / start - 1), 1) if len(curve) else 0,
                sharpe=round(float(dr.mean() / dr.std() * np.sqrt(252)), 2) if len(dr) > 5 and dr.std() > 0 else None,
                max_dd_pct=round(100 * mdd, 1), days=len(curve))


def block(df, label):
    res = {}
    for name, rc, kc, cc in (("A_paper_costs", "ret_a", "risk_a", "cost_a"), ("B_paper_plus_1c_slippage", "ret_b", "risk_b", "cost_a"),
                             ("C_tradinglab_costs", "ret_p", "risk_p", "cost_p"),
                             ("D_paper_costs_best_case_intrabar", "ret_n", "risk_n", "cost_a")):
        x = df[np.isfinite(df[rc])]
        R = ((x[rc] - x[cc]) / x[kc]).to_numpy()
        sm = stats.summary(R, x["day"].to_numpy(), iters=800)
        res[name] = dict(trades=sm.get("n"), exp_r=sm.get("exp_r"), ci=[sm.get("ci_lo"), sm.get("ci_hi")], win=sm.get("win"),
                         avg_net_ret_pct=round(float(100 * (x[rc] - x[cc]).mean()), 4) if len(x) else None,
                         acct_4x=account(df, rc, kc, cc, 4.0), acct_1x=account(df, rc, kc, cc, 1.0))
    out("result", dict(label=label, **res))


def main():
    out("preregistered", dict(rules="paper as published", costs=["A paper $0.0035/share", "B A+$0.01 slip/fill",
                                                                 "C 0.05%/side + 0.15% fees"],
                              periods=["2023-01..2024-04", "2024-05..2026-10 (after publication)"], groups=GROUPS))
    syms = universe()
    out("start", dict(universe=len(syms)))
    rows, errs, done = [], 0, 0
    with ProcessPoolExecutor(WORKERS) as pool:
        futs = [pool.submit(worker, s) for s in syms]
        for fu in as_completed(futs):
            done += 1
            r = fu.result()
            if r.get("err"):
                errs += 1
            rows += r.get("rows", [])
            if done % 200 == 0:
                out("progress", dict(done=done, minutes=round((time.time() - T0) / 60, 1)))
            if (time.time() - T0) / 60 > BUDGET_MIN:
                out("budget", dict(stopped_after=done))
                for f2 in futs:
                    f2.cancel()
                break
    df = pd.DataFrame(rows, columns=["sym", "day", "side", "rvol", "open", "atr", "ret_a", "risk_a", "fill", "exit", "why",
                                     "entry", "ret_b", "risk_b", "ret_p", "risk_p", "ret_n", "risk_n", "stop_in_entry_minute"])
    df["cost_a"] = 2 * COMM / df["entry"]
    df["cost_p"] = 0.0015
    df["rank"] = df.groupby("day")["rvol"].rank(ascending=False, method="first")
    out("data", dict(stocks_done=done, errors=errs, eligible_stock_days=len(df), days=int(df.day.nunique()),
                     filled_share=round(float((df.fill >= 0).mean()), 3), stop_share=round(float((df.why == "stop").mean()), 3),
                     stopped_in_entry_minute=round(float(df.stop_in_entry_minute[df.fill >= 0].mean()), 3),
                     median_stop_pct=round(float(100 * df.risk_a.median()), 3),
                     median_cost_in_R_A=round(float((df.cost_a / df.risk_a).median()), 3),
                     median_cost_in_R_C=round(float(((0.001 + 0.0015) / df.risk_p).median()), 3)))
    day64 = df["day"].to_numpy().astype("datetime64[D]")
    top = df[df["rank"] <= 20]
    for lab, m in (("top20 2023-01..2024-04", day64 < PUB), ("top20 2024-05..2026-10 (after publication)", day64 >= PUB),
                   ("top20 all", day64 >= FROM)):
        block(top[m[df["rank"].to_numpy() <= 20]], lab)
    block(df[day64 >= PUB], "base all eligible 2024-05..2026-10")
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
