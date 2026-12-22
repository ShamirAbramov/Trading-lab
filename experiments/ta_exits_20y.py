"""Tel Aviv gap rule over ~20 years WITH the robot's exit (owner 22.12 training; follow-up of failure_learner_ta).
PRE-REGISTERED 2026-12-22 ~15:35 UTC. Same trades as ml_tase.samples (0.75%-4% gap vs the New York price, liquid,
clean bars). Exit A: open->close. Exit B (the robot's rule since 14.12): sell at the New York price if the day's
high (long) / low (short) reaches it, else at the close. Daily bars only: if the price reaches the New York price
the exit is counted there even if it first went the other way (no stop modelled; the live stop/VWAP exits need
intraday bars, which go back ~60 days). Plus the robot's "skip a stock with a negative own record" (its last 20
trades, B exit, average below 0). Baseline: the same days with a random side (seed 0). Costs as the robot (tase.COST).
By year, and 2023-2026 by month (day = average of its trades)."""
import json, os, subprocess, sys
from datetime import datetime, timezone
subprocess.run(["git", "fetch", "-q", "origin", "main"], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "numpy"], check=False)
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from tradinglab import ml_tase
from tradinglab.tase import COST, MAX_GAP, MIN_TURNOVER_ILS, PAIRS, THRESHOLD
from tradinglab.data.http import HttpClient
from tradinglab.data.providers import YahooProvider

def main():
    D = ml_tase.fetch(YahooProvider(HttpClient()), datetime.now(timezone.utc).date(), days=7300)
    FX, rows, rng = D.get("ILS=X") or [], [], np.random.default_rng(0)
    for us, ta in PAIRS.items():
        U, T = D.get(us) or [], D.get(ta) or []
        rec = []
        for i in range(40, len(T)):
            b = T[i]; d = b.time.date()
            if not b.open or not b.close or ml_tase.bad_bar(b, T[i - 1]):
                continue
            f = ml_tase.feature_row(U, T[:i], FX, d, b.open, 0.5, 0.5)
            if not f or f["turnover"] < MIN_TURNOVER_ILS or not (THRESHOLD <= abs(f["diff"]) < MAX_GAP):
                continue
            s = 1 if f["long"] else -1
            a = s * 100 * (b.close / b.open - 1) - COST
            hit = b.high >= f["implied_raw"] if s > 0 else b.low <= f["implied_raw"]
            bx = (s * 100 * (f["implied_raw"] / b.open - 1) - COST) if hit else a
            rs = 1 if rng.random() < 0.5 else -1
            rnd = rs * 100 * (b.close / b.open - 1) - COST
            skip = len(rec) >= 5 and np.mean(rec[-20:]) < 0
            rows.append(dict(day=d.isoformat(), sym=us, a=a, b=bx, rnd=rnd, skip=skip, hit=hit))
            rec.append(bx)
    df = pd.DataFrame(rows); df["y"] = df["day"].str[:4].astype(int)
    live = df[~df["skip"]]
    out = dict(n=len(df), n_live=len(live), first=df["day"].min(),
               by_year={int(y): dict(n=len(g), open_close=round(g["a"].mean(), 3), ny_exit=round(g["b"].mean(), 3),
                                     ny_exit_skip=round(g.loc[~g["skip"], "b"].mean(), 3) if (~g["skip"]).any() else None,
                                     random_side=round(g["rnd"].mean(), 3), hit=round(g["hit"].mean(), 3))
                        for y, g in df.groupby("y")})
    for col, part in (("a", df), ("b", df), ("b", live), ("rnd", df)):
        h = part[part["y"] >= 2023]
        day = h.groupby("day")[col].mean() / 100; day.index = pd.to_datetime(day.index)
        m = day.groupby(day.index.to_period("M")).sum().reindex(pd.period_range("2023-01", "2026-11", freq="M"), fill_value=0.0)
        eq = (1 + m).cumprod()
        out[f"hold_{col}_{'live' if part is live else 'all'}"] = dict(per_trade=round(h[col].mean(), 3), avg_month=round(float(m.mean()), 4),
            worst_month=round(float(m.min()), 4), max_dd=round(float((eq / eq.cummax() - 1).min()), 3), years_positive=int(sum(1 for y, g in part.groupby("y") if g[col].mean() > 0)))
    print("MP_JSON " + json.dumps(out), flush=True)
    os.makedirs("out", exist_ok=True); json.dump(out, open("out/ta_exits_20y.json", "w"), indent=1)

if __name__ == "__main__":
    main()
