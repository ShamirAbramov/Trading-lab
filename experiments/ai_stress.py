"""Stress tests for the AI top-500 picks (owner 19.12 "תגרום לה להזיע").

PRE-REGISTERED 2026-12-19 22:45 UTC. Descriptive stress only: no rule is chosen from these numbers; the paper
book's rules are already frozen (variant V3 of experiments/ai_daily_edge.py --top 500).
Same walk-forward scores as that test (retrained each January, 5-day embargo, test 2019-01..2026-11).
For V3 (top 20 every 4 weeks, stop -7%, trailing 15%, at most 60 days) and V4 (stop -7%, run up to 60 days):
  1. costs 0.10 / 0.25 / 0.50 / 0.75% per side: per-trade net and excess vs SPY over the same days;
  2. each calendar year, and the crash windows 2020-02-19..2020-06-30 and 2022-01-03..2022-12-30: per-trade net,
     SPY on the same days, worst cohort;
  3. 200 random pickers (seeds 0..199) drawing 20 names from the same eligible top-500 set with the same exits:
     where the model's per-trade net falls in their distribution (share of random pickers it beats);
  4. entry one day later (timing slippage);
  5. the other three 4-week phases (signals on the 2nd/3rd/4th Friday of the cycle), so the result is not one
     lucky calendar.
Writes out/ai_stress.json and prints STRESS_JSON lines as each part finishes (checkpoints).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai_common as A  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

E = A.E
RULES = {"V3": ("stop_trail", 60, -0.07, 0.15), "V4": ("stop_run", 60, -0.07, None)}
OUT = {}


def emit(key, val):
    OUT[key] = val
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/ai_stress.json", "w"), indent=1)
    print("STRESS_JSON " + json.dumps({key: val}), flush=True)


def trades(C, spyv, dates, pos, scores, sig_dates, rule, delay=0, pick=None):
    """List of (signal date, gross return, spy return) for every trade."""
    Cv = C.values
    col = {s: i for i, s in enumerate(C.columns)}
    out = []
    for t, g in scores.groupby("date"):
        if t not in sig_dates:
            continue
        i0 = pos[t] + 1 + delay
        if i0 + 2 >= len(dates):
            continue
        lst = g.nlargest(20, "score")["symbol"] if pick is None else g["symbol"].sample(min(20, len(g)), random_state=int(pick.integers(1e9)))
        for s in lst:
            px = Cv[i0:i0 + rule[1] + 1, col[s]]
            gr, n = E.sim_trade(px, rule)
            i1 = min(i0 + max(n, 1), len(dates) - 1)
            out.append((t, gr, spyv[i1] / spyv[i0] - 1))
    return out


def stats(tr, cost):
    if not tr:
        return {}
    r = np.array([x[1] for x in tr]) - 2 * cost
    s = np.array([x[2] for x in tr])
    w, l = r[r > 0], r[r <= 0]
    by = pd.DataFrame({"d": [x[0] for x in tr], "r": r, "s": s}).groupby("d").mean()
    return dict(trades=len(r), win_rate=round(float((r > 0).mean()), 3), avg_win=round(float(w.mean()), 4) if len(w) else None,
                avg_loss=round(float(l.mean()), 4) if len(l) else None,
                profit_factor=round(float(w.sum() / -l.sum()), 3) if l.sum() < 0 else None,
                per_trade=round(float(r.mean()), 4), spy_same_days=round(float(s.mean()), 4),
                excess=round(float((r - s).mean()), 4), worst_cohort=round(float(by["r"].min()), 4),
                cohorts=int(len(by)), cohorts_beating_spy=round(float((by["r"] > by["s"]).mean()), 3))


def main():
    C, spy, dates, fridays, pos, P = A.build()
    spyv = spy.values
    scores = A.walk_forward(P, dates)
    phases = {k: set(fridays[k::4]) for k in range(4)}
    base = phases[0]
    for v, rule in RULES.items():
        tr = trades(C, spyv, dates, pos, scores, base, rule)
        emit(f"{v}_costs", {f"{c:.4f}": stats(tr, c) for c in (0.001, 0.0025, 0.005, 0.0075)})
        yrs = {}
        for y in range(2019, 2027):
            yrs[str(y)] = stats([x for x in tr if x[0].year == y], 0.0025)
        for name, a, b in (("crash_2020", "2020-02-19", "2020-06-30"), ("bear_2022", "2022-01-03", "2022-12-30")):
            yrs[name] = stats([x for x in tr if pd.Timestamp(a) <= x[0] <= pd.Timestamp(b)], 0.0025)
        emit(f"{v}_periods", yrs)
        emit(f"{v}_entry_one_day_late", stats(trades(C, spyv, dates, pos, scores, base, rule, delay=1), 0.0025))
        emit(f"{v}_phases", {str(k): stats(trades(C, spyv, dates, pos, scores, ph, rule), 0.0025) for k, ph in phases.items()})
        model_pt = stats(tr, 0.0025)["per_trade"]
        rnd = []
        for seed in range(200):
            rr = stats(trades(C, spyv, dates, pos, scores, base, rule, pick=np.random.default_rng(seed)), 0.0025)
            rnd.append(rr["per_trade"])
            if seed in (49, 99, 199):
                a = np.array(rnd)
                emit(f"{v}_random_{seed + 1}", dict(model_per_trade=model_pt, random_mean=round(float(a.mean()), 4),
                                                    random_p95=round(float(np.percentile(a, 95)), 4),
                                                    random_max=round(float(a.max()), 4),
                                                    model_beats_share=round(float((a < model_pt).mean()), 3)))
    print("STRESS_DONE")


if __name__ == "__main__":
    main()
