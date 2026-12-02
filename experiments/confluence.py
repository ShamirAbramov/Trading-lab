"""Confluence test: do signals work better when SEVERAL strategies fire on the same stock at the same time?

Today every strategy fires on its own and the scanner keeps the best-ranked one per stock.
Here we take the walk-forward OUT-OF-SAMPLE trades of all strategies and, for each trade, count how many
DIFFERENT strategies entered the same stock within a small window (swing: ±2 trading days; day: same day).
Then compare mean R / win rate by number of agreeing strategies, in the earlier and later half of the
test period (stability), plus trend-only agreement. Results are printed (artifacts can't be downloaded).

Usage (GitHub Actions, experiment.yml): python experiments/confluence.py [--mode swing|day|both] [--n 300]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.exits import engine_cfg, load, log  # noqa: E402
from tradinglab.backtest.metrics import evidence  # noqa: E402
from tradinglab.backtest.research import research  # noqa: E402

TREND = {"donchian", "high52", "sma_cross", "golden_cross", "momentum", "macd_trend", "pocket_pivot"}


def stats(ts):
    rs = [t["r_multiple"] for t in ts]
    if not rs:
        return dict(n=0)
    ev = evidence(rs)
    return dict(n=len(rs), mean_r=round(mean(rs), 3), win_pct=round(100 * sum(r > 0 for r in rs) / len(rs), 1),
                ci_low=ev.get("ci_low"), ci_high=ev.get("ci_high"))


def run(mode, args):
    series = load(mode, args)
    cfg = engine_cfg(mode)
    oos = []
    research(series, cfg, None, None, 4, log=log, collect=oos)
    oos = [t for t in oos if t.get("r_multiple") is not None]
    log(f"{mode}: {len(oos)} OOS trades")
    # bar index per symbol to measure "within ±k bars"
    idx = {s.symbol: [b.time for b in s.bars] for s in series}
    k = 2 if mode == "swing" else 0
    by_sym = defaultdict(list)
    for t in oos:
        t["_i"] = bisect_left(idx[t["symbol"]], datetime.fromisoformat(t["entry_time"]))
        t["_d"] = t["entry_time"][:10]
        by_sym[t["symbol"]].append(t)
    for sym, ts in by_sym.items():
        ts.sort(key=lambda t: t["_i"])
        ii = [t["_i"] for t in ts]
        for t in ts:
            if mode == "swing":
                near = ts[bisect_left(ii, t["_i"] - k):bisect_right(ii, t["_i"] + k)]
            else:
                near = [u for u in ts if u["_d"] == t["_d"]]
            strats = {u["strategy"] for u in near}
            t["agree"] = len(strats)
            t["agree_trend"] = len(strats & TREND) if t["strategy"] in TREND else 0
    times = sorted(t["entry_time"] for t in oos)
    mid = times[len(times) // 2] if times else ""
    out = dict(mode=mode, trades=len(oos), split=mid, buckets={})
    for label, pred in (("1 (alone)", lambda t: t["agree"] == 1), ("2", lambda t: t["agree"] == 2),
                        ("3+", lambda t: t["agree"] >= 3), ("2+", lambda t: t["agree"] >= 2),
                        ("trend 2+", lambda t: t["agree_trend"] >= 2), ("all", lambda t: True)):
        sel = [t for t in oos if pred(t)]
        out["buckets"][label] = dict(all=stats(sel), early=stats([t for t in sel if t["entry_time"] < mid]),
                                     late=stats([t for t in sel if t["entry_time"] >= mid]))
    # per strategy: alone vs with agreement
    per = {}
    for s in sorted({t["strategy"] for t in oos}):
        ts = [t for t in oos if t["strategy"] == s]
        per[s] = dict(alone=stats([t for t in ts if t["agree"] == 1]), agree2=stats([t for t in ts if t["agree"] >= 2]))
    out["per_strategy"] = per
    print("RESULT_JSON " + json.dumps(out, ensure_ascii=False))
    log(f"--- {mode} confluence (mean R / win% / n, early | late) ---")
    for b, v in out["buckets"].items():
        e, l = v["early"], v["late"]
        log(f"{b:10s} all {v['all'].get('mean_r')} / {v['all'].get('win_pct')} / {v['all']['n']}   "
            f"early {e.get('mean_r')} ({e['n']}) | late {l.get('mean_r')} ({l['n']})")
    for s, v in per.items():
        log(f"  {s:14s} alone {v['alone'].get('mean_r')} ({v['alone']['n']})  agree2+ {v['agree2'].get('mean_r')} ({v['agree2']['n']})")
    os.makedirs("out", exist_ok=True)
    with open(f"out/confluence_{mode}.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--years", type=float, default=8)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    for m in (["swing", "day"] if args.mode == "both" else [args.mode]):
        run(m, args)


if __name__ == "__main__":
    main()
