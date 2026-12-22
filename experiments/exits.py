"""Exit / risk-geometry experiment: compare walk-forward OUT-OF-SAMPLE results of exit variants per strategy.

Every variant is a fixed set of x_* exit overrides (see tradinglab/strategies/base.py); "base" is the strategy
exactly as shipped. All variants share the same data, folds, costs and research risk settings as
tradinglab.backtest.research. Evidence counts only trades ENTERED in test folds 1..k (fold 0 is warm-up).

Because we look at many variants, the selection itself is a source of overfitting. The report therefore shows
per-fold results and how many folds each variant beats the baseline in; `--wf` additionally runs the honest
walk-forward selection (per-fold parameter choice from training data only) for a given grid.

Usage (GitHub Actions, real data):  python experiments/exits.py --mode swing --n 250
Local smoke test (synthetic data):  python experiments/exits.py --mode both --synthetic --n 12 --years 4
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date, datetime, timedelta
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tradinglab.backtest.metrics import evidence  # noqa: E402
from tradinglab.backtest.research import _fold_bounds, _run, research, research_risk  # noqa: E402
from tradinglab.backtest.runner import load_series  # noqa: E402
from tradinglab.config import Workspace  # noqa: E402
from tradinglab.core.fx import FxSeries  # noqa: E402
from tradinglab.strategies import DAY_STRATEGIES, SWING_STRATEGIES  # noqa: E402

SWING_VARIANTS = {
    "base": {},
    "stop2atr": dict(x_stop_atr=2.0),
    "stop3atr": dict(x_stop_atr=3.0),
    "stop4atr": dict(x_stop_atr=4.0),
    "chand3": dict(x_trail_atr=3.0, x_trail_ref="high"),
    "chand4": dict(x_trail_atr=4.0, x_trail_ref="high"),
    "be1r": dict(x_be_r=1.0),
    "be2r": dict(x_be_r=2.0),
    "tgt2r": dict(x_target_r=2.0),
    "tgt3r": dict(x_target_r=3.0),
    "notgt": dict(x_target_r=0),
    "time20": dict(x_time_stop=20),
    "time60": dict(x_time_stop=60),
    "notime": dict(x_time_stop=0),
    # high win-rate geometries: wide stop, small fixed target, no trailing, bounded holding time
    "hw4_05": dict(x_stop_atr=4.0, x_target_r=0.5, x_trail_atr=0, x_time_stop=20),
    "hw4_033": dict(x_stop_atr=4.0, x_target_r=0.33, x_trail_atr=0, x_time_stop=20),
    "hw6_025": dict(x_stop_atr=6.0, x_target_r=0.25, x_trail_atr=0, x_time_stop=20),
}
DAY_VARIANTS = {
    "base": {},
    "old_bands": dict(fresh_bands=False),               # bb_squeeze before 22.12: bands carried from yesterday
    "old_bands_skip30": dict(fresh_bands=False, x_skip_open_min=30),
    "skip15": dict(x_skip_open_min=15),
    "skip30": dict(x_skip_open_min=30),
    "cut120": dict(x_last_entry_min=120),
    "cut240": dict(x_last_entry_min=240),
    "vwapx": dict(x_vwap_exit=True),
    "be1r": dict(x_be_r=1.0),
    "tgt1r": dict(x_target_r=1.0),
    "tgt1.5r": dict(x_target_r=1.5),
    "tgt3r": dict(x_target_r=3.0),
    "notgt": dict(x_target_r=0),
    "stop1atr": dict(x_stop_atr=1.0),
    "stop2atr": dict(x_stop_atr=2.0),
    "chand2": dict(x_trail_atr=2.0, x_trail_ref="high"),
    "time12": dict(x_time_stop=12),
    "hw2_05": dict(x_stop_atr=2.0, x_target_r=0.5, x_trail_atr=0),
    "hw3_033": dict(x_stop_atr=3.0, x_target_r=0.33, x_trail_atr=0),
}

_G: dict = {}   # shared with forked workers: series, cfg, bounds


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def _summ(trades, bounds):
    rs = [t["r_multiple"] for t in trades if t["r_multiple"] is not None]
    ev = evidence(rs)
    folds = []
    for start, end in bounds:
        fr = [t["r_multiple"] for t in trades if t["r_multiple"] is not None
              and datetime.fromisoformat(t["entry_time"]) >= start
              and (end is None or datetime.fromisoformat(t["entry_time"]) < end)]
        folds.append(dict(n=len(fr), mean_r=round(mean(fr), 4) if fr else None))
    return dict(n=ev["n"], mean_r=ev["mean_r"], ci_low=ev["ci_low"], ci_high=ev["ci_high"], grade=ev["grade"],
                win_pct=round(100 * sum(1 for t in trades if t["pnl_usd"] > 0) / len(trades), 1) if trades else None,
                avg_bars=round(mean(t["bars_held"] for t in trades), 1) if trades else None,
                total_r=round(sum(rs), 2), folds=folds,
                exits=dict(Counter(t["reason"] for t in trades).most_common()))


def _job(args):
    name, vname, params = args
    t0 = time.time()
    try:
        tr = _run(_G["cfg"], name, params, _G["series"])
    except Exception as e:  # report, don't kill the whole experiment
        return name, vname, None, f"{type(e).__name__}: {e}", time.time() - t0
    start = _G["bounds"][0][0]
    oos = [dict(entry_time=t["entry_time"], r_multiple=t["r_multiple"], pnl_usd=t["pnl_usd"], reason=t["reason"],
                bars_held=t["bars_held"]) for t in tr
           if datetime.fromisoformat(t["entry_time"]) >= start and t["reason"] != "end_of_data"]
    return name, vname, oos, None, time.time() - t0


def load(mode, args):
    if args.synthetic:
        from tradinglab.data.providers import SyntheticProvider
        prov = SyntheticProvider(seed=7)
    else:
        from tradinglab.data.http import HttpClient
        from tradinglab.data.providers import build_chain
        http = HttpClient(cache_dir=os.path.join(tempfile.gettempdir(), "tl-cache"))
        prov = build_chain(["yahoo", "stooq"], http)
    if mode == "swing":
        from tradinglab.data.universe import full_universe
        syms = full_universe()
    else:
        from tradinglab.cloud import DAY_UNIVERSE
        syms = list(DAY_UNIVERSE)
    if args.synthetic:
        syms = syms[:args.n]
    end = date.today()
    t0 = time.time()
    series, errors = load_series(prov, syms, mode, end - timedelta(days=int(365 * args.years)), end, days=59, log=log)
    log(f"{mode}: loaded {len(series)}/{len(syms)} symbols in {time.time() - t0:.0f}s ({len(errors)} errors)")
    if mode == "swing" and len(series) > args.n:
        # liquidity ranking uses ONLY the first year (the warm-up fold, never tested) -> no look-ahead into OOS
        def adv(s):
            b = s.bars[:252]
            return sorted(x.close * x.volume for x in b)[len(b) // 2] if b else 0
        keep = {s.symbol for s in sorted(series, key=adv, reverse=True)[:args.n]} | {"SPY"}
        series = [s for s in series if s.symbol in keep]
        log(f"swing: kept {len(series)} most liquid symbols (median $vol of each symbol's first 252 bars)")
    return series


def engine_cfg(mode):
    tmp = tempfile.mkdtemp()
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lab", "config.json")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(tmp, "config.json"))       # read-only use of the real config
    ws = Workspace(tmp)
    ws.init()
    cfg = ws.engine_config(mode, FxSeries(fixed=3.3, source="fixed 3.3 (R multiples are FX-independent)"))
    cfg.risk = research_risk(cfg.risk)
    return cfg


def run_mode(mode, args):
    series = load(mode, args)
    cfg = engine_cfg(mode)
    bounds, _ = _fold_bounds(series, args.folds)
    _G.update(series=series, cfg=cfg, bounds=bounds)
    strats = args.strategies or (SWING_STRATEGIES if mode == "swing" else DAY_STRATEGIES)
    variants = SWING_VARIANTS if mode == "swing" else DAY_VARIANTS
    if args.variants:
        variants = {k: v for k, v in variants.items() if k in args.variants or k == "base"}
    jobs = [(n, v, p) for n in strats for v, p in variants.items()]
    log(f"{mode}: {len(jobs)} runs ({len(strats)} strategies x {len(variants)} variants), {args.workers} workers")
    res = defaultdict(dict)
    pooled = defaultdict(list)
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for i, (name, vname, oos, err, dt) in enumerate(pool.imap_unordered(_job, jobs), 1):
            if err:
                res[name][vname] = dict(error=err)
                log(f"  [{i}/{len(jobs)}] {name}/{vname} ERROR {err}")
                continue
            res[name][vname] = _summ(oos, bounds)
            pooled[vname] += oos
            s = res[name][vname]
            log(f"  [{i}/{len(jobs)}] {name:<14} {vname:<9} n={s['n']:>5} meanR={s['mean_r']} win={s['win_pct']} "
                f"({dt:.0f}s, total {time.time() - t0:.0f}s)")
    out = dict(mode=mode, created=datetime.now().isoformat(timespec="seconds"), synthetic=args.synthetic,
               symbols=len(series), period=(min(s.bars[0].time for s in series).isoformat(),
                                            max(s.bars[-1].time for s in series).isoformat()),
               folds=[(a.isoformat(), b.isoformat() if b else None) for a, b in bounds],
               variants=variants, results=dict(res),
               pooled={v: _summ(tr, bounds) for v, tr in pooled.items()})
    # consistency vs base: per strategy, folds where the variant's mean R beats the baseline's
    cons = {}
    for name, vs in res.items():
        b = vs.get("base")
        if not b or "error" in b:
            continue
        cons[name] = {}
        for v, s in vs.items():
            if v == "base" or "error" in s:
                continue
            wins = sum(1 for fb, fv in zip(b["folds"], s["folds"]) if fb["mean_r"] is not None
                       and fv["mean_r"] is not None and fv["mean_r"] > fb["mean_r"])
            cons[name][v] = dict(d_mean_r=None if s["mean_r"] is None or b["mean_r"] is None
                                 else round(s["mean_r"] - b["mean_r"], 4),
                                 folds_better=wins, n_ratio=round(s["n"] / b["n"], 2) if b["n"] else None)
    out["vs_base"] = cons
    if args.wf:
        out["walk_forward"] = walk_forward(mode, args, series, cfg, strats)
    return out


def walk_forward(mode, args, series, cfg, strats):
    """Honest check: per-fold choice between base and the candidate variants, using training data only."""
    variants = SWING_VARIANTS if mode == "swing" else DAY_VARIANTS
    cands = [v for v in args.wf.split(",") if v in variants]
    keys = sorted({k for v in cands for k in variants[v]})
    out = {}
    for name in strats:
        grid = {}
        for k in keys:   # each grid axis: base value + candidate values (a full cross product, kept small)
            base_val = None if k not in ("x_skip_open_min", "x_vwap_exit") else (0 if k == "x_skip_open_min" else False)
            vals = [base_val] + sorted({variants[v][k] for v in cands if k in variants[v]}, key=str)
            grid[k] = list(dict.fromkeys(vals))
        ev = research(series, deepcopy(cfg), [name], grids={name: grid}, folds=args.folds, log=log)
        st = ev["strategies"][name]
        out[name] = dict(evidence=st["evidence"], win_pct=st["win_rate_pct"], params_by_fold=st["params_by_fold"])
    return out


def markdown(doc):
    L = []
    for mode, o in doc.items():
        L.append(f"# {mode} — exit variants, walk-forward OOS ({o['symbols']} symbols, {o['period'][0][:10]}.."
                 f"{o['period'][1][:10]}{', SYNTHETIC' if o['synthetic'] else ''})\n")
        L.append("Cells: mean R / win% / trades; `*` = beats base in >= 3 of 4 folds.\n")
        vs = list(o["variants"])
        L.append("| strategy | " + " | ".join(vs) + " |")
        L.append("|---" * (len(vs) + 1) + "|")
        for name, r in o["results"].items():
            cells = []
            for v in vs:
                s = r.get(v)
                if not s or "error" in s:
                    cells.append("err")
                    continue
                c = o["vs_base"].get(name, {}).get(v, {})
                star = "*" if c.get("folds_better", 0) >= max(3, len(o["folds"]) - 1) else ""
                cells.append(f"{s['mean_r']}{star} / {s['win_pct']} / {s['n']}")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("\n## Pooled (all strategies)\n")
        L.append("| variant | n | mean R | win% | per-fold mean R |")
        L.append("|---|---|---|---|---|")
        for v in vs:
            s = o["pooled"].get(v)
            if s:
                L.append(f"| {v} | {s['n']} | {s['mean_r']} | {s['win_pct']} | "
                         + ", ".join(str(f["mean_r"]) for f in s["folds"]) + " |")
        if o.get("walk_forward"):
            L.append("\n## Walk-forward selection (base vs candidates, chosen per fold on training data)\n")
            L.append("| strategy | n | mean R | CI90 | win% | params by fold |")
            L.append("|---|---|---|---|---|---|")
            for name, w in o["walk_forward"].items():
                e = w["evidence"]
                L.append(f"| {name} | {e['n']} | {e['mean_r']} | [{e['ci_low']}, {e['ci_high']}] | {w['win_pct']} | "
                         + "; ".join(json.dumps({k: v for k, v in p.items() if v not in (None, 0, False)})
                                     for p in w["params_by_fold"]) + " |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["swing", "day", "both"])
    ap.add_argument("--n", type=int, default=250, help="swing: number of most liquid symbols kept")
    ap.add_argument("--years", type=float, default=8)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--strategies", nargs="*")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--wf", default="", help="comma list of variants for an honest walk-forward selection run")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    doc = {}
    for mode in (["swing", "day"] if args.mode == "both" else [args.mode]):
        if args.strategies and not any(s in (SWING_STRATEGIES if mode == "swing" else DAY_STRATEGIES)
                                       for s in args.strategies):
            continue
        a = deepcopy(args)
        if args.strategies:
            pool = SWING_STRATEGIES if mode == "swing" else DAY_STRATEGIES
            a.strategies = [s for s in args.strategies if s in pool]
        doc[mode] = run_mode(mode, a)
        with open(os.path.join(args.out, "exits.json"), "w") as f:
            json.dump(doc, f, indent=1)
        with open(os.path.join(args.out, "exits.md"), "w") as f:
            f.write(markdown(doc))
    print(markdown(doc))


if __name__ == "__main__":
    main()
