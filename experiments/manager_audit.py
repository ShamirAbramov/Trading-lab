"""Manager audit experiment (real data, artifact output only — changes nothing in the live system).

Measures three things the weekly research does not report:
  1. Evidence rigor: i.i.d. bootstrap CI (old) vs week-block bootstrap + Bonferroni (new) per strategy.
  2. Index-inclusion (survivorship) bias: the swing universe is TODAY's S&P 500. A stock that joined the
     index in 2023 is in the 2018-2022 backtest only because it later succeeded. Using the free
     "date added" column of Wikipedia's constituents table, OOS trades are split into
     'member at entry' vs 'before it joined the index'; the gap between the two is a lower bound on the bias
     (stocks that LEFT the index are missing entirely and cannot be measured with free data).
  3. Failover readiness: does the backup daily source (Stooq) answer, and do its prices agree with Yahoo?

Usage (GitHub Actions): experiment.yml with script=experiments/manager_audit.py [--years 8] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tradinglab.backtest.metrics import evidence                    # noqa: E402
from tradinglab.backtest.research import research                   # noqa: E402
from tradinglab.backtest.runner import load_series                  # noqa: E402
from tradinglab.config import Workspace                             # noqa: E402
from tradinglab.data.http import HttpClient                         # noqa: E402
from tradinglab.data.providers import ProviderError, StooqProvider, YahooProvider, build_chain  # noqa: E402
from tradinglab.data.universe import full_universe                  # noqa: E402

OUT = "out"
WIKI = "https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&action=raw"


def log(*a):
    print(datetime.utcnow().strftime("%H:%M:%S"), *a, flush=True)


def date_added(http) -> dict:
    """{symbol: date added to the S&P 500} from the constituents table (wikitext)."""
    txt = http.get(WIKI, ttl=0).decode("utf-8", "replace")
    txt = re.split(r"==\s*Selected changes", txt)[0]          # constituents table only
    out = {}
    for row in txt.split("\n|-"):
        m = re.search(r"\{\{\s*(?:NyseSymbol|NasdaqSymbol|nyse|nasdaq|NYSE|NASDAQ)[^|}]*\|\s*([A-Z.\-]+)\s*\}\}", row)
        d = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", row)
        if m and d:
            out[m.group(1).replace(".", "-")] = date.fromisoformat(d.group(1))
    return out


def ev_pair(trades, n_tests):
    rs = [t["r_multiple"] for t in trades if t["r_multiple"] is not None]
    ts = [t["entry_time"] for t in trades if t["r_multiple"] is not None]
    a, b = evidence(rs), evidence(rs, ts, n_tests=n_tests)
    return dict(n=a["n"], mean_r=a["mean_r"], iid_ci=[a["ci_low"], a["ci_high"]], iid_grade=a["grade"],
                block_ci=[b["ci_low"], b["ci_high"]], weeks=b["n_clusters"], adj_low=b["ci_low_adj"],
                p_boot=b["p_boot"], new_grade=b["grade"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    http = HttpClient(cache_dir="/tmp/tl-cache")
    res = dict(created=datetime.utcnow().isoformat(timespec="seconds"))

    # 3. failover readiness (cheap, first)
    yp, sp = YahooProvider(http), StooqProvider(http)
    end = date.today()
    probe = {}
    for sym in ("AAPL", "MSFT", "JPM", "XOM", "SPY", "NVDA"):
        row = {}
        try:
            y = yp.daily(sym, end - timedelta(days=400), end)
            row["yahoo_last"] = [y.bars[-1].time.date().isoformat(), round(y.bars[-1].close, 2), len(y.bars)]
        except ProviderError as e:
            row["yahoo_error"] = str(e)[:160]
        try:
            s = sp.daily(sym, end - timedelta(days=400), end)
            row["stooq_last"] = [s.bars[-1].time.date().isoformat(), round(s.bars[-1].close, 2), len(s.bars)]
            if "yahoo_last" in row:
                yb = {b.time.date(): b.close for b in y.bars}
                diffs = [abs(b.close / yb[b.time.date()] - 1) for b in s.bars if b.time.date() in yb]
                row["median_abs_close_diff_pct"] = round(100 * sorted(diffs)[len(diffs) // 2], 3) if diffs else None
                row["max_abs_close_diff_pct"] = round(100 * max(diffs), 3) if diffs else None
        except ProviderError as e:
            row["stooq_error"] = str(e)[:160]
        probe[sym] = row
    res["failover_probe"] = probe
    log("failover probe:", json.dumps(probe))

    # 1 + 2. swing research on real data
    ws = Workspace("lab")
    prov = build_chain(["yahoo", "stooq"], http)
    syms = full_universe()
    if a.limit:
        syms = syms[:a.limit]
    t0 = time.time()
    series, errors = load_series(prov, syms, "swing", end - timedelta(days=365 * a.years), end, log=log)
    log(f"loaded {len(series)} series ({len(errors)} errors) in {time.time() - t0:.0f}s")
    cfg = ws.engine_config("swing", ws.fx(end - timedelta(days=365 * a.years), end, http))
    oos = []
    ev = research(series, cfg, None, None, 4, log=log, collect=oos)
    names = list(ev["strategies"])
    n_tests = len(names)
    try:
        added = date_added(http)
    except Exception as e:
        added = {}
        res["wiki_error"] = f"{type(e).__name__}: {e}"
    res["wiki_constituents_parsed"] = len(added)
    by = {}
    for t in oos:
        by.setdefault(t["strategy"], []).append(t)
    rows = {}
    for name in names:
        tr = by.get(name, [])
        row = dict(all=ev_pair(tr, n_tests))
        if added:
            def member(t):
                d0 = added.get(t["symbol"])
                return d0 is not None and datetime.fromisoformat(t["entry_time"]).date() >= d0
            known = [t for t in tr if t["symbol"] in added]
            row["member_at_entry"] = ev_pair([t for t in known if member(t)], n_tests)
            row["before_inclusion"] = ev_pair([t for t in known if not member(t)], n_tests)
        rows[name] = row
        log(f"{name:<14} n={row['all']['n']:>5} meanR={row['all']['mean_r']} iid={row['all']['iid_ci']} "
            f"block={row['all']['block_ci']} adjLow={row['all']['adj_low']} {row['all']['iid_grade']}->{row['all']['new_grade']}"
            + (f" | member meanR={row['member_at_entry']['mean_r']} (n={row['member_at_entry']['n']}) "
               f"pre-incl meanR={row['before_inclusion']['mean_r']} (n={row['before_inclusion']['n']})" if added else ""))
    res["swing"] = rows
    if added:
        pre = [t for t in oos if t["symbol"] in added and datetime.fromisoformat(t["entry_time"]).date() < added[t["symbol"]]]
        res["pre_inclusion_share_pct"] = round(100 * len(pre) / max(1, len(oos)), 1)
        res["symbols_added_during_test"] = sorted(s for s, d in added.items()
                                                 if d >= datetime.fromisoformat(ev["folds"][0][0]).date())
    with open(os.path.join(OUT, "manager_audit.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    log("done")


if __name__ == "__main__":
    main()
