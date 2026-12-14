"""Issue #4 audit: how much does the legacy report's evidence (i.i.d., n_tests=1) differ from a
clustered (same day / same week) bootstrap with a multiple-testing adjustment?

Research only. Reads a backtest report's trades.csv, changes nothing in lab/ or live code.

    python -m experiments.evidence_audit lab/reports/day-latest/trades.csv --n-tests 12
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime

from tradinglab.backtest.metrics import cluster_bootstrap, evidence
from tradinglab.core import calendar as cal


def _day(t: str) -> tuple:
    return (cal.to_et(datetime.fromisoformat(t)).date().isoformat(),)


def block_ci(rs, keys, n_tests=1, alpha=0.10):
    """Cluster bootstrap with an arbitrary cluster key (here: ET trading day)."""
    by = defaultdict(list)
    for r, k in zip(rs, keys):
        by[k].append(r)
    groups = list(by.values())
    if len(groups) < 2:
        return dict(n_clusters=len(groups), ci_low=None, ci_high=None, ci_low_adj=None)
    d = cluster_bootstrap(groups)
    it = len(d)
    return dict(n_clusters=len(groups), ci_low=round(d[int(it * alpha / 2)], 4),
                ci_high=round(d[int(it * (1 - alpha / 2)) - 1], 4),
                ci_low_adj=round(d[max(0, int(it * alpha / 2 / max(1, n_tests)))], 4))


def audit(rows, n_tests):
    rows = [r for r in rows if r.get("r_multiple") not in (None, "")]
    out = {}
    families = defaultdict(list)
    for r in rows:
        families[r["strategy"]].append(r)
    families["_all_pooled"] = rows
    for name, rs_rows in sorted(families.items()):
        rs = [float(r["r_multiple"]) for r in rs_rows]
        times = [r["entry_time"] for r in rs_rows]
        iid = evidence(rs)                                  # what the legacy report shows
        week = evidence(rs, times, n_tests=n_tests)         # what research.py uses for gating
        day = block_ci(rs, [_day(t) for t in times], n_tests=n_tests)
        out[name] = dict(
            n=len(rs), mean_r=iid["mean_r"],
            iid=dict(ci=[iid["ci_low"], iid["ci_high"]], n_clusters=iid["n_clusters"], grade=iid["grade"]),
            day_block=dict(ci=[day["ci_low"], day["ci_high"]], ci_low_adj=day["ci_low_adj"], n_clusters=day["n_clusters"]),
            week_block=dict(ci=[week["ci_low"], week["ci_high"]], ci_low_adj=week["ci_low_adj"],
                            n_clusters=week["n_clusters"], grade=week["grade"]),
        )
        w_iid = (iid["ci_high"] - iid["ci_low"]) if iid["ci_low"] is not None else None
        w_wk = (week["ci_high"] - week["ci_low"]) if week["ci_low"] is not None else None
        out[name]["ci_width_ratio_week_vs_iid"] = round(w_wk / w_iid, 2) if w_iid and w_wk else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("trades_csv")
    ap.add_argument("--n-tests", type=int, default=12, help="strategies in the family (configured, not only traded)")
    a = ap.parse_args(argv)
    with open(a.trades_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    res = audit(rows, a.n_tests)
    for k, v in res.items():
        print("AUDIT " + json.dumps(dict(strategy=k, **v), ensure_ascii=False))
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
