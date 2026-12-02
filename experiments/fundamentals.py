"""Do FREE fundamentals / insider data improve the OUT-OF-SAMPLE results of the swing signals?

Steps (runs on GitHub Actions; the dev sandbox has no market/SEC access):
  1. real daily data for a liquid stock subset (top-N by dollar volume over the FIRST year of the window,
     so the selection itself uses no future information beyond survivorship of today's index list);
  2. the existing swing walk-forward research -> OOS trades (symbol, strategy, entry_time, r_multiple);
  3. point-in-time features for every trade from SEC data FILED BEFORE the entry date;
  4. compare PRE-DECLARED filters vs all trades, separately in the earlier and later half of the OOS period.

PRE-DECLARED decision rule (fixed before looking at results):
  a filter "clearly and stably helps" only if, in BOTH halves,
    - >= 150 OOS trades pass it,
    - mean R of passing trades >= mean R of all covered trades + 0.05,
    - the strategy-mix-neutral improvement (per-strategy delta weighted by passing trades) is > 0,
  and over the whole period the pass-vs-fail Welch t-statistic is >= 2.

Usage: python experiments/fundamentals.py [--n 220] [--years 8] [--out out] [--offline]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from statistics import mean, stdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tradinglab.backtest.research import research                       # noqa: E402
from tradinglab.backtest.runner import load_series                      # noqa: E402
from tradinglab.config import Workspace                                 # noqa: E402
from tradinglab.data import fundamentals as fd                          # noqa: E402
from tradinglab.data.http import HttpClient, HttpError                  # noqa: E402
from tradinglab.data.providers import build_chain                       # noqa: E402
from tradinglab.data.universe import ETFS, full_universe                # noqa: E402
from tradinglab.news.sources import EdgarClient                         # noqa: E402

UA = os.environ.get("SEC_USER_AGENT") or "TradingLab research (paper-trading study) tradinglab@users.noreply.github.com"
POSITIVE = ["donchian", "high52", "sma_cross", "golden_cross"]

# name -> (Hebrew, predicate on features, feature keys that must be known)
FILTERS = {
    "profitable": ("רווחית", lambda f: f["profitable"] is True, ["profitable"]),
    "unprofitable": ("מפסידה", lambda f: f["profitable"] is False, ["profitable"]),
    "rev_growth_pos": ("הכנסות עולות", lambda f: f["rev_growth"] > 0, ["rev_growth"]),
    "rev_growth_10": ("הכנסות +10%", lambda f: f["rev_growth"] > 0.10, ["rev_growth"]),
    "eps_growth_pos": ("רווח למניה עולה", lambda f: f["eps_growth"] > 0, ["eps_growth"]),
    "profitable_growing": ("רווחית וצומחת", lambda f: f["profitable"] is True and f["rev_growth"] > 0.05,
                           ["profitable", "rev_growth"]),
    "no_dilution": ("ללא דילול", lambda f: f["share_growth"] < 0.03, ["share_growth"]),
    "dilution": ("דילול 5%+", lambda f: f["share_growth"] >= 0.05, ["share_growth"]),
    "insider_buy": ("קניות מנהלים 90 יום", lambda f: f["insider_buys"] > 0, ["insider_buys"]),
    "quality_combo": ("רווחית, צומחת, ללא דילול",
                      lambda f: f["profitable"] is True and f["rev_growth"] > 0.05 and f["share_growth"] < 0.03,
                      ["profitable", "rev_growth", "share_growth"]),
}
RULE = dict(min_pass_per_half=150, min_delta=0.05, min_t=2.0)


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------- stats
def stats(rs):
    if not rs:
        return dict(n=0, mean_r=None, win_pct=None)
    return dict(n=len(rs), mean_r=round(mean(rs), 4), win_pct=round(100 * sum(1 for r in rs if r > 0) / len(rs), 1))


def welch_t(a, b):
    if len(a) < 3 or len(b) < 3:
        return None
    va, vb = stdev(a) ** 2 / len(a), stdev(b) ** 2 / len(b)
    return round((mean(a) - mean(b)) / math.sqrt(va + vb), 2) if va + vb > 0 else None


def neutral_delta(rows, passed):
    """Per-strategy (mean R pass - mean R all) weighted by passing count: removes strategy-mix effects."""
    by = defaultdict(list)
    for r, p in zip(rows, passed):
        by[r["strategy"]].append((r["r"], p))
    num = den = 0.0
    for v in by.values():
        ps = [x for x, p in v if p]
        if ps:
            num += len(ps) * (mean(ps) - mean(x for x, _ in v))
            den += len(ps)
    return round(num / den, 4) if den else None


def evaluate_filter(rows, name, pred, keys, mid):
    cov = [r for r in rows if all(r["f"].get(k) is not None for k in keys)]
    out = dict(name=name, covered=len(cov), halves={})
    allpass, allfail = [], []
    for half, sel in (("early", [r for r in cov if r["t"] < mid]), ("late", [r for r in cov if r["t"] >= mid]),
                      ("all", cov)):
        flags = [bool(pred(r["f"])) for r in sel]
        p = [r["r"] for r, f in zip(sel, flags) if f]
        q = [r["r"] for r, f in zip(sel, flags) if not f]
        base = stats([r["r"] for r in sel])
        sp = stats(p)
        out["halves"][half] = dict(base=base, passed=sp, failed=stats(q),
                                   delta=None if not p or not sel else round(sp["mean_r"] - base["mean_r"], 4),
                                   neutral_delta=neutral_delta(sel, flags), t_pass_vs_fail=welch_t(p, q))
        if half == "all":
            allpass, allfail = p, q
    h = out["halves"]
    out["passes_rule"] = bool(
        all(h[x]["passed"]["n"] >= RULE["min_pass_per_half"] and (h[x]["delta"] or -9) >= RULE["min_delta"]
            and (h[x]["neutral_delta"] or -9) > 0 for x in ("early", "late"))
        and (h["all"]["t_pass_vs_fail"] or -9) >= RULE["min_t"])
    return out


# ---------------------------------------------------------------------- data
def pick_liquid(series, n):
    scored = []
    for s in series:
        b = s.bars[:252]
        if len(b) >= 200:
            scored.append((sum(x.close * x.volume for x in b) / len(b), s))
    scored.sort(key=lambda kv: -kv[0])
    return [s for _, s in scored[:n]]


def sec_data(symbols, start, end, cache_dir):
    http = HttpClient(user_agent=UA, cache_dir=cache_dir, timeout=120, retries=3,
                      min_interval={"data.sec.gov": 0.13, "www.sec.gov": 0.13})
    edgar = EdgarClient(http, UA)
    ciks = {s: edgar.cik(s) for s in symbols}
    facts, errs = {}, {}
    for i, (s, c) in enumerate(ciks.items()):
        if c is None:
            errs[s] = "no CIK"
            continue
        try:
            js = http.get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", headers=edgar.hdr,
                               ttl=86400)
            facts[s] = fd.compact_companyfacts(js)
        except (HttpError, ValueError) as e:
            errs[s] = str(e)[:120]
        if i % 50 == 0:
            log(f"  companyfacts {i}/{len(ciks)}")
    idx = fd.InsiderIndex()
    want = {c for c in ciks.values() if c}
    got, missing = [], []
    for q in fd.form345_quarters(start - timedelta(days=120), end):
        ok = False
        for u in fd.FORM345_URLS:
            try:
                fd.parse_form345_zip(http.get(u.format(q=q), headers=edgar.hdr, ttl=30 * 86400), want, idx)
                ok = True
                break
            except HttpError:
                continue
            except Exception as e:      # corrupt zip etc.
                log(f"  form345 {q}: {type(e).__name__}: {e}")
                break
        (got if ok else missing).append(q)
    idx.finalize()
    if got:
        y, qn = int(got[0][:4]), int(got[0][-1])
        idx.covered_from = date(y, 3 * (qn - 1) + 1, 1)
        # coverage ends at the end of the last CONSECUTIVE quarter fetched
        last = got[0]
        for q in got[1:]:
            ly, lq = int(last[:4]), int(last[-1])
            nxt = f"{ly + (lq == 4)}q{1 if lq == 4 else lq + 1}"
            if q != nxt:
                break
            last = q
        y, qn = int(last[:4]), int(last[-1])
        idx.covered_until = (date(y + (qn == 4), 1 if qn == 4 else 3 * qn + 1, 1) - timedelta(days=1))
    log(f"  form345 quarters ok={len(got)} missing={missing} purchases issuers={len(idx.by_cik)}")
    return ciks, facts, idx, dict(cik_missing=[s for s, c in ciks.items() if c is None], facts_errors=errs,
                                  form345_ok=got, form345_missing=missing,
                                  insider_coverage=[str(idx.covered_from), str(idx.covered_until)])


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=220)
    ap.add_argument("--years", type=int, default=8)
    ap.add_argument("--out", default="out")
    ap.add_argument("--offline", action="store_true", help="synthetic prices, no SEC (smoke test)")
    ap.add_argument("--source", default="sec", choices=["sec", "yahoo"],
                    help="yahoo = proxy when SEC blocks the runner: annual data only, assumed 75-day filing lag, "
                         "no insider data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=365 * a.years)
    home = tempfile.mkdtemp(prefix="fundlab-")
    ws = Workspace(home)
    ws.config["fx"] = {"source": "fixed", "fallback": 3.3}
    http = HttpClient(cache_dir=os.path.join(home, "cache"))
    provider = build_chain(["synthetic"] if a.offline else ws.config["providers"], http, allow_synthetic=a.offline)
    stocks = [s for s in full_universe() if s not in ETFS]
    if a.offline:
        stocks = stocks[:a.n]
    log(f"loading {len(stocks)} daily series {start}..{end}")
    series, errors = load_series(provider, stocks, "swing", start, end, log=log)
    series = pick_liquid(series, a.n)
    log(f"liquid subset: {len(series)} symbols ({time.time() - t0:.0f}s)")
    cfg = ws.engine_config("swing")
    trades = []
    research(series, cfg, None, None, 4, log=log, collect=trades)
    trades = [t for t in trades if t.get("r_multiple") is not None]
    log(f"OOS trades: {len(trades)} ({time.time() - t0:.0f}s)")
    syms = [s.symbol for s in series]
    max_age = fd.MAX_AGE_DAYS
    if a.offline:
        ciks, facts, idx, cov = {s: None for s in syms}, {}, fd.InsiderIndex(), {}
    elif a.source == "yahoo":
        max_age = 460                                     # annual period + lag
        ciks, facts, idx, cov = {s: None for s in syms}, {}, fd.InsiderIndex(), dict(source="yahoo annual proxy")
        yerr = {}
        for s_ in syms:
            try:
                facts[s_] = fd.compact_from_yahoo(http.get_json(fd.YAHOO_TS.format(s=s_),
                                                                headers={"User-Agent": "Mozilla/5.0"}))
            except (HttpError, ValueError) as e:
                yerr[s_] = str(e)[:100]
        cov["errors"] = yerr
        cov["first_fy_end"] = min((r[1] for f in facts.values() for r in (f.get("revenue") or {}).get("Revenues", [])),
                                  default=None)
        log(f"  yahoo fundamentals: {len(facts)} ok, {len(yerr)} errors, earliest FY end {cov['first_fy_end']}")
    else:
        ciks, facts, idx, cov = sec_data(syms, start, end, os.path.join(home, "sec"))
    log(f"SEC done ({time.time() - t0:.0f}s)")
    rows = []
    for t in trades:
        et = datetime.fromisoformat(t["entry_time"])
        d = et.date()
        f = fd.fundamentals_at(facts.get(t["symbol"]), d, max_age)
        w = idx.window(ciks.get(t["symbol"]), d) if ciks.get(t["symbol"]) else None
        f["insider_buys"], f["insider_buy_usd"] = (w if w else (None, None))
        rows.append(dict(symbol=t["symbol"], strategy=t["strategy"], t=et, r=t["r_multiple"], f=f))
    rows.sort(key=lambda r: r["t"])
    if not rows:
        raise SystemExit("no trades")
    t_lo, t_hi = rows[0]["t"], rows[-1]["t"]
    mid = t_lo + (t_hi - t_lo) / 2
    feat_cov = {k: sum(1 for r in rows if r["f"].get(k) is not None) for k in
                ("rev_growth", "eps_growth", "profitable", "share_growth", "insider_buys")}
    if a.source == "yahoo":                               # only judge the period where the proxy has data
        first = min((r for r in rows if r["f"].get("profitable") is not None), key=lambda r: r["t"], default=None)
        if first:
            rows = [r for r in rows if r["t"] >= first["t"]]
            t_lo = rows[0]["t"]
            mid = t_lo + (t_hi - t_lo) / 2
    res = dict(source=a.source, created=datetime.now(timezone.utc).isoformat(timespec="seconds"), rule=RULE,
               symbols=len(syms), price_errors=len(errors), period=[str(start), str(end)],
               oos=[t_lo.isoformat(), t_hi.isoformat()], split=mid.isoformat(), trades=len(rows),
               feature_coverage=feat_cov, sec=cov,
               baseline={h: stats([r["r"] for r in sel]) for h, sel in
                         (("early", [r for r in rows if r["t"] < mid]), ("late", [r for r in rows if r["t"] >= mid]),
                          ("all", rows))},
               filters={}, positive_strategies={}, by_strategy={})
    for name, (he, pred, keys) in FILTERS.items():
        res["filters"][name] = dict(title_he=he, **evaluate_filter(rows, name, pred, keys, mid))
        pos = [r for r in rows if r["strategy"] in POSITIVE]
        res["positive_strategies"][name] = evaluate_filter(pos, name, pred, keys, mid)
        # per strategy, whole period
        bys = {}
        for s in sorted({r["strategy"] for r in rows}):
            sel = [r for r in rows if r["strategy"] == s and all(r["f"].get(k) is not None for k in keys)]
            p = [r["r"] for r in sel if pred(r["f"])]
            bys[s] = dict(all=stats([r["r"] for r in sel]), passed=stats(p))
        res["by_strategy"][name] = bys
    res["runtime_s"] = round(time.time() - t0)
    with open(os.path.join(a.out, "fundamentals.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "fundamentals_trades.csv"), "w", encoding="utf-8") as fh:
        keys = ["rev_growth", "eps_growth", "profitable", "share_growth", "insider_buys", "insider_buy_usd"]
        fh.write("symbol,strategy,entry,r," + ",".join(keys) + "\n")
        for r in rows:
            fh.write(f"{r['symbol']},{r['strategy']},{r['t'].date()},{r['r']}," +
                     ",".join("" if r["f"].get(k) is None else str(round(float(r["f"][k]), 4)) for k in keys) + "\n")
    write_md(res, os.path.join(a.out, "fundamentals.md"))
    print("=====RESULTS-MD=====")
    print(open(os.path.join(a.out, "fundamentals.md"), encoding="utf-8").read())
    print("=====RESULTS-JSON=====")
    print(json.dumps(dict(res, by_strategy=None)))
    log(f"done in {res['runtime_s']}s")


def _fmt(s):
    return "-" if not s or s["n"] == 0 else f"{s['mean_r']:+.3f} / {s['win_pct']:.0f}% / {s['n']}"


def write_md(res, path):
    L = [f"# Fundamentals & insider filters — swing OOS trades", "",
         f"Symbols {res['symbols']}, trades {res['trades']}, OOS {res['oos'][0][:10]}..{res['oos'][1][:10]}, "
         f"split {res['split'][:10]}. Feature coverage (trades): {res['feature_coverage']}", "",
         f"Rule: {res['rule']}", "", "Cells: mean R / win% / n", "",
         "| filter | early base | early pass | late base | late pass | all pass | all fail | t | neutral Δ e/l | rule |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for scope, title in (("filters", "All swing strategies"), ("positive_strategies", "Positive strategies only")):
        rows = []
        for n, f in res[scope].items():
            h = f["halves"]
            rows.append(f"| {n} | {_fmt(h['early']['base'])} | {_fmt(h['early']['passed'])} | {_fmt(h['late']['base'])} | "
                        f"{_fmt(h['late']['passed'])} | {_fmt(h['all']['passed'])} | {_fmt(h['all']['failed'])} | "
                        f"{h['all']['t_pass_vs_fail']} | {h['early']['neutral_delta']} / {h['late']['neutral_delta']} | "
                        f"{'YES' if f['passes_rule'] else 'no'} |")
        L += [f"| **{title}** | | | | | | | | | |"] + rows
    L += ["", "Baseline (all trades): " + ", ".join(f"{k}: {_fmt(v)}" for k, v in res["baseline"].items())]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
