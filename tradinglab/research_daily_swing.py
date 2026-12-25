"""Offline-only research CLI and cash-flow-adjusted daily swing reporting."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
import json
from math import fsum, isfinite, prod
from pathlib import Path
from random import Random
from statistics import mean

PERIODS = (
    ("in_sample", "2016–2022", date(2016, 1, 1), date(2022, 12, 31)),
    ("validation", "2023–2024", date(2023, 1, 1), date(2024, 12, 31)),
    ("out_of_sample", "2025–2026", date(2025, 1, 1), date(2026, 12, 21)),
)


def _day(value):
    return value if isinstance(value, date) else date.fromisoformat(value)


def _num_from(row, *keys, default=None):
    for key in keys:
        if row.get(key) is not None:
            return float(row[key])
    return default


def _limit(values, q):
    s = sorted(values)
    at = (len(s) - 1) * q
    lo = int(at)
    return s[lo] + (s[min(lo+1,len(s)-1)] - s[lo]) * (at - lo)


def monthly_block_interval(complete_month_returns, *, repeats=2000, block=3):
    """Descriptive circular block-bootstrap interval, not corrected for model selection."""
    if len(complete_month_returns) < 12:
        return None
    rng = Random(379113)
    n = len(complete_month_returns)
    means = []
    for _ in range(repeats):
        boot = []
        while len(boot) < n:
            i = rng.randrange(n)
            boot.extend(complete_month_returns[(i+j) % n] for j in range(block))
        means.append(fsum(boot[:n]) / n)
    return [_limit(means, .025), _limit(means, .975)]


def _month_last_exchange_day(month, cal):
    y, m = map(int, month.split("-"))
    after = date(y+1,1,1) if m == 12 else date(y,m+1,1)
    return cal.prev_trading_day(after)


def analyze_equity(equity_curve, initial):
    from .core import calendar as cal

    previous = float(initial)
    unit = peak = 1.
    maximum_drawdown = 0.
    by_month = defaultdict(list)
    full_clock = True
    total_flow = 0.
    first = last = None
    for r in equity_curve:
        t = _day(r.get("date", r.get("session_date")))
        if last is not None and t <= last:
            raise ValueError("portfolio equity calendar must be strictly ordered")
        last = t
        first = first or t
        flow = _num_from(r, "flow", "contribution", "cash_flow", "external_flow", "deposit", "monthly_contribution", default=0.)
        close = _num_from(r, "equity", "equity_close", "nav")
        start = _num_from(r, "equity_open_pre_flow", "opening_equity_before_flow")
        if close is None or not isfinite(close) or close < 0 or flow < 0:
            raise ValueError("invalid equity or external flow")
        if previous <= 0:
            daily = 0. if close == 0 else None
        elif flow and start is not None and start + flow > 0 and start >= 0:
            daily = start / previous * close / (start+flow) - 1
        elif flow:
            full_clock = False
            daily = close / (previous+flow) - 1
        else:
            daily = close / previous - 1
        if daily is None:
            raise ValueError("unfunded return discontinuity")
        if flow and start is not None and previous > 0 and start >= 0:
            mid = unit * start / previous
            peak = max(peak, mid)
            maximum_drawdown = max(maximum_drawdown, 1-mid/peak)
        unit *= max(0., 1. + daily)
        peak = max(peak, unit)
        maximum_drawdown = max(maximum_drawdown, 1-unit/peak)
        by_month[t.isoformat()[:7]].append((t,daily))
        total_flow += flow
        previous = close
    months = {}
    for mo, rows in by_month.items():
        month_first = date.fromisoformat(mo+"-01")
        first_expected = month_first if cal.is_trading_day(month_first) else cal.next_trading_day(month_first)
        complete = [d for d,_ in rows] == list(cal.trading_days(first_expected, _month_last_exchange_day(mo, cal)))
        months[mo] = {"return_pct": (prod(1+r for _,r in rows)-1)*100, "complete":complete,
                      "sessions":len(rows)}
    vals = [v["return_pct"] for v in months.values() if v["complete"]]
    days = (last-first).days+1 if last is not None else 0
    return {"first_mark": first.isoformat() if first else None, "last_mark": last.isoformat() if last else None,
            "monthly_time_weighted_returns": months, "complete_month_count": len(vals),
            "mean_monthly_return_pct": mean(vals) if vals else None,
            "mean_monthly_bootstrap_95_pct": monthly_block_interval(vals),
            "cagr_pct": (unit**(365.2425/days)-1)*100 if days >= 90 else None,
            "time_weighted_return_pct": (unit-1)*100 if first else None,
            "max_drawdown_pct": maximum_drawdown*100 if first else None,
            "flow_timing_basis": "exact_open_then_close" if full_clock else "day_boundary_flow_approximation",
            "external_deposits_usd": total_flow, "final_equity_usd": previous if first else None,
            "net_pnl_less_contributions_usd": previous-initial-total_flow if first else None}


def trade_stats(trades, month_count, months=None):
    ranked = []
    for t in trades:
        pnl = _num_from(t, "net_pnl", "net_pnl_usd", "pnl_usd", "pnl_net", "pnl")
        if pnl is None or not isfinite(pnl):
            raise ValueError("missing closed-trade net P/L")
        cost = _num_from(t, "entry_cost", "entry_notional")
        if cost is None:
            cost = _num_from(t,"entry_price","entry") * _num_from(t,"qty","quantity","shares")
        ranked.append((pnl / cost if cost else 0., str(t["symbol"]), dict(t, net_return_pct=100*pnl/cost if cost else None),pnl))
    ranked.sort(key=lambda x:(x[0],x[1]))
    net = [r[3] for r in ranked]
    positive = fsum(p for p in net if p>0)
    negative = -fsum(p for p in net if p<0)
    entries = defaultdict(int)
    for _,_,trade,_ in ranked:
        entered = next((trade[k] for k in ("entry_date","entered","entry_day") if trade.get(k)),None)
        if entered:
            entries[str(entered)[:7]] += 1
    closed_in_full = sum(v for k,v in entries.items() if months and months.get(k,{}).get("complete"))
    return {"closed_trade_count":len(net),"wins":sum(p>0 for p in net),"wins_pct":100*sum(p>0 for p in net)/len(net) if net else None,
            "avg_closed_trades_per_full_month":closed_in_full/month_count if month_count else None,
            "avg_net_trade_pct":100*mean(r[0] for r in ranked) if ranked else None,
            "profit_factor":positive/negative if negative else None,
            "profit_factor_state":"measured" if negative else ("no_losses" if positive else "not_measured"),
            "gross_winning_usd":positive,"gross_losing_usd":negative,
            "best_10_by_net_pct":[x[2] for x in reversed(ranked[-10:])], "worst_10_by_net_pct":[x[2] for x in ranked[:10]]}


def make_report(results, metadata, coverage):
    reviewed = {}
    for key,label,start,end in PERIODS:
        result = results[key]
        variants = {}
        for name,v in result["variants"].items():
            stats = analyze_equity(v["equity_curve"],6000.)
            annotated = [dict(t, archive_price_basis=v.get("price_basis") or metadata.get("price_basis"))
                         for t in v["trades"]]
            trades = trade_stats(annotated, stats["complete_month_count"], stats["monthly_time_weighted_returns"])
            validated = [t for t in annotated if t.get("evidence_status") != "missing_path_sensitivity"]
            clean_trade_stats = trade_stats(validated, stats["complete_month_count"],stats["monthly_time_weighted_returns"])
            stats["meets_nominal_pf_and_monthly_gate"] = bool(trades["profit_factor"] is not None
                 and trades["profit_factor"] > 1.5 and stats["mean_monthly_return_pct"] is not None
                 and 4 <= stats["mean_monthly_return_pct"] <= 6)

            variants[name] = {**stats, **trades, "open_positions":v.get("open_positions",[]),
                              "rejections":v.get("rejections",{}), "coverage":v.get("coverage",{}),
                              "cash_flows":v.get("cash_flows",[]),
                              "integrity":{k:v[k] for k in ("status","metrics_are_sensitivity","unresolved","quarantined_positions",
                                                           "last_verified_equity","final_equity","price_basis","modeled_conversions") if k in v},
                              "profit_factor_excluding_missing_path_liquidations":clean_trade_stats["profit_factor"],
                              "missing_path_closed_trades":len(annotated)-len(validated)}
        reviewed[key] = {"title":label,"requested_from":start.isoformat(),"requested_to":end.isoformat(),
                         "coverage":result.get("coverage",{}),"variants":variants}
    return {"schema_version":"1.0.0","execution":"SIMULATED_ONLY","trading_enabled":False,
            "metadata":metadata,"archive_coverage":coverage,"periods":reviewed,
            "protocol":{"initial_usd":6000,"monthly_contribution_usd_on_dca":550,
                        "commission_usd_share_side":.005,"minimum_commission_usd_per_execution":1,
                        "slippage_pct_each_side":.08,"max_concurrent_positions":3,"risk_fraction":.015,
                        "rank":"day t strength descending, then symbol (not next-day data)",
                        "holding":"Profit targets become active on the second session; stop is active immediately; both arms cap at 10",
                        "benchmark":"SPY only; unavailable regime blocks filtered entries",
                        "bootstrap":"95% circular three-month blocks, descriptive, no multiple-test adjustment",
                        "trade_extremes":"by net percentage, not dollar size (so deposits do not distort rank)"}}


def audit_trade_extremes(report, lookup):
    """Post-hoc QA only: a large adjusted jump is a review flag, not a split identification."""
    from math import isclose
    from .core import calendar as cal

    audited = {}
    for period in report["periods"].values():
        for v in period["variants"].values():
            for side in ("best", "worst"):
                for t in v[f"{side}_10_by_net_pct"]:
                    sym = t["symbol"]
                    entry, exit_ = _day(t["entry_date"]), _day(t["exit_date"])
                    key = (sym, entry, exit_, t["entry_raw"])
                    if key not in audited:
                        b = lookup(sym,entry)
                        match = bool(b is not None and isclose(b.open,t["entry_raw"],abs_tol=1e-5,rel_tol=2e-7))
                        intended = entry == cal.next_trading_day(_day(t["signal_date"]))
                        jump, missing = 0.,0
                        prev = None
                        for day in cal.trading_days(cal.prev_trading_day(entry),exit_):
                            point = lookup(sym,day)
                            if point is None or point.close <= 0:
                                if day >= entry:
                                    missing += 1
                                prev = None
                                continue
                            if prev is not None:
                                jump = max(jump,abs(point.close/prev-1)*100)
                            prev = point.close
                        audited[key] = {"next_exchange_open":intended,"entry_open_matches_source":match,
                                        "max_abs_close_jump_pct":jump,"missing_held_rows":missing,
                                        "review_jumps_ge_35_pct":jump >= 35}
                    t["archive_qa"] = audited[key]
    report["trade_extreme_audit"] = {"unique_ticker_entry_exit_paths":len(audited),
               "entry_open_mismatches":sum(not t["entry_open_matches_source"] for t in audited.values()),
               "non_next_session_fills":sum(not t["next_exchange_open"] for t in audited.values()),
               "paths_with_missing_held_rows":sum(t["missing_held_rows"]>0 for t in audited.values()),
               "paths_with_close_jump_ge_35_pct":sum(t["review_jumps_ge_35_pct"] for t in audited.values()),
               "note":"Close-jump review threshold is a diagnostic only; corporate-action ledger not available."}



def hess_conversion_sensitivity(dataset):
    """Separate, opt-in-on-known-input research QA; never a default settlement model."""
    from types import SimpleNamespace
    from .daily_swing import run_replay
    source = "https://www.chevron.com/newsroom/2025/q3/chevron-completes-acquisition-of-hess-corporation"
    if (dataset.metadata.get("source_run") != 50560750709
            or not dataset.metadata.get("archive_exact_verified")):
        return None
    effective=date(2025,7,18)
    sale_date=date(2025,7,21)
    old=dataset.bars_by_symbol.get("HES",{})
    successor=dataset.bars_by_symbol.get("CVX",{})
    b=successor.get(sale_date)
    if b is None or old.get(effective) is not None:
        return None
    rule={"effective":effective,"sale_date":sale_date,"ratio":1.025,"successor":"CVX",
          "value_per_share_at_open":b.open*1.025}
    attrs={k:getattr(dataset,k) for k in ("sessions","bars_by_symbol","signals_by_date","market_by_date",
                                         "corp_actions_by_symbol","price_basis")}
    frame=SimpleNamespace(**attrs,research_settlements={"HES":rule})
    runs=run_replay(frame,start=PERIODS[-1][2],end=PERIODS[-1][3])
    variants={}
    for n,v in runs["variants"].items():
        if not v["modeled_conversions"]:
            continue
        nav=analyze_equity(v["equity_curve"],6000.)
        results=trade_stats(v["trades"],nav["complete_month_count"],nav["monthly_time_weighted_returns"])
        variants[n]={k:nav[k] for k in ("mean_monthly_return_pct","cagr_pct","max_drawdown_pct",
                                        "net_pnl_less_contributions_usd")}
        variants[n].update(profit_factor=results["profit_factor"],closed_trade_count=results["closed_trade_count"],
                           modeled_conversions=v["modeled_conversions"])
    return {"event_source":source,"effective":effective.isoformat(),"modeled_sale":sale_date.isoformat(),
            "assumption":"Mark HES at last observed close during conversion; sell 1.025 CVX equivalents per HES share at next NYSE open with modeled costs. Fractional/settlement terms simplified.",
            "cvx_open":b.open,"variants":variants}



def _f(n, suffix=""):
    return "—" if n is None else f"{n:,.2f}{suffix}"


def markdown(report):
    meta=report["metadata"]
    body=["# Daily Swing Momentum — Offline research", "",
          "**Simulated only. No production settings or orders were changed.**", "",
          "The 12,336,029-row Alpaca number describes coverage, not a retained price archive. "
          "This report identifies the actual input below; the archives are not silently combined.", ""]
    for k in ("source_run","artifact_id","source_sha256","archive_rows","archived_symbols","first_archive_date","last_archive_date","source_price_basis","price_floor","universe","corporate_actions"):
        if k in meta:
            body.append(f"- {k}: `{meta[k]}`")
    body.extend(("", "Window results are independent $6,000 portfolios. Deposits are shown separately; "
                    "performance is time-weighted. Average month includes completed months only.", ""))
    if report.get("hess_sensitivity"):
        h=report["hess_sensitivity"]
        body.extend(("## HES conversion sensitivity (2025–2026 only)", "",
            "[Chevron merger terms]("+h["event_source"]+"). "+h["assumption"], "",
            "| Variant | Avg month | CAGR | Profit factor | Max DD |", "|---|---:|---:|---:|---:|"))
        for name,v in h["variants"].items():
            body.append(f"| {name} | {_f(v['mean_monthly_return_pct'],'%')} | {_f(v['cagr_pct'],'%')} | "
                        f"{_f(v['profit_factor'])} | {_f(v['max_drawdown_pct'],'%')} |")
        body.append("")
    if "trade_extreme_audit" in report:
        body.extend(("Trade-extreme archive checks: `" + json.dumps(report["trade_extreme_audit"]) + "`", ""))
    for p in report["periods"].values():
        body.extend((f"## {p['title']}", "",
              "| Variant | Avg month | CAGR | Profit factor | Max DD | Win rate | Trades/mo | Closed | Deposits | Ending NAV | Data path |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"))
        for name,v in p["variants"].items():
            pf = "No losses" if v["profit_factor_state"] == "no_losses" else _f(v["profit_factor"])
            body.append(f"| {name} | {_f(v['mean_monthly_return_pct'],'%')} | {_f(v['cagr_pct'],'%')} | {pf} | "
                        f"{_f(v['max_drawdown_pct'],'%')} | {_f(v['wins_pct'],'%')} | "
                        f"{_f(v['avg_closed_trades_per_full_month'])} | {v['closed_trade_count']} | "
                        f"{_f(v['external_deposits_usd'])} | {_f(v['final_equity_usd'])} | {v['integrity'].get('status','—')} |")
        body.extend(("", f"Coverage: `{json.dumps(p['coverage'], ensure_ascii=False, default=str)}`.", "",
                     "Trade extremes below are selected by net return percentage, not dollar size.", ""))
        for name,v in p["variants"].items():
            body.append(f"### {name}")
            body.append("")
            for side in ("best","worst"):
                rows=v[f"{side}_10_by_net_pct"]
                if not rows:
                    continue
                body.extend((side.title(), "", "| Symbol | Entry | Exit | Net change | Net USD | Exit reason |",
                             "|---|---|---|---:|---:|---|"))
                for t in rows:
                    entry=next((t[k] for k in ("entry_date","entered","entry_day") if t.get(k)),"—")
                    exitday=next((t[k] for k in ("exit_date","exited","exit_day") if t.get(k)),"—")
                    why=str(t.get("exit_reason",t.get("reason","—"))).replace("|","/")
                    body.append(f"| {t['symbol']} | {entry} | {exitday} | {_f(t['net_return_pct'],'%')} | "
                                f"{_f(_num_from(t,'net_pnl','net_pnl_usd','pnl_usd','pnl_net','pnl'))} | {why} |")
                body.append("")
    body.extend(("## How to read the results", "",
         "- These results measure the given price/volume rules, not the effect of verified news catalysts.",
         "- Point-in-time price and liquidity do not alone eliminate survivorship bias; see archive provenance.",
         "- A split-adjusted and raw-price distinction matters for liquidity, per-share fees and trade-extreme review.",
         "- A position with an unresolved tape or identity is not credited with an invented fill. Review the data flags.",
         "- The 2025–2026 window is the requested evaluation period, not a claim that these prices were never previously inspected.",
         "- For positive results, the block-bootstrap interval is descriptive and does not correct for testing alternatives.",
         "- Daily-bar assumptions cannot verify spreads, order fills, dividends, taxes or settlement constraints.",
         "- The trailing arm, like the fixed arm, is capped at 10 exchange sessions. A protective stop can execute sooner.",
         "- Three-position cap and cash only; no leverage. The unfiltered arm is a research control.", ""))
    return "\n".join(body)


def write_report(report,out):
    out.mkdir(parents=True,exist_ok=True)
    j,m=out/"daily-swing-research.json",out/"daily-swing-research.md"
    j.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2,default=str)+"\n",encoding="utf-8")
    m.write_text(markdown(report),encoding="utf-8")
    return j,m


def add_arguments(p):
    p.add_argument("--archive",type=Path,required=True,help="authorized retained daily OHLCV ZIP/Parquet")
    p.add_argument("--out-dir",type=Path,required=True,help="local destination, never publishes a site")
    p.set_defaults(fn=command)


def command(args):
    from .daily_swing import run_replay
    from .daily_swing_data import load_daily_swing

    print("Screening the full local daily archive. No broker or live strategy.",flush=True)
    # Adapter computes rolling features once on the uncut tape, allowing only
    # prior completed sessions to warm up the first signal of each window.
    dataset=load_daily_swing(args.archive)
    print("Archive coverage:", json.dumps(dataset.coverage, default=str), flush=True)
    results={}
    for key,label,start,end in PERIODS:
        print(f"Replaying {label}: exits × regime × contributions",flush=True)
        results[key]=run_replay(dataset, start=start, end=end)
        print("  " + ", ".join(f"{n}: {len(v['trades'])}" for n,v in results[key]["variants"].items()),flush=True)
    report=make_report(results,dataset.metadata,getattr(dataset,"coverage",{}))
    report["hess_sensitivity"]=hess_conversion_sensitivity(dataset)
    audit_trade_extremes(report, lambda sym,d: dataset.bars_by_symbol.get(sym,{}).get(d))
    print("Wrote " + ", ".join(str(p) for p in write_report(report,args.out_dir)),flush=True)
