"""Offline-only mean-reversion research command and cash-flow-adjusted report."""
from __future__ import annotations

import json
from pathlib import Path

from .research_daily_swing import PERIODS, analyze_equity, audit_trade_extremes, trade_stats

INITIAL_USD = 6000.
VARIANTS = ("rsi2_no_dca", "rsi2_dca", "three_down_no_dca", "three_down_dca")


def _num(v, s=""):
    return "—" if v is None else f"{v:,.2f}{s}"


def make_report(runs, metadata, coverage):
    periods = {}
    for key, title, start, end in PERIODS:
        result = runs[key]
        outputs = {}
        for variant in VARIANTS:
            v = result["variants"][variant]
            nav = analyze_equity(v["equity_curve"],INITIAL_USD)
            stats = trade_stats(v["trades"],nav["complete_month_count"],nav["monthly_time_weighted_returns"])
            outputs[variant] = {
                **nav, **stats,
                "rejections":v.get("rejections", {}),
                "cash_flows":v.get("cash_flows", []),
                "open_positions":v.get("open_positions", []),
                "integrity": {k:v[k] for k in ("status","unresolved","metrics_are_sensitivity",
                                              "quarantined_positions","last_verified_equity","price_basis") if k in v},
            }
        periods[key] = {"label":title,"start_requested":start.isoformat(),"end_requested":end.isoformat(),
                        "coverage":result.get("coverage", {}), "variants":outputs}
    return {
        "schema_version":"1.0.0","mode":"OFFLINE_RESEARCH_ONLY","execution":"SIMULATED_ONLY",
        "trading_enabled":False,"archive":metadata,"coverage":coverage,"periods":periods,
        "protocol":{
            "initial_usd": INITIAL_USD,"monthly_deposit_usd_in_contribution_runs":550,
            "max_concurrent_positions":4,"risk_fraction_per_trade":.015,"leverage":False,
            "commission_usd_per_share_per_order":.005,"commission_minimum_usd_per_order":1,
            "slippage_pct_each_side":.08,"max_sessions_holding_inclusive_of_entry":7,
            "market_regime":"SPY close > same-day SMA200, no substitute ticker",
            "stock_regime":"close > same-day SMA200",
            "rsi2":"Wilder RSI(2) < 10 and close < SMA5",
            "three_down":"strictly lower close in each of three consecutive sessions; close 5% or more below trailing 5-session high including the signal session",
            "rank":"lower RSI for A, larger five-session drawdown for B, then ticker; only signal close data",
            "fills":"next exchange-session open; gap below stop uses actual open minus slippage; close-based SMA5 exit next open",
            "drawdown":"time-weighted marked equity; quotes and intraday equity extrema are unavailable",
            "bootstrap":"descriptive 95% circular three-month blocks, no multiplicity correction",
            "cashflow":"starting USD 6000 each period; 550 modeled at first tradable open of subsequent months, excluded from returns",
        },
    }


def markdown(report):
    arc=report["archive"]
    lines=["# Daily Mean Reversion — RSI-2 vs three down sessions", "",
           "**Offline research; simulated execution only. No production settings changed.**", "",
           f"Verified archive: {arc.get('archive_rows',arc.get('rows',0)):,} OHLCV records, "
           f"{arc.get('archived_symbols',arc.get('symbols',0)):,} tickers. "
           f"Dates: {arc.get('first_archive_date','—')} to {arc.get('last_archive_date','—')}. "
           f"Artifact: {arc.get('artifact_id','—')}.", ""]
    if "trade_extreme_audit" in report:
        a=report["trade_extreme_audit"]
        lines += [f"Replay execution audit: {a['unique_ticker_entry_exit_paths']} unique extreme trade paths; "
                  f"{a['entry_open_mismatches']} entry-open mismatches and "
                  f"{a['non_next_session_fills']} non-next-session entries. "
                  f"{a['paths_with_close_jump_ge_35_pct']} paths flagged for price-jump review.", ""]
    for p in report["periods"].values():
        lines += [f"## {p['label']}", "",
                  "| Trigger | Contributions | Avg month | CAGR | PF | Max drawdown | Win rate | Trades | Deposits | End NAV | Data path |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for name,v in p["variants"].items():
            lab="RSI-2" if name.startswith("rsi2") else "3 down sessions"
            dca="No" if name.endswith("no_dca") else "$550/mo"
            pf="No losses" if v["profit_factor_state"]=="no_losses" else _num(v["profit_factor"])
            lines.append(f"| {lab} | {dca} | {_num(v['mean_monthly_return_pct'],'%')} | {_num(v['cagr_pct'],'%')} | "
                         f"{pf} | {_num(v['max_drawdown_pct'],'%')} | {_num(v['wins_pct'],'%')} | "
                         f"{v['closed_trade_count']} | {_num(v['external_deposits_usd'])} | "
                         f"{_num(v['final_equity_usd'])} | {v['integrity'].get('status','—')} |")
        lines += ["", f"Coverage: `{json.dumps(p['coverage'],ensure_ascii=False,default=str)}`.", ""]
    lines += ["## Interpretation limits", "",
              "- Price and volume are split-adjusted. The nominal $5 screen and per-share fees are approximations, "
              "because historical raw prices and independently verified split/corporate-action detail are unavailable for the full archive.",
              "- The static archive is not a point-in-time security master. Price/liquidity screens do not eliminate survivorship bias or ticker reuse.",
              "- Missing input bars and insufficient history do not equal valid no-signal sessions. A held missing path is disclosed as sensitivity.",
              "- Positions marked at cutoff are not treated as closed. Profit factor and win rate are on closed positions only.",
              "- The 2025–2026 slice is the requested later historical period, not genuinely untouched market evidence.",
              "- A historical win rate or return cannot guarantee future execution or profitability.", ""]
    return "\n".join(lines)


def write_report(report, out):
    out.mkdir(parents=True,exist_ok=True)
    j,m=out/"daily-mean-reversion-research.json",out/"daily-mean-reversion-research.md"
    j.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False,default=str)+"\n",encoding="utf-8")
    m.write_text(markdown(report),encoding="utf-8")
    return j,m


def add_arguments(p):
    p.add_argument("--archive",type=Path,required=True,help="local verified daily OHLCV ZIP")
    p.add_argument("--out-dir",type=Path,required=True,help="local research output directory")
    p.set_defaults(fn=command)


def command(args):
    from .daily_mean_data import load_daily_mean
    from .daily_mean_reversion import run_replay

    print("Scanning the full daily archive; no market or broker connection.",flush=True)
    dataset=load_daily_mean(args.archive)
    print("Archive coverage:",json.dumps(dataset.coverage,default=str),flush=True)
    runs={}
    for key,label,start,end in PERIODS:
        print(f"Running {label}: independent RSI-2 and 3-down portfolios, with and without contributions.",flush=True)
        runs[key]=run_replay(dataset,start=start,end=end)
        print("  "+", ".join(f"{k}={len(v['trades'])}" for k,v in runs[key]["variants"].items()),flush=True)
    report=make_report(runs,dataset.metadata,dataset.coverage)
    audit_trade_extremes(report,lambda sym,d:dataset.bars_by_symbol.get(sym,{}).get(d))
    print("Wrote "+", ".join(map(str,write_report(report,args.out_dir))),flush=True)
