"""[DOT] Offline-only strict RSI-2 limit-dip research; no broker or production I/O."""
from __future__ import annotations

import json
from pathlib import Path

from .research_daily_swing import PERIODS, analyze_equity, trade_stats

VARIANTS = ("open_no_dca", "open_dca", "limit_no_dca", "limit_dca")


def make_report(runs, metadata, coverage):
    periods = {}
    for key, label, start, end in PERIODS:
        result = runs[key]
        variants = {}
        for name in VARIANTS:
            v = result["variants"][name]
            nav = analyze_equity(v["equity_curve"], 6000.)
            stats = trade_stats(v["trades"], nav["complete_month_count"], nav["monthly_time_weighted_returns"])
            worst = stats.pop("worst_10_by_net_pct")[:5]
            stats.pop("best_10_by_net_pct")
            variants[name] = {
                **nav, **stats, "worst_5_by_net_pct": worst,
                "nominal_pf_gate": stats["profit_factor"] is not None and stats["profit_factor"] > 1.4,
                "rejections": v["rejections"], "cash_flows": v["cash_flows"],
                "open_positions": v["open_positions"],
                "integrity": {k: v[k] for k in ("status","metrics_are_sensitivity","unresolved","quarantined_positions",
                                                  "last_verified_equity","price_basis")},
            }
        periods[key] = {"label": label, "start_requested": start.isoformat(), "end_requested": end.isoformat(),
                        "coverage": result["coverage"], "variants": variants}
    gates = {name: all(p["variants"][name]["nominal_pf_gate"] for p in periods.values()) for name in VARIANTS}
    return {
        "schema_version": "1.0.0", "mode": "OFFLINE_RESEARCH_ONLY", "execution": "SIMULATED_ONLY",
        "trading_enabled": False, "archive": metadata, "coverage": coverage, "periods": periods,
        "nominal_pf_above_1_4_all_periods": gates,
        "protocol": {"initial_usd": 6000, "monthly_deposit_usd_in_dca": 550, "max_positions": 4,
                     "risk_fraction_per_trade": .015, "leverage": False,
                     "market_filter": "SPY close > SMA200 on closed signal bar",
                     "stock_filter": "close > SMA200; price >= $10; avg20 dollar volume >= $20M; daily return > -10%; Wilder RSI2 < 5; close < SMA5",
                     "entry_open": "t+1 actual open + 8 bps adverse",
                     "entry_limit": "t+1 day-only limit = same-basis close[t]*0.985; opening price improvement capped by limit after adverse 8 bps; if open > limit, low<=limit modeled at limit; no queue/spread evidence",
                     "allocation": "rank lower RSI then ticker at t; reserve full limit price and fee and slot for submitted order before reading low; don't reallocate unfilled or price-improvement savings on t+1",
                     "stop": "actual simulated entry minus 1.5*ATR14; immediate; assume stop after limit entry when same-day low crosses it; later gap uses open; negative stop after extreme gap => immediate opening liquidation",
                     "exit": "close above SMA5 exits next exchange open; fourth held session (including entry) exits close; protective stop before all other exits",
                     "commissions": "$0.005 per share per execution, $1 minimum", "sell_slippage_pct": .08,
                     "drawdown": "time-weighted close-to-close NAV; no intraday equity", "cashflow": "deposits excluded from time-weighted return",
                     "limitations": ["static ticker universe; split-adjusted price/volume; raw-price floor and per-share fee approximations when raw unavailable",
                                     "limit touch does not prove fill; daily OHLC cannot verify intraday sequence or queue; stop fills are assumptions",
                                     "missing path/possible corporate actions sensitivity only; no live data/order/production mutation",
                                     "historical reused periods; threshold PF > 1.4 is nominal, not statistical significance or out-of-sample proof"]},
    }


def _fmt(v, suffix=""):
    return "NOT_AVAILABLE" if v is None else f"{v:,.3f}{suffix}"


def markdown(report):
    arc = report["archive"]
    lines = ["# Strict RSI-2 — Open vs Limit Dip [DOT]", "",
             "**Offline simulation only. No production or broker changes.**", "",
             f"Archive records: {arc.get('archive_rows', 'NOT_AVAILABLE')}; symbols: {arc.get('archived_symbols','NOT_AVAILABLE')}; SHA256: `{arc.get('source_sha256','NOT_AVAILABLE')}`; exact verified: {arc.get('archive_exact_verified', False)}.", "",
             "All windows are independent $6,000 books; DCA adds $550 monthly. PF > 1.4 in every window is a nominal gate only.", "",
             "Protocol: "+json.dumps(report["protocol"],ensure_ascii=False), ""]
    for p in report["periods"].values():
        lines += [f"## {p['label']}", "", "| Variant | Trades | Win % | Avg month % | CAGR % | PF | DD % | Avg trade % | Deposits USD | Ending USD | Net USD | Path |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for n,v in p["variants"].items():
            cols = [v.get("closed_trade_count"),v.get("wins_pct"),v.get("mean_monthly_return_pct"),v.get("cagr_pct"),v.get("profit_factor"),
                    v.get("max_drawdown_pct"),v.get("avg_net_trade_pct"),v.get("external_deposits_usd"),v.get("final_equity_usd"),v.get("net_pnl_less_contributions_usd")]
            lines.append("| "+n+" | "+" | ".join(_fmt(x) for x in cols)+" | "+v["integrity"]["status"]+" |")
        for n,v in p["variants"].items():
            lines += ["", f"### {n} — five worst trades by net return %", "",
                      "| Symbol | Entry date / phase | Exit date | Net % | Net USD | Exit reason |",
                      "|---|---|---|---:|---:|---|"]
            for t in v["worst_5_by_net_pct"]:
                lines.append(f"| {t['symbol']} | {t['entry_date']} / {t['entry_phase']} | {t['exit_date']} | {_fmt(t['net_return_pct'])} | {_fmt(t['net_pnl'])} | {t['exit_reason']} |")
            lines += ["", "Rejections / order outcomes: "+json.dumps(v["rejections"]), ""]
        lines += ["Coverage: "+json.dumps(p["coverage"]), ""]
    lines += ["## Nominal PF gate across all periods", "", json.dumps(report["nominal_pf_above_1_4_all_periods"]), ""]
    return "\n".join(lines)


def add_arguments(p):
    p.add_argument("--archive", type=Path, required=True, help="local daily OHLCV ZIP/Parquet/CSV")
    p.add_argument("--out-dir", type=Path, required=True, help="local research outputs")
    p.set_defaults(fn=command)


def command(args):
    from .daily_mean_data import load_daily_mean
    from .daily_mean_reversion import run_replay
    dataset = load_daily_mean(args.archive, strict_rsi2=True)
    print("Archive coverage:", json.dumps(dataset.coverage), flush=True)
    runs = {}
    for key,label,start,end in PERIODS:
        print("Replay", label, flush=True)
        runs[key] = run_replay(dataset, start=start, end=end, rsi2_limit=True)
    report = make_report(runs,dataset.metadata,dataset.coverage)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/"rsi2-limit-research.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    (args.out_dir/"rsi2-limit-research.md").write_text(markdown(report),encoding="utf-8")
    print("Wrote strict RSI2 A/B reporting to", args.out_dir, flush=True)
