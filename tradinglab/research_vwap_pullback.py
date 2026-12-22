"""Research-only wrapper and report generation for the VWAP pullback replay."""
from __future__ import annotations

from collections import Counter
from datetime import date
import json
from math import fsum
from pathlib import Path

PERIODS = (
    ("in_sample", "2016–2022", date(2016, 1, 4), date(2022, 12, 31)),
    ("validation", "2023–2024", date(2023, 1, 1), date(2024, 12, 31)),
    ("out_of_sample", "2025–2026", date(2025, 1, 1), date(2026, 12, 18)),
)
SLIPPAGE_BPS = (10, 15)
TARGETS = ("1.5R", "2R", "EOD")
INITIAL_EQUITY = 10_000.0


def _date(d):
    return d if isinstance(d, date) else date.fromisoformat(d)


def trade_metrics(trades):
    """Zero executions are not a measured 0% average or a PF of zero."""
    net = [t["net_pnl"] for t in trades]
    n = len(net)
    wins = sum(x > 0 for x in net)
    gain = fsum(x for x in net if x > 0)
    loss = -fsum(x for x in net if x < 0)
    def average(feature):
        values = [feature(t) for t in trades]
        return fsum(values) / len(values) if values else None
    return {
        "trade_count": n, "wins": wins, "losses": sum(x < 0 for x in net), "net_pnl_usd": fsum(net),
        "win_rate_pct": 100 * wins / n if n else None,
        "mean_trade_pct": average(lambda t: 100 * t["net_pnl"] / (t["entry_price"] * t["qty"])),
        "mean_r": average(lambda t: t["net_pnl"] / t["risk_usd"]),
        "profit_factor": gain / loss if loss else None,
        "profit_factor_state": "measured" if loss else ("no_losses" if gain else "not_measured"),
    }


def _bucket(rows, signals):
    # Unit: one symbol-date. Market-day rollups are separate.
    counts = Counter()
    day_states = {}
    for row in rows:
        label = str(row["status"])
        sym, ds = row["symbol"], str(row["session_date"])
        day_states.setdefault(ds, Counter())
        tag = "valid_with_signal" if label == "valid" and (sym, ds) in signals else (
                "valid_no_signal" if label == "valid" else label)
        counts[tag] += 1
        day_states[ds][tag] += 1
    day_counts = Counter()
    for c in day_states.values():
        ok = c["valid_with_signal"] + c["valid_no_signal"]
        total = sum(c.values())
        if ok == 0:
            state = "none_valid"
        elif ok < total:
            state = "partial_with_signal" if c["valid_with_signal"] else "partial_no_observed_signal"
        else:
            state = "complete_with_signal" if c["valid_with_signal"] else "complete_no_signal"
        day_counts[state] += 1
    return {"symbol_sessions": dict(sorted(counts.items())), "market_sessions": dict(sorted(day_counts.items()))}


def make_report(replays, universe, *, metadata, initial_equity):
    """Build immutable split/variant summaries; no strategy research is selected post hoc."""
    periods = {}
    for key, label, start, end in PERIODS:
        if key not in replays:
            continue
        variants_by_slippage = {}
        for bps, result in sorted(replays[key].items()):
            raw_coverage = result["coverage"]
            sigs = {(s["symbol"], str(s["session_date"])) for s in result["signals"]}
            coverage = _bucket(raw_coverage, sigs)
            complete = sum(coverage["market_sessions"].get(k, 0) for k in
                           ("complete_with_signal", "complete_no_signal"))
            checked_days = sum(coverage["market_sessions"].values())
            valid = any(k.startswith("valid_") and v for k, v in coverage["symbol_sessions"].items())
            variants = {}
            for target in TARGETS:
                v = result["variants"][target]
                trades = v["trades"]
                group = {}
                for cohort in ("stock", "etf"):
                    group[cohort] = trade_metrics([t for t in trades if universe[t["symbol"]] == cohort])
                    group[cohort]["coverage"] = _bucket(
                        [r for r in raw_coverage if universe[r["symbol"]] == cohort], sigs)
                variants[target] = {
                    **trade_metrics(trades), "cohorts": group,
                    "initial_equity_usd": initial_equity if valid else None,
                    "final_equity_usd": v["final_equity"] if valid else None,
                    "portfolio_return_pct": 100 * (v["final_equity"] / initial_equity - 1) if valid else None,
                    "max_drawdown_pct": v["max_drawdown_pct"] if valid else None,
                    "eligible_entries_before_portfolio_limits": v.get("eligible_entries"),
                    "drawdown_basis": v["drawdown_basis"],
                    "entry_rejections": v["entry_rejections"],
                    "exit_reasons": dict(Counter(t["exit_reason"] for t in trades)),
                    "days_with_executions": len({str(t["session_date"]) for t in trades}),
                }
            variants_by_slippage[str(bps)] = {
                "state": "no_valid_data" if not valid else ("complete" if complete == checked_days else "partial"),
                "coverage": coverage, "strategy_candidates": len(sigs), "variants": variants,
                "signal_states": dict(Counter(r.get("signal_state", r["status"]) for r in raw_coverage)),
                "atr_warmup": dict(Counter(str(r.get("atr_5m_warmup")) for r in raw_coverage)),
            }
        periods[key] = {"label": label, "from": start.isoformat(), "to": end.isoformat(),
                        "slippage_bps_per_fill": variants_by_slippage}
    return {
        "schema_version": "1.0.0", "mode": "OFFLINE_RESEARCH_ONLY", "execution": "SIMULATED_FILL_ONLY",
        "trading_enabled": False, "archive": metadata,
        "requested_universe": dict(Counter(universe.values())), "periods": periods,
        "coverage_policy": "complete eligible symbol-session replay; excluded gaps can alter portfolio admissions",
        "model": {
            "commission_usd_per_share_per_side": .0035, "minimum_commission_usd_per_order": .35,
            "max_daily_entries": 2, "risk_fraction": .01, "initial_equity_usd": initial_equity,
            "timing": "closed minute confirmation, next contiguous regular-session minute open",
            "intrabar_conflict": "stop first", "comparison": "independent portfolio per split, exit and slippage",
            "atr": "Wilder ATR14 on completed 5m bars, seeded with previous session when available; daily ATR14 before session open",
            "vwap": "cumulative typical price times volume from current regular-session open; not tick VWAP",
            "cohorts": "subsets of the shared portfolio, not independent portfolios",
            "fixed_universe_limitation": "not point-in-time constituent selection; historical survivorship possible",
            "fills": "hypothetical; minute OHLCV cannot verify spread, queue position, halt or fills",
        },
    }


def markdown(report):
    def number(x, suffix=""):
        return "—" if x is None else f"{x:,.2f}{suffix}"
    lines = ["# VWAP Pullback — Offline Research", "",
             "**Simulated only.** Production scanner, alerts and broker are not used.", ""]
    archive = report["archive"]
    if archive.get("source_artifact"):
        lines.extend((f"Archive artifact: `{archive['source_artifact']}` · SHA-256 `{archive['source_sha256']}`", ""))
    for period in report["periods"].values():
        lines.extend((f"## {period['label']} ({period['from']} to {period['to']})", ""))
        for bps, view in period["slippage_bps_per_fill"].items():
            lines.extend((f"### {int(bps)/100:.2f}% adverse slippage per fill · {view['state']}", "",
              "Symbol sessions: " + ", ".join(f"{k}={v:,}" for k, v in view["coverage"]["symbol_sessions"].items()),
              "Market sessions: " + ", ".join(f"{k}={v:,}" for k, v in view["coverage"]["market_sessions"].items()),
              f"Candidates before execution and portfolio checks: {view['strategy_candidates']:,}.", "",
              "| Exit | Trades | Win rate | Mean trade | Mean R | Profit factor | Max drawdown | Portfolio |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"))
            for exit_, r in view["variants"].items():
                pf = "No losses" if r["profit_factor_state"] == "no_losses" else number(r["profit_factor"])
                lines.append(f"| {exit_} | {r['trade_count']:,} | {number(r['win_rate_pct'],'%')} | "
                             f"{number(r['mean_trade_pct'],'%')} | {number(r['mean_r'])} | {pf} | "
                             f"{number(r['max_drawdown_pct'],'%')} | {number(r['portfolio_return_pct'],'%')} |")
            lines.extend(("", "| Exit | Cohort | Trades | Win rate | Mean trade | Mean R | Profit factor | Net USD |",
                          "|---|---|---:|---:|---:|---:|---:|---:|"))
            for exit_, r in view["variants"].items():
                for group, c in r["cohorts"].items():
                    pf = "No losses" if c["profit_factor_state"] == "no_losses" else number(c["profit_factor"])
                    lines.append(f"| {exit_} | {group} | {c['trade_count']:,} | {number(c['win_rate_pct'],'%')} | "
                                 f"{number(c['mean_trade_pct'],'%')} | {number(c['mean_r'])} | {pf} | "
                                 f"{number(c['net_pnl_usd'])} |")
            lines.append("")
    lines += ["## Limitations", "",
              "- Results use a fixed archive universe. “Out of sample” labels the requested 2025–2026 calendar slice, not an untouched dataset; prior research already examined parts of this archive.",
              "- Missing/invalid sessions are not no-signal sessions. This complete-symbol-session replay conditions on recorded coverage; on partial market days the reported portfolio may admit different trades than a fully observed one.",
              "- Quote spread and tradability cannot be observed from these minute bars.",
              "- Drawdown uses minute-close marks; this is not the worst unobserved intraminute equity.",
              "- The supplied archive requests Alpaca SIP, but fallback to IEX was possible and feed is not recorded per row.",
              "- Prices are split-adjusted; $2 and per-share commission tests reflect that observed historical price basis.",
              "- Cohort statistics reflect trades admitted by the shared portfolio. They are not independent cohort returns."]
    return "\n".join(lines) + "\n"


def write_report(report, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "vwap-pullback-research.json"
    md_path = out_dir / "vwap-pullback-research.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(markdown(report), encoding="utf-8")
    return json_path, md_path


def add_arguments(parser):
    def positive(value):
        from argparse import ArgumentTypeError
        from math import isfinite
        v = float(value)
        if not isfinite(v) or v <= 0:
            raise ArgumentTypeError("positive finite value required")
        return v
    parser.add_argument("--archive", type=Path, required=True, help="path to the verified, local fixed universe archive")
    parser.add_argument("--out-dir", type=Path, required=True, help="local output directory; not a website publisher")
    parser.add_argument("--allow-unverified-input", action="store_true", help="label a different local input as exploratory")
    parser.add_argument("--initial-equity", type=positive, default=INITIAL_EQUITY, help="starting USD equity per experiment (default: 10000)")
    parser.set_defaults(fn=command)


def command(args):
    from .vwap_pullback import PreparedReplay, prepare, run_replay
    from .vwap_pullback_data import open_archive

    archive = open_archive(args.archive)
    if not archive.metadata.get("source_archive_verified") and not args.allow_unverified_input:
        raise SystemExit("Archive fingerprint is not the verified 39-symbol snapshot. Use the exact snapshot, or explicitly allow exploratory input.")
    replays = {}
    print("Validating the fixed archive and scanning completed minutes (all periods)", flush=True)
    all_sessions = prepare(archive.sessions(PERIODS[0][2], PERIODS[-1][3]))
    for key, label, start, end in PERIODS:
        print(f"Replaying {label}", flush=True)
        a, b = start.isoformat(), end.isoformat()
        raw = PreparedReplay(
            {day: candidates for day, candidates in all_sessions.candidates_by_day.items() if a <= day <= b},
            [row for row in all_sessions.coverage if a <= row["session_date"] <= b],
        )
        replays[key] = {bps: run_replay(raw, initial_equity=args.initial_equity, slippage_bps=bps)
                        for bps in SLIPPAGE_BPS}
        print(f"  {len(raw.coverage):,} symbol-sessions; "
              f"{len(replays[key][10]['signals']):,} confirmed candidates", flush=True)
    json_path, md_path = write_report(make_report(replays, archive.universe, metadata=archive.metadata,
                                                initial_equity=args.initial_equity), args.out_dir)
    print(f"Simulated research reports: {json_path} and {md_path}", flush=True)
