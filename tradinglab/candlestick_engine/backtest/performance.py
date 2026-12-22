"""Causal walk-forward reporting and cost scenarios for offline replay [DOT].

This module never requests brokerage access. A historical fee scenario is not
evidence of actual fills, nor can a proxy archive certify trading readiness.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal as D, ROUND_CEILING
from math import isfinite
from statistics import mean, median, stdev
from math import sqrt

import pandas as pd


RISK_FRACTION = .0075
START = "2025-01-01"
END = "2026-12-31"
VARIANTS = ((15, 1.5), (15, 1.8), (60, 1.5), (60, 1.8))


def cents(amount: D) -> float:
    return float(amount.quantize(D(".01"), rounding=ROUND_CEILING))


@dataclass(frozen=True)
class EquityCosts:
    name: str
    slip_bps: float
    # Apply the June 2026 Alpaca NMS schedule uniformly as a sensitivity,
    # NOT a reconstruction of changing historical fees.
    sec_rate: str = ".00002060"
    taf_rate: str = ".000195"
    taf_cap: str = "9.79"
    cat_rate: str = ".000003"

    def fees(self, qty: int, price: float, side: str) -> float:
        if side not in {"BUY", "SELL"} or qty <= 0 or price <= 0:
            raise ValueError("invalid modeled execution")
        q, p = D(qty), D(str(price))
        fee = cents(q * D(self.cat_rate))
        if side == "SELL":
            # Conservative rounding per execution rather than daily aggregation.
            fee += cents(q*p*D(self.sec_rate))
            fee += min(cents(q*D(self.taf_rate)), float(self.taf_cap))
        return fee

    @property
    def slip(self):
        return self.slip_bps / 10_000


EQUITY_COSTS = tuple(EquityCosts(f"alpaca_snapshot_{b}bps", b) for b in (3, 10, 15))


def crypto_cost_fraction(*, maker_proven: bool = False) -> float:
    """Tier-one per-side fee plus 5 bps adverse slippage; taker absent evidence.

    Only exposes the scenario; crypto replay needs a distinct fractional,
    continuous-market ledger and OHLC cannot establish the maker side.
    """
    return (.0015 if maker_proven is True else .0025) + .0005


def metrics(curve, trades, initial: float, *, start: str, end: str,
            covered_months=()):
    """Session-end cash equity and per-trade (net P&L USD, planned risk USD).

    No deposits/withdrawals. First month uses initial equity; absent coverage is
    NOT zero return. Full requested months only are eligible for statistics.
    DD sampling is explicitly session-end and may understate intraday risk.
    """
    if initial <= 0 or not isfinite(initial) or start > end:
        raise ValueError("invalid range or balance")
    if any(a[0] >= b[0] for a,b in zip(curve,curve[1:])):
        raise ValueError("curve must be chronological and unique")
    if any(not start <= d <= end or v < 0 or not isfinite(v) for d,v in curve):
        raise ValueError("invalid curve data")
    if any(r <= 0 or not isfinite(r) or not isfinite(p) for p,r in trades):
        raise ValueError("invalid realized trade")
    months = pd.period_range(start, end, freq="M")
    balances = {str(pd.Period(d,freq="M")):v for d,v in curve}
    coverage = set(covered_months)
    prev = initial
    monthly = []
    for m in months:
        key = str(m)
        val = balances.get(key)
        complete = (key in coverage and val is not None
                    and m.start_time.date() >= date.fromisoformat(start)
                    and m.end_time.date() <= date.fromisoformat(end))
        pct = 100*(val/prev-1) if complete and prev is not None and prev>0 else None
        monthly.append({"month":key,"return_pct":pct,"complete_coverage":complete})
        prev = val if complete else None
    returns = [m["return_pct"] for m in monthly if m["return_pct"] is not None]
    monthly_std=stdev(returns) if len(returns)>=2 else 0.
    downside=sqrt(mean([min(x,0.)**2 for x in returns])) if returns else 0.
    sharpe=sqrt(12)*mean(returns)/monthly_std if monthly_std>0 else None
    sortino=sqrt(12)*mean(returns)/downside if len(returns)>=2 and downside>0 else None
    gp = sum(max(p,0) for p,r in trades)
    gl = sum(max(-p,0) for p,r in trades)
    peak=initial; drawdown=0.
    for _,v in curve:
        peak=max(peak,v);drawdown=max(drawdown,1-v/peak)
    pf=gp/gl if gl>0 else None
    er=mean([p/r for p,r in trades]) if trades else None
    return {"trades":len(trades), "monthly":monthly,
            "complete_months":sum(m["complete_coverage"] for m in monthly),
            "return_months":len(returns),
            "mean_month_pct":mean(returns) if returns else None,
            "median_month_pct":median(returns) if returns else None,
            "annualized_monthly_sharpe_zero_rf":sharpe,"annualized_monthly_sortino_zero_target":sortino,
            "worst_month_pct":min(returns) if returns else None,
            "net_expectancy_R":er,"profit_factor":pf,
            "max_session_end_drawdown_pct":drawdown*100,
            "drawdown_frequency":"SESSION_END",
            "thresholds_met":bool(pf is not None and pf>=1.45 and er is not None and er>=.25 and drawdown<.12),
            "trading_enabled":False,"promotion_eligible":False}


def walk_forward_folds():
    """Predeclared, expanding training; tests never overlap.

    Historical 2025 training and 2025H2 validation; two 2026 halves are
    independent test windows for their own fold. 2026 H1 only becomes
    validation in the second fold after finishing its own test.
    """
    return (
        {"train":("2025-01-01","2025-06-30"),"validation":("2025-07-01","2025-12-31"),"test":("2026-01-01","2026-06-30")},
        {"train":("2025-01-01","2025-12-31"),"validation":("2026-01-01","2026-06-30"),"test":("2026-07-01","2026-12-31")},
    )


def select_variant(validation):
    """Rank only validation metrics, never test results; abstain if incomplete."""
    scored=[]
    for key,data in validation.items():
        if (data.get("return_months")!=6 or data.get("trades",0)<20
                or not data.get("thresholds_met")):
            continue
        scored.append((data["net_expectancy_R"], data["profit_factor"], key))
    return sorted(scored,key=lambda x:(-x[0],-x[1],x[2]))[0][2] if scored else None


def main():
    """Run the predeclared comparisons on a local minute archive."""
    import argparse
    from collections import Counter, defaultdict
    from itertools import groupby
    import json
    from pathlib import Path

    from ...core import calendar
    from ...vwap_pullback_data import MinuteArchive
    from ..replay import prepare_symbol, run_portfolio

    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",required=True)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--symbols",nargs="+")
    ap.add_argument("--configured-risk",action="store_true",help="Apply strict ADX and configured portfolio risk limits")
    ap.add_argument("--alpha-enhancements",action="store_true")
    ap.add_argument("--extended-patterns",action="store_true")
    ap.add_argument("--quant-models",action="store_true")
    args=ap.parse_args()
    if (args.alpha_enhancements or args.extended_patterns or args.quant_models) and not args.configured_risk:
        ap.error("new research variants require configured portfolio limits")
    if args.quant_models and not args.alpha_enhancements:ap.error("quant models require alpha comparison")
    risk_config=None
    if args.configured_risk:
        from ..risk_config import load_risk_config
        risk_config=load_risk_config()
    ar=MinuteArchive(args.archive)
    candidates=defaultdict(list)
    quality=defaultdict(Counter)
    by_symbol={};alpha_frames={};extended_candidates=[]
    # Include prior close/ATR and minute warmup, never trade before START.
    for sym,sessions in groupby(ar.sessions("2024-09-01",END,symbols=args.symbols),key=lambda s:s.symbol):
        ss=list(sessions)
        for row in ss:
            if str(row.session_date)>=START:
                quality[str(row.session_date)][row.status]+=1
        by_symbol[sym]={}
        for tf in (15,60):
            cs,count=prepare_symbol(ss,tf,alpha_frames=alpha_frames if args.alpha_enhancements else None, include_quant=args.quant_models)
            candidates[tf].extend(cs)
            by_symbol[sym][str(tf)]=dict(count)
        if args.extended_patterns:
            ec,ex=prepare_symbol(ss,15,include_extended_patterns=True)
            extended_candidates.extend(ec);by_symbol[sym]["extended_15"]=dict(ex)
        print("SYMBOL",sym,by_symbol[sym],flush=True)
    alpha_candidates={};alpha_diagnostics={}
    if args.alpha_enhancements:
        from .alpha_pipeline import prepare_universe,grade_candidates
        if alpha_frames:
            a=min(f.index[0] for f in alpha_frames.values())
            b=max(f.index[-1] for f in alpha_frames.values())
            tapes=prepare_universe(alpha_frames,by_symbol,a,b)
            for tf in (15,60):
                alpha_candidates[tf],counts,coverage=grade_candidates(candidates[tf],tapes)
                alpha_diagnostics[str(tf)]={"reasons":counts,"rank_coverage":coverage}
        else:alpha_candidates={15:[],60:[]}

    observed_months=[]
    full_universe_months=[]
    month_coverage=[]
    for m in pd.period_range(START,END,freq="M"):
        days=[str(d) for d in calendar.trading_days(m.start_time.date(),m.end_time.date())]
        valid=sum(quality[d]["complete"]>0 for d in days)
        full=sum(quality[d]["complete"]==len(by_symbol) and bool(by_symbol) for d in days)
        if valid==len(days):observed_months.append(str(m))
        if full==len(days):full_universe_months.append(str(m))
        month_coverage.append({"month":str(m),"expected_market_sessions":len(days),
                               "any_symbol_complete":valid,"all_requested_symbols_complete":full,
                               "symbol_session_quality":dict(sum((quality[d] for d in days),Counter()))})

    def run(start,end,tf,rvol,cost,proxy=False,research_arm="base"):
        days=[str(d) for d in calendar.trading_days(date.fromisoformat(start),date.fromisoformat(end))]
        # Stats on the available retrospective universe, not complete market data.
        selected=(extended_candidates if research_arm=="extended" else alpha_candidates[tf]
                  if research_arm in {"alpha_fixed","alpha_confidence","alpha_quant_filter","alpha_quant_kelly"} else candidates[tf])
        return run_portfolio([c for c in selected if start<=c.day<=end],days,
                             "active",proxy,cost.slip_bps,
                             initial=float(risk_config.initial_capital) if risk_config else 6000.,
                             risk_fraction=float(risk_config.risk_per_trade) if risk_config else RISK_FRACTION,
                             min_rvol=rvol,costs=cost,performance_range=(start,end),
                             covered_months=observed_months,risk_limits=risk_config,
                             max_adx=40 if risk_config else None,
                             alpha_mode=research_arm in {"alpha_confidence","alpha_quant_filter","alpha_quant_kelly"},
                             quant_mode=research_arm in {"alpha_quant_filter","alpha_quant_kelly"},
                             kelly_mode=research_arm=="alpha_quant_kelly")

    def key(tf,rvol):return f"{tf}m_rvol{rvol:.1f}"
    arms={}
    for cost in EQUITY_COSTS:
        arms[cost.name]={key(tf,rv)+("_screen_proxy" if proxy else "_all_archive"):run(START,END,tf,rv,cost,proxy) for tf,rv in VARIANTS for proxy in (False,True)}
    research_arms={}
    if args.alpha_enhancements:
        for cost in EQUITY_COSTS:
            research_arms[cost.name]={f"{arm}_{tf}m":run(START,END,tf,1.5,cost,True,arm)
                for tf in (15,60) for arm in ("alpha_fixed","alpha_confidence")}
            if args.quant_models:
                research_arms[cost.name].update({f"{arm}_{tf}m":run(START,END,tf,1.5,cost,True,arm)
                    for tf in (15,60) for arm in ("alpha_quant_filter","alpha_quant_kelly")})
    if args.extended_patterns:
        for cost in EQUITY_COSTS:
            research_arms.setdefault(cost.name,{})["extended_15m"]=run(START,END,15,1.5,cost,True,"extended")
    folds=[]
    for parts in walk_forward_folds():
        train={key(tf,rv):run(*parts["train"],tf,rv,EQUITY_COSTS[-1]) for tf,rv in VARIANTS}
        validation={key(tf,rv):run(*parts["validation"],tf,rv,EQUITY_COSTS[-1]) for tf,rv in VARIANTS}
        selected=select_variant({k:r["performance"] for k,r in validation.items()})
        test={}
        if selected is not None:
            tf,rv=next((t,r) for t,r in VARIANTS if key(t,r)==selected)
            test={cost.name:run(*parts["test"],tf,rv,cost) for cost in EQUITY_COSTS}
        folds.append({"partitions":parts,"train":train,"validation":validation,
                      "selection_rule":"validation only; 15bps; >=20 trades and 6 observed months; threshold pass, rank expectancy then PF",
                      "selected":selected,"test":test,"status":"RESEARCH" if selected else "ABSTAIN"})
    extension_folds=[]
    if research_arms:
        names=["base"] + (["alpha_fixed","alpha_confidence"] if args.alpha_enhancements else []) + (["alpha_quant_filter","alpha_quant_kelly"] if args.quant_models else []) + (["extended"] if args.extended_patterns else [])
        for f in walk_forward_folds():
            extension_folds.append({"partitions":f,"selection":"PREDECLARED_HYPOTHESIS_COMPARISON_NO_SELECTION",
                "primary_15m":{period:{arm:run(*f[period],15,1.5,EQUITY_COSTS[-1],True,arm) for arm in names}
                                for period in ("train","validation","test")}})
    report={"mode":"OFFLINE_RESEARCH","trading_enabled":False,"promotion_eligible":False,
            "risk_fraction":float(risk_config.risk_per_trade) if risk_config else RISK_FRACTION,"period":[START,END],
            "configured_risk":bool(risk_config),"primary_equity_timeframe":"15m",
            "research_extensions":research_arms,"alpha_diagnostics":alpha_diagnostics,"extension_folds":extension_folds,
            "strict_adx_lt":40 if risk_config else None,
            "coverage_scope":"Retrospective equity symbols; reported observed months require at least one complete symbol per expected session, not complete universe",
            "full_universe_months":full_universe_months,"month_coverage":month_coverage,
            "source":ar.metadata,"symbol_coverage":by_symbol,"comparisons":arms,"walk_forward":folds,
            "cost_model":{"stock":"June 2026 NMS Alpaca fee snapshot held fixed throughout; SEC/TAF/CAT rounded per execution conservatively; 3/10/15bps each side applied to modeled economics, not claims of executable price. No account-specific charges.",
                          "references":["https://files.alpaca.markets/disclosures/library/BrokFeeSched.pdf","https://docs.alpaca.markets/us/docs/regulatory-fees","https://docs.alpaca.markets/us/docs/crypto-fees"],
                          "crypto":{"status":"NOT_AVAILABLE","maker_fee":.0015,"taker_fee":.0025,"slippage_each_side":.0005,"default_total_each_side":crypto_cost_fraction()}},
            "limitations":["No full market, premarket, quotes, borrow or live acceptance evidence; long-only equity replay. Split-adjusted and feed not recorded per row.",
                           "Thresholds are research screening only. Daily-session-end realized equity understates potential intraday drawdown; no deploy promotion.",
                           "The 24-month requested period includes December 2026 whose final session data is absent in the pinned archive. Missing days may not yield eligible monthly returns.",
                           "Walk-forward uses predeclared expanding folds and never ranks on a test period. Previously examined 2025–26 archive is not a fresh independent holdout. Training is diagnostic; selection is validation-only; abstention is valid.",
                           "Daily screen is an approximate prior-day price/ADV/ATR proxy; all archive arm is the benchmark. Walk-forward selects on all-archive only, not on the retrospective screen. Active exits use identical preexisting replay engine and five-minute management regardless of entry timeframe. Cost scenario is not exact historical account billing."]}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,allow_nan=False,indent=2))
    print("PERFORMANCE_OUTPUT",args.out,flush=True)
    def compact(r):
        p=r["performance"]
        return {k:r[k] for k in ("trades","win_rate_pct","return_pct","end_usd")} | {
            k:p[k] for k in ("return_months","mean_month_pct","median_month_pct",
                             "worst_month_pct","net_expectancy_R","profit_factor","annualized_monthly_sharpe_zero_rf","annualized_monthly_sortino_zero_target",
                             "max_session_end_drawdown_pct","thresholds_met")} | {"risk_guard":r.get("risk_guard"),"unqualified_adx":r["rejected"].get("adx_strict",0),"alpha_tiers":r.get("research_alpha_tiers"),"kelly":r.get("kelly_decisions"),"quant_rejected":r["rejected"].get("quant_filter",0)}
    summary={"comparisons":{cost:{k:compact(r) for k,r in variants.items()} for cost,variants in arms.items()},
             "folds":[{"partitions":f["partitions"],"selected":f["selected"],
                       "validation":{k:compact(r) for k,r in f["validation"].items()},
                       "test":{k:compact(r) for k,r in f["test"].items()}} for f in folds],
             "coverage":month_coverage,"full_universe_months":full_universe_months,
             "research_extensions":{cost:{k:compact(r) for k,r in variants.items()} for cost,variants in research_arms.items()},"alpha_diagnostics":alpha_diagnostics,
             "extension_folds":[{"partitions":f["partitions"],"primary_15m":{period:{k:compact(v) for k,v in arms.items()} for period,arms in f["primary_15m"].items()}} for f in extension_folds],
             "promotion_eligible":False,"trading_enabled":False,"configured_risk":bool(risk_config)}
    print("PERFORMANCE_JSON",json.dumps(summary,allow_nan=False,separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
