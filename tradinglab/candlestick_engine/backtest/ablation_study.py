"""Independent single-factor ablation, offline only [DOT]."""
from __future__ import annotations
import argparse, json
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import groupby
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

from ...core import calendar
from ...vwap_pullback_data import MinuteArchive
from ..features import compute_features
from ..alpha_enhancements import prepare_alpha_tape
from ..confluence import signal_identity
from ..risk_config import load_risk_config
from ..replay import Candidate, rounded, find_entry, exit_paths, run_portfolio
from .performance import EQUITY_COSTS, START

ARMS=("raw","location","rvol","mtf_ema50","session","trend_pullback","mean_reversion")
ENTRIES=("next_open","next_bar_break")
EXITS=("fixed","active")
TIMEFRAMES=(15,60)
ET=ZoneInfo("America/New_York")


def make_features(sessions,minutes):
    """Full regular-session buckets anchored to each actual market open."""
    rows=[]
    for s in sessions:
        if s.status!="complete":continue
        for j in range(0,len(s.bars)-minutes+1,minutes):
            b=s.bars[j:j+minutes]
            rows.append((b[0].time,b[0].open,max(x.high for x in b),min(x.low for x in b),
                         b[-1].close,sum(x.volume for x in b)))
    if not rows:return None
    frame=pd.DataFrame(rows,columns=["time","open","high","low","close","volume"]).set_index("time")
    return compute_features(frame,"EQUITY",{5:"5m",15:"15m",60:"1h"}[minutes],
                            frame.index[-1]+pd.Timedelta(minutes=minutes))


def raw_long(f):
    """Raw ATR-normalized bullish hammer and engulfing, no prior trend test."""
    atr=f.atr_14
    valid=atr.gt(0)&np.isfinite(atr)&f.price_range.gt(0)
    hammer=f.body_ratio.le(.30)&f.lower_wick.ge(2*f.body)&f.upper_wick.le(.10*f.price_range)&f.price_range.ge(.8*atr)
    engulf=f.close_lag1.lt(f.open_lag1)&f.close.gt(f.open)&f.open.lt(f.close_lag1)&f.close.gt(f.open_lag1)
    engulf &= f.body.ge(1.5*f.body_lag1)&f.body.ge(.8*atr)
    return (hammer|engulf)&valid,hammer&valid,engulf&valid


def aligned_hourly_gate(f,tape):
    """Vectorized use of shared prepared AlphaTape expected-hour grid and EMA50.

    Match latest expected closed hour, not latest *observed* hour. An absent
    expected bucket stays NaN; stale/grid-outside data fails closed.
    """
    if tape is None:return pd.Series(False,index=f.index)
    ends=pd.DatetimeIndex(f.bar_end)
    k=tape.grid.higher_ends.searchsorted(ends,side="right")-1
    valid=(k>=0)&(ends<=tape.grid.closes[-1]) if len(tape.grid.closes) else np.zeros(len(ends),dtype=bool)
    ok=np.zeros(len(ends),dtype=bool)
    if valid.any():
        prices=tape.htf_close[k[valid]];ema=tape.htf_ema[k[valid]]
        ok[valid]=np.isfinite(prices)&np.isfinite(ema)&(prices>ema)
    return pd.Series(ok,index=f.index)


def in_session_window(when):
    t=when.astimezone(ET)
    return not 705<=t.hour*60+t.minute<840  # [11:45,14:00) ET


def factor_masks(f,tape):
    """Raw baseline plus separate one-factor and two standalone strategy contexts."""
    location=((f.low-f.session_vwap).abs().le(.5*f.atr_14)|(f.low-f.ema_20).abs().le(.5*f.atr_14)).fillna(False)
    mtf=aligned_hourly_gate(f,tape)
    g=f.close.groupby(f.segment,sort=False)
    # Two prior consecutive lower closes (three observations), includes the
    # requested 3-bar case as a subset; exclude the reversal candle itself.
    pullback=g.shift(1).lt(g.shift(2))&g.shift(2).lt(g.shift(3))
    residual=f.close-f.session_vwap
    # The first bar of any session has no prior-session VWAP; do not
    # fabricate its residual. Last 20 *observed* prior residuals within a
    # contiguous feature segment; mean reversion still needs current VWAP.
    sd=residual.groupby(f.segment,sort=False).transform(
        lambda s:s.dropna().shift(1).rolling(20,min_periods=20).std(ddof=0).reindex(s.index))
    z=residual/sd.where(sd>0)
    return {"raw":pd.Series(True,index=f.index),"location":location,
            "rvol":f.rvol.ge(1.5)&np.isfinite(f.rvol),"mtf_ema50":mtf,
            "session":pd.Series([in_session_window(t) for t in f.bar_end],index=f.index),
            "trend_pullback":mtf&pullback&location,"mean_reversion":z.le(-1.5)&np.isfinite(z)}


def next_open(s,end,low,atr):
    """Close-known signal => start of immediately following minute only."""
    stop=float(rounded(low-.25*atr,False))
    if stop<=0:return None,"invalid_stop"
    j=int((end-s.start).total_seconds()/60)
    if j<0 or j>=len(s.bars) or s.bars[j].time!=end:return None,"missing_next_open"
    b=s.bars[j]
    if end>=s.close-timedelta(minutes=5):return None,"eod_cutoff"
    if b.open<=stop:return None,"gap_below_stop"
    return (j,b.open,stop),"next_open"


def prepare_candidates(sessions,eligibility=None,start=None,end=None,raw_price_floor=None):
    """Adapter for arbitrary grouped SessionData iterable, optional eligible date->symbols."""
    sessions=list(sessions)
    byday={str(s.session_date):s for s in sessions if s.status=="complete"}
    out=defaultdict(list);counts=Counter()
    if not byday:return out,counts
    symbol=sessions[0].symbol
    policy=make_features(sessions,5);hour=make_features(sessions,60)
    if policy is None:return out,counts
    atr_map=policy.atr_14.to_dict()
    tape=prepare_alpha_tape(policy,"EQUITY",source_minutes=5)
    for tf in TIMEFRAMES:
        f=hour if tf==60 else make_features(sessions,tf)
        if f is None:continue
        raw,hammer,engulf=raw_long(f);filters=factor_masks(f,tape)
        signal_days=f.bar_end.dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
        if start is not None:raw &= signal_days.ge(start)
        if end is not None:raw &= signal_days.le(end)
        counts[f"{tf}:raw_signals"]+=int(raw.sum())
        for arm in ARMS:counts[f"{tf}:{arm}:raw_qualified"]+=int((raw&filters[arm]).sum())
        for ts,r in f[raw].iterrows():
            signal_end=r.bar_end.to_pydatetime();day=str(signal_end.astimezone(ET).date())
            if day not in byday:continue
            if eligibility is not None:
                if day not in eligibility:counts["missing_rank_day"]+=1;continue
                if symbol not in eligibility[day]:counts["not_pti_eligible"]+=1;continue
            s=byday[day]
            if raw_price_floor is not None:
                # All arms share the same independently observed prior raw close.
                # The adjusted-pool ranking remains a proxy; do not rerank on the current session.
                if s.prior_close is None or not np.isfinite(s.prior_close):
                    counts["raw_prior_price_missing"]+=1;continue
                if s.prior_close<raw_price_floor:
                    counts["raw_prior_price_below_floor"]+=1;continue
            p="+".join([n for n,mask in (("hammer",hammer),("engulfing",engulf)) if mask.loc[ts]])
            for entry in ENTRIES:
                if entry=="next_open":found,why=next_open(s,signal_end,r.low,r.atr_14)
                else:
                    # Existing causal cross+subsequent open proxy; one following
                    # signal bar TTL (engine takes twice its duration argument).
                    found,why=find_entry(s.bars,signal_end,s.close,r.high,r.low,r.atr_14,tf/2)
                counts[f"{tf}:{entry}:{why}"]+=1
                if found is None:continue
                j,price,stop=found
                try:fixed,active=exit_paths(s.bars,j,price,stop,atr_map,s.close)
                except ValueError:counts["missing_exit_evidence"]+=1;continue
                c=Candidate(symbol,day,signal_identity("EQUITY",symbol,"15m" if tf==15 else "1h",ts,"LONG"),
                            p,s.bars[j].time,price,stop,True,fixed,active,
                            float(r.rvol) if np.isfinite(r.rvol) else 0.,signal_at=signal_end)
                for arm in ARMS:
                    if not filters[arm].loc[ts]:continue
                    if arm=="session" and not in_session_window(c.entry_at):continue
                    out[(tf,entry,arm)].append(c)
    return out,counts


def study(sessions, *, start=START, end="2026-12-18",eligibility=None,source=None,raw_price_floor=None,aggregate_logs=False):
    groups=defaultdict(list);coverage=defaultdict(Counter);counts={};symbols=[]
    for sym,ss in groupby(sessions,key=lambda s:s.symbol):
        if sym in symbols:raise ValueError("session input must be grouped by symbol")
        symbols.append(sym);ss=list(ss)
        for s in ss:
            d=str(s.session_date)
            if start<=d<=end:
                coverage[d][s.status]+=1
                if eligibility is not None and sym in eligibility.get(d,()):
                    coverage[d]["rank_eligible"]+=1
                    if s.status=="complete":coverage[d]["rank_eligible_complete"]+=1
        cs,stats=prepare_candidates(ss,eligibility,start,end,raw_price_floor=raw_price_floor);counts[sym]=dict(stats)
        for arm,items in cs.items():groups[arm].extend(c for c in items if start<=c.day<=end)
        if not aggregate_logs:print("ABLATION_SYMBOL",sym,dict(stats),flush=True)
    days=[str(d) for d in calendar.trading_days(date.fromisoformat(start),date.fromisoformat(end))]
    if eligibility is not None:
        for d in days:
            if d not in eligibility:continue
            coverage[d]["rank_expected"]=len(eligibility[d])
            coverage[d]["rank_not_observed"]=len(eligibility[d])-coverage[d]["rank_eligible"]
    months=[]
    for m in pd.period_range(start,end,freq="M"):
        expected=[str(d) for d in calendar.trading_days(m.start_time.date(),m.end_time.date())]
        if all(coverage[d]["complete"]>0 for d in expected):months.append(str(m))
    coverage_summary={"calendar_sessions":len(days),
                      "any_symbol_complete":sum(coverage[d]["complete"]>0 for d in days),
                      "all_requested_symbols_complete":sum(bool(symbols) and coverage[d]["complete"]==len(symbols) for d in days),
                      "partial_market_sessions":sum(0<coverage[d]["complete"]<len(symbols) for d in days),
                      "symbol_session_quality":dict(sum((coverage[d] for d in days),Counter()))}
    cfg=load_risk_config();costs=[c for c in EQUITY_COSTS if c.slip_bps in (3,10)]
    results=[]
    for tf in TIMEFRAMES:
        for entry in ENTRIES:
            for exit_style in EXITS:
                bases={}
                for arm in ARMS:
                    row={"timeframe_minutes":tf,"entry":entry,"exit":exit_style,"arm":arm,"costs":{}}
                    for cost in costs:
                        cs=groups[(tf,entry,arm)]
                        r=run_portfolio(cs,days,exit_style,False,cost.slip_bps,initial=float(cfg.initial_capital),
                                        risk_fraction=float(cfg.risk_per_trade),min_rvol=0.,costs=cost,
                                        performance_range=(start,end),covered_months=months,risk_limits=cfg)
                        p=r["performance"];exp=p["net_expectancy_R"]
                        if arm=="raw":bases[cost.name]=exp
                        b=bases[cost.name]
                        row["costs"][cost.name]={"count":r["trades"],"wins":r["wins"],"win_rate_pct":r["win_rate_pct"],
                            "pf":p["profit_factor"],"net_R":exp,"delta_R_vs_raw":exp-b if exp is not None and b is not None else None,
                            "return_pct":r["return_pct"] if r["trades"] else None,
                            "max_session_end_drawdown_pct":p["max_session_end_drawdown_pct"] if r["trades"] else None,
                            "sample_status":"LOW_SAMPLE_LT_200" if r["trades"]<200 else "EXPLORATORY_200_PLUS",
                            "return_months":p["return_months"],"risk_rejected":r.get("risk_guard",{}).get("rejected",{})}
                    results.append(row)
    return {"mode":"OFFLINE_RESEARCH","trading_enabled":False,"promotion_eligible":False,
            "period":[start,end],"source":source,"symbols":symbols,"universe_count":len(symbols),
            "rank_filter_provided":eligibility is not None,"raw_prior_price_floor":raw_price_floor,
            "rank_days_available":sum(d in eligibility for d in days) if eligibility is not None else None,
            "rank_days_all_eligible_complete":sum(d in eligibility and bool(eligibility[d]) and coverage[d]["rank_eligible_complete"]==len(eligibility[d]) for d in days) if eligibility is not None else None,
            "coverage_summary":coverage_summary,"coverage":{d:dict(coverage[d]) for d in days},"covered_months_any_symbol":months,
            "signal_diagnostics":counts,"results":results,
            "limitations":["No historical bid/ask, borrow, or evidence of executable fills; longs only.",
                "Fixed 2R and existing active 1.5R half scale/trail use same five-minute policy and sizing.",
                "Next-open uses first contiguous minute following signal, not signal-close price. Next-bar-break observes cross before following open, within 5bp cap.",
                "Each factor independent of the raw geometry baseline. Separate trend pullback: latest completed 1h close>EMA50, two prior declining closes and VWAP/EMA20 touch. Mean reversion: VWAP residual / last 20 valid prior closed residual SD <= -1.5, no ER.",
                "June 2026 Alpaca fees held fixed as snapshot sensitivity; 3/10 bps per side.",
                "Exploratory retrospective data, no independent held-out promotion. Missing evidence not a no-signal day.",
                "Top100 PIT universe not claimed; rank map if supplied is external eligibility evidence, not independently verified."]}


def write_markdown(report,path):
    def fmt(v):return "N/A" if v is None else (f"{v:.3f}" if isinstance(v,float) else str(v))
    lines=["# Single-Factor Ablation [DOT]","",f"Symbols: {report['universe_count']} / external rank map: {report['rank_filter_provided']}",
           f"Period: {report['period']}",f"Coverage: {report['coverage_summary']}","",
           "| TF | Entry | Exit | Arm | N / wins 3bp | Win % 3bp | PF 3bp | Net R 3bp | Return 3bp % | DD 3bp % | N / wins 10bp | Win % 10bp | PF 10bp | Net R 10bp | Delta R 10bp vs raw | Return 10bp % | DD 10bp % | Sample |",
           "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in report["results"]:
        a,b=(r["costs"][f"alpaca_snapshot_{bp}bps"] for bp in (3,10))
        row=[r["timeframe_minutes"],r["entry"],r["exit"],r["arm"],f"{a['count']}/{a['wins']}",
             a["win_rate_pct"],a["pf"],a["net_R"],a["return_pct"],a["max_session_end_drawdown_pct"],f"{b['count']}/{b['wins']}",
             b["win_rate_pct"],b["pf"],b["net_R"],b["delta_R_vs_raw"],b["return_pct"],b["max_session_end_drawdown_pct"],
             f"3bp:{a['sample_status']} / 10bp:{b['sample_status']}"]
        lines.append("| "+" | ".join(fmt(x) for x in row)+" |")
    lines.extend(["","## Limitations","",*["- "+x for x in report["limitations"]]])
    path.write_text("\n".join(lines)+"\n")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",required=True);ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--symbols",nargs="+");ap.add_argument("--eligibility-json",type=Path)
    ap.add_argument("--start",default=None);ap.add_argument("--end",default=None)
    ap.add_argument("--raw-price-floor",type=float,default=None)
    ap.add_argument("--aggregate-logs",action="store_true")
    args=ap.parse_args();rank=None
    if args.eligibility_json:
        raw=json.loads(args.eligibility_json.read_text())
        if not isinstance(raw,dict) or any(not isinstance(v,list) or not all(isinstance(s,str) for s in v) for v in raw.values()):
            raise ValueError("expected date->symbol list")
        rank={d:set(v) for d,v in raw.items()}
    if Path(args.archive).is_dir():
        from .top100_minute_archive import Top100MinuteArchive
        ar=Top100MinuteArchive(args.archive)
        if rank is not None:raise ValueError("raw archive already provides verified rank map; do not override it")
        rank={d:set(v) for d,v in ar.eligibility.items()}
        start=args.start or min(rank);end=args.end or max(rank)
        if args.raw_price_floor is None:args.raw_price_floor=15.
        warm=str(ar._expected_from)
    else:
        ar=MinuteArchive(args.archive)
        start=args.start or START;end=args.end or "2026-12-18"
        if args.raw_price_floor is not None:raise ValueError("raw price floor requires raw SIP archive provenance")
        warm=str(date.fromisoformat(start)-timedelta(days=120))
    report=study(ar.sessions(warm,end,symbols=args.symbols),start=start,end=end,eligibility=rank,
                 source=ar.metadata,raw_price_floor=args.raw_price_floor,aggregate_logs=args.aggregate_logs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False))
    write_markdown(report,args.out.with_suffix(".md"))
    print("ABLATION_JSON",json.dumps({k:v for k,v in report.items() if k not in (("coverage","signal_diagnostics","symbols") if args.aggregate_logs else ("coverage","signal_diagnostics"))},allow_nan=False,separators=(",",":")),flush=True)

if __name__=="__main__":main()
