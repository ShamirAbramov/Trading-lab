"""Offline long-only Alpaca crypto replay on complete UTC minute days [DOT].

Reuse the same causal feature/confluence and five-minute active-exit paths.
No order API, no keys, no quote inference, no Binance, no automatic promotion.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D, ROUND_FLOOR, ROUND_CEILING
from heapq import heappop, heappush
import json
import hashlib
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np

from ...core.bars import Bar
from ..engine import analyze_closed_bars
from ..risk_config import load_risk_config
from ..replay import Candidate, exit_paths
from .performance import metrics, crypto_cost_fraction, START, END, VARIANTS, walk_forward_folds, select_variant

PAIRS=("BTC/USD","ETH/USD","SOL/USD")
COLS=("open","high","low","close","volume")
M=pd.Timedelta("1m")
# Research precision assumptions, not historical broker asset metadata.
PRICE_STEP=D(".01")
QTY_STEP=D(".000001")


def load_minutes(path):
    f=pd.read_parquet(path)
    if "timestamp" in f.columns:
        f=f.set_index("timestamp")
    if not isinstance(f.index,pd.DatetimeIndex) or f.index.tz is None or f.index.hasnans:
        raise ValueError("UTC-aware timestamps required")
    if f.index.has_duplicates or not f.index.is_monotonic_increasing:
        raise ValueError("chronological unique minutes required")
    f=f.loc[:,COLS].astype(float).copy()
    f.index=f.index.tz_convert("UTC")
    if not (np.isfinite(f).all().all() and f.index.floor("min").equals(f.index)):
        raise ValueError("invalid minute timestamps or nonfinite OHLCV")
    if not ((f.low>0)&(f.high>=f[["open","close"]].max(axis=1))&
            (f.low<=f[["open","close"]].min(axis=1))&(f.volume>=0)).all():
        raise ValueError("invalid minute OHLCV")
    return f


def complete_days(f,start,end):
    """Classify every calendar day; partial days excluded entirely, not zero fills."""
    grouped=f.groupby(f.index.normalize())
    rows={}; coverage={}
    for d in pd.date_range(start,end,freq="D",tz="UTC"):
        key=str(d.date())
        if d not in grouped.groups:
            coverage[key]="missing";continue
        day=grouped.get_group(d)
        if len(day)!=1440 or not day.index.equals(pd.date_range(d,periods=1440,freq="min")):
            coverage[key]="partial";continue
        coverage[key]="complete";rows[key]=day
    return rows,coverage


def aggregate(f,tf):
    return f.resample(f"{tf}min",origin="epoch").agg(
        {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()


def prep_entry(bars, signal_end, day_end, hi, lo, atr, timeframe):
    """Cross observed in closed minute; next open within 2-bar TTL, <=20bp cap."""
    def rnd(x,up):
        return (D(str(x))/PRICE_STEP).to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR)*PRICE_STEP
    trigger=rnd(hi,True)+2*PRICE_STEP
    cap=rnd(trigger*D("1.002"),False)
    stop=rnd(D(str(lo))-D(".25")*D(str(atr)),False)
    if not 0<stop<trigger<=cap:return None,"invalid_levels"
    deadline=min(signal_end+timedelta(minutes=timeframe*2),day_end-timedelta(minutes=5))
    # All bar dates UTC; day fully validated.
    offset=max(0,int((signal_end-bars[0].time).total_seconds()/60))
    for i in range(offset,len(bars)-1):
        b=bars[i]; nxt=bars[i+1]
        if nxt.time>=deadline:break
        if b.volume>0 and b.high>=float(trigger):
            if nxt.time-b.time!=timedelta(minutes=1):return None,"missing_next_minute"
            if nxt.volume<=0:return None,"no_trade_evidence_next_minute"
            if not float(trigger)<=nxt.open<=float(cap):return None,"missed_or_retraced_trigger"
            # Worst allowed execution; slippage scenario added to economics separately.
            return (i+1,float(cap),float(stop)),"triggered_next_open"
    return None,"no_confirmation"


def prep_candidates(rows, symbol):
    """Single shared causal features/position-policy pipeline, all TFs."""
    if not rows:return {15:[],60:[]},{15:{"complete_days":0},60:{"complete_days":0}}
    f=pd.concat(rows.values()).sort_index()
    policy=aggregate(f,5)
    a=analyze_closed_bars(policy,asset_class="CRYPTO",symbol=symbol,timeframe="5m",as_of=policy.index[-1]+pd.Timedelta("5m"))
    atr_map=a.atr_14.to_dict()
    out={};counts={}
    for tf in (15,60):
        res=aggregate(f,tf)
        r=analyze_closed_bars(res,asset_class="CRYPTO",symbol=symbol,timeframe="15m" if tf==15 else "1h",as_of=res.index[-1]+pd.Timedelta(minutes=tf))
        confirm=r[(r.status=="CONFIRMED_RESEARCH")&(r.direction=="LONG")&(r.adx_14<40)]
        count=Counter({"bars":len(r),"qualified_longs":len(confirm),"warmup_blocked_bars":int((~r.warmup_pass).sum())})
        result=[]
        for day,group in confirm.groupby(confirm.bar_start.dt.strftime("%Y-%m-%d")):
            frame=rows[day]; bars=[Bar(t.to_pydatetime(),*map(float,vals)) for t,vals in zip(frame.index,frame.itertuples(index=False,name=None))]
            close=bars[0].time+timedelta(days=1)
            for rec in group.itertuples():
                if rec.bar_end>=close-timedelta(minutes=5):count["utc_cutoff"]+=1;continue
                found,why=prep_entry(bars,rec.bar_end.to_pydatetime(),close,rec.high,rec.low,rec.atr_14,tf)
                count[why]+=1
                if found is None:continue
                idx,entry,stop=found
                try:fixed,active=exit_paths(bars,idx,entry,stop,atr_map,close)
                except ValueError:
                    count["missing_exit_evidence"]+=1;fixed=active=()
                # Zero-volume quotes may move through exit levels without traded prints.
                # A potential fill or stop cannot be inferred from these bars.
                if fixed and active:
                    last=max(x[2] for x in fixed+active)
                    if any(b.volume<=0 for b in bars[idx:] if b.time<=last):
                        count["missing_positive_volume_execution_path"]+=1;fixed=active=()
                # Do not delete unresolved candidates based on future prices.
                # If allocated, the portfolio becomes indeterminate at this trade.
                result.append(Candidate(symbol,day,rec.signal_id,"+".join(rec.pattern_names),bars[idx].time,entry,stop,True,fixed,active,float(rec.rvol)))
        out[tf]=result;counts[tf]=dict(count)
    return out,counts


def portfolio(candidates,start,end,rvol,covered_months,initial=None):
    """Fractional cash-only spot, 2 entries/day across all symbols; no leverage.

    Tier-1 taker (0.25%) and adverse slippage (0.05%) on each execution.
    Fees conservatively paid in quote-equivalent dollars; actual buy fee may
    be deducted in base coin. No assumed maker fill based on OHLC.
    """
    fee=.0025; slip=.0005
    cfg=load_risk_config()
    initial=float(cfg.initial_capital) if initial is None else initial
    tz=ZoneInfo(cfg.portfolio_timezone)
    cash=initial;curve=[];trades=[];byday=defaultdict(list);reject=Counter()
    week=None;week_start=initial;week_killed=False
    risk_day=None;day_start=initial;day_killed=False;entries_today=0
    for c in candidates:
        if start<=c.day<=end and c.rvol>=rvol:byday[c.day].append(c)
    for d in pd.date_range(start,end,freq="D"):
        day=str(d.date());heap=[];committed=0.;heat=0.;seq=0;seen=set()
        def guard(at):
            nonlocal day_killed,week_killed,risk_day,week,day_start,week_start,entries_today
            # Initial stop mark is a conservative proxy, not a guaranteed fill.
            marked=cash+committed-heat
            local=at.astimezone(tz).date()
            iso=local.isocalendar();wk=(iso.year,iso.week)
            if wk!=week:week=wk;week_start=marked;week_killed=False
            if local!=risk_day:risk_day=local;day_start=marked;day_killed=False;entries_today=0
            day_killed=day_killed or marked<=day_start*(1+float(cfg.daily_kill_switch))
            week_killed=week_killed or marked<=week_start*(1+float(cfg.weekly_kill_switch))
            return marked
        def advance(at=None):
            nonlocal cash,committed,heat
            while heap and (at is None or heap[0][0]<at):
                stamp,_,proceeds,principal,released_risk=heappop(heap)
                guard(stamp)
                cash+=proceeds;committed-=principal;heat=max(0.,heat-released_risk)
                guard(stamp)
        for c in sorted(byday.get(day,()),key=lambda c:(c.entry_at,c.symbol,c.signal_id)):
            advance(c.entry_at)
            equity=guard(c.entry_at)
            if day_killed or week_killed:reject["loss_kill_latch"]+=1;continue
            if c.symbol in seen:reject["duplicate_symbol_day"]+=1;continue
            if entries_today>=cfg.max_entries_per_day:reject["global_daily_cap"]+=1;continue
            buy_per=c.entry*(1+slip)*(1+fee)
            stop_proceeds=c.stop*(1-slip)*(1-fee)
            planned_risk=buy_per-stop_proceeds
            if not planned_risk>0:reject["invalid_stop"]+=1;continue
            raw=min(cash/buy_per,equity/3/buy_per,equity*float(cfg.risk_per_trade)/planned_risk,max(0.,equity*float(cfg.max_portfolio_heat)-heat)/planned_risk)
            # Equal fractional halves, never round upward.
            units=(D(str(raw))/(2*QTY_STEP)).to_integral_value(rounding=ROUND_FLOOR)
            qty=float(units*2*QTY_STEP)
            if qty<=0 or qty*buy_per<10:reject["insufficient_qty_or_notional"]+=1;continue
            if not c.active:
                # Earlier candidate could consume capital and one slot; do not
                # let later winners bypass it merely because it is unobservable.
                return {"status":"NOT_AVAILABLE","reason":"UNRESOLVED_EXECUTION_PATH",
                        "at":c.entry_at.isoformat(),"symbol":c.symbol,
                        "trades":None,"win_rate_pct":None,"end_usd":None,"return_pct":None,
                        "performance":{"trades":None,"profit_factor":None,"net_expectancy_R":None,
                                       "return_months":0,"thresholds_met":False,"promotion_eligible":False},
                        "rejected":dict(reject)}
            buy=qty*buy_per;cash-=buy;committed+=buy;heat+=qty*planned_risk
            entries_today+=1;guard(c.entry_at)
            value=0.
            for fraction,price,at,_ in c.active:
                proceeds=qty*fraction*price*(1-slip)*(1-fee)
                value+=proceeds;seq+=1;heappush(heap,(at,seq,proceeds,buy*fraction,qty*planned_risk*fraction))
            trades.append((value-buy,qty*(c.entry-c.stop)));seen.add(c.symbol)
        advance();guard(d.to_pydatetime().replace(tzinfo=timezone.utc)+timedelta(days=1,seconds=-1));curve.append((day,cash))
    p=metrics(curve,trades,initial,start=start,end=end,covered_months=covered_months)
    if not p["return_months"]:
        p["max_session_end_drawdown_pct"]=None
        p["thresholds_met"]=False
    return {"status":"RESEARCH_PARTIAL" if p["return_months"] else "NOT_AVAILABLE",
            "performance":p,"trades":len(trades),"win_rate_pct":100*sum(x[0]>0 for x in trades)/len(trades) if trades else None,
            "end_usd":cash if p["return_months"] else None,"return_pct":100*(cash/initial-1) if p["return_months"] else None,
            "observed_subset_end_usd":cash if trades else None,"rejected":dict(reject)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive-dir",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    cfg=load_risk_config()
    manifest_path=args.archive_dir/"coverage.json"
    manifest=json.loads(manifest_path.read_text())
    if manifest.get("status") not in ("FETCHED_WITH_GAPS","COMPLETE_GRID","PARTIAL_REQUEST_FAILURE"):
        raise ValueError("finalized Alpaca coverage manifest required")
    cfg_source=manifest.get("config",{})
    if cfg_source.get("timeframe")!="1m" or cfg_source.get("feed")!="us" or cfg_source.get("source")!="ALPACA_CRYPTO_HISTORICAL_REST":
        raise ValueError("Alpaca US one-minute archive manifest required")
    candidates=defaultdict(list);coverage={};counts={}
    provenance={}
    for pair in PAIRS:
        p=args.archive_dir/(pair.replace("/","_")+".parquet")
        if not p.exists():raise FileNotFoundError(f"missing required Alpaca pair {pair}")
        evidence=manifest["final_files"][pair]
        h=hashlib.sha256()
        with p.open("rb") as fh:
            for block in iter(lambda:fh.read(1024*1024),b""):h.update(block)
        if evidence["file"]!=p.name or evidence["sha256"]!=h.hexdigest():
            raise ValueError(f"archive manifest hash/file mismatch for {pair}")
        f=load_minutes(p)
        if len(f)!=evidence["rows"]:raise ValueError("manifest row mismatch")
        provenance[pair]={k:v for k,v in evidence.items() if k!="daily"}
        rows,coverage[pair]=complete_days(f,START,END)
        # Explicitly distinguish a provider request failure from a successful response with absent bars.
        for day,label in list(coverage[pair].items()):
            m=evidence.get("daily",{}).get(day)
            if m is None:coverage[pair][day]="outside_archive"
            elif m.get("status")=="REQUEST_FAILED":coverage[pair][day]="request_failed"
        c,counts[pair]=prep_candidates(rows,pair)
        for tf,cs in c.items():candidates[tf].extend(cs)
        print("PAIR",pair,counts[pair],flush=True)
    months=[];month_quality=[]
    for m in pd.period_range(START,END,freq="M"):
        days=[str(d.date()) for d in pd.date_range(m.start_time,m.end_time.normalize(),freq="D")]
        full=sum(all(coverage[p].get(d)=="complete" for p in PAIRS) for d in days)
        if full==len(days):months.append(str(m))
        month_quality.append({"month":str(m),"expected_utc_days":len(days),"all_pairs_complete":full,
                              "pair_day_quality":dict(Counter(coverage[p].get(d,"missing") for p in PAIRS for d in days))})
    def run(s,e,tf,rv):return portfolio(candidates[tf],s,e,rv,months)
    def key(tf,rv):return f"{tf}m_rvol{rv:.1f}"
    results={key(tf,rv):run(START,END,tf,rv) for tf,rv in VARIANTS}
    folds=[]
    for ranges in walk_forward_folds():
        train={key(tf,rv):run(*ranges["train"],tf,rv) for tf,rv in VARIANTS}
        valid={key(tf,rv):run(*ranges["validation"],tf,rv) for tf,rv in VARIANTS}
        sel=select_variant({k:r["performance"] for k,r in valid.items()})
        test=None
        if sel:
            tf,rv=next((t,v) for t,v in VARIANTS if key(t,v)==sel)
            test=run(*ranges["test"],tf,rv)
        folds.append({"partitions":ranges,"train":train,"validation":valid,"selected":sel,"test":test})
    # No executable evidence is not a 0% return result.
    scope="COMPLETE_MONTHS_AVAILABLE" if months else "NOT_AVAILABLE_NO_COMPLETE_UTC_MONTHS"
    report={"data_status":scope,"mode":"OFFLINE_RESEARCH","promotion_eligible":False,"trading_enabled":False,
            "pairs":list(PAIRS),"source":{"manifest_status":manifest["status"],"config":manifest["config"],"files":provenance},"coverage":coverage,"month_quality":month_quality,"complete_months":months,
            "candidate_counts":counts,"results":results,"folds":folds,
            "cost_model":{"taker_fee":.0025,"slippage":.0005,"maker_sensitivity_only":crypto_cost_fraction(maker_proven=True),
                          "maker_fills_assumed":False},
            "risk_fraction":float(cfg.risk_per_trade),"initial_equity_usd":float(cfg.initial_capital),"max_heat_fraction":float(cfg.max_portfolio_heat),"day_loss_kill":float(cfg.daily_kill_switch),"week_loss_kill":float(cfg.weekly_kill_switch),"primary_timeframe":cfg.crypto_primary_timeframe,"portfolio_timezone":cfg.portfolio_timezone,"adx_rule":"strict ADX < 40","limitations":["UTC-day cutoff five minutes before midnight; no overnight. New York day and ISO-week loss latches use realized equity plus open principal less initial stop exposure (conservative mark proxy; gaps may exceed it). Protective exits always continue.",
                    "Research tick $.01, qty increment 0.000001 coins and $10 minimum notional are assumptions, not attested historical asset metadata.",
                    "Archive is retrospective, no bid/ask, partial-day coverage excluded; zero-volume quote-derived OHLC cannot establish a trade. Require positive-volume cross, next minute and complete positive-volume exit path; no evidence of maker fills, execution prices or trading readiness.",
                    "No rolling real-money deployment; historical train/validation/test is not an untouched holdout."]}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False))
    summary={k:{x:v for x,v in r.items() if x!="performance"}|{x:v for x,v in r["performance"].items() if x!="monthly"} for k,r in results.items()}
    print("CRYPTO_PERFORMANCE_JSON",json.dumps({"results":summary,"month_quality":month_quality,
            "fold_selection":[{"selected":f["selected"],"test":f["test"]} for f in folds]},allow_nan=False,separators=(",",":")),flush=True)

if __name__=="__main__":main()
