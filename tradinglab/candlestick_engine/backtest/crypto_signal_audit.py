"""[DOT] Read-only signal-only diagnosis; inputs verified native Alpaca US 5m."""
import argparse, hashlib, json
from pathlib import Path
from collections import Counter
from decimal import Decimal
import pandas as pd
import numpy as np

from tradinglab.candlestick_engine.features import compute_features
from tradinglab.candlestick_engine.confluence import evaluate_confluence,CONFIRMED_RESEARCH
from tradinglab.candlestick_engine.quant_models import evaluate_quant_filters
from tradinglab.candlestick_engine.alpha_enhancements import (
    make_alpha_grid,prepare_alpha_tape,higher_timeframe_trend,rank_relative_strength,
)
from tradinglab.candlestick_engine.risk_manager import grade_setup,ConfidenceInputs

SYMBOLS=("BTC/USD","ETH/USD","SOL/USD")
START=pd.Timestamp("2025-01-01T00:00Z")
END=pd.Timestamp("2026-12-19T00:00Z")


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as source:
        for chunk in iter(lambda:source.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def aggregate(frame, minutes):
    """Native 5m only; require every exact expected source slot in a bucket."""
    if minutes%5: raise ValueError("native source must divide target")
    idx=frame.index
    if not isinstance(idx,pd.DatetimeIndex) or str(idx.tz)!="UTC" or idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("expected sorted unique UTC timestamps")
    if not idx.equals(idx.floor("5min")) or not ((idx>=START)&(idx<END)).all():
        raise ValueError("misaligned or out-of-window source")
    groups=frame.groupby(idx.floor(f"{minutes}min"))
    out=groups.agg(open=("open","first"),high=("high","max"),low=("low","min"),close=("close","last"),volume=("volume","sum"))
    return out.loc[groups.size().eq(minutes//5)]


def stage_counts(result,features,tapes,symbol,tf, *, extended):
    counts=Counter()
    patterns=Counter()
    reasons=Counter()
    quant_reasons=Counter()
    base=result.status.eq(CONFIRMED_RESEARCH)
    counts.update({"bars":len(result),"raw_pattern_bars":int(result.status.ne("NO_SIGNAL").sum()),
                   "base_confirmed_long":int(base.sum()),"warmup_ready_bars":int(result.warmup_pass.sum())})
    reasons.update(result.loc[result.status.ne("NO_SIGNAL"),"reason"])
    for patnames in result.loc[base,"pattern_names"]:
        patterns.update(patnames)
    q=evaluate_quant_filters(features,result.direction)
    counts["baseline_plus_quant_all"]=int((base&q.quant_pass).sum())
    counts["baseline_plus_quant_no_zscore"]=int((base&q.er_pass&q.vrr_pass&q.pressure_pass).sum())
    for reason in q.loc[base,"quant_reason"]:
        quant_reasons[reason]+=1
    # Strict staged attrition. These are signal eligibility, not fills.
    for i,row in result.loc[base].iterrows():
        if not row.adx_14<40:
            counts["blocked_strict_adx"]+=1;continue
        counts["strict_adx"]=counts["strict_adx"]+1
        if not np.isfinite(row.session_vwap) or abs(row.low-row.session_vwap)>.5*row.atr_14:
            counts["blocked_strict_vwap"]+=1;continue
        counts["strict_adx_and_vwap"]+=1
        trend=higher_timeframe_trend(tapes[symbol],row.bar_end,"CRYPTO")
        if trend.status!="ok" or trend.direction!="bullish":
            counts[f"blocked_mtf_{trend.status if trend.status!='ok' else 'not_bullish'}"]+=1;continue
        counts["strict_adx_vwap_mtf"]+=1
        rank=rank_relative_strength(tapes,tapes["BTC/USD"],row.bar_end,"CRYPTO")
        counts["rank_status_"+rank.status]+=1
        if rank.valid_count!=len(SYMBOLS):
            counts["blocked_rank_incomplete_three_pair_cohort"]+=1;continue
        counts["full_three_pair_rank_available"]+=1
        if symbol not in rank.top15:
            counts["blocked_outside_observed_top_cohort"]+=1;continue
        counts["strict_observed_top_cohort"]+=1
        rs=rank.strengths[symbol]
        if rs.strong:
            counts["strict_observed_top_cohort_rs_strong"]+=1
        grade=grade_setup(ConfidenceInputs(True,True,True,Decimal(str(row.rvol)),True,
            Decimal(str(rs.own_return_pct)),Decimal(str(rs.benchmark_return_pct)),rs.status=="ok",
            "LONG",rank.top15.index(symbol)+1))
        if grade.tier is None:
            counts["blocked_grade_"+grade.reason]+=1; continue
        counts["alpha_grade_"+grade.tier]+=1
        if q.loc[i,"quant_pass"]: counts["alpha_plus_quant_all"]+=1
        if bool(q.loc[i,"er_pass"] and q.loc[i,"vrr_pass"] and q.loc[i,"pressure_pass"]):
            counts["alpha_plus_quant_no_zscore"]+=1
    # Explicit zeroes distinguish actual counts from uncomputed/unavailable data.
    for k in ("strict_adx","strict_adx_and_vwap","strict_adx_vwap_mtf","full_three_pair_rank_available",
              "strict_observed_top_cohort","strict_observed_top_cohort_rs_strong","alpha_grade_B","alpha_grade_A+",
              "alpha_plus_quant_all","alpha_plus_quant_no_zscore"):
        counts.setdefault(k,0)
    return {"counts":dict(counts),"baseline_confirmed_pattern_counts":dict(patterns),
            "base_raw_reason_counts":dict(reasons),"quant_reasons_for_baseline_confirmed":dict(quant_reasons)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--archive",required=True,type=Path);ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    manifest_path=args.archive/"coverage.json";manifest=json.loads(manifest_path.read_text())
    cfg=manifest["config"]
    assert cfg["aggregation_mode"]=="ALPACA_NATIVE_5M" and cfg["feed"]=="us"
    assert cfg["start_utc"]==START.isoformat() and cfg["end_exclusive_utc"]==END.isoformat()
    frames={}
    data={}
    for s in SYMBOLS:
        meta=manifest["final_files"][s]; path=args.archive/meta["file"]
        if sha(path)!=meta["sha256"]:raise ValueError("archive checksum mismatch")
        frames[s]=pd.read_parquet(path)
        assert len(frames[s])==meta["rows"]
        data[s]={"native_5m_rows":len(frames[s]),"native_positive_volume_rows":int(frames[s].volume.gt(0).sum()),"native_sha256":meta["sha256"]}
        for minutes in (15,60,240):
            f=aggregate(frames[s],minutes)
            expected=int((END-START)/pd.Timedelta(minutes=minutes))
            data[s][f"{minutes}m"]={"complete":len(f),"expected":expected,"missing":expected-len(f),"positive_volume_complete":int(f.volume.gt(0).sum())}
    grid=make_alpha_grid(START,END-pd.Timedelta(nanoseconds=1),"CRYPTO",source_minutes=5)
    tapes={s:prepare_alpha_tape(frames[s],"CRYPTO",source_minutes=5,grid=grid) for s in SYMBOLS}
    for s,t in tapes.items():
        data[s]["mtf_ema50_ready_4h_buckets"]=int(np.isfinite(t.htf_ema).sum())
    analyses={}
    for minutes,tf in ((15,"15m"),(60,"1h")):
        analyses[tf]={}
        for s in SYMBOLS:
            f=aggregate(frames[s],minutes)
            f.attrs.update(asset_class="CRYPTO",symbol=s,timeframe=tf,feed="us",market_scope="ALPACA_US_CRYPTO")
            feats=compute_features(f,"CRYPTO",tf,END)
            baseline=evaluate_confluence(feats,"CRYPTO",s,tf)
            extended=evaluate_confluence(feats,"CRYPTO",s,tf,include_extended_patterns=True)
            analyses[tf][s]={"baseline":stage_counts(baseline,feats,tapes,s,tf,extended=False),
               "extended":stage_counts(extended,feats,tapes,s,tf,extended=True)}
            added=extended.status.eq(CONFIRMED_RESEARCH)&~baseline.status.eq(CONFIRMED_RESEARCH)
            analyses[tf][s]["extended_new_distinct_confirmed"]=int(added.sum())
            print(tf,s,analyses[tf][s]["baseline"]["counts"],flush=True)
    report={"status":"SIGNAL_DIAGNOSTIC_ONLY","trading_enabled":False,"is_simulated_fill":False,
     "archive_manifest_sha256":sha(manifest_path),"input_market":"ALPACA_US_CRYPTO","start_utc":START.isoformat(),"end_exclusive_utc":END.isoformat(),
     "coverage":data,"analyses":analyses,
     "limitations":["Only 3 retrospectively chosen crypto pairs; top/bottom cohort size <=1, not an exchange-wide top15/point-in-time universe.","Full three-pair rank is required at candidate close; BTC relative strength versus itself is zero.","No 1m path, bid/ask, order acceptance, capital allocation, returns or simulated fills.","Native vendor 5m bars can be quote-midpoint-derived despite zero volume and do not prove 1m availability. No interpolation; complete 15m/1h/4h require all native 5m inputs.","EMA50 restarts on missing HTF bucket. Strict VWAP uses location within 0.5 prior ATR. Quant all includes VWAP Z threshold; no-zscore shows separate sensitivity. Extended and baseline are opt-in analyses on identical bars."]}
    args.out.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))
    print("REPORT",args.out,sha(args.out),flush=True)


if __name__=="__main__":main()
