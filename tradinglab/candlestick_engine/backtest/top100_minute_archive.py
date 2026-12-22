"""[DOT] Resumable, explicitly raw SIP RTH minute acquisition and replay adapter."""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import pandas as pd
import numpy as np

from tradinglab.core import calendar
from tradinglab.vwap_pullback_data import MinuteArchive, _as_date
from ..data_client import AlpacaBarDataClient
from .top100_universe import sha, OHLCV, PRIMARY_ARCHIVE_SHA


def _write_json(path,payload):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False))
    temp.replace(path)


def load_membership(path):
    path=Path(path)
    meta=json.loads((path/"top100_universe_coverage.json").read_text())
    p=path/"top100_membership.parquet"
    if sha(p)!=meta["membership_sha256"] or meta.get("source_sha256")!=PRIMARY_ARCHIVE_SHA:
        raise ValueError("membership source/checksum mismatch")
    e=path/"eligibility.json"
    if sha(e)!=meta["eligibility_sha256"]:
        raise ValueError("eligibility checksum mismatch")
    m=pd.read_parquet(p)
    expected={d:list(g.sort_values("rank").symbol) for d,g in m.groupby("session_date")}
    if json.loads(e.read_text())!=expected:
        raise ValueError("eligibility JSON disagrees with membership")
    return m,meta


def plan(members, *, warmup=20, from_month="2025-01", through_month="2026-12"):
    """Fetch selected days + each symbol's preceding 20 exchange sessions.

    Future membership may schedule retrospective acquisition of earlier warmup
    bars but **never makes those warmup dates eligible for trading**.
    """
    if warmup<20 or warmup>40:
        raise ValueError("warmup 20–40 exchange sessions")
    required={"session_date","evidence_date","symbol","rank"}
    if members.empty or not required<=set(members.columns):
        raise ValueError("missing daily selection")
    if members.duplicated(["session_date","symbol"]).any():
        raise ValueError("duplicate membership")
    target=members[(members.session_date.str[:7]>=from_month)&(members.session_date.str[:7]<=through_month)]
    if target.empty:
        raise ValueError("no membership within requested period")
    data=defaultdict(set); selected={}
    for day,group in target.groupby("session_date"):
        d=_as_date(day); ranks=sorted(group["rank"].tolist())
        if not calendar.is_trading_day(d) or ranks!=list(range(1,len(group)+1)) or len(group)>100:
            raise ValueError("invalid session rank")
        prev=calendar.prev_trading_day(d)
        if not group.evidence_date.eq(prev.isoformat()).all():
            raise ValueError("future or stale membership evidence")
        names=set(group.symbol)
        if any(not isinstance(s,str) or not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}",s) for s in names):
            raise ValueError("invalid ticker")
        selected[day]=list(group.sort_values("rank").symbol)
        prior=d
        for _ in range(warmup+1):
            data[prior].update(names)
            prior=calendar.prev_trading_day(prior)
    return {d.isoformat():sorted(names|{"SPY"}) for d,names in sorted(data.items())}, selected


def _validate_frame(f,symbol,grid):
    if f.attrs.get("feed")!="sip" or f.attrs.get("price_basis")!="raw" or f.attrs.get("symbol")!=symbol:
        raise ValueError("RAW SIP provenance missing")
    if not isinstance(f.index,pd.DatetimeIndex) or f.index.tz is None or f.index.has_duplicates or not f.index.is_monotonic_increasing:
        raise ValueError("bad minute grid")
    if not f.index.isin(grid).all() or not set(OHLCV)<=set(f.columns):
        raise ValueError("outside RTH or invalid fields")
    a=f.loc[:,list(OHLCV)].to_numpy(dtype=float)
    if a.size:
        o,h,l,c,v=a.T
        if not (np.isfinite(a).all() and (l>0).all() and (v>=0).all() and
                (l<=np.minimum(o,c)).all() and (h>=np.maximum(o,c)).all()):
            raise ValueError("invalid OHLCV")
    out=f.loc[:,list(OHLCV)].copy()
    out.index=out.index.tz_convert("UTC")
    out.index.name="timestamp"
    out.attrs={}
    out["symbol"]=symbol
    return out.reset_index()


def acquire(universe_dir,out, *, client=None,warmup=20,from_month="2025-01",
            through_month="2026-12",max_symbol_sessions=70000,batch_size=100,
            failure_limit=3,now=None):
    """No broker or premium purchase; use only explicitly pinned raw SIP."""
    members,universe_meta=load_membership(universe_dir)
    requests,selected=plan(members,warmup=warmup,from_month=from_month,through_month=through_month)
    requested=sum(map(len,requests.values()))
    if not 1<=batch_size<=100 or requested>max_symbol_sessions or not 1<=failure_limit<=10:
        raise ValueError(f"declared acquisition budget exceeded: {requested} symbol-sessions")
    now=pd.Timestamp(now or datetime.now(timezone.utc)).tz_convert("UTC")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    parts=out/"sessions";parts.mkdir(exist_ok=True)
    config={"source":"ALPACA_SIP_RAW_RTH_REST","feed":"sip","price_basis":"raw",
            "timeframe":"1m","membership_sha256":universe_meta["membership_sha256"],
            "source_artifact":17338908552,"source_sha256":PRIMARY_ARCHIVE_SHA,
            "warmup_sessions":warmup,"from_month":from_month,"through_month":through_month,
            "requested_symbol_sessions":requested,"point_in_time_receipt_history":False,
            "point_in_time_universe_proven":False,"trading_enabled":False}
    path=out/"coverage.json"
    report=json.loads(path.read_text()) if path.exists() else {"config":config,"sessions":{},"files":{}}
    if report["config"]!=config:
        raise ValueError("resume directory config mismatch")
    report["status"]="IN_PROGRESS";report["files"]={}
    _write_json(out/"eligibility.json",selected)
    _write_json(path,report)
    client=client or AlpacaBarDataClient(stock_feed="sip")
    failed_consecutive=0
    for day,names in requests.items():
        d=_as_date(day)
        start,close=map(pd.Timestamp,calendar.session(d))
        start,close=start.tz_convert("UTC"),close.tz_convert("UTC")
        if now<close+pd.Timedelta(minutes=15):
            raise ValueError("SIP historical period must be at least 15 minutes old")
        grid=pd.date_range(start,close-pd.Timedelta(minutes=1),freq="min")
        fpath=parts/f"{day}.parquet"
        old=report["sessions"].get(day,{})
        if old.get("status")=="FETCHED" and fpath.exists() and sha(fpath)==old.get("sha256") and set(old["symbols"])==set(names):
            continue
        frames=[];meta={}
        for at in range(0,len(names),batch_size):
            batch=names[at:at+batch_size]
            if failed_consecutive>=failure_limit:
                meta.update({s:{"status":"NOT_REQUESTED_AFTER_FAILURE_LIMIT","expected":len(grid),"observed":None} for s in batch})
                continue
            try:
                received=client.historical(batch,"EQUITY","1m",start,close,now)
                if set(received)!=set(batch):
                    raise ValueError("missing explicit symbol keys")
                validated={s:_validate_frame(received[s],s,grid) for s in batch}
                for s,f in validated.items():
                    count=len(f)
                    meta[s]={"status":"COMPLETE" if count==len(grid) else "PARTIAL" if count else "MISSING",
                             "expected":len(grid),"observed":count,"zero_volume_rows":int(f.volume.eq(0).sum())}
                    frames.append(f)
                failed_consecutive=0
            except Exception as e:
                failed_consecutive+=1
                meta.update({s:{"status":"REQUEST_FAILED","expected":len(grid),"observed":None,"error_type":type(e).__name__} for s in batch})
        rows=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=["timestamp",*OHLCV,"symbol"])
        # All observed rows must be immutable and unambiguous.
        if rows.duplicated(["symbol","timestamp"]).any():
            raise ValueError("duplicate raw minute across batch")
        tmp=fpath.with_suffix(".tmp.parquet")
        rows.to_parquet(tmp,index=False,compression="zstd");tmp.replace(fpath)
        ok=all(v["observed"] is not None for v in meta.values())
        report["sessions"][day]={"status":"FETCHED" if ok else "PARTIAL_REQUEST_FAILURE","file":str(fpath.relative_to(out)),
                                  "sha256":sha(fpath),"rows":len(rows),"symbols":meta}
        _write_json(path,report)
        print("SESSION",day,len(rows),report["sessions"][day]["status"],flush=True)
    # Final per-symbol partitions preserve stable grouping for replay without
    # reading all 513×277 daily partitions repeatedly. Write bounded daily
    # row groups and checksum each final file. No public exports.
    import pyarrow as pa
    import pyarrow.parquet as pq
    symdir=out/"symbols";symdir.mkdir(exist_ok=True)
    writers={}
    try:
        for day,m in sorted(report["sessions"].items()):
            fpath=out/m["file"]
            if sha(fpath)!=m["sha256"]:raise ValueError("session checksum mismatch")
            df=pd.read_parquet(fpath)
            for s,rows in df.groupby("symbol",sort=False):
                tmp=symdir/f"{s}.tmp.parquet"
                t=pa.Table.from_pandas(rows[["timestamp",*OHLCV]],preserve_index=False)
                if s not in writers:
                    writers[s]=pq.ParquetWriter(tmp,t.schema,compression="zstd")
                writers[s].write_table(t)
    finally:
        for writer in writers.values():writer.close()
    for s in writers:
        tmp=symdir/f"{s}.tmp.parquet";dest=symdir/f"{s}.parquet";tmp.replace(dest)
        report["files"][s]={"file":str(dest.relative_to(out)),"sha256":sha(dest)}
    counts=Counter()
    observed=expected=failed_expected=0
    for m in report["sessions"].values():
        for item in m["symbols"].values():
            counts[item["status"]]+=1
            expected+=item["expected"]
            if item["observed"] is None:failed_expected+=item["expected"]
            else:observed+=item["observed"]
    report.update(status="FETCHED_WITH_COVERAGE_ACCOUNTED" if not failed_expected else "PARTIAL_REQUEST_FAILURE",
                  symbol_session_status_counts=dict(counts),expected_minute_rows=expected,
                  observed_minute_rows=observed,unverified_request_minutes=failed_expected,
                  vendor_missing_minutes=expected-observed-failed_expected,
                  eligibility_sha256=sha(out/"eligibility.json"),
                  limitations=["Raw SIP REST snapshot, historical receipt-time revisions and bid/ask unavailable.",
                     "Membership is adjusted-day rank proxy, no full PIT asset or split/security-ID history.",
                     "Raw price paths remain unadjusted. Split/rename/IPO discontinuities may affect cross-session ATR. No future split adjustment or gap fabrication.",
                     "Warmup-only rows do not qualify for trade dates; execution must validate raw price/risk independently."])
    _write_json(path,report)
    return report


class Top100MinuteArchive(MinuteArchive):
    """Verified raw SIP symbol files; yields SessionData compatible with study.

    Unrequested dates and request failures reset prior context and are labeled,
    not presented as market-data gaps or legitimate no-signal days.
    """
    def __init__(self,path):
        self.path=Path(path)
        self.report=json.loads((self.path/"coverage.json").read_text())
        cfg=self.report["config"]
        if cfg.get("source")!="ALPACA_SIP_RAW_RTH_REST" or cfg.get("price_basis")!="raw" or cfg.get("feed")!="sip" or cfg.get("timeframe")!="1m":
            raise ValueError("not a raw SIP minute archive")
        if self.report["status"]=="IN_PROGRESS":
            raise ValueError("archive acquisition incomplete; finalize first")
        self._daily_checkpoints={}
        self._expected_from=min(map(_as_date,self.report["sessions"]))
        self.metadata={"source_sha256":sha(self.path/"coverage.json"),"source_price_basis":"raw",
                      "feed":"sip","point_in_time_universe_proven":False,"source":"ALPACA_SIP_RAW_RTH_REST",
                      "corporate_actions":"No verified raw split/rename manifest; abrupt price gaps may be split events."}
        self.universe={s:"unverified_stock_proxy" for m in self.report["sessions"].values() for s in m["symbols"]}
        self.eligibility=json.loads((self.path/"eligibility.json").read_text())
        if sha(self.path/"eligibility.json")!=self.report["eligibility_sha256"]:
            raise ValueError("eligibility checksum mismatch")

    def sessions(self,start,end,*,symbols=None):
        start,end=_as_date(start),_as_date(end)
        if start>end:raise ValueError("invalid range")
        for symbol in sorted(set(symbols or self.universe)):
            if symbol not in self.universe:raise ValueError("symbol absent")
            info=self.report["files"].get(symbol)
            grouped={}
            if info:
                file=self.path/info["file"]
                if sha(file)!=info["sha256"]:raise ValueError("symbol checksum mismatch")
                rows=pd.read_parquet(file)
                dates=pd.to_datetime(rows.timestamp,utc=True).dt.tz_convert("America/New_York").dt.date
                for d,g in rows.groupby(dates,sort=False):
                    grouped[d]=[(r[0],r[1:]) for r in g[["timestamp",*OHLCV]].itertuples(index=False,name=None)]
            for session in self._run_symbol(symbol,start,end,lambda d:grouped.get(d,())):
                day=session.session_date.isoformat()
                evidence=self.report["sessions"].get(day,{}).get("symbols",{}).get(symbol)
                if evidence is None:
                    yield replace(session,status="not_requested")
                elif evidence["observed"] is None:
                    yield replace(session,status="request_failed")
                else:
                    yield session


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--universe",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--from-month",default="2025-01")
    ap.add_argument("--through-month",default="2026-12")
    ap.add_argument("--max-symbol-sessions",type=int,default=70000)
    args=ap.parse_args()
    report=acquire(args.universe,args.out,from_month=args.from_month,through_month=args.through_month,max_symbol_sessions=args.max_symbol_sessions)
    print("TOP100_MINUTE_COVERAGE",json.dumps({k:report[k] for k in ("status","symbol_session_status_counts","expected_minute_rows","observed_minute_rows","vendor_missing_minutes","unverified_request_minutes")}),flush=True)
    return 2 if report["status"]=="PARTIAL_REQUEST_FAILURE" else 0


if __name__=="__main__":
    raise SystemExit(main())
