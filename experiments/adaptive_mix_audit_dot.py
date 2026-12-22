"""Independent, offline audit of the 2026-12-22 adaptive-mix run [DOT].

Frozen inputs/parameters; chronological cash ledger; no later-trade selection.
No production code, broker, live alerts or order submission. Raw archives stay private.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import itertools
import json
import os
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

BAR = 300_000_000_000
DAY = 288 * BAR
PENETRATION = 0.003
CRYPTO_FEE = 0.001
STOP_SLIP = 0.001
ETF_COST = 0.0005
MONTHS = pd.period_range('2017-01', '2026-11', freq='M')
ETFS = ('SPY','QQQ','IWM','TQQQ','UPRO','SPXL','SOXL','TNA')
FIXED_CRYPTO = (0.03, 0.04, 0.08, 6)
FIXED_ETF = 'SOXL'
ARTIFACTS = {
    'crypto': (17398398112, '173815571947371f295a2bb456defcff97fbf5af142523e4af1b7a4c27710c3c'),
    'etf': (17399064285, '333f4a9a49c0df6f493c24f61190e4cf5c67b6a29286c055532c356552798b02'),
}


class Candidate(NamedTuple):
    at: int
    symbol: str
    exit_at: int
    net: float
    reason: str


def obtain(key, root):
    artifact, expected = ARTIFACTS[key]
    zip_path = root / f'{key}.zip'
    repo, token = os.environ['GITHUB_REPOSITORY'], os.environ['GITHUB_TOKEN']
    url = f'https://api.github.com/repos/{repo}/actions/artifacts/{artifact}/zip'
    subprocess.run(['curl', '-fsSL', '--retry', '3', '-H', f'Authorization: Bearer {token}', '-o', str(zip_path), url], check=True)
    with zip_path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'{key}: archive checksum mismatch')
    dest = root / key
    dest.mkdir()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            wanted = name == 'crypto_5m.parquet' if key == 'crypto' else name.startswith('min1_fixed_') and name.endswith('.parquet')
            if not wanted:
                continue
            path = dest / name
            if path.exists():
                raise ValueError(f'duplicate archive member {name}')
            with z.open(info) as src, path.open('wb') as out:
                import shutil
                shutil.copyfileobj(src, out)
    return dest


def arrays(frame):
    """Sort deterministically; duplicate timestamps invalidate both rows, not arbitrary keep-last."""
    f = frame.sort_values('t', kind='stable')
    t = pd.to_datetime(f['t'], utc=True).to_numpy(dtype='datetime64[ns]')
    stamps = t.astype('int64')
    o,h,l,c = (f[col].to_numpy(dtype=float) for col in ('open','high','low','close'))
    valid = np.isfinite(o)&np.isfinite(h)&np.isfinite(l)&np.isfinite(c)&(l>0)&(h>=np.maximum(o,c))&(l<=np.minimum(o,c))
    duplicates = pd.Index(stamps).duplicated(keep=False)
    valid &= ~duplicates
    valid &= stamps != np.iinfo(np.int64).min
    month_end = ((t.astype('datetime64[M]') + np.timedelta64(1,'M')).astype('datetime64[ns]')).astype('int64')
    return stamps,o,h,l,c,valid,month_end,int(duplicates.sum())


def crypto_candidates(symbol, a, variant, fee=CRYPTO_FEE):
    t,o,h,l,c,valid,month_end,_ = a
    x,tp,sl,hours = variant
    if len(t)<2:
        return []
    # A limit is known from the previous CLOSED bar, never from a future price.
    eligible = valid[1:] & valid[:-1] & (np.diff(t)==BAR) & (l[1:] <= c[:-1]*(1-x)*(1-PENETRATION))
    candidates = []
    for k0 in np.flatnonzero(eligible)+1:
        k=int(k0)
        e=min(c[k-1]*(1-x),o[k]); stop=e*(1-sl); target=e*(1+tp)
        at=int(t[k]); deadline=min(at+hours*12*BAR,int(month_end[k])-BAR)
        # The same fill bar can hit the stop; favorable target on the fill bar is not credited.
        if l[k]<=stop:
            exit_price,exit_at,reason=stop*(1-STOP_SLIP),at+BAR,'same_bar_stop'
        elif deadline<=at:
            exit_price,exit_at,reason=c[k]*(1-STOP_SLIP),at+BAR,'month_close'
        else:
            exit_price,exit_at,reason=0.0,deadline+BAR,'unresolved_missing_bar'
            for j in range(k+1,k+1+hours*12):
                expected=at+(j-k)*BAR
                if expected>deadline:
                    break
                if j>=len(t) or t[j]!=expected or not valid[j]:
                    # Entry is retained; no selective deletion using its future missing bar.
                    exit_at=expected+BAR
                    break
                if l[j]<=stop:
                    exit_price,exit_at,reason=min(stop,o[j])*(1-STOP_SLIP),expected+BAR,'stop'
                    break
                if h[j]>=target:
                    exit_price,exit_at,reason=target,expected+BAR,'target'
                    break
                if expected==deadline:
                    exit_price,exit_at,reason=c[j]*(1-STOP_SLIP),expected+BAR,'timer_or_month_close'
                    break
        net=max(-1.0,exit_price/e*(1-fee)/(1+fee)-1)
        candidates.append(Candidate(at,symbol,int(exit_at),float(net),reason))
    return candidates


def cash_ledger(candidates, cap=3):
    """Only earlier realised exits release funds; deterministic timestamp/symbol tie-break.
    End-of-bar prices and exits from the same bar cannot fund that bar's entries.
    Positions are precomputed for evaluation only: result is used on settlement, never selection.
    """
    ordered=sorted(candidates,key=lambda c:(c.at,c.symbol))
    rejects=Counter(); exits=Counter(); months={}; rows=[]
    for month, stream in itertools.groupby(ordered, key=lambda c:pd.Timestamp(c.at,unit='ns').to_period('M')):
        cash=1.; used=0.; held=set(); heap=[]; counts=Counter(); seq=0
        def settle(before):
            nonlocal cash,used
            while heap and heap[0][0]<before:
                _,_,sym,stake,net,reason=heapq.heappop(heap)
                held.remove(sym);used-=stake;cash+=stake*(1+net);exits[reason]+=1
                rows.append((stake*net,net,reason))
        for c in stream:
            settle(c.at)
            d=c.at//DAY
            if counts[d]>=cap:
                rejects['daily_cap']+=1;continue
            if c.symbol in held:
                rejects['same_symbol_open']+=1;continue
            if len(heap)>=3:
                rejects['concurrent_cap']+=1;continue
            # Cost-basis equity deliberately avoids using any unreleased P&L.
            stake=(cash+used)/3
            if stake<=0 or cash+1e-12<stake:
                rejects['cash']+=1;continue
            stake=min(cash,stake);cash-=stake;used+=stake;held.add(c.symbol);counts[d]+=1;seq+=1
            heapq.heappush(heap,(c.exit_at,seq,c.symbol,stake,c.net,c.reason))
        boundary=int((month+1).start_time.value)
        if heap and max(z[0] for z in heap)>boundary:
            raise ValueError('position crossed predeclared month boundary')
        settle(boundary+1)
        if heap or used>1e-7 or cash< -1e-10:
            raise ValueError('cash / month-boundary accounting failed')
        months[month]=cash-1
    wins=sum(x[0]>0 for x in rows); gross_win=sum(max(x[0],0) for x in rows); gross_loss=-sum(min(x[0],0) for x in rows)
    return pd.Series(months,dtype=float),dict(candidates=len(ordered),fills=len(rows),wins=wins,
        profit_factor=gross_win/gross_loss if gross_loss else None, rejected=dict(rejects),exit_reasons=dict(exits),cap=cap)


def coverage_months(groups):
    """Use actual valid 5m bars, not mere presence of any row that day.
    Require a complete BTC clock and >=99.5% availability over observed symbol lives.
    Listing/delisting dates remain a proxy, not genuine point-in-time membership.
    """
    expected=Counter();observed=Counter();btc={}
    for sym,a in groups.items():
        t,_,_,_,_,valid,_,_=a
        ts=t[valid & (t % BAR == 0)]
        if not len(ts):continue
        first,last=int(ts[0]),int(ts[-1])
        mids=ts.astype('datetime64[ns]').astype('datetime64[M]').astype('int64')
        ids,counts=np.unique(mids,return_counts=True)
        actual=dict(zip(ids.tolist(),counts.tolist()))
        for m in MONTHS:
            start=int(m.start_time.value);end=int((m+1).start_time.value)
            lo=max(first,start);hi=min(last,end-BAR)
            if hi<lo:continue
            n=(hi-lo)//BAR+1
            got=int(actual.get(m.ordinal,0))
            expected[m]+=int(n);observed[m]+=got
            if sym=='BTCUSDT':btc[m]=got
    details={};covered=set()
    for m in MONTHS:
        exp,got=expected[m],observed[m]
        ratio=(got/exp if exp else 0.)
        full_btc=btc.get(m,0)==m.days_in_month*288
        ok=bool(full_btc and ratio>=.995)
        if ok:covered.add(m)
        details[str(m)]=dict(expected=exp,observed=got,coverage=ratio,complete_btc=full_btc,eligible=ok)
    return covered,details


def crypto_grid(path, *, fixed_callback=None):
    f=pd.read_parquet(path,columns=['symbol','t','open','high','low','close'])
    groups={str(sym):arrays(g) for sym,g in f.groupby('symbol',sort=True)}
    covered,details=coverage_months(groups)
    coverage=dict(rows=len(f),symbols=len(groups),eligible_months=len(covered),duplicate_rows=sum(a[-1] for a in groups.values()),by_month=details)
    del f
    matrix={}; quality={}; fixed2=None
    variants=list(itertools.product((.03,.05,.08),(.02,.04),(.04,.08),(1,6)))
    for v in [FIXED_CRYPTO]+[v for v in variants if v!=FIXED_CRYPTO]:
        cs=[]
        for sym,a in groups.items():
            cs.extend(crypto_candidates(sym,a,v))
        m,q=cash_ledger(cs,cap=3)
        m=m.reindex(MONTHS)
        for month in MONTHS:
            if month in covered and pd.isna(m[month]):m[month]=0.0
            if month not in covered:m[month]=np.nan
        key=label(v);matrix[key]=m;quality[key]=q
        if v==FIXED_CRYPTO:
            z,zq=cash_ledger(cs,cap=2);z=z.reindex(MONTHS)
            for month in MONTHS:
                if month in covered and pd.isna(z[month]):z[month]=0.0
                if month not in covered:z[month]=np.nan
            fixed2=(z,zq)
            if fixed_callback:fixed_callback(m,z,q,zq)
        print('VARIANT',key,'fills',q['fills'],'unresolved',q['exit_reasons'].get('unresolved_missing_bar',0),flush=True)
    return pd.DataFrame(matrix),quality,coverage,fixed2


def label(v):
    return f'x{v[0]:.2f}_tp{v[1]:.2f}_sl{v[2]:.2f}_h{v[3]}'


def etf_monthly(root, cost=ETF_COST):
    import exchange_calendars as xc
    cal=xc.get_calendar('XNYS',start='2016-01-01',end='2026-12-31')
    sessions=cal.sessions
    expected={d.date():int((cal.session_close(d)-cal.session_open(d)).total_seconds()/60) for d in sessions}
    f=pd.concat([pd.read_parquet(p,columns=['symbol','date','m','open','close']) for p in sorted(root.glob('min1_fixed_*.parquet'))],ignore_index=True)
    f=f[f['symbol'].isin(ETFS)].copy(); f['day']=pd.to_datetime(f['date']).dt.date
    days={}
    for (sym,d),g in f.groupby(['symbol','day']):
        n=expected.get(d)
        if not n:continue
        g=g[(g['m']>=0)&(g['m']<n)].sort_values('m')
        if len(g)!=n or not np.array_equal(g['m'].to_numpy(),np.arange(n)):
            continue
        p=g[['open','close']].to_numpy(float)
        if not np.isfinite(p).all() or (p<=0).any():continue
        days[(sym,d)]=(p[0,0],p[-1,1])
    out={};qa={}
    for sym in ETFS:
        values={};missing=Counter();total=Counter()
        for a,b in zip(sessions[:-1],sessions[1:]):
            m=pd.Period(a,freq='M')
            if m not in MONTHS or m!=pd.Period(b,freq='M'):continue # predetermined no overnight position crossing month boundary
            total[m]+=1
            x,y=days.get((sym,a.date())),days.get((sym,b.date()))
            if x is None or y is None:missing[m]+=1;continue
            ret=y[0]/x[1]*(1-cost)/(1+cost)-1
            values[m]=values.get(m,1.)*(1+ret)
        out[sym]=pd.Series({m:values[m]-1 if m in values and not missing[m] else np.nan for m in MONTHS})
        qa[sym]=dict(valid_sessions=sum(s==sym for s,_ in days),missing_required_nights=int(sum(missing.values())),complete_months=int(out[sym].notna().sum()))
    return pd.DataFrame(out),qa


def adaptive(C,N,look,step):
    picks={};returns={};last=None
    for m in MONTHS[MONTHS>=pd.Period('2019-01',freq='M')]:
        if step=='year' and m.month!=1:
            if last is None:
                returns[m]=np.nan;continue
            c,n,wc,wn=last
        else:
            cp=C.loc[m-look:m-1];npast=N.loc[m-look:m-1]
            cm=cp.mean().where(cp.count()==look).dropna();nm=npast.mean().where(npast.count()==look).dropna()
            c=cm.idxmax() if len(cm) else None;n=nm.idxmax() if len(nm) else None
            # A sleeve with incomplete lookback is explicitly unavailable, not cash by hindsight.
            if c is None or n is None:
                returns[m]=np.nan;last=None;continue
            vc=1/max(cp[c].std(),1e-6) if cm[c]>0 else 0.;vn=1/max(npast[n].std(),1e-6) if nm[n]>0 else 0.
            total=vc+vn;wc,wn=(vc/total,vn/total) if total else (0.,0.)
            last=(c,n,wc,wn);picks[str(m)]=last
        cr, nr=C.at[m,c],N.at[m,n]
        returns[m]=(wc*cr if wc else 0.)+(wn*nr if wn else 0.)
    return pd.Series(returns,dtype=float),picks


def stats(s):
    available=s.dropna();out=dict(months_expected=len(s),months_available=len(available),missing_months=[str(m) for m in s.index[s.isna()]])
    if len(available)!=len(s) or not len(s):
        out.update(status='NOT_AVAILABLE',observed_month_avg=float(available.mean()) if len(available) else None,
                   observed_worst_month=float(available.min()) if len(available) else None)
        return out
    equity=np.r_[1.,(1+s).cumprod().to_numpy()]; deposits=20000.;bank=20000.
    for ret in s:
        bank+=2000.;deposits+=2000.;bank*=1+ret
    out.update(status='COMPLETE',avg_month=float(s.mean()),geometric_month=float(equity[-1]**(1/len(s))-1),
               worst_month=float(s.min()),max_month_end_drawdown=float(np.min(equity/np.maximum.accumulate(equity)-1)),
               losing_months=int((s<0).sum()),end_no_deposits=float(20000*equity[-1]),
               contributions=deposits,ending_with_contributions=bank,net_pnl_with_contributions=bank-deposits)
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--crypto-file');ap.add_argument('--etf-dir');ap.add_argument('--out',default='out/adaptive_mix_audit_dot.json');args=ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        c=Path(args.crypto_file) if args.crypto_file else obtain('crypto',root)/'crypto_5m.parquet'
        n=Path(args.etf_dir) if args.etf_dir else obtain('etf',root)
        N,etf_quality=etf_monthly(n)
        def fixed_callback(c3,c2,q3,q2):
            s=.629*c3+.371*N[FIXED_ETF];s2=.629*c2+.371*N[FIXED_ETF]
            print('DOT_FIXED_PREVIEW',json.dumps(dict(fixed=stats(s.loc['2023-01':'2026-11']),recent=stats(s.loc['2025-01':'2026-11']),
                two=stats(s2.loc['2025-01':'2026-11']),crypto=stats(c3.loc['2025-01':'2026-11']),quality=q3,two_quality=q2),allow_nan=False),flush=True)
        C,quality,coverage,fixed2=crypto_grid(c,fixed_callback=fixed_callback)
    k=label(FIXED_CRYPTO)
    fixed=.629*C[k]+.371*N[FIXED_ETF]
    fixed_two=.629*fixed2[0]+.371*N[FIXED_ETF]
    a,pa=adaptive(C,N,24,'year');b,pb=adaptive(C,N,12,'month')
    series={'fixed':fixed,'fixed_two_entries':fixed_two,'A_yearly_24m':a,'B_monthly_12m':b,'fixed_crypto_only':C[k],'fixed_etf_only':N[FIXED_ETF]}
    res=dict(status='RESEARCH_ONLY',source_mode='local_unverified' if args.crypto_file or args.etf_dir else 'pinned_sha256_verified_archives',method='Chronological cash ledger; deterministic ties; limit penetration 0.3%; same-bar stop; explicit unresolvable-bar loss stress; exact ETF session grid; no month-crossing holdings; no new pristine holdout',
        archive_ids=ARTIFACTS,coverage=coverage,crypto_quality=quality,fixed_two_quality=fixed2[1],etf_quality=etf_quality,
        limitations=['The crypto archive selected coins using lifetime trading volume; observed life is only a coverage proxy, not point-in-time membership. Months require a complete BTC grid and 99.5% availability over observed lives.','OHLC bars cannot prove quote availability, queue position, or exact intrabar fill order.','This period was already examined in prior research; no fresh independent test period.','Drawdown is month-end only, not worst intramonth capital drawdown.','Transaction commissions/slippage are modeled; tax, FX, subscription and rebalancing costs excluded.'],
        results={name:{'2017_2022':stats(s.reindex(MONTHS).loc['2017-01':'2022-12']), '2023_2026':stats(s.reindex(MONTHS).loc['2023-01':'2026-11']), '2025_2026':stats(s.reindex(MONTHS).loc['2025-01':'2026-11'])} for name,s in series.items()},
        picks_A=pa,picks_B=pb)
    path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(res,indent=2,allow_nan=False))
    print('DOT_AUDIT_JSON',json.dumps(dict(results=res['results'],coverage=coverage,quality_fixed=quality[k],fixed_two=fixed2[1]),allow_nan=False),flush=True)

if __name__=='__main__':main()
