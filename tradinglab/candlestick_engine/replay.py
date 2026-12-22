"""Research-only fixed-2R vs active-exit replay of the same closed signals [DOT].

Reuses verified minute archive, common sizing and calendar. No quotes, no borrow
records: long-only, conservative confirmation at a subsequent minute open.
This is a proxy test, not proof of live execution or full premarket screening.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR
from heapq import heappush, heappop
from itertools import groupby
import json
from pathlib import Path

import pandas as pd

from ..core.bars import Bar, resample
from ..vwap_pullback_data import MinuteArchive
from ..vwap_pullback import _commission, _size
from .engine import analyze_closed_bars
from .position_manager import PositionManager, PositionBar

MINUTE=timedelta(minutes=1)
PERIODS={'2016-2022':('2016-01-04','2022-12-31'),'2023-2024':('2023-01-01','2024-12-31'),'2025-2026':('2025-01-01','2026-12-18')}


def tick(p):return D('.01') if p>=1 else D('.0001')
def rounded(p,up):
    p=D(str(p));step=tick(p)
    return (p/step).to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR)*step


@dataclass(frozen=True)
class Candidate:
    symbol:str
    day:str
    signal_id:str
    pattern:str
    entry_at:datetime
    entry:float
    stop:float
    screen_proxy:bool
    fixed:tuple
    active:tuple
    rvol:float=1.5
    adx:float|None=None
    signal_at:datetime|None=None
    vwap_near:bool=False
    alpha_risk_fraction:float|None=None
    alpha_tier:str|None=None
    quant_pass:bool|None=None


def find_entry(bars, signal_end, session_close, signal_high, signal_low, atr, timeframe_minutes=5):
    """Observe the first one-minute cross, submit only at the subsequent open.
    Must be within the two subsequent 5m bars and within the 5bp entry limit.
    Do not backdate to the pattern close or assume intrabar queue access.
    """
    high=D(str(signal_high));trigger=rounded(high,True)+2*tick(high)
    cap=rounded(trigger*D('1.0005'),False)
    stop=rounded(D(str(signal_low))-D('.25')*D(str(atr)),False)
    if not 0<stop<trigger<=cap:return None,'invalid_levels'
    deadline=signal_end+timedelta(minutes=2*timeframe_minutes)
    flat=session_close-timedelta(minutes=5)
    for i,b in enumerate(bars[:-1]):
        if b.time<signal_end:continue
        if b.time+MINUTE>=min(deadline,flat):break
        if D(str(b.high))>=trigger:
            following=bars[i+1]
            if following.time!=b.time+MINUTE:return None,'missing_next_minute'
            if not trigger<=D(str(following.open))<=cap:return None,'missed_or_retraced_trigger'
            # Worst permitted capped price, not an optimistic quote.
            return (i+1,float(cap),float(stop)),'triggered_next_open'
    return None,'ttl_no_confirmation'


def post_entry_bars(bars, entry_idx, atr_by_start, session_close):
    """Five-minute policy updates, first partial bucket excludes pre-fill prices."""
    flat=session_close-timedelta(minutes=5)
    groups=groupby(bars[entry_idx:],key=lambda b:b.time.replace(minute=b.time.minute-b.time.minute%5,second=0,microsecond=0))
    for start, group in groups:
        if start>=flat:break
        g=list(group);end=min(start+timedelta(minutes=5),flat)
        g=[b for b in g if b.time<end]
        if not g:continue
        a=atr_by_start.get(start)
        if a is None or not (a>0):raise ValueError('missing causal ATR for held position')
        yield PositionBar(end,D(str(g[0].open)),D(str(max(b.high for b in g))),D(str(min(b.low for b in g))),D(str(g[-1].close)),D(str(a)),session_close)


def exit_paths(bars, entry_idx, entry, stop, atr_by_start, session_close):
    """Same OHLC path, no same-bar tightening; both variants use stop-first.
    Scale is exactly one of two modeled units; real sizing is forced even below.
    """
    path=list(post_entry_bars(bars,entry_idx,atr_by_start,session_close))
    if not path:raise ValueError('no held bars')
    fixed=[];active=[];target=entry+2*(entry-stop)
    minute_open={b.time:b.open for b in bars}
    p=PositionManager.start('LONG',entry,stop,2,1,1,tick(D(str(entry))),bars[entry_idx].time)
    for b in path:
        if not fixed:
            if float(b.low)<=stop:fixed=[(1.,min(float(b.open),stop),b.end,'stop')]
            elif b.end>=session_close-timedelta(minutes=5):fixed=[(1.,minute_open[b.end],b.end,'eod_next_open')]
            elif float(b.high)>=target:fixed=[(1.,target,b.end,'target_2R')]
        if sum(x[0] for x in active)<1.:
            dec=PositionManager.evaluate(p,b);p=dec.position
            if dec.action=='SCALE_OUT':
                # Closed-bar market decision cannot retroactively fill at its intrabar milestone.
                px=minute_open[b.end]
                if px<=float(p.stop):
                    active.append((float(p.remaining)/2,px,b.end,'stop_before_scale_next_open'))
                else:
                    q=float(dec.quantity)/2;active.append((q,px,b.end,'scale_next_open'))
                    p=PositionManager.confirm_scale(p,dec.quantity)
            elif dec.action=='STOP':
                active.append((float(dec.quantity)/2,float(dec.price_level),b.end,'stop'))
            elif dec.action in {'HARD_TARGET','EOD'}:
                active.append((float(dec.quantity)/2,minute_open[b.end],b.end,dec.action.lower()+'_next_open'))
        if fixed and sum(x[0] for x in active)>=1.:break
    if not fixed or abs(sum(x[0] for x in active)-1.)>1e-9:raise ValueError('unsettled modeled position')
    return tuple(fixed),tuple(active)


def prepare_symbol(sessions, timeframe_minutes=5, *, alpha_frames=None, include_extended_patterns=False, include_quant=False):
    if timeframe_minutes not in (5,15,60):raise ValueError("unsupported research timeframe")
    count=Counter();daybars={};aggregated=[];proxy={};adv=deque(maxlen=20)
    for s in sessions:
        d=str(s.session_date);count[s.status]+=1
        if s.status!='complete':adv.clear();continue
        # Previous-day context only; adjusted archive means the absolute price/volume gates are proxies.
        pc=s.prior_close;atr=s.atr14
        proxy[d]=bool(len(adv)==20 and pc and atr and 10<=pc<=500 and sum(adv)/20>=20e6 and atr/pc>=.015)
        if proxy[d]:count['prior_daily_screen_proxy_pass']+=1
        adv.append(sum(b.close*b.volume for b in s.bars))
        daybars[d]=s
        aggregated.extend(resample(s.bars,5))
    if not aggregated:return [],count
    f=pd.DataFrame([(b.open,b.high,b.low,b.close,b.volume) for b in aggregated],columns=['open','high','low','close','volume'],index=pd.DatetimeIndex([b.time for b in aggregated]))
    sym=sessions[0].symbol
    if alpha_frames is not None and sym not in alpha_frames:
        alpha_frames[sym]=f.copy()  # complete 5m OHLCV only; independent higher-timeframe/rank preparation
    # Policy still manages completed 5m bars, while entry signals may use 15m/1h.
    policy_rows=analyze_closed_bars(f,asset_class='EQUITY',symbol=sym,timeframe='5m',as_of=f.index[-1]+pd.Timedelta('5m'),include_extended_patterns=include_extended_patterns,include_quant=include_quant)
    if timeframe_minutes==5: rows=policy_rows
    else:
        # Anchor 1h buckets to 09:30 ET, not UTC hour; reject partial session tails.
        step=timedelta(minutes=timeframe_minutes)
        combined=[]
        for sess in daybars.values():
            for offset in range(0,len(sess.bars)-timeframe_minutes+1,timeframe_minutes):
                chunk=sess.bars[offset:offset+timeframe_minutes]
                combined.append(Bar(chunk[0].time,chunk[0].open,max(x.high for x in chunk),min(x.low for x in chunk),chunk[-1].close,sum(x.volume for x in chunk)))
        if not combined:return [],count
        f=pd.DataFrame([(b.open,b.high,b.low,b.close,b.volume) for b in combined],columns=['open','high','low','close','volume'],index=pd.DatetimeIndex([b.time for b in combined]))
        tf={15:'15m',60:'1h'}[timeframe_minutes]
        rows=analyze_closed_bars(f,asset_class='EQUITY',symbol=sym,timeframe=tf,as_of=f.index[-1]+step,include_extended_patterns=include_extended_patterns,include_quant=include_quant)
    count['closed_bars']+=len(f);count['raw_watch']+=int((rows.status=='WATCH_ONLY').sum())
    count['bearish_no_borrow']+=int(((rows.status=='CONFIRMED_RESEARCH')&(rows.direction=='SHORT')).sum())
    confirmed=rows[(rows.status=='CONFIRMED_RESEARCH')&(rows.direction=='LONG')]
    count['qualified_longs']+=len(confirmed)
    count['warmup_blocked_bars']+=int((~rows.warmup_pass).sum())
    signal_dates={str(r.bar_end.date()) for r in confirmed.itertuples()}
    count['complete_sessions_with_qualified_long']+=len(signal_dates)
    count['complete_sessions_without_qualified_long']+=len(daybars)-len(signal_dates)
    atr_map=policy_rows['atr_14'].to_dict();out=[]
    for _,r in confirmed.iterrows():
        end=r.bar_end.to_pydatetime();d=str(end.astimezone(sessions[0].start.tzinfo).date())
        # All US regular sessions start/end on the same UTC date.
        s=daybars.get(d)
        if not s:count['missing_session_for_signal']+=1;continue
        result,reason=find_entry(s.bars,end,s.close,r.high,r.low,r.atr_14,timeframe_minutes)
        count[reason]+=1
        if result is None:continue
        i,entry,stop=result
        try:fixed,active=exit_paths(s.bars,i,entry,stop,atr_map,s.close)
        except ValueError:count['missing_exit_evidence']+=1;continue
        out.append(Candidate(sym,d,r.signal_id,'+'.join(r.pattern_names),s.bars[i].time,entry,stop,proxy[d],fixed,active,float(r.rvol),float(r.adx_14),end,
                             bool(pd.notna(r.session_vwap) and abs(r.low-r.session_vwap)<=.5*r.atr_14),
                             quant_pass=bool(r.quant_pass) if include_quant else None))
    return out,count


def run_portfolio(candidates,days,variant,proxy_only,slip_bps,initial=6000., *,
                  risk_fraction=.01, min_rvol=1.5, costs=None, performance_range=None,
                  covered_months=(), risk_limits=None, max_adx=None, alpha_mode=False, quant_mode=False, kelly_mode=False):
    if not 0<risk_fraction<=.01:raise ValueError("invalid modeled risk")
    cash=initial;peak=initial;dd=0.;profits=[];r_trades=[];curve=[];rejected=Counter();patterns=defaultdict(list); byday=defaultdict(list)
    for c in candidates:
        if (proxy_only and not c.screen_proxy) or c.rvol<min_rvol:continue
        if max_adx is not None and (c.adx is None or not 0<=c.adx<max_adx):
            rejected['adx_strict']+=1;continue
        if alpha_mode and (c.alpha_tier not in {'B','A+'} or c.alpha_risk_fraction not in {.005,.01}):
            rejected['missing_alpha_tier']+=1;continue
        if quant_mode and c.quant_pass is not True:
            rejected['quant_filter']+=1;continue
        byday[c.day].append(c)
    slip=slip_bps/1e4;per_share=.0035;minimum=.35
    week_key=None; week_start=initial; weekly_latched=False; risk_rejections=Counter();tier_counts=Counter();kelly_counts=Counter();closed_kelly=[];pending_kelly={};trade_seq=0
    for day in days:
        week=date.fromisoformat(day).isocalendar()[:2]
        if week != week_key:
            week_key=week; week_start=cash; weekly_latched=False
        day_start=cash; daily_latched=False
        heap=[];committed=0.;reserved_risk=0.;seen=set();n=0;seq=0
        def advance(at=None):
            nonlocal cash,committed,reserved_risk,daily_latched,weekly_latched
            while heap and (at is None or heap[0][0]<at):
                closed_at,_,proceeds,principal,release_risk,trade_id=heappop(heap)
                cash+=proceeds;committed-=principal;reserved_risk=max(0.,reserved_risk-release_risk)
                if kelly_mode:
                    from .kelly_sizer import ClosedTradeR
                    record=pending_kelly[trade_id]
                    record[0]+=proceeds;record[1]-=1
                    if record[1]==0:
                        closed_kelly.append(ClosedTradeR(str(trade_id),closed_at,len(closed_kelly),record[0]/record[2]))
                        del pending_kelly[trade_id]
                if risk_limits is not None:
                    equity=cash+committed
                    daily_latched |= equity<=day_start*(1+float(risk_limits.daily_kill_switch))
                    weekly_latched |= equity<=week_start*(1+float(risk_limits.weekly_kill_switch))
        for c in sorted(byday.get(day,()),key=lambda x:(x.entry_at,x.symbol,x.signal_id)):
            advance(c.entry_at)
            if c.symbol in seen:rejected['duplicate_symbol_day']+=1;continue
            if n>=int(risk_limits.max_entries_per_day if risk_limits is not None else 2):rejected['daily_cap']+=1;continue
            equity=cash+committed
            if risk_limits is not None and (daily_latched or weekly_latched):
                risk_rejections['daily_kill_switch' if daily_latched else 'weekly_kill_switch']+=1;continue
            trade_risk=c.alpha_risk_fraction if alpha_mode else risk_fraction
            if kelly_mode:
                from .kelly_sizer import kelly_size
                k=kelly_size(closed_kelly,decision_time=c.entry_at)
                kelly_counts[k.status]+=1
                trade_risk=float(k.risk_fraction)
                if not 0<trade_risk<=.011:rejected['kelly_abstain']+=1;continue
            if costs is None:
                qty=_size(min(cash,equity/3),equity,c.entry,c.stop,slip,trade_risk,per_share,minimum)
                entry_px=c.entry
                buy_fee=lambda q:_commission(q,per_share,minimum)
                sell_fee=lambda q,p:_commission(q,per_share,minimum)
            else:
                entry_px=c.entry*(1+costs.slip)
                slip=costs.slip
                buy_fee=lambda q:costs.fees(q,entry_px,'BUY')
                sell_fee=lambda q,p:costs.fees(q,p,'SELL')
                risk_per=entry_px-c.stop*(1-slip)
                hi=int(min(cash/entry_px,equity*trade_risk/risk_per,equity/3/entry_px))/2
                lo=0;hi=int(hi)
                while lo<hi:
                    mid=(lo+hi+1)//2;q=2*mid
                    # Reserve two separately rounded exit legs.
                    stop_fee=2*sell_fee(mid,c.stop*(1-slip))
                    if q*entry_px+buy_fee(q)<=min(cash,equity/3) and q*risk_per+buy_fee(q)+stop_fee<=equity*trade_risk:lo=mid
                    else:hi=mid-1
                qty=2*lo
            qty=(qty//2)*2  # same sizing for both arms, exact half scale
            if not qty:rejected['risk_or_cash_or_half_share']+=1;continue
            buy=qty*entry_px+buy_fee(qty)
            # Conservative admission using cost-basis equity less the worst planned initial stop,
            # including separately rounded sell fees. It is NOT a mark-to-market or gap-loss bound.
            half=qty//2
            planned_risk=max(0.,buy-qty*c.stop*(1-slip)+2*sell_fee(half,c.stop*(1-slip)))
            if risk_limits is not None:
                projected_floor=equity-reserved_risk-planned_risk
                if reserved_risk+planned_risk>equity*float(risk_limits.max_portfolio_heat)+1e-8:
                    risk_rejections['portfolio_heat']+=1;continue
                if projected_floor<day_start*(1+float(risk_limits.daily_kill_switch)):
                    risk_rejections['daily_risk_room']+=1;continue
                if projected_floor<week_start*(1+float(risk_limits.weekly_kill_switch)):
                    risk_rejections['weekly_risk_room']+=1;continue
            cash-=buy;committed+=qty*entry_px;reserved_risk+=planned_risk
            value=0.;trade_seq+=1
            if kelly_mode:pending_kelly[trade_seq]=[-buy,len(getattr(c,variant)),qty*(c.entry-c.stop)]
            for fraction,price,at,_ in getattr(c,variant):
                q=int(qty*fraction);proceeds=q*price*(1-slip)-sell_fee(q,price*(1-slip))
                value+=proceeds;seq+=1;heappush(heap,(at,seq,proceeds,q*entry_px,planned_risk*fraction,trade_seq))
            p=value-buy;r_trades.append((p,qty*(c.entry-c.stop)));profits.append((p,p/buy,day,c.pattern));patterns[c.pattern].append(p);seen.add(c.symbol);n+=1
            if alpha_mode:tier_counts[c.alpha_tier]+=1
        advance();peak=max(peak,cash);dd=max(dd,(peak-cash)/peak);curve.append((day,cash))
    gross=sum(max(0,x[0]) for x in profits);loss=-sum(min(0,x[0]) for x in profits)
    monthly=pd.Series({pd.Period(d,freq='M'):v for d,v in curve},dtype=float)
    # First/last incomplete calendar months aren't compared as monthly performance.
    monthly_ret=monthly.pct_change().iloc[:-1] if len(monthly)>1 else pd.Series(dtype=float)
    result=dict(trades=len(profits),wins=sum(x[0]>0 for x in profits),win_rate_pct=100*sum(x[0]>0 for x in profits)/len(profits) if profits else None,
        profit_factor=gross/loss if loss else None,mean_trade_pct=100*sum(x[1] for x in profits)/len(profits) if profits else None,
        start_usd=initial,end_usd=cash,return_pct=100*(cash/initial-1),mean_full_month_pct=100*float(monthly_ret.mean()) if len(monthly_ret.dropna()) else None,
        max_session_end_drawdown_pct=100*dd,rejected=dict(rejected),by_pattern={p:{'n':len(v),'net_usd':sum(v)} for p,v in patterns.items()})
    if risk_limits is not None:
        result['risk_guard']=dict(rejected=dict(risk_rejections),basis='cash_plus_cost_basis_minus_reserved_planned_stop_risk_not_intraday_mark',
            daily_kill_switch=float(risk_limits.daily_kill_switch),weekly_kill_switch=float(risk_limits.weekly_kill_switch),
            max_portfolio_heat=float(risk_limits.max_portfolio_heat),max_entries_per_day=int(risk_limits.max_entries_per_day),
            protective_exits_never_blocked=True,stop_gap_can_exceed_modeled_risk=True)
    if alpha_mode:
        result['research_alpha_tiers']=dict(tier_counts)
    if kelly_mode:
        result['kelly_decisions']=dict(kelly_counts)
    if performance_range:
        from .backtest.performance import metrics
        result['performance']=metrics(curve,r_trades,initial,start=performance_range[0],end=performance_range[1],covered_months=covered_months)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',required=True);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--symbols',nargs='*');args=ap.parse_args()
    ar=MinuteArchive(args.archive);candidates=[];coverage={}; all_days=set();day_quality=defaultdict(Counter)
    for sym,sessions in groupby(ar.sessions('2016-01-04','2026-12-18',symbols=args.symbols),key=lambda x:x.symbol):
        ss=list(sessions);all_days.update(str(s.session_date) for s in ss)
        for s in ss:day_quality[str(s.session_date)][s.status]+=1
        cs,count=prepare_symbol(ss);coverage[sym]=dict(count);candidates.extend(cs);print('SYMBOL',sym,dict(count),flush=True)
    results={};coverage_periods={}
    for period,(start,end) in PERIODS.items():
        days=sorted(d for d in all_days if start<=d<=end);cs=[c for c in candidates if start<=c.day<=end]
        totals=Counter(); market=Counter()
        for d in days:
            c=day_quality[d];totals.update(c);valid=c.get('complete',0)
            market['none_complete' if not valid else 'all_complete' if valid==sum(c.values()) else 'partial']+=1
        coverage_periods[period]=dict(symbol_sessions=dict(totals),market_sessions=dict(market))
        results[period]={f'{variant}_{"screen_proxy" if proxy else "all"}_{slip}bps':run_portfolio(cs,days,variant,proxy,slip) for variant in ('fixed','active') for proxy in (False,True) for slip in (10,15)}
    report=dict(mode='OFFLINE_RESEARCH',trading_enabled=False,source=ar.metadata,coverage=coverage,coverage_periods=coverage_periods,results=results,
        limitations=['Archive is split adjusted, feed not recorded per row, 39 retrospective symbols; daily screen only proxy, no premarket/gap ranking or point-in-time universe.','No historical bid/ask, short borrow, full tick execution, or validated live order acceptance. Long-only, strict subsequent open within 5bp cap, stop-first, next-bar stop updates; active scale/hard/time market intents fill at subsequent minute open, not the historical threshold. Protective stop execution is modeled, not a guarantee of stop-limit liquidity.','Max two entries per day, even whole share sizing, 1% risk and 1/3 position cap, commission $0.0035/share min $0.35 per leg, 10/15bps exits. Equity drawdown session-end, not intraminute.','No fresh independent holdout, no capital deployment or promotion.'])
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,indent=2,allow_nan=False));print('CANDLE_REPLAY_JSON',json.dumps(dict(results=results,coverage_periods=coverage_periods),allow_nan=False),flush=True)

if __name__=='__main__':main()
