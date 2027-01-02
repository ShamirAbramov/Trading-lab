"""Paired, opt-in alpha eligibility on the same causal equity replay candidates [DOT]."""
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from ..alpha_enhancements import (
    make_alpha_grid, prepare_alpha_tape, higher_timeframe_trend,
    rank_relative_strength, entry_window_allowed,
)
from ..risk_manager import ConfidenceInputs, grade_setup

def prepare_universe(frames, symbols, from_time, to_time, asset_class='EQUITY'):
    grid=make_alpha_grid(from_time,to_time,asset_class,source_minutes=5)
    return {s:prepare_alpha_tape(frames[s],asset_class,source_minutes=5,grid=grid)
            if s in frames and len(frames[s]) else None for s in sorted(symbols)}

def grade_candidates(candidates,tapes,*,asset_class='EQUITY',benchmark='SPY',
                     minimum_valid_names=30,require_full_universe=False):
    """No point-in-time constituents are inferred; observed subset is research proxy.

    For a 39-name archive at least 30 eligible names are required for top15 to
    be meaningful. Missing names recorded; strict full-universe arm optional.
    """
    accepted=[];counts=Counter();ranks={};coverage=Counter()
    for c in sorted(candidates,key=lambda x:(x.signal_at or x.entry_at,x.symbol)):
        counts['base_candidates']+=1
        if c.signal_at is None or c.adx is None or not c.adx<40:
            counts['missing_signal_or_strict_adx']+=1;continue
        if not c.vwap_near:counts['vwap_proximity']+=1;continue
        if not entry_window_allowed(c.signal_at,asset_class) or not entry_window_allowed(c.entry_at,asset_class):
            counts['session_window']+=1;continue
        trend=higher_timeframe_trend(tapes.get(c.symbol),c.signal_at,asset_class)
        if trend.status!='ok' or trend.direction!='bullish':
            counts['higher_trend_'+trend.status if trend.status!='ok' else 'higher_trend_not_bullish']+=1;continue
        rank=ranks.get(c.signal_at)
        if rank is None:
            rank=rank_relative_strength(tapes,tapes.get(benchmark),c.signal_at,asset_class)
            ranks[c.signal_at]=rank;coverage[rank.status]+=1
        if rank.valid_count<minimum_valid_names or (require_full_universe and rank.status!='ok'):
            counts['rank_coverage_insufficient']+=1;continue
        if c.symbol not in rank.top15:
            counts['outside_top15']+=1;continue
        r=rank.strengths[c.symbol]
        g=grade_setup(ConfidenceInputs(True,True,True,Decimal(str(c.rvol)),True,
            Decimal(str(r.own_return_pct)),Decimal(str(r.benchmark_return_pct)),r.status=='ok',
            'LONG',rank.top15.index(c.symbol)+1))
        if g.tier is None:counts[g.reason]+=1;continue
        accepted.append(replace(c,alpha_tier=g.tier,alpha_risk_fraction=float(g.risk_fraction)))
        counts['qualified_'+g.tier]+=1
    return accepted,dict(counts),dict(coverage)
