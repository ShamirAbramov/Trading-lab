"""Explicit research pipeline adapter; no connection or order submission."""
from __future__ import annotations

from datetime import datetime
from dataclasses import replace
from decimal import Decimal

import pandas as pd
import numpy as np

from .features import canonical_timeframe, compute_features
from .confluence import CONFIRMED_RESEARCH, evaluate_confluence, signal_identity
from .alpaca_executor import AssetRules, ExecutionPlan, PlanningError, Signal, plan_entry
from .state_manager import StateManager
from .position_manager import ACTIVE_POLICY, BASELINE_POLICY
from .screener import ScreenResult
from ..core import calendar


def analyze_closed_bars(frame: pd.DataFrame, *, asset_class: str, symbol: str,
                        timeframe: str, as_of: datetime, include_extended_patterns:bool=False, include_quant:bool=False) -> pd.DataFrame:
    """One decision per valid closed bar; no inferred live receipt or actual fills."""
    features = compute_features(frame, asset_class, timeframe, as_of)
    result = evaluate_confluence(features, asset_class, symbol, timeframe,
                                 include_extended_patterns=include_extended_patterns,include_quant_models=include_quant)
    # Explicitly preserve the data source on exported records, not only attrs.
    result['setup_status'] = np.where(result['status']==CONFIRMED_RESEARCH,'VALID_SETUP',result['status'])
    result['feed'] = frame.attrs.get('feed', 'LOCAL_UNVERIFIED')
    result['market_scope'] = frame.attrs.get('market_scope', 'UNKNOWN')
    result['observed_as_of'] = pd.Timestamp(as_of).tz_convert('UTC').isoformat()
    return result


def analyze_screened_bars(frame: pd.DataFrame, screen: ScreenResult, *, symbol: str,
                         timeframe: str, as_of: datetime) -> pd.DataFrame:
    """Use a contemporaneous selected universe without retroactively qualifying past bars."""
    now=pd.Timestamp(as_of)
    if now.tzinfo is None or now<screen.as_of or screen.trading_enabled is not False:
        raise ValueError('future or nonresearch universe')
    if symbol not in {c.symbol for c in screen.active_watch if c.reject_reason is None and c.status=='WATCH_ONLY'}:
        raise ValueError('symbol not selected by the screener')
    if frame.attrs.get('feed')!=screen.feed or frame.attrs.get('asset_class')!=screen.asset_class:
        raise ValueError('universe and data feed provenance mismatch')
    if screen.asset_class=='EQUITY':
        local_day=screen.as_of.tz_convert('America/New_York').date();session=calendar.session(local_day)
        if session is None or now>pd.Timestamp(session[1]):raise ValueError('equity screen session expired')
    elif now>=screen.as_of+pd.Timedelta(hours=4):raise ValueError('crypto screen expired')
    out=analyze_closed_bars(frame,asset_class=screen.asset_class,symbol=symbol,timeframe=timeframe,as_of=as_of)
    return out[out['bar_end']>screen.as_of].copy()


def plan_research_signal(row: pd.Series, rules: AssetRules, *, account_equity,
                         buying_power, as_of: datetime, risk_fraction='0.01',
                         allow_fractional=False, short_account_verified=False, exit_policy=BASELINE_POLICY) -> ExecutionPlan:
    """Adapt a qualified closed confluence decision to an inert, paper-only plan."""
    def flag(value, expected):
        return isinstance(value,(bool,np.bool_)) and bool(value) is expected
    if row.get('status') != CONFIRMED_RESEARCH or not all(flag(row.get(k), True) for k in ('warmup_pass','location_pass','volume_pass','regime_pass')):
        raise PlanningError('complete confluence-qualified research bar required')
    if not flag(row.get('trading_enabled'), False) or not flag(row.get('is_simulated_fill'), False):
        raise PlanningError('research flags required')
    tf = canonical_timeframe(str(row['timeframe']))
    duration = pd.Timedelta(tf)
    start, end, now = map(pd.Timestamp, (row['bar_start'], row['bar_end'], as_of))
    if any(pd.isna(t) or t.tzinfo is None for t in (start,end,now)) or end-start != duration or not end <= now < end+2*duration:
        raise PlanningError('missing timezone, forming bar or expired two-bar trigger')
    identity = signal_identity(row['asset_class'], row['symbol'], tf, start, row['direction'])
    if row.get('signal_id') != identity:
        raise PlanningError('conflicting signal identity')
    # Local history can be used for review/fixtures, never to infer eligibility for brokerage submission.
    signal = Signal(identity, row['symbol'], row['asset_class'], row['direction'], end.to_pydatetime(),
                    int(duration.total_seconds()), Decimal(str(row['high'])), Decimal(str(row['low'])),
                    Decimal(str(row['atr_14'])), confluence_passed=True, bar_closed=True)
    plan=plan_entry(signal, rules, account_equity, buying_power, risk_fraction=risk_fraction,
                    allow_fractional=allow_fractional, short_account_verified=short_account_verified,
                    now=now.to_pydatetime())
    if exit_policy==ACTIVE_POLICY and plan.is_native_bracket:
        # Explicit research substitution; native bracket child quantities cannot be reduced safely
        # until actual broker cancel/replace semantics are verified.
        plan=replace(plan,entry_mode="LOCAL_TRIGGER_VIRTUAL_OCO")
    elif exit_policy not in {ACTIVE_POLICY,BASELINE_POLICY}:
        raise PlanningError('unknown exit research policy')
    return plan


def register_research_plan(state: StateManager, plan: ExecutionPlan, *, as_of: datetime,
                           exit_policy=BASELINE_POLICY, price_increment=None) -> str:
    """Persist one ARMED plan; active policy is explicitly distinct, never a silent change."""
    if exit_policy==ACTIVE_POLICY:
        if price_increment is None:raise PlanningError('verified price increment required for active research')
        return state.register_active_plan(plan,as_of,price_increment=price_increment)
    if exit_policy!=BASELINE_POLICY:raise PlanningError('unknown exit research policy')
    return state.register_plan(plan, as_of)
