"""Explicit research pipeline adapter; no connection or order submission."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pandas as pd
import numpy as np

from .features import canonical_timeframe, compute_features
from .confluence import CONFIRMED_RESEARCH, evaluate_confluence, signal_identity
from .alpaca_executor import AssetRules, ExecutionPlan, PlanningError, Signal, plan_entry
from .state_manager import StateManager


def analyze_closed_bars(frame: pd.DataFrame, *, asset_class: str, symbol: str,
                        timeframe: str, as_of: datetime) -> pd.DataFrame:
    """One decision per valid closed bar; no inferred live receipt or actual fills."""
    features = compute_features(frame, asset_class, timeframe, as_of)
    result = evaluate_confluence(features, asset_class, symbol, timeframe)
    # Explicitly preserve the data source on exported records, not only attrs.
    result['feed'] = frame.attrs.get('feed', 'LOCAL_UNVERIFIED')
    result['market_scope'] = frame.attrs.get('market_scope', 'UNKNOWN')
    result['observed_as_of'] = pd.Timestamp(as_of).tz_convert('UTC').isoformat()
    return result


def plan_research_signal(row: pd.Series, rules: AssetRules, *, account_equity,
                         buying_power, as_of: datetime, risk_fraction='0.01',
                         allow_fractional=False, short_account_verified=False) -> ExecutionPlan:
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
    return plan_entry(signal, rules, account_equity, buying_power, risk_fraction=risk_fraction,
                      allow_fractional=allow_fractional, short_account_verified=short_account_verified,
                      now=now.to_pydatetime())


def register_research_plan(state: StateManager, plan: ExecutionPlan, *, as_of: datetime) -> str:
    """Persist a deterministic ARMED plan; no SUBMIT intent until a separate quote confirmation."""
    return state.register_plan(plan, as_of)
