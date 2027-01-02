"""Strict paper/research position-scaling configuration [DOT]."""
from dataclasses import dataclass
from decimal import Decimal as D, InvalidOperation
from pathlib import Path
import json

class ConfigError(ValueError):
    pass

@dataclass(frozen=True)
class RiskConfig:
    schema_version:int
    mode:str
    starting_equity_usd:D
    risk_per_trade:D
    max_portfolio_heat:D
    daily_kill_return:D
    weekly_kill_return:D
    max_entries_per_day:int
    equity_primary_timeframe:str
    crypto_primary_timeframe:str
    portfolio_timezone:str
    week_start:str
    max_snapshot_age_seconds:int
    leverage_enabled:bool
    trading_enabled:bool

    @property
    def initial_capital(self): return self.starting_equity_usd
    @property
    def daily_kill_switch(self): return self.daily_kill_return
    @property
    def weekly_kill_switch(self): return self.weekly_kill_return

    def timeframe_seconds(self,asset_class):
        if asset_class=="EQUITY": return 900
        if asset_class=="CRYPTO": return 3600
        raise ConfigError("unsupported asset")

def _strict(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ConfigError(f"duplicate field: {k}")
        out[k]=v
    return out

def load_risk_config(path=None) -> RiskConfig:
    """Strict JSON-compatible YAML 1.2 subset (no extra parser dependency)."""
    path=Path(path) if path else Path(__file__).with_name("config.yaml")
    try:
        values=json.loads(path.read_text(),object_pairs_hook=_strict,parse_float=D)
        public={"initial_capital":"starting_equity_usd","daily_kill_switch":"daily_kill_return","weekly_kill_switch":"weekly_kill_return"}
        expected=(set(RiskConfig.__dataclass_fields__)-set(public.values()))|set(public)
        if type(values) is not dict or set(values)!=expected:
            raise ConfigError("config keys mismatch")
        values={public.get(k,k):v for k,v in values.items()}
        for k in ("starting_equity_usd","risk_per_trade","max_portfolio_heat","daily_kill_return","weekly_kill_return"):
            if isinstance(values[k],bool): raise ConfigError(k)
            values[k]=D(str(values[k]))
            if not values[k].is_finite(): raise ConfigError(k)
        c=RiskConfig(**values)
    except (OSError,TypeError,InvalidOperation,ValueError) as e:
        raise ConfigError(f"invalid risk config: {e}") from e
    return validate_risk_config(c)

def validate_risk_config(c:RiskConfig)->RiskConfig:
    if not isinstance(c,RiskConfig) or any(not isinstance(v,D) or not v.is_finite() for v in (
        c.starting_equity_usd,c.risk_per_trade,c.max_portfolio_heat,c.daily_kill_return,c.weekly_kill_return)):
        raise ConfigError("invalid typed config")
    if (type(c.schema_version) is not int or c.schema_version!=1 or c.mode!="PAPER_DRY_RUN"
        or c.trading_enabled is not False or c.leverage_enabled is not False
        or c.starting_equity_usd!=6000 or not 0<c.risk_per_trade<=D(".0075")
        or not c.risk_per_trade<=c.max_portfolio_heat<=D(".03")
        or not D("-.02")<=c.daily_kill_return<0
        or not D("-.045")<=c.weekly_kill_return<=c.daily_kill_return
        or type(c.max_entries_per_day) is not int or not 1<=c.max_entries_per_day<=2
        or c.equity_primary_timeframe!="15m" or c.crypto_primary_timeframe!="1h"
        or c.portfolio_timezone!="America/New_York" or c.week_start!="MONDAY"
        or type(c.max_snapshot_age_seconds) is not int or not 1<=c.max_snapshot_age_seconds<=30):
        raise ConfigError("unsafe or incompatible config")
    return c
