"""Account-wide portfolio risk budget and sticky kill switches [DOT].

No broker requests, orders, or autonomous portfolio allocations. Equity inputs
must already include fees, realized/unrealized PnL, and verified mark freshness.
"""
from __future__ import annotations
from datetime import datetime,timedelta
from dataclasses import dataclass
from decimal import Decimal as D
from pathlib import Path
from zoneinfo import ZoneInfo
import sqlite3

from .risk_config import RiskConfig,load_risk_config,validate_risk_config
from .pdt_guard import AccountSnapshot,BrokerRegime
from .alpaca_executor import ExecutionPlan,utc,dec,plain

ET=ZoneInfo("America/New_York")

@dataclass(frozen=True)
class PortfolioSnapshot:
    account_id:str
    observed_at:datetime
    current_equity:D
    day_open_equity:D
    week_open_equity:D
    day_key:str
    week_key:str
    day_net_external_flows:D
    week_net_external_flows:D
    open_risk_usd:D
    entries_today:int
    # verified source must cover entire account across equity and crypto.
    coverage_complete:bool=False
    fees_and_marks_complete:bool=False

@dataclass(frozen=True)
class RiskDecision:
    allowed:bool
    reason:str
    account_equity:D=D(0)
    buying_power:D=D(0)
    max_risk_usd:D=D(0)
    risk_fraction:D=D(0)
    day_return:D|None=None
    week_return:D|None=None
    entries_remaining:int=0

def period_keys(now):
    local=utc(now,"now").astimezone(ET).date()
    return local.isoformat(),(local-timedelta(days=local.weekday())).isoformat()

class PortfolioRiskGuard:
    """Persistent local ledger for one paper environment, no automatic dispatch."""
    def __init__(self,path:str|Path,config:RiskConfig|None=None):
        self.config=validate_risk_config(config) if config is not None else load_risk_config()
        self.db=sqlite3.connect(str(path),isolation_level=None,timeout=10)
        self.db.row_factory=sqlite3.Row
        self.db.executescript("""
          PRAGMA journal_mode=WAL;
          PRAGMA synchronous=FULL;
          CREATE TABLE IF NOT EXISTS ce_risk_kill(
          account_id TEXT NOT NULL, period TEXT NOT NULL, period_key TEXT NOT NULL,
          observed_at TEXT NOT NULL, return_value TEXT NOT NULL,
          PRIMARY KEY(account_id,period,period_key));
          CREATE TABLE IF NOT EXISTS ce_risk_entry(
          account_id TEXT NOT NULL, key TEXT NOT NULL, day_key TEXT NOT NULL,
          risk_usd TEXT NOT NULL, notional_usd TEXT NOT NULL,
          state TEXT NOT NULL CHECK(state IN ('RESERVED','FILLED','RECONCILED','VOID')),
          PRIMARY KEY(account_id,key));
        """)
    def close(self):
        self.db.close()

    @staticmethod
    def protective_exit():
        return RiskDecision(True,"PROTECTIVE_EXIT_NOT_ENTRY_RISK")

    @staticmethod
    def _deny(reason,**kw):
        return RiskDecision(False,reason,**kw)

    def _budget(self,p:PortfolioSnapshot,a:AccountSnapshot,now,asset_class,exclude_key=None):
        cfg=self.config
        if asset_class not in {"EQUITY","CRYPTO"} or a.mode!="PAPER_DRY_RUN" or not a.account_id or a.account_id!=p.account_id:
            return self._deny("ACCOUNT_OR_ASSET_UNVERIFIED")
        if p.coverage_complete is not True or p.fees_and_marks_complete is not True:
            return self._deny("PORTFOLIO_COVERAGE_MISSING")
        try:
            timestamp=utc(now,"now")
            ages=[timestamp-utc(t,"received") for t in (a.observed_at,p.observed_at)]
        except ValueError:
            return self._deny("INVALID_OBSERVATION_TIME")
        if any(not timedelta(0)<=x<=timedelta(seconds=cfg.max_snapshot_age_seconds) for x in ages):
            return self._deny("STALE_PORTFOLIO_OR_ACCOUNT")
        day,week=period_keys(now)
        if (p.day_key,p.week_key)!=(day,week):
            return self._deny("PERIOD_EQUITY_MISMATCH")
        vals=(p.current_equity,p.day_open_equity,p.week_open_equity,p.open_risk_usd,
              p.day_net_external_flows,p.week_net_external_flows)
        if any(not isinstance(x,D) or not x.is_finite() for x in vals) or min(vals[1:3])<=0 or p.open_risk_usd<0:
            return self._deny("PORTFOLIO_NUMBERS_INVALID")
        if type(p.entries_today) is not int or p.entries_today<0:
            return self._deny("ENTRY_COUNT_UNKNOWN")
        # Net funding flows are not profit. This simple flow-adjusted return
        # is an internal kill metric, not a reported time-weighted return.
        dr=(p.current_equity-p.day_net_external_flows)/p.day_open_equity-1
        wr=(p.current_equity-p.week_net_external_flows)/p.week_open_equity-1
        # Latches are written even if subsequent account flags are blocked.
        for period,key,r,lim in (("DAY",day,dr,cfg.daily_kill_return),("WEEK",week,wr,cfg.weekly_kill_return)):
            if r<=lim:
                self.db.execute("INSERT OR IGNORE INTO ce_risk_kill VALUES(?,?,?,?,?)",
                                (a.account_id,period,key,timestamp.isoformat(),plain(r)))
        if self.db.execute("SELECT 1 FROM ce_risk_kill WHERE account_id=? AND ((period='DAY' AND period_key=?) OR (period='WEEK' AND period_key=?))",
                           (a.account_id,day,week)).fetchone():
            return self._deny("KILL_SWITCH_LATCHED",day_return=dr,week_return=wr)
        if a.status!="ACTIVE" or a.currency!="USD" or not all(x is False for x in (a.account_blocked,a.trading_blocked,a.trade_suspended)):
            return self._deny("ACCOUNT_BLOCKED_OR_UNKNOWN",day_return=dr,week_return=wr)
        if a.regime not in {BrokerRegime.ALPACA_INTRADAY_MARGIN,BrokerRegime.LEGACY_CONFIRMED}:
            return self._deny("BROKER_REGIME_UNKNOWN")
        try:
            regime_age=timestamp-utc(a.regime_confirmed_at,"regime confirmation")
        except ValueError:
            return self._deny("BROKER_REGIME_UNKNOWN")
        if not timedelta(0)<=regime_age<=timedelta(hours=24):
            return self._deny("BROKER_REGIME_CONFIRMATION_STALE")
        funds=[a.cash,a.equity,a.buying_power]
        if a.effective_buying_power is not None: funds.append(a.effective_buying_power)
        if asset_class=="CRYPTO":
            if a.crypto_status!="ACTIVE": return self._deny("CRYPTO_NOT_ENABLED")
            funds.append(a.non_marginable_buying_power)
        if any(not isinstance(x,D) or not x.is_finite() or x<=0 for x in funds):
            return self._deny("BUYING_POWER_INVALID")
        current=min(p.current_equity,a.equity)
        if current<=0:
            return self._deny("NO_PORTFOLIO_EQUITY")
        rows=self.db.execute("SELECT * FROM ce_risk_entry WHERE account_id=? AND state IN ('RESERVED','FILLED') AND key<>?",
                             (a.account_id,exclude_key or "")).fetchall()
        pending_risk=sum((D(r["risk_usd"]) for r in rows),D(0))
        pending_cash=sum((D(r["notional_usd"]) for r in rows),D(0))
        # Prior-day unresolved entry could fill today: continue charging slot.
        slots=max(0,cfg.max_entries_per_day-p.entries_today-len(rows))
        available=max(D(0),min(funds)-pending_cash)
        risk=max(D(0),min(cfg.risk_per_trade*current,cfg.max_portfolio_heat*current-p.open_risk_usd-pending_risk))
        reason="BUDGET_READY"
        if not slots: reason="DAILY_ENTRIES_EXHAUSTED"
        elif risk<=0: reason="PORTFOLIO_HEAT_EXHAUSTED"
        elif available<=0: reason="NO_CASH_BUYING_POWER"
        return RiskDecision(reason=="BUDGET_READY",reason,current,available,risk,risk/current,dr,wr,slots)

    def sizing_budget(self,p:PortfolioSnapshot,a:AccountSnapshot,*,now:datetime,asset_class:str,direction="LONG"):
        """Always call before sizing; risk fraction already heat/cash constrained."""
        if direction!="LONG": return self._deny("UNLEVERAGED_LONG_ONLY")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            result=self._budget(p,a,now,asset_class)
        except BaseException:
            self.db.rollback();raise
        else:
            self.db.commit();return result

    def reserve_plan(self,p:PortfolioSnapshot,a:AccountSnapshot,plan:ExecutionPlan,*,now:datetime,fee_buffer_usd="0"):
        """Recheck actual plan after sizing; reserve heat, cash and entry slot atomically in this ledger."""
        if plan.mode!="PAPER_DRY_RUN" or plan.direction!="LONG":
            return self._deny("UNLEVERAGED_PAPER_ONLY")
        if plan.timeframe_seconds!=self.config.timeframe_seconds(plan.asset_class):
            return self._deny("PRIMARY_TIMEFRAME_MISMATCH")
        try:
            fee=dec(fee_buffer_usd,"fee buffer",positive=False)
            qty=dec(plan.qty,"quantity")
            limit=dec(plan.entry_limit,"entry limit")
            stop=dec(plan.stop_limit,"worst modeled stop limit")
            if stop>=limit or qty*(limit-stop)!=dec(plan.modeled_risk,"modeled risk"):
                return self._deny("PLAN_RISK_INCONSISTENT")
            risk=qty*(limit-stop)+fee
            notional=qty*limit+fee
        except ValueError:
            return self._deny("PLAN_NUMBERS_INVALID")
        key=plan.entry_client_id
        self.db.execute("BEGIN IMMEDIATE")
        try:
            decision=self._budget(p,a,now,plan.asset_class,key)
            if not decision.allowed: return decision
            old=self.db.execute("SELECT * FROM ce_risk_entry WHERE account_id=? AND key=?",(a.account_id,key)).fetchone()
            if old and (old["state"]!="RESERVED" or D(old["risk_usd"])!=risk or D(old["notional_usd"])!=notional):
                return self._deny("RESERVATION_CONFLICT")
            if risk>decision.max_risk_usd:
                return self._deny("PLAN_EXCEEDS_RISK_BUDGET")
            if notional>decision.buying_power:
                return self._deny("PLAN_EXCEEDS_CASH_BUDGET")
            if not old:
                self.db.execute("INSERT INTO ce_risk_entry VALUES(?,?,?,?,?,'RESERVED')",
                                (a.account_id,key,period_keys(now)[0],plain(risk),plain(notional)))
            return decision
        except BaseException:
            self.db.rollback();raise
        finally:
            if self.db.in_transaction:self.db.commit()

    def reconcile(self,account_id,key,*,state):
        """Only final authoritative evidence: FILLED; RECONCILED includes
        both open risk and today's confirmed entry count; VOID means no fill."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            old=self.db.execute("SELECT state FROM ce_risk_entry WHERE account_id=? AND key=?",(account_id,key)).fetchone()
            allowed={"RESERVED":{"FILLED","VOID"},"FILLED":{"FILLED","RECONCILED"},"RECONCILED":{"RECONCILED"},"VOID":{"VOID"}}
            if old is None or state not in allowed[old["state"]]: raise ValueError("invalid reservation reconciliation")
            self.db.execute("UPDATE ce_risk_entry SET state=? WHERE account_id=? AND key=?",(state,account_id,key))
        except BaseException:
            self.db.rollback();raise
        else:self.db.commit()
