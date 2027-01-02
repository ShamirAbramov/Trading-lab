"""Paper/research entry gate for broker buying power and legacy PDT [DOT].

Current Alpaca migration removed PDT-related response fields; their absence
must not be interpreted as zero day trades. No allocation, order or transport.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta, date
from decimal import Decimal as D, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Mapping, Sequence
import sqlite3
from .alpaca_executor import assert_paper_client, utc, dec, plain, PlanningError, ExecutionPlan, QuoteSnapshot, entry_payload


class BrokerRegime(str, Enum):
    ALPACA_INTRADAY_MARGIN = "ALPACA_INTRADAY_MARGIN"
    LEGACY_CONFIRMED = "LEGACY_CONFIRMED"
    UNKNOWN = "UNKNOWN"


def _get(obj, name):
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj,name,None)


def _enum(x):
    return str(getattr(x,"value",x)).upper()


def _number(value):
    if isinstance(value,bool) or value is None:
        raise ValueError("missing/invalid account number")
    try:
        x=D(str(value))
    except (InvalidOperation,ValueError) as e:
        raise ValueError("invalid account number") from e
    if not x.is_finite():
        raise ValueError("nonfinite account number")
    return x


@dataclass(frozen=True)
class AccountSnapshot:
    account_id: str
    observed_at: datetime
    status: str
    crypto_status: str
    currency: str
    cash: Optional[D]
    equity: Optional[D]
    buying_power: Optional[D]
    effective_buying_power: Optional[D]
    non_marginable_buying_power: Optional[D]
    account_blocked: Optional[bool]
    trading_blocked: Optional[bool]
    trade_suspended: Optional[bool]
    legacy_pdt: Optional[bool] = None
    legacy_count: Optional[int] = None
    regime: BrokerRegime = BrokerRegime.UNKNOWN
    regime_confirmed_at: Optional[datetime] = None
    mode: str = "PAPER_DRY_RUN"

    @classmethod
    def from_sdk(cls,account: Any, observed_at: datetime, *,
                 regime: BrokerRegime=BrokerRegime.UNKNOWN, regime_confirmed_at: Optional[datetime]=None):
        def optional(key):
            val=_get(account,key)
            if val is None:
                return None
            try:
                return _number(val)
            except ValueError:
                # A malformed value is not the same as an optional omitted one.
                # Preserve an invalid sentinel so the gate fails closed.
                return D("NaN")
        flag=lambda key: _get(account,key) if type(_get(account,key)) is bool else None
        count=_get(account,"daytrade_count")
        return cls(str(_get(account,"id") or ""),utc(observed_at,"receipt"),_enum(_get(account,"status")),
                   _enum(_get(account,"crypto_status")),_enum(_get(account,"currency")),
                   optional("cash"),optional("equity"),optional("buying_power"),optional("effective_buying_power"),
                   optional("non_marginable_buying_power"),flag("account_blocked"),flag("trading_blocked"),
                   flag("trade_suspended_by_user"),flag("pattern_day_trader"),
                   count if type(count) is int and count>=0 else None,regime,regime_confirmed_at)


def read_paper_account(client, *, now, regime=BrokerRegime.UNKNOWN, regime_confirmed_at=None) -> AccountSnapshot:
    """Explicit opt-in read-only SDK account query, exact paper endpoint only.

    `now` is an injected receipt clock callable. No live credentials, order
    submission, settings change or fallback to live.
    """
    assert_paper_client(client)
    account=client.get_account()
    return AccountSnapshot.from_sdk(account,now(),regime=regime,regime_confirmed_at=regime_confirmed_at)


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    reason: str
    cash_cap: D = D(0)
    legacy_slots_remaining: Optional[int] = None


class PDTGuard:
    """One SQLite ledger per paper account; no automatic leverage or crypto shift.

    The broker's current buying power is authoritative but not a reservation;
    outstanding local intent amounts are conservatively subtracted to avoid
    independently admitting several entries against one snapshot. An explicitly
    confirmed legacy mode additionally reserves slots within the supplied last
    five actual trading sessions. Confirmed filled entries retain reservation
    until broker reconciliation. Protective exits are never denied by this
    entry guard, regardless of stale/missing/bad account status.
    """
    def __init__(self,path: str|Path):
        self.db=sqlite3.connect(str(path),isolation_level=None,timeout=10)
        self.db.row_factory=sqlite3.Row
        self.db.executescript("""
          PRAGMA journal_mode=WAL;
          PRAGMA synchronous=FULL;
          CREATE TABLE IF NOT EXISTS pdt_reservations(
            account_id TEXT NOT NULL, key TEXT NOT NULL, asset_class TEXT NOT NULL,
            amount TEXT NOT NULL, session TEXT, legacy_slot INTEGER NOT NULL,
            state TEXT NOT NULL CHECK(state IN ('RESERVED','FILLED','RECONCILED','VOID')),
            PRIMARY KEY(account_id,key)
          );
        """)
    def close(self):
        self.db.close()

    @staticmethod
    def protective_exit() -> GuardDecision:
        """Entry guard does not block the state manager's verified reducing exit."""
        return GuardDecision(True,"EXIT_NOT_SUBJECT_TO_ENTRY_GATE")

    def _deny(self,reason,cap=D(0),slots=None):
        return GuardDecision(False,reason,cap,slots)

    def reserve_entry(self,snapshot:AccountSnapshot,*, key:str, asset_class:str, direction:str,
                      notional:Any, now:datetime, session:Optional[date]=None,
                      last_five_sessions:Optional[Sequence[date]]=None,
                      max_age_seconds:int=30, fee_buffer:Any="0") -> GuardDecision:
        if not key or asset_class not in {"EQUITY","CRYPTO"}:
            return self._deny("INVALID_REQUEST")
        if direction!="LONG":
            return self._deny("UNLEVERAGED_LONG_ONLY")
        if snapshot.mode!="PAPER_DRY_RUN" or not snapshot.account_id:
            return self._deny("UNVERIFIED_PAPER_ACCOUNT")
        try:
            age=utc(now,"now")-utc(snapshot.observed_at,"account receipt")
            amount=dec(notional,"notional")+dec(fee_buffer,"fee buffer",positive=False)
        except (ValueError,PlanningError):
            return self._deny("INVALID_ACCOUNT_OR_NOTIONAL")
        if not 0<max_age_seconds<=60 or not timedelta(0)<=age<=timedelta(seconds=max_age_seconds):
            return self._deny("STALE_ACCOUNT_SNAPSHOT")
        if snapshot.status!="ACTIVE" or snapshot.currency!="USD":
            return self._deny("ACCOUNT_NOT_ACTIVE_USD")
        if not all(x is False for x in (snapshot.account_blocked,snapshot.trading_blocked,snapshot.trade_suspended)):
            return self._deny("ACCOUNT_BLOCKED_OR_FLAG_UNKNOWN")
        if snapshot.regime not in {BrokerRegime.ALPACA_INTRADAY_MARGIN,BrokerRegime.LEGACY_CONFIRMED}:
            return self._deny("REGIME_UNKNOWN")
        if snapshot.regime_confirmed_at is None:
            return self._deny("REGIME_CONFIRMATION_MISSING")
        try:
            regime_age=utc(now,"now")-utc(snapshot.regime_confirmed_at,"regime confirmation")
        except ValueError:
            return self._deny("REGIME_CONFIRMATION_INVALID")
        if not timedelta(0)<=regime_age<=timedelta(hours=24):
            return self._deny("REGIME_CONFIRMATION_STALE")
        funds=[snapshot.cash,snapshot.equity,snapshot.buying_power]
        if snapshot.effective_buying_power is not None:
            funds.append(snapshot.effective_buying_power)
        if asset_class=="CRYPTO":
            if snapshot.crypto_status!="ACTIVE":
                return self._deny("CRYPTO_NOT_ENABLED")
            funds.append(snapshot.non_marginable_buying_power)
        if any(v is None or not isinstance(v,D) or not v.is_finite() for v in funds):
            return self._deny("BUYING_POWER_UNKNOWN")
        if any(v<=0 for v in funds):
            return self._deny("NO_UNLEVERAGED_BUYING_POWER")
        cap=min(funds)
        needs_slot=False
        if snapshot.regime==BrokerRegime.LEGACY_CONFIRMED and asset_class=="EQUITY":
            if type(snapshot.legacy_pdt) is not bool or type(snapshot.legacy_count) is not int or snapshot.legacy_count<0:
                return self._deny("LEGACY_PDT_FIELDS_UNAVAILABLE")
            if snapshot.equity<D(25000):
                if snapshot.legacy_pdt:
                    return self._deny("LEGACY_PDT_RESTRICTED")
                needs_slot=True
                sessions=tuple(last_five_sessions or ())
                if (type(session) is not date or len(sessions)!=5 or
                    any(type(d) is not date for d in sessions) or tuple(sorted(set(sessions)))!=sessions or sessions[-1]!=session):
                    return self._deny("LEGACY_EXCHANGE_SESSION_CALENDAR_REQUIRED")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            old=self.db.execute("SELECT * FROM pdt_reservations WHERE account_id=? AND key=?",(snapshot.account_id,key)).fetchone()
            if old:
                if D(old["amount"])==amount and old["asset_class"]==asset_class and old["state"]=="RESERVED" and old["legacy_slot"]==int(needs_slot):
                    # Idempotence still revalidates capacity and slot against new account state.
                    existing=True
                else:
                    return self._deny("RESERVATION_KEY_CONFLICT")
            else:
                existing=False
            rows=self.db.execute("SELECT * FROM pdt_reservations WHERE account_id=? AND key<>?",
                                 (snapshot.account_id,key)).fetchall()
            held=sum((D(r["amount"]) for r in rows if r["state"] in {"RESERVED","FILLED"}),D(0))
            available=max(D(0),cap-held)
            slots=None
            if needs_slot:
                # count may already include local fills; deliberately err
                # conservative, never subtract a guessed overlap.
                # Outside-window unreconciled reservations still count because
                # a resting order may fill in another session.
                count=sum(1 for r in rows if r["legacy_slot"] and r["state"] in {"RESERVED","FILLED","RECONCILED"})
                slots=max(0,3-snapshot.legacy_count-count)
                if slots<1:
                    return self._deny("LEGACY_DAY_TRADE_BUDGET_EXHAUSTED",available,slots)
            if amount>available:
                return self._deny("INSUFFICIENT_CASH_BUYING_POWER",available,slots)
            if not existing:
                self.db.execute("INSERT INTO pdt_reservations VALUES(?,?,?,?,?,?,'RESERVED')",
                    (snapshot.account_id,key,asset_class,plain(amount),session.isoformat() if session else None,int(needs_slot)))
            return GuardDecision(True,"ENTRY_RESERVED",available,slots-1 if slots is not None else None)
        except BaseException:
            self.db.rollback()
            raise
        finally:
            if self.db.in_transaction:
                self.db.commit()

    def reserve_plan(self,snapshot:AccountSnapshot,plan:ExecutionPlan,*,now:datetime,**kwargs):
        """Guard an existing paper preview before the caller registers its entry."""
        if plan.mode!="PAPER_DRY_RUN":
            return self._deny("NON_PAPER_PLAN")
        return self.reserve_entry(snapshot,key=plan.entry_client_id,asset_class=plan.asset_class,
                                  direction=plan.direction,notional=plan.qty*plan.entry_limit,now=now,**kwargs)

    def preview_entry(self,snapshot:AccountSnapshot,plan:ExecutionPlan,quote:QuoteSnapshot,*,now:datetime,**kwargs):
        """Opt-in integration of the existing quote-validating preview.

        No reservation if quote/trigger validation fails; only return inert
        payload on a permitted reservation. Caller must separately manage all
        StateManager admission and reconciliation, not dispatch to a broker.
        """
        payload=entry_payload(plan,quote,now)
        decision=self.reserve_plan(snapshot,plan,now=now,**kwargs)
        return decision,payload if decision.allowed else None

    def reconcile(self,account_id:str,key:str,*,terminal_no_fill:bool=False,
                  filled:bool=False, broker_snapshot_includes_fill:bool=False):
        """Read-only evidence-driven ledger update; no broker requests.

        No-fill cancel must be final authoritative; merely sending a cancellation
        is not release. Filled entries are retained until the caller confirms
        a refreshed authoritative broker snapshot incorporates the fill.
        """
        if sum(x is True for x in (terminal_no_fill,filled,broker_snapshot_includes_fill))!=1:
            raise ValueError("one explicit reconciled state required")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            r=self.db.execute("SELECT * FROM pdt_reservations WHERE account_id=? AND key=?",(account_id,key)).fetchone()
            if not r:
                raise ValueError("unknown reservation")
            state=r["state"]
            if terminal_no_fill and state in {"RESERVED","VOID"}:
                new="VOID"
            elif filled and state in {"RESERVED","FILLED"}:
                new="FILLED"
            elif broker_snapshot_includes_fill and state in {"FILLED","RECONCILED"}:
                new="RECONCILED"
            else:
                raise ValueError("contradictory or unreconciled reservation")
            self.db.execute("UPDATE pdt_reservations SET state=? WHERE account_id=? AND key=?",(new,account_id,key))
        except BaseException:
            self.db.rollback()
            raise
        else:
            self.db.commit()

    def reconcile_legacy_slot(self,account_id:str,key:str,*, broker_count_includes_roundtrip:bool=False,
                              verified_no_same_day_roundtrip:bool=False):
        """Release a legacy slot only once authoritative final evidence exists.

        A buy fill (and a cash reservation release) does not itself establish
        the broker's current PDT count, nor mean the position is not intraday.
        """
        if (broker_count_includes_roundtrip is True)==(verified_no_same_day_roundtrip is True):
            raise ValueError("one explicit final slot evidence required")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row=self.db.execute("SELECT * FROM pdt_reservations WHERE account_id=? AND key=?",(account_id,key)).fetchone()
            if not row or row["state"]!="RECONCILED":
                raise ValueError("fill not confirmed reflected by broker")
            self.db.execute("UPDATE pdt_reservations SET legacy_slot=0 WHERE account_id=? AND key=?",(account_id,key))
        except BaseException:
            self.db.rollback()
            raise
        else:
            self.db.commit()
