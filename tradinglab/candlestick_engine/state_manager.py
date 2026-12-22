"""SQLite paper-dry-run lifecycle and idempotent virtual OCO intents [DOT].

This is a durable state machine, not an order router: it emits *inert*
SUBMIT/CANCEL intents for review or a fake transport and never calls Alpaca.
Cumulative broker-like snapshots, not fill deltas, drive the accounting.

A cancel *request* does not release funds/qty. Even a stream cancel event is
not enough to authorize the opposing exit: a final authoritative order snapshot
(with cumulative quantity) must be supplied with reconciled=True.  The order
dispatcher/reconciler for a real paper account is intentionally not connected.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from pathlib import Path
from typing import Any, Mapping, Optional

from .alpaca_executor import (MODE, ZERO, ExecutionPlan, PlanningError, QuoteSnapshot,
                              dec, entry_payload, enum_value, exit_payload, plain, utc)

from .position_manager import ACTIVE_POLICY, Position, PositionBar, PositionManager

TERMINAL = {"FILLED", "CANCELED", "EXPIRED", "REJECTED"}
ACTIVE = {"INTENT", "OPEN", "PARTIAL", "CANCEL_PENDING", "TERMINAL_UNRECONCILED"}
FINISHED_TRADES = {"CLOSED", "CANCELED"}


class StateError(ValueError):
    pass


def _get(obj: Any, key: str, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _stamp(at: datetime) -> str:
    return utc(at, "observation").isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class StateManager:
    """Use one local SQLite file per simulated account (never a live account)."""
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(str(path), timeout=10, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS ce_trades(
            id TEXT PRIMARY KEY,
            signal_id TEXT UNIQUE NOT NULL,
            symbol TEXT NOT NULL,
            asset_class TEXT NOT NULL,
            timeframe_seconds INTEGER NOT NULL,
            plan TEXT NOT NULL,
            mode TEXT NOT NULL CHECK(mode='PAPER_DRY_RUN'),
            status TEXT NOT NULL,
            last_bar_end TEXT NOT NULL,
            bars_seen INTEGER NOT NULL DEFAULT 0 CHECK(bars_seen BETWEEN 0 AND 2),
            stop_requested INTEGER NOT NULL DEFAULT 0 CHECK(stop_requested IN (0,1)),
            last_stop_quote_at TEXT,
            last_error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS ce_active_symbol
        ON ce_trades(asset_class,symbol) WHERE status NOT IN ('CLOSED','CANCELED');
        CREATE TABLE IF NOT EXISTS ce_orders(
            id TEXT PRIMARY KEY,
            trade_id TEXT NOT NULL REFERENCES ce_trades(id),
            role TEXT NOT NULL,
            qty TEXT NOT NULL,
            filled TEXT NOT NULL DEFAULT '0',
            status TEXT NOT NULL,
            reconciled INTEGER NOT NULL DEFAULT 0 CHECK(reconciled IN (0,1)),
            terminal_status TEXT,
            updated_at TEXT NOT NULL,
            UNIQUE(trade_id,role)
        );
        CREATE TABLE IF NOT EXISTS ce_intents(
            id TEXT PRIMARY KEY,
            trade_id TEXT NOT NULL REFERENCES ce_trades(id),
            order_id TEXT NOT NULL REFERENCES ce_orders(id),
            kind TEXT NOT NULL CHECK(kind IN ('SUBMIT','CANCEL')),
            payload TEXT NOT NULL,
            mode TEXT NOT NULL CHECK(mode='PAPER_DRY_RUN'),
            state TEXT NOT NULL CHECK(state IN ('PENDING','ACKED','VOID')),
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS ce_active_positions(
            trade_id TEXT PRIMARY KEY REFERENCES ce_trades(id),
            policy TEXT NOT NULL CHECK(policy='ACTIVE_R_SCALE_TRAIL'),
            price_increment TEXT NOT NULL,
            fill_avg TEXT,
            fill_avg_qty TEXT,
            state TEXT,
            exit_reason TEXT,
            revision INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS ce_events(
            id TEXT PRIMARY KEY,
            order_id TEXT NOT NULL REFERENCES ce_orders(id),
            payload TEXT NOT NULL,
            observed_at TEXT NOT NULL
        );
        """)

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.rollback()
            raise
        else:
            self.db.commit()

    def _trade(self, trade_id: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM ce_trades WHERE id=?", (trade_id,)).fetchone()
        if row is None:
            raise StateError("unknown trade")
        return row

    def _order(self, oid: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM ce_orders WHERE id=?", (oid,)).fetchone()
        if row is None:
            raise StateError("unknown order identity; reconcile before applying")
        return row

    def _orders(self, trade_id: str) -> dict[str, sqlite3.Row]:
        return {r["role"]: r for r in self.db.execute("SELECT * FROM ce_orders WHERE trade_id=?", (trade_id,))}

    @staticmethod
    def _plan(row: sqlite3.Row) -> ExecutionPlan:
        return ExecutionPlan.from_dict(json.loads(row["plan"]))

    def _set(self, tid: str, status: str, at: str, error: Optional[str] = None):
        self.db.execute("UPDATE ce_trades SET status=?, updated_at=?, last_error=? WHERE id=?",
                        (status, at, error, tid))

    def _fault(self, tid: str, reason: str, at: str):
        # Keep known protection/order state, but do not expose new submits
        # based on a contradictory snapshot. Manual reconciliation is required.
        self._set(tid, "RECONCILE_REQUIRED", at, reason)
        self.db.execute("UPDATE ce_intents SET state='VOID' WHERE trade_id=? AND kind='SUBMIT' AND state='PENDING'", (tid,))

    def _register(self, plan: ExecutionPlan, at: str) -> str:
        if plan.mode != MODE or plan.ttl_bars != 2:
            raise StateError("only offline paper plans with two-bar TTL allowed")
        old = self.db.execute("SELECT * FROM ce_trades WHERE id=?", (plan.trade_id,)).fetchone()
        encoded = _json(plan.to_dict())
        if old is not None:
            if old["plan"] != encoded:
                raise StateError("same bar/symbol has a conflicting plan; no second intent")
            return plan.trade_id
        try:
            self.db.execute("""INSERT INTO ce_trades
                (id,signal_id,symbol,asset_class,timeframe_seconds,plan,mode,status,last_bar_end,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,'ARMED',?,?,?)""",
                (plan.trade_id, plan.signal_id, plan.symbol, plan.asset_class, plan.timeframe_seconds, encoded,
                 MODE, _stamp(plan.signal_bar_end), at, at))
        except sqlite3.IntegrityError as exc:
            raise StateError("duplicate signal or active position/pending order already exists for this asset") from exc
        return plan.trade_id

    def register_plan(self, plan: ExecutionPlan, now: datetime) -> str:
        """Persist the trigger before waiting for the confirming quote."""
        at = _stamp(now)
        if utc(now, "now") < plan.signal_bar_end:
            raise StateError("cannot register before signal closed")
        with self._transaction():
            return self._register(plan, at)

    def register_active_plan(self, plan: ExecutionPlan, now: datetime, *, price_increment: Any) -> str:
        """Opt-in active policy. Native bracket has reserved exits; refuse it.

        Use an explicitly prepared virtual plan before registration. Fixed-2R
        records are never migrated, and there is no automatic route change.
        """
        tick=dec(price_increment,"price_increment")
        if plan.is_native_bracket:
            raise StateError("active lifecycle cannot coexist with native bracket; explicit virtual route required")
        at=_stamp(now)
        if utc(now,"now") < plan.signal_bar_end:
            raise StateError("open signal bar")
        with self._transaction():
            old=self.db.execute("SELECT * FROM ce_trades WHERE id=?",(plan.trade_id,)).fetchone()
            mode=self._active(plan.trade_id)
            if old and mode is None:
                raise StateError("cannot change prior fixed-2R policy")
            tid=self._register(plan,at)
            if mode and D(mode["price_increment"])!=tick:
                raise StateError("active policy price increment changed")
            self.db.execute("INSERT OR IGNORE INTO ce_active_positions(trade_id,policy,price_increment) VALUES(?,?,?)",
                            (tid,ACTIVE_POLICY,plain(tick)))
            return tid

    def _active(self,tid):
        return self.db.execute("SELECT * FROM ce_active_positions WHERE trade_id=?",(tid,)).fetchone()

    def _position(self,active):
        return Position.from_dict(json.loads(active["state"])) if active and active["state"] else None

    def _save_position(self,tid,p):
        self.db.execute("UPDATE ce_active_positions SET state=?,revision=? WHERE trade_id=?",
                        (_json(p.to_dict()),p.revision,tid))

    def _active_exit_reason(self,tid,reason):
        self.db.execute("UPDATE ce_active_positions SET exit_reason=COALESCE(exit_reason,?) WHERE trade_id=?",
                        (reason,tid))

    def _advance_active(self,tid,at,plan,row,orders,active):
        entry=orders.get("ENTRY")
        if not entry:
            if active["exit_reason"]:
                self._set(tid,"CANCELED",at,"active session cutoff before entry")
            return
        remaining=self._remaining(orders)
        if remaining<0:
            self._fault(tid,"active cumulative exits exceed entry",at)
            return
        done=self._terminal(entry)
        if not done:
            if row["stop_requested"] or active["exit_reason"]:
                if row["stop_requested"]:
                    self._active_exit_reason(tid,"STOP")
                self._request_cancel(entry,at)
            self._set(tid,"ACTIVE_ENTRY_PARTIAL_UNANCHORED" if D(entry["filled"])>0 else
                      "ACTIVE_ENTRY_PENDING",at)
            return
        if D(entry["filled"])==0:
            self._set(tid,"CANCELED",at)
            return
        p=self._position(active)
        if p is None:
            if active["fill_avg"] is None or D(active["fill_avg_qty"])!=D(entry["filled"]):
                if row["stop_requested"] or active["exit_reason"]:
                    # Defensive flatten does not require a favorable R anchor.
                    if remaining>0 and "STOP" not in orders:
                        try:
                            payload=exit_payload(plan,"STOP",remaining,f"dot-ce-{tid[:36]}-stop")
                            self._add_order(plan,"STOP",remaining,payload,at)
                        except PlanningError as e:
                            self._fault(tid,f"unanchored emergency exit invalid: {e}",at)
                            return
                    if remaining==0:
                        self._set(tid,"CLOSED",at)
                    elif "STOP" in orders and self._terminal(orders["STOP"]):
                        self._fault(tid,"unanchored emergency exit left residual quantity",at)
                    else:
                        self._set(tid,"ACTIVE_FINAL_EXIT_PENDING",at)
                else:
                    self._set(tid,"ACTIVE_WAIT_FILL_AVG",at,"confirmed weighted average missing")
                return
            try:
                # at is observation time; bars spanning prior fills are excluded.
                p=PositionManager.start(plan.direction,active["fill_avg"],plan.stop,entry["filled"],
                    plan.qty_increment,plan.min_qty,active["price_increment"],datetime.fromisoformat(at))
            except ValueError as e:
                self._fault(tid,f"invalid weighted-fill risk anchor: {e}",at)
                return
            self._save_position(tid,p)
        scale=orders.get("SCALE")
        if scale and self._terminal(scale) and not p.scale_reconciled:
            try:
                p=PositionManager.confirm_scale(p,scale["filled"])
                self._save_position(tid,p)
            except ValueError as e:
                self._fault(tid,f"invalid scale reconciliation: {e}",at)
                return
        if row["stop_requested"]:
            self._active_exit_reason(tid,"STOP")
        reason=self._active(tid)["exit_reason"]
        if reason:
            if scale and not self._terminal(scale):
                self._request_cancel(scale,at)
                self._set(tid,"ACTIVE_EXIT_WAIT_SCALE_CANCEL",at)
                return
            final=orders.get("STOP")
            if remaining==0:
                self._set(tid,"CLOSED",at)
                return
            if final:
                if self._terminal(final):
                    self._fault(tid,"active final exit ended with residual quantity",at)
                else:
                    self._set(tid,"ACTIVE_FINAL_EXIT_PENDING",at)
                return
            try:
                payload=exit_payload(plan,"STOP",remaining,f"dot-ce-{tid[:36]}-stop")
                self._add_order(plan,"STOP",remaining,payload,at)
                self._set(tid,"ACTIVE_FINAL_EXIT_PENDING",at)
            except PlanningError as e:
                self._fault(tid,f"active exit cannot be represented: {e}",at)
            return
        self._set(tid,"ACTIVE_SCALE_PENDING" if scale and not self._terminal(scale) else "ACTIVE_POSITION_OPEN",at)

    def observe_position_bar(self,tid: str,bar: PositionBar) -> dict:
        """Opt-in closed-bar active decisions; no broker dispatch or fill assumption."""
        if bar.closed is not True:
            raise StateError("forming bar cannot update active position")
        at=_stamp(bar.end)
        with self._transaction():
            row=self._trade(tid)
            plan=self._plan(row)
            active=self._active(tid)
            if active is None:
                raise StateError("not an active-policy trade")
            if plan.asset_class=="EQUITY" and bar.session_close is None:
                raise StateError("verified equity session close required")
            if row["status"] in FINISHED_TRADES | {"RECONCILE_REQUIRED"} or active["exit_reason"]:
                return self._snapshot(tid)
            p=self._position(active)
            if p is None:
                if bar.closed is True and bar.session_close is not None and bar.end>=bar.session_close-timedelta(minutes=5):
                    self._active_exit_reason(tid,"EOD")
                    self._advance(tid,at)
                return self._snapshot(tid)
            # A bar spanning the fill observation cannot establish favorable
            # movement after entry. Skip until a complete subsequent bar.
            # A verified session cutoff still triggers a flatten intent.
            if bar.end-timedelta(seconds=plan.timeframe_seconds)<p.fill_time:
                if bar.session_close is not None and bar.end>=bar.session_close-timedelta(minutes=5):
                    self._active_exit_reason(tid,"EOD")
                    self._advance(tid,at)
                return self._snapshot(tid)
            decision=PositionManager.evaluate(p,bar)
            if decision.position==p:
                return self._snapshot(tid)
            self._save_position(tid,decision.position)
            if decision.action=="SCALE_OUT":
                # Market intent issued only after the bar closed. Never fill at
                # the intrabar milestone. No native TP was submitted.
                if "SCALE" not in self._orders(tid):
                    payload=exit_payload(plan,"STOP",decision.quantity,f"dot-ce-{tid[:36]}-scale")
                    self._add_order(plan,"SCALE",decision.quantity,payload,at)
            elif decision.action in {"STOP","HARD_TARGET","EOD"}:
                self._active_exit_reason(tid,decision.action)
            self._advance(tid,at)
            return self._snapshot(tid)

    def _add_order(self, plan: ExecutionPlan, role: str, qty: D, payload: dict, at: str):
        oid = payload["client_order_id"]
        self.db.execute("INSERT INTO ce_orders(id,trade_id,role,qty,status,updated_at) VALUES(?,?,?,?,'INTENT',?)",
                        (oid, plan.trade_id, role, plain(qty), at))
        self._intent(plan.trade_id, oid, "SUBMIT", payload, at)

    def _intent(self, tid: str, oid: str, kind: str, payload: dict, at: str):
        self.db.execute("""INSERT OR IGNORE INTO ce_intents(id,trade_id,order_id,kind,payload,mode,state,created_at)
          VALUES(?,?,?,?,?,?,'PENDING',?)""", (f"{oid}:{kind.lower()}", tid, oid, kind, _json(payload), MODE, at))

    def queue_entry(self, plan: ExecutionPlan, quote: QuoteSnapshot, now: datetime) -> str:
        """Persist an inert entry intent; repeated identical calls are no-ops."""
        at = _stamp(now)
        with self._transaction():
            self._register(plan, at)
            row = self._trade(plan.trade_id)
            orders = self._orders(plan.trade_id)
            if "ENTRY" in orders:
                # Never recreate a previously requested/canceled/filled parent.
                return orders["ENTRY"]["id"]
            active=self._active(plan.trade_id)
            if active and active["exit_reason"]:
                raise StateError("active policy entry blocked by session cutoff")
            if row["status"] != "ARMED" or row["bars_seen"] >= 2:
                raise StateError("entry no longer eligible")
            if utc(now, "now") >= plan.signal_bar_end + timedelta(seconds=2 * plan.timeframe_seconds):
                raise StateError("entry window elapsed or bars missing; fail closed")
            payload = entry_payload(plan, quote, now)
            self._add_order(plan, "ENTRY", plan.qty, payload, at)
            self._set(plan.trade_id, "ENTRY_PENDING", at)
            return plan.entry_client_id

    def _request_cancel(self, order: sqlite3.Row, at: str):
        if order["status"] in TERMINAL or order["status"] in {"CANCEL_PENDING", "TERMINAL_UNRECONCILED"}:
            return
        self.db.execute("UPDATE ce_orders SET status='CANCEL_PENDING',updated_at=? WHERE id=?", (at, order["id"]))
        # If a process stopped during dispatch, an unacknowledged SUBMIT may
        # have been sent. Void the pending preview, but still request a
        # cancellation/reconciliation keyed by deterministic client_order_id.
        self.db.execute("UPDATE ce_intents SET state='VOID' WHERE id=? AND state='PENDING'", (f"{order['id']}:submit",))
        self._intent(order["trade_id"], order["id"], "CANCEL", {"client_order_id": order["id"]}, at)

    def on_closed_bar(self, symbol: str, asset_class: str, timeframe_seconds: int, bar_end: datetime) -> list[str]:
        """Advance unique CLOSED bars only; gap/missed bars expire rather than extend TTL.

        Caller supplies a bar-end timestamp confirmed closed, not a forming bar.
        Existing positions remain monitored; only the unfilled entry is canceled.
        """
        from .alpaca_executor import asset_class_name, normalized_symbol
        kind = asset_class_name(asset_class)
        sym = normalized_symbol(symbol, kind)
        end = utc(bar_end, "closed bar end")
        at = _stamp(end)
        expired = []
        with self._transaction():
            rows = self.db.execute("SELECT * FROM ce_trades WHERE symbol=? AND asset_class=? AND timeframe_seconds=? AND status NOT IN ('CLOSED','CANCELED','RECONCILE_REQUIRED') AND bars_seen<2",
                                   (sym, kind, timeframe_seconds)).fetchall()
            for row in rows:
                last = utc(datetime.fromisoformat(row["last_bar_end"]), "last_bar_end")
                if end <= last:
                    continue  # duplicate or stale bar
                # A discontinuity also covers a process restart with missed
                # market data, or an overnight gap: conservatively expire.
                seen = 2 if end - last > timedelta(seconds=timeframe_seconds) else min(2, row["bars_seen"] + 1)
                self.db.execute("UPDATE ce_trades SET bars_seen=?,last_bar_end=?,updated_at=? WHERE id=?",
                                (seen, at, at, row["id"]))
                if seen < 2:
                    continue
                entry = self._orders(row["id"]).get("ENTRY")
                if entry is None:
                    self._set(row["id"], "CANCELED", at, "TTL expired before confirmation")
                    expired.append(row["id"])
                elif entry["status"] in ACTIVE:
                    self._request_cancel(entry, at)
                    expired.append(row["id"])
                    self._advance(row["id"], at)
        return expired

    @staticmethod
    def _remaining(orders: Mapping[str, sqlite3.Row]) -> D:
        entry = orders.get("ENTRY")
        bought = D(entry["filled"]) if entry is not None else ZERO
        exited = sum((D(o["filled"]) for k, o in orders.items() if k != "ENTRY"), ZERO)
        return bought - exited

    @staticmethod
    def _terminal(row: Optional[sqlite3.Row]) -> bool:
        return row is not None and row["status"] in TERMINAL and row["reconciled"] == 1

    def _advance(self, tid: str, at: str):
        """Only run inside a write transaction."""
        row = self._trade(tid)
        if row["status"] == "RECONCILE_REQUIRED":
            return
        plan = self._plan(row)
        orders = self._orders(tid)
        entry = orders.get("ENTRY")
        active = self._active(tid)
        if active is not None:
            self._advance_active(tid,at,plan,row,orders,active)
            return
        if entry is None:
            return
        remaining = self._remaining(orders)
        if remaining < 0:
            self._fault(tid, "cumulative exits exceed entry; reconcile exposure", at)
            return
        entry_done = self._terminal(entry)
        entry_fill = D(entry["filled"])
        # Native bracket child orders must never be emulated by a second
        # virtual OCO. Partial parent fills are openly flagged as unprotected
        # because Alpaca activates bracket children only after complete fill.
        if plan.is_native_bracket:
            if entry_done and entry_fill == 0:
                self._set(tid, "CANCELED", at)
            elif entry_done and entry_fill != plan.qty:
                self._fault(tid, "partial native parent ended; native children not guaranteed, reconcile paper position", at)
            elif entry_fill < plan.qty:
                if entry_fill > 0:
                    self._set(tid, "NATIVE_PARTIAL_UNPROTECTED", at, "native children activate on complete parent fill")
                else:
                    self._set(tid, "ENTRY_CANCEL_PENDING" if entry["status"] in {"CANCEL_PENDING","TERMINAL_UNRECONCILED"} else "ENTRY_PENDING", at)
            elif remaining == 0:
                # Opposing bracket leg may still be visible until Alpaca's
                # cancellation completes. Keep the lock until both terminate.
                if all(self._terminal(orders.get(role)) for role in ("NATIVE_TP", "NATIVE_STOP")):
                    self._set(tid, "CLOSED", at)
                else:
                    self._set(tid, "NATIVE_AWAITING_LEG_TERMINATION", at)
            elif all(role in orders for role in ("NATIVE_TP", "NATIVE_STOP")):
                if any(self._terminal(orders[role]) for role in ("NATIVE_TP", "NATIVE_STOP")):
                    self._fault(tid, "native child ended while position remains; inspect native bracket", at)
                else:
                    self._set(tid, "NATIVE_BRACKET_TRACKING", at)
            else:
                self._set(tid, "NATIVE_AWAITING_LEGS", at, "native child IDs/quantity not yet verified")
            return
        tp, stop = orders.get("TP"), orders.get("STOP")
        if remaining == 0 and entry_done:
            # Do not free symbol lock while a competing exit is still active.
            active_exit = [order for order in (tp, stop) if order is not None and not self._terminal(order)]
            if active_exit:
                for order in active_exit:
                    self._request_cancel(order, at)
                self._set(tid, "EXIT_CANCEL_PENDING", at)
            else:
                self._set(tid, "CLOSED" if entry_fill > 0 else "CANCELED", at)
            return
        if row["stop_requested"]:
            # Cancel any unfilled part of the entry and competing TP. A
            # cancellation acknowledgement must be reconciled before sending
            # the simulated stop for exactly the still-open quantity.
            waits = []
            if not entry_done:
                waits.append(entry)
            if tp is not None and not self._terminal(tp):
                waits.append(tp)
            for order in waits:
                self._request_cancel(order, at)
            if waits:
                self._set(tid, "STOP_WAIT_CANCEL", at)
                return
            if remaining <= 0:
                self._set(tid, "CANCELED" if entry_fill == 0 else "CLOSED", at)
                return
            if stop is not None:
                if self._terminal(stop):
                    self._fault(tid, "stop exit ended with residual quantity; reconcile before retry", at)
                else:
                    self._set(tid, "STOP_EXIT_PENDING", at)
                return
            try:
                payload = exit_payload(plan, "STOP", remaining, f"dot-ce-{tid[:36]}-stop")
            except PlanningError as exc:
                self._fault(tid, f"residual exit cannot be represented: {exc}", at)
                return
            self._add_order(plan, "STOP", remaining, payload, at)
            self._set(tid, "STOP_EXIT_PENDING", at)
            return
        if not entry_done:
            status = "ENTRY_PARTIAL_STOP_WATCH" if entry_fill > 0 else "ENTRY_PENDING"
            if entry["status"] in {"CANCEL_PENDING","TERMINAL_UNRECONCILED"}:
                status = "ENTRY_CANCEL_PENDING_STOP_WATCH" if entry_fill > 0 else "ENTRY_CANCEL_PENDING"
            self._set(tid, status, at)
            return
        # The fill or canceled-partial quantity is now authoritative. Create
        # exactly one TP; stop watcher was active from the first partial fill.
        if tp is not None:
            if self._terminal(tp):
                self._fault(tid, "take profit ended with residual position; retain stop watcher, reconcile", at)
            else:
                self._set(tid, "POSITION_OPEN", at)
            return
        try:
            payload = exit_payload(plan, "TP", remaining, f"dot-ce-{tid[:36]}-tp")
        except PlanningError as exc:
            self._fault(tid, f"filled amount cannot be represented as exit: {exc}", at)
            return
        self._add_order(plan, "TP", remaining, payload, at)
        self._set(tid, "POSITION_OPEN", at)

    def attach_native_leg(self, trade_id: str, role: str, client_order_id: str, qty: Any, now: datetime) -> None:
        """Record a broker-like native child identity, never queue its submission.

        Caller must have obtained a verified parent/child relation in paper;
        this prototype does not retrieve/reconcile real broker orders.
        """
        at, size = _stamp(now), dec(qty, "native child qty")
        if role not in {"NATIVE_TP", "NATIVE_STOP"} or not isinstance(client_order_id, str) or not client_order_id:
            raise StateError("invalid native child role/identity")
        with self._transaction():
            row = self._trade(trade_id)
            plan = self._plan(row)
            orders = self._orders(trade_id)
            parent = orders.get("ENTRY")
            if not (plan.is_native_bracket and parent and self._terminal(parent) and D(parent["filled"]) == plan.qty):
                raise StateError("cannot attach native child before full native parent fill")
            existing = orders.get(role)
            if existing:
                if existing["id"] != client_order_id or D(existing["qty"]) != size:
                    self._fault(trade_id, "conflicting native child identity/size", at)
                return
            if size != D(parent["filled"]):
                raise StateError("native child quantity mismatches parent")
            self.db.execute("INSERT INTO ce_orders(id,trade_id,role,qty,status,updated_at) VALUES(?,?,?,?,'OPEN',?)",
                            (client_order_id, trade_id, role, plain(size), at))
            self._advance(trade_id, at)

    def on_order_update(self, client_order_id: str, cumulative_filled: Any, status: Any, now: datetime,
                        *, event_id: Optional[str] = None, reconciled: bool = False,
                        filled_avg_price: Any = None) -> dict:
        """Apply a cumulative fill snapshot atomically; duplicate/stale events never add quantity.

        For canceled/rejected/expired, reconciled=True means an authoritative
        terminal snapshot (final cumulative quantity), not just a stream event
        or successful cancel HTTP response. Unknown/contradictory observations
        lock the trade for reconciliation; never infer missing fills.
        """
        at = _stamp(now)
        qty = dec(cumulative_filled, "cumulative filled", positive=False)
        name = enum_value(status).upper()
        aliases = {"NEW": "OPEN", "ACCEPTED": "OPEN", "PENDING_NEW": "OPEN", "ACCEPTED_FOR_BIDDING": "OPEN",
                   "PARTIALLY_FILLED": "PARTIAL", "PARTIAL_FILL": "PARTIAL", "FILL": "FILLED",
                   "CANCELLED": "CANCELED", "PENDING_CANCEL": "CANCEL_PENDING"}
        name = aliases.get(name,name)
        avg=dec(filled_avg_price,"filled weighted average") if filled_avg_price is not None else None
        event_payload={"filled":plain(qty),"status":name,"reconciled":reconciled is True}
        with self._transaction():
            order = self._order(client_order_id)
            tid = order["trade_id"]
            if avg is not None and self._active(tid) is not None:
                event_payload["filled_avg_price"]=plain(avg)
            payload=_json(event_payload)
            if event_id is not None:
                if not isinstance(event_id, str) or not event_id:
                    raise StateError("invalid event identity")
                old_event = self.db.execute("SELECT * FROM ce_events WHERE id=?", (event_id,)).fetchone()
                if old_event:
                    if old_event["order_id"] != client_order_id or old_event["payload"] != payload:
                        self._fault(tid, "same event identity has conflicting contents", at)
                    return self._snapshot(tid)
                self.db.execute("INSERT INTO ce_events VALUES(?,?,?,?)", (event_id, client_order_id, payload, at))
            old_qty, total = D(order["filled"]), D(order["qty"])
            if qty < old_qty:
                return self._snapshot(tid)  # stale or out-of-order
            if qty > total or (name == "FILLED" and qty != total) or (name == "REJECTED" and qty != 0):
                self._fault(tid, "inconsistent cumulative fill/order quantity", at)
                return self._snapshot(tid)
            if name not in {"OPEN","PARTIAL","CANCEL_PENDING"} | TERMINAL:
                self._fault(tid, f"unhandled order status {name}", at)
                return self._snapshot(tid)
            active=self._active(tid)
            if self._terminal(order):
                if qty > old_qty or (name in TERMINAL and name != order["status"]):
                    self._fault(tid, "terminal reconciliation contradicted; no new exit until reconciled", at)
                elif active and order["role"]=="ENTRY" and avg is not None and qty>0:
                    if active["fill_avg"] is not None and D(active["fill_avg"]) != avg:
                        self._fault(tid,"terminal weighted average contradicted",at)
                    else:
                        self.db.execute("UPDATE ce_active_positions SET fill_avg=?,fill_avg_qty=? WHERE trade_id=?",
                                        (plain(avg),plain(qty),tid))
                        self._advance(tid,at)
                return self._snapshot(tid)
            if active and order["role"]=="ENTRY":
                if avg is not None and qty>0:
                    self.db.execute("UPDATE ce_active_positions SET fill_avg=?,fill_avg_qty=? WHERE trade_id=?",
                                    (plain(avg),plain(qty),tid))
                elif qty!=old_qty:
                    self.db.execute("UPDATE ce_active_positions SET fill_avg=NULL,fill_avg_qty=NULL WHERE trade_id=?",(tid,))
            terminal_status = order["terminal_status"]
            if order["status"] == "TERMINAL_UNRECONCILED" and name not in TERMINAL:
                # A late partial update may increase cumulative quantity before
                # a final snapshot. Retain the observed cancel acknowledgement.
                final_state, confirmed = "TERMINAL_UNRECONCILED", False
            elif name == "FILLED":
                final_state, confirmed, terminal_status = name, True, name
            elif name in TERMINAL:
                final_state, confirmed, terminal_status = (name if reconciled is True else "TERMINAL_UNRECONCILED"), reconciled is True, name
            elif order["status"] == "CANCEL_PENDING":
                final_state, confirmed = "CANCEL_PENDING", False  # new/partial cannot revive cancel request
            else:
                final_state, confirmed = ("PARTIAL" if qty > 0 else name), False
            self.db.execute("""UPDATE ce_orders SET filled=?,status=?,reconciled=?,
                             terminal_status=?,updated_at=? WHERE id=?""",
                            (plain(qty), final_state, int(confirmed), terminal_status, at, client_order_id))
            self.db.execute("UPDATE ce_intents SET state='ACKED' WHERE id=? AND state='PENDING'",
                            (f"{client_order_id}:submit",))
            if name in TERMINAL:
                self.db.execute("UPDATE ce_intents SET state='ACKED' WHERE id=? AND state='PENDING'",
                                (f"{client_order_id}:cancel",))
            self._advance(tid, at)
            return self._snapshot(tid)

    def on_trade_update(self, update: Any, now: datetime, *, reconciled: bool = False) -> dict:
        """Adapter for an injected/mocked alpaca-py TradeUpdate or REST order model.

        A stream's event may use incremental qty: we deliberately read only
        order.filled_qty (cumulative). Caller must explicitly mark a reconciled
        REST terminal snapshot; never set it automatically for stream events.
        """
        order = _get(update, "order", update)
        oid, qty = _get(order, "client_order_id"), _get(order, "filled_qty")
        status = _get(order, "status", _get(update, "event"))
        if not oid or qty is None or status is None:
            raise StateError("trade update lacks client_order_id, cumulative filled_qty or status")
        event_id = _get(update, "execution_id")
        return self.on_order_update(oid, qty, status, now, event_id=str(event_id) if event_id else None,
                                    reconciled=reconciled,filled_avg_price=_get(order,"filled_avg_price"))

    def observe_stop(self, trade_id: str, *, bid: Any, ask: Any, quote_at: datetime, now: datetime) -> dict:
        """Watch every filled virtual position, including partial parent fills.

        No fresh bid/ask => no invented exit. A stop is latched for the life of
        the trade; duplicate quotes after restart cannot requeue another sell.
        """
        at, qt = _stamp(now), utc(quote_at, "quote_at")
        b, a = dec(bid,"bid"), dec(ask,"ask")
        if b > a or not timedelta(0) <= utc(now,"now") - qt <= timedelta(seconds=30):
            raise StateError("stale or crossed stop quote")
        with self._transaction():
            row, orders = self._trade(trade_id), self._orders(trade_id)
            plan = self._plan(row)
            if plan.is_native_bracket or row["status"] in FINISHED_TRADES | {"RECONCILE_REQUIRED"}:
                return self._snapshot(trade_id)
            if qt < plan.signal_bar_end:
                raise StateError("quote predates pattern")
            prior = row["last_stop_quote_at"]
            if prior and qt <= utc(datetime.fromisoformat(prior), "prior quote"):
                return self._snapshot(trade_id)
            if self._remaining(orders) <= ZERO:
                return self._snapshot(trade_id)
            ap=self._position(self._active(trade_id))
            if ap is not None and ap.last_bar_end is not None and qt<=ap.last_bar_end:
                return self._snapshot(trade_id)  # new stop cannot act on price before its revision
            level=ap.stop if ap is not None else plan.stop
            crossing = b <= level if plan.direction == "LONG" else a >= level
            self.db.execute("UPDATE ce_trades SET last_stop_quote_at=?, stop_requested=?, updated_at=? WHERE id=?",
                            (_stamp(qt), int(bool(row["stop_requested"]) or crossing), at, trade_id))
            self._advance(trade_id, at)
            return self._snapshot(trade_id)

    def _snapshot(self, trade_id: str) -> dict:
        row = dict(self._trade(trade_id))
        orders = self._orders(trade_id)
        row["plan"] = json.loads(row["plan"])
        row["remaining_qty"] = plain(self._remaining(orders))
        active=self._active(trade_id)
        if active:
            row["active_position"]=dict(active)
            if active["state"]:
                row["active_position"]["state"]=json.loads(active["state"])
        else:
            row["active_position"]=None
        row["orders"] = {key: dict(r) for key, r in orders.items()}
        return row

    def snapshot(self, trade_id: str) -> dict:
        # Consistent across multiple SELECTs while writers may exist.
        self.db.execute("BEGIN")
        try:
            return self._snapshot(trade_id)
        finally:
            self.db.commit()

    def pending_intents(self, trade_id: Optional[str] = None) -> list[dict]:
        """Return inert previews. There is intentionally no dispatch/drain method."""
        q = "SELECT * FROM ce_intents WHERE state='PENDING'"
        params = ()
        if trade_id is not None:
            q += " AND trade_id=?"; params = (trade_id,)
        q += " ORDER BY created_at,id"
        out = []
        for row in self.db.execute(q, params):
            r = dict(row)
            r["payload"] = json.loads(r["payload"])
            out.append(r)
        return out
