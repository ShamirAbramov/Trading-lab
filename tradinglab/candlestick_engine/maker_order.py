"""Crypto passive-limit research intent only; not a broker execution router [DOT]."""
from dataclasses import dataclass,replace
from datetime import datetime,timedelta
from decimal import Decimal as D
from typing import Optional
import hashlib
from .alpaca_executor import AssetRules,QuoteSnapshot,dec,plain,utc,normalized_symbol,PlanningError

@dataclass(frozen=True)
class MakerIntent:
    parent_id:str
    client_order_id:str
    generation:int
    symbol:str
    side:str
    quantity:D
    price:D
    created_at:datetime
    expires_at:datetime
    qty_increment:D
    min_qty:D
    price_increment:D
    status:str="PREVIEW"
    filled_qty:D=D(0)
    reconciled_terminal:bool=False
    # Marketable upon actual submission due to race, not guaranteed maker.
    maker_confirmed:bool=False

    @property
    def payload(self):
        return {"symbol":self.symbol,"side":self.side,"qty":plain(self.quantity),"type":"limit",
                "limit_price":plain(self.price),"time_in_force":"gtc","order_class":"simple",
                "client_order_id":self.client_order_id,"extended_hours":False}


class MakerPolicy:
    """Fresh bid/ask, non-crossing quote and tick alignment, deterministic IDs.

    No supported post-only guarantee is assumed; TTL is local and cannot be
    represented as server-side 30s expiry. Cancel/replace after terminal
    cumulative fill evidence is mandatory. No network/delivery/fee assignment.
    """
    @classmethod
    def preview(cls,parent_id:str,rules:AssetRules,side:str,qty,quote:QuoteSnapshot,now:datetime,
                *,confirmed_entry:bool=False,verified_reducing_qty=None,generation=0)->MakerIntent:
        if not isinstance(parent_id,str) or not parent_id or type(generation) is not int or generation<0:
            raise PlanningError("invalid maker identity")
        symbol=normalized_symbol(rules.symbol,"CRYPTO")
        if rules.asset_class not in {"CRYPTO","crypto"} or rules.active is not True or rules.tradable is not True:
            raise PlanningError("verified crypto listing required")
        if side not in {"buy","sell"}:
            raise PlanningError("invalid side")
        if side=="buy" and confirmed_entry is not True:
            raise PlanningError("confirmed entry required")
        q=dec(qty,"qty")
        if side=="sell" and (verified_reducing_qty is None or q>dec(verified_reducing_qty,"verified remaining spot balance")):
            raise PlanningError("sell must reduce verified held crypto")
        step=dec(rules.min_trade_increment,"crypto quantity increment")
        minimum=dec(rules.min_order_size,"crypto minimum quantity")
        tick=dec(rules.price_increment,"crypto price tick")
        if q<minimum or q%step:raise PlanningError("unrepresentable qty")
        timestamp=utc(now,"now")
        age=timestamp-utc(quote.timestamp,"quote")
        if not timedelta(0)<=age<=timedelta(seconds=30):
            raise PlanningError("stale/future quote")
        bid=dec(quote.bid,"bid");ask=dec(quote.ask,"ask")
        if bid>=ask:raise PlanningError("locked/crossed quote")
        price=bid if side=="buy" else ask
        if price%tick:raise PlanningError("off-grid quote, do not round crossing limit")
        if rules.min_notional is not None and q*price<dec(rules.min_notional,"min notional"):
            raise PlanningError("notional below minimum")
        key=hashlib.sha256(f"{parent_id}|{symbol}|{side}|{generation}".encode()).hexdigest()[:32]
        return MakerIntent(parent_id,f"dot-maker-{key}",generation,symbol,side,q,price,timestamp,
                           timestamp+timedelta(seconds=30),step,minimum,tick)

    @staticmethod
    def cancel_due(intent:MakerIntent,now:datetime)->MakerIntent:
        if intent.status=="PREVIEW" and utc(now,"now")>=intent.expires_at:
            return replace(intent,status="CANCEL_REQUESTED")
        return intent

    @staticmethod
    def reconcile(intent:MakerIntent,*,status:str,cumulative_filled,authoritative_terminal:bool=False)->MakerIntent:
        q=dec(cumulative_filled,"cumulative fills",positive=False)
        if q<intent.filled_qty or q>intent.quantity or q%intent.qty_increment:
            raise PlanningError("contradictory maker fill quantity")
        if intent.reconciled_terminal:
            if q!=intent.filled_qty or status!=intent.status:raise PlanningError("terminal maker state contradicted")
            return intent
        if status=="REJECTED" and q!=0:
            raise PlanningError("rejection with reported fills requires reconciliation")
        if status=="FILLED":
            if q!=intent.quantity:raise PlanningError("terminal fill quantity inconsistent")
            return replace(intent,status="FILLED",filled_qty=q,reconciled_terminal=True)
        if status not in {"OPEN","PARTIAL","CANCELED","EXPIRED","REJECTED"}:
            raise PlanningError("unknown maker status")
        terminal=status in {"CANCELED","EXPIRED","REJECTED"}
        if terminal and not authoritative_terminal:
            return replace(intent,status="CANCEL_UNRECONCILED",filled_qty=q)
        if terminal:
            return replace(intent,status=status,filled_qty=q,reconciled_terminal=True)
        if intent.status in {"CANCEL_REQUESTED","CANCEL_UNRECONCILED"}:
            return replace(intent,filled_qty=q) # nonterminal stream update cannot revoke cancellation
        return replace(intent,filled_qty=q)

    @classmethod
    def replacement(cls,old:MakerIntent,rules:AssetRules,quote:QuoteSnapshot,now:datetime,
                    *,confirmed_entry=False,verified_reducing_qty=None)->Optional[MakerIntent]:
        if not old.reconciled_terminal or old.status not in {"CANCELED","EXPIRED"}:
            raise PlanningError("final authoritative cancellation/expiry required; rejected orders not retried")
        remaining=old.quantity-old.filled_qty
        if remaining<old.min_qty:return None
        if normalized_symbol(rules.symbol,"CRYPTO")!=old.symbol:
            raise PlanningError("replacement cannot change asset")
        return cls.preview(old.parent_id,rules,old.side,remaining,quote,now,
                           confirmed_entry=confirmed_entry,verified_reducing_qty=verified_reducing_qty,
                           generation=old.generation+1)
