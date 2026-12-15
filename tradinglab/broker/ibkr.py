"""Interactive Brokers PAPER account: the Tel Aviv robot's trades sent as real paper orders (owner 14.12).

PAPER ONLY, enforced three ways: (1) it connects only to the paper gateway port 4002, (2) it refuses any account
whose id does not start with "DU" (IBKR paper accounts), (3) it is off unless IBKR_ENABLED=1 is set by the workflow.
It never reads or logs a password: the IB Gateway container logs in with the GitHub secrets; this code only talks to
the gateway on 127.0.0.1.

Method: reconcile. The robot's live Tel Aviv rows say which stocks it holds right now (buys only: a private account
can rarely short in Tel Aviv). This code compares that with the paper account's positions and sends market orders for
the difference: buy at entry, sell at the robot's exit (New York price, stop, day stop) and sell everything from 17:15
Israel time (into the closing auction). Every order, fill and position is written to lab/ibkr.json.
Library: ib_async (the maintained fork of ib_insync), installed by the workflow only when switched on.
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Callable, Dict, Optional

from ..core.io import read_json, write_json

HOST, PAPER_PORT = "127.0.0.1", 4002
CLIENT_ID = 17
FLAT_FROM = (17, 15)          # Israel time: from here everything is sold into the closing auction


def mask(account) -> str:
    """Paper account id for files that may be published: type prefix and last 2 characters only."""
    a = str(account or "")
    return (a[:2] + "…" + a[-2:]) if len(a) > 4 else "…"


class NotPaper(Exception):
    pass


def enabled() -> bool:
    return os.environ.get("IBKR_ENABLED") == "1"


def desired(live: Dict[str, dict], il_now: datetime) -> Dict[str, int]:
    """Shares the robot holds right now, per Tel Aviv symbol (as IBKR names it: the Yahoo ticker without .TA)."""
    if (il_now.hour, il_now.minute) >= FLAT_FROM:
        return {}
    out = {}
    for t in live.values():
        if t.get("side") != "קנייה" or t.get("exit_reason") or not t.get("open"):
            continue
        size = t.get("size_after_ils", t.get("size_ils")) or 0
        sh = math.floor(size / t["open"])
        if sh > 0:
            out[t["ta"].replace(".TA", "")] = sh
    return out


class Client:
    """Thin wrapper over ib_async, so tests can pass a fake."""

    def __init__(self, ib=None, port: int = PAPER_PORT):
        if port != PAPER_PORT:
            raise NotPaper(f"port {port} is not the paper gateway")
        if ib is None:
            from ib_async import IB          # installed by the workflow only when IBKR is switched on
            ib = IB()
            ib.connect(HOST, port, clientId=CLIENT_ID, timeout=20)
        self.ib = ib
        accts = list(ib.managedAccounts())
        if not accts or not all(a.startswith("DU") for a in accts):
            ib.disconnect()
            raise NotPaper("not a paper account: refusing to trade")
        self.account = accts[0]

    def positions(self) -> Dict[str, int]:
        return {p.contract.symbol: int(p.position) for p in self.ib.positions(self.account)
                if getattr(p.contract, "exchange", "") in ("TASE", "") and getattr(p.contract, "currency", "ILS") == "ILS"}

    def order(self, symbol: str, qty: int) -> dict:
        from ib_async import MarketOrder, Stock
        c = Stock(symbol, "TASE", "ILS")
        self.ib.qualifyContracts(c)
        tr = self.ib.placeOrder(c, MarketOrder("BUY" if qty > 0 else "SELL", abs(qty), account=self.account))
        self.ib.sleep(2)
        st = tr.orderStatus
        return dict(status=st.status, filled=st.filled, avg_price=st.avgFillPrice)

    def close(self):
        self.ib.disconnect()


def sync(home: str, live: Dict[str, dict], il_now: datetime, client: Optional[Client] = None,
         kill: Callable[[], bool] = lambda: False) -> dict:
    """Bring the paper account to the robot's positions. Returns what was done (also kept in lab/ibkr.json)."""
    path = os.path.join(home, "ibkr.json")
    doc = read_json(path) or {"orders": []}
    want = {} if kill() else desired(live, il_now)
    own = client is None
    try:
        client = client or Client()
    except Exception as e:
        doc["last_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        doc["checked"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        write_json(path, doc)
        return dict(error=doc["last_error"])
    done = []
    try:
        have = client.positions()
        for sym in sorted(set(want) | set(have)):
            diff = want.get(sym, 0) - have.get(sym, 0)
            if diff == 0:
                continue
            if have.get(sym, 0) < 0:                       # never a short; a stray short is just closed
                diff = -have[sym] + want.get(sym, 0)
            try:
                r = client.order(sym, diff)
            except Exception as e:
                r = dict(status="error", error=f"{type(e).__name__}: {str(e)[:150]}")
            done.append(dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), symbol=sym, qty=diff, **r))
        doc["positions"] = client.positions()
        doc["account"] = mask(client.account)       # lab/ is pushed to the PUBLIC repo: never the full id
        doc.pop("last_error", None)
    finally:
        if own:
            client.close()
    doc["orders"] = (doc.get("orders") or []) + done
    doc["orders"] = doc["orders"][-500:]
    doc["checked"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(path, doc)
    return dict(orders=len(done), positions=doc.get("positions"))
