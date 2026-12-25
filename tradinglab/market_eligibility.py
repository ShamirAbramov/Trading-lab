"""Explicit point-in-time large/liquid equity filter. No universe inference or downloads."""
from __future__ import annotations

import csv
import hashlib
import math
from datetime import date, datetime
from pathlib import Path

_REQUIRED = {"symbol", "session", "available_at", "security_type", "market_cap_usd", "median_dollar_volume_20d_usd"}


def load_snapshot(path: Path, timestamp):
    """Read one reviewed snapshot per symbol/session; any incomplete field is unknown."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = _REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError("eligibility snapshot missing fields: " + ", ".join(sorted(missing)))
        for line, row in enumerate(reader, 2):
            try:
                key = row["symbol"].strip().upper(), date.fromisoformat(row["session"])
                if not key[0] or key in rows:
                    raise ValueError("empty symbol or duplicate symbol/session")
                known = timestamp(row["available_at"])
                cap = float(row["market_cap_usd"]) if row["market_cap_usd"].strip() else None
                adv = float(row["median_dollar_volume_20d_usd"]) if row["median_dollar_volume_20d_usd"].strip() else None
                if any(x is not None and (not math.isfinite(x) or x <= 0) for x in (cap, adv)):
                    raise ValueError("capitalization and dollar-volume must be finite and positive")
                rows[key] = (known, row["security_type"].strip().lower(), cap, adv)
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"bad eligibility line {line}: {exc}") from exc
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()
    return rows, digest


def decision(row, open_at: datetime, min_cap: float, min_adv: float):
    """Classify from information available strictly before that session's open."""
    if not row:
        return {"state": "no_snapshot"}
    known, kind, cap, adv = row
    if known >= open_at:
        return {"state": "not_known_before_open"}
    data = dict(available_at=known, security_type=kind, market_cap_usd=cap, median_dollar_volume_20d_usd=adv)
    if not kind or cap is None or adv is None:
        return dict(state="missing_reference", **data)
    if kind != "common_stock":
        return dict(state="not_common_stock", **data)
    if cap < min_cap:
        return dict(state="below_size_floor", **data)
    if adv < min_adv:
        return dict(state="below_liquidity_floor", **data)
    return dict(state="eligible", **data)
