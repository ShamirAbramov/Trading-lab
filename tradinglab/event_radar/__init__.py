"""Observation-only event radar, without scheduler or broker dependency."""
from dataclasses import asdict

from .maya import MayaEvent
from .tase_opening import IL, OpeningWatch


def watch_payload(event: MayaEvent | OpeningWatch) -> dict:
    """Build the bounded wire format. No entry/order fields or invented times."""
    if type(event) not in (MayaEvent, OpeningWatch):
        raise TypeError("only normalized watch observations can be exported")
    payload = asdict(event)
    if "disposition" in payload:
        payload["status"] = payload.pop("disposition")
    if payload["status"] != "WATCH_ONLY":
        raise ValueError("initial event must be WATCH_ONLY")
    for field in ("event_time", "detection_time", "snapshot_time"):
        if field in payload:
            t = payload[field]
            if t.tzinfo is None or t.utcoffset() is None:
                raise ValueError("timezone-aware source and detection timestamps required")
            payload[field] = t.isoformat()
    for field in ("event_time", "detection_time"):
        t = getattr(event, field)
        payload[field + "_ist"] = t.astimezone(IL).isoformat()
    payload["is_simulated_fill"] = False
    return payload
