"""Bank of Israel representative USD/ILS rate (free, no key) via the BOI SDMX service.

The endpoint format is documented by BOI; it could not be verified live from the build
environment (network blocked) — parsing is tolerant and falls back to a fixed rate.
"""
from __future__ import annotations

import csv
import io
from datetime import date
from typing import Optional

from ..core.fx import FxSeries
from .http import HttpClient, HttpError
from .providers import ProviderError

BOI_URL = ("https://edge.boi.gov.il/FusionEdgeServer/sdmx/v2/data/dataflow/BOI.STATISTICS/EXR/1.0/"
           "RER_USD_ILS?startperiod={start}&endperiod={end}&format=csv")


def parse_boi_csv(text: str) -> dict:
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    if not rows:
        raise ProviderError("boi: empty response")
    keys = {k.upper().strip(): k for k in rows[0]}
    tk = keys.get("TIME_PERIOD") or keys.get("DATE")
    vk = keys.get("OBS_VALUE") or keys.get("VALUE") or keys.get("RATE")
    if not tk or not vk:
        raise ProviderError(f"boi: unexpected columns {list(rows[0])}")
    out = {}
    for r in rows:
        try:
            out[date.fromisoformat(r[tk].strip()[:10])] = float(r[vk])
        except (ValueError, TypeError):
            continue
    if not out:
        raise ProviderError("boi: no parsable rates")
    return out


def fetch_usd_ils(start: date, end: date, http: Optional[HttpClient] = None,
                  fallback: Optional[float] = None) -> FxSeries:
    http = http or HttpClient()
    try:
        text = http.get(BOI_URL.format(start=start.isoformat(), end=end.isoformat()), ttl=6 * 3600).decode("utf-8")
        return FxSeries(parse_boi_csv(text), fixed=fallback, source="bank-of-israel")
    except (HttpError, ProviderError) as e:
        if fallback is None:
            raise ProviderError(f"boi: {e}")
        return FxSeries(fixed=fallback, source=f"fixed (BOI unavailable: {str(e)[:80]})")
