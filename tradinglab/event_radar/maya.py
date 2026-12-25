"""Watch-only normalization for announcements from an authorized TASE MAYA feed.

TASE lists MAYA as a Data Hub product, with different internal-use and
distribution terms. Map the subscribed product's documented schema into the
local input contract below. This module deliberately has no endpoint, network
client, access key, automatic polling or trades.

Official product info:
https://www.tase.co.il/en/content/products_lobby/data_services
https://www.tase.co.il/en/content/products_lobby/datastore_pricelist
"""
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from urllib.parse import urlsplit

MATERIAL_CATEGORIES = frozenset({"contract", "order", "regulatory_approval", "guidance"})
OFFICIAL_HOSTS = frozenset({"maya.tase.co.il", "mayafiles.tase.co.il", "www.tase.co.il", "tase.co.il"})
_REPORT_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_SYMBOL = re.compile(r"[\w][\w.\-]{0,31}")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})", re.ASCII)


@dataclass(frozen=True)
class MayaEvent:
    event_id: str
    symbol: str
    category: str
    title: str
    event_time: datetime
    detection_time: datetime
    source_url: str
    company_name: str | None = None
    security_id: str | None = None
    source: str = field(default="MAYA", init=False)
    market: str = field(default="TASE", init=False)
    disposition: str = field(default="WATCH_ONLY", init=False)


def _utc(value: object) -> datetime | None:
    if isinstance(value, str):
        if not _TIMESTAMP.fullmatch(value):
            return None
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime) or value.tzinfo is None:
        return None
    try:
        return value.astimezone(timezone.utc) if value.utcoffset() is not None else None
    except (ValueError, OverflowError):
        return None


def _official_link(value: object) -> str | None:
    if not isinstance(value, str) or not value or any(c.isspace() or ord(c) < 32 for c in value):
        return None
    try:
        url = urlsplit(value)
        if (url.scheme == "https" and url.hostname in OFFICIAL_HOSTS and
                url.username is None and url.password is None and url.port in (None, 443) and
                url.path not in ("", "/") and "\\" not in value):
            return value
    except ValueError:
        pass
    return None


def normalize_maya(
    row: Mapping[str, object],
    *,
    detection_time: datetime,
    category_map: Mapping[str, str] | None = None,
) -> MayaEvent | None:
    """Normalize mapped provider rows, or exclude invalid/non-material rows.

    Local contract (not the provider's wire schema): report_id, symbol (mapped
    TASE instrument identifier), title, published_at (ISO timestamp with an
    explicit offset or an aware datetime), category (one canonical category or
    documented provider code in category_map), source_url (official report).
    detection_time records when the system saw the report, not its publication.
    """
    detected = _utc(detection_time)
    if not isinstance(detection_time, datetime) or detected is None:
        raise ValueError("detection_time must be a timezone-aware datetime")
    if not isinstance(row, Mapping):
        return None
    published = _utc(row.get("published_at"))
    if published is None or published > detected:
        return None
    report_id, symbol, title = (row.get(k) for k in ("report_id", "symbol", "title"))
    if isinstance(report_id, int) and type(report_id) is int:
        report_id = str(report_id)
    if not isinstance(report_id, str) or not _REPORT_ID.fullmatch(report_id):
        return None
    if not isinstance(symbol, str) or not _SYMBOL.fullmatch(symbol):
        return None
    if not isinstance(title, str) or not title.strip() or len(title) > 1000:
        return None
    category = row.get("category")
    if not isinstance(category, str):
        return None
    if category_map is not None:
        category = category_map.get(category, category)
    if not isinstance(category, str) or category not in MATERIAL_CATEGORIES:
        return None
    link = _official_link(row.get("source_url"))
    if link is None:
        return None
    name = row.get("company_name")
    if not isinstance(name, str) or not name.strip():
        name = None
    sid = row.get("security_id")
    sid = str(sid) if (type(sid) is int or isinstance(sid, str)) else None
    if sid is not None and not re.fullmatch(r"[0-9]{1,20}", sid):
        sid = None
    return MayaEvent(f"MAYA:{report_id}", symbol, category, title.strip(), published, detected,
                     link, name.strip() if name else None, sid.lstrip("0") or "0" if sid else None)


def fetch_maya_events(
    fetch_rows: Callable[[], Iterable[Mapping[str, object]]],
    *,
    detection_time: datetime,
    category_map: Mapping[str, str] | None = None,
) -> tuple[MayaEvent, ...]:
    """Use only an explicitly supplied authorized feed; propagate feed errors.

    Dedup within this batch by report and instrument. Persistent checkpointing
    belongs to the caller; no state is saved here.
    """
    if not isinstance(detection_time, datetime) or _utc(detection_time) is None:
        raise ValueError("detection_time must be a timezone-aware datetime")
    found: dict[tuple[str, str, str], MayaEvent] = {}
    for row in fetch_rows():
        event = normalize_maya(row, detection_time=detection_time, category_map=category_map)
        if event is not None:
            # Multiple unmapped companies may share a report ID; never collapse
            # all of them into the same synthetic symbol.
            identity = event.security_id or event.company_name or "" if event.symbol == "UNMAPPED.TA" else ""
            found.setdefault((event.event_id, event.symbol, identity), event)
    return tuple(sorted(found.values(), key=lambda ev: (ev.event_time, ev.event_id, ev.symbol)))
