"""Point-in-time fundamentals & insider buying from FREE SEC data (no API key, no paid service).

Sources
  * XBRL company facts  https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
    Every reported number carries the date it was FILED. A value is used only for dates strictly
    after its filing date, so a backtest never sees a number before the market could.
  * Form 4 insider purchases (transaction code 'P' = open-market purchase):
      - research: SEC quarterly "Insider Transactions Data Sets" (one zip per quarter, bulk);
      - live: the company's recent filings list (submissions JSON) + the Form 4 XML documents.

Features at a date D (all None when unknown):
  rev_growth   revenue of the latest reported period vs the same period a year earlier
  eps_growth   diluted EPS, same comparison (None when the year-ago EPS was <= 0)
  profitable   net income of the latest reported period > 0
  share_growth shares outstanding vs ~1 year earlier (moves of 40%+ are treated as splits -> None)
  insider_buys / insider_buy_usd   open-market purchases FILED in the 90 days before D

Everything here is optional and failure-tolerant: network/parse problems give None, never an exception
to the caller of `FundamentalsService.features_for`.
"""
from __future__ import annotations

import csv
import io
import os
import time
import xml.etree.ElementTree as ET
import zipfile
from bisect import bisect_left
from datetime import date, datetime, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

REVENUE = ["RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
           "Revenues", "SalesRevenueNet", "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense"]
NET_INCOME = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
EPS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"]
QUARTER, ANNUAL = (80, 100), (350, 380)
MAX_AGE_DAYS = 200          # latest period must end within this many days of D
SPLIT_LIMIT = 0.4           # |share change| >= 40% in a year -> almost surely a split, not dilution
INSIDER_WINDOW = 90

# Fact: (start or None, end, value, filed, accession)
Fact = Tuple[Optional[date], date, float, date, str]


def _d(s) -> Optional[date]:
    if not s:
        return None
    s = str(s).strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%Y%m%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(s[:11] if fmt == "%d-%b-%Y" else s[:10], fmt).date()
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------- company facts
def compact_companyfacts(js: dict) -> Dict[str, Dict[str, List[list]]]:
    """Keep only what the features need: {group: {concept: [[start, end, val, filed, accn], ...]}} (ISO dates)."""
    facts = (js or {}).get("facts", {})
    want = {"revenue": ("us-gaap", REVENUE, "USD"), "net_income": ("us-gaap", NET_INCOME, "USD"),
            "eps": ("us-gaap", EPS, "USD/shares"), "shares": ("dei", ["EntityCommonStockSharesOutstanding"], "shares")}
    out: Dict[str, Dict[str, List[list]]] = {}
    for group, (tax, concepts, unit) in want.items():
        g = {}
        for c in concepts:
            rows = ((facts.get(tax) or {}).get(c) or {}).get("units", {}).get(unit) or []
            keep = [[r.get("start"), r["end"], r["val"], r["filed"], r.get("accn", "")]
                    for r in rows if r.get("end") and r.get("filed") and r.get("val") is not None]
            if keep:
                g[c] = keep
        out[group] = g
    return out


def _facts(rows: Iterable[list]) -> List[Fact]:
    out = []
    for r in rows:
        try:
            end, filed = _d(r[1]), _d(r[3])
            if end and filed:
                out.append((_d(r[0]), end, float(r[2]), filed, r[4] if len(r) > 4 else ""))
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _dur_class(f: Fact) -> Optional[str]:
    if f[0] is None:
        return None
    n = (f[1] - f[0]).days
    if QUARTER[0] <= n <= QUARTER[1]:
        return "q"
    if ANNUAL[0] <= n <= ANNUAL[1]:
        return "a"
    return None


def latest_and_prior(facts: List[Fact], at: date, max_age: int = MAX_AGE_DAYS) -> Optional[Tuple[Fact, Optional[Fact]]]:
    """Latest quarterly/annual period known before `at` and the same-length period one year earlier.
    The year-ago value is taken from the SAME filing when present (restated/split-adjusted comparatives)."""
    known = [f for f in facts if f[3] < at and _dur_class(f)]
    if not known:
        return None
    # latest period end; ties -> quarter first, then earliest filing (first time the number was public)
    cur = min(known, key=lambda f: (-f[1].toordinal(), 0 if _dur_class(f) == "q" else 1, f[3]))
    if (at - cur[1]).days > max_age:
        return None
    cls = _dur_class(cur)
    cands = [f for f in known if _dur_class(f) == cls and 350 <= (cur[1] - f[1]).days <= 380]
    if not cands:
        return cur, None
    same = [f for f in cands if f[4] and f[4] == cur[4]]
    prior = same[0] if same else max(cands, key=lambda f: f[3])
    return cur, prior


def _best_concept(groups: Dict[str, List[list]], order: List[str], at: date, max_age: int = MAX_AGE_DAYS):
    """Per date, the concept with the most recent period wins (companies switch tags over the years)."""
    best = None
    for c in order:
        if c not in groups:
            continue
        lp = latest_and_prior(_facts(groups[c]), at, max_age)
        if lp and (best is None or lp[0][1] > best[0][1] or (lp[0][1] == best[0][1] and best[1] is None and lp[1])):
            best = lp
    return best


def _growth(cur: float, prev: Optional[float]) -> Optional[float]:
    if prev is None or prev <= 0:
        return None
    return cur / prev - 1


def shares_growth(rows: List[list], at: date, max_age: int = MAX_AGE_DAYS) -> Optional[float]:
    """Cover-page shares outstanding (summed over share classes of one filing), latest vs ~1y earlier."""
    by_filing: Dict[Tuple[str, date], list] = {}
    for f in _facts(rows):
        if f[3] < at:
            k = (f[4] or f[3].isoformat(), f[1])
            e = by_filing.setdefault(k, [f[1], 0.0, f[3]])
            e[1] += f[2]
    pts = sorted(by_filing.values(), key=lambda e: (e[0], e[2]))
    if not pts:
        return None
    end, val, _ = pts[-1]
    if (at - end).days > max_age or val <= 0:
        return None
    prior = [p for p in pts if 300 <= (end - p[0]).days <= 430]
    if not prior:
        return None
    pv = min(prior, key=lambda p: abs((end - p[0]).days - 365))[1]
    if pv <= 0:
        return None
    g = val / pv - 1
    return None if abs(g) >= SPLIT_LIMIT else g


def fundamentals_at(cf: Dict[str, Dict[str, List[list]]], at: date, max_age: int = MAX_AGE_DAYS) -> dict:
    """Point-in-time features from a compact company-facts doc, using only filings made before `at`."""
    out = dict(rev_growth=None, eps_growth=None, profitable=None, share_growth=None, period_end=None)
    if not cf:
        return out
    rv = _best_concept(cf.get("revenue") or {}, REVENUE, at, max_age)
    if rv:
        out["period_end"] = rv[0][1].isoformat()
        if rv[1]:
            out["rev_growth"] = _growth(rv[0][2], rv[1][2])
    ni = _best_concept(cf.get("net_income") or {}, NET_INCOME, at, max_age)
    if ni:
        out["profitable"] = ni[0][2] > 0
    ep = _best_concept(cf.get("eps") or {}, EPS, at, max_age)
    if ep and ep[1]:
        out["eps_growth"] = _growth(ep[0][2], ep[1][2])
    elif ni and ni[1]:
        out["eps_growth"] = _growth(ni[0][2], ni[1][2])
    sh = (cf.get("shares") or {}).get("EntityCommonStockSharesOutstanding")
    if sh:
        out["share_growth"] = shares_growth(sh, at, max_age)
    return out


# ---------------------------------------------------------------------- insider purchases
class InsiderIndex:
    """Open-market purchases per issuer CIK: sorted (filed_date, usd_value)."""

    def __init__(self):
        self.by_cik: Dict[int, List[Tuple[date, float]]] = {}
        self.covered_until: Optional[date] = None
        self.covered_from: Optional[date] = None

    def add(self, cik: int, filed: date, usd: float):
        self.by_cik.setdefault(int(cik), []).append((filed, float(usd or 0)))

    def finalize(self):
        for v in self.by_cik.values():
            v.sort()
        return self

    def covers(self, at: date) -> bool:
        if self.covered_until is None:
            return True
        return (self.covered_from is None or at - timedelta(days=INSIDER_WINDOW) >= self.covered_from) \
            and at <= self.covered_until + timedelta(days=1)

    def window(self, cik: Optional[int], at: date, days: int = INSIDER_WINDOW) -> Optional[Tuple[int, float]]:
        """(count, usd) of purchases filed in [at-days, at). None when `at` is outside the data coverage."""
        if cik is None or not self.covers(at):
            return None
        rows = self.by_cik.get(int(cik), [])
        lo = bisect_left(rows, (at - timedelta(days=days), -1.0))
        hi = bisect_left(rows, (at, -1.0))
        sel = rows[lo:hi]
        return len(sel), sum(r[1] for r in sel)


def _tsv(zf: zipfile.ZipFile, name: str):
    real = next((n for n in zf.namelist() if os.path.basename(n).upper() == name.upper()), None)
    if real is None:
        raise KeyError(name)
    with zf.open(real) as fh:
        yield from csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"), delimiter="\t",
                                  quoting=csv.QUOTE_NONE)


def parse_form345_zip(data: bytes, ciks: Optional[set] = None, index: Optional[InsiderIndex] = None) -> InsiderIndex:
    """SEC quarterly Insider Transactions Data Set -> open-market purchases ('P') from Form 4 / 4-A."""
    index = index or InsiderIndex()
    zf = zipfile.ZipFile(io.BytesIO(data))
    subs = {}
    for r in _tsv(zf, "SUBMISSION.tsv"):
        if (r.get("DOCUMENT_TYPE") or "").strip() not in ("4", "4/A"):
            continue
        try:
            cik = int(r["ISSUERCIK"])
        except (TypeError, ValueError, KeyError):
            continue
        if ciks is not None and cik not in ciks:
            continue
        fd = _d(r.get("FILING_DATE"))
        if fd:
            subs[r["ACCESSION_NUMBER"]] = (cik, fd)
    for r in _tsv(zf, "NONDERIV_TRANS.tsv"):
        if (r.get("TRANS_CODE") or "").strip() != "P" or (r.get("TRANS_ACQUIRED_DISP_CD") or "A").strip() != "A":
            continue
        s = subs.get(r.get("ACCESSION_NUMBER"))
        if not s:
            continue
        try:
            usd = float(r.get("TRANS_SHARES") or 0) * float(r.get("TRANS_PRICEPERSHARE") or 0)
        except ValueError:
            usd = 0.0
        index.add(s[0], s[1], usd)
    return index


def parse_form4_xml(xml_bytes: bytes) -> List[dict]:
    """Open-market purchases in one Form 4 XML document."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []
    out = []
    for t in root.iter("nonDerivativeTransaction"):
        code = (t.findtext("transactionCoding/transactionCode") or "").strip()
        ad = (t.findtext("transactionAmounts/transactionAcquiredDisposedCode/value") or "A").strip()
        if code != "P" or ad != "A":
            continue
        try:
            sh = float(t.findtext("transactionAmounts/transactionShares/value") or 0)
            px = float(t.findtext("transactionAmounts/transactionPricePerShare/value") or 0)
        except ValueError:
            sh = px = 0.0
        out.append(dict(date=_d(t.findtext("transactionDate/value")), shares=sh, price=px, usd=sh * px))
    return out


def form345_quarters(start: date, end: date) -> List[str]:
    out, y, q = [], start.year, (start.month - 1) // 3 + 1
    while (y, q) <= (end.year, (end.month - 1) // 3 + 1):
        out.append(f"{y}q{q}")
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


def compact_from_yahoo(js: dict, lag_days: int = 75) -> Dict[str, Dict[str, List[list]]]:
    """Yahoo fundamentals-timeseries (annual*) -> the compact company-facts shape. Yahoo has no filing date, so a
    value is assumed public `lag_days` after the fiscal year end (10-K deadline is 60-90 days)."""
    m = {"annualTotalRevenue": ("revenue", "Revenues"), "annualNetIncome": ("net_income", "NetIncomeLoss"),
         "annualDilutedEPS": ("eps", "EarningsPerShareDiluted"),
         "annualDilutedAverageShares": ("shares", "EntityCommonStockSharesOutstanding")}
    out: Dict[str, Dict[str, List[list]]] = {g: {} for g, _ in m.values()}
    for r in ((js or {}).get("timeseries") or {}).get("result") or []:
        t = ((r.get("meta") or {}).get("type") or [None])[0]
        if t not in m:
            continue
        g, c = m[t]
        for p in r.get(t) or []:
            try:
                end = _d(p["asOfDate"])
                val = float(p["reportedValue"]["raw"])
            except (TypeError, KeyError, ValueError):
                continue
            if end is None:
                continue
            start = None if g == "shares" else (end - timedelta(days=364)).isoformat()
            out[g].setdefault(c, []).append([start, end.isoformat(), val,
                                             (end + timedelta(days=lag_days)).isoformat(), f"Y{end}"])
    return out


YAHOO_TS = ("https://query1.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{s}?symbol={s}"
            "&type=annualTotalRevenue,annualNetIncome,annualDilutedEPS,annualDilutedAverageShares"
            "&period1=1420070400&period2=1900000000")


FORM345_URLS = ["https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip",
                "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/{q}_form345.zip"]


# ---------------------------------------------------------------------- tags (shown on opportunities)
def tags_for(f: Optional[dict]) -> List[str]:
    """Plain-Hebrew tags; empty when data is missing."""
    if not f:
        return []
    t = []
    if f.get("profitable") and (f.get("rev_growth") or 0) > 0.05:
        t.append("רווחית וצומחת")
    elif f.get("profitable") is False:
        t.append("מפסידה")
    if (f.get("insider_buys") or 0) > 0:
        t.append("קניות מנהלים")
    if (f.get("share_growth") or 0) >= 0.05:
        t.append("דילול מניות")
    return t


# ---------------------------------------------------------------------- live service (scanner)
class FundamentalsService:
    """Fetches & caches company facts and recent Form 4 purchases for the live scan. Never raises."""

    def __init__(self, edgar, cache_dir: Optional[str] = None, ttl: float = 86400, now: Optional[datetime] = None):
        self.edgar, self.cache_dir, self.ttl = edgar, cache_dir, ttl
        self.now = now
        self.errors: Dict[str, str] = {}

    def _cache(self, key: str):
        from ..core.io import read_json
        if not self.cache_dir:
            return None
        p = os.path.join(self.cache_dir, f"{key}.json")
        if os.path.exists(p) and time.time() - os.path.getmtime(p) < self.ttl:
            return read_json(p)
        return None

    def _store(self, key: str, obj):
        from ..core.io import write_json
        if self.cache_dir:
            try:
                write_json(os.path.join(self.cache_dir, f"{key}.json"), obj)
            except OSError:
                pass

    def companyfacts(self, cik: int) -> Optional[dict]:
        key = f"cf_{cik}"
        c = self._cache(key)
        if c is not None:
            return c
        js = self.edgar.http.get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                                      headers=self.edgar.hdr)
        cf = compact_companyfacts(js)
        self._store(key, cf)
        return cf

    def insider(self, symbol: str, cik: int, at: date) -> Tuple[int, float]:
        key = f"ins_{cik}_{at.isoformat()}"
        c = self._cache(key)
        if c is not None:
            return c[0], c[1]
        n, usd = 0, 0.0
        for f in self.edgar.filings(symbol, since=at - timedelta(days=INSIDER_WINDOW)):
            if f.form not in ("4", "4/A") or f.filed >= at:
                continue
            url = f.url
            if "/xsl" in url:          # primaryDocument may point at the rendered view; raw XML sits one level up
                url = url.rsplit("/", 2)[0] + "/" + url.rsplit("/", 1)[1]
            try:
                buys = parse_form4_xml(self.edgar.http.get(url, headers=self.edgar.hdr, ttl=30 * 86400))
            except Exception:
                continue
            n += len(buys)
            usd += sum(b["usd"] for b in buys)
        self._store(key, [n, usd])
        return n, usd

    def features_for(self, symbol: str, at: Optional[date] = None) -> Optional[dict]:
        at = at or (self.now or datetime.now()).date() + timedelta(days=1)   # include filings made today
        try:
            cik = self.edgar.cik(symbol)
            if cik is None:
                return None
            f = fundamentals_at(self.companyfacts(cik), at)
            try:
                f["insider_buys"], f["insider_buy_usd"] = self.insider(symbol, cik, at)
            except Exception as e:
                f["insider_buys"] = f["insider_buy_usd"] = None
                self.errors[symbol] = f"insider: {type(e).__name__}"
            return f
        except Exception as e:      # network, parse, missing data: never break the scan
            self.errors[symbol] = f"{type(e).__name__}: {str(e)[:120]}"
            return None
