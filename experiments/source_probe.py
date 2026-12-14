"""One request to each outside data / knowledge source on the owner's list (14.12.2026): is it reachable from a
plain script with no account and no key, what comes back, and how big. Prints 'SP {json}' lines. Read-only, one
request per source, generic User-Agent naming the project (SEC fair-access asks for one)."""
import gzip
import json
import time
import urllib.error
import urllib.request

UA = "TradingLab-Research research-bot (github.com/ShamirAbramov/Trading-lab)"
SRC = [
    ("09 FinBERT model card", "https://huggingface.co/api/models/ProsusAI/finbert"),
    ("36 HF daily papers API", "https://huggingface.co/api/daily_papers?limit=2"),
    ("45 Syncster dataset card", "https://huggingface.co/api/datasets/syncster-data/historical-market-data"),
    ("30 Concretum papers", "https://concretumgroup.com/papers/"),
    ("31 arXiv q-fin API", "http://export.arxiv.org/api/query?search_query=cat:q-fin.TR&max_results=2"),
    ("32 SSRN", "https://papers.ssrn.com/sol3/results.cfm?txtKey_Words=intraday+momentum"),
    ("33 Ken French daily factors", "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"),
    ("33 Ken French library page", "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html"),
    ("34 Crossref works", "https://api.crossref.org/works?query=intraday+momentum&rows=2"),
    ("35 OpenAlex works", "https://api.openalex.org/works?search=intraday%20momentum&per_page=2"),
    ("37 SEC tickers", "https://www.sec.gov/files/company_tickers.json"),
    ("37 SEC submissions AAPL", "https://data.sec.gov/submissions/CIK0000320193.json"),
    ("37 SEC XBRL company facts AAPL", "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"),
    ("38 FRED graph CSV (no key)", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"),
    ("38 FRED API without key", "https://api.stlouisfed.org/fred/series/observations?series_id=DGS10&file_type=json"),
    ("39 ALFRED graph CSV", "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=PAYEMS"),
    ("40 Fed FOMC calendar", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"),
    ("41 BLS API v1 (no key)", "https://api.bls.gov/publicAPI/v1/timeseries/data/CUUR0000SA0"),
    ("42 Nasdaq earnings calendar API", "https://api.nasdaq.com/api/calendar/earnings?date=2026-12-14"),
    ("42 Nasdaq market activity page", "https://www.nasdaq.com/market-activity"),
    ("43 Treasury FiscalData API", "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v2/accounting/od/avg_interest_rates?page%5Bsize%5D=1"),
    ("43 Treasury yield curve CSV", "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/2026/all?type=daily_treasury_yield_curve&field_tdr_date_value=2026&page&_format=csv"),
    ("44 World Bank API", "https://api.worldbank.org/v2/country/US/indicator/NY.GDP.MKTP.CD?format=json&per_page=2"),
    ("46 FirstRate free page", "https://firstratedata.com/free-intraday-data"),
    ("47 Kibot free page", "https://www.kibot.com/free-historical-intraday-data.html"),
    ("48 Stooq bulk page", "https://stooq.com/db/h/"),
    ("48 Stooq daily CSV", "https://stooq.com/q/d/l/?s=aapl.us&i=d"),
    ("49 MCP org", "https://github.com/modelcontextprotocol"),
]


def probe(name, url):
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
        with urllib.request.urlopen(req, timeout=40) as r:
            raw = r.read(3_000_000)
            if r.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            ct = r.headers.get("Content-Type", "")
            code = r.status
    except urllib.error.HTTPError as e:
        raw, ct, code = e.read(2000), e.headers.get("Content-Type", ""), e.code
    except Exception as e:  # noqa: BLE001
        return dict(name=name, url=url, ok=False, error=str(e)[:160], s=round(time.time() - t0, 1))
    txt = raw[:600].decode("utf-8", "replace") if "zip" not in ct else f"<zip {len(raw)} bytes>"
    return dict(name=name, url=url, ok=200 <= code < 300, status=code, type=ct[:60], bytes=len(raw),
                head=" ".join(txt.split())[:400], s=round(time.time() - t0, 1))


if __name__ == "__main__":
    for n, u in SRC:
        print("SP " + json.dumps(probe(n, u), ensure_ascii=False), flush=True)
        time.sleep(1.0)
