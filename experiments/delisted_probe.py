"""Item 30 probe: do our free sources have daily prices for US stocks that were delisted?

Read-only research. Runs in experiment.yml (needs the Alpaca market-data keys; never logged).
For a hand-picked sample of stocks that left the exchange in 2017-2025 for different reasons (bank failure,
bankruptcy, merger, take-private, rename, ticker reused later), it asks:
  1. Alpaca market data, daily bars 2016-2026 (SIP, falls back to IEX): first and last bar, last close, bar count.
  2. The free Hugging Face minute dataset already used in research: is there a file for the symbol?
The 'left' dates are approximate and only for comparison; the probe reports what the source actually returns.
Writes out/delisted_probe.csv and prints a table. Nothing is stored in the repository.
"""
import csv
import os
import sys
import urllib.request
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.alpaca import AlpacaData, AlpacaError  # noqa: E402
from tradinglab.data import hf_minute  # noqa: E402

SAMPLE = [  # symbol, approx last day on the exchange, reason
    ("SIVB", "2023-03-09", "bank failure"), ("SBNY", "2023-03-10", "bank failure"),
    ("FRC", "2023-04-28", "bank failure"), ("BBBY", "2023-05-02", "bankruptcy, then OTC"),
    ("RAD", "2023-10-16", "bankruptcy"), ("WE", "2023-11-06", "bankruptcy"),
    ("JCP", "2020-05-15", "bankruptcy, then OTC"), ("LK", "2020-06-26", "fraud, then OTC"),
    ("HTZ", "2020-10-30", "bankruptcy; ticker reused 2021"), ("NKLA", "2025-02-18", "bankruptcy"),
    ("BIG", "2024-09-10", "bankruptcy"), ("TWTR", "2022-10-27", "taken private"),
    ("ATVI", "2023-10-12", "merger"), ("CELG", "2019-11-20", "merger"), ("XLNX", "2022-02-14", "merger"),
    ("TIF", "2021-01-06", "merger"), ("LVLT", "2017-10-31", "merger"), ("SPLK", "2024-03-15", "merger"),
    ("PXD", "2024-05-02", "merger"), ("WORK", "2021-07-20", "merger"),
    ("YHOO", "2017-06-16", "renamed AABA"), ("FB", "2022-06-08", "renamed META"),
]


def hf_has(sym):
    try:
        req = urllib.request.Request(hf_minute.file_url(sym), method="HEAD",
                                     headers={"User-Agent": "trading-lab research"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status == 200
    except Exception:
        return False


def hf_range(sym):
    """First and last minute in the Hugging Face file (needs pyarrow; installed in this research job only)."""
    try:
        import io
        import pyarrow.parquet as pq
        t = pq.read_table(io.BytesIO(hf_minute.fetch(sym)))
        col = [c for c in t.column_names if c.lower() in ("timestamp", "time", "datetime", "date", "ts")]
        v = t.column(col[0] if col else t.column_names[0]).to_pylist()
        return f"{min(v)}..{max(v)}"[:60]
    except Exception as e:
        return f"error {type(e).__name__}"


def form25_counts():
    """How many Form 25 / 25-NSE filings EDGAR lists per year, 2016-2026 (size of the delisted universe)."""
    ua = os.environ.get("SEC_CONTACT_EMAIL", "")
    if not ua:
        return "no SEC contact"
    out = {}
    for y in range(2016, 2027):
        n = 0
        for q in range(1, 5):
            url = f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.idx"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": f"trading-lab research {ua}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    for line in r.read().decode("latin-1").splitlines():
                        if line.startswith("25-NSE ") or line.startswith("25 "):
                            n += 1
            except Exception:
                continue
        out[y] = n
    return out


def main():
    al = AlpacaData()
    start, end = datetime(2016, 1, 1, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc)
    os.makedirs("out", exist_ok=True)
    rows = []
    for sym, left, why in SAMPLE:
        r = dict(symbol=sym, left_approx=left, reason=why, alpaca_bars=0, alpaca_first="", alpaca_last="",
                 alpaca_last_close="", alpaca_error="", hf_file=hf_has(sym))
        if al.available:
            try:
                bars = al.bars([sym], "1Day", start, end).get(sym) or []
                if bars:
                    r.update(alpaca_bars=len(bars), alpaca_first=bars[0].time.date().isoformat(),
                             alpaca_last=bars[-1].time.date().isoformat(), alpaca_last_close=bars[-1].close)
            except AlpacaError as e:
                r["alpaca_error"] = str(e)
        else:
            r["alpaca_error"] = "no keys"
        rows.append(r)
        print(f"{sym:5} left~{left} {why:30} alpaca={r['alpaca_bars']:5} {r['alpaca_first']}..{r['alpaca_last']} "
              f"close={r['alpaca_last_close']} {r['alpaca_error']} hf={r['hf_file']}", flush=True)
    with open("out/delisted_probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow"], check=False)
    for r in rows:
        if r["hf_file"]:
            print(f"hugging face {r['symbol']}: {hf_range(r['symbol'])}", flush=True)
    print("EDGAR Form 25 filings per year:", form25_counts(), flush=True)
    have = sum(1 for r in rows if r["alpaca_bars"])
    print(f"alpaca has bars for {have}/{len(rows)}; hugging face has files for {sum(r['hf_file'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
