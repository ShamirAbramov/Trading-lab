# Item 30: free prices for US stocks that were delisted (15.12.2026)

Goal: re-test strategies (first, 12-month momentum) on a stock list that includes the stocks that later died,
so a backtest does not only see the survivors.

## What we have today (measured, `experiments/delisted_probe.py`, experiment runs 49489565674 and 49489745131)

Sample: 22 US stocks that left the exchange 2017-2025 (3 bank failures, 7 bankruptcies, 9 mergers or
take-privates, 2 renames, 1 ticker later reused).

| source | result |
|--------|--------|
| Hugging Face minute set (used in research) | files for 3 of 22. FB continues as META (a rename, fine). HTZ starts 09.11.2021, the new Hertz after the bankruptcy, so the old company is missing. BBBY runs 04.10.2021 to 08.2026, past the 2023 bankruptcy, so it mixes the old company with a later company that took the same ticker. That is worse than missing |
| Alpaca market data | not tested: the secrets ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY are empty in the repository (also empty in the live loop's logs). The client `tradinglab/data/alpaca.py` is ready |
| SEC EDGAR Form 25 (list of who left and when) | not tested: SEC_CONTACT_EMAIL is empty in the experiment job |

Conclusion: no free source we use now has prices for delisted stocks, and the Hugging Face set can silently
glue two companies under one ticker.

## Options

1. **Alpaca (free Basic plan, keys only).** Daily bars since 2016. Its forum says a delisted symbol is renamed
   to an internal id, so whether old bars are reachable must be tested. Needs: the owner adds the two keys as
   repository secrets. Then rerun the probe.
2. **Tiingo (free account).** Publishes a daily ticker list with start and end dates, including tickers that
   ended, and end-of-day history. Needs: the owner opens a free account. Limits to be read on its pricing page.
3. **Financial Modeling Prep (free, 250 requests a day).** Free list of delisted companies with dates; free
   access to their prices is not confirmed.
4. **EDGAR Form 25** gives who left and when (no prices); useful to measure how much our list misses.

No source above is bought or signed up for by Claude. Paid sources (CRSP, Norgate, Sharadar) are out of scope.
