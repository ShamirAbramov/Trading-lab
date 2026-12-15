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

## Tiingo (owner chose it, 15.12 14:05) — public ticker list measured, prices wait for the token

`experiments/delisted_tiingo.py`, experiment runs on `ai/delisted-source`. Token: repository secret
`TIINGO_API_TOKEN` (header only, never printed). This branch's `experiment.yml` passes it.

- The public list has 7,939 US stocks (NYSE / NASDAQ / AMEX) whose listing ended 2016 to 2026:
  2016 429, 2017 612, 2018 609, 2019 551, 2020 541, 2021 890, 2022 1003, 2023 1167, 2024 757, 2025 538, 2026 842.
- Mergers and take-privates are listed under their own ticker with the right end date: TWTR, ATVI, CELG,
  XLNX, TIF, LVLT, PXD, YHOO, WORK, NKLA (11 of 22 sample).
- Failures and bankruptcies are NOT under the old ticker: SIVB and BBBY appear as SIVBQ and BBBYQ (the OTC
  ticker after the bankruptcy); FRC, RAD, WE, JCP, LK, BIG were not found by ticker. Whether the Q tickers carry
  the exchange-era prices is the first thing to check with the token. This is the part that matters most for
  survivorship bias (the losers).
- Two warnings for any join: HTZ is only the new Hertz (from 2021-07); FB is a different, new listing from 2025.

## Three sources (Tiingo, Alpaca, archive) — run 49597004450, 15.12 17:52 UTC

Alpaca keys work (SIP feed, daily bars since 2016-01-04). Agreement = share of common days with closes within 0.5%,
raw (unadjusted) prices.

| | Tiingo vs Alpaca | Tiingo vs archive | Alpaca vs archive | coverage |
|--|--|--|--|--|
| 10 listed stocks | 100.0% (24,903 days) | 93.3% | 93.8% | Alpaca 10/10 |
| 22 delisted stocks | 97.8% (17 stocks, 22,727 days) | 72.7% (3 stocks) | 87.9% (3 stocks) | **Alpaca 22/22**, Tiingo 18/22, archive 4/22 |

- **Alpaca has every delisted stock in the sample under its old ticker**, including the four Tiingo lacks (FRC to
  2023-04-28, RAD, JCP to 2020-05-18, BIG to 2024-09-06) and SIVB to 2023-03-09 (its last exchange day).
- Alpaca follows renames (FB continues as META's history, TKO from 2016 = WWE before the merger). That is the
  right history for a company, but a ticker-only join must still check identity.
- The archive's AMZN is split-adjusted, so raw comparisons show 40% for it; not an error.
- SBNY: Tiingo vs Alpaca 78.5%, the OTC period after the failure differs between the two.

Decision: **Alpaca is the main source** for daily and intraday New York history 2016 onward, delisted stocks
included (200 requests a minute on the free plan); Tiingo is the independent cross-check and the list of US
delistings with end dates (7,939 for 2016-2026). The archive stays research-only with the identity warnings above.
