# Offline US market research panel

No live hooks. Run from this directory using Python 3.12 with duckdb 2.0.1,
exchange-calendars 4.13.4, pandas 3.1.2 and curl. Use a new private directory
outside the repository. Files in raw are reused. Check hashes in the generated
coverage.csv before comparing runs. Rebuilding replaces the derived database.

    python3 -m unittest discover -s . -v
    python3 fetch.py /path/to/private-store/raw
    python3 build.py /path/to/private-store

[Minute data](https://huggingface.co/datasets/syncster-data/historical-market-data)
at eff0dac55d843b3b83caec819efa213021a3e3e5, for research only.
Original files span more years. The analysis filters to 2016–2023 before
aggregation. Do not use the raw files to select strategies on future dates.
No vendor data files in Git. The checked-in coverage report contains counts
and manual Finviz lookup links. These links show current information only.

## What is available

panel.duckdb has one row per requested symbol per XNYS session in daily.
61 hand-selected symbols (41 ETFs and 20 stocks), 2,012 sessions including
short days. 46,293,271 regular-session rows. Times assume minute start labels.
Use opening and closing only when the corresponding boundary minute exists.
A bar is not an auction execution. close_time is session end, not proven
provider availability. No split, dividend or ticker history reconciliation.

* complete_days has 83,175 full grids. 38,936 partial and 621 absent symbol-days
  remain in daily. Absence includes pre-inception. Missing minutes can reflect
  halts or liquidity. Filtering to complete days biases intraday samples.
* returns_review has 75,638 consecutive full-grid price returns. closing_pairs
  has 121,500 adjacent observed closing pairs including partial days. Neither
  bridges an absent close. The latter cannot validate intraday signals.
* review_queue flags absolute close changes or overnight gaps of at least 25%.
  screened_intervals omits flagged pairs only for triage. Do not compound
  selectively screened returns or treat all jumps as splits. Verify corporate
  actions and restore genuine moves before research. Smaller events can pass.
* This is a survivor-biased research panel, not historical index membership.
  The package complements the existing archive. Overlap is not incremental data.

## Finviz

[Official plan comparison](https://finviz.com/elite.ashx) excludes Excel/CSV
export from Free. No scraper, signup or subscription. Use the lookup URLs
manually or import a CSV only when authorized to store it for this purpose.

    python3 finviz.py /path/to/private-store /path/to/authorized.csv

The separate finviz.duckdb snapshots table requires Ticker, deduplicates
identical files by SHA-256 and stores source strings without numeric inference.
available_at is first ingestion, not historical publication. Use only rows
available before a decision and verify instrument identity before any join.
Synthetic import tested. No real Finviz export supplied.
