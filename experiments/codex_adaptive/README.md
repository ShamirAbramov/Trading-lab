# Regime selection diagnostic on SPY

Development evidence only. No runtime imports from this directory and no deployment.
The adaptive rule reduced losses in 2022 but did not establish an edge over
simple exposure control. At 10 bp per side, cumulative price return was 28.30%
versus 25.67% trend, 15.87% equal blend, 9.46% regime-blind selection and
54.36% invested. Constant exposure equal to the observed 62.39% average
returned 34.41% with a 22.42% maximum drawdown versus adaptive 21.73%.
That control uses ex-post exposure, cannot be selected prospectively and
is excluded from the decision ledger. It assumes frictionless rebalancing
of a fractional allocation except initial and terminal costs. Equal average
exposure is not equal risk. See results.txt for the full diagnostic.

## Reproduce from this directory

Use Python 3.12, duckdb 2.0.1, exchange-calendars 4.13.4, pandas 3.1.2,
numpy 2.5.5. Obtain the [public snapshot](https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/eff0dac55d843b3b83caec819efa213021a3e3e5/data/stocks/1m/S/SPY.parquet)
separately. The program checks its SHA-256. Do not commit market data.

    python3 -m unittest discover -s . -v
    python3 study.py /path/to/SPY.parquet

The second command writes audit.csv with decisions, execution and realization
dates, alternative weights and returns. Reference audit SHA-256
ff303130bbbb957b2328f95ab7f7ef5f2ba6079d5113ef30998f6f0a252b9f3a.

## Design and limitations

* Intended development period 2015–2023. Source starts 2016. Filter before analysis
  at 2024-01-01 UTC. Use the last regular minute close according to XNYS
  including short days, not an executable auction quote. Of 2,012 expected
  sessions one lacks its closing minute (2019-08-12). Omit that observation,
  mask the bridging return and train only with complete volatility history.
  Moving averages use available observations. No missing close during evaluation.
* At each month start refit a mapping on the prior 756 observations ending
  with outcomes available through yesterday. Apply the mapping to the daily
  state (above 200-day mean and/or 20-day annualized volatility above 20%).
  Require 40 observations per state. Select highest positive arithmetic mean
  net daily return among long above 50-day mean and long below 5-day mean,
  otherwise cash. No borrowing. Daily target known at close t, traded at close
  t+1 and realized at close t+2. Full evaluation after warmup covers 1,045
  intervals. Costs booked to the holding interval, not the signal date.
* Training scores use each standalone rule's turnover. Actual portfolio costs use
  net weight changes including switches and liquidation. Reselecting at 25 bp
  gives -3.01%, while repricing frozen 10 bp decisions at 25 bp gives +8.76%.
  Do not confuse model instability with transaction drag alone.
* Daily paired 20-session circular bootstrap intervals include zero. Descriptive
  only, no adjustment for multiple comparisons or refitting uncertainty.
  No dividends, cash yield, taxes, market impact model or independent vendor
  reconciliation. Data revisions and corporate actions are unverified.
  Exposure control and frozen-cost sensitivity were added after first inspection.
* Next step before touching unseen data: independently review the ledger,
  pre-register a fixed prospective exposure benchmark and common risk budget,
  and require a second data source. No parameter search on this window.
