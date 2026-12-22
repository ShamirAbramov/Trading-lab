# Section 9 — acceptance gates, account policy and research ([DOT], 2026-12-22)

**Research only.** Nothing in this design authorizes order submission, the enabling of production trading, or a portfolio reallocation. Keep the existing runtime and broker safety switches unchanged. Paper observation is a separate decision after a verified result; it is not an inference from unit tests.

## Account-aware risk, not an outdated $25k hardcode
FINRA replaced the legacy Pattern Day Trader designation with intraday risk/margin standards effective June 4, 2026; firms have a transition period through October 20, 2027. Alpaca's June 3 changelog deprecates its PDT fields and says accounts are no longer flagged for pattern day trading, with removal July 6, 2026. A broker-specific legacy transition must be explicitly confirmed; SDK fields alone are not proof that the old policy applies.
- [FINRA summary](https://syndication.finra.org/content/understanding-new-intraday-margin-requirements)
- [Alpaca deprecation](https://docs.alpaca.markets/us/changelog/2026-06-03-pdt-f3c04da)
- [Alpaca new rule](https://docs.alpaca.markets/us/docs/the-intraday-margin-rule-1)
- [Alpaca non-leverage accounts](https://docs.alpaca.markets/us/docs/intraday-margin-rule-for-non-leverage-margin-accounts)

Do not block protective exits, force overnight holding, increase leverage or reallocate 70% to crypto on account equity alone. Check active/blocked state, available buying power and account-mode policy before **new** exposure; fail closed on missing/stale evidence. No borrowing by default. Existing risk limits remain binding.

## Validation
Use research-only runs using 2025–2026 data (December 2026 is incomplete on the pinned stock archive). Separate training, validation and chronologically later test sessions; predeclare variants and score only using information available before the fold. Never select a winner using final test results and then claim that same test is untouched. Report whole calendar months, incomplete periods, missing/invalid sessions and coverage by instrument; include no-trade months only when coverage supports that interpretation.
- Target: PF >= 1.45; net expectancy >= +0.25R; drawdown <12% at 0.75% intended equity risk; median monthly return and worst month, win rate, trades and net return.
- Compare RVOL 1.5 and 1.8 and signal timeframes 15m/1h versus existing 5m. Max two entries per day, no forced trades. Do not increase risk to rescue a negative edge.
- Equity friction: requested 3bps per side is a **low-friction sensitivity**, not measured execution. Include 10/15bps stress and commissions as separate arms. Current standard self-directed Alpaca stock commission-free schedule still incurs regulatory sell-side fees; current 2026 SEC $20.60 per million of sales (from April 4) and TAF $0.000195 per share, cap $9.79, rounded up to cents. Do not imply a constant rate was the actual historical schedule. [SEC](https://www.sec.gov/rules-regulations/fee-rate-advisories/2026-2) · [Alpaca fee schedule](https://files.alpaca.markets/disclosures/BrokFeeSched.pdf) · [Commission disclosure](https://alpaca.markets/support/commission-clearing-fees)
- Crypto tier-one 15bps maker/25bps taker plus 5bps per side slippage. Maker execution is not proven by touching a price in OHLC; use taker on both ends for the baseline. [Alpaca fees](https://docs.alpaca.markets/us/docs/crypto-fees). Binance archives are not Alpaca venue data. Report source and missing quote/microstructure evidence.
- At 3–4 weeks of paper tracking, evaluate order lifecycle/reconciliation, adverse fills, gaps, sizing, synthetic exit failures and independently measured freshness. Passing historical metrics is necessary but not sufficient. Never promise an achieved 4–6% monthly return.

## Baseline evidence (not a pass)
[Run 51155152825](https://github.com/ShamirAbramov/Trading-lab/actions/runs/51155152825), head `4ee4e82ccd07a6e1332b0b5fad1c7cd96ef5e172`, successful historical run, 28 targeted tests. 39 symbols, split-adjusted minute archive checked against SHA256. All 24 period/scenario combinations had negative net returns. 2025–2026: prior-daily screener proxy, 177 trades; fixed 2R PF 0.6692, total return -7.47%, session-end DD 11.08%; active exits PF 0.6442, return -7.73%, DD 11.14% at 10bps with $0.0035/share commission ($0.35 min). Active exits at 15bps PF 0.5657, -10.08%. The underlying archive had only 2 fully covered market days of 493 in this period; other days partial. Not a verified live-universe or holdout result. Detailed aggregate: `docs/reports/candlestick_historical_replay_dot_20261222.json`.

[DOT] No deployment, no orders, no permission to assume fills.

## Configured portfolio update, 22:05 Israel time
The single strict `tradinglab/candlestick_engine/config.yaml` now defines USD 6,000 starting capital; 0.75% initial risk ($45); 3% maximum portfolio heat ($180); daily -2% ($120) and weekly -4.5% ($270) loss-entry latches, max two new entries per portfolio day, no leverage; US equities 15m primary, crypto 1h primary. Broker account freshness and buying power are checked before sizing via the opt-in paper-only risk guard, with protective exits excluded from entry restrictions. Loss figures scale with current period equity; stops and latches do not guarantee loss bounds across gaps. NY market time is the portfolio risk boundary for both classes, with Monday week start; crypto research still has a separate UTC-session flattening cutoff.

The configured equity comparison adds strict ADX < 40 instead of the earlier “ADX falling” alternative. Offline admission uses cash plus committed cost basis less reserved planned initial stop risk (including fees), not a verified intraday mark; this proxy cannot certify a live drawdown threshold. The live-preview guard requires a fresh verified mark instead. The prior 5m baseline stays unchanged, and is now manual to avoid duplicate research runs after every experiment. The new historical configuration report is separate from the earlier comparison.

Alpaca US crypto data archive is acquired via SDK with explicit US location, source, metadata and SHA256. Partial or missing minutes are not filled with synthetic data. The configured crypto study requires complete UTC day grids and positive-volume execution evidence, reports no complete month as unavailable, and does not infer maker fills. Separate per-class ledgers are standalone experiments, never aggregate them into a shared portfolio by adding their returns. A shared cross-asset historical ledger and actual joint broker reconciliation remain prerequisites for any future combined deployment.

[DOT] No order dispatch, continuous execution loop, or production configuration change.
