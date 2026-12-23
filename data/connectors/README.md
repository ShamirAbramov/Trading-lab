# Connector data pull (2026-12-22/23, read-only)

Pulled by Claude through the claude.ai connectors (Alpaca Paper Trading, FMP, CoinGecko, Consensus).
Read-only: no orders, no positions, no account or watchlist changes, no plan upgrades. No trading code touched.
Research data only. Not wired into the robot. Not merged to main.

Universe = `DAY_UNIVERSE` in `tradinglab/cloud.py` + `ETF_SYMBOLS`/`STOCK_SYMBOLS` in `tradinglab/vwap_pullback_data.py`
(65 symbols) and `COINS` in `tradinglab/crypto_paper.py` (40 coins), public repo Trading-lab @ main, 2026-12-22.

## 1. Alpaca

### `alpaca_stock_daily_sip_raw/` (65 CSV, 168,869 rows)
- Daily bars, **feed = SIP** (all US exchanges), **adjustment = raw** (not split/dividend adjusted).
- Range requested 2016-01-01 .. 2026-12-22; last bar 2026-12-21. Columns: t (UTC, 05:00 = NY day), o h l c v n (trades) vw (VWAP).
- SIP vs IEX check: SPY 2026-12-18 volume SIP 101,542,188 vs IEX 2,103,257, so these are full-market SIP volumes.
- 56 symbols have the full 2,758 sessions (2016-01-04 .. 2026-12-21). Shorter by listing date:
  ABNB 2020-12-10, COIN 2021-04-14, CRWD 2019-06-12, NVDL 2022-12-13, PLTR 2020-09-30, SNOW 2020-09-16, TSLL 2022-08-09, UBER 2019-05-10.
  **Gap:** SPXS starts 2017-05-01 (2,425 rows), 2016-01..2017-04 missing in Alpaca (likely symbol history around a reverse split). Not checked further.
- Use split-adjusted prices before return math across splits (e.g. NVDA, TSLA, SOXL, TQQQ). Dot's archive (`research_data/raw_daily.py`) already holds raw+split; this set is an independent cross-check.

### `alpaca_crypto_daily/` (21 CSV)
- Alpaca crypto daily bars (Alpaca's own venue, UTC day), from 2021-01-01 at the earliest.
- Full from 2021-01-01: BTC ETH SOL DOGE LINK LTC BCH UNI. Shorter: AAVE 2021-07, AVAX 2021-11, XRP 2024-01, CRV 2023-08, DOT 2023-08, SHIB 2023-03, TRUMP 2025-01, PEPE 2025-01, ADA/ARB/FIL/WIF 2026-02 only.
- **NEAR ends 2023-06-23** (not traded on Alpaca since).
- Thin volume on small coins (many days with n=0, v=0): fine for prices, not for volume signals.
- **Not on Alpaca (19 of our 40 coins):** ETC ZEC SAND GALA CHZ XLM ATOM MANA APE OP APT SUI HBAR ICP FET AXS RUNE WLD ENA -> see CoinGecko below.

### `alpaca_news/news_2026-09-22_to_2026-12-22.csv` (1,250 headlines)
- id, created_at, symbols, source, headline, url. Source = fiscal.ai only.
- **Gap:** stopped at the 25-page cap, so it covers only **2026-12-03 .. 2026-12-22**, not the full 3 months.
- No articles tagged to any ETF (SPY QQQ IWM SMH SOXL SOXS TQQQ SQQQ SPXL SPXS UPRO TNA TZA LABU LABD TSLL NVDL) or GOOGL.
- Some tags are name collisions (DIA=DiaSorin, DIS=Distil, COST=Costain, MS=an Italian firm, ...), and bank tickers often mean the bank as analyst. Filter before use.

## 2. FMP (free Basic plan)
- `fmp/symbols/*.json` (47 large caps): income statement quarterly (5) + annual (5): date, period, fiscalYear, filingDate, revenue, grossProfit, operatingIncome, netIncome, eps, epsDiluted.
  - OK (30): AAPL ADBE AMD AMZN BA BAC C COIN COST CVX DIS GE GOOGL GS INTC JPM META MSFT NFLX NKE NVDA PLTR PYPL SHOP TSLA UBER UNH WFC WMT XOM
  - **Blocked by plan (17):** ABNB AMAT AVGO CAT CRM CRWD LLY LRCX MS MU NOW ORCL PANW QCOM SMCI SNOW TXN
  - ETFs not available on this plan at all.
- `earnings-company` (per-symbol earnings history + estimates) is **denied** on this plan today (it worked in the 22.12 test). `filingDate` in the statements is a usable proxy for past report dates.
- `fmp/earnings_calendar_2027-01-07_to_2027-02-02.json`: 37 upcoming reports (free-plan symbols only), with EPS/revenue estimates. Wider date ranges were denied.
- About 65 FMP calls used today, under the 250/day limit.

## 3. CoinGecko (free, no key)
- `coingecko/charts_max/*.json`: the 19 coins Alpaca lacks, `days=max`. **Only 120 evenly spaced points per coin** (about one point every 1-6 weeks), price + market cap, **no volume**. Point dates are interpolated between the tool's start and end times. Good for regime/long-trend context only, not for backtests.
- `coingecko/global_market_2026-12-23.json`: one snapshot (total cap, BTC dominance 53.9%, ETH 10.5%). No historical dominance series in this connector.

## 4. Consensus (research papers, not market data)
- `consensus/papers_2026-12-23.json`: 30 papers, 10 each for: crypto dip-buy / short-term reversal, leveraged-ETF overnight returns and decay, walk-forward overfitting. Title, authors, year, venue, citations, link, one-line note.
- Takeaways relevant to our tests: daily reversal after big drops shows up mainly in small, illiquid coins while BTC/ETH-size coins show momentum (Zaremba 2021); high-frequency crypto reversal is real but smaller than costs (Kitron 2026); deflate results by the number of strategies tried and lock a holdout (Gencay 2026, Nguyen 2026).

## Tools
- `tools/bars2csv.py`: converts a saved Alpaca bars JSON response to per-symbol CSV (merges by timestamp).
