# Candlestick & confluence engine — isolated Trading-Lab research module [DOT]

## Status and safety

The six specified modules are present under `tradinglab/candlestick_engine/`. They reuse the existing market calendar and do not change the production scanner, dashboard, existing paper books, Alpaca entitlement, strategy authority, or real-trading flags. No executed or simulated-fill result is fabricated. The execution layer creates inert `PAPER_DRY_RUN` intents; there is deliberately **no submit/cancel dispatcher**. A real or paper execution rollout would require a separate broker-reconciliation and operational test; actual paper endpoint acceptance of orders is not yet established.

- `data_client`: raw Alpaca-py REST/stream adapter, explicit feed, UTC aligned complete closed bars, 60-second revision grace (configurable and explicitly measured), no fake volume or silent SIP-to-IEX fallback. 20 previous equity session buckets for time-of-day RVOL; 100 contiguous bars minimum. No future timestamps. Historical snapshots do not prove original receipt time.
- `features`, `patterns`, `confluence`: exact asset-specific geometry and prior baselines, ATR/ADX Wilder, EMA, previous session VWAP/location and prior supports, RVOL, regime, closed bar. Doji, conflict, missing context and spot short are WATCH_ONLY. `CONFIRMED_RESEARCH` is not an order. All signals carry deterministic IDs (symbol, timeframe, bar time, direction), timestamps, research-only flags.
- `alpaca_executor`, `state_manager`: Decimal sizing, 2R minimum versus modeled worse entry and stop-limit, asset metadata, two subsequent closed-bar TTL, persistent unique signal/order identity, cumulative fill tracking and cancel/reconciliation sequence. Risk default 1%; paper risk maximum 2.5%; no actual live account or broker request execution. Native bracket uses a locally confirmed capped limit parent; see authoritative API docs and route limitations in `CANDLESTICK_EXECUTION_DOT.md`.
- `engine.py` and `python -m tradinglab.candlestick_engine`: full offline entry point on normalized single-symbol CSV or parquet with explicit aware timestamps. It emits JSON research decisions, not fills. Integration fixtures exercise data buffer → indicators → confluence → SDK model preview → SQLite persistence and expiry. Duplicate callbacks never create a second intent.

## Local verification

```
python -m pip install pandas numpy alpaca-py==0.45.0 pytest
python -m pytest -q tests/test_candlestick*_dot.py
python -m tradinglab.candlestick_engine --bars /path/ohlcv.csv --asset-class CRYPTO --symbol BTC/USD --timeframe 5m --as-of 2026-12-22T16:00:00Z --out /path/confluence.json
```

`paper_smoke.py` verifies the exact paper endpoint and checks account/asset availability and closed-bar feed coverage using configured credentials, without ever sending orders. No raw market data, account balances or credentials are written. The branch-only smoke workflow is not a live trading activation. The separate `CANDLESTICK_DATA_DOT.md` and `CANDLESTICK_EXECUTION_DOT.md` link official Alpaca docs and describe limitations.

## Remaining promotion gates

1. Confirm real-time SIP/crypto entitlement and coverage; do not promote from delayed or incomplete sources. Verify timely reconnect and persistent deduplication under crash.
2. Run causal replay (entry/exit/costs, no future knowledge) across actual archives and forward paper data; compare every rejected setup and baseline; no threshold promotion based solely on historic sample optimization.
3. Implement paper-only broker dispatcher/reconciler and protect partial fills/cancel races under actual sandbox conditions. Native stop limits and virtual stops may fail to fill; no loss guarantee. Persist the shared daily risk budget across these strategies rather than creating another independent production book.


## Master specification update (21:45 IL)

- `screener.py` adds a contemporaneous watch-only stock/crypto universe, liquidity, price, volatility, premarket gap / RVOL and subscription capacity checks. `analyze_screened_bars()` can gate research setups on a verified nonexpired screen and identical explicit feed. This is not an automatically activated production screener.
- `position_manager.py` adds an opt-in active exit variant; the original fixed-2R policy stays intact for the comparison. The common SQLite `state_manager.py` persists state; `state_store.py` aliases the same class, not another ledger. Explicitly convert the whole-share equity active variant to a virtual SIMPLE route for now; a native bracket cannot safely coexist with unverified reserved-child replacements and separate scale orders. No live dispatch is connected.
- `replay.py` uses the verified existing minute archive, the same actual feature and active-position functions and a fixed-2R control. Modeled subsequent minute open must confirm the observed trigger within the two 5m bars and the entry cap. Old stop takes priority; active market exits use next-minute open rather than retroactive threshold fills. Two entries per day across the declared 39-symbol universe, risk/cash sizing and scale fees; aggregate coverage separately identifies absent/invalid vs available and tests a prior-daily screening proxy, not a true 09:15 premarket universe. Strictly research-only, long-only because historical borrow is not known. Workflow `candlestick-replay-dot.yml` on the research branch fetches and hash-verifies the same private artifact, uploads aggregate report only. No claim of profit until the run completes.
