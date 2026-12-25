# Permanent research data store (owner 22.12 "אבל יש לנו מאגר")

Release **data-2026-12-22** of this repo (workflow `data-store`, data only). This repo is PUBLIC; the release is a
draft, so only collaborators can see or download it. The workflow now refuses to run while the repo is public
(Dot's guard, 7c37a62f). Read it with
`gh release download data-2026-12-22 -p '<label>.tar*'` then `cat <label>.tar* | tar -x`. Example loader:
`release()` in experiments/wfo_full.py. Completeness: experiments/data_completeness.py (run 51171791688).

| Label | Source | Content | Complete | sha256 of the tar |
|---|---|---|---|---|
| crypto_binance_bitstamp_2011_2026 | run 50704865822 | Binance 5-minute, top 50 coins incl. delisted, 2017-08..2026-11; Binance 1-hour, 715 pairs (193 delisted); Bitstamp BTC 1-hour 2011-08..2026-12 | bars 99.91% / 99.88% / 100% | 09e4c7906bd945bc1d6de576537b3c47c7cf941f8ace6317743a17abd460e36f |
| ny_1m_fixed39_2016_2026 | run 50704868211 (Alpaca) | 1-minute regular session, 39 ETFs and large stocks, 2016-01..2026-12 | minutes 97.94%, days 99.65% (SMCI 68.6%, SOXL 91.8%) | 1084090423e96a049faa7ec413512ce8d45586165e07d41bb4b451d5ca1ae6cc |
| ny_smallcap_gapdays_2016_2026 | run 50710749590 (Alpaca) | daily OHLC 7,445 symbols 2016-2026; 5-minute bars on 31,113 small-cap gap days | 52% of gap days have all 78 bars (thin names) | 4f496a8f11baaa5a2a1e7bb9f23df11cb02174bd92708de945d7c35b6a5cbf10 |
| connectors_2026_12_23 | NOT frozen here: stays in the private Trading-lab-collab branch data/connectors-2026-12-23 (issue 48), because this repo is public | Alpaca SIP daily 65 symbols, Alpaca crypto daily 21 coins, Alpaca news, FMP earnings, CoinGecko, Consensus papers | see that branch's README | - |

Not stored (gaps): Tel Aviv daily (Yahoo, re-downloaded each run, 14 pairs 2006-2026, 92.33% of days, survivors only);
New York 5-minute for the 12 day methods (Alpaca, re-downloaded); HF Syncster 1-minute (external dataset, 108 of the
110 day-universe symbols). New York sets hold no delisted names except the small-cap daily file.
