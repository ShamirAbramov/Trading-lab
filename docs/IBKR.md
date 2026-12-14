# Interactive Brokers – paper account (demo) for the Tel Aviv robot

PAPER ONLY. The code connects only to the paper gateway port (4002) and refuses any account id that does not start
with "DU" (IBKR paper accounts). It never sees a password: IB Gateway logs in from GitHub secrets.

## What the owner does (once)
1. Open an IBKR account and its paper trading account (Settings → Paper Trading Account). Note the PAPER username.
2. In GitHub: repo → Settings → Secrets and variables → Actions:
   - Secrets: `IBKR_PAPER_USER`, `IBKR_PAPER_PASSWORD` (the paper username and password – never in chat).
   - Variables: `IBKR_PAPER` = `on` (to switch it off: `off`).
3. Do not log in to the same paper username elsewhere while the robot runs: IBKR allows one session per user and the
   robot's gateway gets kicked out.
4. Market data: IBKR's paper account fills by the live account's market data. Tel Aviv data may need a paid
   subscription on the live account (Client Portal → Settings → Market Data Subscriptions).

## How it works
- live.yml starts IB Gateway in Docker (gnzsnz/ib-gateway, IB Gateway + IBC) with TRADING_MODE=paper.
- Every Tel Aviv live run (10:02–17:35 Israel time) `broker/ibkr.sync` compares the robot's open buys with the
  paper positions and sends market orders for the difference; everything is sold from 17:15 (closing auction);
  the kill switch sells everything. Shorts are not sent (rarely available to private accounts in Tel Aviv).
- Results: `lab/ibkr.json` (orders, fills, positions, last error). A failed login sends one alert a day.
- Each ~6-hour run logs in again; IBKR restarts the gateway nightly anyway.
