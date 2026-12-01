# Trading Lab

**האפליקציה:** https://shamirabramov.github.io/Trading-lab/
(קישור חלופי: https://raw.githack.com/ShamirAbramov/Trading-lab/gh-pages/index.html)

פותחים מהאייפון ← שיתוף ← "הוסף למסך הבית". אין מה להתקין.

- **איתותים** — מה לקנות ומה למכור עכשיו (מסחר יומי כל 15 דקות בזמן המסחר, סווינג כל ערב), עם כניסה, סטופ ויעד.
- **מניות** — 84 מניות עם מחיר, שינוי וגרף.
- **התיק שלי** — ₪20,000 וירטואליים: קונים ומוכרים בלחיצה ורואים רווח/הפסד.
- **אוטומטי** — המערכת סוחרת לבד בכסף וירטואלי, ורואים את התוצאות.

הכול רץ אוטומטית ב-GitHub Actions בחינם. סימולציה בלבד — אין חשבון מסחר ואין כסף אמיתי.

---

# Trading Lab 0.4: research lab and paper trading for US stocks

> **Simulation only.** The codebase contains no connection to any broker. No real trading account, no real orders.
> Synthetic data is labeled in red on every screen. A strategy without statistical evidence is labeled "לא הוכח" (not proven).

Python 3.10+, **no external dependencies** (stdlib only). Runs on Windows, Mac, and Linux.

## Quick start (Windows)

```bat
cd trading-lab
python -m unittest discover -s tests          :: 96 tests
python -m tradinglab demo                     :: full demo on SYNTHETIC data (folder lab-demo)
python -m tradinglab ui --home lab-demo --synthetic
```
The `ui` command prints a link. Open it on your iPhone (same Wi-Fi) and choose "Add to Home Screen".

## Working with real market data (free)

```bat
python -m tradinglab init                         :: creates the lab folder + config.json + access code
python -m tradinglab doctor                       :: checks every data source / alert channel from your computer
python -m tradinglab research --mode swing        :: walk-forward per strategy -> evidence_swing.json
python -m tradinglab research --mode day          :: intraday (Yahoo: last 60 days of 5m bars)
python -m tradinglab backtest --mode swing        :: portfolio backtest + HTML report in lab/reports
python -m tradinglab scan --mode swing --news --alert
python -m tradinglab paper init --mode swing      :: virtual ₪20,000 portfolio
python -m tradinglab paper step --mode swing      :: update (once a day, after the close)
python -m tradinglab paper watch --mode day       :: during the session: every 5 minutes
python -m tradinglab ui                           :: management screen
```

**Recommended config.json settings:**
- `news.sec_user_agent`: `"Your Name your@email.com"` (SEC requirement).
- `alerts.ntfy_topic`: a long, hard-to-guess name. Install the **ntfy** app on your iPhone and subscribe to that topic. Free, no account.
- Optional free keys (environment variables): `ALPHAVANTAGE_API_KEY`, `FINNHUB_API_KEY` (confirmed earnings dates).

**Automatic schedule on Windows** (Task Scheduler):
- Swing: every day at 23:30 Israel time → `python -m tradinglab paper step --mode swing` and `scan --mode swing --alert`.
- Intraday: at 16:20 → `python -m tradinglab paper watch --mode day` (runs until the close).

## Architecture

```
tradinglab/
  core/        calendar (NYSE + ET without tzdata + T+1), indicators, costs, FX, bars
  data/        HTTP + cache, providers: Stooq, Yahoo, Alpha Vantage, CSV, Synthetic; fallback chain; Bank of Israel
  news/        SEC EDGAR, RSS, Finnhub, sentiment, NewsReport (point-in-time)
  strategies/  8 intraday + 8 swing (incremental, no look-ahead)
  engine/      portfolio (ILS→USD, settlement), RiskManager (15 gates), Engine → DayEngine / SwingEngine
  backtest/    metrics + bootstrap, Monte Carlo, walk-forward research, HTML report
  scanner.py   scanner    ranking.py  evidence-based ranking    paper.py  paper trading
  alerts.py    ntfy / Telegram / log      ui/  management server + Hebrew PWA     config.py  workspace
```
A single engine serves backtesting, scanning, and paper trading, so paper results can be compared directly with historical ones.

## Simulation assumptions

Entry at the next bar's open after the signal · if stop and target fall in the same bar, the stop is assumed first · a gap through the stop fills at the open · spread estimated from liquidity + slippage + extra slippage on stops · commissions (IBKR Fixed by default) + SEC/TAF on sales · 0.25% conversion from ILS to USD · cash account: only settled cash can buy, proceeds settle T+1 · daily Bank of Israel rate (falls back to a fixed rate, labeled as such).

## Budget: ₪0 of ₪200 per month

| Component | Source | Cost |
|---|---|---|
| Daily data | Stooq, Yahoo | free |
| Intraday data | Yahoo (60 days of 5m bars) | free |
| Optional backup | Alpha Vantage (25 requests/day) | free (requires signing up for a key) |
| Official filings | SEC EDGAR | free |
| Headlines | Yahoo / Google News RSS, Finnhub | free |
| Exchange rate | Bank of Israel | free |
| Alerts | ntfy / Telegram | free |
| Server | your home computer | ₪0 |

Nothing has been purchased and nothing will be purchased without your approval. Paid options (e.g. high-quality intraday data from Polygon/Massive or Tiingo) are listed in `docs/STATUS.md` only as possible upgrades.

## Known limitations

See `docs/STATUS.md`. Summary: providers not verified live from the build environment (blocked network), survivorship bias in the stock list, only 60 days of free intraday history, unofficial Yahoo API.
