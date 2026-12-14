# Trading Lab: development log by stage

> Rule: everything here is a simulation. No real trading account, no real money, no purchases.
> Synthetic data is labeled `synthetic=True` everywhere and is never shown as market data.

---

## Stage 1: auditing v0.2 (2026-12-01)

**Test run:** `python -m unittest -v` → 13/13 pass (0.001s).
The tests pass, but they only cover the happy path. Probe runs (in `/tmp/audit/probe.py`) found the following defects:

| # | Defect | Severity | Evidence / impact | Fixed in 0.4 |
|---|-------|--------|-----------|----------|
| 1 | No forced exit before the close: positions carry overnight even though this is a "day-trading" engine | High | Probe: entry 2026-01-05 → exit 2026-01-06 | `DayEngine`: forced exit at 15:55 ET, no entries after 15:30 |
| 2 | Opening gap above the target fills at the target price instead of the open | Medium | Probe: open at 20, exit recorded at 12.90 | `gap_target` → fill at the open |
| 3 | `volume` must be an int. A CSV with fractional volume crashes | Medium | `ValueError: invalid literal for int()` | float volume |
| 4 | No exchange calendar: the "day" follows the input file's time zone, not the NYSE session | High | Daily loss limit reset at the wrong time | `core/calendar.py`: NYSE holidays, early closes, ET without tzdata |
| 5 | No commissions (only $0.01/share), no spread, no FX conversion, no settlement | High | P&L is overstated | `core/costs.py`, `engine/portfolio.py` (T+1, conversion fees) |
| 6 | Fixed FX rate for the whole run | Medium | No currency P&L | `core/fx.py` daily series + Bank of Israel provider |
| 7 | Single stock, single position, single strategy | High | Not a portfolio | `engine/engine.py` multi-symbol |
| 8 | `signal()` slices `bars[:i+1]` on every bar: O(n²) | Low | 8,000 bars = 0.09s, grows quadratically | Incremental O(1) indicators |
| 9 | No metrics: no equity curve, Max DD, statistical significance | Medium | Nothing to judge a strategy by | `backtest/metrics.py` + Monte Carlo + bootstrap |
| 10 | No look-ahead test, no out-of-sample split | High | Risk of overfitting | Prefix-invariance test for all 16 strategies, walk-forward |
| 11 | `PaperAccount.simulate` takes an exit price as input, which is not a simulation | Low | Unused | Removed |
| 12 | Tests do not cover gap stop, target, end of data, daily reset | Medium | Gaps in coverage | Test suite per component |

**Decisions:** v0.3 (crypto) is set aside. Version 0.4 is built for US stocks with an ILS account, per the new requirements.

---

## Stage 2: core layer (calendar, indicators, costs, FX)

**Changes:**
- `core/calendar.py`: NYSE calendar (holidays per Rule 7.2 including observed-day rules, special closures such as 2025-01-09, early closes at 13:00), a US/Eastern time zone implemented in code (no `tzdata` needed on Windows), and T+1 settlement (T+2 before 2024-05-28).
- `core/indicators.py`: SMA, EMA, RSI (Wilder), ATR, StdDev, Bollinger, RollingMax/Min (O(1) monotonic queue), MACD, Lag. All incremental.
- `core/costs.py`: commission models (IBKR Fixed, an example Israeli broker, zero), spread estimated from liquidity, slippage plus extra slippage on stops, SEC and FINRA TAF fees on sales, ILS↔USD conversion cost.
- `core/fx.py`: daily rate series with carry-forward (no look-ahead).
- `core/bars.py`: `Series` with provenance (`source`, `synthetic`, `adjusted`).

**Tests:** 16/16. Includes the 2025 and 2026 holidays checked against the published dates, a comparison of the ET implementation with `zoneinfo` over 2,000 random timestamps, and DST transitions.

**Open defects:** the SEC and TAF fee rates are approximate (they change every year); the Israeli broker commission is only an example.

---

## Stage 3: market-data connection layer + news engine

**Changes:**
- `data/http.py`: HTTP client with User-Agent, retries on 5xx/429, per-host pacing (SEC ≤10/s, Alpha Vantage), file cache, and an injectable transport for offline tests.
- `data/providers.py`: one interface (`daily`, `intraday`) for **Stooq** (no key), **Yahoo chart** (no key, intraday up to 60 days, pre-market filtered out, split/dividend adjustment), **Alpha Vantage** (free key, 25/day, intraday end-stamps converted to start), **CSV** (local files with a meta file), **Synthetic** (labeled `synthetic=True`, on real NYSE sessions). `FallbackProvider` refuses synthetic data in a real-data chain unless explicitly allowed.
- `data/fx_boi.py`: Bank of Israel representative rate, falls back to a fixed rate with a clear label.
- `news/sources.py`: SEC EDGAR (filings, 8-K items, CIK mapping), RSS (Yahoo, Google News), Finnhub (earnings calendar + news, free key).
- `news/sentiment.py`: transparent lexicon with negation handling. Every score lists the words that produced it.
- `news/analyzer.py`: `NewsReport` per stock with risk flags (bankruptcy, delisting, restatement, dilution S-1/S-3/424B, management change, late filing, earnings within 5 days), earnings date confirmed or estimated, and `blackout()`. Point-in-time, so it is usable in backtests.

**Tests:** 33/33 (cumulative). Every provider is tested against fixtures in the real response format, including errors (No data, rate limit, delisted).

**⛔ External blocker:** the build environment has no internet access (Stooq, Yahoo, SEC, BOI, ntfy and Finnhub all return a connection failure). The providers have **not been verified against the live servers**. Test at the user's end: `python -m tradinglab doctor`.

---

## Stage 4: portfolio engine, risk management, day and swing engines, 16 strategies

**Changes:**
- `engine/portfolio.py`: multi-position portfolio. ILS account → initial conversion to USD (with conversion cost) → **cash account**: only settled cash can buy; sale proceeds wait for **T+1** (T+2 before May 2024). Margin account as an option. Equity valued in ILS at the daily rate, plus "liquidation value" net of costs and conversion back.
- `engine/risk.py`: `RiskManager` with 15 gates and a Hebrew reason for each rejection: kill switch, halt on drawdown from peak, daily and weekly loss limits, cooldown after a losing streak, max positions, max trades per day, max per sector, minimum price, liquidity, data anomaly (gap >25%), PDT (margin account under $25k), earnings window, high news risk.
- `engine/engine.py`: shared event-driven engine. `DayEngine`: forced exit 5 minutes before the close (including 13:00 early-close days), no entries in the last 30 minutes, positions never carried overnight. `SwingEngine`: multi-day holds, trailing stop, time stop, exit before earnings. Simultaneous signals ranked by setup strength (and later by evidence).
- **16 strategies**: intraday (5m): `orb`, `vwap_reclaim`, `vwap_revert`, `gap_go`, `gap_reversal`, `ema_pullback`, `hod_breakout`, `bb_squeeze`. Swing (daily): `sma_cross`, `donchian`, `rsi2`, `bb_revert`, `macd_trend`, `ma_pullback`, `high52`, `nr7`. All long-only (cash account, no shorting).

**Defect found and fixed during the stage:** in `feed()` the bar streams were lazy generators that captured the loop variable, so **only the last stock was traded**. The test `test_max_positions_and_sector` exposed it. Fixed by materializing a list.

**Tests:** 69/69 (cumulative). Includes: T+1 that blocks a purchase from unsettled cash, all 15 risk gates, forced exit at 15:55 and at 12:55 on an early-close day, PDT on a margin account versus a cash account, stop-before-target, gap stop and gap target, trailing and time stops, sizing within the risk budget, costs and currency revaluation, **look-ahead check (prefix invariance) for all 16 strategies**, incremental run identical to a batch run, and a trigger scenario for every strategy.

**Performance:** 40 stocks × 10 years of daily bars = 1.9s. 40 stocks × 60 days of 5m bars = 4.1s.

**Open defects / limitations:**
- Average daily dollar volume (ADV) for intraday data is known only from the second day of data (on the first day the liquidity filter does not run).
- In backtests, a drawdown halt is permanent (in paper trading it is reset manually). For per-strategy evidence research the halt is disabled so each strategy is judged on its raw trades.
- Strategy parameters are default values from the literature, not optimized. Nothing here proves profitability.

---

## Stage 5: advanced backtesting, statistical evidence, scanner, opportunity ranking

**Changes:**
- `backtest/metrics.py`: return, CAGR, Max DD, Sharpe/Sortino, PF, per-strategy breakdown, benchmark comparison (SPY in ILS terms), and **statistical evidence**: a 90% bootstrap confidence interval on expectancy (in R) plus a t statistic. Grades: positive (significant) / inconclusive / negative / small sample (<30 trades).
- `backtest/montecarlo.py`: resampling of the trade sequence → 5/50/95 return percentiles, probability of loss, probability of a drawdown above 10%.
- `backtest/research.py`: **walk-forward** per strategy. Parameters are chosen only on data before each fold. Only trades entered inside a test fold count as evidence. Portfolio-level brakes are removed so each strategy is judged on its own.
- `backtest/report.py`: Hebrew RTL report with a **red banner on synthetic data**, an evidence banner, an equity curve, drawdown, per-strategy table, Monte Carlo, risk rejections, trades.
- `ranking.py`: opportunity score = 55% measured out-of-sample evidence + 25% setup strength + 20% liquidity, × news multiplier. **A strategy without significant positive evidence is labeled "לא הוכח" (not proven) and does not get the evidence weight. Evidence computed on synthetic data is worth 0.**
- `scanner.py`: screening metrics (ATR%, RSI, relative volume, gap, distance from the 52-week high, trend), price/liquidity/volatility filters, detection of strategies that fire on the **last** bar, suggested entry/stop/target/quantity, news integration.

**Tests:** 83/83 (cumulative).

**Synthetic data run (system check only, not market data):** 30 stocks × ~9 years. All 8 swing strategies came out negative or inconclusive out of sample after costs. **This is the expected result** on a random walk, and it confirms the system does not "invent" an edge. Runtime: research 4.7s, backtest 1.2s.

**Open defects:**
- Survivorship bias (today's universe). There is no free source for historical constituent lists.
- Historical news inside backtests requires downloading EDGAR filings (supported, point-in-time). RSS headlines have no history.

---

## Stage 6: paper trading, phone alerts, Hebrew management UI, CLI

**Changes:**
- `paper.py`: persistent paper portfolio (the same engine). Warms up the strategies on history, then opens a virtual ₪20,000 portfolio. `step` processes **only completed bars** (a daily bar 20 minutes after the close, a 5m bar after it ends), so a partial bar is never locked in. **Refuses synthetic data** unless `--allow-synthetic` is passed, and then the portfolio is labeled everywhere. Reloading from disk gives a result identical to an uninterrupted run (tested).
- `alerts.py`: ntfy (JSON publishing that supports Hebrew), Telegram, local log. Deduplication that persists across runs, priority threshold, quiet hours 23:00–07:00 (halts and the kill switch still go through; quiet hours only silence the phone channels, everything is still written to the log), and the system keeps running if a channel fails.
- `ui/`: local server (stdlib) + a single Hebrew RTL PWA designed for iPhone: home screen (kill switch, equity in ILS, settled vs. pending cash, chart), portfolio (positions, pending orders, risk state, trades, event log), ranked opportunities with an evidence label, news and filings, strategies with confidence intervals, reports, risk settings (with validation), alerts and a test button. Access code required on every API call, protection against path traversal.
- `config.py`: workspace, config.json, budget tracking (₪0 of ₪200 committed).
- `__main__.py`: `init`, `doctor`, `fetch`, `research`, `backtest`, `scan`, `news`, `paper init|step|status|watch|reset-halt`, `ui`, `alert-test`, `strategies`, `demo`.

**Defects found and fixed during the stage:**
1. The synthetic provider was path-dependent: a different date window produced a different price path, so incremental replay saw inconsistent prices. Rebuilt with a fixed anchor and a per-day seed.
2. A paper portfolio showed no balance until the first new bar. It now opens immediately.
3. Quiet hours also blocked the local log. Now only the phone is silenced.
4. Negative numbers in the UI tables rendered with the minus on the wrong side (RTL). Fixed with `direction:ltr` / `<bdi>`.

**Tests:** **96/96** (cumulative, 24.8s). The UI was checked in a real browser on an iPhone-sized viewport (390×844) with no console errors. Screenshots (labeled synthetic) in `docs/screenshots/`.

**Synthetic demo (`python -m tradinglab demo`, 73s):** research + backtest + scan + 30 sessions of paper trading in both modes. No strategy was "proven", which is the correct result on a random walk.

---

## Summary: requirements coverage

| # | Requirement | Status |
|---|-------|-------|
| 1 | Review code, run tests, find defects | ✅ 12 defects documented in stage 1 |
| 2 | Extensible architecture | ✅ package with layers; strategy / provider / notifier are plug-ins |
| 3 | Modular connection layer for free data | ✅ Stooq, Yahoo, Alpha Vantage, CSV, BOI + fallback chain + cache · ⚠️ not verified live |
| 4 | Automatic scanner | ✅ |
| 5 | Separate day and swing engines | ✅ `DayEngine`, `SwingEngine` |
| 6 | 8 strategies per engine | ✅ 8+8 |
| 7 | Multi-stock portfolio | ✅ |
| 8 | Backtesting with no future-data bias | ✅ next-bar fill, prefix test for all 16, walk-forward, point-in-time news |
| 9 | Commissions, spreads, slippage, FX, settlement | ✅ |
| 10 | Protections and risk | ✅ 15 gates + kill switch |
| 11 | News and filings engine | ✅ EDGAR + RSS + Finnhub · ⚠️ not verified live |
| 12 | Ranking based on measured performance | ✅ out-of-sample evidence + confidence interval |
| 13 | Paper trading + Hebrew UI | ✅ |
| 14 | Phone alerts | ✅ ntfy/Telegram · ⚠️ not verified live |
| 15 | Automated tests | ✅ 96 |

## External blockers

1. **No internet in the build environment.** All external sources returned a connection failure. Every provider was built against its documented response format and tested with fixtures, but none has run against a real server. **Required action at your end:** `python -m tradinglab doctor`. If a source fails, the fallback chain moves to the next one, and the error is shown in the UI.
2. **No real market data has been run yet**, so there is **no claim of profitability for any strategy**. The only results that exist are on synthetic data and they are negative, as expected.

## Open defects / limitations

- Yahoo is an unofficial API; it may block or change format. Stooq/Alpha Vantage are the backup.
- Free intraday history is limited to 60 days, so the evidence for intraday strategies will be thin (likely "small sample" for some of them).
- Survivorship bias in the stock list.
- The SEC/TAF fee rates and the Israeli broker commission are approximate (update in config).
- ADV for intraday data from the second day on.
- The UI listens on the local network only; to reach it from outside the home a VPN (e.g. Tailscale, free) is required. Do not expose it to the internet.

## Next tasks (0.5)

1. Run `doctor` at your end and fix any provider that does not respond in the real format.
2. `research` on real data (8 years daily, 60 days intraday) → first real evidence file.
3. 30 trading days of paper trading for strategies graded "positive", and comparison of paper results with the backtest (drift detection).
4. Partial-exit management, breakeven move, and per-strategy reports in the UI.
5. Automatic weekly summary to the phone.

---

## Stage 7: running in the cloud without installation + app (2026-12-02)

**Changes:** everything runs in GitHub Actions (free): swing every evening after the close, day trading every 15 minutes during the session, research every Saturday. The app is published to GitHub Pages: https://shamirabramov.github.io/Trading-lab/. It has live signals (buy/sell), a candlestick chart with entry/stop/target lines, a personal virtual portfolio with buy/sell kept on the phone, a stock list with search, and a view of the automatic portfolio.

**Independent QA (separate agent, real browser, real data):** no blockers. Fixed:
1. A buy/sell could be "approved" and not saved if a data file failed to load. Now a trade is refused when there is no known exchange rate, the last known rate is remembered, and the portfolio is saved explicitly after every trade.
2. A corrupted saved portfolio emptied every screen. Now its structure is validated, and an error screen with a reset button is shown.
3. After the close, the price shown came from the last 5-minute bar instead of the closing price. Fixed.
4. No link to the advanced view. Added.
5. Also: a failed refresh no longer clears the screen; search no longer closes the keyboard; the chart readout no longer truncates the close; the notification no longer covers the buttons; a day signal opens the intraday chart; no suggested quantity for a method that failed testing; Hebrew grammar; buttons ≥40px.

**Regression:** 17/17 browser checks on real data (including network failure, full storage, 320px widths). Unit tests: 114/114.

**Open:** phone alerts require the user to add an `NTFY_TOPIC` secret (cannot be done on his behalf). Day-trading methods all failed the test (60 days of data); they are shown only under "for review only".

### Continuous scanning (2026-12-02)
- `live.yml`: one job that runs through the whole session and scans every ~3 minutes (an alert goes out immediately from each scan). The page updates about every 7 minutes (GitHub Pages limit), and state is saved every hour and at the end. Two scheduled starts chain together to cover 6.5 hours (a job is limited to 6 hours).
- Outside the session: an hourly scan for swing signals plus news and filings, including weekends.
- The app refreshes itself every minute during trading hours, and whenever you return to it.
- Simulated loop test (open→open→close, plus the time limit): passed.

### Always-on scanning, independent of GitHub's scheduler (2026-12-02)
- Finding: GitHub's scheduler did not fire even once in the first hours after the schedules were set up (a known issue with new repos and peak hours). Relying on it is not enough.
- Fix: `live.yml` runs **all the time**. During the session it scans every ~3 minutes, and outside it every hour (including nights and weekends), plus a main swing pass ~25 minutes after the close. Each run lasts ~5h40m and starts the next one itself (`ensure_chain.sh`, via workflow_dispatch). Every other workflow also checks at its end that the chain is alive. The cron (every two hours) is only a backup.
- Research runs in a separate queue so the chain does not displace it.
- Simulation with a fake clock: session→close→off hours→handoff, passed.

### Faster scanning (2026-12-02)
- A full day-trading scan **~20 seconds after every 5-minute bar closes** (instead of every 3 minutes unaligned). The strategies decide on closed bars, so this is the minimum latency that matters: a signal is detected within less than a minute of the bar it formed on.
- **A price check every minute** between scans (one batched request per 20 stocks): an immediate alert when a stock breaks above its opening range or makes a new daily high (before the bar closes, labeled "for review"), and when a held position hits its stop or target.
- Day-trading universe expanded from 25 to **50** stocks. New stocks join the existing virtual portfolio automatically, with their indicators warmed on history.
- The app shows the minute prices during the session.
- Simulation with a fake clock: scan at second 20 of every bar plus a check every 60 seconds. Tests: 120/120, browser: 17/17.
- Limitation: the page itself updates about every 7 minutes (GitHub Pages limit), so the real-time channel is the phone alert.

## שלב 8 — סריקה רחבה יותר, קריטריונים ואסטרטגיות חדשות, התראות מיידיות

**שינויים**
- יקום: כל 503 מניות S&P 500 + 16 תעודות סל + מניות נזילות נוספות (~550) לסווינג. ליום: 120 המניות הנזילות ביותר (לפי מחזור דולרי 20 יום), מתעדכן אוטומטית.
- 8 אסטרטגיות חדשות (12 לכל מסלול): momentum, pocket_pivot, golden_cross, ibs_reversion; opening_drive, vwap_bounce, gap_pullback, red_to_green.
- קריטריונים: תגיות לכל הזדמנות (נפח חריג, ליד שיא שנתי, חזקה/חלשה מהשוק מול SPY ב-3 חודשים, גאפ, מתחת לממוצע 200, תנודתית מאוד).
- מסנן מגמת שוק: כשה-S&P 500 מתחת לממוצע 200 יום — אין כניסות סווינג חדשות (גם בתיקים שנשמרו קודם).
- התראות "ברגע": בדיקה כל דקה (spark API, 20 מניות לבקשה) לפריצות טווח פתיחה / שיא יומי, ופגיעה בסטופ/יעד של פוזיציות. סריקה מלאה בסגירת כל נר 5 דק'.
- לפני הפתיחה: בדיקת גאפים (≥2.5%) כל 15 דק' + תדריך בוקר לטלפון.
- ייעול: הורדות במקביל (6 תהליכונים), קצב בטוח לכל שרת, מטמון 45 שנ' לנתוני יום; קובץ נתונים יומי מצומצם + גרף מלא לכל מניה לפי דרישה.
- אפליקציה: תגיות על אותות, אזור "לפני הפתיחה", הודעת מגמת שוק, הסבר בעברית לכל אסטרטגיה חדשה.

**בדיקות**: 131 בדיקות יחידה עוברות; 17/17 בדיקות דפדפן.

**מגבלות**: לאסטרטגיות החדשות אין עדיין ראיות מנתונים אמיתיים — הן יקבלו ציון במחקר השבועי (הורץ עכשיו ידנית). עד אז הן מוצגות "למעקב בלבד". התראות לטלפון דורשות את הסוד NTFY_TOPIC.

## שלב 9 — כלים מקצועיים
- **מעקב תוצאות אמיתי לכל אות** (`tradinglab/tracking.py`): כל אות נרשם פעם אחת ונמדד על נרות אמיתיים — כניסה בפתיחת הנר הבא, יעד/סטופ (סטופ קודם כשהשניים באותו נר), או סוף אופק (20 ימי מסחר בסווינג / סוף היום ביומי). תשואה אחרי 1/5/20 ימים. סיכום לכל אסטרטגיה מוצג באפליקציה.
- **מצב השוק**: אחוז המניות מעל ממוצע 50/200, עולות/יורדות, שיאים/שפלים שנתיים, סקטורים לפי חודש אחרון.
- **ביצועי התיק**: מול S&P 500 לאותה תקופה, ירידה מקסימלית, אחוז עסקאות מוצלחות.
- בדיקות: 135 עוברות; 17/17 בדיקות דפדפן.

## שלב 10 — מערכות הגנה וניתוח מקצועי
- **תקרת סיכון כוללת** (portfolio heat): סכום ההפסדים האפשריים עד כל הסטופים ≤ 3% מהתיק; עסקה חדשה מוקטנת או נחסמת.
- **בלם חירום**: S&P 500 יורד 2% ביום (יומי) / 3% ביום (סווינג) → אין כניסות חדשות עד סוף היום / למחרת + התראה.
- **כיבוי אוטומטי של שיטה שנכשלת בפועל**: ≥15 אותות שהסתיימו, תשואה ממוצעת שלילית ואחוז הצלחה < 40%.
- **לוח הגנות באפליקציה**: מצב כל הגנה, ניצול תקרות, ועסקאות שנחסמו לפי סיבה.
- **ניתוח ביצועים**: פקטור רווח, תוחלת ב-R, יחס רווח/הפסד, שארפ, סורטינו, ירידה מקסימלית, רצף הפסדים, MFE/MAE, עמלות, לפי שיטה, סיבות יציאה.
- בדיקות: 138 עוברות; 17/17 דפדפן.

## שלב 11 — שכבת AI (למידת מכונה)
- `tradinglab/ml.py`: מודל meta-labeling — רגרסיה לוגיסטית (Python טהור, בלי עלות) שמעריך לכל אות את הסיכוי שיסתיים ברווח.
- 16 מאפיינים מנר האות בלבד (בלי מידע מהעתיד — נבדק): מומנטום, מרחק מממוצעים, RSI, תנודתיות, נפח יחסי, מיקום בטווח, מרחק משיא, גאפ, מגמת שוק; + איזו שיטה.
- מאומן כל שבוע במחקר על עסקאות out-of-sample. מבחן כן: אימון על 70% המוקדמים, בדיקה על 30% האחרונים.
- **פעיל רק אם הוכיח** (AUC ≥ 0.53 וממוצע R של החצי העליון גבוה מהבסיס). אחרת — מוצג בלבד, לא משנה דירוג ולא מסחר.
- באפליקציה: 🤖 סיכוי הצלחה על כל אות, ולוח AI עם תוצאות המבחן.
- בדיקות: 143 עוברות; 17/17 דפדפן.

## שלב 12 — עוד שכבות AI חינמיות
- **מקרים דומים (kNN)**: לכל אות — 40 המצבים הכי דומים בעבר באותה שיטה, וכמה מהם הצליחו. משמש גם כמודל שני.
- **שילוב מודלים (ensemble)**: ממוצע רגרסיה + מקרים דומים; שלושתם נבחנים על אותם נתונים שלא נראו, והתוצאות מוצגות.
- **מצב שוק לפי AI (k-means)**: חלוקת כל ימי המסחר מאז 2018 ל-4 "מצבי שוק" לפי מגמה ותנודתיות; לכל מצב — אילו שיטות עבדו בו בפועל (מעסקאות out-of-sample).
- **זיהוי חריגות**: סטטיסטיקה חסינה (חציון/MAD) — מניות שהתנועה או הנפח שלהן היום חריגים מאוד ביחס לעצמן ולסקטור.
- בדיקות: 146 עוברות; 17/17 דפדפן.

## שלב 13 — סוכנים + הסכמה בין שיטות
- מוזגו: exp/manager (שומר, ראיות מחמירות עם Bonferroni, תיקוני מעקב, מתג חירום מהיר) ו-exp/exits (כלי יציאה למחקר; ברירות מחדל ללא שינוי). exp/fundamentals לא מוזג (SEC חסום, שום מסנן לא אומת).
- **הסכמה בין שיטות (confluence)** — נבדק על 8 שנים OOS (experiments/confluence.py, ריצה 46860725361):
  - יומי: לבד −0.42R · 2 שיטות −0.30R · 3+ −0.23R (עקבי בשני חצאי התקופה).
  - סווינג: הסכמה כללית לא עזרה (−0.134 מול −0.139); הסכמה בין שיטות מגמה: −0.02R מול −0.13R (מוקדם +0.08, מאוחר −0.09).
  - נכנס כבונוס לציון בלבד (יומי +6 לכל שיטה נוספת עד +12; סווינג מגמה +8) ותגית "🤝 N שיטות". משפר דירוג, לא הופך לרווחי.
- בדיקות: 169 עוברות.

## שלב 14 — כל השוק האמריקאי, לא רק S&P 500
- `tradinglab/data/market_universe.py`: כל מניות NASDAQ/NYSE (nasdaqtrader, ~13k שורות → מניות רגילות בלבד), סינון נזילות שבועי (מחיר ≥ $1, מחזור חציוני ≥ $2M/יום) → `lab/universe_all.json`; סווינג סורק S&P 500 + עד 1,500 הנזילות מעבר לו.
- יומי: בכל סריקה מתווספות "זזות היום" מכל השוק (מסנני Yahoo: הכי פעילות / עולות / small caps), מחיר ≥ $1 ומחזור ≥ $5M.
- רשימת מעקב אישית (`watchlist`, ברירת מחדל: DOGZ) — נסרקת תמיד, גם מתחת לסינון, עם אזהרה.
- אזהרת "מניה קטנה" על אותות במחיר < $5 או מחזור < $20M. התיקים האוטומטיים ממשיכים לסחור רק בליבה הנזילה.
- DOGZ נכון לבדיקה: ~$0.61, מחזור חציוני ~$33K ליום, תנועה יומית ממוצעת ~13% — מתחת לכל סף מסחר סביר.
- בדיקות: 173 עוברות; 17/17 דפדפן.

## שלב 15 — גלאי זינוקי מחזור (בעקבות DOGZ)
- `tradinglab/surge.py`: בכל סריקה יומית, על "זזות היום" מכל השוק + רשימת המעקב — מחזור היום ÷ חציון 60 ימים; זינוק = פי 10+ ועלייה 10%+ (או פי 50+). שלב מוקדם/מאוחר, בדיקת חדשות.
- התראה מיידית לטלפון, הצגה באפליקציה ("🚀 זינוקי מחזור חריגים") עם אזהרות, ומעקב תוצאות אמיתי (מצב "surge": כניסה בפתיחה הבאה, סטופ בשפל יום הזינוק, 10 ימים).
- `experiments/surge_backtest.py`: בדיקה היסטורית על כל מניות ארה"ב (3 שנים). זהירות: מניות שנמחקו חסרות → התוצאה אופטימית.
- בדיקות: 177 עוברות; 17/17 דפדפן.

## שלב 16 — לפני פתיחת 2/12
- מעקב אותות **נטו** אחרי עלויות משוערות (סווינג 0.15%, יומי 0.2%, זינוקים 1%; +0.4% מתחת ל-$5, +1% מתחת ל-$1).
- תיק אוטומטי: לכל היותר קרן מדד אחת בכל פעם (SPY/QQQ/IWM זזות יחד).
- מחקר שבועי: עסקאות לפני הצטרפות המניה ל-S&P 500 (תאריכים מוויקיפדיה) לא נספרות בראיות — מסיר הטיית בדיעבד.
- תוצאת בדיקת זינוקים (5,275 מניות, 3 שנים, 17,029 אירועים): קנייה אחרי זינוק −2.6% ממוצע, 23% הצלחה; שורט (עמלת שאילה 100%) −2.5%..−5%. בדיקה חוזרת עם עמלות מדורגות רצה.
- בדיקות: 179 עוברות.

## שלב 17 — הקשר חי (לא רק נתוני עבר)
- `tradinglab/context.py`: לוח דוחות כספיים (nasdaq.com, חינם, בלי מפתח) לימי המסחר הקרובים + מי דיווח אמש/הבוקר; לוח כלכלי של ארה"ב (מדד מחירים, ריבית, תעסוקה…); כותרות 24 השעות האחרונות עם סנטימנט.
- כל הזדמנות מקבלת תגיות "📡" ותיקון ציון מוגבל (‎+8 / ‎−20): סווינג עם דוחות ב-3 ימים ‎−15; יומי עם דיווח רבעוני היום ‎+5; חדשות חיוביות ‎+3, שליליות ‎−10.
- התיקים האוטומטיים חוסמים כניסה יום לפני דוחות גם בלי Finnhub (לוח הדוחות החינמי).
- מעקב האותות שומר את ההקשר (הסכמה, AI, קטליזטור, דוחות, חדשות, מניה קטנה) ומודד תוצאות לפי כל תגית (`by_tag`) — כך נדע מה באמת עוזר.
- באפליקציה: באנר "📅 היום בארה"ב" עם שעון ישראל, תגיות חיות על אותות, כותרת אחרונה בדף המניה.
- בדיקות: 183 עוברות; 17/17 דפדפן.

## שלב 18 — רדאר פריצות בזמן אמת
- `tradinglab/radar.py`: בכל סריקה (5 דק') כל מניה נטענת ברמות היום (שיא יומי, טווח פתיחה, VWAP, ATR של 5 דק', סגירה קודמת, נפח יומי רגיל) — כולל "זזות היום" מכל השוק.
- כל דקה: פריצה מתחילה = שיא יומי חדש (+0.1%) אחרי 15 הדקות הראשונות, עלייה של 2%+ ביום, מעל VWAP, ונפח יחסי לשעה הזו ≥ פי 1.5. סטופ מתחת ל-VWAP/הרמה (0.5%–3%), יעד 2R, ציון איכות.
- התראה מיידית (פעם אחת לכל רמה), אזור "⚡ פריצות עכשיו" באפליקציה עם התנועה מאז הזיהוי, ומעקב חי (מצב radar: כניסה בנר הבא, יציאה בסטופ/יעד/סגירה, אחרי עלויות).
- בדיקות: 190 עוברות; 17/17 דפדפן.

## שלב 19 — תיק "פריצות בלבד"
- פריצות הרדאר מדורגות A/B. A = ציון 70+, נפח פי 2+, לא ב-90 הדקות האחרונות. התראה נשלחת רק על A.
- תיק "פריצות בלבד" (מ-7/12/2026): נכנס רק לפריצות A, סיכון קבוע ₪100 לעסקה (0.5% מ-₪20,000), יציאה בסטופ/יעד/סגירה. יום בלי פריצה A = יום בלי מסחר.
- מחושב מהמעקב החי (אחרי עלויות): רווח/הפסד מצטבר, הצלחה, ימים ירוקים/אדומים, ימים בלי מסחר, ופירוט יומי. מוצג בראש מסך האותות.
- בדיקות: 192 עוברות; 17/17 דפדפן.

## שלב 20 — תיק מומנטום חודשי
- `tradinglab/momentum.py`: דירוג כל השוק הנזיל לפי תשואת 12 חודשים בלי החודש האחרון ÷ תנודתיות 6 חודשים; 20 המובילות במשקל שווה; החלפה פעם בחודש; עלות 0.2% לסיבוב; מעקב יומי מול SPY וירידה מקסימלית. אותו כלל שנבדק ב-experiments/xs_momentum.py.
- באפליקציה: בראש לשונית "מניות" — ביצועי התיק מול S&P 500 ומה הוא מחזיק.
- בדיקות: 194 עוברות; 17/17 דפדפן.

## שלב 21 — כיול הרדאר על 60 ימים אמיתיים (נרות 5 דקות, 600 מניות)
- כניסה בנר הבא: פריצות A ‎−0.16R, תיק ‎−₪7,839 ב-59 ימים. אחרי השעתיים הראשונות ‎−0.45R.
- כניסה **עם** הפריצה (הוראה ממתינה מעל השיא): כל הפריצות ‎−0.11R; 5–30 דק' ‎−0.03R (מ-‎−0.10).
- הטוב ביותר: שעתיים ראשונות + עוצמה יחסית (SPY מתחת ל-VWAP) + סטופ 1.5 ATR + יעד 2R: ‎+0.12R, 45% הצלחה, ‎+₪5,875 ב-59 ימים — אבל חצי ראשון ‎+0.36R, חצי שני ‎−0.14R (תלוי מצב שוק). אחד מ-~30 גרסאות → השערה למעקב חי.
- עודכן ברדאר החי: A = שעתיים ראשונות + עוצמה יחסית; סטופ 1.5 ATR מתחת לרמה (תקרה 6%); מעקב מהמחיר בזמן הפריצה.
- בדיקות: 194 עוברות.

## שלב 22 — ממשק פשוט, גודל פוזיציה, בדיקת דקה
- ממשק חדש: "היום" (מה עושים עכשיו + שני התיקים + השוק בשורה), "פריצות", "מומנטום", "עוד" (כל השאר).
- גודל פוזיציה: מניות כך שפגיעה בסטופ = עד ₪100, ועד ₪5,000 לעסקה; בהתראות ובמסכים.
- בדיקת הרדאר על נרות **דקה** (19 ימים אחרונים, 300 מניות, run 47564615747): כלל A החי ‎−0.38R (n=71, 28% הצלחה, ‎−₪2,691), כל השבועות שליליים; כל הפריצות ‎−0.27R. תואם את החצי השני (השלילי) של בדיקת ה-5 דקות. מסקנה: הרדאר נשאר במעקב וירטואלי בלבד, עם אזהרה בכרטיס.
- בדיקת שעה על שנתיים: לא אמינה ברזולוציה הזו (לא ידוע אם השפל בנר הכניסה קרה לפני או אחרי הפריצה).

## שלב 23 — "יום פריצות"
- בדיקה סיבתית (run 47568030175): בכל כניסה נבדקות רק פריצות של אותו יום שכבר **נסגרו**. אחרי פריצה מוצלחת: ‎+0.46R, 56% הצלחה, n=102, חיובי בשני החצאים (‎+0.66 / ‎+0.29). אחרי כישלון ‎−0.06R; הראשונה ביום ‎−0.09R. בין ימים — אין המשכיות.
- פריצה A = שעתיים ראשונות + הפריצה האחרונה שנסגרה היום הייתה רווחית. עוצמה יחסית מול SPY נרשמת אבל כבר לא נדרשת (לא החזיקה בנרות דקה).
- מעקב שומר שעת יציאה; האפליקציה מסבירה את הכלל במילים פשוטות.
- בדיקות: 196 עוברות.

## Stage 24 — forecasts layer, clearer alerts, bigger risk per trade (2026-12-06)
- Momentum: frozen-price takeover targets (OGN, SLAB…) were topping the vol-adjusted ranking. Now excluded
  (6-month vol < 15% or 1-month vol < 8% annualized); book restarts under RULE 2. 10y test: 33.6%/yr vs 34.0% before.
- Analyst forecasts (nasdaq.com, free): consensus, price target, EPS revisions, estimate momentum, last 4 surprises.
  Shown on stock pages, buy cards, momentum rows, alerts; tags recorded with every live signal (`f:*`).
  Earnings-drift test (17,236 reports, 3y, excess vs SPY, net): no robust edge -> WEIGHTS stay empty.
- Alerts: 4 plain lines, urgent priority, one per stock per day, tap/button opens the same stock in the app,
  exit alerts in ILS, breakouts line in the daily summary, `demo-signal` control action (real stock, labeled).
- Exit variants on the live A-rule (59 sessions): T2 +0.46R, half at 2R + 2-ATR trail +0.50R, T3/T4/trail no better.
  More money per trade therefore comes only from size: RISK_ILS 100 -> 500, position cap 5,000 -> 20,000 (owner).

## Stage 25 — non-momentum families tested (2026-12-07)
Real data, net of costs. None adopted:
- Weekly reversal (buy 20 worst S&P weekly losers in uptrend): CAGR +3.3%, maxDD -45% (SPY +14.2%, -32%). With SPY regime: -1.1%.
- Low volatility (30 calmest S&P, monthly): +9.5%, maxDD -17% (SPY +14.1%, -24%), Sharpe 0.79 < 0.93. Defensive only.
- Turn of month on SPY: +2.7% with 14% time in market, Sharpe 0.42, 2nd half +0.8%.
- Gap-up fade (short) -0.24R (604 trades); gap-down bounce (long) -0.24R (493 trades), both halves negative.
Plus earlier: 24 per-stock classic strategies (mean reversion, RSI2, Bollinger, IBS, ORB, VWAP, gaps…) negative/inconclusive,
post-earnings drift none. What survives is momentum-type (monthly cross-section, breakout days).

## Stage 26 — combined long-term book (2026-12-07)
experiments/combo.py (10y, whole liquid market, net): MOM +21.9% (DD -40%), LOWVOL +10.4% (-21%), SPY +14.6% (-24%),
50/50 MOM+LOWVOL +17.4% (-20%, worst 12m -10%), 1/3 with SPY +16.6% (-20%), risk parity +15.8% (-21.5%),
one multi-factor score +6.0% (rejected), trend switch +13.9% (-40%, rejected). Monthly correlation MOM/LOWVOL +0.39.
Live: tradinglab/combined.py — 50% momentum top 20 + 50% 30 calmest S&P 500, monthly, paper 20,000 ILS
(lab/combined_book.json, site data/combined.json, app tab "תיקים"). Momentum-only book stays for comparison.

## Stage 27 — first live week review (2026-12-08)
Live tracking (~3,000 signals): day strategies 1,468 closed -0.26% avg (27% win) -> 8 of 10 already auto-disabled;
swing open avg -0.40% (trend rules worst, IBS/RSI2 slightly positive); surges 0/9; radar day 1: 16 B, no A.
Auto-disable now also counts swing signals >= 5 days old (marked to market), not only finished ones.
Breakout-day rule: experiments/radar_dayon.py (58 sessions, 1,493 breakouts, 2R): ALL -0.063R, LAST +0.290R x75,
ANY +0.246R x196 (halves +0.39/+0.21), TWO +0.32R x33, MAJ unstable, NOLOSS -0.07R. Live rule -> ANY (2.2x total).
Penny filter ($2) changed nothing in the A set.
Phone alerts limited to actionable kinds (A buy/exit, briefs, summary, own watchlist, failures).

## Stage 28 — trading robot (2026-12-08)
tradinglab/robot.py: a paper account (20,000 ILS) that executes A breakouts by itself inside Cloud.watch (every minute):
buy at the break (+$0.02), stop/2R target, sell 5 min before the close, never overnight; max 4 entries a day,
one per stock; halts for the day after -1,000 ILS; obeys the KILL_SWITCH; commission $0.005/share (min $1).
Phone: "🤖 הרובוט קנה …" and its real fills on exit (replaces the record-based exit alerts). Daily summary line.
State lab/robot.json -> site data/robot.json -> app "רובוט המסחר" card on Today and a note on each signal card.
Not connected to any broker (no real account, no real money).

## Stage 29 — Tel Aviv catch-up + self-managing layer (2026-12-08)
experiments/tase_daily.py (5y, 13 Israeli dual listings, 9,419 obs): Tel Aviv open vs the price implied by last night's
New York close x ratio x USD/ILS. Monotonic: opens >=1% below implied -> open->close avg +0.32..+0.57% (58-63% up);
>=1% above -> -0.38..-0.76%. Trade |gap|>=1% both sides: +0.31% net per trade, 56% win, n=4,150, halves +0.37/+0.26.
Long only: +0.26% (2nd half +0.12%). Intraday Tel Aviv data from Yahoo only covers 16:30-17:25, so the test is daily.
Live: tradinglab/tase.py — morning plan ~09:20 IL (phone: "buy below ₪X"), evening scoring after 17:40 IL (paper,
₪10,000 per trade), app card. tradinglab/manager.py — daily Bayesian grading of each engine vs its backtest;
size multiplier 0.5..1.5 after 10 live trades; pause when >=30 trades and significantly negative; robot/Tel Aviv obey it.

---

## Health check and fixes (2026-12-11/12)

- Tel Aviv live alerts: Yahoo intraday bars were cut to NYSE hours, so the Tel Aviv robot saw the "open" at 16:30 Israel time and alerted late on the wrong stocks. Fixed (also daily .TA bars on US holidays).
- Watchdog: GitHub ran the half-hourly cron ~2x a day. The live loop now dispatches it every 30 min (cron kept as a backup); the weekly research is also dispatched from the loop on weekends if GitHub skipped it.
- ROKU (no longer listed) removed; paper books drop a symbol after 48 runs with no data unless held or pending.
- Day scan: top 250 by dollar volume (was 120) + up to 80 whole-market movers; 281 symbols fetch in ~70 s on the runner.
- Alerts log records whether the phone really got each alert (`phone_error` on failure).
- No paper daily summary on weekends/holidays.
- 2026-12-13 (owner's choices): Tel Aviv trades get a fixed ₪3,000 each (less only if cash is short), Tel Aviv may use the
  whole free cash; New York breakouts are tracking-only (no paper money) until the record turns positive — alerts and the
  radar record continue; trades whose fees would eat >25% of their risk are skipped; the app shows one results table per
  day (New York / Tel Aviv / total) and splits Tel Aviv results into "in the account" vs "tracking only"; the morning
  Tel Aviv plan also shows the short level; evening scoring uses the same 1–15% gap window as the live check.
- 2026-12-13: AI review desk (tradinglab/agents.py), TradingAgents style, SHADOW MODE: 4 analysts (technical, news,
  fundamentals, market) -> bull/bear -> judge on Google Gemini (owner's free GEMINI_API_KEY secret), reviews each Tel Aviv
  trade and US A breakout (+ best 6 B) once, only with facts known at signal time; writes approve/reject to
  lab/agents.json and later the real paper result; changes no trade. Cap 150 calls/day. App card compares approved vs
  rejected. Dry run on 11.12 (Tel Aviv): it works; the record needs weeks before it means anything.
- 2026-12-13: weekly phone summary on the last trading day of each week (account by market, value, New York breakouts
  tracked, AI desk approved vs rejected); the daily summary also says how many signals the AI desk approved/rejected.
  New York radar check (144 closed signals, 7–11.12): holding to the close instead of the stop changes nothing
  (-0.28% vs -0.31% a trade); signals 2–4 h after the open were worst (2 of 29), after 4 h 10 of 16 — too few to act on.
- 2026-12-13: experiments/tase_exits.py (5-minute bars, 205 Tel Aviv signals, 15.9–11.12, liquid names, 0.2% cost):
  open->close -0.17% a trade (45% in profit; first half -0.53%, second +0.14%), daily open/close the same (-0.19%);
  take profit at half the gap +0.06% (76% in profit, both halves positive); stops make it worse. The recent 3 months
  are weaker than the 5-year study. The half-gap exit is now recorded next to each real trade (shadow only).

## 2026-12-13: AI desk — 2 more analysts + Tel Aviv machine learning (shadow only)
- New analysts: **risk** (move vs normal volatility, liquidity, stop, earnings close by) and **track record** (how the
  same setup did before on this stock and overall; told that small samples prove little). 9 model calls per signal;
  B breakouts reviewed per day cut 6 -> 4 to stay inside the free Gemini cap (150/day).
- `tradinglab/ml_tase.py`: logistic regression on every past day the Tel Aviv rule fired (~5 years of daily data),
  11 features known at the open. Walk-forward by quarter (train only on the past). Retrains weekly inside the agents run.
- First real result (experiments/ml_tase_wf.py, run 13.12): 2,268 signals 12.2021-12.2026; tested on 1,903 it never saw
  (2023Q1-2026Q4): AUC 0.546, top half +0.12%/trade vs bottom half -0.08%, top beat bottom in 12 of 16 quarters, but
  not in 2026Q4. Below the 0.55 bar -> NOT active: the judge gets it labelled "weak hint only".
- agents.json now carries `ml` (the honest test numbers) and per-review `ml.prob`; the summary keeps a separate record of
  the model alone (ml_high / ml_low) so it can be judged on live signals too. Nothing changes a trade.

## 2026-12-13: New York ML from a radar replay (shadow only)
- Live record has ~150 closed radar signals: too few. `tradinglab/ml_us.py` replays the LIVE radar rules on 5-minute
  bars of the ~540 most liquid US stocks (Yahoo keeps 60 days) and keeps every replayed breakout in
  lab/ml_us_rows.json, so the set grows each week. Retrain weekly inside the agents run, only while New York is closed.
- First run (experiments/ml_us_wf.py, 13.12): 1,854 breakouts over 59 sessions (21.9-11.12), average -0.15R, 36% win.
  Walk-forward by week on 1,287 unseen: AUC 0.547, top half -0.15R vs bottom half -0.32R, top beat bottom 5 of 7 weeks.
  Even the top half loses -> NOT active; the judge gets it as a weak hint for US signals.
- Longer free history needs a free Alpaca data account (5-minute bars since 2016, 200 calls/min, last 15 minutes
  excluded) = owner's signup + key. Not done.
- Alpaca back-fill (prepared 13.12, owner said yes): `tradinglab/data/alpaca.py` is a READ-ONLY market-data client
  (data.alpaca.markets, GET bars only; no order code; falls back to the free IEX feed if SIP history is refused).
  `python -m tradinglab cloud ml-train` (kicked by live.sh every 30 min, only weekends / 21:00-07:00 UTC, max ~40 min)
  replays the radar one quarter at a time back to 2016 into lab/ml_us/rows-YYYYQn.json.gz and retrains when the archive
  grows by half. Turns on by itself once the secrets ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY exist.
  Note: the symbol list is today's liquid stocks, so old years miss delisted names (survivorship bias).

## 2026-12-13 night: AI v2 (shadow only)
- ml.py: boosted decision stumps (gbm_fit) next to logistic regression. Each market tests both walk-forward and keeps
  the one that sorted unseen trades better (share of periods top half > bottom half, then the gap between halves).
- Tel Aviv features added: gap / the stock's normal drift from New York (gap_z), that drift, 5-day moves in both
  markets, the stock's last 8 signals. Real data (2,268 signals, 1,903 unseen): logistic AUC 0.543, top +0.15% vs
  bottom -0.11%, 9/16 quarters; boosted AUC 0.538, top +0.19% vs bottom -0.14%, 13/16 quarters -> boosted is used.
  Still under the AUC 0.55 bar: weak hint only.
- New York (1,854 replayed breakouts, 7 test weeks): logistic 5/7 weeks, boosted 6/7; both halves lose. Weak hint.
- Agents: per-analyst scoreboard (bull right when the trade made money, bear when it did not), shown to the judge once
  an analyst has 10+ calls with a result; desk memory: the history analyst sees the desk's last 5 calls on the same
  stock and whether they were right. App shows "who was right more".

## 2026-12-13 night: one more AI layer — regime test + meta-judge (shadow only)
- `tradinglab/ml_regime.py`: 6 market regimes known before the Tel Aviv open (VIX <15 / 15-22 / >22 x SPY above/below
  its 50-day). Real test (experiments/ml_regime_wf.py, 2,265 signals, 16 quarters walk-forward): FAILED. In hindsight
  "fear + falling" looks bad (-0.25%/trade over 419), but scores from past quarters picked the better half in only
  2 of 16 quarters, and skipping low-scored regimes would have cut the average (+0.001% vs +0.023%). So the judge does
  NOT get it (only a regime that passes its test is shown); the regime is still recorded on each review.
- agents.stacker = meta-judge: a small logistic model from every voice (6 analysts, judge, ML, regime) to the real
  result; trains on the oldest 70% of reviews with a result and checks the newest 30%; waits for 60 results.
  Writes doc["meta"] and per-review meta_prob (shadow). App shows its status.

## 2026-12-13 night: purchasing agent (owner's ask "סוכן אחראי רכש", shadow, paper money only)
- agents.buyer: after the judge, for Tel Aviv approvals only, one more Gemini call picks the size: skip / half / full
  (₪3,000, the robot's amount) / plus (1.5x). Hard limits in code whatever the model says: ₪6,000 per trade, ₪20,000 and
  5 buys per day; rejects and New York (tracking only) cost no call. No answer / cap reached -> rule by the judge's
  confidence, one step down if the risk analyst is bearish. Places nothing: writes review["buy"] and doc["purchasing"]
  (its paper P&L next to the robot's fixed ₪3,000 on the same signals). App shows both.

## 2026-12-13 night: Tel Aviv — what really helps (experiments/tase_improve.py, 2,268 signals 12.2021-12.2026, daily bars)
- Live rule (open -> close, 0.2% cost): -0.012%/trade, 51% win; 2022 and 2026 negative.
- Exits (take profit only, exact on daily bars): half the gap -0.049% (worse; the 60-day intraday +0.06% did not hold
  over 5 years); 75% +0.003%; the full gap (sell at the New York price, else the close) +0.025%.
- Bigger gaps are WORSE (min 3%: -0.245%/trade): big gaps are news, not mispricing. ICL (635 signals) and Tower are
  the weakest stocks.
- Improved rule = skip gaps >= 6% + skip stocks whose own earlier record is negative + sell at the New York price:
  +0.130%/trade over 1,241 trades; every year positive except 2026 (-0.059% vs -0.130% for the live rule). Parts were
  picked after seeing the data; the honest yearly walk-forward selection gave +0.085%/trade (1,034 trades) vs +0.023%.
- Built as SHADOW only: each Tel Aviv trade records full_gap_pct and improved_ok (tase.bad_stocks from lab/ml_tase.json,
  stocks with >= 20 signals and a negative average); summary improved_* ; app line under the Tel Aviv card. The robot
  is unchanged until the owner chooses.
- New York: day breakouts lose in every test (5m, 1m, replay). Only the monthly long-term book (momentum + calm stocks)
  passed 10-year tests (+17.4%/yr vs SPY +14.6%, smaller drawdown); live since 7.12: -5.4% vs SPY -3.1% (one week).
- 13.12 owner said yes: from Tel Aviv day 2026-12-14 (tase.IMPROVED_SINCE) the robot TRADES the improved rule (paper):
  gaps 1%-6% only, stocks with a negative own record marked skip in the plan (tase.mark_bad), sell when the price
  reaches the New York price (live: first 5-minute bar that touches it; evening: the day's high/low), else the close.
  close_pct keeps the old exit for comparison. Morning and live alerts say so. Days before 14.12 keep the old rule.

## 2026-12-14 night research (owner: "keep working until morning, find a way to make more")
All real data, 0.2% round-trip cost unless said. Scripts in experiments/ (branch exp/intraday, exp/more-pairs).
- Tel Aviv edge by quarter (tase_decay.py, improved rule): strong 2023, weak 2024Q3-Q4, 2025Q2, 2026Q2 (-0.33%) and
  2026Q3 (-0.12%), 2026Q4 +0.05%. It comes and goes.
- Stock filter from the RECENT record (tase_rolling.py; last N signals, earlier days only): last 20 +0.222%/trade,
  last 60 +0.182%, last 100 +0.175% - all positive in every year incl. 2026 (+0.22 / +0.11 / +0.11) vs the whole-history
  record +0.130% (2026 -0.059%). Live now uses the last 60 (middle choice, not the best one) via
  ml_tase stocks[...].recent_avg_pct -> tase.bad_stocks.
- More dual-listed pairs (tase_more_pairs.py): most .TA tickers have no Yahoo data or are too thin; Formula Systems
  (FORTY) 149 signals +0.077%, both halves positive -> added to PAIRS. (Perion strong: +0.75%, already in.)
- Intraday Tel Aviv vs the LIVE New York quote (tase_intraday.py, 58 days): mid-day vs pre-market -0.10%..-0.23%/trade,
  at the New York open -0.16%..-0.23%. No.
- Waiting 5/15/30 min before entering (tase_entry_time.py, 58 days): worse every time (-0.42/-0.51/-0.60 vs -0.23 at
  the open). Note: the last 58 days lose even at the open (-0.23%, 132 trades).
- New York first 15 min -> Tel Aviv last half hour (tase_leadlag.py, 30 big stocks): gross ~0, net -0.21%. No.
- Overnight-only index holding (overnight.py, 10y): only with a 0.02% cost (+5.6% SPY .. +11.8% IWM a year, less than
  buy-and-hold except IWM); at a normal 0.10% it loses heavily. Not for this account.
- Honest window choice (tase_sizing.py): each year picking the record window from the years before chose 20 every
  year -> +0.216%/trade (1,179 trades), positive every year. Live switched from the last 60 to the last 20 signals.
- Sizing by record (1.5x strong / 0.5x weak): +0.187% vs +0.170% per shekel, worse in 2024-25 -> not adopted.
- Strategy on/off switch on its own last N trades (tase_switch.py): mixed by N (+0.15..+0.25%), not stable -> not adopted.

## 2026-12-14: per-trade risk manager (owner's ask) + bigger-return round
- agents.risk_manager (rules, no model call) after the purchasing agent, shadow: protective stop = 2x the stock's 20-day
  daily move (2%-8%); size so the stop costs <= 1% of the ₪20,000 account; <= 3% of the account at risk per day;
  no new buys after the day's trades are down 2%; <= half the account per stock. review["risk_plan"],
  purchasing.after_risk_*; app lines. Differs from the risk ANALYST (an opinion the judge weighs).
- Bigger returns (experiments/big_returns.py, big_long.py): Tel Aviv with the whole account each day, max half per
  stock: CAGR +24.1%, worst drop -13.0%, worst month -9.7%, 2 losing months in a row at most, both halves +24%;
  buys only: +20.1%, -15.8%. ₪3,000 per trade (today): +7.8%. TQQQ above its 200-day: +30.7% but -56.6% worst drop;
  TQQQ always +38.0% / -81.7%. Caveats: parts of the Tel Aviv rule were chosen on the same 5 years; the 5-minute
  data of the last 58 days was weaker than the daily data.
- 14.12 owner said yes: from Tel Aviv day 2026-12-14 (tase.WHOLE_ACCOUNT_SINCE) the robot uses the whole account each
  day, split equally over the day's trades, at most half the account per stock (tase.day_size). Risk manager (shadow)
  loosened to match: 2% of the account per trade, 5% per day, 3% daily loss stop.

## 14.12 – מנהל הסיכונים עוצר באמת את רובוט תל אביב (נייר בלבד)
- בעל הבית: "שיעצור באמת". מיום 14.12 (`tase.RISK_SINCE`) הכללים פועלים, לא רק נרשמים:
  - סטופ מגן לכל עסקה: פי 2 מהתנועה היומית הרגילה של המניה (20 ימים), בין 2% ל-8% מהכניסה. נבדק על נרות 5 דקות; אם באותו נר גם היעד וגם הסטופ נגעו, נחשב סטופ (פסימי).
  - גודל: עסקה אחת לא מפסידה יותר מ-2% מהחשבון בסטופ (`risk_size`). עם סטופ 8% זה ₪5,000 מתוך ₪20,000.
  - עצירה יומית: אם כל עסקאות היום יחד בהפסד 2% מהחשבון, כל מה שעוד פתוח נסגר באותו נר (`exit_reason=day_stop`).
  - בערב `evaluate` לוקח את היציאה מהרישום של נרות 5 הדקות (live). בלי רישום כזה, נמוך/גבוה יומי שעבר את הסטופ נחשב סטופ.
- לא נבדק לאחור על 5 שנים (אין נרות 5 דקות לשם). זה ביטוח נגד יום רע, לא שיפור רווח מוכח.

## 14.12 – עוד 4 סוכנים לתל אביב, רק רושמים (`tradinglab/desk.py`, `lab/desk.json`, כרטיס "עוד סוכנים בתל אביב")
- מצב שוק (בבוקר, כללים): VIX וה-S&P של אתמול → רגוע / עצבני / פאניקה. בונה רישום אם ימים עצבניים גרועים יותר.
- פיזור (במהלך היום, כללים): כמה מכסף היום באותו סקטור ובאותו כיוון; מסמן מעל 60% בסקטור אחד ואומר כמה היה מוריד.
- ניהול עסקה (בערב, כללים): משחזר על נרות 5 דקות שתי דרכים אחרות: סטופ לנקודת הכניסה אחרי +1%, ושמירת חצי מהרווח אחרי +1%. משווה לרובוט.
- סיכום ולקח יומי (בערב, קריאה אחת ל-Gemini ביום, כללים אם אין מפתח).
- אף אחד מהם לא משנה עסקה. אחרי כמה שבועות הרישום יראה אם כדאי להפעיל מישהו מהם.

## 14.12 – כיוונון כל הפרמטרים של תל אביב, רק מה שמחזיק מחוץ לכיוונון (`experiments/tase_params.py`, ענף exp/params)
- שיטה: 5 שנים יומי (3,106 סיגנלים 12.2021–12.2026). כל שנה 2023–2026 נבחרה ההגדרה הכי טובה על השנים שלפניה בלבד, ונבדקה על אותה שנה.
- פער מינימלי 0.75% ומקסימלי 4% (במקום 1%–6%): נבחר בכל אחת מ-4 השנים. מחוץ לכיוונון 2023–2026: סכום +155% מול +124% לרובוט הנוכחי. 2026 חלשה בשניהם (-29% מול -14% סכום, כמעט אפס לעסקה).
- סטופ מגן פי 3 מהתנועה הרגילה (במקום פי 2): טוב יותר ב-3 מ-4 השנים (2026: -15% מול -29%). בלי סטופ בכלל יצא עוד יותר טוב (+215%), אבל בעל הבית ביקש סטופ אמיתי; הסטופ מתומחר פסימי על נרות יומיים.
- חלון 20 עסקאות לעבר של מניה וסף 0: נשארו (הכי טובים או קרובים).
- גודל: 2% סיכון לעסקה ו-2% עצירה יומית נשארו כמו שביקש. 3% לעסקה היה נותן בערך 17% בשנה במקום 13%, עם ירידה מקסימלית 15% במקום 14%.
- חל מ-15.12 (`tase.TUNED_SINCE`), כדי לא לשנות את היום שכבר רץ.

## 14.12 – עצמאות לסוכנים (`tradinglab/authority.py`, `lab/authority.json`)
- כל סוכן מתחיל כיועץ. אחרי 30 עסקאות עם תוצאה, אם ב-30 האחרונות הוא טוב מהכלל הרגיל של הרובוט ב-0.05% לעסקה לפחות (והתוצאה שלו חיובית), הוא מקבל סמכות לבד מהיום שאחרי. אם הוא יורד מתחת לרובוט, הוא מאבד אותה לבד.
- סוכני ה-AI (שופט + רכש + סיכונים): נמדדים רק על מה שקרה אחרי ההחלטה שלהם (הרובוט כבר נכנס בפתיחה). עם סמכות הם קובעים את הגודל מהנר של 5 דקות שאחרי ההחלטה (0 עד פי 1.5).
- מנהל העסקה (סטופ לנקודת הכניסה / שמירת חצי רווח): נמדד מול הכלל הרגיל על אותן עסקאות; רק אחד יכול להחזיק סמכות.
- כל מגבלות הסיכון נשארות תמיד. התראה לטלפון כשסוכן מקבל או מאבד סמכות. כסף וירטואלי בלבד.
- פרומפטים מקצועיים לאנליסטים: תפקיד, רשימת בדיקה וכלל לביטחון.

## 14.12 – מחקר על כל הבורסה והגדלת עסקה מצליחה (ענף exp/params) – שום דבר לא נוסף לרובוט
- עלויות: כלל הפער של תל אביב ‎+0.13% לעסקה בעלות 0.2%, כמעט אפס ב-0.3%, הפסד ב-0.4%. רק קניות קצת יותר יציב.
- כל תל אביב (101 מניות מת"א 35/125, ויקיפדיה + Yahoo): מומנטום חודשי, בחירה שנה אחרי שנה: ‎+16.7% בשנה, ירידה ‎-38.6%; מדד ת"א 125 החזקה: ‎+17%, ‎-34%. קנייה אחרי ירידה חדה: הפסד.
- הגדלת עסקה מצליחה (פריצה + שלישים + סטופ עולה), בחירה שנה אחרי שנה: תל אביב ‎-8.2% בשנה (ירידה ‎-41%), ארה"ב (S&P 500, בלי עסקאות לפני הכניסה למדד) ‎-1.1% (‎-20.8%). 12%-16% עסקאות מרוויחות, הפסד ממוצע ‎-1% עד ‎-1.5% מהיחידה.
- הטיית שורדים: רק רשימות של היום, כך שהעבר נראה טוב מדי.
- רשימת סקרינר של Yahoo עם cookie/crumb נחסמה (לא לנסות שוב).

## 14.12 – 13 סוכנים, הדמיה, גרף לכל עסקה, סוכן חדשות (בהשראת פרסומת ששמיר שלח)
- `desk.ROSTER`: 13 תפקידים מוצגים באפליקציה (סורק גרפים, חדשות, דוחות, שוק, סיכון, היסטוריה, ויכוח, שופט, רכש ותקציב, מנהל סיכונים, מכונת הדמיה, מתזמן כניסה ויציאה, ביצוע וסיכום).
- מכונת הדמיה: לכל עסקת תל אביב כשהיא נפתחת, 5,000 מסלולים מתנועות 5 דקות של המניה ב-20 הימים האחרונים (בלי כיוון): סיכוי ליעד קודם / סטופ קודם / אף אחד. בערב נרשם מה קרה בפועל, וכך בודקים אם ההדמיה כנה.
- גרף לכל עסקה פתוחה באפליקציה: מחירי היום עם קווי כניסה, יעד וסטופ (`spark` בשורת live).
- סוכן חדשות לפני הפתיחה (`desk.news_scan`): כותרות חדשות, דגלי סיכון ודוח קרוב לכל מניה בתוכנית. רק רושם.
- מתזמן כניסה: כמה היה יוצא בכניסה ב-10:05 או 10:15 במקום בפתיחה. רק רושם.

## 14.12 – סוכן כניסה על נרות של דקה (`tradinglab/entry.py`, `experiments/entry_1m.py`)
- Yahoo נותן נרות של דקה רק ל-~21 ימי מסחר אחרונים: 106 סיגנלים (17.11–11.12), פער 0.75%–4%, יציאה כמו הרובוט.
- כניסה בנר הראשון (הפתיחה) ניצחה כל כלל אחר בשני חצאי התקופה: המתנה של 1–30 דקות, המתנה לנר אחד או שניים בכיוון, או לימיט 0.3%/0.5% רחוק יותר. עלות 0.2%: פתיחה ‎-0.13% בחצי הראשון, ‎+0.44% בשני; כל השאר נמוכים יותר.
- הסוכן ממליץ "להיכנס בנר הראשון" (שורה בהתראה לטלפון), ורושם כל ערב מה כל כלל היה עושה על העסקאות של היום.
- נרות של דקה של כל הזוגות נשמרים כל ערב ב-lab/bars_1m, כך שהבדיקה גדלה. כלל יקבל את הכניסה של הרובוט רק אם ינצח את הפתיחה על מספיק עסקאות חדשות.

## 14.12 — ידע של 30 שנה + חשיבה עצמאית לסוכנים
- tradinglab/playbook.py: 12 כללי מסחר ותיקים (לחתוך הפסד מהר, לא להוסיף לעסקה מפסידה, לכבד את מגמת השוק, לא לסחור נגד חדשות גדולות ביום שלהן וכו') נכנסים לפרומפט של השופט.
- סקירה עצמית שבועית: פעם בשבוע, אם יש לפחות 10 החלטות עם תוצאה, השופט כותב עד 5 לקחים מהעסקאות שלו, והם נכנסים לפרומפט של השבוע הבא (lab/agents_notes.json). קריאה אחת ל-Gemini בשבוע.

## 14.12 — מומנטום בפתיחה בניו יורק (כסף וירטואלי) + דוח "תזוזות היום"
- tradinglab/opening.py: לפי המדריך ששמיר שלח. חשבון וירטואלי נפרד של ₪20,000. סורק לפני הפתיחה (15:00-16:29 שעון ישראל): מחיר $5-100, פער 3%+, 200 אלף מניות לפני הפתיחה, 5 הכי חזקות. 4 שיטות על נרות 5 דקות סגורים (פריצת 5 הדקות, פריצת שיא טרום מסחר, תיקון ראשון, חזרה מעל VWAP). נכנסים רק עם מחזור יחסי 2+, מעל VWAP, כש-SPY ו-QQQ מעל ה-VWAP שלהם והמניה חזקה מהנאסד"ק. סיכון 0.5% לעסקה, יעד פי 2, עד 3 פתוחות, יציאה עד 22:55.
- tradinglab/missed.py: אחרי כל סגירה (תל אביב וניו יורק) המניות שזזו הכי חזק, האם השיטות היו תופסות אותן ובכמה, ומבחן הוגן של כל האיתותים של היום.
- האפליקציה: עסקאות תל אביב שנסגרו (סטופ / עצירה יומית) מוצגות כסגורות עם שעת היציאה, לא כפתוחות.

## 14.12 — יציאה מוקדמת בתל אביב (VWAP) מ-15.12, בלי החזקה לילה בניו יורק
- experiments/early_exit.py על 59 ימי מסחר (נרות 5 דקות, עלות 0.2%): רובוט הפער בתל אביב 0.10%- לעסקה. יציאה בנר הראשון שנסגר בצד הלא נכון של ה-VWAP (אחרי 15 דקות): 0.00% לעסקה, והייתה טובה יותר בשני חצאי התקופה. יציאה אחרי 15/30/60 דקות בלי רווח, שבירת שפל הפתיחה וסטופ צמוד 1%: פחות טובות או לא יציבות. הופעל מ-15.12.
- ניו יורק (מומנטום בפתיחה, 81 איתותים): יציאה בסגירה 0.25%- לעסקה. החזקה לילה כש"הכיוון טוב" 0.58%- (גרוע יותר), ויציאות מוקדמות גרועות יותר. לא הופעל: נשארים עם יעד פי 2 ויציאה בסגירה.

## 14.12 — ביקורת חיצונית, שלב 1 (חשבון המומנטום בפתיחה)
- אין כניסה רטרואקטיבית: איתות נספר רק על הנר הסגור האחרון; זוהה עכשיו, נשלח עכשיו, ומתבצע במחיר הזמין עכשיו (הנר החדש ביותר + החלקה), לא ברמת הפריצה הישנה.
- לכל עסקה נשמרים signal_at / detected_at / order_at / fill_at / fill_price.
- תנאים מחייבים: מחזור יחסי (5 ימים קודמים לפחות), SPY ו-QQQ עדכניים (עד 10 דקות) ומעל VWAP; נתון חסר או ישן = אין כניסה. כל דחייה נרשמת ב-log.
- מגבלת השעתיים לפי זמן הביצוע; יציאות רק על נרות שמתחילים אחרי הביצוע; יום מקוצר נסגר לפי שעת הסגירה שלו.
- סיכון לעסקה כולל עמלות; עצירה יומית 2% לחשבון הזה; Kill Switch חוסם כניסות; פוזיציה שנשארה מיום קודם נסגרת בהרצה הבאה.
- missed.signals: בלי דרישה גורפת של 6 נרות; לכל שיטה מינימום משלה.

## 14.12 — ביקורת, שלבים 2 ו-4
- שלב 2: AlpacaProvider (tradinglab/data/providers.py) באותו ממשק כמו יאהו, כך שאפשר להחליף ספק בלי לשנות מנועים (build_chain(["yahoo", "alpaca"])). נדלק רק כשיש מפתחות. בסורק הפתיחה Alpaca משלים את מחזור טרום המסחר ומשווה מחיר מול יאהו.
- שלב 4: סמכות לסוכנים דורשת עכשיו גם רווח סמך: הגבול התחתון (95%, bootstrap) של היתרון ב-30 העסקאות האחרונות מעל 0; רק עסקאות מאז הגרסה הנוכחית של הסוכן (VERSION_SINCE); היתרון מחושב אחרי עלות הגודל הנוסף. מגבלות הסיכון מופעלות אחרי כל החלטה של סוכן ואינן חלק מהסמכות.

## 14.12 — opening momentum checked every 30 s
- Owner: "צריך לבדוק כל חצי דקה שלא יהיו איחורים". During the NY session `cloud opening` now runs every 30 s
  (OPENING_SEC) on its own, outside the 2-minute Tel Aviv block, so a closed 5-minute candle with a signal is
  acted on within ~30 s. Entries still only on closed candles. Takes effect when the next live run starts (the
  running loop keeps its old timing until then; not restarted mid-session).

## 14.12 — opening momentum: parallel account without the volume filter
- Owner: "עזוב את הנפח". A second virtual account (lab/opening_novol.json, ₪20,000) trades the same scanner list with
  every rule except the first-candle RVOL >= 2 gate, so the two can be compared on equal terms. The main account keeps
  the filter. Alerts carry "[בלי סינון נפח]". Shown on the opening card and in open positions.

## 14.12 — free Hugging Face minute data: quality check + out-of-sample tests
- Dataset syncster-data/historical-market-data (no account; "research and education only", source not named; data to
  23.10.2026). Prices match Yahoo within ±0.05%; a few files not split-adjusted before an old split (AAPL < 31.8.2020);
  volume not split-adjusted and its level changes between years; real pre-market volume; survivorship bias.
- tradinglab/data/hf_minute.py: research-only reader (pandas/pyarrow in research jobs only), split back-adjustment.
  Not used by the live robot.
- Opening momentum, 2,382 stocks, 2023-01..2026-08, live rules: 1,877 trades, -0.063R after 0.25% cost
  (CI95 -0.112..-0.013). orb5/gapgo about 0, pullback -0.26R. RVOL 1.5/2/3 nearly the same; pre-market volume filter
  no help. The +0.29R on 23 Yahoo trades (9-12.2026) did not hold.
- 12 engine intraday strategies, 98 stocks, 2024-01..2026-08: all negative in all five half-years.
- Experiments: exp/params experiments/hf_quality.py, hf_frd.py, hf_opening_oos.py, hf_day12_oos.py.

## 14.12 — the 12 day strategies: record only
- Owner: "לכבות, רישום בלבד". lab/config.json risk.day.max_trades_per_day = 0: the day paper book opens no new
  trades (open ones are still managed to their exit); scans and the signal track record keep running, so the
  strategies are still measured. Reason: all 12 lost in all five half-years of 2024-8.2026 (Hugging Face data).
  The robot (radar A breakouts, Tel Aviv) and the opening-momentum accounts are not affected.

## 14.12 — radar: breakouts without the volume rule, measured on their own
- Why: today's big risers (DDOG, CIEN, SNDK, CRWV, STX, WDC, NET...) were armed and made new highs, but every new
  high came with day volume under 1.5x normal for that time (experiments/radar_why.py), so the radar dropped them.
- Now: a breakout the volume rule rejects, in the first 2 hours, is recorded as "radar_nv" (grade N) with the same
  stop/target and followed on real bars; never traded by the robot, never counted for the "breakout day" rule.
  radar_book.json -> all_breakouts: every first-2-hour breakout (A, B, N) from 14.12, with the same sizing.
- Caution: in the 2024-8.2026 test the engine's high-of-day breakout lost -0.47R per trade; this is a measurement.
- Owner: "רק שיהיה נפח גדול": the N variant also needs >= $20M traded today so far (NV_MIN_DOLLARS).
- Out-of-sample 2024-8.2026, 150 day-universe names, 13,820 first breakouts (experiments/hf_radar_oos.py): the radar
  loses with or without its volume rule (0.25% cost: -0.24R with the rule, -0.22R without; gross already negative);
  every relative-volume band and every half-year negative.

## 14.12 – סיכון 3% לעסקה בתל אביב
- שמיר בחר 3% (במקום 2%) לעסקה. חל רק מ-15.12 (`tase.RISK_3_SINCE`), כך שעסקאות והיסטוריה של ימים קודמים לא משתנות. העצירה היומית נשארה 2%. חשבון וירטואלי בלבד.

## 14.12 – מדדי תל אביב (`tradinglab/ta_index.py`, `lab/tase_indices.json`)
- שמיר: "תכלול את מדדי תל אביב". ת"א 35 (TA35.TA), ת"א 125 (^TA125.TA), ת"א 90 (TA90.TA) מ-Yahoo, יומי, חינם, בלי הרשמה, 10 שנים אחורה. למדד הבנקים אין היסטוריה ב-Yahoo, אז "בנקים" = ממוצע התנועה של 5 הבנקים.
- מגמה (ת"א 125): עולה = מעל ממוצע 50 יום וממוצע 20 מעל ממוצע 50; יורדת = ההפך; אחרת צדדי.
- איפה זה מופיע: שורה בהודעת הבוקר (סגירה של אתמול), שורה בהודעת הערב של תל אביב ובדוח "תזוזות היום", כרטיס "📊 מדדי תל אביב" בכרטיס של תל אביב באפליקציה. כל יום נשמרת המגמה של הבוקר ליד התוכנית והעסקאות ב-tase.json, וב-summary.by_regime יש את העסקאות לפי מגמה.
- רישום בלבד: הרובוט לא משנה כלום לפי המגמה.
- בדיקה על 5 שנים (`experiments/tase_regime.py`, 1,858 עסקאות בכלל המכוונן, עלות 0.2%): מגמה יורדת ‎+0.20% לעסקה, צדדי ‎+0.10%, עולה ‎+0.09%. אבל זה לא יציב: ביורדת 2025 ‎-0.49%, בעולה 2024 ‎-0.08% ו-2026 ‎-0.16%. אחרי עלייה של 2%+ במדד ב-5 ימים: ‎-0.005% (504 עסקאות). אין סיבה מוכחת לשנות את הרובוט לפי המגמה; ממשיכים לרשום.
