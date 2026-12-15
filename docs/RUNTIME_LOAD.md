# Item 38: live loop run time and load (measured 15.12.2026)

Source: the job logs of the last 31 completed `live.yml` runs (09.12 to 15.12), read with
`python3 -I experiments/runtime_load.py <folder of logs>`. Read-only; nothing live was touched.

## Strategy scan in the US session (one per 5-minute bar, runs in the background)

| day | scans | median s | max s | scans over 280 s (miss the next bar) |
|-----|-------|----------|-------|--------------------------------------|
| 09.12 | 81 | 103 | 267 | 0 |
| 10.12 | 82 | 101 | 220 | 0 |
| 11.12 | 82 | 130 | 346 | 1 |
| 14.12 | 76 | 229 | 493 | 12 |

On 14.12 the scan took about twice as long, and 12 of 76 scans (16%) took over 280 s.
**Correction (after ChatGPT's review, 07:11):** a slow scan did NOT lose a bar. Counting the scheduled
5-minute bars of the session (14:30-20:55 UTC, 78 a day) against the bars a scan actually started in:
09.12, 10.12 and 11.12 missed 0; 14.12 missed 5 (14:35, 14:55, 15:30, 15:40, 15:55), and every one of
them falls in a restart (next section), not after a long scan. A slow scan only starts the next one later. Same day the 20-second watch list grew from about
50 to about 270 stocks, and several new parts were added to the loop (radar no-volume record,
opening momentum every 30 s, 15 gappers instead of 5). Which of these costs the most is not
measured yet. The 20-second watch itself kept its pace (about one line every 15 to 25 s).

## Swing scan (outside the session)

Median 582 s, p90 980 s, max 1248 s (n=102). Stable from day to day. Before the open it is
the main reason for the 9 to 15 minute silences seen around 14:05 UTC.

## Restarts during the session

6 of 31 runs were cancelled while running. On 14.12 the loop was cancelled and restarted
5 times between 14:39 and 15:52 UTC (the US session opens 14:30 UTC in December), so within its
first 82 minutes, and each restart cost one scanned bar (above), while code was
being changed on main. Each restart costs about 40 seconds to a minute and drops in-memory
state (pending scan, last watch time). The normal handoff between runs has a median gap of
41 s (max 1158 s, on 13.12, a weekend).

## Actions minutes

Measured earlier (last 1000 runs, 10 to 14.12): live uses about 1,600 to 2,100 minutes a day,
about 55,000 a month. Free on a public repository; a private repository on the free plan
includes 2,000 a month.

## Proposals (none applied; each needs Shamir's approval)

1. Do not restart the live loop during the US session; batch code changes for after the close.
2. Before merging the AI and strategy-lab branches, run the scan on a trial branch and record its
   time per stock; set a budget (for example p90 under 240 s) as a merge condition.
3. If the 270-stock list stays, split the scan (cheap filter first, full strategy set on the
   short list) or move the scan to 10-minute bars for the long tail.
