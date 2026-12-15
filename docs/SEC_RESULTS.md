# SEC filings: measured results (items 1-8 of the 41-item list)

Runs on `feat/knowledge-replay`: live latency 49401725013 (14.12.2026, 21:52-22:22 UTC, 30 minutes after the US close),
event study 49402725595 (pre-registered in `experiments/sec_event_study.py`). All numbers after the stated costs;
nothing here is profitable after Holm correction.

## 1, 8. Live ingestion, retries, gaps, latency
| Measure | Result |
|---|---|
| Feed polls / errors | 30 / 0 (one a minute) |
| New filings seen | 229 (Form 4: 69, 8-K: 27, 144: 26, 424B2: 24, 10-Q: 5 ...) |
| Feed answer time | median 0.2 s, 95% 4.1 s |
| Acceptance to first seen in the feed | median 54 s, 90% 79 s, max 181 s (includes up to 60 s of our own polling gap) |
| Acceptance to the company's submissions JSON (25 8-Ks) | all 25 found; median 155 s, max 211 s (upper bound: first check up to 2 minutes late) |
| History pass: requests / retries / failures | 1,173 / 0 / 2 (the two failures: Insider data sets for 2026 Q2 and Q3 are not published yet) |
| Coverage | 514 of 517 companies (no CIK for AES, KVUE, TECH); companyfacts 517 of 517 |

## 2-5. Filing types and history (entries 2023-01 to 2026-10)
| Type | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|
| earnings (8-K 2.02) | 2,039 | 2,090 | 2,107 | 1,728 |
| 10-Q | 1,464 | 1,488 | 1,510 | 1,109 |
| 10-K | 497 | 508 | 511 | 480 |
| material 8-K | 1,924 | 1,897 | 2,079 | 1,615 |
| offering (S-1/S-3/F-x, 424B1-5) | 44,289 | 56,891 | 64,015 | 66,998 |
| unregistered sale (8-K 3.02) | 41 | 56 | 73 | 77 |
| share count +5% (XBRL) | 20 | 34 | 25 | 28 |
| insider buy >= 100k USD / day | 274 | 203 | 309 | 105 (to Q1 only) |
| insider sell >= 1M USD / day | 2,825 | 3,821 | 3,211 | 910 (to Q1 only) |

The pre-registered 'offering' type is dominated by banks' structured-note prospectuses (424B2), so it measures almost
nothing about dilution. A narrower definition is a new test, to be registered separately.

## 6. Price reaction (stock minus SPY, from the first tradable open)
TEST = 2025-07 .. 2026-10. 95% week-block intervals.
| Type | n | jump before entry | 1 day | 5 days | 20 days |
|---|---|---|---|---|---|
| earnings | 2,777 | +0.07% [-0.16, +0.29] | +0.17% [-0.04, +0.40] | -0.14% [-0.79, +0.54] | -0.12% [-1.05, +0.69] |
| insider buy | 260 | +0.68% [+0.48, +0.87] | +0.39% [+0.16, +0.60] | +0.71% [+0.11, +1.31] | +0.16% [-0.73, +0.96] |
| insider sell | 2,600 | -0.01% | -0.08% [-0.15, -0.00] | -0.03% | +0.22% |
| material 8-K | 2,573 | +0.06% | -0.25% [-0.35, -0.15] | -0.31% [-0.63, -0.01] | -0.75% [-1.37, -0.15] |
| 10-Q | 2,035 | +0.10% | -0.12% | -0.55% [-1.14, +0.13] | -0.28% |
| share count +5% | 40 | -1.71% | +0.22% | -0.52% | +0.79% |
| unregistered sale | 115 | +1.74% [+0.74, +2.88] | -0.36% | -0.71% | +0.25% |

## 7. Net contribution against the same rule without SEC data (TEST, 0.25% round trip)
| Rule | Hold | n | Net per trade | Edge over baseline | Holm p (net / edge) |
|---|---|---|---|---|---|
| earnings gap >= 2%, follow it | 5 | 1,637 | -0.20% | +0.51% | 1.0 / 1.0 |
| earnings gap >= 2%, follow it | 20 | 1,615 | -0.62% | +0.60% | 1.0 / 1.0 |
| insider buy, long | 5 | 260 | +0.44% [-0.22, +1.04] | +0.63% [+0.12, +1.10] | 1.0 / 0.093 |
| insider buy, long | 20 | 260 | +0.24% | -0.49% | 1.0 / 1.0 |
| insider sell, short | 5 | 2,600 | -0.26% | +0.03% | 1.0 / 1.0 |
| unregistered sale, short | 5 | 115 | +0.16% | +0.80% | 1.0 / 1.0 |
| share count +5%, short | 5 | 40 | +0.25% | +0.52% | 1.0 / 1.0 |
| offering, short | 5 | 100,026 | -0.58% | -0.03% | 1.0 / 1.0 |

No rule passes. The closest is the insider-buy long for 5 days: positive edge in TEST with a raw p of 0.008, but not
after Holm (0.093), its net interval includes zero, and the 2026 Q2-Q3 insider data are missing. It is a lead for a
separate pre-registered test, not a result.
