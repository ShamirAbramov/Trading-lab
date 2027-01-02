# [DOT] Rank-overlap exploratory study (NOT full top100)

2025–2026, original archive adjusted price and source feed unknown. Only 9,283 of 49,300 selected symbol-days complete (18.83%), zero fully covered market days. No independent holdout. Regulated costs scenario, not execution evidence.

# Single-Factor Ablation [DOT]

Symbols: 22 / external rank map: True
Period: ['2025-01-01', '2026-12-18']
Coverage: {'calendar_sessions': 493, 'any_symbol_complete': 493, 'all_requested_symbols_complete': 300, 'partial_market_sessions': 193, 'symbol_session_quality': {'complete': 10628, 'rank_eligible': 9492, 'rank_eligible_complete': 9283, 'missing_data': 218, 'rank_expected': 49300, 'rank_not_observed': 39808}}

| TF | Entry | Exit | Arm | N / wins 3bp | Win % 3bp | PF 3bp | Net R 3bp | Return 3bp % | DD 3bp % | N / wins 10bp | Win % 10bp | PF 10bp | Net R 10bp | Delta R 10bp vs raw | Return 10bp % | DD 10bp % | Sample |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 15 | next_open | fixed | raw | 984/418 | 42.480 | 0.897 | -0.067 | -16.100 | 20.623 | 984/393 | 39.939 | 0.711 | -0.215 | 0.000 | -41.617 | 42.770 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | fixed | location | 830/303 | 36.506 | 0.697 | -0.187 | -31.868 | 32.840 | 822/274 | 33.333 | 0.523 | -0.365 | -0.150 | -49.675 | 50.198 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | fixed | rvol | 532/210 | 39.474 | 0.817 | -0.131 | -14.827 | 20.888 | 530/189 | 35.660 | 0.627 | -0.278 | -0.063 | -31.166 | 32.308 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | fixed | mtf_ema50 | 856/353 | 41.238 | 0.820 | -0.097 | -20.636 | 24.333 | 852/315 | 36.972 | 0.613 | -0.267 | -0.052 | -42.987 | 45.130 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | fixed | session | 973/413 | 42.446 | 0.878 | -0.066 | -18.669 | 21.349 | 972/386 | 39.712 | 0.698 | -0.213 | 0.002 | -42.714 | 43.355 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | fixed | trend_pullback | 278/100 | 35.971 | 0.641 | -0.188 | -13.612 | 14.544 | 277/87 | 31.408 | 0.456 | -0.380 | -0.165 | -22.979 | 23.025 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | fixed | mean_reversion | 330/126 | 38.182 | 0.834 | -0.120 | -6.487 | 7.431 | 329/115 | 34.954 | 0.591 | -0.344 | -0.129 | -17.859 | 18.158 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | active | raw | 984/421 | 42.785 | 0.879 | -0.059 | -17.270 | 21.905 | 984/371 | 37.703 | 0.686 | -0.205 | 0.000 | -41.929 | 42.905 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | active | location | 830/296 | 35.663 | 0.699 | -0.164 | -28.997 | 30.226 | 823/263 | 31.956 | 0.510 | -0.347 | -0.142 | -47.698 | 48.237 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | active | rvol | 532/210 | 39.474 | 0.799 | -0.124 | -15.212 | 19.084 | 530/186 | 35.094 | 0.600 | -0.271 | -0.066 | -31.482 | 31.943 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | active | mtf_ema50 | 856/344 | 40.187 | 0.782 | -0.098 | -23.188 | 26.757 | 852/302 | 35.446 | 0.589 | -0.262 | -0.056 | -42.786 | 44.871 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | active | session | 973/417 | 42.857 | 0.868 | -0.059 | -18.594 | 21.225 | 972/367 | 37.757 | 0.671 | -0.204 | 0.001 | -42.984 | 43.544 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | active | trend_pullback | 279/96 | 34.409 | 0.665 | -0.176 | -11.456 | 13.792 | 277/82 | 29.603 | 0.463 | -0.369 | -0.164 | -21.063 | 21.419 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_open | active | mean_reversion | 330/116 | 35.152 | 0.800 | -0.141 | -7.454 | 8.277 | 329/107 | 32.523 | 0.550 | -0.365 | -0.160 | -19.079 | 19.463 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_bar_break | fixed | raw | 633/260 | 41.074 | 0.849 | -0.103 | -11.653 | 14.545 | 633/225 | 35.545 | 0.621 | -0.272 | 0.000 | -30.131 | 31.185 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_bar_break | fixed | location | 303/121 | 39.934 | 0.751 | -0.130 | -8.596 | 10.579 | 303/100 | 33.003 | 0.518 | -0.308 | -0.036 | -18.846 | 19.896 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_bar_break | fixed | rvol | 130/51 | 39.231 | 0.801 | -0.088 | -2.927 | 6.682 | 130/43 | 33.077 | 0.555 | -0.234 | 0.038 | -7.733 | 9.831 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 15 | next_bar_break | fixed | mtf_ema50 | 362/155 | 42.818 | 0.860 | -0.073 | -5.983 | 9.538 | 362/128 | 35.359 | 0.617 | -0.250 | 0.022 | -17.946 | 19.242 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_bar_break | fixed | session | 510/209 | 40.980 | 0.889 | -0.078 | -6.851 | 8.850 | 509/182 | 35.756 | 0.644 | -0.250 | 0.022 | -23.179 | 24.415 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_bar_break | fixed | trend_pullback | 55/28 | 50.909 | 0.960 | 0.035 | -0.230 | 1.159 | 55/22 | 40.000 | 0.646 | -0.148 | 0.124 | -2.477 | 2.911 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 15 | next_bar_break | fixed | mean_reversion | 95/40 | 42.105 | 0.689 | -0.142 | -2.859 | 4.272 | 95/27 | 28.421 | 0.444 | -0.336 | -0.064 | -6.352 | 6.954 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 15 | next_bar_break | active | raw | 633/253 | 39.968 | 0.830 | -0.110 | -12.393 | 14.566 | 633/216 | 34.123 | 0.595 | -0.279 | 0.000 | -30.838 | 31.680 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_bar_break | active | location | 303/113 | 37.294 | 0.701 | -0.148 | -9.928 | 11.020 | 303/93 | 30.693 | 0.478 | -0.326 | -0.047 | -19.841 | 20.363 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_bar_break | active | rvol | 130/53 | 40.769 | 0.869 | -0.053 | -1.863 | 5.882 | 130/44 | 33.846 | 0.612 | -0.200 | 0.079 | -6.446 | 8.644 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 15 | next_bar_break | active | mtf_ema50 | 362/149 | 41.160 | 0.821 | -0.085 | -7.230 | 10.442 | 362/122 | 33.702 | 0.574 | -0.262 | 0.017 | -19.325 | 20.214 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_bar_break | active | session | 509/203 | 39.882 | 0.836 | -0.097 | -9.548 | 11.163 | 509/175 | 34.381 | 0.588 | -0.271 | 0.008 | -25.844 | 26.781 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 15 | next_bar_break | active | trend_pullback | 55/26 | 47.273 | 0.814 | -0.025 | -1.020 | 1.641 | 55/19 | 34.545 | 0.511 | -0.208 | 0.071 | -3.313 | 3.660 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 15 | next_bar_break | active | mean_reversion | 95/40 | 42.105 | 0.702 | -0.137 | -2.697 | 4.487 | 95/26 | 27.368 | 0.449 | -0.331 | -0.052 | -6.272 | 7.222 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_open | fixed | raw | 690/316 | 45.797 | 0.835 | -0.041 | -13.702 | 14.698 | 684/276 | 40.351 | 0.614 | -0.128 | 0.000 | -31.787 | 32.073 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 60 | next_open | fixed | location | 319/148 | 46.395 | 0.895 | -0.025 | -3.889 | 7.341 | 315/130 | 41.270 | 0.631 | -0.122 | 0.006 | -14.773 | 15.408 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 60 | next_open | fixed | rvol | 150/65 | 43.333 | 0.872 | -0.015 | -2.693 | 5.369 | 148/59 | 39.865 | 0.687 | -0.082 | 0.045 | -7.104 | 8.299 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_open | fixed | mtf_ema50 | 486/248 | 51.029 | 0.911 | -0.008 | -5.110 | 7.802 | 484/216 | 44.628 | 0.657 | -0.095 | 0.032 | -20.075 | 21.046 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 60 | next_open | fixed | session | 608/280 | 46.053 | 0.829 | -0.043 | -12.535 | 13.678 | 606/242 | 39.934 | 0.593 | -0.129 | -0.002 | -30.498 | 30.800 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 60 | next_open | fixed | trend_pullback | 73/40 | 54.795 | 0.638 | -0.080 | -3.178 | 4.983 | 72/33 | 45.833 | 0.403 | -0.181 | -0.053 | -5.806 | 6.983 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_open | fixed | mean_reversion | 33/17 | 51.515 | 1.325 | 0.134 | 1.132 | 1.169 | 33/15 | 45.455 | 0.999 | 0.031 | 0.159 | -0.005 | 1.182 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_open | active | raw | 690/317 | 45.942 | 0.843 | -0.040 | -12.888 | 13.884 | 684/273 | 39.912 | 0.609 | -0.128 | 0.000 | -31.855 | 32.141 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 60 | next_open | active | location | 319/148 | 46.395 | 0.905 | -0.023 | -3.505 | 7.127 | 315/129 | 40.952 | 0.638 | -0.120 | 0.008 | -14.370 | 15.008 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 60 | next_open | active | rvol | 150/67 | 44.667 | 0.790 | -0.038 | -4.315 | 6.381 | 146/57 | 39.041 | 0.605 | -0.109 | 0.018 | -8.685 | 9.367 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_open | active | mtf_ema50 | 486/249 | 51.235 | 0.916 | -0.007 | -4.744 | 7.844 | 484/214 | 44.215 | 0.655 | -0.094 | 0.033 | -20.051 | 21.021 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 60 | next_open | active | session | 608/280 | 46.053 | 0.818 | -0.046 | -13.183 | 14.235 | 605/239 | 39.504 | 0.584 | -0.131 | -0.004 | -30.680 | 30.983 | 3bp:EXPLORATORY_200_PLUS / 10bp:EXPLORATORY_200_PLUS |
| 60 | next_open | active | trend_pullback | 73/39 | 53.425 | 0.645 | -0.069 | -3.035 | 4.843 | 72/32 | 44.444 | 0.406 | -0.170 | -0.043 | -5.664 | 6.843 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_open | active | mean_reversion | 33/17 | 51.515 | 1.221 | 0.095 | 0.768 | 1.169 | 33/15 | 45.455 | 0.908 | -0.008 | 0.119 | -0.365 | 1.310 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | fixed | raw | 187/94 | 50.267 | 0.865 | -0.044 | -2.633 | 4.210 | 186/74 | 39.785 | 0.561 | -0.128 | 0.000 | -9.720 | 9.720 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | fixed | location | 76/31 | 40.789 | 0.650 | -0.098 | -3.113 | 3.113 | 76/24 | 31.579 | 0.435 | -0.184 | -0.057 | -5.962 | 5.962 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | fixed | rvol | 23/13 | 56.522 | 0.704 | -0.075 | -0.844 | 1.490 | 22/9 | 40.909 | 0.460 | -0.157 | -0.029 | -1.660 | 1.749 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | fixed | mtf_ema50 | 107/53 | 49.533 | 0.717 | -0.050 | -3.100 | 3.663 | 107/42 | 39.252 | 0.463 | -0.131 | -0.003 | -6.836 | 6.942 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | fixed | session | 127/66 | 51.969 | 0.920 | -0.034 | -0.998 | 2.746 | 126/56 | 44.444 | 0.613 | -0.115 | 0.013 | -5.591 | 5.591 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | fixed | trend_pullback | 15/9 | 60.000 | 1.265 | 0.020 | 0.176 | 0.387 | 14/6 | 42.857 | 0.409 | -0.083 | 0.045 | -0.552 | 0.557 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | fixed | mean_reversion | 4/2 | 50.000 | 0.991 | 0.175 | -0.005 | 0.530 | 4/2 | 50.000 | 0.765 | 0.075 | 0.203 | -0.141 | 0.599 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | active | raw | 187/94 | 50.267 | 0.856 | -0.046 | -2.801 | 4.217 | 186/74 | 39.785 | 0.552 | -0.130 | 0.000 | -9.957 | 9.957 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | active | location | 76/31 | 40.789 | 0.643 | -0.099 | -3.176 | 3.176 | 76/24 | 31.579 | 0.434 | -0.185 | -0.055 | -5.935 | 5.935 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | active | rvol | 23/13 | 56.522 | 0.704 | -0.075 | -0.844 | 1.490 | 22/9 | 40.909 | 0.460 | -0.157 | -0.027 | -1.660 | 1.749 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | active | mtf_ema50 | 108/54 | 50.000 | 0.743 | -0.043 | -2.850 | 3.414 | 107/42 | 39.252 | 0.480 | -0.126 | 0.004 | -6.619 | 6.726 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | active | session | 127/66 | 51.969 | 0.916 | -0.035 | -1.054 | 2.747 | 126/56 | 44.444 | 0.609 | -0.115 | 0.015 | -5.648 | 5.648 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | active | trend_pullback | 15/9 | 60.000 | 1.265 | 0.020 | 0.176 | 0.387 | 14/6 | 42.857 | 0.409 | -0.083 | 0.047 | -0.552 | 0.557 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |
| 60 | next_bar_break | active | mean_reversion | 4/2 | 50.000 | 0.786 | 0.080 | -0.114 | 0.531 | 4/2 | 50.000 | 0.584 | -0.020 | 0.110 | -0.250 | 0.600 | 3bp:LOW_SAMPLE_LT_200 / 10bp:LOW_SAMPLE_LT_200 |

## Limitations

- No historical bid/ask, borrow, or evidence of executable fills; longs only.
- Fixed 2R and existing active 1.5R half scale/trail use same five-minute policy and sizing.
- Next-open uses first contiguous minute following signal, not signal-close price. Next-bar-break observes cross before following open, within 5bp cap.
- Each factor independent of the raw geometry baseline. Separate trend pullback: latest completed 1h close>EMA50, two prior declining closes and VWAP/EMA20 touch. Mean reversion: VWAP residual / last 20 valid prior closed residual SD <= -1.5, no ER.
- June 2026 Alpaca fees held fixed as snapshot sensitivity; 3/10 bps per side.
- Exploratory retrospective data, no independent held-out promotion. Missing evidence not a no-signal day.
- Top100 PIT universe not claimed; rank map if supplied is external eligibility evidence, not independently verified.
