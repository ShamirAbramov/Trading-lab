# Five-session breakout probability

Offline diagnostic on one SPY snapshot. Run with Python 3.12, DuckDB 2.0.1,
pandas 3.1.2, NumPy 2.5.5 and exchange-calendars 4.13.4 from this folder.

    python -m unittest test_study
    python study.py /path/to/SPY.parquet

Use the pinned input hash in study.py. No source bars are included.
The proxy close is the close of the last regular minute on the XNYS calendar.
Only 2016–2023 is used. One missing close out of 2,012 invalidates all
examples using it in features or labels. The last five dates are censored.
After each close predict whether any of the next five closes strictly exceeds
the trailing 20-close maximum fixed today. This is a research event, not the
intraday radar's own signal. Overlapping windows can share the same breakout.

Refit annually on earlier years with all five label days complete before
January 1. Compare training prevalence, logit on distance from the high,
and logit adding 1/5-day returns and 20-day return volatility. Standardize
only on training rows. L2 coefficient 1 on summed loss, intercept unpenalized.
Brier loss is mean squared probability error. Lower is better.

| Year | Train | Scored | Event rate | Prevalence | Distance | Expanded |
|---|---:|---:|---:|---:|---:|---:|
|2019|729|226|0.6637|0.257923|0.163009|0.160831|
|2020|955|253|0.5375|0.249045|0.162848|0.142072|
|2021|1208|252|0.6349|0.244844|0.198614|0.198295|
|2022|1460|251|0.2430|0.272402|0.102740|0.101088|
|2023|1711|245|0.4857|0.249992|0.148170|0.148588|
|Pooled| |1227| |0.254784|0.154996|0.149991|

Predefined gate failed. Expanded minus distance was -0.005005 with a 95%
percentile interval [-0.012476, 0.001051] using 5,000 circular block draws
of length 20 over ordered scored observations, seed 41. The upper bound
must be negative and expanded loss must beat both baselines. The interval
is descriptive under regime shifts and blocks may cross gaps. A post-hoc
sensitivity excluding 2020 from scoring only gave -0.000908 on 974 dates.
No refitting or selection on that sensitivity. This is one instrument
on reused development history. No profitability, costs or execution tested.

## Exploratory regime selector

Run python regimes.py with the same path. For each year from 2017 onward
train both models on earlier matured labels. Classify each day after close.
20-session daily return volatility above the training 75th percentile overrides
20-session trends above +2% or below -2%. Remaining days are range-bound.
Select the model with lower mean historical Brier loss within today's regime,
using only prior out-of-fold predictions matured before January 1. Require
50 scores, otherwise choose distance. Ties favor distance. Compare on the
original 2019–2023 dates. This reuses development data after seeing results.

| Regime | Dates | Expanded picks | Distance | Expanded | Adaptive |
|---|---:|---:|---:|---:|---:|
| Down |75|0|0.046281|0.046209|0.046281|
| Range |246|0|0.197481|0.197164|0.197481|
| Up |420|0|0.176567|0.177902|0.176567|
| Volatile |486|241|0.131628|0.118009|0.129900|
| All |1227|241|0.154996|0.149991|0.154312|

The regime-blind historical selector always picked distance. The adaptive
minus distance 95% interval was [-0.003736, 0.002374], and adaptive minus
expanded was [-0.000893, 0.011131]. Neither supports a decisive advantage.
This changes a research probability forecast only. No orders or retraining
of production models. Do not select strategies from these numbers.

## Weekly selection experiment

Run python weekly.py with the same input. Run python -m unittest test_study
test_regimes test_weekly. The two models are still fitted annually. Recompute
the choice per regime each Monday from labels matured strictly before that
Monday, including the 2017–2018 warm-up. Classify current conditions daily.
This changed 139 of 1,227 picks versus annual selection. Weekly Brier loss
was 0.153434. Paired differences with Bonferroni-adjusted two-sided circular
block intervals (family error 5%, three contrasts, same parameters as above):

| Comparator | Difference | Lower | Upper |
|---|---:|---:|---:|
| Annual | -0.000878 | -0.003958 | 0.001415 |
| Distance | -0.001562 | -0.006404 | 0.002989 |
| Expanded | 0.003443 | -0.001934 | 0.011939 |

The gate required all three upper bounds below zero. It failed. Correction
covers these three contrasts only. Repeated use of development data means
this remains exploratory.

## Weekly probability blend

Run python blend.py with the same SPY path. Run python -m unittest
test_study test_regimes test_weekly test_blend (17 tests). Inputs are the
same historical forecasts, now retained as probabilities as well as losses.
At each Monday and per regime, d = expanded minus distance probability.
Minimize sum((event - distance - w*d)^2) + (w - 0.5)^2 over w in [0,1]
using only outcomes available strictly before Monday. Below 50 mature
examples weight both forecasts equally. Blend probabilities before scoring.

The 2019-08-12 regular session has 360 observed bars ending at 19:31 UTC.
The 19:59 UTC minute is absent. No price imputation. Of 1,258 scheduled
2019–2023 dates, 26 were excluded for the missing close (five earlier labels,
the date and 20 subsequent feature windows), and five final labels censored.
626 of 1,227 windows (51.02%) had a breakout. These are overlapping events.

| Forecast | Brier | Mean probability | ECE10 | Blend minus comparator (adjusted interval) |
|---|---:|---:|---:|---:|
| Distance | .154996 | .440553 | .069634 | -.002597 [-.006753, .000880] |
| Expanded | .149991 | .470301 | .054682 | .002408 [-.002263, .008622] |
| Weekly choice | .153434 | .457385 | .063058 | -.001035 [-.004896, .001624] |
| Equal | .150915 | .455427 | .059235 | .001484 [-.000777, .004478] |
| Weekly blend | .152399 | .452563 | .059063 | reference |

ECE10 averages absolute calibration gaps in ten equal-width probability
bins weighted by count. Mean expanded weights by regime were down 0.507,
range 0, up 0.053 and volatile 0.483. The same circular bootstrap now uses
four Bonferroni contrasts. All intervals contain zero. No promotion.
No transaction-level data, net returns, estimated slippage or turnover
are implied by this forecast test. These need a separate execution study.

## Cross-asset replication

Run python panel.py /path/to/research-store output-directory. Requires
raw/SYMBOL.parquet files and inventory/per_symbol.csv (symbol and digest).
Run python -m unittest test_study test_regimes test_weekly test_blend test_panel.
The preselected 11 sector ETFs and 20 stocks are listed in panel.py.
No SPY, post-2023 scoring, or imputation. Each asset uses its own history
and regime. Require 200 mature training examples and both classes for each
annual fit including warm-up. Score 2019–2023. First average within date
across available assets, then average across dates. Date blocks shared across
groups preserve cross-asset dependence. Use 10,000 circular draws with seed
41, Bonferroni across the three contrasts, primary block length 20.

| Group | Windows | Dates | Equal | Expanded | Dynamic | Dynamic minus expanded interval |
|---|---:|---:|---:|---:|---:|---:|
| All |35620|1253|.147158|.147725|.147485|[-.001276,.000830]|
| Sector ETFs |11262|1227|.152053|.152236|.152440|[-.001844,.002082]|
| Stocks |24358|1253|.144559|.145193|.144862|[-.001441,.000879]|

No promotion. Block lengths 10 and 40 also produced intervals spanning zero.
26 dates lack eligible sector forecasts. After discovering this gap we retained
date draws and normalized by each group's observed count within each draw.
On common dates only, dynamic minus expanded was -.000150 overall, +.000204
for ETFs and -.000243 for stocks. The equal blend comparison is descriptive.
This is a static convenience sample subject to survivorship, missingness,
overlapping windows, corporate-action uncertainty and development reuse.
No point-in-time membership, executable strategy or returns are established.
