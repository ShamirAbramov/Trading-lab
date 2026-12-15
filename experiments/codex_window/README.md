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
