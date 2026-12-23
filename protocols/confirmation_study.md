# Protocol for the confirmation study (round 3)

Written on 2026-12-23, before any forecast or result on the new panels was computed.

## Purpose
Round 2 ended with two exploratory findings: (a) a donor pool has to cover several calendar weeks, and matching the age of the donors is not needed; (b) a pool of errors from mature donors with a tracker is a sufficient recipe. This study tests them on data that were not used before. No method or setting is changed or tuned.

## Data
Five panels from domains that were not used before, none of them bike sharing. Observations start on 20 November 2025 (CRAN: 1 November 2025), after the last change of all model weights (30 October 2025).

- Subway: hourly riders per station complex, New York (MTA)
- Pedestrian: hourly counts per sensor, Melbourne
- Road: hourly vehicles per counting site, Zurich
- Temperature: hourly air temperature per weather station, northern hemisphere (NOAA GHCNh)
- CRAN: daily downloads per R package

Selection: at most 5% missing values over the study period; counts with a mean of at least 1 per hour in the first week, packages with at least 20 downloads per day in the first 28 days; then a random sample of at most 120 series per panel (seed 0). A panel is dropped only if fewer than 60 series remain or the source fails; this will be reported.

Six launch windows of 56 days. The first launch is 28 days (CRAN: 49 days) after the start of the data, so that donor launches can be staggered over the three preceding weeks in every window. Window 0 is the preceding period only, windows 1-5 are test data. Models: Chronos-2, TiRex, TimesFM-2.5.

## Frozen settings (from round 2)
Tracker step 0.1, TQA-E step 0.02, both divided by the feedback delay; aligned pool: age within 3 days; concurrent pool: 28 days, preceding launch period until 14 days are reached; mature pool: ages of 28 days or more in the preceding period; staggered pool: aligned pool with donor launches 0, 7, 14 and 21 days before the start of the preceding window. Five folds of series.

## Hypotheses
Measures as in round 2: average coverage error (mean of the 80% and 95% interval, per window, over eight weeks) and series deviation. Statistics are means over models and panels. Differences are judged with 95% intervals from the two-way bootstrap (weeks within windows x series, 1000 replications, centred at the estimate, draws shared by the models of a panel).

- H1: the aligned pool with four launch dates has a lower average coverage error than the aligned pool with one launch date, both without adaptation. Confirmed if the interval of the difference lies below 0.
- H2a: mature pool + tracker has a lower average coverage error than TQA-E with the aligned pool and one launch date. Confirmed if the interval lies below 0.
- H2b: mature pool + tracker is not worse than CLC (concurrent pool + tracker) in average coverage error by more than 0.3 percentage points. Confirmed if the upper end of the interval lies below 0.3.
- H3: the tracker lowers the series deviation of the mature pool. Confirmed if the interval lies below 0.

Each hypothesis is reported with its result, whatever it is. Everything else (losses, first week, single panels, other combinations) is secondary and descriptive.

## Rules
One run. No change of methods, settings, panels, measures or hypotheses after the first result. Technical failures may be repaired; every repair is reported.
