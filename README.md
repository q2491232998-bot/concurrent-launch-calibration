# Concurrent launch calibration

Code, protocols and results for the paper

> Zebin Xu and Zhouxu Wei: *Calibrating time series foundation models for newly launched series: Which errors to borrow and when to adapt.* Manuscript.

A time series foundation model can forecast a new series from its first days, but its quantiles are often miscalibrated, and the new series has no past errors to learn from. The study compares ways to borrow errors from established donor series and to adapt to the new series. Concurrent launch calibration (CLC) simulates the launch of the donors on the date of the new series, uses their recent errors as calibration map and tracks realised coverage.

## Contents
| Folder | Content |
|---|---|
| `protocols/` | Protocols of the independent test and of the confirmation study, written before the respective results |
| `code/` | Data download, forecasts, calibration methods, evaluation, bootstrap, tables |
| `results/` | Result files behind the tables, for the development panels, the independent test and the confirmation study |
| `series_lists/` | Identifiers of the selected series of all 13 panels |
| `data/` | Wikipedia page view panel (its composition depends on when the download was stopped, so it cannot be rebuilt exactly) |

## Data
The other panels are not included. The scripts `code/get_*.py` download them from the original sources: New York City TLC, Citi Bike, Divvy, Capital Bikeshare, Elexon Insights, AEMO, Wikimedia, npm, CRAN logs, MTA, City of Melbourne, City of Zurich and NOAA NCEI. Please observe the terms of each source. Providers may revise their data, so small deviations from the published numbers are possible.

## Reproduction
The experiments ran on one NVIDIA A100 (40 GB) with Python 3.13, torch 2.14.1, chronos-forecasting 3.0.0, timesfm 3.0.2, tirex-ts 1.4.2, quantile-forest, polars and pandas. The scripts expect a flat folder `/content/work` that contains the files of `code/` and the subfolders `raw data fc fc3 logs res3 res_dev res_real res_stag res_r3 out out3`.

1. **Data.** `get_*.py`; then `ext_bike.py`, `fix_wind.py` and `snap_wiki.py` for the development panels, and `launches.py` for the series that started in 2026.
2. **Development and test.** `forecast.py MODEL PANELS`, `dv.py MODEL PANEL GRID` (tuning, development panels only), `final3.py MODEL PANEL PART` with PART `main`, `lpci`, `post` or `dev`.
3. **Real launches.** `real_fc.py MODEL`, `real_eval.py MODEL`.
4. **Exploratory checks.** `stag.py` (staggered donor launches), `tailcheck.py` (native extreme quantiles).
5. **Statistics.** `boot3v.py FOLDER`, then `maketab.py`.
6. **Confirmation study.** `r3_run.py` (runs `r3_fc.py` and `r3_eval.py`), `r3_test.py res_r3`, `maketab3.py`.

MODEL is `chronos2`, `tirex` or `timesfm25`. Donor pools and published adaptation layers (TQA, CPTD, LPCI) are in `calib3.py`, scores and trackers in `calib2.py`, the launch protocol in `common.py`. TQA, CPTD and LPCI are our own implementations, not the authors' code. `make_figs.py` draws two of the figures from the result files.

`results/confirmation/frozen_r3.json` holds the time of the freeze and the SHA-256 hashes of the code used in the confirmation study.

## Columns of the result files
`avg`: average coverage error; `ser`: series deviation; `dTL`, `dPL`: tail and decile loss relative to the raw forecast in percent; `d_*`: CLC (`Proposed`) minus the method; `_lo`, `_hi`: 95% interval of the two-way block bootstrap. Panel names: `divvy` = Bike-CH, `cabi` = Bike-DC, `auwind` = Wind-AU, `bike` = Bike-NY, `wind` = Wind-GB, `temp` = Temperature.
