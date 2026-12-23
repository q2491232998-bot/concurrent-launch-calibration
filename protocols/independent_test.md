# Protocol for the independent evaluation (round 2)

Written on 2026-12-23, before any result on the new data was computed.

## Development data
Everything used in round 1: Taxi, Bike (New York), Wind (Great Britain), Wiki, windows 1-4. All design and tuning decisions, for the proposed method and for every baseline, use these data only.

## New data (never evaluated before the freeze)
- Divvy: hourly departures per bike station, Chicago, 258 stations
- CaBi: hourly departures per bike station, Washington, 328 stations
- AU-Wind: hourly output per wind unit, Australia (AEMO), 94 units
- npm: daily downloads per package, 300 packages

Series are selected from the first L0 steps only (stations: at least 0.5 departures per hour in the first week from 5 March; packages: at least 100 downloads per day in the first 28 days, random 300). Five launch windows of 56 days; window 0 is the preceding period only, windows 1-4 are all test data (for Divvy and CaBi, window 4 ends with the data on 30 November). Models: Chronos-2, TiRex, TimesFM-2.5.

## Real launches
Bike stations in New York, Chicago and Washington without any trip in 2025 and with no 2025 station within 40 m, and GB wind units with zero output in 2025. Launch after one complete week of operation; at least 0.5 per hour in that week. Donors: 60 established series of the same panel, simulated launch on the same date.

## Primary measures
1. Average coverage error over eight weeks (mean of the 80% and 95% interval).
2. Series deviation over eight weeks (same two intervals).
3. Tail loss relative to the raw forecast.
Decile loss and the first week are reported as secondary results.

## Rules
- One run on the new data with the frozen configuration (`frozen3.json`). No change of method, settings, panels or measures afterwards. Technical failures may be repaired; any repair is reported.
- Confidence intervals: two-way bootstrap over series and weekly blocks, 1000 replications.
- All methods and all panels are reported, whatever the outcome.
