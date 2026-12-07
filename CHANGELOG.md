# Changelog

No version has been run against a real model yet. Every table in the README comes from a scripted stand-in.

## 0.8.2 (2026-12-06)
- README: a Try it section near the top with the one-command first run; a status line saying no table comes from a real model; the introduction no longer asserts that some task types collapse under compression, which nothing here has measured.

## 0.8.1 (2026-12-05)
- Added this changelog.

## 0.8.0 (2026-12-05)
- `examples/first_run.py` runs both example evals on a real model in one command and writes a report, a CSV and a figure for each.

## 0.7.0 (2026-12-05)
- `examples/plot_sweep.py` draws a degradation curve from the CSV report.

## 0.6.0 (2026-12-05)
- `ctxsqueeze report --format csv`, with the condition split into mode and keep.

## 0.5.0 (2026-12-04)
- `sweep()` returns the baseline plus one task per keep fraction. Report columns run from most kept to least.

## 0.4.0 (2026-12-04)
- `examples/two_hop.py`, an eval whose answer needs two facts.

## 0.3.0 (2026-12-03)
- `ctxsqueeze report --format json` and `build_report_data()`.

## 0.2.0 (2026-12-03)
- Prompts with few lines are compressed by words. The last line or sentence is protected.

## 0.1.0 (2026-12-02)
- First version: `squeeze` solver, five compression modes, per-category report with Wilson intervals.
