# comparison_lab

A standalone, modular testbed for comparing forecasting methods on real Lahman data. It never imports the website or the rating models, and it only reads the CSVs.

## Run it (from the repository folder)

```
python -m comparison_lab --list-models
python -m comparison_lab --tasks ops --preset core
python -m comparison_lab --tasks ops --models marcel ridge_history blend:ridge+marcel
python -m comparison_lab --preset all --eval-filter previous-benchmarks
```

Each run writes a new folder under `comparison_results/` with `summary.csv`, `by_year.csv`, `player_predictions.csv`, `cohort_coverage.csv`, `run_config.json` and `METHODS.txt`. The baseline `previous` is always included so improvements can be measured against it.

## Files

| File | Job |
|---|---|
| `data.py` | Loads the CSVs and builds one table per player-season |
| `tasks.py` | Defines what to predict (hitter OPS, pitcher strikeout rate, next-season salary) |
| `features.py` | Builds forecast rows: last season, two older seasons, and the Marcel projection |
| `models.py` | The forecasting models and how they combine |
| `presets.py` | Named groups of models to run together |
| `evaluate.py` | Walk-forward testing and the error metrics |
| `reporting.py` | Writes results and the methods note |
| `run_lab.py` | The command-line entry point |

## Models

`previous`, `marcel`, `ridge`, `forest`, `hgb`, `ridge_history`, `forest_history`, `hgb_history`, `marcel_residual_ridge`, `marcel_residual_hgb`, and averages written as `blend:ridge+marcel` (any two or more models).

Presets: `core`, `hybrids`, `boosting`, `all`. Models that do not apply to a task (the Marcel models for salary) are skipped and recorded in `run_config.json`.

## Add your own

- A new model: write a class in `models.py` with `fit`, `predict` and optionally `applies`, then register its name in `build_model()`.
- A new task: add a `TaskSpec` in `tasks.py`.
- A new combination: add a list to `presets.py`, or pass names with `--models`.

## Honest limits

- This is exploratory testing. Settings are fixed, not tuned, and once results guide choices those seasons are development data, not a final test.
- The Marcel regression constants (1200 plate appearances for OPS, 300 batters faced for strikeout rate) and the missing age adjustment are untuned starting points. Use `--marcel-k` to try others.
- Big-miss thresholds in `tasks.py` are illustrative.
- `--eval-filter previous-benchmarks` is a retrospective scoring filter. It does not change training or forecasts.
- Salary results use annual salary through 2016 and are not new-contract value or guaranteed years.
- Players who do not return have no outcome, so they are not scored.
