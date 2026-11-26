"""Write each run to a new timestamped folder with a methods note."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pandas as pd
import sklearn
from .data import CSV_NAMES
from .models import MODEL_DESCRIPTIONS

METHODS = """EXPLORATORY BACKTEST, NOT A DEPLOYMENT OR FINAL VALIDATION

This lab imports nothing from the website or the rating models. Models, settings and tasks are listed in run_config.json.
All input features come from seasons before the forecast year; training outcomes precede the forecast year.
All learned preprocessing is fitted inside each training fold. 2020 and 2021 outcome years are excluded, and 2020 values are blanked when used as history.
Age is forecast year minus birth year, not exact July 1 age.
Marcel-style forecast: seasons weighted 5/4/3 by playing time, regressed toward the previous season's league average. The regression
constants (OPS 1200 plate appearances; strikeout rate 300 batters faced) and the lack of an age adjustment are untuned starting points.
Ridge alpha, forest and boosting settings are fixed, not tuned. Blends are simple averages. No GAM, binomial, or Poisson model is fitted here.
Performance cohorts use prior AB >= 100 (non-pitcher) or prior IPouts >= 90 and BFP > 0 (pitcher). Missing outcomes stay unscored, never zero.
--eval-filter previous-benchmarks scores hitter outcomes only when G > 70 and primary POS != P, and pitcher outcomes only when G >= 15 OR GS >= 10.
That filter is retrospective (known only after the season), never changes training or forecasts, and leaves salary unchanged.
All scorable forecasts stay in player_predictions.csv with Outcome_benchmark_eligible and Evaluation_included flags.
Error = predicted - actual. MAE weights every player-season equally. Large_miss_pct counts errors above Large_miss_threshold, an
illustrative threshold chosen in tasks.py before comparing models. P90_absolute_error is the error that 90% of forecasts stay below.
Salary models learn log salary; exponentiating is not a mean-bias-corrected expected-dollar estimate. Annual salary is NOT new-contract
value or guaranteed years, and the salary file ends well before the performance files.
Once results guide model choices, these years are development data, not an untouched final test.
"""


def write_run(args, model_names, skipped, summary, annual, predictions, coverage_report, dataset_coverage):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = Path(args.output_dir) / ("comparison_" + stamp)
    destination.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(destination / "player_predictions.csv", index=False)
    summary.to_csv(destination / "summary.csv", index=False)
    annual.to_csv(destination / "by_year.csv", index=False)
    coverage_report.to_csv(destination / "cohort_coverage.csv", index=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(models_run=model_names, models_skipped_for_task=skipped, dataset_coverage=dataset_coverage,
                  sklearn_version=sklearn.__version__, pandas_version=pd.__version__,
                  model_descriptions=MODEL_DESCRIPTIONS)
    config["input_sha256"] = {n: hashlib.sha256((Path(args.data_dir) / (n + ".csv")).read_bytes()).hexdigest() for n in CSV_NAMES}
    (destination / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (destination / "METHODS.txt").write_text(METHODS + "\nSelected evaluation filter: " + args.eval_filter + "\n", encoding="utf-8")
    return destination
