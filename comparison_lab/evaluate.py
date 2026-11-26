"""Walk-forward testing: train only on earlier forecast years, then score the next one."""
import numpy as np
import pandas as pd
from .models import build_model

ID_COLUMNS = ["playerID", "Name", "Input_Year", "yearID", "Actual", "Outcome_benchmark_eligible"]


def applicable_models(spec, model_names, opts):
    active = [n for n in model_names if build_model(n, opts).applies(spec)]
    return active, [n for n in model_names if n not in active]


def walk_forward(pairs, spec, model_names, years, opts):
    predictions, coverage = [], []
    for year in years:
        train = pairs.loc[(pairs.yearID < year) & pairs.Actual.notna()].copy()
        cohort = pairs.loc[pairs.yearID == year]
        test = cohort.loc[cohort.Actual.notna()].copy()
        if spec.log_target:
            train, test = train.loc[train.Actual > 0], test.loc[test.Actual > 0]
        if train.empty or test.empty:
            coverage.append(dict(task=spec.name, year=year, training_rows=len(train), prior_defined_cohort=len(cohort),
                                 scored_rows=0, unscored_rows=len(cohort)))
            continue
        assert train.yearID.max() < year
        assert (test.Input_Year == year - 1).all()
        assert (train.Input_Year == train.yearID - 1).all()
        coverage.append(dict(task=spec.name, year=year, training_rows=len(train), prior_defined_cohort=len(cohort),
                             scored_rows=len(test), unscored_rows=len(cohort) - len(test)))
        for name in model_names:
            model = build_model(name, opts)
            model.fit(train, spec)
            values = pd.Series(model.predict(test, spec), index=test.index).clip(lower=spec.clip_low, upper=spec.clip_high)
            if not np.isfinite(values).all():
                raise ValueError(f"Model {name} produced non-finite forecasts for {spec.name} {year}.")
            result = test[ID_COLUMNS].copy()
            result["task"], result["model"], result["Predicted"] = spec.name, name, values.to_numpy()
            result["Error"] = result.Predicted - result.Actual
            result["Absolute_Error"] = result.Error.abs()
            predictions.append(result)
    if not predictions:
        raise ValueError(f"No scorable forecasts for task {spec.name}; check requested years and data coverage.")
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(coverage)


def summarize(scored, specs, baseline="previous"):
    rows = []
    for (task, model), g in scored.groupby(["task", "model"]):
        miss = specs[task].large_miss
        rows.append(dict(task=task, model=model, MAE=g.Absolute_Error.mean(), Mean_signed_error=g.Error.mean(),
                         P90_absolute_error=g.Absolute_Error.quantile(0.9), Large_miss_threshold=miss,
                         Large_miss_pct=100 * (g.Absolute_Error > miss).mean(), Scored_player_seasons=len(g)))
    summary = pd.DataFrame(rows)
    base = summary.loc[summary.model == baseline].set_index("task").MAE
    summary["MAE_improvement_vs_previous_pct"] = [100 * (1 - r.MAE / base[r.task]) if base.get(r.task) else np.nan
                                                   for r in summary.itertuples()]
    return summary


def by_year(scored):
    return scored.groupby(["task", "yearID", "model"], as_index=False).agg(
        MAE=("Absolute_Error", "mean"), Mean_signed_error=("Error", "mean"), N=("Actual", "size"))
