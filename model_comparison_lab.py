"""Standalone exploratory backtests. Does not import or modify the website.

Run from the repository: python model_comparison_lab.py
Optional: --tasks ops --first-test-year 2023 --last-test-year 2024 --trees 100
Optional evaluation: --eval-filter previous-benchmarks (default: none)
Dependencies: the existing numpy, pandas and scikit-learn packages.
Each run creates a new timestamped directory, never overwriting previous results.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEYS = ["playerID", "yearID"]
BF = ["Age", "Age2", "G", "AB", "H", "2B", "3B", "HR", "BB", "SO", "BA", "OBP", "SLG", "OPS", "League_OPS"]
PF = ["Age", "Age2", "G", "GS", "IPouts", "ERA", "K9", "BB9", "WHIP", "K_rate", "Starter", "League_K_rate"]
SF = ["salary", "LogSalary", "Age", "Age2", "LogLeagueMedian", "SalaryToLeagueMedian", "Bat_AB", "Bat_HR", "Bat_OPS", "Pitch_IPouts", "Pitch_ERA", "Pitch_K9", "Pitch_BB9", "Pitch_Starter", "Had_pitching_data", "Had_batting_data"]


def prepare(data_dir):
    names = ["Batting", "Pitching", "Fielding", "People", "Salaries"]
    raw = {n: pd.read_csv(data_dir / (n + ".csv"), low_memory=False) for n in names}
    people = raw["People"].drop_duplicates("playerID").set_index("playerID")
    for name in ["Batting", "Pitching"]:
        if raw[name].teamID.astype(str).str.contains(r"TOT|^\d+TM$", regex=True).any():
            raise ValueError("Aggregate team rows found; resolve these before aggregating stints.")
    bc = ["G", "AB", "H", "2B", "3B", "HR", "BB", "SO", "HBP", "SF"]
    b = raw["Batting"].groupby(KEYS, as_index=False)[bc].sum(min_count=1)
    b["BA"] = b.H / b.AB.replace(0, np.nan)
    b["OBP"] = (b.H + b.BB + b.HBP.fillna(0)) / (b.AB + b.BB + b.HBP.fillna(0) + b.SF.fillna(0)).replace(0, np.nan)
    b["SLG"] = (b.H + b["2B"] + 2*b["3B"] + 3*b.HR) / b.AB.replace(0, np.nan)
    b["OPS"] = b.OBP + b.SLG
    pos = raw["Fielding"].groupby(KEYS + ["POS"], as_index=False).G.sum()
    pos = pos.sort_values(KEYS + ["G", "POS"], ascending=[True, True, False, True]).drop_duplicates(KEYS)
    b = b.merge(pos[KEYS + ["POS"]], on=KEYS, how="left", validate="one_to_one")
    pc = ["G", "GS", "IPouts", "H", "ER", "BB", "SO", "BFP", "HR"]
    p = raw["Pitching"].groupby(KEYS, as_index=False)[pc].sum(min_count=1)
    for col, numerator in [("ERA", 27*p.ER), ("K9", 27*p.SO), ("BB9", 27*p.BB), ("WHIP", 3*(p.H+p.BB))]:
        p[col] = numerator / p.IPouts.replace(0, np.nan)
    p["K_rate"] = p.SO / p.BFP.replace(0, np.nan)
    p["Starter"] = (p.GS >= .5*p.G).astype(int)
    lb = raw["Batting"].groupby("yearID")[bc].sum()
    league_ops = (lb.H+lb.BB+lb.HBP)/(lb.AB+lb.BB+lb.HBP+lb.SF) + (lb.H+lb["2B"]+2*lb["3B"]+3*lb.HR)/lb.AB
    b["League_OPS"] = b.yearID.map(league_ops)
    lp = raw["Pitching"].groupby("yearID")[pc].sum()
    p["League_K_rate"] = p.yearID.map(lp.SO/lp.BFP)
    salary_raw = raw["Salaries"]
    counts = salary_raw.groupby(KEYS).size()
    s = salary_raw.merge(counts.rename("records"), on=KEYS, validate="many_to_one")
    s = s.loc[(s.records == 1) & (s.salary > 0), KEYS + ["salary"]].copy()
    s["LogSalary"] = np.log(s.salary)
    med = s.groupby("yearID").salary.median()
    s["LogLeagueMedian"] = np.log(s.yearID.map(med))
    s["SalaryToLeagueMedian"] = s.salary/s.yearID.map(med)
    s = s.merge(b[KEYS + ["AB", "HR", "OPS"]].rename(columns={c:"Bat_"+c for c in ["AB", "HR", "OPS"]}), on=KEYS, how="left", validate="one_to_one")
    s = s.merge(p[KEYS + ["IPouts", "ERA", "K9", "BB9", "Starter"]].rename(columns={c:"Pitch_"+c for c in ["IPouts", "ERA", "K9", "BB9", "Starter"]}), on=KEYS, how="left", validate="one_to_one")
    s["Had_pitching_data"] = s.Pitch_IPouts.notna().astype(int)
    s["Had_batting_data"] = s.Bat_AB.notna().astype(int)
    for frame in [b, p, s]:
        frame["Age"] = frame.yearID-frame.playerID.map(people.birthYear)
        frame["Age2"] = frame.Age**2
        frame["Name"] = (frame.playerID.map(people.nameFirst).fillna("")+" "+frame.playerID.map(people.nameLast).fillna("")).str.strip()
    coverage = {n:{"rows":len(raw[n]), "first_year":int(raw[n].yearID.min()), "last_year":int(raw[n].yearID.max())} for n in names if "yearID" in raw[n]}
    coverage["ambiguous_salary_player_years_excluded"] = int((counts > 1).sum())
    return b, p, s, coverage


def make_pairs(frame, features, target, mask, train_start, outcome_benchmark=None):
    previous = frame.loc[mask, KEYS + ["Name"] + features].copy()
    previous["Input_Year"] = previous.yearID
    previous.yearID += 1
    previous = previous.rename(columns={c:"Prev_"+c for c in features})
    actual = frame[KEYS + [target]].rename(columns={target:"Actual"})
    actual["Outcome_benchmark_eligible"] = True if outcome_benchmark is None else outcome_benchmark
    pairs = previous.merge(actual, on=KEYS, how="left", validate="one_to_one")
    pairs = pairs.loc[(pairs.yearID >= train_start) & ~pairs.yearID.isin([2020, 2021])].copy()
    pairs["Outcome_benchmark_eligible"] = pairs["Outcome_benchmark_eligible"].eq(True)
    return pairs.replace([np.inf, -np.inf], np.nan)


def evaluate(pairs, features, baseline, task, years, trees, alpha):
    predictions, coverage = [], []
    columns = ["Prev_"+c for c in features]
    for year in years:
        train = pairs.loc[(pairs.yearID < year) & pairs.Actual.notna()].copy()
        cohort = pairs.loc[pairs.yearID == year].copy()
        test = cohort.loc[cohort.Actual.notna()].copy()
        if task == "salary":
            train = train.loc[train.Actual > 0]
            test = test.loc[test.Actual > 0]
        if train.empty or test.empty:
            coverage.append(dict(task=task, year=year, training_rows=len(train), prior_defined_cohort=len(cohort), scored_rows=0, unscored_rows=len(cohort)))
            continue
        assert train.yearID.max() < year
        assert (test.Input_Year == year-1).all()
        assert (train.Input_Year == train.yearID-1).all()
        coverage.append(dict(task=task, year=year, training_rows=len(train), prior_defined_cohort=len(cohort), scored_rows=len(test), unscored_rows=len(cohort)-len(test)))
        models = {
            "Ridge":make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha)),
            "Random Forest":make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=trees, min_samples_leaf=10, max_depth=10, max_features=.8, random_state=42, n_jobs=2)),
        }
        y = np.log(train.Actual) if task == "salary" else train.Actual
        for name in ["Previous-season baseline"] + list(models):
            if name == "Previous-season baseline":
                values = test["Prev_"+baseline].to_numpy()
            else:
                models[name].fit(train[columns], y)
                values = models[name].predict(test[columns])
                if task == "salary":
                    values = np.exp(values)
            if task == "strikeouts":
                values = np.clip(values, 0, 1)
            elif task == "ops":
                values = np.clip(values, 0, None)
            result = test[["playerID", "Name", "Input_Year", "yearID", "Actual", "Outcome_benchmark_eligible"]].copy()
            result["task"], result["model"] = task, name
            result["Predicted"] = values
            result["Error"] = result.Predicted-result.Actual
            result["Absolute_Error"] = result.Error.abs()
            predictions.append(result)
    if not predictions:
        raise ValueError("No scorable forecasts for task " + task + "; check requested years and data coverage.")
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(coverage)


def run(args):
    b, p, s, coverage = prepare(args.data_dir)
    definitions = {
        "ops":(b, BF, "OPS", (b.AB >= 100) & b.POS.fillna("DH").ne("P"), 2017),
        "strikeouts":(p, PF, "K_rate", (p.IPouts >= 90) & (p.BFP > 0), 2017),
        "salary":(s, SF, "salary", s.salary > 0, 2011),
    }
    outputs, cohorts = [], []
    for task in args.tasks:
        frame, features, target, mask, default_start = definitions[task]
        outcome_benchmark = None
        if task == "ops":
            outcome_benchmark = (frame.G > 70) & frame.POS.fillna("DH").ne("P")
        elif task == "strikeouts":
            outcome_benchmark = (frame.G >= 15) | (frame.GS >= 10)
        pairs = make_pairs(frame, features, target, mask, args.train_start, outcome_benchmark)
        first = args.first_test_year if args.first_test_year is not None else default_start
        last = min(args.last_test_year or int(frame.yearID.max()), int(frame.yearID.max()))
        years = [y for y in range(first, last+1) if y not in [2020, 2021]]
        prediction, cohort = evaluate(pairs, features, target, task, years, args.trees, args.alpha)
        outputs.append(prediction)
        cohorts.append(cohort)
    predictions = pd.concat(outputs, ignore_index=True)
    eval_filter = getattr(args, "eval_filter", "none")
    predictions["Evaluation_included"] = True
    if eval_filter == "previous-benchmarks":
        predictions["Evaluation_included"] = predictions.Outcome_benchmark_eligible | predictions.task.eq("salary")
    scored = predictions.loc[predictions.Evaluation_included].copy()
    cohort_report = pd.concat(cohorts, ignore_index=True)
    included = scored.loc[scored.model == "Previous-season baseline"].groupby(["task", "yearID"]).size()
    cohort_report["evaluation_rows"] = [int(included.get((row.task, row.year), 0)) for row in cohort_report.itertuples()]
    cohort_report["evaluation_excluded_rows"] = cohort_report.scored_rows-cohort_report.evaluation_rows
    cohort_report["evaluation_filter"] = eval_filter
    summary = scored.groupby(["task", "model"], as_index=False).agg(MAE=("Absolute_Error", "mean"), Mean_signed_error=("Error", "mean"), Scored_player_seasons=("Actual", "size"))
    base = summary.loc[summary.model == "Previous-season baseline"].set_index("task").MAE
    summary["MAE_improvement_vs_baseline_pct"] = [100*(1-r.MAE/base[r.task]) if base[r.task] else np.nan for _, r in summary.iterrows()]
    summary["Evaluation_filter"] = eval_filter
    annual = scored.groupby(["task", "yearID", "model"], as_index=False).agg(MAE=("Absolute_Error", "mean"), Mean_signed_error=("Error", "mean"), N=("Actual", "size"))
    annual["Evaluation_filter"] = eval_filter
    destination = args.output_dir / ("comparison_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    destination.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(destination/"player_predictions.csv", index=False)
    summary.to_csv(destination/"summary.csv", index=False)
    annual.to_csv(destination/"by_year.csv", index=False)
    cohort_report.to_csv(destination/"cohort_coverage.csv", index=False)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config.update(dataset_coverage=coverage, sklearn_version=sklearn.__version__, pandas_version=pd.__version__)
    config["input_sha256"] = {n:hashlib.sha256((args.data_dir/(n+".csv")).read_bytes()).hexdigest() for n in ["Batting", "Pitching", "Fielding", "People", "Salaries"]}
    (destination/"run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    notes = """EXPLORATORY BACKTEST, NOT A DEPLOYMENT OR FINAL VALIDATION\n
No existing website/model files are imported or changed. No GAM, binomial, or Poisson model is fitted here.
Actual-stat benchmarks differ from the app's formula-OVR targets. Ridge alpha and forest settings are fixed, not tuned.
All input features are from the immediately preceding season; training outcomes precede the forecast year.
All learned preprocessing is fitted inside each training fold. 2020 and 2021 outcome years are excluded.
Age is input year minus birth year, not exact July 1 age. Missing fielding position is treated as non-pitcher.
OPS uses actual next-year batting components. Strikeout rate is SO/BFP, not K/9 or total strikeouts.
Performance cohorts use prior AB >= 100 (non-pitcher) or prior IPouts >= 90 and BFP > 0 (pitcher).
Outcome eligibility never changes training, prior-season cohorts, features, or forecasts.
--eval-filter none (default): score all defined outcomes as before.
--eval-filter previous-benchmarks: score hitter outcomes only when G > 70 and primary POS != P; pitcher outcomes only when G >= 15 OR GS >= 10.
These are outcome-season retrospective evaluation filters, not known-at-forecast eligibility.
Salary scoring is unchanged by this option. Prior-season cohort thresholds remain unchanged.
All scorable forecasts remain in player_predictions.csv with Outcome_benchmark_eligible and Evaluation_included flags.
Summary/by-year metrics use Evaluation_included only. Missing outcomes remain unscored, never zero.
Coverage scored_rows counts scorable rows before this optional filter; evaluation_rows and evaluation_excluded_rows show its effect.
This evaluates observable rates and positive recorded salaries, not return-to-MLB, injury, retirement, or playing time.
Salary rows with multiple records per player-year are excluded rather than assumed to be additive.
Salary models learn log salary; exponentiation has no mean-bias correction and is not an expected-dollar estimate.
Salary records lack service status and actual contract labels. Annual salary is NOT new-contract value or guaranteed years.
No future league salary context is used. Results depend on actual CSV coverage; salary data may end long before performance data.
MAE is equally player-season weighted. Error = predicted - actual. Strikeout-rate errors use fractions; multiply by 100 for percentage points.
The same model-specific settings and scored rows are used within each task. The experiment does not establish statistical significance.
Once results guide model choices, these years are development data, not an untouched final test. Use nested chronological tuning and a separate final evaluation.
"""
    notes += "\nSelected evaluation filter: " + eval_filter + "\n"
    (destination/"METHODS.txt").write_text(notes, encoding="utf-8")
    return summary, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path("comparison_results"))
    parser.add_argument("--tasks", nargs="+", choices=["ops", "strikeouts", "salary"], default=["ops", "strikeouts", "salary"])
    parser.add_argument("--eval-filter", choices=["none", "previous-benchmarks"], default="none", help="Optional retrospective outcome-season scoring filter; never changes training or forecasts. Salary is unchanged.")
    parser.add_argument("--train-start", type=int, default=1991)
    parser.add_argument("--first-test-year", type=int)
    parser.add_argument("--last-test-year", type=int)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=10)
    args = parser.parse_args()
    if args.trees < 1 or args.alpha <= 0:
        parser.error("trees and alpha must be positive")
    summary, destination = run(args)
    print(summary.to_string(index=False))
    print("New results directory:", destination.resolve())


if __name__ == "__main__":
    main()
