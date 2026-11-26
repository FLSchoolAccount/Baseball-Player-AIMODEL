"""Run one combination of tasks and models.

Examples (from the repository folder):
  python -m comparison_lab --list-models
  python -m comparison_lab --tasks ops --preset core
  python -m comparison_lab --tasks ops --models previous marcel ridge_history blend:ridge+marcel
  python -m comparison_lab --preset all --eval-filter previous-benchmarks
"""
import argparse
from pathlib import Path
import pandas as pd
from .data import build_tables
from .evaluate import applicable_models, by_year, summarize, walk_forward
from .features import make_pairs
from .models import MODEL_DESCRIPTIONS, build_model
from .presets import PRESETS
from .reporting import write_run
from .tasks import TASKS


def resolve_models(args):
    names = list(args.models or [])
    for preset in args.preset or []:
        names += PRESETS[preset]
    names = names or PRESETS["core"]
    names = list(dict.fromkeys(["previous"] + names))
    for n in names:
        build_model(n)
    return names


def run(args):
    tables, dataset_coverage = build_tables(args.data_dir)
    model_names = resolve_models(args)
    opts = dict(alpha=args.alpha, trees=args.trees)
    outputs, cohorts, skipped = [], [], {}
    for task in args.tasks:
        spec = TASKS[task]
        frame = tables[spec.table]
        active, dropped = applicable_models(spec, model_names, opts)
        if dropped:
            skipped[task] = dropped
        pairs = make_pairs(frame, spec, args.train_start, args.marcel_k)
        first = args.first_test_year if args.first_test_year is not None else spec.default_first_test_year
        last = min(args.last_test_year or int(frame.yearID.max()), int(frame.yearID.max()))
        years = [y for y in range(first, last + 1) if y not in spec.excluded_outcome_years]
        prediction, cohort = walk_forward(pairs, spec, active, years, opts)
        outputs.append(prediction)
        cohorts.append(cohort)
    predictions = pd.concat(outputs, ignore_index=True)
    predictions["Evaluation_included"] = True
    if args.eval_filter == "previous-benchmarks":
        predictions["Evaluation_included"] = predictions.Outcome_benchmark_eligible | predictions.task.eq("salary")
    scored = predictions.loc[predictions.Evaluation_included]
    summary = summarize(scored, TASKS)
    summary["Evaluation_filter"] = args.eval_filter
    annual = by_year(scored)
    annual["Evaluation_filter"] = args.eval_filter
    report = pd.concat(cohorts, ignore_index=True)
    kept = scored.loc[scored.model == "previous"].groupby(["task", "yearID"]).size()
    report["evaluation_rows"] = [int(kept.get((r.task, r.year), 0)) for r in report.itertuples()]
    report["evaluation_excluded_rows"] = report.scored_rows - report.evaluation_rows
    report["evaluation_filter"] = args.eval_filter
    destination = write_run(args, model_names, skipped, summary, annual, predictions, report, dataset_coverage)
    return summary, destination


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path("comparison_results"))
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=["ops", "strikeouts", "salary"])
    parser.add_argument("--models", nargs="+", help="model names, e.g. ridge marcel blend:ridge+marcel (see --list-models)")
    parser.add_argument("--preset", nargs="+", choices=sorted(PRESETS), help="named model groups")
    parser.add_argument("--eval-filter", choices=["none", "previous-benchmarks"], default="none")
    parser.add_argument("--train-start", type=int, default=1991)
    parser.add_argument("--first-test-year", type=int)
    parser.add_argument("--last-test-year", type=int)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--marcel-k", type=float, help="override the Marcel regression constant for every task")
    parser.add_argument("--list-models", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_models:
        for name, text in MODEL_DESCRIPTIONS.items():
            print(f"{name:24s} {text}")
        print("\nPresets:", {k: v for k, v in PRESETS.items()})
        return
    if args.trees < 1 or args.alpha <= 0 or (args.marcel_k is not None and args.marcel_k < 0):
        parser.error("trees and alpha must be positive and marcel-k cannot be negative")
    summary, destination = run(args)
    print(summary.round(4).to_string(index=False))
    print("New results directory:", destination.resolve())


if __name__ == "__main__":
    main()
