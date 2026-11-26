"""What to predict. Add a new TaskSpec here to test a new target."""
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

HITTER_FEATURES = ("Age", "Age2", "G", "AB", "H", "2B", "3B", "HR", "BB", "SO", "BA", "OBP", "SLG", "OPS", "League_OPS")
PITCHER_FEATURES = ("Age", "Age2", "G", "GS", "IPouts", "ERA", "K9", "BB9", "WHIP", "K_rate", "Starter", "League_K_rate")
SALARY_FEATURES = ("salary", "LogSalary", "Age", "Age2", "LogLeagueMedian", "SalaryToLeagueMedian", "Bat_AB", "Bat_HR", "Bat_OPS",
                   "Pitch_IPouts", "Pitch_ERA", "Pitch_K9", "Pitch_BB9", "Pitch_Starter", "Had_pitching_data", "Had_batting_data")


@dataclass(frozen=True, eq=False)
class TaskSpec:
    name: str
    table: str
    target: str
    baseline: str
    features: Tuple[str, ...]
    lag_cols: Tuple[str, ...]
    cohort: Callable
    outcome_benchmark: Optional[Callable]
    marcel: Optional[dict]
    default_first_test_year: int
    log_target: bool
    clip_low: Optional[float]
    clip_high: Optional[float]
    large_miss: float
    excluded_outcome_years: Tuple[int, ...] = (2020, 2021)


TASKS = {
    "ops": TaskSpec(
        name="ops", table="hitters", target="OPS", baseline="OPS", features=HITTER_FEATURES, lag_cols=("OPS", "PA"),
        cohort=lambda f: (f.AB >= 100) & f.POS.fillna("DH").ne("P"),
        outcome_benchmark=lambda f: (f.G > 70) & f.POS.fillna("DH").ne("P"),
        marcel=dict(rate="OPS", exposure="PA", league="League_OPS", k=1200.0, weights=(5, 4, 3)),
        default_first_test_year=2017, log_target=False, clip_low=0.0, clip_high=None, large_miss=0.15),
    "strikeouts": TaskSpec(
        name="strikeouts", table="pitchers", target="K_rate", baseline="K_rate", features=PITCHER_FEATURES, lag_cols=("K_rate", "BFP"),
        cohort=lambda f: (f.IPouts >= 90) & (f.BFP > 0),
        outcome_benchmark=lambda f: (f.G >= 15) | (f.GS >= 10),
        marcel=dict(rate="K_rate", exposure="BFP", league="League_K_rate", k=300.0, weights=(5, 4, 3)),
        default_first_test_year=2017, log_target=False, clip_low=0.0, clip_high=1.0, large_miss=0.03),
    "salary": TaskSpec(
        name="salary", table="salaries", target="salary", baseline="salary", features=SALARY_FEATURES, lag_cols=("LogSalary",),
        cohort=lambda f: f.salary > 0, outcome_benchmark=None, marcel=None,
        default_first_test_year=2011, log_target=True, clip_low=None, clip_high=None, large_miss=2_000_000.0),
}
