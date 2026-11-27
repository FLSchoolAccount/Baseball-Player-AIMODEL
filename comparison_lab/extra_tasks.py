"""Extra comparison_lab tasks: home runs, overall rating (0-99 test scale), ERA, WHIP. OPS is built into the lab.

Import this BEFORE building the lab's argument parser:  from comparison_lab import extra_tasks

TEST SCALE: overall ratings here run from 0 to 99 (MIN_RATING). The website's rating formula in model_updates.py clips at 70,
which hides most hitters at the floor, so this file leaves the same formula uncut at the bottom. The website is not affected.
The two rating formulas copy Formula_OVR from model_updates.py except for the lower bound; keep them in sync if you edit it.
"""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from comparison_lab import run_lab, tasks as T

MIN_RATING = 0.0
MAX_RATING = 99.0


def hitter_formula_ovr(df):
    def num(col):
        return pd.to_numeric(df[col], errors="coerce").fillna(0)
    ab = num("AB").replace(0, np.nan)
    raw = 100 * (
        0.20 * num("OBP") + 0.09 * num("SLG")
        + 0.10 * (num("HR") / ab).fillna(0)
        + 0.06 * np.sqrt(num("HR").clip(lower=0))
        + 0.036 * np.sqrt(num("H").clip(lower=0))
        + 0.00015 * num("BB") - 0.0045 * num("SO") / 10
        + 0.08 * num("BA")
    )
    return raw.clip(MIN_RATING, MAX_RATING).round()


def pitcher_formula_ovr(p):
    workload = ((p.IPouts / 3) / np.where(p.Starter == 1, 180.0, 65.0)).clip(0, 1)
    raw = (83 + 5 * (p.League_ERA - p.ERA) + (p.K9 - p.League_K9)
           - 1.5 * (p.BB9 - p.League_BB9) - 3 * (p.WHIP - p.League_WHIP) + 0.5 * workload)
    return raw.clip(MIN_RATING, MAX_RATING)


def add_extra_columns(tables, data_dir):
    h, p = tables["hitters"], tables["pitchers"]
    h["HR_rate"] = h.HR / h.PA.replace(0, np.nan)
    totals = h.groupby("yearID")[["HR", "PA"]].sum()
    h["League_HR_rate"] = h.yearID.map(totals.HR / totals.PA)
    h["Formula_OVR"] = hitter_formula_ovr(h)
    regulars = h.loc[(h.AB >= 100) & h.POS.fillna("DH").ne("P")]
    h["League_Formula_OVR"] = h.yearID.map(regulars.groupby("yearID").Formula_OVR.mean())

    raw = pd.read_csv(Path(data_dir) / "Pitching.csv", usecols=["yearID", "IPouts", "ER", "SO", "BB", "H"])
    t = raw.groupby("yearID").sum(numeric_only=True)
    league = pd.DataFrame({"League_ERA": 27 * t.ER / t.IPouts, "League_K9": 27 * t.SO / t.IPouts,
                           "League_BB9": 27 * t.BB / t.IPouts, "League_WHIP": 3 * (t.H + t.BB) / t.IPouts})
    p = p.join(league, on="yearID")
    p["Formula_OVR"] = pitcher_formula_ovr(p)
    qualified = p.loc[(p.IPouts >= 90) & (p.BFP > 0)]
    p["League_Formula_OVR"] = p.yearID.map(qualified.groupby("yearID").Formula_OVR.mean())
    tables["hitters"], tables["pitchers"] = h, p
    return tables


if not hasattr(run_lab, "_lab_original_build_tables"):
    run_lab._lab_original_build_tables = run_lab.build_tables


def _build_tables_with_extras(data_dir):
    tables, coverage = run_lab._lab_original_build_tables(data_dir)
    return add_extra_columns(tables, data_dir), coverage


run_lab.build_tables = _build_tables_with_extras

ops, strikeouts = T.TASKS["ops"], T.TASKS["strikeouts"]
hit, pit = T.HITTER_FEATURES, T.PITCHER_FEATURES
T.TASKS.update({
    "home_runs": replace(ops, name="home_runs", target="HR", baseline="HR", features=hit + ("HR_rate", "League_HR_rate"),
                         lag_cols=("HR", "PA"), marcel=None, large_miss=10.0),
    "ovr_hitter": replace(ops, name="ovr_hitter", target="Formula_OVR", baseline="Formula_OVR",
                          features=hit + ("Formula_OVR", "League_Formula_OVR"), lag_cols=("Formula_OVR", "PA"),
                          marcel=dict(rate="Formula_OVR", exposure="PA", league="League_Formula_OVR", k=1200.0, weights=(5, 4, 3)),
                          clip_low=MIN_RATING, clip_high=MAX_RATING, large_miss=10.0),
    "era": replace(strikeouts, name="era", target="ERA", baseline="ERA", features=pit + ("League_ERA", "League_WHIP"),
                   lag_cols=("ERA", "IPouts"),
                   marcel=dict(rate="ERA", exposure="IPouts", league="League_ERA", k=400.0, weights=(5, 4, 3)),
                   clip_low=0.0, clip_high=None, large_miss=1.0),
    "whip": replace(strikeouts, name="whip", target="WHIP", baseline="WHIP", features=pit + ("League_ERA", "League_WHIP"),
                    lag_cols=("WHIP", "IPouts"),
                    marcel=dict(rate="WHIP", exposure="IPouts", league="League_WHIP", k=400.0, weights=(5, 4, 3)),
                    clip_low=0.0, clip_high=None, large_miss=0.25),
    "ovr_pitcher": replace(strikeouts, name="ovr_pitcher", target="Formula_OVR", baseline="Formula_OVR",
                           features=pit + ("League_ERA", "League_WHIP", "Formula_OVR", "League_Formula_OVR"),
                           lag_cols=("Formula_OVR", "IPouts"),
                           marcel=dict(rate="Formula_OVR", exposure="IPouts", league="League_Formula_OVR", k=400.0, weights=(5, 4, 3)),
                           clip_low=MIN_RATING, clip_high=MAX_RATING, large_miss=10.0),
})
