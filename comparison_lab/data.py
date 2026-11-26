"""Load the Lahman CSVs and build one clean table per player-season."""
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ["playerID", "yearID"]
CSV_NAMES = ["Batting", "Pitching", "Fielding", "People", "Salaries"]
SHORTENED_SEASONS = (2020,)


def load_raw(data_dir):
    data_dir = Path(data_dir)
    raw = {n: pd.read_csv(data_dir / (n + ".csv"), low_memory=False) for n in CSV_NAMES}
    for name in ["Batting", "Pitching"]:
        if raw[name].teamID.astype(str).str.contains(r"TOT|^\d+TM$", regex=True).any():
            raise ValueError("Aggregate team rows found; resolve these before aggregating stints.")
    return raw


def _add_person_columns(frame, people):
    frame["Age"] = frame.yearID - frame.playerID.map(people.birthYear)
    frame["Age2"] = frame.Age ** 2
    first = frame.playerID.map(people.nameFirst).fillna("")
    last = frame.playerID.map(people.nameLast).fillna("")
    frame["Name"] = (first + " " + last).str.strip()
    return frame


def build_hitters(raw, people):
    cols = ["G", "AB", "H", "2B", "3B", "HR", "BB", "SO", "HBP", "SF"]
    b = raw["Batting"].groupby(KEYS, as_index=False)[cols].sum(min_count=1)
    hbp, sf = b.HBP.fillna(0), b.SF.fillna(0)
    b["PA"] = b.AB + b.BB + hbp + sf
    b["BA"] = b.H / b.AB.replace(0, np.nan)
    b["OBP"] = (b.H + b.BB + hbp) / b.PA.replace(0, np.nan)
    b["SLG"] = (b.H + b["2B"] + 2 * b["3B"] + 3 * b.HR) / b.AB.replace(0, np.nan)
    b["OPS"] = b.OBP + b.SLG
    pos = raw["Fielding"].groupby(KEYS + ["POS"], as_index=False).G.sum()
    pos = pos.sort_values(KEYS + ["G", "POS"], ascending=[True, True, False, True]).drop_duplicates(KEYS)
    b = b.merge(pos[KEYS + ["POS"]], on=KEYS, how="left", validate="one_to_one")
    lg = raw["Batting"].groupby("yearID")[cols].sum()
    league_ops = ((lg.H + lg.BB + lg.HBP) / (lg.AB + lg.BB + lg.HBP + lg.SF)
                  + (lg.H + lg["2B"] + 2 * lg["3B"] + 3 * lg.HR) / lg.AB)
    b["League_OPS"] = b.yearID.map(league_ops)
    return _add_person_columns(b, people)


def build_pitchers(raw, people):
    cols = ["G", "GS", "IPouts", "H", "ER", "BB", "SO", "BFP", "HR"]
    p = raw["Pitching"].groupby(KEYS, as_index=False)[cols].sum(min_count=1)
    outs = p.IPouts.replace(0, np.nan)
    p["ERA"] = 27 * p.ER / outs
    p["K9"] = 27 * p.SO / outs
    p["BB9"] = 27 * p.BB / outs
    p["WHIP"] = 3 * (p.H + p.BB) / outs
    p["K_rate"] = p.SO / p.BFP.replace(0, np.nan)
    p["Starter"] = (p.GS >= 0.5 * p.G).astype(int)
    lg = raw["Pitching"].groupby("yearID")[cols].sum()
    p["League_K_rate"] = p.yearID.map(lg.SO / lg.BFP)
    return _add_person_columns(p, people)


def build_salaries(raw, hitters, pitchers, people):
    counts = raw["Salaries"].groupby(KEYS).size()
    s = raw["Salaries"].merge(counts.rename("records"), on=KEYS, validate="many_to_one")
    s = s.loc[(s.records == 1) & (s.salary > 0), KEYS + ["salary"]].copy()
    s["LogSalary"] = np.log(s.salary)
    median = s.groupby("yearID").salary.median()
    s["LogLeagueMedian"] = np.log(s.yearID.map(median))
    s["SalaryToLeagueMedian"] = s.salary / s.yearID.map(median)
    bat = hitters[KEYS + ["AB", "HR", "OPS"]].rename(columns={c: "Bat_" + c for c in ["AB", "HR", "OPS"]})
    pit_cols = ["IPouts", "ERA", "K9", "BB9", "Starter"]
    pit = pitchers[KEYS + pit_cols].rename(columns={c: "Pitch_" + c for c in pit_cols})
    s = s.merge(bat, on=KEYS, how="left", validate="one_to_one")
    s = s.merge(pit, on=KEYS, how="left", validate="one_to_one")
    s["Had_pitching_data"] = s.Pitch_IPouts.notna().astype(int)
    s["Had_batting_data"] = s.Bat_AB.notna().astype(int)
    return _add_person_columns(s, people), int((counts > 1).sum())


def build_tables(data_dir):
    raw = load_raw(data_dir)
    people = raw["People"].drop_duplicates("playerID").set_index("playerID")
    hitters = build_hitters(raw, people)
    pitchers = build_pitchers(raw, people)
    salaries, ambiguous = build_salaries(raw, hitters, pitchers, people)
    coverage = {n: {"rows": len(raw[n]), "first_year": int(raw[n].yearID.min()), "last_year": int(raw[n].yearID.max())}
                for n in CSV_NAMES if "yearID" in raw[n]}
    coverage["ambiguous_salary_player_years_excluded"] = ambiguous
    return {"hitters": hitters, "pitchers": pitchers, "salaries": salaries}, coverage
