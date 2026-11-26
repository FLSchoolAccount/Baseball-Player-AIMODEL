"""Turn a season table into forecast rows: last season's stats, older seasons, and the Marcel projection."""
import numpy as np
import pandas as pd
from .data import KEYS, SHORTENED_SEASONS

LAGS = (1, 2, 3)


def base_columns(spec):
    return ["Prev_" + c for c in spec.features]


def history_columns(spec):
    cols = base_columns(spec) + [f"{c}_L{k}" for c in spec.lag_cols for k in LAGS]
    return cols + (["Marcel"] if spec.marcel else [])


def _shift(frame, cols, k):
    out = frame[KEYS + list(cols)].copy()
    out["yearID"] += k
    return out.rename(columns={c: f"{c}_L{k}" for c in cols})


def add_marcel(pairs, spec, marcel_k=None):
    m = spec.marcel
    if not m:
        return pairs
    k = float(marcel_k if marcel_k is not None else m["k"])
    num = np.zeros(len(pairs))
    den = np.zeros(len(pairs))
    for lag, weight in zip(LAGS, m["weights"]):
        rate, exposure = pairs[f"{m['rate']}_L{lag}"], pairs[f"{m['exposure']}_L{lag}"]
        ok = (rate.notna() & exposure.notna() & (exposure > 0)).to_numpy()
        num += np.where(ok, weight * exposure.fillna(0).to_numpy() * rate.fillna(0).to_numpy(), 0.0)
        den += np.where(ok, weight * exposure.fillna(0).to_numpy(), 0.0)
    league = pairs["Prev_" + m["league"]].to_numpy()
    pairs["Marcel"] = (num + k * league) / (den + k)
    return pairs


def make_pairs(frame, spec, train_start, marcel_k=None):
    """One row per (player, forecast year). Every feature comes from seasons before the forecast year."""
    previous = frame.loc[spec.cohort(frame), KEYS + ["Name"] + list(spec.features)].copy()
    previous["Input_Year"] = previous.yearID
    previous["yearID"] += 1
    pairs = previous.rename(columns={c: "Prev_" + c for c in spec.features})
    usable = frame.copy()
    usable.loc[usable.yearID.isin(SHORTENED_SEASONS), list(spec.lag_cols)] = np.nan
    for k in LAGS:
        pairs = pairs.merge(_shift(usable, spec.lag_cols, k), on=KEYS, how="left", validate="one_to_one")
    actual = frame[KEYS + [spec.target]].rename(columns={spec.target: "Actual"})
    actual["Outcome_benchmark_eligible"] = True if spec.outcome_benchmark is None else spec.outcome_benchmark(frame)
    pairs = pairs.merge(actual, on=KEYS, how="left", validate="one_to_one")
    keep = (pairs.yearID >= train_start) & ~pairs.yearID.isin(spec.excluded_outcome_years)
    pairs = pairs.loc[keep].copy()
    pairs["Outcome_benchmark_eligible"] = pairs["Outcome_benchmark_eligible"].eq(True)
    pairs = pairs.replace([np.inf, -np.inf], np.nan)
    return add_marcel(pairs, spec, marcel_k)
