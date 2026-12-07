"""Builds method_mae.csv: mean absolute error for every method, area and season.

Run from the repo folder (the one containing app_blend_proto.py), for example in Colab:
    python build_method_mae.py            # all seasons 1990-2024
    python build_method_mae.py 2012 2022  # only some seasons
It saves after every finished season and method, so it is safe to stop and rerun; finished work is skipped.
Commit method_mae.csv to the repo and the app will mark the best method for each season with "(best)".
"""
import functools
import sys
import types
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
COLUMNS = ["kind", "year", "method", "area", "mae", "players"]


def load_app_functions():
    """Loads the forecasting code from app_blend_proto.py without starting Streamlit."""
    def cache(*args, **kwargs):
        if args and callable(args[0]):
            return functools.lru_cache(maxsize=None)(args[0])
        return functools.lru_cache(maxsize=None)

    stub = types.ModuleType("streamlit")
    stub.cache_resource = cache
    stub.cache_data = cache
    stub.set_page_config = lambda **kwargs: None
    stub.session_state = {}
    sys.modules["streamlit"] = stub
    sys.path.insert(0, str(HERE))
    path = HERE / "app_blend_proto.py"
    source = path.read_text(encoding="utf-8").split("def most_and_least_off", 1)[0]
    namespace = {"__name__": "app_blend_functions", "__file__": str(path)}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 1990
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 2024
    app = load_app_functions()
    out = HERE / "method_mae.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=COLUMNS)
    finished = set(zip(done["kind"], done["year"].astype(int), done["method"]))
    jobs = [("Hitter", app["hitter_board"], app["HITTER_METHODS"]),
            ("Pitcher", app["pitcher_board"], app["PITCHER_METHODS"])]
    for kind, board, methods in jobs:
        for year in range(first, last + 1):
            for method in methods:
                if (kind, year, method) in finished:
                    continue
                try:
                    _, errors = board(year, method)
                except Exception as error:
                    print(f"SKIPPED {kind} {year} {method}: {error}")
                    continue
                summary = errors.groupby("Area")["Abs error"].agg(["mean", "size"]).reset_index()
                rows = pd.DataFrame({"kind": kind, "year": year, "method": method, "area": summary["Area"],
                                     "mae": summary["mean"].round(4), "players": summary["size"]})
                done = pd.concat([done, rows], ignore_index=True) if len(done) else rows
                done.to_csv(out, index=False)
                finished.add((kind, year, method))
                print(f"done {kind} {year} {method}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
