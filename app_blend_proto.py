"""Streamlit prototype: PlayerPerformanceModelv1 blend forecasts with colored tables, graphs, error tables and player career pages.
The pitcher salary and contract code is unchanged from app.py."""
import random
import sys
from pathlib import Path
from urllib.parse import quote
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import model_updates as dl

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
from comparison_lab import run_lab, extra_tasks  # noqa: F401  (extra_tasks adds the 0-99 OVR columns)
from comparison_lab.features import make_pairs
from comparison_lab.tasks import TASKS
from comparison_lab.models import build_model

st.set_page_config(page_title="Baseball Player Ratings", layout="wide")
YEARS = list(range(1990, 2025))
if st.session_state.get("rating_model_version") != dl.MODEL_VERSION:
    for key in ["pitcher_df", "hitter_df", "salary_df"]:
        st.session_state.pop(key, None)
    st.session_state["rating_model_version"] = dl.MODEL_VERSION
if "page" not in st.session_state:
    st.session_state["page"] = "home"


def go_to(page_name):
    st.session_state["page"] = page_name


def back_home_button():
    st.button("Back to Home", on_click=go_to, args=("home",), key=f"back_home_{st.session_state['page']}")


def render_home():
    top_left, top_right = st.columns([8, 1])
    with top_right:
        if st.button("About", key="about_button_home", help="About this project"):
            st.session_state["show_about"] = not st.session_state.get("show_about", False)
    st.title("Baseball Player Ratings & Projections")
    st.caption("Blend forecasts (Ridge + Marcel, or Ridge + random forest) trained on Lahman batting/pitching/salary data. Pick a tool below to get started.")
    if st.session_state.get("show_about", False):
        with st.expander("About This Project", expanded=True):
            st.write(
                "Hi, I'm FL -- a high school student with a passion for baseball, data, and "
                "building things. This project started as a way to combine two things I love: "
                "baseball statistics and machine learning. I wanted to see if I could take decades "
                "of real MLB data and use it to predict player ratings, project future performance, "
                "and estimate salaries -- the kind of thing you'd see in a sports video game, but "
                "built from scratch with real historical data and my own rating formulas. HI YF!"
            )
            st.write(
                "I built the models using Python, pandas, and scikit-learn (random forest "
                "regression), starting in Google Colab before turning it into this interactive "
                "website with Streamlit. Along the way I also added a lineup-drafting minigame "
                "because stats are more fun when you can actually play with them."
            )
            st.write("Thanks for checking out the site!")
    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)
    col5, _ = st.columns(2)
    with col1:
        st.subheader("Pitcher Ratings")
        st.write("Compare preseason blend forecasts with end-of-season pitcher ratings.")
        st.button("Open Pitcher Ratings", key="open_pitchers", on_click=go_to, args=("pitchers",))
    with col2:
        st.subheader("Hitter Ratings")
        st.write("Compare preseason blend forecasts with end-of-season hitter ratings and future projections.")
        st.button("Open Hitter Ratings", key="open_hitters", on_click=go_to, args=("hitters",))
    with col3:
        st.subheader("Pitcher Salary & Contracts")
        st.write("Predict next-season salary and contract length for pitchers.")
        st.button("Open Salary & Contracts", key="open_salary", on_click=go_to, args=("salary",))
    with col4:
        st.subheader("Player OVR History")
        st.write("Look up a hitter's End-of-Season OVR across seasons.")
        st.button("Open Player History", key="open_history", on_click=go_to, args=("history",))
    with col5:
        st.subheader("Build Your Lineup (Minigame)")
        st.write("Blind-draft a 9-man lineup by position, then see your simulated 162-game record.")
        st.button("Play Build Your Lineup", key="open_game", on_click=go_to, args=("game",), type="primary")


# ----------------------------------------------------------------------------
# Blend forecasts (PlayerPerformanceModelv1) used by the hitter and pitcher pages
# ----------------------------------------------------------------------------
TRAIN_START = 1873
V1 = "PlayerPerformanceModelv1"       # OPS, HR, K%, ERA, WHIP and OVR forecasts
FALLBACK = "blend:ridge+forest"       # Projected OVR and Potential (Marcel has no version of these)
TREES = 100
MIN_HITTER_GAMES = 70
MIN_HITTER_AB = 0
MIN_PITCHER_G = 15
MIN_PITCHER_GS = 10
MIN_PITCHER_IP = 0
GREEN_RGB = (34, 160, 70)             # forecast equals Formula OVR
YELLOW_RGB = (230, 167, 0)            # forecast below Formula OVR (underpredicted)
BLUE_RGB = (30, 144, 255)             # forecast above Formula OVR (overpredicted)
GRADIENT_RANGE = 10                   # rating points off at which the color is fully yellow or blue
APP_URL = "https://playerprojectionaiprototype.streamlit.app"   # used to build player-page links
PITCHER_BAT_MIN_AB = 130              # career page: a pitcher's batting seasons show only with at least this many AB
HITTER_PITCH_MIN_OUTS = 60            # career page: a hitter's pitching seasons show only with at least 20 IP
BOARD_VERSION = 3                     # bump to force cached boards to rebuild after a forecast change
HITTER_OVR_GATE = (44.0, 53.6)        # hitter OVR: blend weight is 1 at/below 44, 0 at/above 53.6 (cutoffs from 2005-2011 forecasts)
SINGLE_MODELS = {"Random forest": "forest", "Linear (Ridge)": "ridge", "Previous season": "previous"}
HITTER_METHODS = ["Blend + gated", "Blend", "Random forest", "Linear (Ridge)", "Previous season"]
PITCHER_METHODS = ["Blend", "Random forest", "Linear (Ridge)", "Previous season"]
METHOD_HELP = {
    "Blend + gated": "Default for hitters. Same as Blend, except hitter OVR for low-rated players leans on the Ridge + forest "
                     "forecast (fully at a forecast of 44 or below, none above 53.6).",
    "Blend": "Ridge + Marcel for the stat and OVR forecasts (HR uses Ridge + forest); Ridge + random forest for Projected OVR and Potential.",
    "Random forest": "A random forest on last season's stats, used for every forecast on this page.",
    "Linear (Ridge)": "Ridge regression on last season's stats, used for every forecast on this page.",
    "Previous season": "No learning: last season's value is carried forward for every forecast on this page.",
}


@st.cache_resource(show_spinner=False)
def _lab():
    tables, _ = run_lab.build_tables(str(APP_DIR))
    bat = pd.read_csv(APP_DIR / "Batting.csv", usecols=["playerID", "yearID", "stint", "teamID", "AB", "R", "RBI", "SB"])
    pit = pd.read_csv(APP_DIR / "Pitching.csv", usecols=["playerID", "yearID", "stint", "teamID", "IPouts", "W", "L", "SV"])
    people_cols = ["playerID", "nameFirst", "nameLast", "birthYear", "birthCountry", "debut", "finalGame", "bats", "throws"]
    people = (pd.read_csv(APP_DIR / "People.csv", usecols=lambda c: c in people_cols)
                .drop_duplicates("playerID").set_index("playerID"))
    hit_team = (bat.sort_values("AB", ascending=False).drop_duplicates(["playerID", "yearID"])
                   .rename(columns={"teamID": "Team"})[["playerID", "yearID", "Team"]])
    pit_team = (pit.sort_values("IPouts", ascending=False).drop_duplicates(["playerID", "yearID"])
                   .rename(columns={"teamID": "Team"})[["playerID", "yearID", "Team"]])
    return {"tables": tables, "hit_team": hit_team, "pit_team": pit_team, "bat": bat, "pit": pit, "people": people,
            "last_year": int(tables["hitters"].yearID.max()), "pairs": {}, "targets": {}}


def get_pairs(task):
    lab = _lab()
    if task not in lab["pairs"]:
        lab["pairs"][task] = make_pairs(lab["tables"][TASKS[task].table], TASKS[task], TRAIN_START)
    return lab["pairs"][task]


def stat_forecast(task, year, model_name=V1):
    """Forecast of one stat (PlayerPerformanceModelv1 unless another model is named), trained only on seasons before `year`."""
    spec, pairs = TASKS[task], get_pairs(task)
    train = pairs[(pairs.yearID < year) & pairs.Actual.notna()]
    test = pairs[pairs.yearID == year].copy()
    model = build_model(model_name, {"trees": TREES})
    model.fit(train, spec)
    test["Forecast"] = pd.Series(model.predict(test, spec), index=test.index).clip(
        lower=spec.clip_low, upper=spec.clip_high)
    return test[["playerID", "Forecast", "Actual"]]


def gated_ovr(task, year, v1_piece, gate):
    """Low-rated players lean on the Ridge + forest blend; everyone else keeps the v1 forecast.
    The weight on the blend is 1 where the average of the two forecasts is at or below gate[0], 0 at or above gate[1]."""
    low, high = gate
    other = stat_forecast(task, year, FALLBACK)[["playerID", "Forecast"]].rename(columns={"Forecast": "Blend"})
    merged = v1_piece.merge(other, on="playerID", how="left")
    blend = merged["Blend"].fillna(merged["Forecast"])
    avg = (merged["Forecast"] + blend) / 2
    weight = ((high - avg) / (high - low)).clip(0, 1)
    merged["Forecast"] = weight * blend + (1 - weight) * merged["Forecast"]
    return merged[["playerID", "Forecast", "Actual"]]


def model_settings(method, is_hitter):
    """Returns (single model name or None, gate or None) for a dropdown choice."""
    if method in SINGLE_MODELS:
        return SINGLE_MODELS[method], None
    return None, (HITTER_OVR_GATE if (is_hitter and method == "Blend + gated") else None)


def qualified_mask(frame, table):
    if table == "hitters":
        return (frame.G > MIN_HITTER_GAMES) & (frame.AB >= MIN_HITTER_AB) & frame.POS.fillna("DH").ne("P")
    return ((frame.G >= MIN_PITCHER_G) | (frame.GS >= MIN_PITCHER_GS)) & (frame.IPouts / 3 >= MIN_PITCHER_IP)


def future_targets(task, potential_offsets):
    """Formula OVR in later seasons for each forecast row (2020 and non-qualified seasons skipped)."""
    lab = _lab()
    key = (task, tuple(potential_offsets))
    if key in lab["targets"]:
        return lab["targets"][key]
    pairs, frame = get_pairs(task), lab["tables"][TASKS[task].table]
    ovr = frame[["playerID", "yearID", "Formula_OVR"]].copy()
    ovr.loc[(ovr.yearID == 2020) | ~qualified_mask(frame, TASKS[task].table), "Formula_OVR"] = np.nan
    out = pairs[["playerID", "yearID"]].copy()
    for k in sorted(set([1] + list(potential_offsets))):
        shifted = ovr.rename(columns={"Formula_OVR": f"F{k}"}).assign(yearID=ovr.yearID - k)
        out = out.merge(shifted, on=["playerID", "yearID"], how="left")
    pot_cols = [f"F{k}" for k in potential_offsets]
    years = pairs.yearID.to_numpy()
    result = pd.DataFrame({
        "Projected": out["F1"].where(years + 1 <= lab["last_year"]),
        "Potential": out[pot_cols].max(axis=1).where(years + max(potential_offsets) <= lab["last_year"])})
    lab["targets"][key] = result
    return result


def future_forecast(task, year, kind, horizon, potential_offsets, model_name=FALLBACK):
    """Projected OVR (next season) or Potential (best of the window), trained only on outcomes known before `year`."""
    spec, pairs = TASKS[task], get_pairs(task)
    target = future_targets(task, potential_offsets)[kind].to_numpy()
    usable = (pairs.yearID.to_numpy() + horizon <= year - 1) & ~np.isnan(target)
    train = pairs[usable].assign(Actual=target[usable])
    test = pairs[pairs.yearID == year].copy()
    model = build_model(model_name, {"trees": TREES})
    model.fit(train, spec)
    test["Forecast"] = pd.Series(model.predict(test, spec), index=test.index).clip(
        lower=spec.clip_low, upper=spec.clip_high)
    test["Actual"] = target[(pairs.yearID == year).to_numpy()]
    return test[["playerID", "Forecast", "Actual"]]


def collect(year, stat_tasks, ovr_task, potential_offsets, gate=None, single=None):
    wide = None
    stat_model = single or V1
    future_model = single or FALLBACK
    pieces = {name: stat_forecast(task, year, stat_model) for name, task in {**stat_tasks, "OVR": ovr_task}.items()}
    if gate is not None and single is None:
        pieces["OVR"] = gated_ovr(ovr_task, year, pieces["OVR"], gate)
    pieces["Projected"] = future_forecast(ovr_task, year, "Projected", 1, potential_offsets, future_model)
    pieces["Potential"] = future_forecast(ovr_task, year, "Potential", 3, potential_offsets, future_model)
    for name, piece in pieces.items():
        piece = piece.rename(columns={"Forecast": f"{name}_f", "Actual": f"{name}_a"})
        wide = piece if wide is None else wide.merge(piece, on="playerID", how="inner")
    for name in ["OVR", "Projected", "Potential"]:
        wide[f"{name}_f"] = wide[f"{name}_f"].round()
        wide[f"{name}_a"] = wide[f"{name}_a"].round()
    wide["Potential_f"] = np.maximum(wide["Potential_f"], wide["OVR_f"])
    return wide


def long_errors(d, position, areas, weight):
    parts = []
    for area, (f, a) in areas.items():
        part = pd.DataFrame({"Position": position, "Area": area, "playerID": d.playerID, "Player": d.Name, "Team": d.Team,
                             "Forecast": d[f], "Actual": d[a], "Weight": weight})
        part["Error"] = part.Forecast - part.Actual
        part["Abs error"] = part.Error.abs()
        parts.append(part.dropna(subset=["Actual", "Forecast"]))
    return pd.concat(parts, ignore_index=True)


def hitter_board(year, method="Blend + gated"):
    lab = _lab()
    single, gate = model_settings(method, True)
    hitters_all = lab["tables"]["hitters"]
    h = hitters_all[(hitters_all.yearID == year) & (hitters_all.G > MIN_HITTER_GAMES)
                    & (hitters_all.AB >= MIN_HITTER_AB) & hitters_all.POS.fillna("DH").ne("P")]
    h = h.merge(lab["hit_team"], on=["playerID", "yearID"], how="left")
    w = collect(year, {"OPS": "ops", "HR": "home_runs"}, "ovr_hitter", (1, 2, 3), gate=gate, single=single)
    d = h.merge(w, on="playerID", how="inner")
    table = pd.DataFrame({
        "playerID": d.playerID, "Name": d.Name, "Team": d.Team, "Age": d.Age, "G": d.G, "AB": d.AB,
        "Forecast OPS": d.OPS_f, "Actual OPS": d.OPS_a, "Forecast HR": d.HR_f, "Actual HR": d.HR_a,
        "OVR": d.OVR_f, "Formula OVR": d.OVR_a, "Projected OVR": d.Projected_f, "Potential": d.Potential_f,
    }).sort_values("Formula OVR", ascending=False).reset_index(drop=True)
    areas = {"OPS": ("OPS_f", "OPS_a"), "HR": ("HR_f", "HR_a"), "OVR": ("OVR_f", "OVR_a"),
             "Projected OVR (next season)": ("Projected_f", "Projected_a"),
             "Potential (best of next 3)": ("Potential_f", "Potential_a")}
    return table, long_errors(d, "Hitter", areas, d.AB)


def pitcher_board(year, method="Blend"):
    lab = _lab()
    single, gate = model_settings(method, False)
    pitchers_all = lab["tables"]["pitchers"]
    q = pitchers_all[(pitchers_all.yearID == year)
                     & ((pitchers_all.G >= MIN_PITCHER_G) | (pitchers_all.GS >= MIN_PITCHER_GS))
                     & (pitchers_all.IPouts / 3 >= MIN_PITCHER_IP)]
    q = q.merge(lab["pit_team"], on=["playerID", "yearID"], how="left")
    w = collect(year, {"K%": "strikeouts", "ERA": "era", "WHIP": "whip"}, "ovr_pitcher", (0, 1, 2, 3), gate=gate, single=single)
    d = q.merge(w, on="playerID", how="inner")
    for col in ["K%_f", "K%_a"]:
        d[col] = d[col] * 100
    d["IP"] = d.IPouts / 3
    table = pd.DataFrame({
        "playerID": d.playerID, "Name": d.Name, "Team": d.Team, "Age": d.Age, "G": d.G, "IP": d.IP.round(1),
        "Forecast K%": d["K%_f"], "Actual K%": d["K%_a"], "Forecast ERA": d.ERA_f, "Actual ERA": d.ERA_a,
        "Forecast WHIP": d.WHIP_f, "Actual WHIP": d.WHIP_a,
        "OVR": d.OVR_f, "Formula OVR": d.OVR_a, "Projected OVR": d.Projected_f, "Potential": d.Potential_f,
    }).sort_values("Formula OVR", ascending=False).reset_index(drop=True)
    areas = {"K%": ("K%_f", "K%_a"), "ERA": ("ERA_f", "ERA_a"), "WHIP": ("WHIP_f", "WHIP_a"),
             "OVR": ("OVR_f", "OVR_a"), "Projected OVR (next season)": ("Projected_f", "Projected_a"),
             "Potential (best of this + next 3)": ("Potential_f", "Potential_a")}
    return table, long_errors(d, "Pitcher", areas, d.IP)


@st.cache_data(show_spinner=False)
def cached_hitter_board(year, method, version):
    return hitter_board(year, method)


@st.cache_data(show_spinner=False)
def cached_pitcher_board(year, method, version):
    return pitcher_board(year, method)


def area_forecast(kind, area, year, method):
    """Forecast of one area for every player under one method (same steps as the boards)."""
    is_hitter = kind == "Hitter"
    single, gate = model_settings(method, is_hitter)
    stat_model = single or V1
    future_model = single or FALLBACK
    ovr_task = "ovr_hitter" if is_hitter else "ovr_pitcher"
    offsets = (1, 2, 3) if is_hitter else (0, 1, 2, 3)
    stat_tasks = {"OPS": "ops", "HR": "home_runs"} if is_hitter else {"K%": "strikeouts", "ERA": "era", "WHIP": "whip"}

    def ovr_piece():
        piece = stat_forecast(ovr_task, year, stat_model)
        if gate is not None and single is None:
            piece = gated_ovr(ovr_task, year, piece, gate)
        return piece[["playerID", "Forecast"]]

    if area in stat_tasks:
        piece = stat_forecast(stat_tasks[area], year, stat_model)[["playerID", "Forecast"]]
        return piece.assign(Forecast=piece.Forecast * 100) if area == "K%" else piece
    if area == "OVR":
        piece = ovr_piece()
        return piece.assign(Forecast=piece.Forecast.round())
    if area.startswith("Projected"):
        piece = future_forecast(ovr_task, year, "Projected", 1, offsets, future_model)[["playerID", "Forecast"]]
        return piece.assign(Forecast=piece.Forecast.round())
    piece = future_forecast(ovr_task, year, "Potential", 3, offsets, future_model)[["playerID", "Forecast"]]
    both = piece.merge(ovr_piece().rename(columns={"Forecast": "OVR_f"}), on="playerID", how="inner")
    return both.assign(Forecast=np.maximum(both.Forecast.round(), both.OVR_f.round()))[["playerID", "Forecast"]]


@st.cache_data(show_spinner=False)
def cached_area_forecast(kind, area, year, method, version):
    return area_forecast(kind, area, year, method)


def render_method_comparison(kind, year, area, all_errors, team):
    methods = HITTER_METHODS if kind == "Hitter" else PITCHER_METHODS
    base = all_errors.loc[all_errors["Area"] == area, ["playerID", "Player", "Team", "Actual"]]
    frames = []
    with st.spinner(f"Training every method for {area} in {year}..."):
        for method in methods:
            forecast = cached_area_forecast(kind, area, year, method, BOARD_VERSION)
            frames.append(base.merge(forecast, on="playerID", how="inner").assign(Method=method))
    data = pd.concat(frames, ignore_index=True).dropna(subset=["Forecast", "Actual"])
    data["Error"] = data["Forecast"] - data["Actual"]
    data["Abs error"] = data["Error"].abs()
    shown = data if team == "All teams" else data[data["Team"] == team]
    summary = (data.groupby("Method").agg(**{"Mean absolute error": ("Abs error", "mean"), "Average signed error": ("Error", "mean")})
                   .reindex(methods).round(3).reset_index())
    left, right = st.columns([3, 1])
    with left:
        fig = px.scatter(shown, x="Actual", y="Forecast", color="Method", opacity=0.55,
                         hover_data=["Player", "Team"], category_orders={"Method": methods},
                         title=f"{year} {kind} {area}: every player under every method")
        low, high = float(min(shown.Forecast.min(), shown.Actual.min())), float(max(shown.Forecast.max(), shown.Actual.max()))
        fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(dash="dash"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Each dot is one player's forecast under one method. Dots on the dashed line were forecast exactly; "
                   "spread around the line is error.")
    with right:
        st.write(f"League mean absolute error, {year} {area}")
        st.dataframe(summary, hide_index=True, use_container_width=True)
        best = summary.loc[summary["Mean absolute error"].idxmin(), "Method"]
        st.caption(f"Lowest error: {best}. Based on {data['playerID'].nunique():,} players in the whole league, even if a team is selected.")


def most_and_least_off(errors, n=5):
    """Biggest misses and closest calls for every area (ties go to the player with more playing time)."""
    keys = ["Position", "Area"]
    cols = keys + ["playerID", "Player", "Team", "Forecast", "Actual", "Error", "Abs error"]
    most = errors.sort_values(keys + ["Abs error", "Weight"], ascending=[True, True, False, False]).groupby(keys, sort=False).head(n)
    least = errors.sort_values(keys + ["Abs error", "Weight"], ascending=[True, True, True, False]).groupby(keys, sort=False).head(n)
    return most[cols].round(3).reset_index(drop=True), least[cols].round(3).reset_index(drop=True)


def _blend_rgb(start, end, t):
    return tuple(round(a + (b - a) * t) for a, b in zip(start, end))


def ovr_text_style(diff):
    """Green when the forecast is exact, fading to yellow as it underpredicts and to blue as it overpredicts."""
    if pd.isna(diff):
        return ""
    t = min(abs(diff) / GRADIENT_RANGE, 1.0)
    end = BLUE_RGB if diff > 0 else YELLOW_RGB
    r, g, b = _blend_rgb(GREEN_RGB, end, t)
    return f"color: #{r:02x}{g:02x}{b:02x}; font-weight: bold"


def color_ovr(df):
    styles = pd.DataFrame("", index=df.index, columns=df.columns)
    styles["OVR"] = (df["OVR"] - df["Formula OVR"]).map(ovr_text_style)
    return styles


HITTER_FORMATS = {"Age": "{:.0f}", "Forecast OPS": "{:.3f}", "Actual OPS": "{:.3f}", "Forecast HR": "{:.1f}",
                  "OVR": "{:.0f}", "Formula OVR": "{:.0f}", "Projected OVR": "{:.0f}", "Potential": "{:.0f}"}
PITCHER_FORMATS = {"Age": "{:.0f}", "Forecast K%": "{:.1f}", "Actual K%": "{:.1f}", "Forecast ERA": "{:.2f}",
                   "Actual ERA": "{:.2f}", "Forecast WHIP": "{:.3f}", "Actual WHIP": "{:.3f}",
                   "OVR": "{:.0f}", "Formula OVR": "{:.0f}", "Projected OVR": "{:.0f}", "Potential": "{:.0f}"}
HITTER_GRAPH_COLUMNS = ["OVR", "Formula OVR", "Projected OVR", "Potential", "Potential minus OVR", "OVR minus Formula OVR",
                        "Forecast OPS", "Actual OPS", "Forecast HR", "Actual HR", "Age"]
PITCHER_GRAPH_COLUMNS = ["OVR", "Formula OVR", "Projected OVR", "Potential", "Potential minus OVR", "OVR minus Formula OVR",
                         "Forecast K%", "Actual K%", "Forecast ERA", "Actual ERA", "Forecast WHIP", "Actual WHIP", "Age"]


def blend_explanation():
    st.caption(
        "Every forecast uses only data from earlier seasons; choose the prediction method below. Formula OVR is the rating "
        "calculated from the selected season's actual statistics. The OVR text is green when the forecast matches Formula OVR, "
        "fades to yellow as it underpredicts and to blue as it overpredicts (fully yellow or blue at 10 or more points off). "
        "Projected OVR is the forecast for the following season; Potential is the best forecast rating over the "
        "next 3 seasons (hitters) or this season plus the next 3 (pitchers). Forecasts are rounded to whole ratings."
    )


@st.cache_data(show_spinner=False)
def load_method_mae():
    path = APP_DIR / "method_mae.csv"
    return pd.read_csv(path) if path.exists() else None


def best_method(kind, year, methods):
    """Method with the lowest average rank across all areas for one season, judged on that season's actual results."""
    mae = load_method_mae()
    if mae is None:
        return None, None
    sub = mae[(mae["kind"] == kind) & (mae["year"] == year) & mae["method"].isin(methods)]
    if sub.empty or sub["method"].nunique() < len(methods):
        return None, None
    sub = sub.assign(rank=sub.groupby("area")["mae"].rank(method="average"))
    avg_rank = sub.groupby("method")["rank"].mean().reindex(methods)
    return avg_rank.idxmin(), avg_rank


def pick_method(kind, year, methods, key_prefix):
    best, avg_rank = best_method(kind, year, methods)
    labels = {m: (f"{m} (best)" if m == best else m) for m in methods}
    method = st.selectbox("Prediction method", methods, index=methods.index(best) if best else 0,
                          format_func=lambda m: labels[m], key=f"{key_prefix}_{year}")
    st.caption(METHOD_HELP[method])
    if best:
        ranks = ", ".join(f"{m} {avg_rank[m]:.2f}" for m in avg_rank.sort_values().index)
        st.caption(f"(best) = lowest average rank across all forecast areas in {year}, judged on that season's actual results, "
                   f"so it shows which method would have done best, not which to trust in advance. Average ranks (lower is better): {ranks}.")
    else:
        st.caption(f"No saved results for {year} yet. Run build_method_mae.py to add the (best) label.")
    return method


# ----------------------------------------------------------------------------
# Clickable player names and the full-career player page
# ----------------------------------------------------------------------------
NAME_LINK = st.column_config.LinkColumn("Name", display_text=r"#(.*)$")
PLAYER_LINK = st.column_config.LinkColumn("Player", display_text=r"#(.*)$")


def player_link(player_id, name):
    """Link to this app's career page; the name after # is what the table displays."""
    return f"{APP_URL}/?player={quote(str(player_id))}#{quote(str(name))}"


def link_players(df, name_col, id_col="playerID"):
    out = df.copy()
    out[name_col] = [player_link(p, n) for p, n in zip(out[id_col], out[name_col])]
    return out.drop(columns=[id_col])


def _join_teams(raw):
    return raw.groupby("yearID").teamID.agg(lambda s: "/".join(dict.fromkeys(s))).rename("Team").reset_index()


def hitter_history(h, bat):
    if h.empty:
        return pd.DataFrame(), pd.DataFrame()
    extra = bat.groupby("yearID").agg(R=("R", "sum"), RBI=("RBI", "sum"), SB=("SB", "sum")).reset_index()
    seasons = h[["yearID", "Age", "POS", "G", "AB", "H", "2B", "3B", "HR", "BB", "SO", "HBP", "SF",
                 "BA", "OBP", "SLG", "OPS", "Formula_OVR"]].copy()
    seasons = seasons.merge(extra, on="yearID", how="left").merge(_join_teams(bat), on="yearID", how="left")
    seasons = seasons.rename(columns={"yearID": "Season", "POS": "Pos", "Formula_OVR": "Formula OVR"})
    t = seasons[["G", "AB", "R", "H", "2B", "3B", "HR", "RBI", "SB", "BB", "SO", "HBP", "SF"]].sum()
    pa = t["AB"] + t["BB"] + t["HBP"] + t["SF"]
    ab = t["AB"] if t["AB"] > 0 else np.nan
    obp = (t["H"] + t["BB"] + t["HBP"]) / pa if pa > 0 else np.nan
    slg = (t["H"] + t["2B"] + 2 * t["3B"] + 3 * t["HR"]) / ab
    career = {"Season": "Career", "Team": "", "Pos": "", **{c: t[c] for c in ["G", "AB", "R", "H", "2B", "3B", "HR", "RBI", "SB", "BB", "SO"]},
              "BA": t["H"] / ab, "OBP": obp, "SLG": slg, "OPS": obp + slg}
    cols = ["Season", "Team", "Age", "Pos", "G", "AB", "R", "H", "2B", "3B", "HR", "RBI", "SB", "BB", "SO", "BA", "OBP", "SLG", "OPS", "Formula OVR"]
    shown = seasons.assign(Season=seasons.Season.astype(str))
    shown = pd.concat([shown, pd.DataFrame([career])], ignore_index=True)[cols]
    return seasons, shown


def pitcher_history(p, pit):
    if p.empty:
        return pd.DataFrame(), pd.DataFrame()
    extra = pit.groupby("yearID").agg(W=("W", "sum"), L=("L", "sum"), SV=("SV", "sum")).reset_index()
    seasons = p[["yearID", "Age", "G", "GS", "IPouts", "H", "ER", "HR", "BB", "SO", "BFP",
                 "ERA", "WHIP", "K9", "BB9", "K_rate", "Formula_OVR"]].copy()
    seasons = seasons.merge(extra, on="yearID", how="left").merge(_join_teams(pit), on="yearID", how="left")
    seasons["IP"] = seasons.IPouts / 3
    seasons["K%"] = seasons.K_rate * 100
    seasons = seasons.rename(columns={"yearID": "Season", "K9": "K/9", "BB9": "BB/9", "Formula_OVR": "Formula OVR"})
    t = seasons[["W", "L", "SV", "G", "GS", "IPouts", "H", "ER", "HR", "BB", "SO", "BFP"]].sum()
    outs = t["IPouts"] if t["IPouts"] > 0 else np.nan
    bfp = t["BFP"] if t["BFP"] > 0 else np.nan
    career = {"Season": "Career", "Team": "", **{c: t[c] for c in ["W", "L", "SV", "G", "GS", "H", "ER", "HR", "BB", "SO"]},
              "IP": t["IPouts"] / 3, "ERA": 27 * t["ER"] / outs, "WHIP": 3 * (t["H"] + t["BB"]) / outs,
              "K/9": 27 * t["SO"] / outs, "BB/9": 27 * t["BB"] / outs, "K%": 100 * t["SO"] / bfp}
    cols = ["Season", "Team", "Age", "W", "L", "SV", "G", "GS", "IP", "H", "ER", "HR", "BB", "SO", "ERA", "WHIP", "K/9", "BB/9", "K%", "Formula OVR"]
    shown = seasons.assign(Season=seasons.Season.astype(str))
    shown = pd.concat([shown, pd.DataFrame([career])], ignore_index=True)[cols]
    return seasons, shown


@st.cache_data(show_spinner=False)
def load_player(player_id):
    lab = _lab()
    tables = lab["tables"]
    h = tables["hitters"][tables["hitters"].playerID == player_id].sort_values("yearID")
    p = tables["pitchers"][tables["pitchers"].playerID == player_id].sort_values("yearID")
    # Pitchers' incidental batting and hitters' incidental pitching are hidden; players who really do both keep both.
    h_keep = h[h.POS.fillna("DH").ne("P") | (h.AB >= PITCHER_BAT_MIN_AB)]
    p_keep = p[p.IPouts >= HITTER_PITCH_MIN_OUTS]
    if not (h_keep.empty and p_keep.empty):
        h, p = h_keep, p_keep
    bat = lab["bat"][lab["bat"].playerID == player_id].sort_values(["yearID", "stint"])
    pit = lab["pit"][lab["pit"].playerID == player_id].sort_values(["yearID", "stint"])
    people = lab["people"]
    bio = people.loc[player_id].to_dict() if player_id in people.index else {}
    return {"bio": bio, "hitting": hitter_history(h, bat), "pitching": pitcher_history(p, pit)}


HIT_PAGE_FORMATS = {"Age": "{:.0f}", "G": "{:.0f}", "AB": "{:.0f}", "R": "{:.0f}", "H": "{:.0f}", "2B": "{:.0f}", "3B": "{:.0f}",
                    "HR": "{:.0f}", "RBI": "{:.0f}", "SB": "{:.0f}", "BB": "{:.0f}", "SO": "{:.0f}", "BA": "{:.3f}",
                    "OBP": "{:.3f}", "SLG": "{:.3f}", "OPS": "{:.3f}", "Formula OVR": "{:.0f}"}
PIT_PAGE_FORMATS = {"Age": "{:.0f}", "W": "{:.0f}", "L": "{:.0f}", "SV": "{:.0f}", "G": "{:.0f}", "GS": "{:.0f}", "IP": "{:.1f}",
                    "H": "{:.0f}", "ER": "{:.0f}", "HR": "{:.0f}", "BB": "{:.0f}", "SO": "{:.0f}", "ERA": "{:.2f}",
                    "WHIP": "{:.3f}", "K/9": "{:.2f}", "BB/9": "{:.2f}", "K%": "{:.1f}", "Formula OVR": "{:.0f}"}
HIT_CHART_STATS = ["Formula OVR", "OPS", "HR", "BA", "OBP", "SLG", "RBI", "SB", "H", "BB", "SO", "G", "AB", "Age"]
PIT_CHART_STATS = ["Formula OVR", "ERA", "WHIP", "K/9", "BB/9", "K%", "SO", "W", "SV", "IP", "G", "GS", "Age"]


def _bio_line(bio):
    parts = []
    if pd.notna(bio.get("birthYear")):
        born = f"Born {int(bio['birthYear'])}"
        if isinstance(bio.get("birthCountry"), str):
            born += f" in {bio['birthCountry']}"
        parts.append(born)
    if isinstance(bio.get("bats"), str) or isinstance(bio.get("throws"), str):
        parts.append(f"Bats {bio.get('bats', '?')}, throws {bio.get('throws', '?')}")
    if isinstance(bio.get("debut"), str):
        parts.append(f"Debut {bio['debut']}")
    if isinstance(bio.get("finalGame"), str):
        parts.append(f"Last game {bio['finalGame']}")
    return "  |  ".join(parts)


def _history_section(title, seasons, shown, formats, chart_stats, key):
    st.subheader(title)
    styled = shown.style.format(formats, na_rep="")
    st.dataframe(styled, use_container_width=True, hide_index=True, height=(len(shown) + 1) * 35 + 3)
    stat = st.selectbox("Chart stat", chart_stats, key=f"player_chart_{key}")
    if seasons[stat].notna().any():
        fig = px.line(seasons, x="Season", y=stat, markers=True, title=f"{title}: {stat} by season")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data for this stat.")


def render_player(player_id):
    if st.button("Back to the main app", key="player_back"):
        st.query_params.clear()
        st.rerun()
    data = load_player(player_id)
    bio = data["bio"]
    hit_seasons, hit_shown = data["hitting"]
    pit_seasons, pit_shown = data["pitching"]
    if not bio and hit_seasons.empty and pit_seasons.empty:
        st.error(f"No player found with ID {player_id}.")
        return
    first = bio.get("nameFirst") if isinstance(bio.get("nameFirst"), str) else ""
    last = bio.get("nameLast") if isinstance(bio.get("nameLast"), str) else ""
    st.title(f"{first} {last}".strip() or player_id)
    line = _bio_line(bio)
    if line:
        st.caption(line)
    st.caption(
        "Career stats from the Lahman database, every season on record. Formula OVR uses the same hitter formula for every "
        "year (not adjusted for era); the pitcher formula uses each season's league averages. IP is in decimal innings. "
        "A pitcher's light batting (under 130 AB) and a hitter's light pitching (under 20 IP) are not shown."
    )
    if not hit_seasons.empty:
        total = hit_shown.iloc[-1]
        peak = hit_seasons.loc[hit_seasons["Formula OVR"].idxmax()] if hit_seasons["Formula OVR"].notna().any() else None
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Seasons", f"{len(hit_seasons)}")
        c2.metric("Career HR", f"{int(total['HR'])}")
        c3.metric("Career OPS", f"{total['OPS']:.3f}" if pd.notna(total["OPS"]) else "n/a")
        c4.metric("Peak OVR", f"{int(peak['Formula OVR'])} ({int(peak['Season'])})" if peak is not None else "n/a")
        _history_section("Hitting", hit_seasons, hit_shown, HIT_PAGE_FORMATS, HIT_CHART_STATS, "hit")
    if not pit_seasons.empty:
        total = pit_shown.iloc[-1]
        peak = pit_seasons.loc[pit_seasons["Formula OVR"].idxmax()] if pit_seasons["Formula OVR"].notna().any() else None
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Seasons", f"{len(pit_seasons)}")
        c2.metric("Career W-L", f"{int(total['W'])}-{int(total['L'])}")
        c3.metric("Career ERA", f"{total['ERA']:.2f}" if pd.notna(total["ERA"]) else "n/a")
        c4.metric("Peak OVR", f"{int(peak['Formula OVR'])} ({int(peak['Season'])})" if peak is not None else "n/a")
        _history_section("Pitching", pit_seasons, pit_shown, PIT_PAGE_FORMATS, PIT_CHART_STATS, "pit")


def render_blend_results(kind, year, table, errors, method):
    is_hitter = kind == "Hitter"
    formats = HITTER_FORMATS if is_hitter else PITCHER_FORMATS
    graph_columns = HITTER_GRAPH_COLUMNS if is_hitter else PITCHER_GRAPH_COLUMNS
    all_errors = errors
    teams = ["All teams"] + sorted(table["Team"].dropna().astype(str).unique().tolist())
    team = st.selectbox("Team", teams, key=f"blend_team_{kind}_{year}")
    if team != "All teams":
        table = table[table["Team"] == team].reset_index(drop=True)
        errors = errors[errors["Team"] == team]
    if table.empty:
        st.info(f"No qualified {kind.lower()}s with forecasts for {team} in {year}.")
        return
    st.success(f"Showing {len(table):,} {kind.lower()}s for {team} in {year} using {method}. Click a name to open that player's career page in a new tab.")

    st.subheader(f"{kind} table")
    show_all = st.checkbox("Show every row (no scrolling)", value=True, key=f"blend_all_{kind}")
    styled = link_players(table, "Name").style.apply(color_ovr, axis=None).format(formats, na_rep="")
    height = (len(table) + 1) * 35 + 3 if show_all else 420
    st.dataframe(styled, use_container_width=True, height=height, column_config={"Name": NAME_LINK})
    slug = "".join(c if c.isalnum() else "_" for c in method.lower())
    st.download_button(f"Download {kind.lower()} table as CSV", table.to_csv(index=False).encode("utf-8"),
                       f"{kind.lower()}_{year}_{slug}_{team}.csv", "text/csv", key=f"blend_dl_{kind}")

    st.subheader("Graphs")
    plot_df = table.copy()
    plot_df["Potential minus OVR"] = plot_df["Potential"] - plot_df["OVR"]
    plot_df["OVR minus Formula OVR"] = plot_df["OVR"] - plot_df["Formula OVR"]
    defaults = [0, 2, 4]
    cols = st.columns(3)
    for i, col in enumerate(cols):
        with col:
            choice = st.selectbox(f"Graph {i + 1}", graph_columns, index=defaults[i], key=f"blend_graph_{kind}_{i}")
            data = plot_df[choice].dropna()
            if data.empty:
                st.info("No data for this choice.")
            else:
                fig = px.histogram(plot_df, x=choice, nbins=30, title=f"{year} {team} {kind} {choice} ({method})")
                st.plotly_chart(fig, use_container_width=True)

    areas = sorted(errors["Area"].unique().tolist())
    if areas:
        st.subheader("Forecast vs actual")
        area = st.selectbox("Area", areas, key=f"blend_scatter_{kind}")
        sub = errors[errors["Area"] == area]
        fig = px.scatter(sub, x="Forecast", y="Actual", hover_data=["Player", "Team", "Error"],
                         title=f"{year} {team} {kind} {area}: forecast vs actual ({method})")
        low, high = float(min(sub.Forecast.min(), sub.Actual.min())), float(max(sub.Forecast.max(), sub.Actual.max()))
        fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(dash="dash"))
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Compare all methods")
        league = all_errors[all_errors["Area"] == area]
        st.markdown(f"League mean absolute error for {area} in {year} using {method}: **{league['Abs error'].mean():.3f}** across {len(league):,} players.")
        compare_key = f"compare_{kind}_{year}_{area}"
        if st.button(f"Compare all methods for {area}", key=f"blend_compare_btn_{kind}"):
            st.session_state[compare_key] = True
        if st.session_state.get(compare_key):
            render_method_comparison(kind, year, area, all_errors, team)
        else:
            st.caption("Trains every method for this area and plots them together. It takes longer than a normal build.")

        st.subheader("Most off and least off, by area")
        n_each = st.slider("Rows per area", 3, 15, 5, key=f"blend_n_{kind}")
        most_off, least_off = most_and_least_off(errors, n_each)
        st.write("Most off")
        st.dataframe(link_players(most_off, "Player"), use_container_width=True, hide_index=True, column_config={"Player": PLAYER_LINK})
        st.write("Least off (many OVR ties at zero error are ordered by playing time)")
        st.dataframe(link_players(least_off, "Player"), use_container_width=True, hide_index=True, column_config={"Player": PLAYER_LINK})
    else:
        st.info("No areas with both a forecast and an actual result for this selection.")


def render_pitchers():
    back_home_button()
    st.header("Pitcher Preseason & End-of-Season Ratings")
    st.write("Qualified pitchers (at least 15 appearances or 10 starts). Pick a year and how the forecasts are made, then build a season.")
    blend_explanation()
    pitcher_year = st.selectbox("Year", YEARS, index=len(YEARS) - 1, key="pitcher_year")
    method = pick_method("Pitcher", pitcher_year, PITCHER_METHODS, "pitcher_method")
    if st.button("Build Pitcher Ratings", type="primary", key="build_pitchers"):
        with st.spinner(f"Training {method} and building {pitcher_year} pitcher ratings..."):
            try:
                table, errors = cached_pitcher_board(pitcher_year, method, BOARD_VERSION)
                st.session_state["blend_pitchers_v2"] = (pitcher_year, method, table, errors)
            except Exception as error:
                st.error(f"Could not build pitcher ratings for {pitcher_year}: {error}")
                st.session_state.pop("blend_pitchers_v2", None)
    if "blend_pitchers_v2" in st.session_state:
        built_year, built_method, table, errors = st.session_state["blend_pitchers_v2"]
        if built_year != pitcher_year or built_method != method:
            st.info("Click Build Pitcher Ratings to generate results for the selected year and method.")
            return
        render_blend_results("Pitcher", built_year, table, errors, built_method)


def render_hitters():
    back_home_button()
    st.header("Hitter Preseason & End-of-Season Ratings")
    st.write("Qualified hitters (non-pitchers with more than 70 games). Pick a year and how the forecasts are made, then build a season.")
    blend_explanation()
    hitter_year = st.selectbox("Year", YEARS, index=len(YEARS) - 1, key="hitter_year")
    method = pick_method("Hitter", hitter_year, HITTER_METHODS, "hitter_method")
    if st.button("Build Hitter Ratings", type="primary", key="build_hitters"):
        with st.spinner(f"Training {method} and building {hitter_year} hitter ratings..."):
            try:
                table, errors = cached_hitter_board(hitter_year, method, BOARD_VERSION)
                st.session_state["blend_hitters_v2"] = (hitter_year, method, table, errors)
            except Exception as error:
                st.error(f"Could not build hitter ratings for {hitter_year}: {error}")
                st.session_state.pop("blend_hitters_v2", None)
    if "blend_hitters_v2" in st.session_state:
        built_year, built_method, table, errors = st.session_state["blend_hitters_v2"]
        if built_year != hitter_year or built_method != method:
            st.info("Click Build Hitter Ratings to generate results for the selected year and method.")
            return
        render_blend_results("Hitter", built_year, table, errors, built_method)


def render_salary():
    back_home_button()
    st.header("Pitcher Salary & Contract-Length Projections")
    st.write(
        "First builds pitcher preseason OVR/Potential ratings for the selected year, "
        "then trains a separate random forest on historical salary data to "
        "predict next-season salary and projected contract length."
    )
    salary_year = st.selectbox("Year", YEARS, index=len(YEARS) - 1, key="salary_year")
    if st.button("Build Salary Table", type="primary", key="build_salary"):
        with st.spinner(f"Building {salary_year} pitcher ratings and salary projections..."):
            try:
                pitcher_ratings = dl.build_pitcher_ratings(salary_year)
                pitcher_ratings = pitcher_ratings.rename(columns={"OVR": "Predicted_OVR"})
                current_stats = dl.add_formula_ovr(dl.pitchingStats(salary_year))
                extra_cols = [c for c in current_stats.columns if c not in pitcher_ratings.columns]
                if extra_cols:
                    pitcher_ratings = pitcher_ratings.merge(
                        current_stats[["playerID"] + extra_cols], on="playerID", how="left", validate="one_to_one"
                    )
                salary_df, _ = dl.build_salary_table(pitcher_ratings, salary_year)
                st.session_state["salary_df"] = salary_df
                st.session_state["salary_df_year"] = salary_year
            except Exception as error:
                st.error(f"Could not build salary table for {salary_year}: {error}")
                st.session_state.pop("salary_df", None)
    if "salary_df" in st.session_state:
        sdf = st.session_state["salary_df"]
        sy = st.session_state["salary_df_year"]
        st.success(f"Built {len(sdf):,} salary and contract-length projections for {sy}.")
        st.dataframe(sdf, use_container_width=True, height=420)
        csv_bytes = sdf.to_csv(index=False).encode("utf-8")
        st.download_button("Download salary projections as CSV", csv_bytes, f"pitcher_salary_{sy}.csv", "text/csv")


def render_history():
    back_home_button()
    st.header("Player End-of-Season OVR History")
    st.write("Look up a hitter's formula-based End-of-Season OVR across seasons.")
    history_year = st.selectbox("Season to search up to", YEARS, index=len(YEARS) - 1, key="history_year")
    player_search = st.text_input("Player name contains", key="player_search", placeholder="e.g. Judge")
    if player_search:
        try:
            season_df = dl.hittingStats(history_year)
            matches = season_df[season_df["Name"].str.contains(player_search, case=False, na=False)]
            if matches.empty:
                st.info("No players matched that name for this season.")
            else:
                player_options = dict(zip(matches["Name"], matches["playerID"]))
                chosen_name = st.selectbox("Select player", list(player_options.keys()))
                st.link_button(f"Open {chosen_name}'s full career page", player_link(player_options[chosen_name], chosen_name))
                if st.button("Show OVR History", type="primary", key="show_history"):
                    player_id = player_options[chosen_name]
                    history_df = dl.get_player_ovr_history(player_id, start_year=1990, final_year=history_year)
                    if history_df.empty:
                        st.warning(f"No historical OVR data found for {chosen_name}.")
                    else:
                        history_df = history_df.rename(columns={"Formula_OVR": "End-of-Season OVR"})
                        st.dataframe(history_df, use_container_width=True)
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=history_df["Season"], y=history_df["End-of-Season OVR"], mode="lines+markers", name="End-of-Season OVR"))
                        fig.update_layout(title=f"{chosen_name} End-of-Season OVR Progression", xaxis_title="Season", yaxis_title="End-of-Season OVR", yaxis_range=[69, 100])
                        st.plotly_chart(fig, use_container_width=True)
        except Exception as error:
            st.error(f"Could not search players: {error}")


POSITION_SLOTS = ["C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "DH"]


def _slot_label(slot, index):
    return f"{index + 1}. {slot}"


@st.cache_data(show_spinner=False)
def _build_all_position_pools():
    buckets = {"C": [], "1B": [], "2B": [], "3B": [], "SS": [], "OF": [], "DH": []}
    for year in YEARS:
        try:
            season_df = dl.hittingStats(year)
        except Exception:
            continue
        if season_df.empty or "PrimaryPosition" not in season_df.columns:
            continue
        season_df = season_df.copy()
        season_df["Season"] = year
        pos_series = season_df["PrimaryPosition"].astype(str).str.upper().str.strip()
        for bucket_name in buckets:
            mask = pos_series.isin(["OF", "LF", "CF", "RF"]) if bucket_name == "OF" else pos_series == bucket_name
            matched = season_df.loc[mask]
            if not matched.empty:
                buckets[bucket_name].append(matched)
    return {name: (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()) for name, frames in buckets.items()}


def _position_pool(position):
    return _build_all_position_pools().get(position, pd.DataFrame())


def _deal_three(position):
    pool = _position_pool(position)
    if pool.empty or len(pool) < 3:
        return None
    return pool.sample(n=3, random_state=random.randint(0, 999999)).reset_index(drop=True)


def _grade_and_wins(avg_ovr, low=72, high=95, mid=83.5, k=6):
    if avg_ovr <= low:
        return 0, 162
    if avg_ovr >= high:
        return 162, 0
    x = (avg_ovr - low) / (high - low)
    x0 = (mid - low) / (high - low)
    s = 1 / (1 + np.exp(-k * (x - x0)))
    s0 = 1 / (1 + np.exp(-k * (0 - x0)))
    s1 = 1 / (1 + np.exp(-k * (1 - x0)))
    s_norm = (s - s0) / (s1 - s0)
    wins = int(round(s_norm * 162))
    return wins, 162 - wins


def _grade_label(wins):
    if wins >= 100:
        return "World Series Contender", "🏆"
    elif wins >= 90:
        return "Playoff Team", "⭐"
    elif wins >= 81:
        return "Middle of the Pack", "⚾"
    elif wins >= 65:
        return "Rebuilding", "🔧"
    else:
        return "Bottom Feeder", "🪫"


def _reset_game():
    st.session_state["lineup_slots"] = {i: None for i in range(9)}
    st.session_state["current_slot_index"] = 0
    st.session_state["current_deal"] = None
    st.session_state["just_drafted"] = False


def render_game():
    back_home_button()
    st.header("Build Your Lineup")
    st.write(
        "Each round, you're dealt 3 random hitters (pooled from every season 1990-2024) "
        "who play the position you still need. You'll see their stats, but not their OVR -- "
        "figure out who's best yourself. Fill all 9 spots, then see your team's simulated 162-game record."
    )
    if "lineup_slots" not in st.session_state:
        _reset_game()
    if st.button("Start Over", key="restart_game"):
        _reset_game()
        st.rerun()
    lineup_slots = st.session_state["lineup_slots"]
    slot_index = st.session_state["current_slot_index"]
    st.subheader("Your Lineup So Far")
    cols = st.columns(3)
    for i, position in enumerate(POSITION_SLOTS):
        with cols[i % 3]:
            filled = lineup_slots.get(i)
            label = _slot_label(position, i)
            if filled is not None:
                name = filled.get("Name")
                team = filled.get("Team")
                season = filled.get("Season")
                st.success(f"{label}: {name} ({team}, {season})")
            elif i == slot_index:
                st.info(f"{label}: -- on the clock --")
            else:
                st.write(f"{label}: empty")
    if slot_index >= 9:
        st.success("Lineup complete! Here are your final ratings:")
        picked_rows = []
        for i, position in enumerate(POSITION_SLOTS):
            row = lineup_slots[i].copy()
            rated = dl.add_hitter_formula_ovr(pd.DataFrame([row]))
            row["Formula_OVR"] = rated.iloc[0]["Formula_OVR"]
            row["Slot"] = _slot_label(position, i)
            picked_rows.append(row)
        picked_df = pd.DataFrame(picked_rows)
        display_cols = ["Slot", "Name", "Team", "Season", "Age", "HR", "BA", "OBP", "SLG", "OPS", "Formula_OVR"]
        display_cols = [c for c in display_cols if c in picked_df.columns]
        lineup_view = picked_df[display_cols].rename(columns={"Formula_OVR": "OVR"})
        if "playerID" in picked_df.columns:
            lineup_view = lineup_view.assign(playerID=picked_df["playerID"].values)
            st.dataframe(link_players(lineup_view, "Name"), use_container_width=True, column_config={"Name": NAME_LINK})
        else:
            st.dataframe(lineup_view, use_container_width=True)
        avg_ovr = picked_df["Formula_OVR"].mean()
        wins, losses = _grade_and_wins(avg_ovr)
        grade, emoji = _grade_label(wins)
        m1, m2, m3 = st.columns(3)
        m1.metric("Average OVR", f"{avg_ovr:.1f}")
        m2.metric("Simulated Record", f"{wins}-{losses}")
        m3.metric("Team Grade", f"{emoji} {grade}")
        csv_bytes = picked_df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button("Download your lineup as CSV", csv_bytes, "my_lineup.csv", "text/csv")
        return
    current_position = POSITION_SLOTS[slot_index]
    st.subheader(f"Round {slot_index + 1}/9: Pick your {current_position}")
    if st.session_state["current_deal"] is None:
        with st.spinner(f"Dealing {current_position} candidates..."):
            try:
                deal = _deal_three(current_position)
            except Exception as error:
                st.error(f"Error building the player pool for {current_position}: {type(error).__name__}: {error}")
                return
        if deal is None:
            st.error(f"Not enough historical {current_position} data to deal a round (need at least 3 matching players). Try Start Over.")
            return
        st.session_state["current_deal"] = deal
    deal = st.session_state["current_deal"]
    if deal is None or deal.empty:
        st.error("No players were dealt this round. Click Start Over to retry.")
        return
    if st.session_state.get("just_drafted"):
        st.balloons()
        st.session_state["just_drafted"] = False
    deal_cols = st.columns(3)
    for i in range(len(deal)):
        candidate = deal.iloc[i]
        with deal_cols[i]:
            try:
                candidate_name = candidate["Name"]
                with st.container(border=True):
                    st.markdown(f"### {candidate_name}")
                    st.write(f"**Team:** {candidate.get('Team', 'N/A')}")
                    st.write(f"**Season:** {candidate.get('Season', 'N/A')}")
                    st.write(f"**Age:** {candidate.get('Age', 'N/A')}")
                    st.divider()
                    st.write(f"**HR:** {candidate.get('HR', 'N/A')}")
                    st.write(f"**BA:** {candidate.get('BA', 'N/A')}")
                    st.write(f"**OBP:** {candidate.get('OBP', 'N/A')}")
                    st.write(f"**SLG:** {candidate.get('SLG', 'N/A')}")
                    st.write(f"**OPS:** {candidate.get('OPS', 'N/A')}")
                    if st.button(f"Draft {candidate_name}", key=f"draft_{slot_index}_{i}", type="primary"):
                        lineup_slots[slot_index] = candidate.to_dict()
                        st.session_state["lineup_slots"] = lineup_slots
                        st.session_state["current_slot_index"] = slot_index + 1
                        st.session_state["current_deal"] = None
                        st.session_state["just_drafted"] = True
                        st.rerun()
            except Exception as error:
                st.error(f"Could not render candidate {i}: {type(error).__name__}: {error}")


PAGES = {"home": render_home, "pitchers": render_pitchers, "hitters": render_hitters, "salary": render_salary, "history": render_history, "game": render_game}
selected_player = st.query_params.get("player")
if selected_player:
    render_player(selected_player)
else:
    PAGES.get(st.session_state["page"], render_home)()
