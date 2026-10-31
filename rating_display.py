import pandas as pd


def prepare_rating_display(ratings):
    display = ratings.copy()
    display["OVR Change"] = display["Formula_OVR"] - display["OVR"]
    display = display.drop(columns=["Preseason_OVR"], errors="ignore")
    display = display.rename(columns={
        "OVR": "Preseason OVR",
        "Formula_OVR": "End-of-Season OVR",
        "Projected_OVR": "Projected OVR",
        "Potential_minus_OVR": "Potential Above Preseason",
    })
    first = ["playerID", "Name", "Team", "PrimaryPosition", "Age",
             "Preseason OVR", "End-of-Season OVR", "OVR Change"]
    ordered = [col for col in first if col in display.columns]
    return display[ordered + [col for col in display.columns if col not in ordered]]


def format_ovr_change(value):
    if pd.isna(value):
        return ""
    return "0" if value == 0 else f"{value:+.0f}"


PITCHER_DECIMAL_COLUMNS = ["Overall_ERA", "IP", "K9", "BB9", "WHIP"]


def prepare_pitcher_display(ratings, team="All teams"):
    display = prepare_rating_display(ratings)
    if team != "All teams":
        mask = display["Team"].fillna("").astype(str).str.split("/").apply(
            lambda teams: team in [value.strip() for value in teams]
        )
        display = display.loc[mask].copy()
    for col in PITCHER_DECIMAL_COLUMNS:
        if col in display.columns:
            display[col] = pd.to_numeric(display[col], errors="coerce").round(3)
    if "ERA" in display.columns and "Overall_ERA" in display.columns:
        columns = [col for col in display.columns if col != "ERA"]
        columns.insert(columns.index("Overall_ERA") + 1, "ERA")
        display = display[columns]
    return display.reset_index(drop=True)
