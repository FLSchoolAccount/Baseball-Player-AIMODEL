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
