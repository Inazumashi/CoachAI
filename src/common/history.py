"""Anti-leakage temporal history utilities (CoachAI).

Ensures any feature, indicator, or model only accesses matches strictly prior
to the target match date.
"""

from datetime import date, datetime

import pandas as pd


def get_previous_matches(
    team_name: str,
    current_match_date: str | date | datetime | pd.Timestamp,
    matches_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return only matches of `team_name` strictly before `current_match_date`.

    Supports both match-level tables (`home_team` / `away_team`) and
    team-match tables (`team`). Same-day and future matches are excluded.
    """
    if matches_df.empty:
        return matches_df.copy()

    cutoff = pd.to_datetime(current_match_date)
    match_dates = pd.to_datetime(matches_df["match_date"])

    if {"home_team", "away_team"}.issubset(matches_df.columns):
        team_mask = (matches_df["home_team"] == team_name) | (
            matches_df["away_team"] == team_name
        )
    elif "team" in matches_df.columns:
        team_mask = matches_df["team"] == team_name
    else:
        raise KeyError(
            "matches_df doit contenir ('home_team', 'away_team') ou 'team'."
        )

    mask = team_mask & (match_dates < cutoff)
    sort_cols = ["match_date"]
    if "match_id" in matches_df.columns:
        sort_cols.append("match_id")

    return (
        matches_df.loc[mask]
        .sort_values(sort_cols)
        .reset_index(drop=True)
        .copy()
    )
