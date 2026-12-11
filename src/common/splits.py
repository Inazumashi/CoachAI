"""Train / test / demo split shared by ALL models (CoachAI).

One single calendar cut-off date for every league, so that nobody splits the data by hand.

- ``train`` : matches played on or before the cut-off date (all leagues).
- ``test``  : matches played after the cut-off date (La Liga J29-J38 and the same period elsewhere).
- ``demo``  : the demonstration match (Clasico J31). It is never used for training
              nor for test statistics.
"""

from __future__ import annotations

import pandas as pd

LALIGA_COMPETITION_ID = 11
CUTOFF_MATCH_WEEK = 28
DEMO_MATCH_ID = 267533  # FC Barcelona - Real Madrid, J31, 2016-04-02

TRAIN = "train"
TEST = "test"
DEMO = "demo"


def compute_cutoff_date(
    matches: pd.DataFrame,
    competition_id: int = LALIGA_COMPETITION_ID,
    match_week: int = CUTOFF_MATCH_WEEK,
) -> pd.Timestamp:
    """Return the date of the LAST La Liga match of `match_week` (default: J28)."""
    week = matches[
        (matches["competition_id"] == competition_id) & (matches["match_week"] == match_week)
    ]
    if week.empty:
        raise ValueError(f"Aucun match trouvé pour competition_id={competition_id}, J{match_week}.")
    return pd.to_datetime(week["match_date"]).max()


def assign_splits(
    matches: pd.DataFrame,
    cutoff: pd.Timestamp | str,
    demo_match_id: int = DEMO_MATCH_ID,
) -> pd.Series:
    """Label every match as 'train', 'test' or 'demo' (index aligned with `matches`)."""
    cutoff_ts = pd.to_datetime(cutoff)
    dates = pd.to_datetime(matches["match_date"])

    split = pd.Series(TEST, index=matches.index, dtype="object")
    split[dates <= cutoff_ts] = TRAIN
    split[matches["match_id"] == demo_match_id] = DEMO
    return split.rename("split")
