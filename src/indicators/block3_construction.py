"""Block 3 indicators: build-up and ball progression (CoachAI MVP).

All constants and formulas follow `docs/indicateurs.md` and Step 12 specs.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

LONG_PASS_MIN_LENGTH = 35.0
GK_SHORT_PASS_MAX_LENGTH = 40.0
MIN_POSSESSION_SECONDS = 2.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASICO_MATCH_ID = 267533
CLASICO_PARQUET_PATH = (
    PROJECT_ROOT / "data" / "raw" / "events" / f"events_{CLASICO_MATCH_ID}.parquet"
)


def _extract_x(series: pd.Series) -> pd.Series:
    """Extract the longitudinal X coordinate from StatsBomb location arrays/lists."""

    def _get_x(val: object) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        if isinstance(val, (list, tuple, np.ndarray)) and len(val) >= 1:
            return float(val[0])
        return np.nan

    return series.map(_get_x)


def compute_long_passes_pct(events: pd.DataFrame, team_name: str) -> float:
    """Compute percentage of passes by `team_name` longer than 35.0 units."""
    if events.empty:
        return float("nan")

    passes = events[
        (events["team"] == team_name)
        & (events["type"] == "Pass")
        & events["pass_length"].notna()
    ]
    if passes.empty:
        return float("nan")

    n_long = int((passes["pass_length"] > LONG_PASS_MIN_LENGTH).sum())
    return float(100.0 * n_long / len(passes))


def compute_short_goal_kicks_pct(events: pd.DataFrame, team_name: str) -> float:
    """Compute percentage of goalkeeper passes by `team_name` shorter than 40.0 units."""
    if events.empty:
        return float("nan")

    gk_passes = events[
        (events["team"] == team_name)
        & (events["type"] == "Pass")
        & (events["position"] == "Goalkeeper")
        & events["pass_length"].notna()
    ]
    if gk_passes.empty:
        return float("nan")

    n_short = int((gk_passes["pass_length"] < GK_SHORT_PASS_MAX_LENGTH).sum())
    return float(100.0 * n_short / len(gk_passes))


def compute_vertical_speed(events: pd.DataFrame, team_name: str) -> float:
    """Compute vertical progression speed (forward X units gained per second of possession).

    Sums `max(0, pass_end_location[0] - location[0])` over completed passes of `team_name`,
    divided by total possession time of `team_name` in seconds.
    """
    if events.empty:
        return float("nan")

    completed_passes = events[
        (events["team"] == team_name)
        & (events["type"] == "Pass")
        & events["pass_outcome"].isna()
    ]
    if completed_passes.empty:
        return float("nan")

    x_start = _extract_x(completed_passes["location"])
    x_end = _extract_x(completed_passes["pass_end_location"])
    valid = x_start.notna() & x_end.notna()
    if not valid.any():
        return float("nan")

    total_x_gain = float((x_end.loc[valid] - x_start.loc[valid]).clip(lower=0.0).sum())

    team_poss = events[events["possession_team"] == team_name].copy()
    if team_poss.empty:
        return float("nan")

    team_poss["time_sec"] = (
        team_poss["minute"].astype(float) * 60.0 + team_poss["second"].astype(float)
    )
    poss_durations = team_poss.groupby(["period", "possession"])["time_sec"].agg(
        lambda s: float(s.max() - s.min())
    )
    valid_durations = poss_durations[poss_durations >= MIN_POSSESSION_SECONDS]
    poss_seconds = float(valid_durations.sum())
    if poss_seconds <= 0.0:
        return float("nan")

    return float(total_x_gain / poss_seconds)


def _load_clasico_events() -> pd.DataFrame:
    """Load Clásico J31 events from local Parquet, or download if absent."""
    if CLASICO_PARQUET_PATH.exists():
        return pd.read_parquet(CLASICO_PARQUET_PATH)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoAuthWarning)
        return sb.events(match_id=CLASICO_MATCH_ID)


if __name__ == "__main__":
    clasico_events = _load_clasico_events()
    print(f"=== Bloc 3 : Construction — Clásico J31 (match_id={CLASICO_MATCH_ID}) ===")
    for team in ("Barcelona", "Real Madrid"):
        long_pct = compute_long_passes_pct(clasico_events, team)
        gk_short_pct = compute_short_goal_kicks_pct(clasico_events, team)
        vert_speed = compute_vertical_speed(clasico_events, team)
        print(f"\nÉquipe : {team}")
        print(f"  - % passes longues         : {long_pct:.1f} %")
        print(f"  - % sorties courtes gardien: {gk_short_pct:.1f} %")
        print(f"  - Vitesse verticale        : {vert_speed:.2f} unités X/s")
