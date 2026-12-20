"""Block 4 indicators: zone occupation and half-spaces (CoachAI MVP).

All constants and formulas follow `docs/indicateurs.md` and Step 13 specs.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

HALF_SPACE_LEFT = (18.0, 30.0)
HALF_SPACE_RIGHT = (50.0, 62.0)

PENALTY_AREA_MIN_X = 102.0
PENALTY_AREA_MIN_Y = 18.0
PENALTY_AREA_MAX_Y = 62.0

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


def _extract_y(series: pd.Series) -> pd.Series:
    """Extract the lateral Y coordinate from StatsBomb location arrays/lists."""

    def _get_y(val: object) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        if isinstance(val, (list, tuple, np.ndarray)) and len(val) >= 2:
            return float(val[1])
        return np.nan

    return series.map(_get_y)


def _in_half_spaces(y_coords: pd.Series) -> pd.Series:
    """Return boolean mask for coordinates inside left or right half-space."""
    left = (y_coords >= HALF_SPACE_LEFT[0]) & (y_coords < HALF_SPACE_LEFT[1])
    right = (y_coords >= HALF_SPACE_RIGHT[0]) & (y_coords < HALF_SPACE_RIGHT[1])
    return left | right


def compute_half_space_receptions_pct(events: pd.DataFrame, team_name: str) -> float:
    """Compute percentage of ball receptions by `team_name` inside the half-spaces."""
    if events.empty:
        return float("nan")

    receptions = events[
        (events["team"] == team_name)
        & events["type"].isin(("Ball Receipt*", "Ball Receipt"))
    ]
    if receptions.empty:
        return float("nan")

    y_coords = _extract_y(receptions["location"])
    valid_y = y_coords.dropna()
    if valid_y.empty:
        return float("nan")

    n_half_space = int(_in_half_spaces(valid_y).sum())
    return float(100.0 * n_half_space / len(valid_y))


def progressive_pass_mask(
    x_start: pd.Series, x_end: pd.Series, y_end: pd.Series
) -> pd.Series:
    """Return a boolean mask of progressive passes (definition of `docs/indicateurs.md` v1.2).

    The caller must pass only *completed* passes with non-null coordinates. A pass is progressive
    if it enters the opposing penalty area from outside (`x_start < 102`), or if its forward gain
    is >= 30 (start x < 60), >= 15 (60 <= start x < 96) or >= 10 (start x >= 96).
    """
    gain_x = x_end - x_start
    in_penalty_area = (
        (x_end >= PENALTY_AREA_MIN_X)
        & (y_end >= PENALTY_AREA_MIN_Y)
        & (y_end <= PENALTY_AREA_MAX_Y)
    )
    prog_own_half = (x_start < 60.0) & (gain_x >= 30.0)
    prog_opp_half = (x_start >= 60.0) & (x_start < 96.0) & (gain_x >= 15.0)
    prog_final_zone = (x_start >= 96.0) & (gain_x >= 10.0)
    # Box rule: only passes that ENTER the box from outside; the distance rules stay untouched.
    enters_penalty_area = in_penalty_area & (x_start < PENALTY_AREA_MIN_X)
    return enters_penalty_area | prog_own_half | prog_opp_half | prog_final_zone


def compute_half_space_progression_pct(events: pd.DataFrame, team_name: str) -> float:
    """Compute percentage of progressive passes ending inside the half-spaces."""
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
    y_end = _extract_y(completed_passes["pass_end_location"])
    valid = x_start.notna() & x_end.notna() & y_end.notna()
    if not valid.any():
        return float("nan")

    xs = x_start.loc[valid]
    xe = x_end.loc[valid]
    ye = y_end.loc[valid]
    is_progressive = progressive_pass_mask(xs, xe, ye)
    n_progressive = int(is_progressive.sum())
    if n_progressive == 0:
        return float("nan")

    n_half_space = int(_in_half_spaces(ye.loc[is_progressive]).sum())
    return float(100.0 * n_half_space / n_progressive)


def _load_clasico_events() -> pd.DataFrame:
    """Load Clásico J31 events from local Parquet, or download if absent."""
    if CLASICO_PARQUET_PATH.exists():
        return pd.read_parquet(CLASICO_PARQUET_PATH)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoAuthWarning)
        return sb.events(match_id=CLASICO_MATCH_ID)


if __name__ == "__main__":
    clasico_events = _load_clasico_events()
    print(f"=== Bloc 4 : Occupation des zones — Clásico J31 (match_id={CLASICO_MATCH_ID}) ===")
    for team in ("Barcelona", "Real Madrid"):
        rec_hs = compute_half_space_receptions_pct(clasico_events, team)
        prog_hs = compute_half_space_progression_pct(clasico_events, team)
        print(f"\nÉquipe : {team}")
        print(f"  - % réceptions demi-espaces  : {rec_hs:.1f} %")
        print(f"  - % progression demi-espaces : {prog_hs:.1f} %")
