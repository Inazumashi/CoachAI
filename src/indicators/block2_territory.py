"""Block 2 indicators: block height and territory (CoachAI MVP).

All constants and formulas follow `docs/indicateurs.md` strictly.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

FINAL_THIRD_MIN_X = 80.0

RECOVERY_TYPES = ("Ball Recovery", "Interception")
TURNOVER_TYPES = ("Dispossessed", "Miscontrol")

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


def _turnover_mask(events: pd.DataFrame) -> pd.Series:
    """Return boolean mask for turnovers: Dispossessed, Miscontrol, failed passes, failed dribbles."""
    mask = events["type"].isin(TURNOVER_TYPES)
    if "pass_outcome" in events.columns:
        mask = mask | ((events["type"] == "Pass") & events["pass_outcome"].notna())
    if "dribble_outcome" in events.columns:
        mask = mask | (
            (events["type"] == "Dribble") & (events["dribble_outcome"] == "Incomplete")
        )
    return mask


def compute_recovery_height(events: pd.DataFrame, team_name: str) -> float:
    """Compute mean X of successful Ball Recoveries and Interceptions for `team_name`.

    Failed recoveries (`ball_recovery_recovery_failure`) and lost interceptions
    (`interception_outcome` starting with "Lost") are excluded.
    """
    if events.empty:
        return float("nan")

    x_coords = _extract_x(events["location"])
    mask = (
        (events["team"] == team_name)
        & events["type"].isin(RECOVERY_TYPES)
        & x_coords.notna()
    )
    if "ball_recovery_recovery_failure" in events.columns:
        recovery_failed = (
            events["ball_recovery_recovery_failure"].fillna(False).astype(bool)
        )
        mask &= ~((events["type"] == "Ball Recovery") & recovery_failed)
    if "interception_outcome" in events.columns:
        interception_outcome = events["interception_outcome"].astype("string").fillna("")
        mask &= ~(
            (events["type"] == "Interception") & interception_outcome.str.startswith("Lost")
        )

    if not mask.any():
        return float("nan")

    return float(x_coords.loc[mask].mean())


def compute_field_tilt(events: pd.DataFrame, team_name: str) -> float:
    """Compute Field Tilt (%) for `team_name` in the final third (X > 80.0).

    StatsBomb coordinates are already normalized per acting team (0 -> 120),
    so `X > 80.0` directly selects each team's own attacking final third.
    """
    if events.empty:
        return float("nan")

    x_coords = _extract_x(events["location"])
    final_third_passes = (
        (events["type"] == "Pass")
        & x_coords.notna()
        & (x_coords > FINAL_THIRD_MIN_X)
    )

    n_total = int(final_third_passes.sum())
    if n_total == 0:
        return float("nan")

    n_team = int((final_third_passes & (events["team"] == team_name)).sum())
    return float(100.0 * n_team / n_total)


def compute_loss_height(events: pd.DataFrame, team_name: str) -> float:
    """Compute mean X coordinate of turnovers for `team_name`."""
    if events.empty:
        return float("nan")

    x_coords = _extract_x(events["location"])
    mask = (
        (events["team"] == team_name)
        & _turnover_mask(events)
        & x_coords.notna()
    )
    if not mask.any():
        return float("nan")

    return float(x_coords.loc[mask].mean())


def _load_clasico_events() -> pd.DataFrame:
    """Load Clásico J31 events from local Parquet, or download if absent."""
    if CLASICO_PARQUET_PATH.exists():
        return pd.read_parquet(CLASICO_PARQUET_PATH)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoAuthWarning)
        return sb.events(match_id=CLASICO_MATCH_ID)


if __name__ == "__main__":
    clasico_events = _load_clasico_events()
    print(f"=== Bloc 2 : Territoire — Clásico J31 (match_id={CLASICO_MATCH_ID}) ===")
    for team in ("Barcelona", "Real Madrid"):
        rec_height = compute_recovery_height(clasico_events, team)
        field_tilt = compute_field_tilt(clasico_events, team)
        loss_height = compute_loss_height(clasico_events, team)
        print(f"\nÉquipe : {team}")
        print(f"  - Hauteur de récupération : {rec_height:.1f}")
        print(f"  - Field tilt              : {field_tilt:.1f} %")
        print(f"  - Hauteur des pertes      : {loss_height:.1f}")
