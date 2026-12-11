"""Block 1 indicators: pressing and counter-pressing (CoachAI MVP).

All constants and formulas follow `docs/indicateurs.md` strictly.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

PITCH_LENGTH = 120.0
PPDA_HIGH_ZONE_MIN_X = 48.0
PPDA_OPPONENT_MAX_X = PITCH_LENGTH - PPDA_HIGH_ZONE_MIN_X  # 72.0
COUNTERPRESS_WINDOW_SEC = 5.0

DEFENSIVE_ACTION_TYPES = ("Duel", "Interception", "Foul Committed")
TURNOVER_TYPES = ("Dispossessed", "Miscontrol")
COUNTERPRESS_REACTION_TYPES = ("Pressure", "Ball Recovery")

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


def compute_ppda(
    events: pd.DataFrame, team_name: str, include_pressures: bool = False
) -> float:
    """Compute PPDA (Passes Allowed Per Defensive Action) for `team_name`.

    Classical definition (without Pressure in the numerator):
    - Numerator: opponent passes in the high zone (X_team >= 48 <=> X_opp <= 72),
      excluding Goal Kicks.
    - Denominator: team defensive actions (Duel, Interception, Foul Committed)
      in the same zone (X_team >= 48), strictly excluding Pressure.

    With `include_pressures=True` (diagnostic variant, NOT the official indicator),
    `Pressure` events are added to the denominator.
    """
    if events.empty:
        return float("nan")

    x_coords = _extract_x(events["location"])

    opp_passes_mask = (
        (events["team"] != team_name)
        & (events["type"] == "Pass")
        & x_coords.notna()
        & (x_coords <= PPDA_OPPONENT_MAX_X)
    )
    if "pass_type" in events.columns:
        opp_passes_mask &= events["pass_type"].fillna("") != "Goal Kick"

    defensive_types = DEFENSIVE_ACTION_TYPES + (("Pressure",) if include_pressures else ())
    def_actions_mask = (
        (events["team"] == team_name)
        & events["type"].isin(defensive_types)
        & x_coords.notna()
        & (x_coords >= PPDA_HIGH_ZONE_MIN_X)
    )

    n_opp_passes = int(opp_passes_mask.sum())
    n_def_actions = int(def_actions_mask.sum())
    if n_def_actions == 0:
        return float("nan")

    return float(n_opp_passes / n_def_actions)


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


def compute_counterpress(events: pd.DataFrame, team_name: str) -> float:
    """Compute counter-pressing reaction rate (%) within 5.0 seconds after a turnover.

    Turnovers are `Dispossessed`, `Miscontrol`, failed passes (`pass_outcome` not null),
    and failed dribbles (`dribble_outcome == 'Incomplete'`) by `team_name`.
    A turnover is counted as counter-pressed if a `Pressure` or `Ball Recovery`
    by `team_name` occurs within 5.0 seconds in the same period.
    """
    if events.empty:
        return float("nan")

    team_events = events[events["team"] == team_name].copy()
    if team_events.empty:
        return float("nan")

    team_events["time_sec"] = (
        team_events["minute"].astype(float) * 60.0 + team_events["second"].astype(float)
    )

    turnovers = team_events[_turnover_mask(team_events)]
    if turnovers.empty:
        return 0.0

    reactions = team_events[team_events["type"].isin(COUNTERPRESS_REACTION_TYPES)]
    if reactions.empty:
        return 0.0

    counterpressed_count = 0
    for period, period_turnovers in turnovers.groupby("period"):
        reaction_times = reactions.loc[
            reactions["period"] == period, "time_sec"
        ].to_numpy()
        if len(reaction_times) == 0:
            continue

        for t_loss in period_turnovers["time_sec"].to_numpy():
            deltas = reaction_times - t_loss
            if np.any((deltas >= 0.0) & (deltas <= COUNTERPRESS_WINDOW_SEC)):
                counterpressed_count += 1

    return float(100.0 * counterpressed_count / len(turnovers))


def compute_pressures_per_minute(events: pd.DataFrame, team_name: str) -> float:
    """Compute Pressure events of `team_name` per minute of opponent possession."""
    if events.empty:
        return float("nan")

    n_pressures = int(
        ((events["team"] == team_name) & (events["type"] == "Pressure")).sum()
    )

    opp_events = events[events["possession_team"] != team_name].copy()
    if opp_events.empty:
        return float("nan")

    opp_events["time_sec"] = (
        opp_events["minute"].astype(float) * 60.0 + opp_events["second"].astype(float)
    )
    possession_durations = opp_events.groupby(["period", "possession"])["time_sec"].agg(
        lambda s: float(s.max() - s.min())
    )
    opp_minutes = float(possession_durations.sum() / 60.0)
    if opp_minutes <= 0.0:
        return float("nan")

    return float(n_pressures / opp_minutes)


def _load_clasico_events() -> pd.DataFrame:
    """Load Clásico J31 events from local Parquet, or download if absent."""
    if CLASICO_PARQUET_PATH.exists():
        return pd.read_parquet(CLASICO_PARQUET_PATH)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoAuthWarning)
        return sb.events(match_id=CLASICO_MATCH_ID)


if __name__ == "__main__":
    clasico_events = _load_clasico_events()
    print(f"=== Bloc 1 : Pressing — Clásico J31 (match_id={CLASICO_MATCH_ID}) ===")
    for team in ("Barcelona", "Real Madrid"):
        ppda = compute_ppda(clasico_events, team)
        counterpress = compute_counterpress(clasico_events, team)
        pressures_min = compute_pressures_per_minute(clasico_events, team)
        print(f"\nÉquipe : {team}")
        print(f"  - PPDA                : {ppda:.2f}")
        print(f"  - Contre-pressing     : {counterpress:.1f} %")
        print(f"  - Pressions / minute  : {pressures_min:.2f}")
