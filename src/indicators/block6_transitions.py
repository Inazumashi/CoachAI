"""Block 6 indicators: transitions and vulnerability (CoachAI MVP).

All constants and formulas follow `docs/indicateurs.md` and Step 15 specs.
"""

from pathlib import Path
import warnings

import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

PENALTY_SHOT_TYPE = "Penalty"
COUNTER_PLAY_PATTERN = "From Counter"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASICO_MATCH_ID = 267533
CLASICO_PARQUET_PATH = (
    PROJECT_ROOT / "data" / "raw" / "events" / f"events_{CLASICO_MATCH_ID}.parquet"
)


def _filter_non_penalty_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """Exclude penalty shots when `shot_type` is present."""
    if "shot_type" in shots.columns:
        return shots[shots["shot_type"].fillna("") != PENALTY_SHOT_TYPE]
    return shots


def compute_xg_conceded(events: pd.DataFrame, team_name: str) -> float:
    """Compute total StatsBomb xG conceded by `team_name` excluding penalties."""
    if events.empty:
        return float("nan")

    opp_shots = events[(events["team"] != team_name) & (events["type"] == "Shot")]
    opp_shots = _filter_non_penalty_shots(opp_shots)
    if opp_shots.empty:
        return 0.0

    return float(opp_shots["shot_statsbomb_xg"].fillna(0.0).sum())


def compute_counter_attack_shots_pct(events: pd.DataFrame, team_name: str) -> float:
    """Compute percentage of `team_name` non-penalty shots from counter-attacks."""
    if events.empty:
        return float("nan")

    team_shots = events[(events["team"] == team_name) & (events["type"] == "Shot")]
    team_shots = _filter_non_penalty_shots(team_shots)
    n_shots = len(team_shots)
    if n_shots == 0:
        return float("nan")

    n_counter = int((team_shots["play_pattern"] == COUNTER_PLAY_PATTERN).sum())
    return float(100.0 * n_counter / n_shots)


def _load_clasico_events() -> pd.DataFrame:
    """Load Clásico J31 events from local Parquet, or download if absent."""
    if CLASICO_PARQUET_PATH.exists():
        return pd.read_parquet(CLASICO_PARQUET_PATH)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoAuthWarning)
        return sb.events(match_id=CLASICO_MATCH_ID)


if __name__ == "__main__":
    clasico_events = _load_clasico_events()
    print(f"=== Bloc 6 : Transitions — Clásico J31 (match_id={CLASICO_MATCH_ID}) ===")
    for team in ("Barcelona", "Real Madrid"):
        xg_conceded = compute_xg_conceded(clasico_events, team)
        counter_pct = compute_counter_attack_shots_pct(clasico_events, team)
        print(f"\nÉquipe : {team}")
        print(f"  - xG concédé (hors penaltys)  : {xg_conceded:.2f}")
        print(f"  - % tirs sur contre-attaque   : {counter_pct:.1f} %")
