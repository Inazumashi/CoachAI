"""Compute all 15 MVP indicators across all 380 La Liga 2015/16 matches."""

from pathlib import Path
import sys

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indicators.block1_pressing import (  # noqa: E402
    compute_counterpress,
    compute_ppda,
    compute_pressures_per_minute,
)
from src.indicators.block2_territory import (  # noqa: E402
    compute_field_tilt,
    compute_loss_height,
    compute_recovery_height,
)
from src.indicators.block3_construction import (  # noqa: E402
    compute_long_passes_pct,
    compute_short_goal_kicks_pct,
    compute_vertical_speed,
)
from src.indicators.block4_zones import (  # noqa: E402
    compute_half_space_progression_pct,
    compute_half_space_receptions_pct,
)
from src.indicators.block5_finishing import (  # noqa: E402
    compute_xg_generated,
    compute_xg_per_shot,
)
from src.indicators.block6_transitions import (  # noqa: E402
    compute_counter_attack_shots_pct,
    compute_xg_conceded,
)

MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "matches_laliga_1516.parquet"
EVENTS_DIR = PROJECT_ROOT / "data" / "raw" / "events"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "team_match_indicators.parquet"


def _count_non_penalty_goals(events: pd.DataFrame, team_name: str) -> int:
    """Count non-penalty goals scored from Shot events by `team_name`."""
    shots = events[
        (events["team"] == team_name)
        & (events["type"] == "Shot")
        & (events["shot_outcome"] == "Goal")
    ]
    if "shot_type" in shots.columns:
        shots = shots[shots["shot_type"].fillna("") != "Penalty"]
    return int(len(shots))


def compute_team_match_row(
    events: pd.DataFrame,
    match_row: pd.Series,
    team_name: str,
    opponent_name: str,
    is_home: bool,
) -> dict[str, object]:
    """Compute all 15 indicators for one team in one match."""
    return {
        "match_id": int(match_row["match_id"]),
        "match_date": str(match_row["match_date"]),
        "match_week": int(match_row["match_week"]),
        "team": team_name,
        "opponent": opponent_name,
        "is_home": bool(is_home),
        "goals_non_penalty": _count_non_penalty_goals(events, team_name),
        # Bloc 1 : Pressing et contre-pressing
        "ppda": compute_ppda(events, team_name),
        "counterpress_pct": compute_counterpress(events, team_name),
        "pressures_per_min": compute_pressures_per_minute(events, team_name),
        # Bloc 2 : Hauteur du bloc et territoire
        "recovery_height": compute_recovery_height(events, team_name),
        "field_tilt_pct": compute_field_tilt(events, team_name),
        "loss_height": compute_loss_height(events, team_name),
        # Bloc 3 : Construction et sortie de balle
        "long_passes_pct": compute_long_passes_pct(events, team_name),
        "short_gk_passes_pct": compute_short_goal_kicks_pct(events, team_name),
        "vertical_speed": compute_vertical_speed(events, team_name),
        # Bloc 4 : Occupation des zones
        "half_space_receptions_pct": compute_half_space_receptions_pct(events, team_name),
        "half_space_progression_pct": compute_half_space_progression_pct(events, team_name),
        # Bloc 5 : Création et finition
        "xg_generated": compute_xg_generated(events, team_name),
        "xg_per_shot": compute_xg_per_shot(events, team_name),
        # Bloc 6 : Transition et vulnérabilité
        "xg_conceded": compute_xg_conceded(events, team_name),
        "counter_attack_shots_pct": compute_counter_attack_shots_pct(events, team_name),
    }


def main() -> None:
    """Compute indicators for all 380 matches (760 team-match rows) and export Parquet."""
    matches = pd.read_parquet(MATCHES_PATH).sort_values(
        ["match_week", "match_date", "match_id"]
    )
    rows: list[dict[str, object]] = []

    for _, match_row in tqdm(matches.iterrows(), total=len(matches), desc="Calcul des 15 indicateurs"):
        match_id = int(match_row["match_id"])
        events_path = EVENTS_DIR / f"events_{match_id}.parquet"
        events = pd.read_parquet(events_path)

        home_team = str(match_row["home_team"])
        away_team = str(match_row["away_team"])

        rows.append(compute_team_match_row(events, match_row, home_team, away_team, True))
        rows.append(compute_team_match_row(events, match_row, away_team, home_team, False))

    result = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUTPUT_PATH, index=False)

    print(f"\nFichier enregistré : {OUTPUT_PATH}")
    print(f"Dimensions : {result.shape[0]} lignes × {result.shape[1]} colonnes")


if __name__ == "__main__":
    main()
