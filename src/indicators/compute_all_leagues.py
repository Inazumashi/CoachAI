"""Compute all 15 MVP indicators across all 4 leagues (1,517 matches, 3,034 rows).

Reuses `compute_team_match_row` from `src/indicators/compute_all.py` (no copy-paste)
and applies `normalize_team_names` before computing indicators (without modifying `data/raw/`).
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.team_names import normalize_team_names  # noqa: E402
from src.indicators.compute_all import compute_team_match_row  # noqa: E402

ALL_MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "all_matches.parquet"
MATCH_SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "match_splits.parquet"
LALIGA_REF_PATH = PROJECT_ROOT / "data" / "processed" / "team_match_indicators.parquet"
EVENTS_DIR = PROJECT_ROOT / "data" / "raw" / "events"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "team_match_indicators_4ligues.parquet"

XG_RENAME_MAP = {
    "xg_generated": "xg_sb_generated",
    "xg_per_shot": "xg_sb_per_shot",
    "xg_conceded": "xg_sb_conceded",
}

INDICATOR_COLUMNS = [
    "ppda",
    "counterpress_pct",
    "pressures_per_min",
    "recovery_height",
    "field_tilt_pct",
    "loss_height",
    "long_passes_pct",
    "short_gk_passes_pct",
    "vertical_speed",
    "half_space_receptions_pct",
    "half_space_progression_pct",
    "xg_sb_generated",
    "xg_sb_per_shot",
    "xg_sb_conceded",
    "counter_attack_shots_pct",
]

TOL = 1e-6


def _ensure_optional_columns(events: pd.DataFrame) -> pd.DataFrame:
    """Safely ensure optional StatsBomb columns checked directly exist as NaN if absent."""
    # `compute_all._count_non_penalty_goals` checks `shot_outcome` directly.
    if "shot_outcome" not in events.columns:
        events = events.copy()
        events["shot_outcome"] = np.nan
    return events


def _verify_and_print(result: pd.DataFrame) -> None:
    """Run and display all 5 checks required by Step 1.4."""
    print("\n=== (1) INTÉGRITÉ, DOUBLONS ET ÉQUIPES UNIQUES ===")
    n_rows = len(result)
    n_dups = int(result.duplicated(subset=["match_id", "team"]).sum())
    team_counts = result.groupby(["competition_id", "league"])["team"].nunique()
    print(f"Nombre de lignes                : {n_rows} (attendu : 3034)")
    print(f"Doublons sur (match_id, team)   : {n_dups}")
    print("Équipes uniques par ligue :")
    print(team_counts.to_string())
    print(f"Total équipes uniques           : {int(team_counts.sum())} (attendu : 80)")

    print("\n=== (2) COMPARAISON LA LIGA vs team_match_indicators.parquet (tolérance 1e-6) ===")
    if LALIGA_REF_PATH.exists():
        ref = pd.read_parquet(LALIGA_REF_PATH).rename(columns=XG_RENAME_MAP)
        cur = result[result["competition_id"] == 11].copy()
        merged = cur.merge(ref, on=["match_id", "team"], suffixes=("_new", "_ref"))
        print(f"Lignes appariées : {len(merged)} / {len(ref)}")
        diffs = []
        for col in ["goals_non_penalty"] + INDICATOR_COLUMNS:
            a = pd.to_numeric(merged[f"{col}_new"], errors="coerce")
            b = pd.to_numeric(merged[f"{col}_ref"], errors="coerce")
            both_na = a.isna() & b.isna()
            one_na = a.isna() ^ b.isna()
            abs_diff = (a - b).abs()
            n_diff = int((one_na | (~both_na & (abs_diff >= TOL))).sum())
            max_diff = float(abs_diff.max()) if abs_diff.notna().any() else 0.0
            diffs.append(
                {
                    "indicateur": col,
                    "lignes_diff": n_diff,
                    "max_abs_diff": round(max_diff, 6),
                    "identique": n_diff == 0,
                }
            )
        diff_df = pd.DataFrame(diffs)
        print(diff_df.to_string(index=False))
    else:
        print(f"Fichier de référence absent : {LALIGA_REF_PATH}")

    print("\n=== (3) MIN / MÉDIANE / MAX PAR INDICATEUR ET PAR LIGUE ===")
    for col in INDICATOR_COLUMNS:
        stats = (
            result.groupby("league")[col]
            .agg(["min", "median", "max"])
            .round(3)
        )
        print(f"\n--- {col} ---")
        print(stats.to_string())

    print("\n=== (4) COHÉRENCE INTER-ÉQUIPES PAR MATCH (tolérance 1e-6) ===")
    ft_bad = 0
    ft_nan = 0
    xg_bad = 0
    for _, grp in result.groupby("match_id"):
        if len(grp) != 2:
            continue
        r0, r1 = grp.iloc[0], grp.iloc[1]
        ft0, ft1 = r0["field_tilt_pct"], r1["field_tilt_pct"]
        if pd.isna(ft0) or pd.isna(ft1):
            ft_nan += 1
        elif abs((ft0 + ft1) - 100.0) >= TOL:
            ft_bad += 1

        if (
            abs(r0["xg_sb_generated"] - r1["xg_sb_conceded"]) >= TOL
            or abs(r1["xg_sb_generated"] - r0["xg_sb_conceded"]) >= TOL
        ):
            xg_bad += 1

    print(f"Matchs où field_tilt_pct est NaN           : {ft_nan}")
    print(f"Matchs où field_tilt_pct ne somme pas à 100: {ft_bad}")
    print(f"Matchs où xg_sb_generated != xg_sb_conceded: {xg_bad}")

    print("\n=== (5) VALEURS MANQUANTES PAR INDICATEUR ===")
    print(result[INDICATOR_COLUMNS].isna().sum().to_string())


def main() -> None:
    """Compute indicators for all 1,517 matches across 4 leagues and export Parquet."""
    all_matches = pd.read_parquet(ALL_MATCHES_PATH)
    splits_df = pd.read_parquet(MATCH_SPLITS_PATH)[["match_id", "split"]]
    matches = (
        all_matches.merge(splits_df, on="match_id", how="left")
        .sort_values(["competition_id", "match_date", "match_id"])
        .reset_index(drop=True)
    )

    rows: list[dict[str, object]] = []
    for _, match_row in tqdm(
        matches.iterrows(),
        total=len(matches),
        desc="Calcul des 15 indicateurs (4 ligues)",
    ):
        match_id = int(match_row["match_id"])
        events = pd.read_parquet(EVENTS_DIR / f"events_{match_id}.parquet")
        events = normalize_team_names(events)
        events = _ensure_optional_columns(events)

        home_team = str(match_row["home_team"])
        away_team = str(match_row["away_team"])
        comp_id = int(match_row["competition_id"])
        league = str(match_row["competition"])
        split = str(match_row["split"])

        for team_name, opp_name, is_home in (
            (home_team, away_team, True),
            (away_team, home_team, False),
        ):
            row = compute_team_match_row(events, match_row, team_name, opp_name, is_home)
            row["competition_id"] = comp_id
            row["league"] = league
            row["split"] = split
            rows.append(row)

    result = pd.DataFrame(rows).rename(columns=XG_RENAME_MAP)

    ordered_cols = [
        "match_id",
        "competition_id",
        "league",
        "match_date",
        "match_week",
        "split",
        "team",
        "opponent",
        "is_home",
        "goals_non_penalty",
    ] + INDICATOR_COLUMNS
    result = result[ordered_cols]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUTPUT_PATH, index=False)

    shots_scored_path = PROJECT_ROOT / "data" / "processed" / "xg" / "shots_scored.parquet"
    if shots_scored_path.exists():
        from src.indicators.attach_xg_model import attach_model_xg

        result = attach_model_xg(result, pd.read_parquet(shots_scored_path))
        result.to_parquet(OUTPUT_PATH, index=False)

    print(f"\nFichier enregistré : {OUTPUT_PATH}")
    print(f"Dimensions : {result.shape[0]} lignes × {result.shape[1]} colonnes")

    _verify_and_print(result)


if __name__ == "__main__":
    main()
