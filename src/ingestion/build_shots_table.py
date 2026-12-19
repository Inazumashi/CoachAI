"""Build clean, leakage-free shot tables for the xG model (CoachAI Step 1.3).

Outputs in `data/processed/`:
- `shots.parquet`: non-penalty shots with ONLY pre-shot features (31 exact columns).
- `shots_reference.parquet`: during/post-shot reference columns (never fed to the model).
- `penalties.parquet`: penalty shots with identifiers, split, and `is_goal`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.common.team_names import normalize_team_names

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALL_MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "all_matches.parquet"
MATCH_SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "match_splits.parquet"
EVENTS_DIR = PROJECT_ROOT / "data" / "raw" / "events"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SHOTS_PATH = PROCESSED_DIR / "shots.parquet"
SHOTS_REF_PATH = PROCESSED_DIR / "shots_reference.parquet"
PENALTIES_PATH = PROCESSED_DIR / "penalties.parquet"

SHOTS_COLUMNS = [
    "shot_id",
    "match_id",
    "competition_id",
    "match_date",
    "team",
    "opponent",
    "player",
    "split",
    "is_goal",
    "x",
    "y",
    "distance_to_goal",
    "shot_angle",
    "shot_body_part",
    "shot_technique",
    "shot_type",
    "play_pattern",
    "shot_first_time",
    "under_pressure",
    "shot_follows_dribble",
    "has_key_pass",
    "kp_length",
    "kp_angle",
    "kp_height",
    "kp_cross",
    "kp_cut_back",
    "kp_through_ball",
    "kp_switch",
    "kp_technique",
    "kp_type",
    "kp_body_part",
]

SHOTS_REF_COLUMNS = [
    "shot_id",
    "shot_outcome",
    "shot_end_location",
    "ref_statsbomb_xg",
    "shot_deflected",
    "shot_saved_off_target",
    "shot_saved_to_post",
    "shot_redirect",
    "shot_aerial_won",
    "shot_one_on_one",
    "shot_open_goal",
    "shot_freeze_frame",
]

PENALTIES_COLUMNS = [
    "shot_id",
    "match_id",
    "competition_id",
    "match_date",
    "team",
    "opponent",
    "player",
    "split",
    "is_goal",
]

KP_NUMERIC_MAP = {
    "pass_length": "kp_length",
    "pass_angle": "kp_angle",
}
KP_CATEGORICAL_MAP = {
    "pass_height": "kp_height",
    "pass_technique": "kp_technique",
    "pass_type": "kp_type",
    "pass_body_part": "kp_body_part",
}
KP_BOOL_MAP = {
    "pass_cross": "kp_cross",
    "pass_cut_back": "kp_cut_back",
    "pass_through_ball": "kp_through_ball",
    "pass_switch": "kp_switch",
}
ALL_KP_MAP = {**KP_NUMERIC_MAP, **KP_CATEGORICAL_MAP, **KP_BOOL_MAP}

GOAL_X = 120.0
GOAL_Y = 40.0
PITCH_WIDTH = 80.0
GOAL_WIDTH = 8.0


def compute_shot_geometry(
    x: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (distance_to_goal, shot_angle) from raw coordinates.

    Coordinates are clipped to [0, 120] x [0, 80] *only* for the geometric
    calculation so out-of-bounds shots never yield negative angles.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    x_c = np.clip(x_arr, 0.0, GOAL_X)
    y_c = np.clip(y_arr, 0.0, PITCH_WIDTH)

    dx = GOAL_X - x_c
    dy = np.abs(GOAL_Y - y_c)

    distance = np.sqrt(dx**2 + dy**2)
    half_g_sq = (GOAL_WIDTH / 2.0) ** 2  # 16.0
    angle = np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - half_g_sq)
    return distance, angle


def _extract_xy(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Extract raw (x, y) arrays from StatsBomb `location` arrays/lists."""
    n = len(series)
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    for i, val in enumerate(series):
        if isinstance(val, (list, tuple, np.ndarray)) and len(val) >= 2:
            xs[i] = float(val[0])
            ys[i] = float(val[1])
    return xs, ys


def _get_bool_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a clean boolean Series (missing column or NaN -> False)."""
    if col not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)
    return df[col].fillna(False).astype(bool)


def _get_col_or_none(df: pd.DataFrame, col: str) -> pd.Series:
    """Return column if present, else a Series of None."""
    if col not in df.columns:
        return pd.Series([None] * len(df), index=df.index, dtype="object")
    return df[col]


def _extract_match_shots(
    events: pd.DataFrame,
    match_id: int,
    competition_id: int,
    match_date: str,
    home_team: str,
    away_team: str,
    split: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract (non_penalty_shots, reference_cols, penalties) for a single match."""
    events = normalize_team_names(events)

    if "type" not in events.columns or "period" not in events.columns:
        return (
            pd.DataFrame(columns=SHOTS_COLUMNS),
            pd.DataFrame(columns=SHOTS_REF_COLUMNS),
            pd.DataFrame(columns=PENALTIES_COLUMNS),
        )

    shots = events[(events["type"] == "Shot") & (events["period"].isin([1, 2]))].copy()
    if shots.empty:
        return (
            pd.DataFrame(columns=SHOTS_COLUMNS),
            pd.DataFrame(columns=SHOTS_REF_COLUMNS),
            pd.DataFrame(columns=PENALTIES_COLUMNS),
        )

    # Identifiers & target
    shot_id = shots["id"].astype(str)
    team = shots["team"].astype(str)
    opponent = np.where(team == home_team, away_team, home_team)
    player = _get_col_or_none(shots, "player").astype(str)
    shot_outcome = _get_col_or_none(shots, "shot_outcome")
    is_goal = (shot_outcome == "Goal").astype(int)
    shot_type = _get_col_or_none(shots, "shot_type")

    is_penalty = shot_type == "Penalty"

    # Penalties dataframe
    pen_mask = is_penalty.to_numpy()
    pen_df = pd.DataFrame(
        {
            "shot_id": shot_id.to_numpy()[pen_mask],
            "match_id": match_id,
            "competition_id": competition_id,
            "match_date": match_date,
            "team": team.to_numpy()[pen_mask],
            "opponent": opponent[pen_mask],
            "player": player.to_numpy()[pen_mask],
            "split": split,
            "is_goal": is_goal.to_numpy()[pen_mask],
        }
    )

    # Non-penalty shots
    np_mask = ~pen_mask
    if not np.any(np_mask):
        return (
            pd.DataFrame(columns=SHOTS_COLUMNS),
            pd.DataFrame(columns=SHOTS_REF_COLUMNS),
            pen_df,
        )

    np_shots = shots.loc[np_mask].copy()
    np_shot_id = shot_id.loc[np_mask].reset_index(drop=True)
    np_team = team.loc[np_mask].reset_index(drop=True)
    np_opponent = opponent[np_mask]
    np_player = player.loc[np_mask].reset_index(drop=True)
    np_is_goal = is_goal.loc[np_mask].reset_index(drop=True)

    # Coordinates & geometry
    x_raw, y_raw = _extract_xy(np_shots["location"])
    distance, angle = compute_shot_geometry(x_raw, y_raw)

    # Key pass lookup (same match, type == "Pass")
    passes = events[events["type"] == "Pass"].copy() if "id" in events.columns else pd.DataFrame()
    if not passes.empty:
        passes_lookup = pd.DataFrame({"kp_id": passes["id"].astype(str)})
        for src_col, dst_col in KP_NUMERIC_MAP.items():
            if src_col in passes.columns:
                passes_lookup[dst_col] = pd.to_numeric(passes[src_col], errors="coerce")
            else:
                passes_lookup[dst_col] = np.nan
        for src_col, dst_col in KP_CATEGORICAL_MAP.items():
            if src_col in passes.columns:
                passes_lookup[dst_col] = passes[src_col].fillna("none").astype(str)
            else:
                passes_lookup[dst_col] = "none"
        for src_col, dst_col in KP_BOOL_MAP.items():
            passes_lookup[dst_col] = _get_bool_col(passes, src_col).to_numpy()
        passes_lookup = passes_lookup.drop_duplicates(subset=["kp_id"]).set_index("kp_id")
    else:
        passes_lookup = pd.DataFrame(columns=list(ALL_KP_MAP.values()))
        passes_lookup.index.name = "kp_id"

    if "shot_key_pass_id" in np_shots.columns:
        kp_ids = np_shots["shot_key_pass_id"].astype("string").reset_index(drop=True)
        valid_kp = kp_ids.notna() & kp_ids.isin(passes_lookup.index)
    else:
        kp_ids = pd.Series([pd.NA] * len(np_shots), dtype="string")
        valid_kp = pd.Series(False, index=range(len(np_shots)), dtype=bool)

    joined_kp = passes_lookup.reindex(kp_ids.astype(object).where(valid_kp, None).tolist()).reset_index(drop=True)

    # Assemble clean pre-shot DataFrame
    shots_out = pd.DataFrame(
        {
            "shot_id": np_shot_id,
            "match_id": match_id,
            "competition_id": competition_id,
            "match_date": match_date,
            "team": np_team,
            "opponent": np_opponent,
            "player": np_player,
            "split": split,
            "is_goal": np_is_goal,
            "x": x_raw,
            "y": y_raw,
            "distance_to_goal": distance,
            "shot_angle": angle,
            "shot_body_part": _get_col_or_none(np_shots, "shot_body_part").reset_index(drop=True),
            "shot_technique": _get_col_or_none(np_shots, "shot_technique").reset_index(drop=True),
            "shot_type": _get_col_or_none(np_shots, "shot_type").reset_index(drop=True),
            "play_pattern": _get_col_or_none(np_shots, "play_pattern").reset_index(drop=True),
            "shot_first_time": _get_bool_col(np_shots, "shot_first_time").to_numpy(),
            "under_pressure": _get_bool_col(np_shots, "under_pressure").to_numpy(),
            "shot_follows_dribble": _get_bool_col(np_shots, "shot_follows_dribble").to_numpy(),
            "has_key_pass": valid_kp.to_numpy(dtype=bool),
        }
    )

    for col in KP_NUMERIC_MAP.values():
        shots_out[col] = pd.to_numeric(joined_kp[col], errors="coerce").astype("float64")
    for col in KP_CATEGORICAL_MAP.values():
        shots_out[col] = joined_kp[col].fillna("none").astype(str)
    for col in KP_BOOL_MAP.values():
        shots_out[col] = joined_kp[col].fillna(False).astype(bool)

    shots_out = shots_out[SHOTS_COLUMNS]

    # Reference DataFrame (during / post-shot columns — NEVER used as model input)
    ref_out = pd.DataFrame(
        {
            "shot_id": np_shot_id,
            "shot_outcome": _get_col_or_none(np_shots, "shot_outcome").reset_index(drop=True),
            "shot_end_location": _get_col_or_none(np_shots, "shot_end_location").reset_index(drop=True),
            "ref_statsbomb_xg": pd.to_numeric(
                _get_col_or_none(np_shots, "shot_statsbomb_xg").reset_index(drop=True),
                errors="coerce",
            ),
            "shot_deflected": _get_col_or_none(np_shots, "shot_deflected").reset_index(drop=True),
            "shot_saved_off_target": _get_col_or_none(np_shots, "shot_saved_off_target").reset_index(drop=True),
            "shot_saved_to_post": _get_col_or_none(np_shots, "shot_saved_to_post").reset_index(drop=True),
            "shot_redirect": _get_col_or_none(np_shots, "shot_redirect").reset_index(drop=True),
            "shot_aerial_won": _get_col_or_none(np_shots, "shot_aerial_won").reset_index(drop=True),
            "shot_one_on_one": _get_col_or_none(np_shots, "shot_one_on_one").reset_index(drop=True),
            "shot_open_goal": _get_col_or_none(np_shots, "shot_open_goal").reset_index(drop=True),
            "shot_freeze_frame": _get_col_or_none(np_shots, "shot_freeze_frame").reset_index(drop=True),
        }
    )[SHOTS_REF_COLUMNS]

    return shots_out, ref_out, pen_df


def build_shots_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build and save `shots.parquet`, `shots_reference.parquet`, and `penalties.parquet`."""
    splits_df = pd.read_parquet(MATCH_SPLITS_PATH)
    all_matches = pd.read_parquet(ALL_MATCHES_PATH)[
        ["match_id", "competition", "home_team", "away_team"]
    ]
    meta = splits_df.merge(all_matches, on="match_id", how="left")

    shot_frames = []
    ref_frames = []
    pen_frames = []

    for row in tqdm(meta.itertuples(index=False), total=len(meta), desc="Extraction tirs"):
        mid = int(row.match_id)
        events = pd.read_parquet(EVENTS_DIR / f"events_{mid}.parquet")
        s_df, r_df, p_df = _extract_match_shots(
            events=events,
            match_id=mid,
            competition_id=int(row.competition_id),
            match_date=str(row.match_date),
            home_team=str(row.home_team),
            away_team=str(row.away_team),
            split=str(row.split),
        )
        if not s_df.empty:
            shot_frames.append(s_df)
            ref_frames.append(r_df)
        if not p_df.empty:
            pen_frames.append(p_df)

    shots_df = pd.concat(shot_frames, ignore_index=True)[SHOTS_COLUMNS]
    ref_df = pd.concat(ref_frames, ignore_index=True)[SHOTS_REF_COLUMNS]
    pens_df = pd.concat(pen_frames, ignore_index=True)[PENALTIES_COLUMNS]

    # Enforce strict final dtypes
    for col in ("kp_length", "kp_angle", "x", "y", "distance_to_goal", "shot_angle"):
        shots_df[col] = pd.to_numeric(shots_df[col], errors="coerce").astype("float64")
    for col in ("kp_height", "kp_technique", "kp_type", "kp_body_part"):
        shots_df[col] = shots_df[col].fillna("none").astype(str)
    for col in (
        "shot_first_time",
        "under_pressure",
        "shot_follows_dribble",
        "has_key_pass",
        "kp_cross",
        "kp_cut_back",
        "kp_through_ball",
        "kp_switch",
    ):
        shots_df[col] = shots_df[col].fillna(False).astype(bool)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    shots_df.to_parquet(SHOTS_PATH, index=False)
    ref_df.to_parquet(SHOTS_REF_PATH, index=False)
    pens_df.to_parquet(PENALTIES_PATH, index=False)

    # Summary reports
    print("\n=== VOLUME PAR LIGUE ET SPLIT ===")
    print(f"Tirs hors penaltys : {len(shots_df)}")
    print(f"Penaltys           : {len(pens_df)}")
    print(f"Total tirs         : {len(shots_df) + len(pens_df)}")

    print("\nTirs hors penaltys (competition_id x split) :")
    print(pd.crosstab(shots_df["competition_id"], shots_df["split"], margins=True).to_string())

    print("\nPenaltys (competition_id x split) :")
    print(pd.crosstab(pens_df["competition_id"], pens_df["split"], margins=True).to_string())

    print("\n=== TAUX DE BUTS ===")
    print(f"Hors penaltys : {shots_df['is_goal'].mean() * 100:.2f} % ({int(shots_df['is_goal'].sum())} / {len(shots_df)})")
    print(f"Penaltys      : {pens_df['is_goal'].mean() * 100:.2f} % ({int(pens_df['is_goal'].sum())} / {len(pens_df)})")

    print("\n=== VALEURS MANQUANTES (shots.parquet) ===")
    na_counts = shots_df.isna().sum()
    print(na_counts.to_string())

    print("\n=== ÉQUIPES UNIQUES PAR LIGUE (shots.parquet) ===")
    print(shots_df.groupby("competition_id")["team"].nunique().to_string())

    print("\n=== TIR HORS BORNES DU MATCH 3754162 ===")
    oob = shots_df[(shots_df["match_id"] == 3754162) & ((shots_df["x"] > 120.0) | (shots_df["x"] < 0.0) | (shots_df["y"] > 80.0) | (shots_df["y"] < 0.0))]
    print(oob[["shot_id", "match_id", "team", "x", "y", "distance_to_goal", "shot_angle"]].to_string(index=False))

    return shots_df, ref_df, pens_df


if __name__ == "__main__":
    build_shots_tables()
