"""Tests for the clean shots table and anti-leakage separation (Step 1.3)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.build_shots_table import compute_shot_geometry  # noqa: E402

SHOTS_PATH = PROJECT_ROOT / "data" / "processed" / "shots.parquet"

FORBIDDEN_COLUMNS = [
    "shot_end_location",
    "shot_outcome",
    "shot_statsbomb_xg",
    "ref_statsbomb_xg",
    "shot_freeze_frame",
    "shot_deflected",
    "shot_one_on_one",
]


def test_shot_geometry_hand_calculated() -> None:
    """Verify distance_to_goal and shot_angle on 3 hand-calculated shots."""
    xs = np.array([108.0, 120.2, 110.0])
    ys = np.array([40.0, 1.0, 30.0])
    distances, angles = compute_shot_geometry(xs, ys)

    # Shot 1: (108, 40) -> dx=12, dy=0 -> dist=12, angle=arctan2(96, 128)
    assert distances[0] == pytest.approx(12.0, abs=1e-6)
    assert angles[0] == pytest.approx(np.arctan2(96.0, 128.0), abs=1e-6)
    assert angles[0] == pytest.approx(0.643501, abs=1e-5)

    # Shot 2: out-of-bounds (120.2, 1.0) -> clipped to (120.0, 1.0) -> dx=0, dy=39 -> angle=0.0 (>= 0)
    assert distances[1] == pytest.approx(39.0, abs=1e-6)
    assert angles[1] == pytest.approx(0.0, abs=1e-9)
    assert angles[1] >= 0.0

    # Shot 3: (110, 30) -> dx=10, dy=10 -> dist=sqrt(200), angle=arctan2(80, 184)
    assert distances[2] == pytest.approx(np.sqrt(200.0), abs=1e-6)
    assert angles[2] == pytest.approx(np.arctan2(80.0, 184.0), abs=1e-6)


@pytest.mark.skipif(not SHOTS_PATH.exists(), reason="shots.parquet absent")
def test_shots_parquet_no_forbidden_columns() -> None:
    """Ensure no during/post-shot leakage column exists in shots.parquet."""
    cols = set(pd.read_parquet(SHOTS_PATH).columns)
    found_forbidden = [c for c in FORBIDDEN_COLUMNS if c in cols]
    assert found_forbidden == [], f"Colonnes interdites détectées : {found_forbidden}"


@pytest.mark.skipif(not SHOTS_PATH.exists(), reason="shots.parquet absent")
def test_shots_parquet_kp_numeric_dtypes() -> None:
    """Ensure kp_length and kp_angle are strictly numeric (never object/string)."""
    df = pd.read_parquet(SHOTS_PATH, columns=["kp_length", "kp_angle"])
    assert pd.api.types.is_numeric_dtype(df["kp_length"])
    assert pd.api.types.is_numeric_dtype(df["kp_angle"])


@pytest.mark.skipif(not SHOTS_PATH.exists(), reason="shots.parquet absent")
def test_shots_parquet_twenty_unique_teams_per_league() -> None:
    """Ensure every league (especially Ligue 1) has exactly 20 unique teams."""
    df = pd.read_parquet(SHOTS_PATH, columns=["competition_id", "team"])
    counts = df.groupby("competition_id")["team"].nunique().to_dict()
    assert counts == {2: 20, 7: 20, 11: 20, 12: 20}
