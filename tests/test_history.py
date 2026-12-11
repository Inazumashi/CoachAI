"""Tests for anti-leakage match history filtering."""

from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.history import get_previous_matches  # noqa: E402

LALIGA_MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "matches_laliga_1516.parquet"


def test_get_previous_matches_ignores_future_and_same_day() -> None:
    """Verify strictly anterior filtering and exclusion of other teams."""
    matches = pd.DataFrame(
        [
            {"match_id": 1, "match_date": "2016-01-10", "home_team": "Real Madrid", "away_team": "Valencia"},
            {"match_id": 2, "match_date": "2016-03-20", "home_team": "Sevilla", "away_team": "Real Madrid"},
            {"match_id": 3, "match_date": "2016-04-02", "home_team": "Barcelona", "away_team": "Real Madrid"},
            {"match_id": 4, "match_date": "2016-04-09", "home_team": "Real Madrid", "away_team": "Eibar"},
            {"match_id": 5, "match_date": "2016-05-01", "home_team": "Getafe", "away_team": "Barcelona"},
        ]
    )

    prev = get_previous_matches("Real Madrid", "2016-04-02", matches)

    assert list(prev["match_id"]) == [1, 2]
    assert (pd.to_datetime(prev["match_date"]) < pd.to_datetime("2016-04-02")).all()
    assert 3 not in prev["match_id"].values  # match du jour exclu
    assert 4 not in prev["match_id"].values  # match futur exclu
    assert 5 not in prev["match_id"].values  # autre equipe exclue


@pytest.mark.skipif(
    not LALIGA_MATCHES_PATH.exists(),
    reason="Données locales absentes : data/processed/matches_laliga_1516.parquet",
)
def test_get_previous_matches_real_clasico_count() -> None:
    """Verify Real Madrid has exactly 30 prior matches before J31 (2016-04-02)."""
    matches = pd.read_parquet(LALIGA_MATCHES_PATH)

    prev = get_previous_matches("Real Madrid", "2016-04-02", matches)

    assert len(prev) == 30
    assert (pd.to_datetime(prev["match_date"]) < pd.to_datetime("2016-04-02")).all()
    assert 267533 not in prev["match_id"].values
