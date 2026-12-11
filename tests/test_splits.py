"""Tests for the shared train / test / demo split."""

from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.splits import assign_splits, compute_cutoff_date  # noqa: E402

ALL_MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "all_matches.parquet"
LALIGA_PATH = PROJECT_ROOT / "data" / "processed" / "matches_laliga_1516.parquet"


def _toy_matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"match_id": 1, "competition_id": 11, "match_week": 28, "match_date": "2016-03-05"},
            {"match_id": 2, "competition_id": 11, "match_week": 28, "match_date": "2016-03-07"},
            {"match_id": 3, "competition_id": 11, "match_week": 29, "match_date": "2016-03-12"},
            {"match_id": 4, "competition_id": 2, "match_week": 30, "match_date": "2016-03-07"},
            {"match_id": 5, "competition_id": 2, "match_week": 31, "match_date": "2016-03-08"},
            {"match_id": 267533, "competition_id": 11, "match_week": 31, "match_date": "2016-04-02"},
        ]
    )


def test_cutoff_is_last_match_of_week_28_in_laliga() -> None:
    assert compute_cutoff_date(_toy_matches()) == pd.Timestamp("2016-03-07")


def test_assign_splits_toy_example() -> None:
    matches = _toy_matches()
    cutoff = compute_cutoff_date(matches)
    split = assign_splits(matches, cutoff)

    assert split.tolist() == ["train", "train", "test", "train", "test", "demo"]


def test_demo_match_is_never_train_or_test() -> None:
    matches = _toy_matches()
    split = assign_splits(matches, "2030-01-01")  # even with a cut-off far in the future
    assert split[matches["match_id"] == 267533].iloc[0] == "demo"


@pytest.mark.skipif(not LALIGA_PATH.exists(), reason="données locales absentes")
def test_real_laliga_cutoff_and_counts() -> None:
    matches = pd.read_parquet(LALIGA_PATH)
    cutoff = compute_cutoff_date(matches)
    split = assign_splits(matches, cutoff)

    assert cutoff == pd.Timestamp("2016-03-07")
    assert split.value_counts().to_dict() == {"train": 280, "test": 99, "demo": 1}
