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
MATCH_SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "match_splits.parquet"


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


@pytest.mark.skipif(not MATCH_SPLITS_PATH.exists(), reason="match_splits.parquet absent")
def test_match_splits_parquet_integrity() -> None:
    """Validate the generated 4-league split table against all Step 1.2 invariants."""
    splits_df = pd.read_parquet(MATCH_SPLITS_PATH)
    cutoff = pd.Timestamp("2016-03-07")
    dates = pd.to_datetime(splits_df["match_date"])

    assert list(splits_df.columns) == [
        "match_id",
        "competition_id",
        "match_date",
        "match_week",
        "split",
    ]

    # Exactly 1 demo match (267533), played on 2016-04-02
    demo = splits_df[splits_df["split"] == "demo"]
    assert len(demo) == 1
    assert int(demo["match_id"].iloc[0]) == 267533
    assert pd.to_datetime(demo["match_date"].iloc[0]) == pd.Timestamp("2016-04-02")

    if ALL_MATCHES_PATH.exists():
        all_matches = pd.read_parquet(ALL_MATCHES_PATH)
        assert compute_cutoff_date(all_matches) == cutoff
        demo_row = all_matches[all_matches["match_id"] == 267533].iloc[0]
        assert {demo_row["home_team"], demo_row["away_team"]} == {"Barcelona", "Real Madrid"}
        assert pd.to_datetime(demo_row["match_date"]) == pd.Timestamp("2016-04-02")

    # Exact cut-off boundary (excluding demo)
    non_demo = splits_df[splits_df["match_id"] != 267533]
    non_demo_dates = pd.to_datetime(non_demo["match_date"])
    assert (non_demo.loc[non_demo_dates <= cutoff, "split"] == "train").all()
    assert (non_demo.loc[non_demo_dates > cutoff, "split"] == "test").all()

    # No train after cut-off; no test on or before cut-off
    assert (dates[splits_df["split"] == "train"] <= cutoff).all()
    assert (dates[splits_df["split"] == "test"] > cutoff).all()

    # Train and test are both non-empty in each of the 4 leagues
    for comp_id in (2, 7, 11, 12):
        sub = splits_df[splits_df["competition_id"] == comp_id]
        assert (sub["split"] == "train").any(), f"train vide pour competition_id={comp_id}"
        assert (sub["split"] == "test").any(), f"test vide pour competition_id={comp_id}"

    # La Liga exact split counts
    laliga_counts = splits_df[splits_df["competition_id"] == 11]["split"].value_counts().to_dict()
    assert laliga_counts == {"train": 280, "test": 99, "demo": 1}
