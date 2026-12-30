"""Tests for xG feature matrix, anti-leakage checks, and grouped CV folds (Step 2.1)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xg_features import (  # noqa: E402
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    FORBIDDEN_COLUMNS,
    OTHER_CATEGORY_LABEL,
    RareCategoryGrouper,
    SHOTS_PATH,
    assert_no_forbidden_columns,
    build_design,
    make_cv_folds,
    make_preprocessor,
)


def test_assert_no_forbidden_columns_triggers() -> None:
    """Assertion must fail whenever any forbidden identifier or reference column is passed."""
    assert_no_forbidden_columns(ALL_FEATURES)
    for bad_col in ("shot_id", "match_id", "team", "ref_statsbomb_xg", "shot_outcome", "shot_freeze_frame"):
        with pytest.raises(AssertionError):
            assert_no_forbidden_columns(ALL_FEATURES + [bad_col])


def test_make_cv_folds_no_match_leakage_and_deterministic() -> None:
    """No match_id appears in two folds, and same seed yields identical folds."""
    rng = np.random.default_rng(0)
    match_ids = np.repeat(np.arange(100, 150), 10)  # 50 matches x 10 shots
    rng.shuffle(match_ids)
    groups = pd.Series(match_ids, name="match_id")

    folds_a = make_cv_folds(groups, n_splits=5, seed=42)
    folds_b = make_cv_folds(groups, n_splits=5, seed=42)

    assert len(folds_a) == 5
    seen_val_matches: set[int] = set()
    for (tr_a, va_a), (tr_b, va_b) in zip(folds_a, folds_b):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(va_a, va_b)

        tr_m = set(groups.iloc[tr_a].tolist())
        va_m = set(groups.iloc[va_a].tolist())
        assert tr_m.isdisjoint(va_m)
        assert seen_val_matches.isdisjoint(va_m)
        seen_val_matches |= va_m

    assert seen_val_matches == set(groups.unique().tolist())


def test_rare_category_grouper_no_leakage() -> None:
    """Categories rare on fit subset become 'Other' even if frequent in validation subset."""
    fit_df = pd.DataFrame({"cat": ["A"] * 60 + ["B"] * 10})
    val_df = pd.DataFrame({"cat": ["B"] * 100 + ["UNSEEN"] * 20})

    grouper = RareCategoryGrouper(min_count=50, other_label=OTHER_CATEGORY_LABEL)
    grouper.fit(fit_df)
    transformed_val = grouper.transform(val_df).ravel()

    assert set(transformed_val.tolist()) == {OTHER_CATEGORY_LABEL}
    assert "A" in grouper.frequent_categories_[0]
    assert "B" not in grouper.frequent_categories_[0]


def test_preprocessor_handles_missing_kp_and_rare_cats_inside_fold() -> None:
    """Missing kp_length/kp_angle are imputed to 0.0 and rare cats grouped strictly on fit subset."""
    n = 60
    df = pd.DataFrame(
        {
            "distance_to_goal": np.linspace(5.0, 25.0, n),
            "shot_angle": np.linspace(0.2, 1.0, n),
            "x": np.linspace(95.0, 115.0, n),
            "y": np.linspace(30.0, 50.0, n),
            "kp_length": [np.nan] * 20 + [10.0] * 40,
            "kp_angle": [np.nan] * 20 + [0.5] * 40,
            "shot_first_time": [False] * n,
            "under_pressure": [True] * 10 + [False] * (n - 10),
            "shot_follows_dribble": [False] * n,
            "has_key_pass": [False] * 20 + [True] * 40,
            "kp_cross": [False] * n,
            "kp_cut_back": [False] * n,
            "kp_through_ball": [False] * n,
            "kp_switch": [False] * n,
            **{col: ["Common"] * 55 + ["RareMod"] * 5 for col in CATEGORICAL_FEATURES},
        }
    )

    prep = make_preprocessor(scale_numeric=True, min_category_count=50)
    X_fit = prep.fit_transform(df.iloc[:55])  # 55 Common, 0 RareMod
    X_val = prep.transform(df.iloc[55:])     # 5 RareMod (unseen on fit)

    assert not np.isnan(X_fit).any()
    assert not np.isnan(X_val).any()
    # has_key_pass column (index 9 = 6 num + 3 bool) must remain intact
    assert np.allclose(X_val[:, 9], 1.0)


@pytest.mark.skipif(not SHOTS_PATH.exists(), reason="shots.parquet absent")
def test_build_design_train_excludes_test_and_demo_and_forbidden() -> None:
    """build_design('train') returns only whitelisted columns and train matches only."""
    full_df = pd.read_parquet(SHOTS_PATH, columns=["match_id", "split"])
    non_train_matches = set(full_df.loc[full_df["split"] != "train", "match_id"].tolist())
    train_matches_expected = set(full_df.loc[full_df["split"] == "train", "match_id"].tolist())

    X_train, y_train, groups_train = build_design("train")

    assert list(X_train.columns) == ALL_FEATURES
    assert set(X_train.columns).isdisjoint(FORBIDDEN_COLUMNS)
    assert len(X_train) == len(y_train) == len(groups_train)
    assert set(groups_train.tolist()) == train_matches_expected
    assert set(groups_train.tolist()).isdisjoint(non_train_matches)
