"""Tests for LightGBM xG model and grouped early stopping (Step 2.4)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xg_features import SHOTS_PATH, make_cv_folds  # noqa: E402
from src.models.xg_gbm import (  # noqa: E402
    OOF_GBM_PATH,
    build_monotone_constraints,
    fit_predict_fold,
    make_inner_early_stopping_split,
    sample_random_configs,
)


def test_inner_early_stopping_split_grouped_and_disjoint() -> None:
    """Internal early-stopping split is strictly grouped by match_id and disjoint from outer val."""
    groups = pd.Series(np.repeat(np.arange(100), 10), name="match_id")
    outer_folds = make_cv_folds(groups, n_splits=5, seed=42)

    for k, (tr_idx, va_idx) in enumerate(outer_folds):
        fit_idx, es_idx = make_inner_early_stopping_split(
            tr_idx, groups, test_size=0.15, seed=42 + k + 1
        )
        m_fit = set(groups.iloc[fit_idx].tolist())
        m_es = set(groups.iloc[es_idx].tolist())
        m_va = set(groups.iloc[va_idx].tolist())

        assert m_fit.isdisjoint(m_es)
        assert m_fit.isdisjoint(m_va)
        assert m_es.isdisjoint(m_va)
        assert len(m_fit) > 0 and len(m_es) > 0


def test_sample_random_configs_deterministic() -> None:
    """Hyperparameter sampling must be identical for the same seed."""
    c1 = sample_random_configs(n_configs=10, seed=42)
    c2 = sample_random_configs(n_configs=10, seed=42)
    assert c1 == c2
    for cfg in c1:
        assert 4 <= cfg["num_leaves"] <= 31
        assert 0.02 <= cfg["learning_rate"] <= 0.10
        assert 50 <= cfg["min_child_samples"] <= 300
        assert 0.6 <= cfg["subsample"] <= 1.0
        assert cfg["subsample_freq"] == 1
        assert 0.6 <= cfg["colsample_bytree"] <= 1.0
        assert 0.0 <= cfg["reg_lambda"] <= 10.0


def test_monotone_constraints_mapping() -> None:
    """distance_to_goal gets -1, shot_angle gets +1, all other features get 0."""
    names = ["num__distance_to_goal", "num__shot_angle", "num__x", "bool__has_key_pass"]
    assert build_monotone_constraints(names) == [-1, 1, 0, 0]


def test_fit_predict_fold_reproducible_and_probs_in_0_1() -> None:
    """Predictions are deterministic with equal seed and strictly inside (0, 1)."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 6))
    y = (rng.random(300) < (1.0 / (1.0 + np.exp(-X[:, 0])))).astype(int)
    params = {
        "num_leaves": 8,
        "learning_rate": 0.05,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    }

    p1, i1 = fit_predict_fold(
        X[:180], y[:180], X[180:240], y[180:240], X[240:], params=params, seed=42, max_estimators=100
    )
    p2, i2 = fit_predict_fold(
        X[:180], y[:180], X[180:240], y[180:240], X[240:], params=params, seed=42, max_estimators=100
    )

    assert i1 == i2
    assert np.allclose(p1, p2, atol=1e-12)
    assert np.all((p1 > 0.0) & (p1 < 1.0))


@pytest.mark.skipif(
    not OOF_GBM_PATH.exists() or not SHOTS_PATH.exists(),
    reason="oof_gbm.parquet ou shots.parquet absent",
)
def test_oof_gbm_parquet_train_only_and_valid() -> None:
    """Saved OOF predictions contain strictly train shots and valid probabilities."""
    oof = pd.read_parquet(OOF_GBM_PATH)
    shots = pd.read_parquet(SHOTS_PATH, columns=["shot_id", "split"])
    train_ids = set(shots.loc[shots["split"] == "train", "shot_id"].tolist())
    non_train_ids = set(shots.loc[shots["split"] != "train", "shot_id"].tolist())

    assert list(oof.columns) == ["shot_id", "xg"]
    assert set(oof["shot_id"].tolist()) == train_ids
    assert set(oof["shot_id"].tolist()).isdisjoint(non_train_ids)
    assert (oof["xg"] > 0.0).all()
    assert (oof["xg"] < 1.0).all()
    assert oof["xg"].isna().sum() == 0
