"""Tests for the logistic regression xG model (Step 2.3)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xg_features import CATEGORICAL_FEATURES, SHOTS_PATH  # noqa: E402
from src.models.xg_logreg import (  # noqa: E402
    OOF_LOGREG_PATH,
    cluster_bootstrap_diff_ci,
    make_logreg_pipeline,
)


def _make_toy_shots(n: int = 80, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    dist = rng.uniform(5.0, 32.0, size=n)
    angle = rng.uniform(0.1, 1.0, size=n)
    y_coord = rng.uniform(20.0, 60.0, size=n)
    X = pd.DataFrame(
        {
            "distance_to_goal": dist,
            "shot_angle": angle,
            "x": 120.0 - dist * 0.9,
            "y": y_coord,
            "kp_length": np.where(rng.random(n) < 0.3, np.nan, rng.uniform(2.0, 25.0, size=n)),
            "kp_angle": np.where(rng.random(n) < 0.3, np.nan, rng.uniform(-1.5, 1.5, size=n)),
            "shot_first_time": rng.random(n) < 0.3,
            "under_pressure": rng.random(n) < 0.4,
            "shot_follows_dribble": rng.random(n) < 0.1,
            "has_key_pass": rng.random(n) < 0.7,
            "kp_cross": rng.random(n) < 0.2,
            "kp_cut_back": rng.random(n) < 0.1,
            "kp_through_ball": rng.random(n) < 0.1,
            "kp_switch": rng.random(n) < 0.05,
            **{col: rng.choice(["A", "B"], size=n) for col in CATEGORICAL_FEATURES},
        }
    )
    prob = 1.0 / (1.0 + np.exp(0.15 * dist - 1.5))
    y = (rng.random(n) < prob).astype(int)
    return X, y


def test_logreg_reproducible_and_probs_in_0_1() -> None:
    """Pipeline predictions are strictly in (0, 1) and identical with the same seed."""
    X, y = _make_toy_shots(n=120, seed=7)
    p1 = make_logreg_pipeline(C=0.3, min_category_count=5, seed=42)
    p2 = make_logreg_pipeline(C=0.3, min_category_count=5, seed=42)

    p1.fit(X.iloc[:90], y[:90])
    p2.fit(X.iloc[:90], y[:90])

    preds1 = p1.predict_proba(X.iloc[90:])[:, 1]
    preds2 = p2.predict_proba(X.iloc[90:])[:, 1]

    assert np.allclose(preds1, preds2, atol=1e-12)
    assert np.all((preds1 > 0.0) & (preds1 < 1.0))


def test_cluster_bootstrap_deterministic() -> None:
    """Match-level bootstrap returns deterministic 95% CIs."""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=100)
    pm = rng.uniform(0.05, 0.4, size=100)
    pr = rng.uniform(0.05, 0.4, size=100)
    mids = np.repeat(np.arange(10), 10)

    r1 = cluster_bootstrap_diff_ci(y, pm, pr, mids, n_bootstrap=200, seed=42)
    r2 = cluster_bootstrap_diff_ci(y, pm, pr, mids, n_bootstrap=200, seed=42)

    assert r1 == r2
    assert r1["log_loss_diff"][1] <= r1["log_loss_diff"][0] <= r1["log_loss_diff"][2]
    assert r1["brier_diff"][1] <= r1["brier_diff"][0] <= r1["brier_diff"][2]


@pytest.mark.skipif(
    not OOF_LOGREG_PATH.exists() or not SHOTS_PATH.exists(),
    reason="oof_logreg.parquet ou shots.parquet absent",
)
def test_oof_logreg_parquet_train_only_and_valid() -> None:
    """Saved OOF predictions contain strictly train shots and valid probabilities."""
    oof = pd.read_parquet(OOF_LOGREG_PATH)
    shots = pd.read_parquet(SHOTS_PATH, columns=["shot_id", "split"])
    train_ids = set(shots.loc[shots["split"] == "train", "shot_id"].tolist())
    non_train_ids = set(shots.loc[shots["split"] != "train", "shot_id"].tolist())

    assert list(oof.columns) == ["shot_id", "xg"]
    assert set(oof["shot_id"].tolist()) == train_ids
    assert set(oof["shot_id"].tolist()).isdisjoint(non_train_ids)
    assert (oof["xg"] > 0.0).all()
    assert (oof["xg"] < 1.0).all()
    assert oof["xg"].isna().sum() == 0
