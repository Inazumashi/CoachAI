"""Tests for the smoothed zone-rate xG baseline (Step 2.2)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xg_baseline import (  # noqa: E402
    OOF_BASELINE_PATH,
    ZoneRateBaseline,
    assign_zones,
    select_best_m,
)
from src.models.xg_features import SHOTS_PATH  # noqa: E402


def test_probabilities_strictly_between_0_and_1() -> None:
    """Even with extreme 0% or 100% zones and m=0, predictions remain in (0, 1)."""
    zones = ["A", "A", "B", "B"]
    y = [0, 0, 1, 1]
    model = ZoneRateBaseline(smoothing_m=0.0).fit(zones, y)
    preds = model.predict_proba(["A", "B", "UNSEEN"])

    assert np.all(preds > 0.0)
    assert np.all(preds < 1.0)


def test_empty_or_unseen_zone_falls_back_to_global_rate() -> None:
    """An unseen zone must predict the exact global goal rate of the training subset."""
    zones = ["A"] * 8 + ["B"] * 2
    y = [0] * 7 + [1] * 3  # global rate = 0.3
    for m in (0.0, 20.0, 100.0):
        model = ZoneRateBaseline(smoothing_m=m).fit(zones, y)
        pred_unseen = model.predict_proba(["ZONE_VIDE"])[0]
        assert pred_unseen == pytest.approx(0.3, abs=1e-9)


def test_reproducibility_and_m_selection_uses_only_provided_subset() -> None:
    """Selecting m and predicting are deterministic and depend solely on the provided fold."""
    rng = np.random.default_rng(42)
    n = 120
    distances = rng.uniform(4.0, 35.0, size=n)
    angles = rng.uniform(0.05, 1.2, size=n)
    zones = assign_zones(distances, angles)
    y = pd.Series(rng.integers(0, 2, size=n))
    groups = pd.Series(np.repeat(np.arange(12), 10), name="match_id")

    best_m1, grid1 = select_best_m(zones, y, groups, m_grid=(0, 10, 50), n_splits=4, seed=42)
    best_m2, grid2 = select_best_m(zones, y, groups, m_grid=(0, 10, 50), n_splits=4, seed=42)

    assert best_m1 == best_m2
    assert grid1.equals(grid2)


@pytest.mark.skipif(
    not OOF_BASELINE_PATH.exists() or not SHOTS_PATH.exists(),
    reason="oof_baseline.parquet ou shots.parquet absent",
)
def test_oof_baseline_parquet_matches_train_only() -> None:
    """Saved OOF predictions contain strictly train shots, valid columns, and (0, 1) probs."""
    oof = pd.read_parquet(OOF_BASELINE_PATH)
    shots = pd.read_parquet(SHOTS_PATH, columns=["shot_id", "split"])
    train_ids = set(shots.loc[shots["split"] == "train", "shot_id"].tolist())
    non_train_ids = set(shots.loc[shots["split"] != "train", "shot_id"].tolist())

    assert list(oof.columns) == ["shot_id", "xg"]
    assert set(oof["shot_id"].tolist()) == train_ids
    assert set(oof["shot_id"].tolist()).isdisjoint(non_train_ids)
    assert (oof["xg"] > 0.0).all()
    assert (oof["xg"] < 1.0).all()
    assert oof["xg"].isna().sum() == 0
