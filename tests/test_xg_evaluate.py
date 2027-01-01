"""Tests for Step 2.5 final test evaluation guardrails and alignment."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xg_evaluate import (  # noqa: E402
    PREDS_TEST_PATH,
    align_reference_xg,
    evaluate_on_test,
)
from src.models.xg_features import SHOTS_PATH  # noqa: E402
from src.models.xg_logreg import cluster_bootstrap_diff_ci  # noqa: E402


def test_guardrail_refuses_overwrite_without_force(tmp_path: Path) -> None:
    """evaluate_on_test must refuse to overwrite an existing metrics_test.json without --force."""
    existing_metrics = tmp_path / "metrics_test.json"
    existing_metrics.write_text('{"locked": true}', encoding="utf-8")

    with pytest.raises(FileExistsError):
        evaluate_on_test(metrics_path=existing_metrics, force=False)


def test_align_reference_xg_exact_shot_id() -> None:
    """Exact alignment succeeds; missing or duplicate shot_id raises ValueError."""
    test_df = pd.DataFrame({"shot_id": ["s1", "s2"], "is_goal": [0, 1]})
    ref_ok = pd.DataFrame({"shot_id": ["s2", "s1"], "ref_statsbomb_xg": [0.4, 0.1]})
    aligned = align_reference_xg(test_df, ref_ok)
    assert aligned["ref_statsbomb_xg"].tolist() == [0.1, 0.4]

    ref_missing = pd.DataFrame({"shot_id": ["s1"], "ref_statsbomb_xg": [0.1]})
    with pytest.raises(ValueError):
        align_reference_xg(test_df, ref_missing)


def test_bootstrap_2000_reproducible() -> None:
    """2,000-resample match-level bootstrap is strictly reproducible with seed=42."""
    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, size=150)
    pm = rng.uniform(0.02, 0.5, size=150)
    pr = rng.uniform(0.02, 0.5, size=150)
    mids = np.repeat(np.arange(15), 10)

    r1 = cluster_bootstrap_diff_ci(y, pm, pr, mids, n_bootstrap=2000, seed=42)
    r2 = cluster_bootstrap_diff_ci(y, pm, pr, mids, n_bootstrap=2000, seed=42)
    assert r1 == r2


@pytest.mark.skipif(
    not PREDS_TEST_PATH.exists() or not SHOTS_PATH.exists(),
    reason="preds_test.parquet ou shots.parquet absent",
)
def test_preds_test_contains_only_test_shots() -> None:
    """Saved test predictions contain strictly split == 'test' shots (zero train/demo)."""
    preds = pd.read_parquet(PREDS_TEST_PATH)
    shots = pd.read_parquet(SHOTS_PATH, columns=["shot_id", "split"])
    test_ids = set(shots.loc[shots["split"] == "test", "shot_id"].tolist())
    non_test_ids = set(shots.loc[shots["split"] != "test", "shot_id"].tolist())

    assert set(preds["split"].unique()) == {"test"}
    assert set(preds["shot_id"].tolist()) == test_ids
    assert set(preds["shot_id"].tolist()).isdisjoint(non_test_ids)
