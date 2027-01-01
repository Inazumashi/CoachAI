"""Unit and integrity tests for Step 2.7 (shot scoring and indicator wiring)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indicators.attach_xg_model import (  # noqa: E402
    HOME_XG_COLUMNS,
    INDICATORS_4L_PATH,
    SB_XG_COLUMNS,
    attach_model_xg,
)
from src.models.xg_evaluate import PREDS_TEST_PATH  # noqa: E402
from src.models.xg_features import SHOTS_PATH  # noqa: E402
from src.models.xg_logreg import OOF_LOGREG_PATH  # noqa: E402
from src.models.xg_score_shots import SHOTS_SCORED_PATH  # noqa: E402

HAS_SCORED_DATA = (
    SHOTS_PATH.exists()
    and SHOTS_SCORED_PATH.exists()
    and OOF_LOGREG_PATH.exists()
    and PREDS_TEST_PATH.exists()
)


def test_attach_model_xg_preserves_sb_and_handles_zero_shots() -> None:
    """Synthetic test: zero-shot team gets xg_generated=0.0, xg_per_shot=NaN, and xg_sb_* untouched."""
    indicators = pd.DataFrame(
        [
            {
                "match_id": 1,
                "team": "A",
                "opponent": "B",
                "xg_sb_generated": 1.2,
                "xg_sb_per_shot": 0.4,
                "xg_sb_conceded": 0.0,
            },
            {
                "match_id": 1,
                "team": "B",
                "opponent": "A",
                "xg_sb_generated": 0.0,
                "xg_sb_per_shot": np.nan,
                "xg_sb_conceded": 1.2,
            },
        ]
    )
    shots = pd.DataFrame(
        [
            {"match_id": 1, "team": "A", "xg": 0.1},
            {"match_id": 1, "team": "A", "xg": 0.3},
        ]
    )
    out = attach_model_xg(indicators, shots)

    assert all(c in out.columns for c in SB_XG_COLUMNS + HOME_XG_COLUMNS)
    row_a = out[out["team"] == "A"].iloc[0]
    row_b = out[out["team"] == "B"].iloc[0]

    assert row_a["xg_generated"] == pytest.approx(0.4)
    assert row_a["xg_per_shot"] == pytest.approx(0.2)
    assert row_a["xg_conceded"] == pytest.approx(0.0)
    assert row_b["xg_generated"] == pytest.approx(0.0)
    assert pd.isna(row_b["xg_per_shot"])
    assert row_b["xg_conceded"] == pytest.approx(0.4)
    assert row_a["xg_sb_generated"] == pytest.approx(1.2)


@pytest.mark.skipif(not HAS_SCORED_DATA, reason="Données locales absentes")
def test_shots_scored_exact_coverage_and_bounds() -> None:
    """shots_scored.parquet covers every shot_id of shots.parquet with valid (0, 1) probs."""
    shots = pd.read_parquet(SHOTS_PATH, columns=["shot_id"])
    scored = pd.read_parquet(SHOTS_SCORED_PATH)

    assert len(scored) == len(shots)
    assert scored["shot_id"].nunique() == len(shots)
    assert set(scored["shot_id"]) == set(shots["shot_id"])
    assert scored["xg"].isna().sum() == 0
    assert np.isfinite(scored["xg"]).all()
    assert (scored["xg"] > 0.0).all() and (scored["xg"] < 1.0).all()


@pytest.mark.skipif(not HAS_SCORED_DATA, reason="Données locales absentes")
def test_shots_scored_train_matches_oof_exactly() -> None:
    """Anti-leakage: all train shots must come strictly from oof_logreg.parquet."""
    scored = pd.read_parquet(SHOTS_SCORED_PATH)
    oof = pd.read_parquet(OOF_LOGREG_PATH)

    tr = scored[scored["split"] == "train"]
    assert set(tr["xg_source"].unique()) == {"oof_logreg"}
    merged = tr.merge(oof, on="shot_id", suffixes=("_scored", "_oof"), validate="one_to_one")
    assert len(merged) == len(tr)
    assert np.allclose(merged["xg_scored"], merged["xg_oof"], atol=1e-12)


@pytest.mark.skipif(not HAS_SCORED_DATA, reason="Données locales absentes")
def test_shots_scored_test_matches_preds_test_exactly() -> None:
    """All test shots must use model_logreg and match preds_test.parquet exactly."""
    scored = pd.read_parquet(SHOTS_SCORED_PATH)
    preds_test = pd.read_parquet(PREDS_TEST_PATH, columns=["shot_id", "xg_logreg"])

    te = scored[scored["split"] == "test"]
    assert set(te["xg_source"].unique()) == {"model_logreg"}
    merged = te.merge(preds_test, on="shot_id", validate="one_to_one")
    assert len(merged) == len(te)
    assert np.allclose(merged["xg"], merged["xg_logreg"], atol=1e-12)


@pytest.mark.skipif(
    not (INDICATORS_4L_PATH.exists() and SHOTS_SCORED_PATH.exists()),
    reason="Données locales absentes",
)
def test_indicators_match_shots_scored_and_keep_sb_columns() -> None:
    """Team-match xG sums match shots_scored exactly and keep xg_sb_* columns intact."""
    ind = pd.read_parquet(INDICATORS_4L_PATH)
    scored = pd.read_parquet(SHOTS_SCORED_PATH)

    assert len(ind) == 3034
    for col in SB_XG_COLUMNS + HOME_XG_COLUMNS:
        assert col in ind.columns

    assert abs(ind["xg_generated"].sum() - scored["xg"].sum()) < 1e-6
    assert abs(ind["xg_conceded"].sum() - scored["xg"].sum()) < 1e-6
    assert int(ind["xg_per_shot"].isna().sum()) == int(ind["xg_sb_per_shot"].isna().sum())
