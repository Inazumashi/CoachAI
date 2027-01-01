"""Unit tests for explainability of the final logistic regression xG model (Step 2.6)."""

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xg_explain import (  # noqa: E402
    build_coefficients_table,
    build_counterfactual_curves,
    compute_shap_log_odds,
    group_shap_by_concept,
    load_logreg_and_metadata,
    load_train_only_design,
)
from src.models.xg_features import SHOTS_PATH  # noqa: E402
from src.models.xg_train import METADATA_PATH, MODEL_LOGREG_PATH  # noqa: E402

HAS_REAL_ARTIFACTS = (
    SHOTS_PATH.exists() and MODEL_LOGREG_PATH.exists() and METADATA_PATH.exists()
)


@pytest.mark.skipif(not HAS_REAL_ARTIFACTS, reason="Artefacts locaux absents (model_logreg.joblib / shots.parquet)")
def test_shap_additivity_and_sigmoid_coherence() -> None:
    """SHAP values in log-odds satisfy exact additivity and sigmoid == predict_proba."""
    pipe, _ = load_logreg_and_metadata()
    _, X_train, _ = load_train_only_design()
    sample = X_train.iloc[:500]
    res = compute_shap_log_odds(pipe, sample, background_X=X_train)

    assert res["max_additivity_error"] < 1e-6
    assert res["max_sigmoid_error"] < 1e-6
    assert res["shap_values"].shape[0] == len(sample)


@pytest.mark.skipif(not HAS_REAL_ARTIFACTS, reason="Artefacts locaux absents (model_logreg.joblib / shots.parquet)")
def test_grouped_shap_exact_conservation() -> None:
    """Sum of concept-grouped SHAP values equals sum of individual SHAP values per shot."""
    pipe, _ = load_logreg_and_metadata()
    _, X_train, _ = load_train_only_design()
    res = compute_shap_log_odds(pipe, X_train.iloc[:200], background_X=X_train)
    _, g_shap, g_summary = group_shap_by_concept(res["shap_values"], res["feature_names"])

    max_err = float(np.max(np.abs(g_shap.sum(axis=1) - res["shap_values"].sum(axis=1))))
    assert max_err < 1e-12
    assert g_summary["n_features"].sum() == len(res["feature_names"])


@pytest.mark.skipif(not HAS_REAL_ARTIFACTS, reason="Artefacts locaux absents (model_logreg.joblib / shots.parquet)")
def test_train_only_filter_excludes_test_and_demo() -> None:
    """load_train_only_design returns strictly split == 'train' shots."""
    train_raw, X_train, _ = load_train_only_design()
    assert set(train_raw["split"].unique()) == {"train"}
    assert len(train_raw) == len(X_train) == 28008


@pytest.mark.skipif(not HAS_REAL_ARTIFACTS, reason="Artefacts locaux absents (model_logreg.joblib / shots.parquet)")
def test_counterfactual_football_sanity_checks() -> None:
    """Check intuitive football ordering on synthetic counterfactual shots."""
    pipe, _ = load_logreg_and_metadata()
    curves = build_counterfactual_curves(pipe, distances=np.array([6.0, 10.0, 25.0]))

    row_6 = curves.loc[curves["distance_to_goal"] == 6.0].iloc[0]
    row_10 = curves.loc[curves["distance_to_goal"] == 10.0].iloc[0]
    row_25 = curves.loc[curves["distance_to_goal"] == 25.0].iloc[0]

    # At 10 m: foot > head; free > under pressure
    assert row_10["foot_free"] > row_10["head_free"]
    assert row_10["foot_free"] > row_10["foot_under_pressure"]

    # Same profile except geometry: 6 m > 25 m
    assert row_6["foot_free"] > row_25["foot_free"]


@pytest.mark.skipif(not HAS_REAL_ARTIFACTS, reason="Artefacts locaux absents (model_logreg.joblib / shots.parquet)")
def test_coefficients_table_flags_collinearity_groups() -> None:
    """All 4 documented collinearity/low-count groups are explicitly flagged."""
    pipe, _ = load_logreg_and_metadata()
    coefs = build_coefficients_table(pipe)
    flags = set(coefs["collinearity_flag"].unique()) - {""}
    assert flags == {
        "distance_collinearity",
        "key_pass_none_collinearity",
        "duplicate_through_ball",
        "low_count_shot_type_other",
    }
