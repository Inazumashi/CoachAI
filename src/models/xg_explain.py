"""Explainability module for the final logistic regression xG model (CoachAI Step 2.6).

Strictly read-only with respect to the trained model and artifacts of Step 2.5.
All analysis runs strictly on `split == "train"` (28,008 shots). Never touches
`test`, `demo`, `shots_reference.parquet`, or `metrics_test.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from sklearn.pipeline import Pipeline

from src.ingestion.build_shots_table import compute_shot_geometry
from src.models.xg_features import ALL_FEATURES, SHOTS_PATH, assert_no_forbidden_columns, build_design
from src.models.xg_train import METADATA_PATH, MODEL_LOGREG_PATH

COLLINEARITY_GROUPS: Dict[str, str] = {
    # 1. Distance collinearity
    "num__distance_to_goal": "distance_collinearity",
    "geom__log1p_distance_to_goal": "distance_collinearity",
    "geom__distance_to_goal_sq": "distance_collinearity",
    # 2. has_key_pass vs "none" modalities of kp_*
    "bool__has_key_pass": "key_pass_none_collinearity",
    "cat__kp_body_part_none": "key_pass_none_collinearity",
    "cat__kp_type_none": "key_pass_none_collinearity",
    "cat__kp_height_none": "key_pass_none_collinearity",
    "cat__kp_technique_none": "key_pass_none_collinearity",
    # 3. Exact duplicate through-ball encoding
    "bool__kp_through_ball": "duplicate_through_ball",
    "cat__kp_technique_Through Ball": "duplicate_through_ball",
    # 4. Low-count direct corner shots grouped in shot_type_Other
    "cat__shot_type_Other": "low_count_shot_type_other",
}


def load_logreg_and_metadata(
    model_path: Path = MODEL_LOGREG_PATH,
    metadata_path: Path = METADATA_PATH,
) -> Tuple[Pipeline, Dict[str, object]]:
    """Load `model_logreg.joblib` and verify consistency with `metadata.json`."""
    pipe: Pipeline = joblib.load(model_path)
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    assert metadata.get("selected_model") == "logreg", (
        f"Modèle inattendu dans metadata.json : {metadata.get('selected_model')!r}"
    )
    assert list(metadata.get("features", [])) == ALL_FEATURES, (
        "La liste de variables dans metadata.json ne correspond pas à xg_features.ALL_FEATURES."
    )
    expected_c = float(metadata["hyperparameters"]["logreg"]["C"])
    actual_c = float(pipe.named_steps["clf"].C)
    assert abs(expected_c - actual_c) < 1e-12, (
        f"Incohérence sur C : metadata={expected_c}, modèle={actual_c}"
    )
    return pipe, metadata


def get_encoded_feature_names(pipe: Pipeline) -> List[str]:
    """Extract ordered encoded feature names from the fitted FeatureUnion pipeline."""
    fu = pipe.named_steps["features"]
    base_names = list(fu.transformer_list[0][1].get_feature_names_out())
    geom_add = fu.transformer_list[1][1].named_steps["add"]
    geom_names = [f"geom__{n}" for n in geom_add.get_feature_names_out()]
    return base_names + geom_names


def build_coefficients_table(pipe: Pipeline) -> pd.DataFrame:
    """Return standardized coefficients, odds ratios, and explicit collinearity flags."""
    names = get_encoded_feature_names(pipe)
    coefs = pipe.named_steps["clf"].coef_.ravel()
    df = pd.DataFrame(
        {
            "feature": names,
            "coef": coefs,
            "odds_ratio": np.exp(coefs),
            "collinearity_flag": [COLLINEARITY_GROUPS.get(n, "") for n in names],
        }
    )
    df["abs_coef"] = df["coef"].abs()
    return df.sort_values("abs_coef", ascending=False).drop(columns=["abs_coef"]).reset_index(drop=True)


def load_train_only_design(
    shots_path: Path = SHOTS_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load strictly `split == 'train'` raw metadata + whitelisted feature matrix."""
    raw = pd.read_parquet(shots_path)
    train_raw = raw[raw["split"] == "train"].reset_index(drop=True)
    assert set(train_raw["split"].unique()) == {"train"}, "Présence interdite de test/demo !"
    X_train, y_train, _ = build_design("train", shots_path=shots_path)
    assert_no_forbidden_columns(X_train.columns)
    assert len(train_raw) == len(X_train)
    return train_raw, X_train, y_train


def compute_shap_log_odds(
    pipe: Pipeline,
    X: pd.DataFrame,
    background_X: Optional[pd.DataFrame] = None,
    additivity_tol: float = 1e-6,
) -> Dict[str, object]:
    """Compute exact SHAP values in log-odds space via `shap.LinearExplainer`.

    Verifies:
    - `base_value + sum(shap_values, axis=1) == decision_function(X_enc)` within `additivity_tol`.
    - `sigmoid(decision_function(X_enc)) == predict_proba(X)[:, 1]` within `additivity_tol`.
    """
    X_enc = np.asarray(pipe.named_steps["features"].transform(X), dtype=np.float64)
    if background_X is None:
        X_bg = X_enc
    else:
        X_bg = np.asarray(pipe.named_steps["features"].transform(background_X), dtype=np.float64)

    clf = pipe.named_steps["clf"]
    feature_names = get_encoded_feature_names(pipe)

    masker = shap.maskers.Independent(X_bg, max_samples=X_bg.shape[0])
    explainer = shap.LinearExplainer(clf, masker=masker)
    shap_values = np.asarray(explainer.shap_values(X_enc), dtype=np.float64)
    base_value = float(np.asarray(explainer.expected_value).ravel()[0])

    decision = np.asarray(clf.decision_function(X_enc), dtype=np.float64)
    probs = np.asarray(pipe.predict_proba(X)[:, 1], dtype=np.float64)

    additivity_err = float(np.max(np.abs(base_value + shap_values.sum(axis=1) - decision)))
    sigmoid_err = float(np.max(np.abs(expit(decision) - probs)))

    assert additivity_err < additivity_tol, f"Échec additivité SHAP : err={additivity_err}"
    assert sigmoid_err < additivity_tol, f"Échec cohérence sigmoid/predict_proba : err={sigmoid_err}"

    return {
        "base_value": base_value,
        "shap_values": shap_values,
        "feature_names": feature_names,
        "X_enc": X_enc,
        "decision": decision,
        "probs": probs,
        "max_additivity_error": additivity_err,
        "max_sigmoid_error": sigmoid_err,
    }


def map_feature_to_concept(feature_name: str) -> str:
    """Map each encoded feature name to one unique football concept."""
    if feature_name in (
        "num__distance_to_goal",
        "geom__log1p_distance_to_goal",
        "geom__distance_to_goal_sq",
        "num__x",
    ):
        return "Distance au but"
    if feature_name == "num__shot_angle":
        return "Angle de tir"
    if feature_name in ("num__y", "geom__abs_y_from_center"):
        return "Position latérale (Y)"
    if feature_name.startswith("cat__shot_body_part_"):
        return "Partie du corps"
    if feature_name.startswith("cat__shot_technique_"):
        return "Technique de frappe"
    if feature_name.startswith("cat__shot_type_"):
        return "Type de tir"
    if feature_name.startswith("cat__play_pattern_"):
        return "Séquence de jeu"
    if feature_name == "bool__under_pressure":
        return "Pression défensive"
    if feature_name == "bool__shot_first_time":
        return "Première intention"
    if feature_name == "bool__shot_follows_dribble":
        return "Après dribble"
    if (
        feature_name == "bool__has_key_pass"
        or feature_name.startswith("bool__kp_")
        or feature_name.startswith("num__kp_")
        or feature_name.startswith("cat__kp_")
    ):
        return "Passe clé / profondeur"
    return f"Autre ({feature_name})"


def group_shap_by_concept(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
) -> Tuple[List[str], np.ndarray, pd.DataFrame]:
    """Sum SHAP values inside each football concept BEFORE taking `abs`.

    Preserves exact additivity: `grouped_shap.sum(axis=1) == shap_values.sum(axis=1)`.
    """
    concept_to_cols: Dict[str, List[int]] = {}
    for idx, fname in enumerate(feature_names):
        concept = map_feature_to_concept(fname)
        concept_to_cols.setdefault(concept, []).append(idx)

    concept_names = list(concept_to_cols.keys())
    grouped = np.zeros((shap_values.shape[0], len(concept_names)), dtype=np.float64)
    for j, cname in enumerate(concept_names):
        grouped[:, j] = shap_values[:, concept_to_cols[cname]].sum(axis=1)

    mean_abs = np.mean(np.abs(grouped), axis=0)
    mean_signed = np.mean(grouped, axis=0)
    summary_df = (
        pd.DataFrame(
            {
                "concept": concept_names,
                "mean_abs_shap": mean_abs,
                "mean_shap": mean_signed,
                "n_features": [len(concept_to_cols[c]) for c in concept_names],
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return concept_names, grouped, summary_df


def _make_base_profile(distances: np.ndarray) -> pd.DataFrame:
    """Create a realistic central-axis open-play shot profile for counterfactual curves."""
    d = np.asarray(distances, dtype=float)
    y_coord = np.full(len(d), 40.0)
    x_coord = 120.0 - d
    dist_calc, angle_calc = compute_shot_geometry(x_coord, y_coord)
    return pd.DataFrame(
        {
            "distance_to_goal": dist_calc,
            "shot_angle": angle_calc,
            "x": x_coord,
            "y": y_coord,
            "kp_length": np.full(len(d), np.nan),
            "kp_angle": np.full(len(d), np.nan),
            "shot_first_time": np.zeros(len(d), dtype=bool),
            "under_pressure": np.zeros(len(d), dtype=bool),
            "shot_follows_dribble": np.zeros(len(d), dtype=bool),
            "has_key_pass": np.zeros(len(d), dtype=bool),
            "kp_cross": np.zeros(len(d), dtype=bool),
            "kp_cut_back": np.zeros(len(d), dtype=bool),
            "kp_through_ball": np.zeros(len(d), dtype=bool),
            "kp_switch": np.zeros(len(d), dtype=bool),
            "shot_body_part": ["Right Foot"] * len(d),
            "shot_technique": ["Normal"] * len(d),
            "shot_type": ["Open Play"] * len(d),
            "play_pattern": ["Regular Play"] * len(d),
            "kp_height": ["none"] * len(d),
            "kp_technique": ["none"] * len(d),
            "kp_type": ["none"] * len(d),
            "kp_body_part": ["none"] * len(d),
        }
    )[ALL_FEATURES]


def build_counterfactual_curves(
    pipe: Pipeline,
    distances: np.ndarray = np.arange(5.0, 36.0, 1.0),
) -> pd.DataFrame:
    """Compute realistic counterfactual xG curves across distance for key football contrasts."""
    base = _make_base_profile(distances)
    scenarios: Dict[str, pd.DataFrame] = {}

    # 1. Foot vs Head
    scenarios["foot_free"] = base.copy()
    head = base.copy()
    head["shot_body_part"] = "Head"
    scenarios["head_free"] = head

    # 2. Free vs Under pressure
    press = base.copy()
    press["under_pressure"] = True
    scenarios["foot_under_pressure"] = press

    # 3. Through ball vs No key pass
    tb = base.copy()
    tb["has_key_pass"] = True
    tb["kp_through_ball"] = True
    tb["kp_technique"] = "Through Ball"
    tb["kp_height"] = "Ground Pass"
    tb["kp_type"] = "none"
    tb["kp_body_part"] = "Right Foot"
    tb["kp_length"] = 15.0
    tb["kp_angle"] = 0.0
    scenarios["foot_through_ball"] = tb

    out = pd.DataFrame({"distance_to_goal": base["distance_to_goal"], "shot_angle": base["shot_angle"]})
    for name, df_sc in scenarios.items():
        out[name] = pipe.predict_proba(df_sc)[:, 1]
    return out


def select_illustrative_train_shots(train_raw: pd.DataFrame, probs: np.ndarray) -> List[Tuple[str, int]]:
    """Select 4 distinct illustrative shot indices strictly from `train`."""
    df = train_raw.copy()
    df["_prob"] = probs
    used: set[int] = set()
    chosen: List[Tuple[str, int]] = []

    def _pick(label: str, mask: pd.Series, sort_col: str, ascending: bool) -> None:
        cand = df.loc[mask & (~df.index.isin(used))].sort_values(sort_col, ascending=ascending)
        if not cand.empty:
            idx = int(cand.index[0])
            used.add(idx)
            chosen.append((label, idx))

    _pick(
        "Occasion franche proche du but",
        (df["distance_to_goal"] <= 8.0) & (df["is_goal"] == 1) & (df["shot_body_part"] == "Right Foot"),
        "_prob",
        False,
    )
    _pick(
        "Tir de la tête",
        (df["shot_body_part"] == "Head") & (df["distance_to_goal"].between(6.0, 14.0)),
        "_prob",
        False,
    )
    _pick(
        "Frappe lointaine",
        (df["distance_to_goal"] >= 26.0) & (df["shot_body_part"] != "Head"),
        "distance_to_goal",
        False,
    )
    _pick(
        "Passe en profondeur / contre-attaque",
        (df["kp_through_ball"] | (df["play_pattern"] == "From Counter")) & (df["distance_to_goal"].between(10.0, 20.0)),
        "_prob",
        False,
    )
    return chosen


if __name__ == "__main__":
    pipe, meta = load_logreg_and_metadata()
    train_raw, X_train, _ = load_train_only_design()
    res = compute_shap_log_odds(pipe, X_train)
    _, g_shap, g_summary = group_shap_by_concept(res["shap_values"], res["feature_names"])

    print(f"=== EXPLICABILITÉ LOGREG (TRAIN : {len(X_train)} tirs, C={meta['hyperparameters']['logreg']['C']}) ===")
    print(f"Base value (log-odds)  : {res['base_value']:.6f}")
    print(f"Max erreur additivité  : {res['max_additivity_error']:.3e}")
    print(f"Max erreur sigmoid     : {res['max_sigmoid_error']:.3e}")
    cons_err = float(np.max(np.abs(g_shap.sum(axis=1) - res["shap_values"].sum(axis=1))))
    print(f"Max erreur conservation: {cons_err:.3e}")

    print("\n=== IMPORTANCE SHAP REGROUPÉE PAR CONCEPT FOOTBALL ===")
    print(g_summary.round({"mean_abs_shap": 4, "mean_shap": 4}).to_string(index=False))

    print("\n=== TOP 12 COEFFICIENTS (avec drapeaux de colinéarité) ===")
    coefs = build_coefficients_table(pipe)
    print(coefs.head(12).round({"coef": 4, "odds_ratio": 4}).to_string(index=False))
