"""Regularized logistic regression xG model (CoachAI Step 2.3, Bible 8.1).

Reuses `make_preprocessor`, `build_design`, and `make_cv_folds` from `xg_features.py`.
Strictly uses `split == "train"` and pre-shot whitelisted features only.
Never uses `class_weight`, `test`, `demo`, or any column from `shots_reference.parquet`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.xg_baseline import OOF_BASELINE_PATH, calibration_table
from src.models.xg_features import (
    SHOTS_PATH,
    assert_no_forbidden_columns,
    build_design,
    make_cv_folds,
    make_preprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OOF_LOGREG_PATH = PROJECT_ROOT / "data" / "processed" / "xg" / "oof_logreg.parquet"

C_GRID: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
N_SPLITS = 5
SEED = 42
N_BOOTSTRAP = 1000
EPS = 1e-6


class GeomDerivedFeatures(BaseEstimator, TransformerMixin):
    """Compute deterministic domain-motivated geometric features.

    - `log1p(distance_to_goal)`
    - `distance_to_goal ** 2`
    - `abs(y - 40.0)` (left/right pitch symmetry)
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> "GeomDerivedFeatures":
        self.feature_names_ = ["log1p_distance_to_goal", "distance_to_goal_sq", "abs_y_from_center"]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        dist = np.asarray(X["distance_to_goal"], dtype=float)
        y_coord = np.asarray(X["y"], dtype=float)
        return np.column_stack(
            [
                np.log1p(np.maximum(dist, 0.0)),
                dist**2,
                np.abs(y_coord - 40.0),
            ]
        )

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(self.feature_names_, dtype=object)


def make_logreg_pipeline(
    C: float = 1.0,
    min_category_count: int = 50,
    seed: int = SEED,
) -> Pipeline:
    """Create an unfitted sklearn Pipeline reusing Step 2.1's `make_preprocessor`."""
    features = FeatureUnion(
        transformer_list=[
            ("base", make_preprocessor(scale_numeric=True, min_category_count=min_category_count)),
            (
                "geom",
                Pipeline(
                    [
                        ("add", GeomDerivedFeatures()),
                        ("scaler", StandardScaler()),
                    ]
                ),
            ),
        ]
    )
    clf = LogisticRegression(
        C=float(C),
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    )
    return Pipeline([("features", features), ("clf", clf)])


def _get_feature_names(pipeline: Pipeline) -> List[str]:
    """Extract readable feature names from the fitted FeatureUnion."""
    fu: FeatureUnion = pipeline.named_steps["features"]
    base_names = list(fu.transformer_list[0][1].get_feature_names_out())
    geom_names = [f"geom__{n}" for n in fu.transformer_list[1][1].named_steps["add"].get_feature_names_out()]
    return base_names + geom_names


def _select_best_c(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series,
    c_grid: Sequence[float] = C_GRID,
    n_splits: int = 4,
    seed: int = SEED,
) -> Tuple[float, pd.DataFrame]:
    """Select C strictly via grouped CV on the provided subset."""
    folds = make_cv_folds(groups, n_splits=n_splits, seed=seed)
    rows = []
    for c_val in c_grid:
        oof = np.empty(len(y), dtype=np.float64)
        for tr_idx, va_idx in folds:
            pipe = make_logreg_pipeline(C=c_val, seed=seed)
            pipe.fit(X.iloc[tr_idx], y[tr_idx])
            oof[va_idx] = np.clip(pipe.predict_proba(X.iloc[va_idx])[:, 1], EPS, 1.0 - EPS)
        rows.append(
            {
                "C": float(c_val),
                "log_loss": float(log_loss(y, oof, labels=[0, 1])),
                "brier": float(brier_score_loss(y, oof)),
            }
        )
    res_df = pd.DataFrame(rows)
    best_c = float(res_df.loc[int(res_df["log_loss"].idxmin()), "C"])
    return best_c, res_df


def cluster_bootstrap_diff_ci(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_ref: np.ndarray,
    match_ids: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute paired (model - ref) log-loss and Brier 95% CIs via match-level bootstrap."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_m = np.clip(np.asarray(pred_model, dtype=np.float64), EPS, 1.0 - EPS)
    p_r = np.clip(np.asarray(pred_ref, dtype=np.float64), EPS, 1.0 - EPS)

    # Precompute per-match sums of losses and shot counts for fast exact cluster bootstrap
    ll_diff_shot = -(y_arr * np.log(p_m) + (1.0 - y_arr) * np.log(1.0 - p_m)) + (
        y_arr * np.log(p_r) + (1.0 - y_arr) * np.log(1.0 - p_r)
    )
    br_diff_shot = (p_m - y_arr) ** 2 - (p_r - y_arr) ** 2

    df_m = pd.DataFrame(
        {
            "match_id": match_ids,
            "n": 1.0,
            "ll_diff": ll_diff_shot,
            "br_diff": br_diff_shot,
        }
    ).groupby("match_id", sort=False).sum()

    n_arr = df_m["n"].to_numpy()
    ll_arr = df_m["ll_diff"].to_numpy()
    br_arr = df_m["br_diff"].to_numpy()
    n_matches = len(df_m)

    rng = np.random.default_rng(seed)
    boot_ll = np.empty(n_bootstrap, dtype=np.float64)
    boot_br = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_matches, size=n_matches)
        denom = n_arr[idx].sum()
        boot_ll[b] = ll_arr[idx].sum() / denom
        boot_br[b] = br_arr[idx].sum() / denom

    obs_ll = float(ll_diff_shot.mean())
    obs_br = float(br_diff_shot.mean())
    return {
        "log_loss_diff": (obs_ll, float(np.quantile(boot_ll, 0.025)), float(np.quantile(boot_ll, 0.975))),
        "brier_diff": (obs_br, float(np.quantile(boot_br, 0.025)), float(np.quantile(boot_br, 0.975))),
    }


def run_logreg_cv(
    shots_path: Path = SHOTS_PATH,
    baseline_oof_path: Path = OOF_BASELINE_PATH,
    output_path: Path = OOF_LOGREG_PATH,
    c_grid: Sequence[float] = C_GRID,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> Dict[str, object]:
    """Run full Step 2.3 evaluation, compare to baseline, save OOF, and print report."""
    full_ids = pd.read_parquet(shots_path, columns=["shot_id", "split"])
    train_shot_ids = full_ids.loc[full_ids["split"] == "train", "shot_id"].reset_index(drop=True)

    X_train, y_train, groups_train = build_design("train", shots_path=shots_path)
    assert_no_forbidden_columns(X_train.columns)
    y_arr = y_train.to_numpy(dtype=int)

    outer_folds = make_cv_folds(groups_train, n_splits=n_splits, seed=seed)

    # 1. Outer CV grid table (informational)
    cv_rows = []
    for c_val in c_grid:
        oof_c = np.empty(len(y_arr), dtype=np.float64)
        for tr_idx, va_idx in outer_folds:
            pipe = make_logreg_pipeline(C=c_val, seed=seed)
            pipe.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
            oof_c[va_idx] = np.clip(pipe.predict_proba(X_train.iloc[va_idx])[:, 1], EPS, 1.0 - EPS)
        cv_rows.append(
            {
                "C": float(c_val),
                "log_loss": float(log_loss(y_arr, oof_c, labels=[0, 1])),
                "brier": float(brier_score_loss(y_arr, oof_c)),
            }
        )
    cv_grid_df = pd.DataFrame(cv_rows)
    best_c_global = float(cv_grid_df.loc[int(cv_grid_df["log_loss"].idxmin()), "C"])

    # 2. Nested leak-free OOF predictions (select C strictly inside each outer training split)
    oof_xg = np.empty(len(y_arr), dtype=np.float64)
    selected_c_per_fold: List[float] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(outer_folds):
        best_c_fold, _ = _select_best_c(
            X_train.iloc[tr_idx].reset_index(drop=True),
            y_arr[tr_idx],
            groups_train.iloc[tr_idx].reset_index(drop=True),
            c_grid=c_grid,
            n_splits=4,
            seed=seed + fold_idx + 1,
        )
        selected_c_per_fold.append(best_c_fold)

        pipe = make_logreg_pipeline(C=best_c_fold, seed=seed)
        pipe.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
        oof_xg[va_idx] = np.clip(pipe.predict_proba(X_train.iloc[va_idx])[:, 1], EPS, 1.0 - EPS)

    # Save OOF predictions (shot_id, xg)
    oof_df = pd.DataFrame({"shot_id": train_shot_ids, "xg": oof_xg})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(output_path, index=False)

    # 3. Paired comparison with baseline OOF
    base_df = pd.read_parquet(baseline_oof_path)
    merged = oof_df.merge(base_df, on="shot_id", suffixes=("_lr", "_base"), validate="one_to_one")
    assert len(merged) == len(oof_df), "Alignement shot_id imparfait avec oof_baseline.parquet"
    base_xg = merged["xg_base"].to_numpy(dtype=np.float64)

    ll_lr = float(log_loss(y_arr, oof_xg, labels=[0, 1]))
    br_lr = float(brier_score_loss(y_arr, oof_xg))
    ll_base = float(log_loss(y_arr, base_xg, labels=[0, 1]))
    br_base = float(brier_score_loss(y_arr, base_xg))

    fold_rows = []
    for i, (_, va_idx) in enumerate(outer_folds, start=1):
        ll_m = float(log_loss(y_arr[va_idx], oof_xg[va_idx], labels=[0, 1]))
        ll_b = float(log_loss(y_arr[va_idx], base_xg[va_idx], labels=[0, 1]))
        br_m = float(brier_score_loss(y_arr[va_idx], oof_xg[va_idx]))
        br_b = float(brier_score_loss(y_arr[va_idx], base_xg[va_idx]))
        fold_rows.append(
            {
                "pli": i,
                "n_val": len(va_idx),
                "ll_logreg": ll_m,
                "ll_baseline": ll_b,
                "diff_ll": ll_m - ll_b,
                "brier_logreg": br_m,
                "brier_baseline": br_b,
                "diff_brier": br_m - br_b,
            }
        )
    fold_df = pd.DataFrame(fold_rows)

    boot = cluster_bootstrap_diff_ci(
        y_arr,
        oof_xg,
        base_xg,
        groups_train.to_numpy(),
        n_bootstrap=N_BOOTSTRAP,
        seed=seed,
    )

    # 4. Fit final model on full train with best_c_global for coefficient / odds-ratio inspection
    final_pipe = make_logreg_pipeline(C=best_c_global, seed=seed)
    final_pipe.fit(X_train, y_arr)
    feat_names = _get_feature_names(final_pipe)
    coefs = final_pipe.named_steps["clf"].coef_.ravel()
    coef_df = pd.DataFrame(
        {
            "feature": feat_names,
            "coef": coefs,
            "odds_ratio": np.exp(coefs),
        }
    ).sort_values("coef", ascending=False).reset_index(drop=True)

    cal_df = calibration_table(y_arr, oof_xg, n_bins=5)

    # Print report
    print("=== 1. RÉSULTATS CV GROUPÉE (5 PLIS, SEED 42) PAR VALEUR DE C ===")
    print(cv_grid_df.round({"log_loss": 6, "brier": 6}).to_string(index=False))

    print("\n=== 2. SCORE OOF FINAL (SÉLECTION DE C IMBRIQUÉE SANS FUITE) ===")
    print(f"C retenu par pli externe : {selected_c_per_fold}")
    print(f"Baseline OOF : log-loss = {ll_base:.6f} | Brier = {br_base:.6f}")
    print(f"LogReg OOF   : log-loss = {ll_lr:.6f} | Brier = {br_lr:.6f}")
    print(f"Différence   : log-loss = {ll_lr - ll_base:+.6f} | Brier = {br_lr - br_base:+.6f}")

    print("\n=== 3. COMPARAISON APPARIÉE PAR PLI (logreg - baseline) ===")
    print(
        fold_df.round(
            {
                "ll_logreg": 6,
                "ll_baseline": 6,
                "diff_ll": 6,
                "brier_logreg": 6,
                "brier_baseline": 6,
                "diff_brier": 6,
            }
        ).to_string(index=False)
    )

    ll_d, ll_lo, ll_hi = boot["log_loss_diff"]
    br_d, br_lo, br_hi = boot["brier_diff"]
    print(f"\n=== 4. IC BOOTSTRAP 95 % PAR MATCH ({N_BOOTSTRAP} RÉÉCHANTILLONNAGES, SEED {seed}) ===")
    print(f"Différence log-loss (logreg - baseline) : {ll_d:+.6f}  IC 95 % = [{ll_lo:+.6f}, {ll_hi:+.6f}]")
    print(f"Différence Brier    (logreg - baseline) : {br_d:+.6f}  IC 95 % = [{br_lo:+.6f}, {br_hi:+.6f}]")

    print("\n=== 5. CALIBRATION OOF (5 TRANCHES EN QUANTILES) & SOMME DES xG ===")
    print(cal_df.round({"xg_moyen": 4, "taux_observe": 4, "ecart": 4}).to_string(index=False))
    print(f"Somme xG OOF : {oof_xg.sum():.2f} | Buts observés : {int(y_arr.sum())} | Écart : {oof_xg.sum() - y_arr.sum():+.2f}")

    print(f"\n=== 6. COEFFICIENTS ET ODDS RATIOS (modèle train, C={best_c_global}) ===")
    print(coef_df.round({"coef": 4, "odds_ratio": 4}).to_string(index=False))

    print(f"\nFichier OOF sauvegardé : {output_path} ({len(oof_df)} lignes)")

    return {
        "cv_grid": cv_grid_df,
        "selected_c_per_fold": selected_c_per_fold,
        "best_c_global": best_c_global,
        "log_loss": ll_lr,
        "brier": br_lr,
        "fold_comparison": fold_df,
        "bootstrap_ci": boot,
        "calibration": cal_df,
        "coefficients": coef_df,
        "oof_df": oof_df,
    }


if __name__ == "__main__":
    run_logreg_cv()
