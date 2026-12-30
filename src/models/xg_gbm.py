"""LightGBM xG model with grouped early stopping and monotonic constraint test (Step 2.4).

Strictly uses `split == "train"`, Step 2.1's `make_preprocessor(scale_numeric=False)`
fitted INSIDE each fold, and the exact CV folds from `make_cv_folds(seed=42)`.
Never uses `class_weight`, `test`, `demo`, or any column from `shots_reference.parquet`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupShuffleSplit

from src.models.xg_baseline import OOF_BASELINE_PATH, calibration_table
from src.models.xg_features import (
    SHOTS_PATH,
    assert_no_forbidden_columns,
    build_design,
    make_cv_folds,
    make_preprocessor,
)
from src.models.xg_logreg import OOF_LOGREG_PATH, cluster_bootstrap_diff_ci

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OOF_GBM_PATH = PROJECT_ROOT / "data" / "processed" / "xg" / "oof_gbm.parquet"

N_CONFIGS = 40
N_SPLITS = 5
SEED = 42
N_BOOTSTRAP = 1000
ES_TEST_SIZE = 0.15
EARLY_STOPPING_ROUNDS = 50
MAX_ESTIMATORS = 2000
EPS = 1e-6


def sample_random_configs(n_configs: int = N_CONFIGS, seed: int = SEED) -> List[Dict[str, float | int]]:
    """Sample deterministic LightGBM hyperparameter configurations."""
    rng = np.random.default_rng(seed)
    configs: List[Dict[str, float | int]] = []
    for _ in range(n_configs):
        configs.append(
            {
                "num_leaves": int(rng.integers(4, 32)),          # 4 to 31 inclusive
                "learning_rate": float(rng.uniform(0.02, 0.10)),
                "min_child_samples": int(rng.integers(50, 301)),  # 50 to 300 inclusive
                "subsample": float(rng.uniform(0.6, 1.0)),
                "subsample_freq": 1,
                "colsample_bytree": float(rng.uniform(0.6, 1.0)),
                "reg_lambda": float(rng.uniform(0.0, 10.0)),
            }
        )
    return configs


def make_inner_early_stopping_split(
    tr_idx: np.ndarray,
    groups: pd.Series | np.ndarray,
    test_size: float = ES_TEST_SIZE,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split a training fold into (fit_idx, es_idx) grouped by `match_id`."""
    g_arr = np.asarray(groups)[tr_idx]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    fit_rel, es_rel = next(gss.split(np.zeros(len(tr_idx)), groups=g_arr))
    return tr_idx[fit_rel], tr_idx[es_rel]


def build_monotone_constraints(feature_names: Sequence[str]) -> List[int]:
    """Build monotonic constraint vector: -1 on distance_to_goal, +1 on shot_angle, 0 else."""
    constraints: List[int] = []
    for name in feature_names:
        if name.endswith("__distance_to_goal") or name == "distance_to_goal":
            constraints.append(-1)
        elif name.endswith("__shot_angle") or name == "shot_angle":
            constraints.append(1)
        else:
            constraints.append(0)
    return constraints


def fit_predict_fold(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    X_va: np.ndarray,
    params: Dict[str, float | int],
    monotone_constraints: Optional[Sequence[int]] = None,
    seed: int = SEED,
    max_estimators: int = MAX_ESTIMATORS,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> Tuple[np.ndarray, int]:
    """Fit one LightGBM classifier with grouped early stopping and predict on `X_va`."""
    model_kwargs = {
        "objective": "binary",
        "n_estimators": max_estimators,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
        **params,
    }
    if monotone_constraints is not None:
        model_kwargs["monotone_constraints"] = list(monotone_constraints)

    clf = lgb.LGBMClassifier(**model_kwargs)
    clf.fit(
        X_fit,
        y_fit,
        eval_set=[(X_es, y_es)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
    )
    preds = np.clip(clf.predict_proba(X_va)[:, 1], EPS, 1.0 - EPS)
    best_iter = int(clf.best_iteration_) if clf.best_iteration_ is not None else max_estimators
    return preds, best_iter


def _prepare_fold_data(
    X_train: pd.DataFrame,
    y_arr: np.ndarray,
    groups_train: pd.Series,
    outer_folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    seed: int = SEED,
) -> List[Dict[str, object]]:
    """Precompute leakage-free preprocessed arrays for each outer fold."""
    prepared = []
    for k, (tr_idx, va_idx) in enumerate(outer_folds):
        fit_idx, es_idx = make_inner_early_stopping_split(
            tr_idx, groups_train, test_size=ES_TEST_SIZE, seed=seed + k + 1
        )
        # Verify strict disjointness of match_ids across fit, early-stopping, and val
        m_fit = set(groups_train.iloc[fit_idx].tolist())
        m_es = set(groups_train.iloc[es_idx].tolist())
        m_va = set(groups_train.iloc[va_idx].tolist())
        assert m_fit.isdisjoint(m_es), f"Fuite fit/es dans le pli {k+1}"
        assert m_fit.isdisjoint(m_va), f"Fuite fit/val dans le pli {k+1}"
        assert m_es.isdisjoint(m_va), f"Fuite es/val dans le pli {k+1}"

        # Fit preprocessor strictly on the inner training subset (no es/val leakage)
        prep = make_preprocessor(scale_numeric=False, min_category_count=50)
        X_fit = prep.fit_transform(X_train.iloc[fit_idx])
        X_es = prep.transform(X_train.iloc[es_idx])
        X_va = prep.transform(X_train.iloc[va_idx])
        feat_names = list(prep.get_feature_names_out())

        prepared.append(
            {
                "fold": k + 1,
                "va_idx": va_idx,
                "X_fit": X_fit,
                "y_fit": y_arr[fit_idx],
                "X_es": X_es,
                "y_es": y_arr[es_idx],
                "X_va": X_va,
                "y_va": y_arr[va_idx],
                "feature_names": feat_names,
            }
        )
    return prepared


def run_gbm_cv(
    shots_path: Path = SHOTS_PATH,
    logreg_oof_path: Path = OOF_LOGREG_PATH,
    baseline_oof_path: Path = OOF_BASELINE_PATH,
    output_path: Path = OOF_GBM_PATH,
    n_configs: int = N_CONFIGS,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> Dict[str, object]:
    """Run full Step 2.4 random search, monotonic constraint test, comparison, and save OOF."""
    full_ids = pd.read_parquet(shots_path, columns=["shot_id", "split"])
    train_shot_ids = full_ids.loc[full_ids["split"] == "train", "shot_id"].reset_index(drop=True)

    X_train, y_train, groups_train = build_design("train", shots_path=shots_path)
    assert_no_forbidden_columns(X_train.columns)
    y_arr = y_train.to_numpy(dtype=int)

    outer_folds = make_cv_folds(groups_train, n_splits=n_splits, seed=seed)
    prepared_folds = _prepare_fold_data(X_train, y_arr, groups_train, outer_folds, seed=seed)

    # 1. Randomized search over 40 configurations (unconstrained)
    configs = sample_random_configs(n_configs=n_configs, seed=seed)
    search_rows = []
    best_ll = float("inf")
    best_cfg: Dict[str, float | int] = {}
    best_oof = np.empty(len(y_arr), dtype=np.float64)
    best_iters: List[int] = []

    for i, cfg in enumerate(configs):
        oof_cfg = np.empty(len(y_arr), dtype=np.float64)
        iters_cfg = []
        for fd in prepared_folds:
            preds, n_iter = fit_predict_fold(
                fd["X_fit"],
                fd["y_fit"],
                fd["X_es"],
                fd["y_es"],
                fd["X_va"],
                params=cfg,
                monotone_constraints=None,
                seed=seed + int(fd["fold"]),
            )
            oof_cfg[fd["va_idx"]] = preds
            iters_cfg.append(n_iter)

        ll = float(log_loss(y_arr, oof_cfg, labels=[0, 1]))
        br = float(brier_score_loss(y_arr, oof_cfg))
        search_rows.append(
            {
                "config_id": i,
                **cfg,
                "mean_trees": float(np.mean(iters_cfg)),
                "log_loss": ll,
                "brier": br,
            }
        )
        if ll < best_ll:
            best_ll = ll
            best_cfg = dict(cfg)
            best_oof = oof_cfg.copy()
            best_iters = list(iters_cfg)

    search_df = pd.DataFrame(search_rows).sort_values("log_loss").reset_index(drop=True)

    # 2. Test monotonic constraints (-1 on distance_to_goal, +1 on shot_angle) on best config
    oof_mono = np.empty(len(y_arr), dtype=np.float64)
    mono_iters: List[int] = []
    for fd in prepared_folds:
        mc = build_monotone_constraints(fd["feature_names"])
        preds, n_iter = fit_predict_fold(
            fd["X_fit"],
            fd["y_fit"],
            fd["X_es"],
            fd["y_es"],
            fd["X_va"],
            params=best_cfg,
            monotone_constraints=mc,
            seed=seed + int(fd["fold"]),
        )
        oof_mono[fd["va_idx"]] = preds
        mono_iters.append(n_iter)

    ll_unconst = float(log_loss(y_arr, best_oof, labels=[0, 1]))
    br_unconst = float(brier_score_loss(y_arr, best_oof))
    ll_mono = float(log_loss(y_arr, oof_mono, labels=[0, 1]))
    br_mono = float(brier_score_loss(y_arr, oof_mono))

    use_mono = ll_mono < ll_unconst
    final_oof = oof_mono if use_mono else best_oof
    final_label = "LightGBM (contraintes monotones)" if use_mono else "LightGBM (sans contrainte)"
    ll_gbm = ll_mono if use_mono else ll_unconst
    br_gbm = br_mono if use_mono else br_unconst

    # Save OOF predictions (shot_id, xg)
    oof_df = pd.DataFrame({"shot_id": train_shot_ids, "xg": final_oof})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(output_path, index=False)

    # 3. Compare to LogReg (2.3) and Baseline (2.2)
    lr_df = pd.read_parquet(logreg_oof_path)
    base_df = pd.read_parquet(baseline_oof_path)
    merged = (
        oof_df.merge(lr_df, on="shot_id", suffixes=("_gbm", "_lr"), validate="one_to_one")
        .merge(base_df.rename(columns={"xg": "xg_base"}), on="shot_id", validate="one_to_one")
    )
    assert len(merged) == len(oof_df)
    lr_xg = merged["xg_lr"].to_numpy(dtype=np.float64)
    base_xg = merged["xg_base"].to_numpy(dtype=np.float64)

    ll_lr = float(log_loss(y_arr, lr_xg, labels=[0, 1]))
    br_lr = float(brier_score_loss(y_arr, lr_xg))
    ll_base = float(log_loss(y_arr, base_xg, labels=[0, 1]))
    br_base = float(brier_score_loss(y_arr, base_xg))

    fold_rows = []
    for i, (_, va_idx) in enumerate(outer_folds, start=1):
        ll_g = float(log_loss(y_arr[va_idx], final_oof[va_idx], labels=[0, 1]))
        ll_l = float(log_loss(y_arr[va_idx], lr_xg[va_idx], labels=[0, 1]))
        ll_b = float(log_loss(y_arr[va_idx], base_xg[va_idx], labels=[0, 1]))
        br_g = float(brier_score_loss(y_arr[va_idx], final_oof[va_idx]))
        br_l = float(brier_score_loss(y_arr[va_idx], lr_xg[va_idx]))
        br_b = float(brier_score_loss(y_arr[va_idx], base_xg[va_idx]))
        fold_rows.append(
            {
                "pli": i,
                "ll_gbm": ll_g,
                "ll_logreg": ll_l,
                "diff_ll_lr": ll_g - ll_l,
                "diff_ll_base": ll_g - ll_b,
                "brier_gbm": br_g,
                "brier_logreg": br_l,
                "diff_br_lr": br_g - br_l,
                "diff_br_base": br_g - br_b,
            }
        )
    fold_df = pd.DataFrame(fold_rows)

    boot_vs_lr = cluster_bootstrap_diff_ci(
        y_arr, final_oof, lr_xg, groups_train.to_numpy(), n_bootstrap=N_BOOTSTRAP, seed=seed
    )
    boot_vs_base = cluster_bootstrap_diff_ci(
        y_arr, final_oof, base_xg, groups_train.to_numpy(), n_bootstrap=N_BOOTSTRAP, seed=seed
    )

    cal_df = calibration_table(y_arr, final_oof, n_bins=5)

    # Print report
    print(f"=== 1. TOP 5 CONFIGURATIONS (SUR {n_configs}, RECHERCHE ALÉATOIRE SEED {seed}) ===")
    print(search_df.head(5).round(6).to_string(index=False))
    print(f"\nMeilleure configuration : {best_cfg}")
    print(f"Arbres retenus (early stopping groupé) : {best_iters}")

    print("\n=== 2. TEST DES CONTRAINTES DE MONOTONIE (-1 distance, +1 angle) ===")
    print(f"Sans contrainte        : log-loss = {ll_unconst:.6f} | Brier = {br_unconst:.6f} | arbres = {best_iters}")
    print(f"Contraintes monotones  : log-loss = {ll_mono:.6f} | Brier = {br_mono:.6f} | arbres = {mono_iters}")
    print(f"Variante retenue       : {final_label} (diff log-loss mono - sans = {ll_mono - ll_unconst:+.6f})")

    print("\n=== 3. COMPARAISON GLOBALE OOF (28 008 TIRS TRAIN) ===")
    print(f"Baseline (2.2) : log-loss = {ll_base:.6f} | Brier = {br_base:.6f}")
    print(f"LogReg   (2.3) : log-loss = {ll_lr:.6f} | Brier = {br_lr:.6f}")
    print(f"LightGBM (2.4) : log-loss = {ll_gbm:.6f} | Brier = {br_gbm:.6f}")

    print("\n=== 4. COMPARAISON APPARIÉE PAR PLI ===")
    print(fold_df.round(6).to_string(index=False))

    print(f"\n=== 5. IC BOOTSTRAP 95 % PAR MATCH ({N_BOOTSTRAP} RÉÉCHANTILLONNAGES, SEED {seed}) ===")
    for label, res in [("gbm - logreg", boot_vs_lr), ("gbm - baseline", boot_vs_base)]:
        d_ll, lo_ll, hi_ll = res["log_loss_diff"]
        d_br, lo_br, hi_br = res["brier_diff"]
        print(f"  {label:14s} log-loss : {d_ll:+.6f}  IC 95 % = [{lo_ll:+.6f}, {hi_ll:+.6f}]")
        print(f"  {label:14s} Brier    : {d_br:+.6f}  IC 95 % = [{lo_br:+.6f}, {hi_br:+.6f}]")

    print("\n=== 6. CALIBRATION OOF (5 TRANCHES EN QUANTILES) & SOMME DES xG ===")
    print(cal_df.round({"xg_moyen": 4, "taux_observe": 4, "ecart": 4}).to_string(index=False))
    print(f"Somme xG OOF : {final_oof.sum():.2f} | Buts observés : {int(y_arr.sum())} | Écart : {final_oof.sum() - y_arr.sum():+.2f}")

    print(f"\nFichier OOF sauvegardé : {output_path} ({len(oof_df)} lignes)")

    return {
        "search_results": search_df,
        "best_config": best_cfg,
        "use_monotone": use_mono,
        "log_loss_unconstrained": ll_unconst,
        "brier_unconstrained": br_unconst,
        "log_loss_monotone": ll_mono,
        "brier_monotone": br_mono,
        "log_loss": ll_gbm,
        "brier": br_gbm,
        "fold_comparison": fold_df,
        "bootstrap_vs_logreg": boot_vs_lr,
        "bootstrap_vs_baseline": boot_vs_base,
        "calibration": cal_df,
        "oof_df": oof_df,
    }


if __name__ == "__main__":
    run_gbm_cv()
