"""Simple smoothed zone-rate xG baseline (CoachAI Step 2.2, Bible 8.1).

Uses ONLY `distance_to_goal` and `shot_angle` from `shots.parquet` on `split == "train"`.
Never reads `test`, `demo`, or any column from `shots_reference.parquet`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.models.xg_features import SHOTS_PATH, build_design, make_cv_folds

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OOF_BASELINE_PATH = PROJECT_ROOT / "data" / "processed" / "xg" / "oof_baseline.parquet"

M_GRID: Tuple[int, ...] = (0, 5, 10, 20, 50, 100, 200)
EPS = 1e-6
N_SPLITS = 5
SEED = 42

# Fixed football/domain boundaries (StatsBomb units ≈ meters; radians for angle)
DISTANCE_BINS: Tuple[float, ...] = (0.0, 6.0, 10.0, 14.0, 18.0, 22.0, 26.0, 32.0, 120.0)
ANGLE_BINS: Tuple[float, ...] = (0.0, 0.22, 0.45, float(np.pi) + 0.01)


def assign_zones(
    distance_to_goal: np.ndarray | pd.Series,
    shot_angle: np.ndarray | pd.Series,
) -> pd.Series:
    """Assign each shot to a deterministic football/domain (distance × angle) zone.

    Base grid: 8 distance bands × 3 angle bands.
    Explicit deterministic merges (no labels used) remove geometrically impossible
    or low-count cells (< 100 shots on train):
    - `d <= 6`: merge all angles -> `d0_6__all`
    - `6 < d <= 10`: merge narrow & medium -> `d6_10__narrow_med`
    - `d > 18`: angle > 0.45 rad is geometrically impossible -> merge med & wide -> `med_wide`
    """
    d = np.asarray(distance_to_goal, dtype=float)
    a = np.asarray(shot_angle, dtype=float)

    zones = np.empty(len(d), dtype=object)
    for i in range(len(d)):
        di = d[i]
        ai = a[i]

        if di <= 6.0:
            zones[i] = "d0_6__all"
        elif di <= 10.0:
            zones[i] = "d6_10__narrow_med" if ai <= 0.45 else "d6_10__wide"
        elif di <= 14.0:
            if ai <= 0.22:
                zones[i] = "d10_14__narrow"
            elif ai <= 0.45:
                zones[i] = "d10_14__medium"
            else:
                zones[i] = "d10_14__wide"
        elif di <= 18.0:
            if ai <= 0.22:
                zones[i] = "d14_18__narrow"
            elif ai <= 0.45:
                zones[i] = "d14_18__medium"
            else:
                zones[i] = "d14_18__wide"
        elif di <= 22.0:
            zones[i] = "d18_22__narrow" if ai <= 0.22 else "d18_22__med_wide"
        elif di <= 26.0:
            zones[i] = "d22_26__narrow" if ai <= 0.22 else "d22_26__med_wide"
        elif di <= 32.0:
            zones[i] = "d26_32__narrow" if ai <= 0.22 else "d26_32__med_wide"
        else:
            zones[i] = "d32plus__narrow" if ai <= 0.22 else "d32plus__med_wide"

    return pd.Series(zones, name="zone")


class ZoneRateBaseline:
    """Empirical Bayes smoothed goal rate by geometric zone."""

    def __init__(self, smoothing_m: float = 20.0, eps: float = EPS) -> None:
        self.smoothing_m = float(smoothing_m)
        self.eps = float(eps)
        self.global_rate_: float = 0.0
        self.zone_rates_: Dict[str, float] = {}

    def fit(self, zones: Sequence[str] | pd.Series, y: Sequence[int] | np.ndarray | pd.Series) -> "ZoneRateBaseline":
        z_series = pd.Series(zones, name="zone").reset_index(drop=True)
        y_series = pd.Series(y, name="is_goal", dtype=float).reset_index(drop=True)

        self.global_rate_ = float(y_series.mean())
        stats = (
            pd.DataFrame({"zone": z_series, "is_goal": y_series})
            .groupby("zone")["is_goal"]
            .agg(["sum", "count"])
        )

        self.zone_rates_ = {}
        for z_name, row in stats.iterrows():
            goals = float(row["sum"])
            shots = float(row["count"])
            denom = shots + self.smoothing_m
            if denom <= 0.0:
                rate = self.global_rate_
            else:
                rate = (goals + self.smoothing_m * self.global_rate_) / denom
            self.zone_rates_[str(z_name)] = float(np.clip(rate, self.eps, 1.0 - self.eps))

        return self

    def predict_proba(self, zones: Sequence[str] | pd.Series) -> np.ndarray:
        fallback = float(np.clip(self.global_rate_, self.eps, 1.0 - self.eps))
        preds = [self.zone_rates_.get(str(z), fallback) for z in zones]
        return np.asarray(preds, dtype=np.float64)


def select_best_m(
    zones: pd.Series,
    y: pd.Series,
    groups: pd.Series,
    m_grid: Sequence[int] = M_GRID,
    n_splits: int = 4,
    seed: int = SEED,
) -> Tuple[int, pd.DataFrame]:
    """Select smoothing parameter `m` strictly by grouped CV on the provided subset."""
    folds = make_cv_folds(groups, n_splits=n_splits, seed=seed)
    rows = []
    y_arr = np.asarray(y, dtype=int)

    for m in m_grid:
        oof = np.empty(len(y_arr), dtype=np.float64)
        for tr_idx, va_idx in folds:
            model = ZoneRateBaseline(smoothing_m=m)
            model.fit(zones.iloc[tr_idx], y_arr[tr_idx])
            oof[va_idx] = model.predict_proba(zones.iloc[va_idx])
        rows.append(
            {
                "m": int(m),
                "log_loss": float(log_loss(y_arr, oof, labels=[0, 1])),
                "brier": float(brier_score_loss(y_arr, oof)),
            }
        )

    res_df = pd.DataFrame(rows)
    best_idx = int(res_df["log_loss"].idxmin())
    best_m = int(res_df.loc[best_idx, "m"])
    return best_m, res_df


def calibration_table(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 5) -> pd.DataFrame:
    """Compute a 5-bin quantile calibration table."""
    df = pd.DataFrame({"y": y_true, "p": y_pred})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    table = (
        df.groupby("bin", observed=True)
        .agg(
            n_tirs=("y", "count"),
            n_buts=("y", "sum"),
            xg_moyen=("p", "mean"),
            taux_observe=("y", "mean"),
        )
        .reset_index()
    )
    table["ecart"] = table["taux_observe"] - table["xg_moyen"]
    return table


def run_baseline_cv(
    shots_path: Path = SHOTS_PATH,
    output_path: Path = OOF_BASELINE_PATH,
    m_grid: Sequence[int] = M_GRID,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> Dict[str, object]:
    """Run full Step 2.2 evaluation, save OOF predictions, and print report."""
    # Load strictly split == "train"
    full_ids = pd.read_parquet(shots_path, columns=["shot_id", "split"])
    train_shot_ids = full_ids.loc[full_ids["split"] == "train", "shot_id"].reset_index(drop=True)

    X_train, y_train, groups_train = build_design("train", shots_path=shots_path)
    zones = assign_zones(X_train["distance_to_goal"], X_train["shot_angle"])
    y_arr = y_train.to_numpy(dtype=int)

    # Exact CV folds from Step 2.1
    outer_folds = make_cv_folds(groups_train, n_splits=n_splits, seed=seed)

    # 1. Zone counts & empirical goal rates on train
    zone_summary = (
        pd.DataFrame({"zone": zones, "is_goal": y_arr})
        .groupby("zone")["is_goal"]
        .agg(tirs="count", buts="sum", taux_buts="mean")
        .sort_index()
    )
    min_zone_shots = int(zone_summary["tirs"].min())

    # 2. Outer CV table per m (informational comparison)
    cv_rows = []
    for m in m_grid:
        oof_m = np.empty(len(y_arr), dtype=np.float64)
        for tr_idx, va_idx in outer_folds:
            model = ZoneRateBaseline(smoothing_m=m)
            model.fit(zones.iloc[tr_idx], y_arr[tr_idx])
            oof_m[va_idx] = model.predict_proba(zones.iloc[va_idx])
        cv_rows.append(
            {
                "m": int(m),
                "log_loss": float(log_loss(y_arr, oof_m, labels=[0, 1])),
                "brier": float(brier_score_loss(y_arr, oof_m)),
            }
        )
    cv_grid_df = pd.DataFrame(cv_rows)

    # 3. Nested leak-free OOF predictions (select m strictly inside each outer training split)
    oof_xg = np.empty(len(y_arr), dtype=np.float64)
    oof_const = np.empty(len(y_arr), dtype=np.float64)
    selected_m_per_fold: List[int] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(outer_folds):
        best_m_fold, _ = select_best_m(
            zones.iloc[tr_idx].reset_index(drop=True),
            y_train.iloc[tr_idx].reset_index(drop=True),
            groups_train.iloc[tr_idx].reset_index(drop=True),
            m_grid=m_grid,
            n_splits=4,
            seed=seed + fold_idx + 1,
        )
        selected_m_per_fold.append(best_m_fold)

        model = ZoneRateBaseline(smoothing_m=best_m_fold)
        model.fit(zones.iloc[tr_idx], y_arr[tr_idx])
        oof_xg[va_idx] = model.predict_proba(zones.iloc[va_idx])
        oof_const[va_idx] = float(np.clip(y_arr[tr_idx].mean(), EPS, 1.0 - EPS))

    ll_oof = float(log_loss(y_arr, oof_xg, labels=[0, 1]))
    br_oof = float(brier_score_loss(y_arr, oof_xg))
    ll_const = float(log_loss(y_arr, oof_const, labels=[0, 1]))
    br_const = float(brier_score_loss(y_arr, oof_const))

    cal_df = calibration_table(y_arr, oof_xg, n_bins=5)

    # Save OOF predictions (shot_id, xg)
    oof_df = pd.DataFrame({"shot_id": train_shot_ids, "xg": oof_xg})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(output_path, index=False)

    # Print report
    print("=== 1. EFFECTIFS ET TAUX DE BUTS PAR ZONE SUR TRAIN ===")
    print(f"Nombre de zones : {len(zone_summary)} | Effectif min : {min_zone_shots} tirs (>= 100)")
    print(zone_summary.round({"taux_buts": 4}).to_string())

    print("\n=== 2. RÉSULTATS CV GROUPÉE (5 PLIS, SEED 42) PAR VALEUR DE m ===")
    print(cv_grid_df.round({"log_loss": 6, "brier": 6}).to_string(index=False))

    print("\n=== 3. SCORE OOF FINAL (SÉLECTION DE m IMBRIQUÉE SANS FUITE) ===")
    print(f"m retenu par pli externe : {selected_m_per_fold}")
    print(f"Constante OOF : log-loss = {ll_const:.6f} | Brier = {br_const:.6f}")
    print(f"Baseline OOF  : log-loss = {ll_oof:.6f} | Brier = {br_oof:.6f}")
    print(f"Gain vs const : log-loss = {ll_oof - ll_const:+.6f} | Brier = {br_oof - br_const:+.6f}")

    print("\n=== 4. TABLE DE CALIBRATION OOF (5 TRANCHES EN QUANTILES) ===")
    print(cal_df.round({"xg_moyen": 4, "taux_observe": 4, "ecart": 4}).to_string(index=False))

    print(f"\nFichier OOF sauvegardé : {output_path} ({len(oof_df)} lignes)")

    return {
        "zone_summary": zone_summary,
        "cv_grid": cv_grid_df,
        "selected_m_per_fold": selected_m_per_fold,
        "log_loss": ll_oof,
        "brier": br_oof,
        "log_loss_const": ll_const,
        "brier_const": br_const,
        "calibration": cal_df,
        "oof_df": oof_df,
    }


if __name__ == "__main__":
    run_baseline_cv()
