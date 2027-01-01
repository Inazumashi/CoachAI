"""Final training of the selected xG model (`logreg`) and baselines on full train (Step 2.5).

Fits ONLY on `split == "train"` (28,008 shots). Never reads `test` or `demo`.
Saves artifacts and `metadata.json` under `data/processed/xg/` (git-ignored).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import brier_score_loss, log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xg_baseline import M_GRID, ZoneRateBaseline, assign_zones, select_best_m  # noqa: E402
from src.models.xg_features import ALL_FEATURES, SHOTS_PATH, build_design, make_cv_folds  # noqa: E402
from src.models.xg_logreg import C_GRID, EPS, make_logreg_pipeline  # noqa: E402

XG_DIR = PROJECT_ROOT / "data" / "processed" / "xg"
MODEL_LOGREG_PATH = XG_DIR / "model_logreg.joblib"
MODEL_BASELINE_PATH = XG_DIR / "model_baseline.joblib"
METADATA_PATH = XG_DIR / "metadata.json"

SELECTED_MODEL = "logreg"
SEED = 42
N_SPLITS = 5


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _select_c_on_train(
    X_train: pd.DataFrame,
    y_arr: np.ndarray,
    groups_train: pd.Series,
    c_grid: tuple[float, ...] = C_GRID,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> tuple[float, list[dict[str, float]]]:
    folds = make_cv_folds(groups_train, n_splits=n_splits, seed=seed)
    rows = []
    for c_val in c_grid:
        oof = np.empty(len(y_arr), dtype=np.float64)
        for tr_idx, va_idx in folds:
            pipe = make_logreg_pipeline(C=c_val, seed=seed)
            pipe.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
            oof[va_idx] = np.clip(pipe.predict_proba(X_train.iloc[va_idx])[:, 1], EPS, 1.0 - EPS)
        rows.append(
            {
                "C": float(c_val),
                "log_loss": float(log_loss(y_arr, oof, labels=[0, 1])),
                "brier": float(brier_score_loss(y_arr, oof)),
            }
        )
    best_row = min(rows, key=lambda r: r["log_loss"])
    return float(best_row["C"]), rows


def train_final_models(
    shots_path: Path = SHOTS_PATH,
    output_dir: Path = XG_DIR,
    seed: int = SEED,
) -> dict[str, object]:
    """Train selected `logreg`, zone baseline, and constant on all `split == 'train'` shots."""
    X_train, y_train, groups_train = build_design("train", shots_path=shots_path)
    y_arr = y_train.to_numpy(dtype=int)

    # 1. Constant baseline (train goal rate)
    constant_rate = float(y_arr.mean())

    # 2. Zone baseline (select m strictly via grouped CV on train, then refit on all train)
    zones_train = assign_zones(X_train["distance_to_goal"], X_train["shot_angle"])
    best_m, _ = select_best_m(
        zones_train, y_train, groups_train, m_grid=M_GRID, n_splits=N_SPLITS, seed=seed
    )
    baseline_model = ZoneRateBaseline(smoothing_m=best_m)
    baseline_model.fit(zones_train, y_arr)

    # 3. Selected model: logistic regression L2 (select C via 5-fold grouped CV on train, then refit)
    best_c, c_cv_rows = _select_c_on_train(
        X_train, y_arr, groups_train, c_grid=C_GRID, n_splits=N_SPLITS, seed=seed
    )
    logreg_pipe = make_logreg_pipeline(C=best_c, seed=seed)
    logreg_pipe.fit(X_train, y_arr)

    # Save artifacts
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(logreg_pipe, output_dir / "model_logreg.joblib")
    joblib.dump(baseline_model, output_dir / "model_baseline.joblib")

    metadata = {
        "selected_model": SELECTED_MODEL,
        "decision_note": "Modèle retenu en groupe avant évaluation sur test : régression logistique L2 (règle de la bible).",
        "hyperparameters": {
            "logreg": {
                "C": best_c,
                "solver": "lbfgs",
                "max_iter": 2000,
                "class_weight": None,
                "min_category_count": 50,
                "derived_features": ["log1p(distance_to_goal)", "distance_to_goal**2", "abs(y - 40.0)"],
            },
            "baseline": {"smoothing_m": int(best_m)},
            "constant": {"train_goal_rate": constant_rate},
        },
        "cv_selection_logreg": c_cv_rows,
        "features": list(ALL_FEATURES),
        "n_train_shots": int(len(X_train)),
        "n_train_goals": int(y_arr.sum()),
        "n_train_matches": int(groups_train.nunique()),
        "train_goal_rate": constant_rate,
        "seed": seed,
        "n_cv_splits": N_SPLITS,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_hash(),
    }

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"=== ENTRAÎNEMENT FINAL SUR TRAIN ({len(X_train)} tirs, {groups_train.nunique()} matchs) ===")
    print(f"Modèle retenu : {SELECTED_MODEL} (C={best_c})")
    print(f"Baseline zone : m={best_m}")
    print(f"Constante     : taux de buts train = {constant_rate:.6f} ({int(y_arr.sum())} / {len(y_arr)})")
    print(f"Artefacts sauvegardés dans : {output_dir}")
    print(f"Git commit : {metadata['git_commit']}")
    return metadata


if __name__ == "__main__":
    train_final_models()
