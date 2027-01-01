"""One-shot final evaluation of the selected xG model on `split == 'test'` (Step 2.5).

STRICT GUARDRAIL: refuses to overwrite `data/processed/xg/metrics_test.json` unless
`--force` is explicitly passed. Reads `ref_statsbomb_xg` from `shots_reference.parquet`
strictly as an EXTERNAL reference aligned on `shot_id`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xg_baseline import assign_zones, calibration_table  # noqa: E402
from src.models.xg_features import ALL_FEATURES, SHOTS_PATH, assert_no_forbidden_columns  # noqa: E402
from src.models.xg_logreg import EPS, cluster_bootstrap_diff_ci  # noqa: E402
from src.models.xg_train import METADATA_PATH, MODEL_BASELINE_PATH, MODEL_LOGREG_PATH, XG_DIR  # noqa: E402

SHOTS_REF_PATH = PROJECT_ROOT / "data" / "processed" / "shots_reference.parquet"
METRICS_TEST_PATH = XG_DIR / "metrics_test.json"
PREDS_TEST_PATH = XG_DIR / "preds_test.parquet"
CALIBRATION_PLOT_PATH = XG_DIR / "calibration_test.png"

LEAGUE_NAMES = {
    2: "Premier League",
    7: "Ligue 1",
    11: "La Liga",
    12: "Serie A",
}

N_BOOTSTRAP = 2000
SEED = 42


def align_reference_xg(test_df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly align `ref_statsbomb_xg` onto `test_df` via `shot_id` (one-to-one)."""
    merged = test_df.merge(
        ref_df[["shot_id", "ref_statsbomb_xg"]],
        on="shot_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(test_df):
        raise ValueError(
            f"Alignement shot_id incomplet : {len(merged)} / {len(test_df)} tirs appariés."
        )
    if merged["ref_statsbomb_xg"].isna().any():
        raise ValueError("Valeurs NaN détectées dans ref_statsbomb_xg sur le split test.")
    return merged


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    p = np.clip(np.asarray(y_pred, dtype=np.float64), EPS, 1.0 - EPS)
    return {
        "log_loss": float(log_loss(y_true, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, p)),
        "auc": float(roc_auc_score(y_true, p)),
    }


def _team_match_comparison(df: pd.DataFrame) -> Dict[str, float]:
    """Aggregate shot xG by (match_id, team) and compare logreg vs ref_statsbomb_xg."""
    grp = df.groupby(["match_id", "team"], as_index=False)[["xg_logreg", "ref_statsbomb_xg", "is_goal"]].sum()
    a = grp["xg_logreg"].to_numpy(dtype=np.float64)
    b = grp["ref_statsbomb_xg"].to_numpy(dtype=np.float64)
    return {
        "n_team_matches": int(len(grp)),
        "pearson_r": float(pearsonr(a, b).statistic),
        "spearman_r": float(spearmanr(a, b).statistic),
        "mae": float(np.mean(np.abs(a - b))),
        "bias_mean": float(np.mean(a - b)),
    }


def _plot_calibration(
    cal_model: pd.DataFrame,
    cal_sb: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 0.45], [0, 0.45], linestyle="--", color="gray", label="Calibration parfaite")
    ax.plot(
        cal_model["xg_moyen"],
        cal_model["taux_observe"],
        marker="o",
        linewidth=2,
        label="LogReg L2 (modèle retenu)",
    )
    ax.plot(
        cal_sb["xg_moyen"],
        cal_sb["taux_observe"],
        marker="s",
        linewidth=1.5,
        linestyle=":",
        label="StatsBomb (référence externe)",
    )
    ax.set_xlabel("xG moyen prédit (5 tranches en quantiles)")
    ax.set_ylabel("Taux de buts observé (split test)")
    ax.set_title("Courbe de calibration sur le split test (9 451 tirs)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_on_test(
    shots_path: Path = SHOTS_PATH,
    shots_ref_path: Path = SHOTS_REF_PATH,
    metadata_path: Path = METADATA_PATH,
    model_logreg_path: Path = MODEL_LOGREG_PATH,
    model_baseline_path: Path = MODEL_BASELINE_PATH,
    metrics_path: Path = METRICS_TEST_PATH,
    preds_path: Path = PREDS_TEST_PATH,
    plot_path: Path = CALIBRATION_PLOT_PATH,
    force: bool = False,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> Dict[str, object]:
    """Evaluate trained models once on `split == 'test'`, guarded by `metrics_path` existence."""
    if metrics_path.exists() and not force:
        raise FileExistsError(
            f"REFUS D'ÉCRASER {metrics_path} : le split 'test' ne doit être évalué qu'UNE SEULE FOIS. "
            "Relancez avec --force uniquement en cas d'autorisation explicite."
        )

    print(
        "AVERTISSEMENT : évaluation UNIQUE sur le split 'test' (9 451 tirs). "
        "Aucun ajustement ni changement de modèle n'est autorisé après lecture de ces résultats."
    )

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    logreg_pipe = joblib.load(model_logreg_path)
    baseline_model = joblib.load(model_baseline_path)
    const_rate = float(metadata["train_goal_rate"])

    # Load strictly split == "test"
    all_shots = pd.read_parquet(shots_path)
    test_df = all_shots[all_shots["split"] == "test"].reset_index(drop=True)
    assert set(test_df["split"].unique()) == {"test"}, "Présence interdite de train/demo!"

    ref_df = pd.read_parquet(shots_ref_path)
    test_df = align_reference_xg(test_df, ref_df)

    X_test = test_df[ALL_FEATURES].copy()
    assert_no_forbidden_columns(X_test.columns)
    y_test = test_df["is_goal"].to_numpy(dtype=int)
    match_ids = test_df["match_id"].to_numpy()

    # Predictions
    pred_const = np.full(len(test_df), np.clip(const_rate, EPS, 1.0 - EPS), dtype=np.float64)
    zones_test = assign_zones(X_test["distance_to_goal"], X_test["shot_angle"])
    pred_base = np.clip(baseline_model.predict_proba(zones_test), EPS, 1.0 - EPS)
    pred_lr = np.clip(logreg_pipe.predict_proba(X_test)[:, 1], EPS, 1.0 - EPS)
    pred_sb = np.clip(test_df["ref_statsbomb_xg"].to_numpy(dtype=np.float64), EPS, 1.0 - EPS)

    # Metrics
    metrics_models = {
        "constant": _compute_metrics(y_test, pred_const),
        "baseline": _compute_metrics(y_test, pred_base),
        "logreg": _compute_metrics(y_test, pred_lr),
        "statsbomb_ref": _compute_metrics(y_test, pred_sb),
    }

    # Bootstrap CIs (2,000 resamples by match_id)
    boot_comparisons = {
        "logreg_minus_constant": cluster_bootstrap_diff_ci(
            y_test, pred_lr, pred_const, match_ids, n_bootstrap=n_bootstrap, seed=seed
        ),
        "logreg_minus_baseline": cluster_bootstrap_diff_ci(
            y_test, pred_lr, pred_base, match_ids, n_bootstrap=n_bootstrap, seed=seed
        ),
        "logreg_minus_statsbomb_ref": cluster_bootstrap_diff_ci(
            y_test, pred_lr, pred_sb, match_ids, n_bootstrap=n_bootstrap, seed=seed
        ),
    }

    # Calibration tables (5 quantile bins)
    cal_lr = calibration_table(y_test, pred_lr, n_bins=5)
    cal_sb = calibration_table(y_test, pred_sb, n_bins=5)
    _plot_calibration(cal_lr, cal_sb, plot_path)

    # Save predictions table
    preds_df = pd.DataFrame(
        {
            "shot_id": test_df["shot_id"].astype(str),
            "match_id": test_df["match_id"].astype(int),
            "competition_id": test_df["competition_id"].astype(int),
            "team": test_df["team"].astype(str),
            "split": test_df["split"].astype(str),
            "is_goal": y_test,
            "xg_constant": pred_const,
            "xg_baseline": pred_base,
            "xg_logreg": pred_lr,
            "ref_statsbomb_xg": pred_sb,
        }
    )
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_parquet(preds_path, index=False)

    # Sums total and per league
    by_league = []
    for comp_id, grp in preds_df.groupby("competition_id", sort=True):
        by_league.append(
            {
                "competition_id": int(comp_id),
                "league": LEAGUE_NAMES.get(int(comp_id), str(comp_id)),
                "n_shots": int(len(grp)),
                "goals": int(grp["is_goal"].sum()),
                "goal_rate": float(grp["is_goal"].mean()),
                "xg_logreg_sum": float(grp["xg_logreg"].sum()),
                "xg_statsbomb_sum": float(grp["ref_statsbomb_xg"].sum()),
                "diff_logreg_minus_goals": float(grp["xg_logreg"].sum() - grp["is_goal"].sum()),
            }
        )

    team_match = _team_match_comparison(preds_df)

    # Serialize cleanly
    def _cal_to_records(df_cal: pd.DataFrame) -> list[dict[str, object]]:
        recs = []
        for _, r in df_cal.iterrows():
            recs.append(
                {
                    "bin": str(r["bin"]),
                    "n_tirs": int(r["n_tirs"]),
                    "n_buts": int(r["n_buts"]),
                    "xg_moyen": float(r["xg_moyen"]),
                    "taux_observe": float(r["taux_observe"]),
                    "ecart": float(r["ecart"]),
                }
            )
        return recs

    payload: Dict[str, object] = {
        "selected_model": metadata["selected_model"],
        "train_goal_rate": const_rate,
        "n_test_shots": int(len(test_df)),
        "n_test_matches": int(test_df["match_id"].nunique()),
        "n_test_goals": int(y_test.sum()),
        "test_goal_rate": float(y_test.mean()),
        "metrics": metrics_models,
        "bootstrap_ci_95": {
            k: {m: {"diff": v[0], "ci_low": v[1], "ci_high": v[2]} for m, v in d.items()}
            for k, d in boot_comparisons.items()
        },
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "sum_total": {
            "goals": int(y_test.sum()),
            "xg_logreg": float(pred_lr.sum()),
            "xg_baseline": float(pred_base.sum()),
            "xg_statsbomb_ref": float(pred_sb.sum()),
            "diff_logreg_minus_goals": float(pred_lr.sum() - y_test.sum()),
        },
        "by_league": by_league,
        "team_match_vs_statsbomb": team_match,
        "calibration_logreg_5bins": _cal_to_records(cal_lr),
        "calibration_statsbomb_5bins": _cal_to_records(cal_sb),
        "artifacts": {
            "metrics_json": str(metrics_path.relative_to(PROJECT_ROOT)) if metrics_path.is_relative_to(PROJECT_ROOT) else str(metrics_path),
            "preds_parquet": str(preds_path.relative_to(PROJECT_ROOT)) if preds_path.is_relative_to(PROJECT_ROOT) else str(preds_path),
            "calibration_plot": str(plot_path.relative_to(PROJECT_ROOT)) if plot_path.is_relative_to(PROJECT_ROOT) else str(plot_path),
        },
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n=== RÉSULTATS FINAUX SUR TEST ({len(test_df)} tirs, {int(y_test.sum())} buts) ===")
    print(f"Taux de buts train = {const_rate * 100:.2f} % | test = {y_test.mean() * 100:.2f} %")
    for name, m in metrics_models.items():
        print(f"  {name:14s} : log-loss={m['log_loss']:.6f} | Brier={m['brier']:.6f} | AUC={m['auc']:.6f}")
    print("\nIC 95 % bootstrap par match (2 000 tirages, seed 42) :")
    for comp, res in boot_comparisons.items():
        dl, lo, hi = res["log_loss_diff"]
        db, blo, bhi = res["brier_diff"]
        print(f"  {comp:27s} ll={dl:+.6f} [{lo:+.6f}, {hi:+.6f}] | Brier={db:+.6f} [{blo:+.6f}, {bhi:+.6f}]")
    print(f"\nSomme xG logreg = {pred_lr.sum():.2f} vs {int(y_test.sum())} buts (écart {pred_lr.sum() - y_test.sum():+.2f})")
    print(f"Équipe-match vs StatsBomb : Pearson={team_match['pearson_r']:.4f} | Spearman={team_match['spearman_r']:.4f} | MAE={team_match['mae']:.4f}")
    print(f"Sauvegardé : {metrics_path}")
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-shot evaluation of selected xG model on test.")
    parser.add_argument("--force", action="store_true", help="Autorise la réécriture de metrics_test.json.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    evaluate_on_test(force=args.force)
