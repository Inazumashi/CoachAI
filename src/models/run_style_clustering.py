"""CLI runner for P4 play-style clustering (Mousaid Aimrane).

Reads ``data/processed/team_match_indicators_4ligues.parquet``, fits the
train-only clustering pipeline (StandardScaler + K-Means / hierarchical),
exports structured JSON/CSV artifacts and generates diagnostic figures:
1. Elbow (inertia) & silhouette score vs k
2. Mean standardized profile (z-score heatmap) per cluster
3. 2D PCA map of the 80 teams colored by cluster

Usage:
    python -m src.models.run_style_clustering --k 4 --method kmeans
    python -m src.models.run_style_clustering --k 4 --method kmeans --include-xg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.style_clustering import (  # noqa: E402
    StyleClusteringResult,
    build_style_export_payload,
    fit_style_clustering,
    summarize_clusters,
)

DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "team_match_indicators_4ligues.parquet"
DEFAULT_OUT_DIR = PROJECT_ROOT / "report" / "p4_styles"


def plot_k_selection(k_eval: pd.DataFrame, output_path: Path) -> None:
    """Save elbow (inertia) and silhouette comparison plots."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    km = k_eval[k_eval["method"] == "kmeans"].sort_values("k")
    axes[0].plot(km["k"], km["inertia"], marker="o", linewidth=2, color="#1f4e79")
    axes[0].set_title("Méthode du coude — Inertie K-Means (train)")
    axes[0].set_xlabel("Nombre de clusters k")
    axes[0].set_ylabel("Inertie intra-cluster")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    for method, grp in k_eval.groupby("method"):
        grp_s = grp.sort_values("k")
        axes[1].plot(grp_s["k"], grp_s["silhouette"], marker="o", linewidth=2, label=method)
    axes[1].set_title("Score de silhouette vs k (train)")
    axes[1].set_xlabel("Nombre de clusters k")
    axes[1].set_ylabel("Score de silhouette")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_cluster_profiles(
    z_summary: pd.DataFrame,
    features: list[str],
    output_path: Path,
) -> None:
    """Save a color-coded heatmap of mean z-scores per cluster."""
    matrix = z_summary[features].to_numpy(dtype=float)
    vmax = float(np.max(np.abs(matrix))) if matrix.size else 1.0
    vmax = max(vmax, 1e-6)

    fig, ax = plt.subplots(figsize=(max(10, len(features) * 0.9), max(3.5, len(z_summary) * 0.9)))
    im = ax.imshow(matrix, cmap="coolwarm", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(np.arange(len(features)))
    ax.set_xticklabels(features, rotation=35, ha="right", fontsize=9)
    ylabels = [
        f"Style {cid} (n={int(row['n_teams'])})"
        for cid, row in z_summary.iterrows()
    ]
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=10)
    ax.set_title("Profil moyen standardisé (z-score) par style — train uniquement")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text_color = "white" if abs(val) > 0.65 * vmax else "black"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8, color=text_color)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Écart à la moyenne (z-score)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pca_map(result: StyleClusteringResult, output_path: Path) -> None:
    """Save a 2D PCA scatter plot of teams colored by cluster."""
    df = result.team_profiles
    var = result.pca.explained_variance_ratio_ * 100.0

    fig, ax = plt.subplots(figsize=(10, 7))
    cmap = plt.get_cmap("tab10")
    for idx, cid in enumerate(result.cluster_ids):
        sub = df[df["cluster_id"] == cid]
        ax.scatter(
            sub["pca_1"],
            sub["pca_2"],
            label=f"Style {cid} (n={len(sub)})",
            color=cmap(idx % 10),
            s=65,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.6,
        )

    for row in df.itertuples(index=False):
        ax.annotate(
            str(row.team),
            (row.pca_1, row.pca_2),
            fontsize=6.5,
            alpha=0.8,
            xytext=(3, 3),
            textcoords="offset points",
        )

    ax.set_xlabel(f"PC1 ({var[0]:.1f} % variance expliquée)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f} % variance expliquée)")
    ax.set_title(
        f"Carte PCA 2D des équipes — {result.method}, k={result.k} (calibré sur train)"
    )
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUT_DIR,
    k: int = 4,
    method: str = "kmeans",
    include_xg: bool = False,
    k_min: int = 2,
    k_max: int = 8,
    random_state: int = 42,
) -> StyleClusteringResult:
    """Execute the full P4 clustering pipeline and write artifacts + figures."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {input_path}. "
            "Exécutez d'abord `python -m src.indicators.compute_all_leagues`."
        )

    indicators_df = pd.read_parquet(input_path)
    result = fit_style_clustering(
        indicators_df,
        k=k,
        method=method,
        include_xg=include_xg,
        k_range=range(k_min, k_max + 1),
        random_state=random_state,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_summary, z_summary = summarize_clusters(
        result.team_profiles,
        result.X_scaled,
        result.labels,
        result.features,
    )

    result.k_evaluation.to_csv(output_dir / "k_evaluation.csv", index=False)
    result.team_profiles.to_csv(output_dir / "team_style_profiles_train.csv", index=False)
    raw_summary.to_csv(output_dir / "cluster_profiles_raw.csv")
    z_summary.to_csv(output_dir / "cluster_profiles_zscore.csv")

    payload = build_style_export_payload(result)
    (output_dir / "style_clusters.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    plot_k_selection(result.k_evaluation, output_dir / "fig_k_selection.png")
    plot_cluster_profiles(z_summary, result.features, output_dir / "fig_cluster_profiles.png")
    plot_pca_map(result, output_dir / "fig_pca_2d.png")

    print(f"Pipeline P4 terminé ({method}, k={k}, features={len(result.features)})")
    print(f"Équipes (train) : {len(result.team_profiles)}")
    print(f"Sorties enregistrées dans : {output_dir}")
    print("\nÉvaluation de k :")
    print(result.k_evaluation.round(4).to_string(index=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Clustering des styles de jeu (CoachAI P4)")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--method", choices=["kmeans", "hierarchical"], default="kmeans")
    parser.add_argument("--include-xg", action="store_true", help="Inclure les colonnes xg_sb_*")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    run(
        input_path=args.input,
        output_dir=args.output_dir,
        k=args.k,
        method=args.method,
        include_xg=args.include_xg,
        k_min=args.k_min,
        k_max=args.k_max,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
