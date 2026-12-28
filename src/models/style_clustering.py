"""Play-style clustering pipeline for CoachAI (P4 — Mousaid Aimrane).

Learns team-level playing style profiles strictly on the ``train`` split
(``match_date <= 2016-03-07``), standardizes all indicators with
``StandardScaler`` (preceded by median imputation fitted on ``train`` only),
evaluates K-Means and AgglomerativeClustering across candidate ``k`` values
(inertia / elbow and silhouette score), and computes 2D PCA projections and
distances to centroids for the Vague 2 JSON contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.common.splits import TRAIN

ALL_INDICATORS: tuple[str, ...] = (
    "ppda",
    "counterpress_pct",
    "pressures_per_min",
    "recovery_height",
    "field_tilt_pct",
    "loss_height",
    "long_passes_pct",
    "short_gk_passes_pct",
    "vertical_speed",
    "half_space_receptions_pct",
    "half_space_progression_pct",
    "xg_sb_generated",
    "xg_sb_per_shot",
    "xg_sb_conceded",
    "counter_attack_shots_pct",
)

XG_PROVISIONAL_COLUMNS: tuple[str, ...] = (
    "xg_sb_generated",
    "xg_sb_per_shot",
    "xg_sb_conceded",
)

# Default feature set excludes provisional StatsBomb xG columns so P4 can run
# immediately and be re-run with P2's final xG columns when ready.
DEFAULT_STYLE_FEATURES: tuple[str, ...] = tuple(
    col for col in ALL_INDICATORS if col not in XG_PROVISIONAL_COLUMNS
)


def resolve_features(
    features: Sequence[str] | None = None,
    include_xg: bool = False,
) -> list[str]:
    """Return the ordered list of indicator columns to use for clustering."""
    if features is not None:
        return list(features)
    return list(ALL_INDICATORS) if include_xg else list(DEFAULT_STYLE_FEATURES)


def build_team_profiles(
    indicators_df: pd.DataFrame,
    features: Sequence[str] | None = None,
    split_col: str = "split",
    train_label: str = TRAIN,
) -> pd.DataFrame:
    """Aggregate mean indicator profiles per team strictly on ``train`` matches.

    Parameters
    ----------
    indicators_df:
        Team-match table (e.g. ``team_match_indicators_4ligues.parquet``).
        Must contain ``team``, ``split`` (or ``split_col``) and all selected
        feature columns. ``league`` is preserved when present.
    features:
        Indicator columns to aggregate. Defaults to ``DEFAULT_STYLE_FEATURES``.
    split_col:
        Column holding ``train`` / ``test`` / ``demo`` labels.
    train_label:
        Value selecting training matches only.

    Returns
    -------
    pd.DataFrame
        One row per team with ``team``, optional ``league``, ``n_matches_train``,
        and the mean of each feature over ``train`` matches.
    """
    feat_cols = list(features) if features is not None else list(DEFAULT_STYLE_FEATURES)
    required = {"team", split_col, *feat_cols}
    missing = sorted(required - set(indicators_df.columns))
    if missing:
        raise ValueError(f"Colonnes manquantes dans indicators_df : {missing}")

    train_df = indicators_df.loc[indicators_df[split_col] == train_label].copy()
    if train_df.empty:
        raise ValueError(
            f"Aucune ligne trouvée pour {split_col} == {train_label!r}."
        )

    group_cols = ["team"]
    if "league" in train_df.columns:
        group_cols.append("league")

    profiles = (
        train_df.groupby(group_cols, as_index=False)[feat_cols]
        .mean(numeric_only=True)
        .sort_values(group_cols)
        .reset_index(drop=True)
    )
    counts = (
        train_df.groupby(group_cols, as_index=False)
        .size()
        .rename(columns={"size": "n_matches_train"})
    )
    profiles = profiles.merge(counts, on=group_cols, how="left")

    ordered_cols = [*group_cols, "n_matches_train", *feat_cols]
    return profiles[ordered_cols]


def fit_preprocess(
    profiles_df: pd.DataFrame,
    features: Sequence[str],
) -> tuple[np.ndarray, SimpleImputer, StandardScaler]:
    """Fit median imputer and ``StandardScaler`` strictly on train team profiles."""
    feat_cols = list(features)
    X_raw = profiles_df[feat_cols].to_numpy(dtype=float)

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X_raw)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    return X_scaled, imputer, scaler


def transform_with_fitted(
    df: pd.DataFrame,
    features: Sequence[str],
    imputer: SimpleImputer,
    scaler: StandardScaler,
) -> np.ndarray:
    """Transform new team profiles or rolling windows using fitted train objects."""
    X_raw = df[list(features)].to_numpy(dtype=float)
    X_imputed = imputer.transform(X_raw)
    return scaler.transform(X_imputed)


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_range: Iterable[int] = range(2, 9),
    random_state: int = 42,
    n_init: int = 20,
    linkage: str = "ward",
) -> pd.DataFrame:
    """Evaluate K-Means and AgglomerativeClustering across candidate ``k`` values.

    Returns a DataFrame with columns:
    ``method``, ``k``, ``inertia``, ``silhouette``, ``min_cluster_size``, ``max_cluster_size``.
    """
    n_samples = X_scaled.shape[0]
    rows: list[dict[str, float | int | str | None]] = []

    for k in k_range:
        if k < 2 or k >= n_samples:
            raise ValueError(
                f"k={k} invalide : doit vérifier 2 <= k < n_samples ({n_samples})."
            )

        km = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        km_labels = km.fit_predict(X_scaled)
        _, km_counts = np.unique(km_labels, return_counts=True)
        rows.append(
            {
                "method": "kmeans",
                "k": int(k),
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(X_scaled, km_labels)),
                "min_cluster_size": int(km_counts.min()),
                "max_cluster_size": int(km_counts.max()),
            }
        )

        agg = AgglomerativeClustering(n_clusters=k, linkage=linkage)
        agg_labels = agg.fit_predict(X_scaled)
        _, agg_counts = np.unique(agg_labels, return_counts=True)
        rows.append(
            {
                "method": f"hierarchical_{linkage}",
                "k": int(k),
                "inertia": np.nan,
                "silhouette": float(silhouette_score(X_scaled, agg_labels)),
                "min_cluster_size": int(agg_counts.min()),
                "max_cluster_size": int(agg_counts.max()),
            }
        )

    return pd.DataFrame(rows)


def compute_centroids(X_scaled: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute cluster centroids in standardized space ordered by sorted cluster id."""
    unique_labels = sorted(np.unique(labels))
    centroids = np.vstack([X_scaled[labels == cid].mean(axis=0) for cid in unique_labels])
    return centroids


def compute_distances_to_centroids(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    cluster_ids: Sequence[int] | None = None,
) -> np.ndarray:
    """Return Euclidean distance from each observation to its assigned centroid."""
    if cluster_ids is None:
        id_to_idx = {int(cid): idx for idx, cid in enumerate(sorted(np.unique(labels)))}
    else:
        id_to_idx = {int(cid): idx for idx, cid in enumerate(cluster_ids)}

    dists = np.empty(X_scaled.shape[0], dtype=float)
    for i, label in enumerate(labels):
        centroid = centroids[id_to_idx[int(label)]]
        dists[i] = float(np.linalg.norm(X_scaled[i] - centroid))
    return dists


def compute_pca_2d(
    X_scaled: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, PCA]:
    """Compute a 2D PCA projection of standardized team profiles."""
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    return coords, pca


def summarize_clusters(
    profiles_df: pd.DataFrame,
    X_scaled: np.ndarray,
    labels: np.ndarray,
    features: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute mean raw and mean standardized (z-score) profile per cluster.

    Returns ``(raw_summary_df, zscore_summary_df)`` indexed by ``cluster_id``
    with a ``n_teams`` column.
    """
    feat_cols = list(features)
    raw_df = profiles_df[feat_cols].copy()
    raw_df["cluster_id"] = labels

    z_df = pd.DataFrame(X_scaled, columns=feat_cols)
    z_df["cluster_id"] = labels

    counts = raw_df.groupby("cluster_id").size().rename("n_teams")
    raw_summary = raw_df.groupby("cluster_id")[feat_cols].mean().join(counts)
    z_summary = z_df.groupby("cluster_id")[feat_cols].mean().join(counts)

    cols = ["n_teams", *feat_cols]
    return raw_summary[cols], z_summary[cols]


def find_nearest_teams(
    team_name: str,
    profiles_df: pd.DataFrame,
    X_scaled: np.ndarray,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return the ``top_n`` closest teams in standardized space across all leagues."""
    matches = profiles_df.index[profiles_df["team"] == team_name].tolist()
    if not matches:
        raise ValueError(f"Équipe introuvable : {team_name!r}")
    idx = matches[0]
    dists = np.linalg.norm(X_scaled - X_scaled[idx], axis=1)

    out = profiles_df[["team"] + (["league"] if "league" in profiles_df.columns else [])].copy()
    out["distance"] = dists
    out = out.drop(index=idx).sort_values("distance").head(top_n).reset_index(drop=True)
    return out


@dataclass
class StyleClusteringResult:
    """Artifacts produced by fitting the P4 clustering pipeline on ``train``."""

    features: list[str]
    method: str
    k: int
    imputer: SimpleImputer
    scaler: StandardScaler
    cluster_ids: list[int]
    centroids: np.ndarray
    pca: PCA
    team_profiles: pd.DataFrame
    X_scaled: np.ndarray
    labels: np.ndarray
    distances: np.ndarray
    pca_coords: np.ndarray
    k_evaluation: pd.DataFrame

    def transform_and_assign(self, df: pd.DataFrame) -> pd.DataFrame:
        """Project new rows (e.g. rolling window or test profile) onto train clusters."""
        X_new = transform_with_fitted(df, self.features, self.imputer, self.scaler)
        dists_matrix = np.linalg.norm(
            X_new[:, np.newaxis, :] - self.centroids[np.newaxis, :, :],
            axis=2,
        )
        nearest_idx = np.argmin(dists_matrix, axis=1)
        nearest_ids = np.array([self.cluster_ids[i] for i in nearest_idx], dtype=int)
        nearest_dists = dists_matrix[np.arange(len(df)), nearest_idx]
        pca_new = self.pca.transform(X_new)

        return pd.DataFrame(
            {
                "cluster_id": nearest_ids,
                "distance_to_centroid": nearest_dists,
                "pca_1": pca_new[:, 0],
                "pca_2": pca_new[:, 1],
            },
            index=df.index,
        )


def fit_style_clustering(
    indicators_df: pd.DataFrame,
    k: int = 4,
    method: str = "kmeans",
    features: Sequence[str] | None = None,
    include_xg: bool = False,
    k_range: Iterable[int] = range(2, 9),
    random_state: int = 42,
    n_init: int = 20,
    linkage: str = "ward",
) -> StyleClusteringResult:
    """Fit the full train-only P4 clustering pipeline."""
    feat_cols = resolve_features(features=features, include_xg=include_xg)
    profiles_df = build_team_profiles(indicators_df, features=feat_cols)
    X_scaled, imputer, scaler = fit_preprocess(profiles_df, features=feat_cols)

    k_eval = evaluate_k_range(
        X_scaled,
        k_range=k_range,
        random_state=random_state,
        n_init=n_init,
        linkage=linkage,
    )

    if method == "kmeans":
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(X_scaled)
        cluster_ids = sorted(int(c) for c in np.unique(labels))
        centroids = model.cluster_centers_[cluster_ids]
    elif method == "hierarchical":
        model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
        labels = model.fit_predict(X_scaled)
        cluster_ids = sorted(int(c) for c in np.unique(labels))
        centroids = compute_centroids(X_scaled, labels)
    else:
        raise ValueError(
            f"Méthode inconnue : {method!r}. Valeurs attendues : 'kmeans' ou 'hierarchical'."
        )

    distances = compute_distances_to_centroids(
        X_scaled, labels, centroids, cluster_ids=cluster_ids
    )
    pca_coords, pca = compute_pca_2d(X_scaled, random_state=random_state)

    enriched = profiles_df.copy()
    enriched["cluster_id"] = labels.astype(int)
    enriched["distance_to_centroid"] = distances
    enriched["pca_1"] = pca_coords[:, 0]
    enriched["pca_2"] = pca_coords[:, 1]

    return StyleClusteringResult(
        features=feat_cols,
        method=method,
        k=int(k),
        imputer=imputer,
        scaler=scaler,
        cluster_ids=cluster_ids,
        centroids=centroids,
        pca=pca,
        team_profiles=enriched,
        X_scaled=X_scaled,
        labels=labels,
        distances=distances,
        pca_coords=pca_coords,
        k_evaluation=k_eval,
    )


def build_style_export_payload(
    result: StyleClusteringResult,
    cluster_names: dict[int, str] | None = None,
    top_neighbors: int = 5,
) -> dict[str, object]:
    """Build a JSON-ready payload for Vague 2 (compatible with ``famille_style``)."""
    names = cluster_names or {cid: f"Style {cid}" for cid in result.cluster_ids}
    teams_payload: list[dict[str, object]] = []

    for row in result.team_profiles.itertuples(index=False):
        cid = int(row.cluster_id)
        neighbors = find_nearest_teams(
            str(row.team),
            result.team_profiles,
            result.X_scaled,
            top_n=top_neighbors,
        )
        entry: dict[str, object] = {
            "team": str(row.team),
            "league": str(row.league) if hasattr(row, "league") else None,
            "n_matches_train": int(row.n_matches_train),
            "famille_style": {
                "id": cid,
                "nom": names.get(cid, f"Style {cid}"),
                "distance": float(row.distance_to_centroid),
            },
            "pca_2d": [float(row.pca_1), float(row.pca_2)],
            "equipes_similaires": [
                {
                    "team": str(n_row.team),
                    "league": str(n_row.league) if hasattr(n_row, "league") else None,
                    "distance": float(n_row.distance),
                }
                for n_row in neighbors.itertuples(index=False)
            ],
        }
        teams_payload.append(entry)

    return {
        "method": result.method,
        "k": result.k,
        "features": result.features,
        "pca_explained_variance_ratio": [
            float(v) for v in result.pca.explained_variance_ratio_
        ],
        "cluster_names": {str(cid): names.get(cid, f"Style {cid}") for cid in result.cluster_ids},
        "teams": teams_payload,
    }
