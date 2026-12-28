"""Unit tests for P4 play-style clustering (src/models/style_clustering.py)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.models.run_style_clustering import (
    plot_cluster_profiles,
    plot_k_selection,
    plot_pca_map,
)
from src.models.style_clustering import (
    ALL_INDICATORS,
    DEFAULT_STYLE_FEATURES,
    build_style_export_payload,
    build_team_profiles,
    evaluate_k_range,
    find_nearest_teams,
    fit_preprocess,
    fit_style_clustering,
    summarize_clusters,
)


def _make_synthetic_indicators(seed: int = 0) -> pd.DataFrame:
    """Create a synthetic 12-team, 3-style team-match table with train/test/demo rows."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    centers = [
        {"field_tilt_pct": 70.0, "ppda": 6.5, "long_passes_pct": 10.0, "vertical_speed": 1.1},
        {"field_tilt_pct": 50.0, "ppda": 11.0, "long_passes_pct": 16.0, "vertical_speed": 1.5},
        {"field_tilt_pct": 30.0, "ppda": 16.5, "long_passes_pct": 24.0, "vertical_speed": 2.0},
    ]

    for style_idx, center in enumerate(centers):
        for team_num in range(4):
            team_name = f"Team_{style_idx}_{team_num}"
            league = f"League_{team_num % 2}"
            for match_idx in range(6):
                split = "train" if match_idx < 4 else ("test" if match_idx == 4 else "demo")
                row: dict[str, object] = {
                    "match_id": style_idx * 100 + team_num * 10 + match_idx,
                    "league": league,
                    "split": split,
                    "team": team_name,
                }
                for col in ALL_INDICATORS:
                    if col in center:
                        val = center[col] + rng.normal(0.0, 0.8)
                    else:
                        val = 20.0 + style_idx * 5.0 + rng.normal(0.0, 1.0)
                    # Inject extreme outliers in test/demo to verify anti-leakage.
                    if split != "train":
                        val += 5000.0
                    row[col] = float(val)
                rows.append(row)

    df = pd.DataFrame(rows)
    # Inject one NaN in a train row to verify median imputation.
    df.loc[0, "counter_attack_shots_pct"] = np.nan
    return df


class TestStyleClustering(unittest.TestCase):
    def setUp(self) -> None:
        self.df = _make_synthetic_indicators()

    def test_build_team_profiles_uses_train_only(self) -> None:
        profiles = build_team_profiles(self.df)
        self.assertEqual(len(profiles), 12)
        self.assertTrue((profiles["n_matches_train"] == 4).all())
        # Outliers (+5000) in test/demo must never leak into train profiles.
        self.assertLess(profiles["field_tilt_pct"].max(), 100.0)
        self.assertLess(profiles["ppda"].max(), 50.0)

    def test_build_team_profiles_validates_inputs(self) -> None:
        with self.assertRaises(ValueError):
            build_team_profiles(self.df.drop(columns=["ppda"]))
        with self.assertRaises(ValueError):
            build_team_profiles(self.df[self.df["split"] != "train"])

    def test_fit_preprocess_standardizes_and_imputes(self) -> None:
        features = list(DEFAULT_STYLE_FEATURES)
        profiles = build_team_profiles(self.df, features=features)
        # Force a team-level NaN to test imputation.
        profiles.loc[0, "counter_attack_shots_pct"] = np.nan

        X_scaled, _, _ = fit_preprocess(profiles, features)
        self.assertFalse(np.isnan(X_scaled).any())
        np.testing.assert_allclose(X_scaled.mean(axis=0), 0.0, atol=1e-7)
        np.testing.assert_allclose(X_scaled.std(axis=0), 1.0, atol=1e-7)

    def test_evaluate_k_range_returns_both_methods(self) -> None:
        features = list(DEFAULT_STYLE_FEATURES)
        profiles = build_team_profiles(self.df, features=features)
        X_scaled, _, _ = fit_preprocess(profiles, features)

        res = evaluate_k_range(X_scaled, k_range=range(2, 6), random_state=42)
        self.assertEqual(set(res["method"]), {"kmeans", "hierarchical_ward"})
        self.assertTrue(((res["silhouette"] >= -1.0) & (res["silhouette"] <= 1.0)).all())

        km = res[res["method"] == "kmeans"].sort_values("k")
        # Inertia must be non-increasing as k grows.
        self.assertTrue((np.diff(km["inertia"].to_numpy()) <= 1e-6).all())

    def test_fit_style_clustering_kmeans_and_hierarchical(self) -> None:
        for method in ("kmeans", "hierarchical"):
            res = fit_style_clustering(self.df, k=3, method=method, k_range=range(2, 5))
            self.assertEqual(res.k, 3)
            self.assertEqual(len(res.cluster_ids), 3)
            self.assertEqual(res.centroids.shape, (3, len(DEFAULT_STYLE_FEATURES)))
            self.assertEqual(res.pca_coords.shape, (12, 2))
            self.assertTrue((res.distances >= 0.0).all())
            self.assertEqual(len(res.features), len(DEFAULT_STYLE_FEATURES))

    def test_include_xg_flag_switches_feature_count(self) -> None:
        res_no_xg = fit_style_clustering(self.df, k=3, include_xg=False, k_range=range(2, 4))
        res_xg = fit_style_clustering(self.df, k=3, include_xg=True, k_range=range(2, 4))
        self.assertEqual(len(res_no_xg.features), len(DEFAULT_STYLE_FEATURES))
        self.assertEqual(len(res_xg.features), len(ALL_INDICATORS))

    def test_transform_and_assign_projects_new_rows(self) -> None:
        res = fit_style_clustering(self.df, k=3, k_range=range(2, 5))
        sample = res.team_profiles[res.features].iloc[:3].copy()
        assigned = res.transform_and_assign(sample)

        self.assertEqual(list(assigned.columns), [
            "cluster_id",
            "distance_to_centroid",
            "pca_1",
            "pca_2",
        ])
        np.testing.assert_array_equal(
            assigned["cluster_id"].to_numpy(),
            res.labels[:3],
        )
        np.testing.assert_allclose(
            assigned["distance_to_centroid"].to_numpy(),
            res.distances[:3],
            atol=1e-7,
        )

    def test_find_nearest_teams_and_export_payload(self) -> None:
        res = fit_style_clustering(self.df, k=3, k_range=range(2, 5))
        neighbors = find_nearest_teams("Team_0_0", res.team_profiles, res.X_scaled, top_n=4)
        self.assertEqual(len(neighbors), 4)
        self.assertNotIn("Team_0_0", neighbors["team"].tolist())
        self.assertTrue((np.diff(neighbors["distance"].to_numpy()) >= -1e-9).all())

        payload = build_style_export_payload(res, top_neighbors=3)
        serialized = json.dumps(payload, allow_nan=False)
        parsed = json.loads(serialized)
        self.assertEqual(len(parsed["teams"]), 12)
        first = parsed["teams"][0]
        self.assertIn("famille_style", first)
        self.assertIsInstance(first["famille_style"]["id"], int)
        self.assertIsInstance(first["famille_style"]["nom"], str)
        self.assertGreaterEqual(first["famille_style"]["distance"], 0.0)
        self.assertEqual(len(first["equipes_similaires"]), 3)

    def test_plotting_functions_create_files(self) -> None:
        import tempfile

        res = fit_style_clustering(self.df, k=3, k_range=range(2, 5))
        _, z_summary = summarize_clusters(res.team_profiles, res.X_scaled, res.labels, res.features)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p1 = out / "fig_k_selection.png"
            p2 = out / "fig_cluster_profiles.png"
            p3 = out / "fig_pca_2d.png"
            plot_k_selection(res.k_evaluation, p1)
            plot_cluster_profiles(z_summary, res.features, p2)
            plot_pca_map(res, p3)
            for p in (p1, p2, p3):
                self.assertTrue(p.exists())
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
