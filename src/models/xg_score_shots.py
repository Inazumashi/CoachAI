"""Score all non-penalty shots with the final xG model without leakage (CoachAI Step 2.7).

Rules:
- `split == "train"`: strictly uses out-of-fold predictions from `oof_logreg.parquet`
  (`xg_source = "oof_logreg"`). NEVER scores training shots with `model_logreg.joblib`.
- `split == "test"`: scores with `model_logreg.joblib` (`xg_source = "model_logreg"`),
  and asserts exact numerical equality with `preds_test.parquet`.
- `split == "demo"`: scores with `model_logreg.joblib` (`xg_source = "model_logreg"`).
- Penalties remain strictly separate in `data/processed/penalties.parquet` (all xG
  indicators in `docs/indicateurs.md` v1.2 are non-penalty).

Output: `data/processed/xg/shots_scored.parquet` (git-ignored).
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xg_evaluate import LEAGUE_NAMES, PREDS_TEST_PATH  # noqa: E402
from src.models.xg_features import ALL_FEATURES, SHOTS_PATH, assert_no_forbidden_columns  # noqa: E402
from src.models.xg_logreg import EPS, OOF_LOGREG_PATH  # noqa: E402
from src.models.xg_train import MODEL_LOGREG_PATH, XG_DIR  # noqa: E402

PENALTIES_PATH = PROJECT_ROOT / "data" / "processed" / "penalties.parquet"
SHOTS_SCORED_PATH = XG_DIR / "shots_scored.parquet"

SCORED_COLUMNS = [
    "shot_id",
    "match_id",
    "competition_id",
    "match_date",
    "team",
    "opponent",
    "player",
    "split",
    "is_goal",
    "xg",
    "xg_source",
]


def score_all_shots(
    shots_path: Path = SHOTS_PATH,
    oof_logreg_path: Path = OOF_LOGREG_PATH,
    preds_test_path: Path = PREDS_TEST_PATH,
    model_path: Path = MODEL_LOGREG_PATH,
    penalties_path: Path = PENALTIES_PATH,
    output_path: Path = SHOTS_SCORED_PATH,
) -> pd.DataFrame:
    """Assign leakage-free homemade xG to every shot in `shots.parquet`."""
    shots = pd.read_parquet(shots_path)
    assert shots["shot_id"].nunique() == len(shots), "Doublons de shot_id dans shots.parquet !"
    assert set(shots["split"].unique()).issubset({"train", "test", "demo"}), "Split inattendu !"

    pipe = joblib.load(model_path)
    oof_train = pd.read_parquet(oof_logreg_path)
    preds_test_ref = pd.read_parquet(preds_test_path, columns=["shot_id", "xg_logreg"])

    # 1. Train split -> STRICTLY OOF predictions (no in-sample scoring)
    tr_df = shots[shots["split"] == "train"].copy()
    tr_merged = tr_df.merge(
        oof_train[["shot_id", "xg"]],
        on="shot_id",
        how="inner",
        validate="one_to_one",
    )
    assert len(tr_merged) == len(tr_df), (
        f"Alignement train/OOF incomplet : {len(tr_merged)} / {len(tr_df)}"
    )
    tr_merged["xg"] = tr_merged["xg"].astype(np.float64)
    tr_merged["xg_source"] = "oof_logreg"

    # 2. Test split -> model_logreg.joblib, verified equal to preds_test.parquet
    te_df = shots[shots["split"] == "test"].reset_index(drop=True).copy()
    X_te = te_df[ALL_FEATURES].copy()
    assert_no_forbidden_columns(X_te.columns)
    te_df["xg"] = np.clip(pipe.predict_proba(X_te)[:, 1], EPS, 1.0 - EPS).astype(np.float64)
    te_df["xg_source"] = "model_logreg"

    te_check = te_df[["shot_id", "xg"]].merge(
        preds_test_ref, on="shot_id", how="inner", validate="one_to_one"
    )
    assert len(te_check) == len(te_df), "Alignement test/preds_test incomplet !"
    max_te_diff = float(np.max(np.abs(te_check["xg"] - te_check["xg_logreg"])))
    assert max_te_diff < 1e-12, f"Écart test vs preds_test.parquet : max_diff={max_te_diff}"

    # 3. Demo split -> model_logreg.joblib
    de_df = shots[shots["split"] == "demo"].reset_index(drop=True).copy()
    if not de_df.empty:
        X_de = de_df[ALL_FEATURES].copy()
        assert_no_forbidden_columns(X_de.columns)
        de_df["xg"] = np.clip(pipe.predict_proba(X_de)[:, 1], EPS, 1.0 - EPS).astype(np.float64)
        de_df["xg_source"] = "model_logreg"
    else:
        de_df["xg"] = np.array([], dtype=np.float64)
        de_df["xg_source"] = pd.Series([], dtype="object")

    # Concatenate and preserve exact shot_id coverage
    scored = pd.concat(
        [tr_merged[SCORED_COLUMNS], te_df[SCORED_COLUMNS], de_df[SCORED_COLUMNS]],
        ignore_index=True,
    )
    scored = scored.sort_values(["competition_id", "match_date", "match_id", "shot_id"]).reset_index(drop=True)

    # Strict integrity checks
    assert len(scored) == len(shots), f"Nombre de lignes incorrect : {len(scored)} != {len(shots)}"
    assert scored["shot_id"].nunique() == len(shots), "Doublons de shot_id dans shots_scored !"
    assert set(scored["shot_id"]) == set(shots["shot_id"]), "shot_id manquants ou inattendus !"
    assert scored["xg"].isna().sum() == 0, "NaN détectés dans xg !"
    assert np.isfinite(scored["xg"]).all(), "Inf détectés dans xg !"
    assert (scored["xg"] > 0.0).all() and (scored["xg"] < 1.0).all(), "xg hors de (0, 1) !"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)

    # Report
    print(f"=== SCORING DE TOUS LES TIRS HORS PÉNALTYS ({len(scored)} tirs) ===")
    print(f"Écart max test vs preds_test.parquet : {max_te_diff:.3e}")

    print("\n--- Par split ---")
    by_split = (
        scored.groupby(["split", "xg_source"], as_index=False)
        .agg(
            n_tirs=("shot_id", "count"),
            n_matchs=("match_id", "nunique"),
            buts=("is_goal", "sum"),
            xg_sum=("xg", "sum"),
        )
    )
    by_split["ecart_xg_buts"] = by_split["xg_sum"] - by_split["buts"]
    print(by_split.round({"xg_sum": 2, "ecart_xg_buts": 2}).to_string(index=False))

    print("\n--- Par ligue ---")
    by_league = (
        scored.groupby("competition_id", as_index=False)
        .agg(
            n_tirs=("shot_id", "count"),
            buts=("is_goal", "sum"),
            xg_sum=("xg", "sum"),
        )
    )
    by_league["league"] = by_league["competition_id"].map(LEAGUE_NAMES)
    by_league["ecart_xg_buts"] = by_league["xg_sum"] - by_league["buts"]
    print(by_league[["competition_id", "league", "n_tirs", "buts", "xg_sum", "ecart_xg_buts"]].round({"xg_sum": 2, "ecart_xg_buts": 2}).to_string(index=False))

    print(
        f"\nTOTAL hors pénaltys : {len(scored)} tirs | {int(scored['is_goal'].sum())} buts | "
        f"somme xG = {scored['xg'].sum():.2f} (écart {scored['xg'].sum() - scored['is_goal'].sum():+.2f})"
    )

    if penalties_path.exists():
        pens = pd.read_parquet(penalties_path)
        print(
            f"\n--- Pénaltys (traités à part dans penalties.parquet, NON mélangés aux indicateurs hors-pénaltys) ---\n"
            f"Total : {len(pens)} pénaltys | {int(pens['is_goal'].sum())} buts | "
            f"taux de conversion = {pens['is_goal'].mean() * 100:.2f} %"
        )
        pen_split = pens.groupby("split", as_index=False).agg(
            n_penaltys=("shot_id", "count"),
            buts=("is_goal", "sum"),
            taux=("is_goal", "mean"),
        )
        print(pen_split.round({"taux": 4}).to_string(index=False))

    print(f"\nFichier sauvegardé : {output_path}")
    return scored


if __name__ == "__main__":
    score_all_shots()
