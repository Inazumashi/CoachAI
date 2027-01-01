"""Attach homemade xG indicators to `team_match_indicators_4ligues.parquet` (Step 2.7).

Preserves ALL existing columns intact — including StatsBomb reference columns
`xg_sb_generated`, `xg_sb_per_shot`, `xg_sb_conceded` — and adds the official
v1.2 / contract names for the homemade model:
- `xg_generated` (sum of non-penalty homemade xG; 0.0 if 0 non-penalty shots)
- `xg_per_shot` (mean non-penalty homemade xG; NaN if 0 non-penalty shots)
- `xg_conceded` (opponent's `xg_generated` in the same match)
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

INDICATORS_4L_PATH = PROJECT_ROOT / "data" / "processed" / "team_match_indicators_4ligues.parquet"
SHOTS_SCORED_PATH = PROJECT_ROOT / "data" / "processed" / "xg" / "shots_scored.parquet"

HOME_XG_COLUMNS = ["xg_generated", "xg_per_shot", "xg_conceded"]
SB_XG_COLUMNS = ["xg_sb_generated", "xg_sb_per_shot", "xg_sb_conceded"]
TOL = 1e-6


def attach_model_xg(
    indicators: pd.DataFrame,
    shots_scored: pd.DataFrame,
) -> pd.DataFrame:
    """Merge shot-level homemade xG onto team-match indicators without touching `xg_sb_*`."""
    for col in SB_XG_COLUMNS:
        assert col in indicators.columns, f"Colonne de référence absente : {col}"

    # Aggregate shot-level xG per (match_id, team)
    gen_agg = (
        shots_scored.groupby(["match_id", "team"], as_index=False)
        .agg(
            xg_generated=("xg", "sum"),
            xg_per_shot=("xg", "mean"),
        )
    )
    # Conceded = opponent's generated xG in the same match
    con_agg = gen_agg[["match_id", "team", "xg_generated"]].rename(
        columns={"team": "opponent", "xg_generated": "xg_conceded"}
    )

    base = indicators.drop(columns=[c for c in HOME_XG_COLUMNS if c in indicators.columns]).copy()
    out = base.merge(gen_agg, on=["match_id", "team"], how="left", validate="one_to_one")
    out = out.merge(con_agg, on=["match_id", "opponent"], how="left", validate="one_to_one")

    # 0 non-penalty shots -> xg_generated = 0.0, xg_per_shot = NaN (matches schema.py & xg_sb_*)
    out["xg_generated"] = out["xg_generated"].fillna(0.0).astype(np.float64)
    out["xg_conceded"] = out["xg_conceded"].fillna(0.0).astype(np.float64)
    out["xg_per_shot"] = out["xg_per_shot"].astype(np.float64)

    # Exact conservation check against shots_scored
    diff_total_gen = abs(float(out["xg_generated"].sum()) - float(shots_scored["xg"].sum()))
    diff_total_con = abs(float(out["xg_conceded"].sum()) - float(shots_scored["xg"].sum()))
    assert diff_total_gen < TOL, f"Écart somme xg_generated vs shots_scored : {diff_total_gen}"
    assert diff_total_con < TOL, f"Écart somme xg_conceded vs shots_scored : {diff_total_con}"

    return out


def update_indicators_file(
    indicators_path: Path = INDICATORS_4L_PATH,
    shots_scored_path: Path = SHOTS_SCORED_PATH,
) -> pd.DataFrame:
    """Read, attach homemade xG, verify zero regression on `xg_sb_*`, and save."""
    indicators = pd.read_parquet(indicators_path)
    shots_scored = pd.read_parquet(shots_scored_path)
    sb_backup = indicators[SB_XG_COLUMNS].copy()

    updated = attach_model_xg(indicators, shots_scored)

    # Ensure StatsBomb reference columns are untouched bit-for-bit
    for col in SB_XG_COLUMNS:
        pd.testing.assert_series_equal(updated[col], sb_backup[col], check_names=True)

    # Check mirror property per match
    xg_bad = 0
    for _, grp in updated.groupby("match_id"):
        if len(grp) != 2:
            continue
        r0, r1 = grp.iloc[0], grp.iloc[1]
        if (
            abs(r0["xg_generated"] - r1["xg_conceded"]) >= TOL
            or abs(r1["xg_generated"] - r0["xg_conceded"]) >= TOL
        ):
            xg_bad += 1
    assert xg_bad == 0, f"{xg_bad} match(s) avec xg_generated != xg_conceded !"

    updated.to_parquet(indicators_path, index=False)

    print(f"=== BRANCHEMENT xG MAISON TERMINÉ : {indicators_path} ===")
    print(f"Dimensions : {updated.shape[0]} lignes × {updated.shape[1]} colonnes")
    print(f"Colonnes StatsBomb conservées : {SB_XG_COLUMNS}")
    print(f"Colonnes xG maison ajoutées   : {HOME_XG_COLUMNS}")
    print(f"Somme xg_generated : {updated['xg_generated'].sum():.4f} (shots_scored : {shots_scored['xg'].sum():.4f})")
    print(f"Somme xg_conceded  : {updated['xg_conceded'].sum():.4f}")
    print(f"NaN xg_per_shot    : {int(updated['xg_per_shot'].isna().sum())} (NaN xg_sb_per_shot : {int(updated['xg_sb_per_shot'].isna().sum())})")
    print("\nMatch de démo (Clásico 267533, hors pénaltys) :")
    demo_rows = updated[updated["match_id"] == 267533][
        ["team", "goals_non_penalty", "xg_generated", "xg_sb_generated", "xg_per_shot", "xg_sb_per_shot", "xg_conceded", "xg_sb_conceded"]
    ]
    print(demo_rows.round(3).to_string(index=False))
    return updated


if __name__ == "__main__":
    update_indicators_file()
