"""Team name normalization helpers for StatsBomb event tables (CoachAI)."""

from __future__ import annotations

import pandas as pd

TEAM_NAME_MAP: dict[str, str] = {
    "Marseille": "Olympique de Marseille",
    "Caen": "Stade Malherbe Caen",
}


def normalize_team_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with canonical team names in `team` and `possession_team`.

    Does not modify any file on disk. Only transforms columns that exist in `df`.
    """
    out = df.copy()
    for col in ("team", "possession_team"):
        if col in out.columns:
            out[col] = out[col].replace(TEAM_NAME_MAP)
    return out
