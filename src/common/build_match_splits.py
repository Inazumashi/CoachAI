"""Build the shared train / test / demo split table for all 4 leagues (CoachAI).

Reads `data/processed/all_matches.parquet`, computes the calendar cut-off date
via `compute_cutoff_date`, assigns each match with `assign_splits`, and saves
`data/processed/match_splits.parquet`.
"""

from pathlib import Path

import pandas as pd

from src.common.splits import assign_splits, compute_cutoff_date

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALL_MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "all_matches.parquet"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "match_splits.parquet"
OUTPUT_COLUMNS = ["match_id", "competition_id", "match_date", "match_week", "split"]


def build_match_splits(
    matches_path: Path = ALL_MATCHES_PATH,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """Compute and save `match_splits.parquet` from `all_matches.parquet`."""
    matches = pd.read_parquet(matches_path)
    cutoff = compute_cutoff_date(matches)

    splits_df = matches[["match_id", "competition_id", "match_date", "match_week"]].copy()
    splits_df["split"] = assign_splits(matches, cutoff)
    splits_df = splits_df[OUTPUT_COLUMNS].sort_values(
        ["competition_id", "match_date", "match_id"]
    ).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    splits_df.to_parquet(output_path, index=False)

    print(f"Date de coupure (fin J28 Liga) : {cutoff.date()}")
    print(f"Fichier enregistré : {output_path} ({len(splits_df)} matchs)")
    print("\nRépartition train / test / demo par ligue :")
    summary = (
        splits_df.assign(competition=matches.set_index("match_id").loc[splits_df["match_id"], "competition"].values)
        .pivot_table(index=["competition_id", "competition"], columns="split", values="match_id", aggfunc="count", fill_value=0)
    )
    for col in ("train", "test", "demo"):
        if col not in summary.columns:
            summary[col] = 0
    summary = summary[["train", "test", "demo"]]
    summary["total"] = summary.sum(axis=1)
    print(summary.to_string())

    return splits_df


if __name__ == "__main__":
    build_match_splits()
