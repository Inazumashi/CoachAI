"""Download La Liga 2015/16 matches from StatsBomb Open Data and save to Parquet."""

from pathlib import Path
import warnings

import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

COMPETITION_ID = 11  # La Liga
SEASON_ID = 27  # 2015/2016
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "matches_laliga_1516.parquet"


def download_matches(competition_id: int, season_id: int) -> pd.DataFrame:
    """Fetch match metadata for a competition and season without auth noise."""
    with warnings.catch_warnings():
        # Open Data requires no login; hide the informational warning.
        warnings.simplefilter("ignore", NoAuthWarning)
        matches = sb.matches(competition_id=competition_id, season_id=season_id)
    return matches.sort_values(["match_week", "match_date", "match_id"]).reset_index(
        drop=True
    )


def normalize_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Cast object-dtype columns to nullable string for clean Parquet export."""
    cleaned = df.copy()
    for col in cleaned.columns:
        # Some ID columns mix int and comma-separated str (e.g. co-managers),
        # or contain only None; PyArrow requires a uniform type.
        if cleaned[col].dtype == object:
            cleaned[col] = cleaned[col].astype("string")
    return cleaned


def main() -> None:
    """Download matches, export to Parquet, and print summary checks."""
    matches = download_matches(COMPETITION_ID, SEASON_ID)
    matches = normalize_object_columns(matches)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(OUTPUT_PATH, index=False)

    unique_teams = pd.concat(
        [matches["home_team"], matches["away_team"]], ignore_index=True
    ).nunique()

    print(f"Fichier enregistré : {OUTPUT_PATH}")
    print(f"Nombre de matchs : {len(matches)}")
    print(f"Nombre de journées uniques : {matches['match_week'].nunique()}")
    print(f"Nombre d'équipes uniques : {unique_teams}")
    print(f"\nColonnes ({len(matches.columns)}) : {list(matches.columns)}")
    print("\n5 premières lignes :")
    print(matches.head(5).to_string())


if __name__ == "__main__":
    main()
