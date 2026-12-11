"""Download matches and events for PL, Serie A, and Ligue 1 (2015/16) and merge with La Liga."""

import json
import os
from pathlib import Path
import time
import warnings

import pandas as pd
import pyarrow.parquet as pq
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LALIGA_MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "matches_laliga_1516.parquet"
ALL_MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "all_matches.parquet"
RAW_EVENTS_DIR = PROJECT_ROOT / "data" / "raw" / "events"

NEW_LEAGUES = [
    ("Premier League", 2, 27),
    ("Serie A", 12, 27),
    ("Ligue 1", 7, 27),
]

MAX_RETRIES = 3
RETRY_BASE_SECONDS = 1.5


def normalize_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Cast object-dtype columns to nullable string for clean Parquet export."""
    cleaned = df.copy()
    for col in cleaned.columns:
        if cleaned[col].dtype == object:
            cleaned[col] = cleaned[col].astype("string")
    return cleaned


def download_league_matches(competition_id: int, season_id: int) -> pd.DataFrame:
    """Fetch match metadata for a competition and season without auth noise."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoAuthWarning)
        matches = sb.matches(competition_id=competition_id, season_id=season_id)
    return normalize_object_columns(matches)


def fetch_match_events(match_id: int, max_retries: int = MAX_RETRIES) -> pd.DataFrame:
    """Download events for one match with exponential backoff retries."""
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", NoAuthWarning)
                return sb.events(match_id=match_id)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < max_retries:
                time.sleep(RETRY_BASE_SECONDS**attempt)
    assert last_error is not None
    raise last_error


def _safe_to_parquet(df: pd.DataFrame, target_path: Path) -> None:
    """Write a match DataFrame to Parquet atomically, normalizing mixed objects if needed."""
    tmp_path = target_path.with_suffix(".parquet.tmp")
    try:
        try:
            df.to_parquet(tmp_path, index=False)
        except Exception:
            cleaned = df.copy()
            for col in cleaned.columns:
                if cleaned[col].dtype == object:
                    cleaned[col] = cleaned[col].map(
                        lambda val: (
                            None
                            if val is None or (isinstance(val, float) and pd.isna(val))
                            else (
                                json.dumps(val, ensure_ascii=False)
                                if isinstance(val, (dict, list))
                                else str(val)
                            )
                        )
                    ).astype("string")
            cleaned.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def count_parquet_rows(path: Path) -> int:
    """Read only the Parquet footer metadata to get row count quickly."""
    return pq.read_metadata(path).num_rows


def main() -> None:
    """Download 3 new leagues, merge matches without duplicates, and download all events."""
    laliga_matches = normalize_object_columns(pd.read_parquet(LALIGA_MATCHES_PATH))
    league_frames = [laliga_matches]

    print("=== 1. Téléchargement des listes de matchs (3 ligues 2015/16) ===")
    for name, comp_id, season_id in NEW_LEAGUES:
        df_league = download_league_matches(comp_id, season_id)
        print(f"  - {name} ({comp_id}, {season_id}) : {len(df_league)} matchs")
        league_frames.append(df_league)

    all_matches = (
        pd.concat(league_frames, ignore_index=True)
        .drop_duplicates(subset=["match_id"], keep="first")
        .sort_values(["competition_id", "match_week", "match_date", "match_id"])
        .reset_index(drop=True)
    )
    all_matches = normalize_object_columns(all_matches)
    ALL_MATCHES_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_matches.to_parquet(ALL_MATCHES_PATH, index=False)
    print(f"\nFichier fusionné enregistré : {ALL_MATCHES_PATH} ({len(all_matches)} matchs uniques)")

    print("\n=== 2. Téléchargement des événements (avec reprise) ===")
    RAW_EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    match_ids = [int(mid) for mid in all_matches["match_id"].tolist()]

    created_count = 0
    skipped_count = 0
    failed_matches: list[tuple[int, str]] = []
    total_events = 0

    progress = tqdm(match_ids, desc="Téléchargement multi-ligues", unit="match")
    for match_id in progress:
        output_path = RAW_EVENTS_DIR / f"events_{match_id}.parquet"
        if output_path.exists() and output_path.stat().st_size > 0:
            skipped_count += 1
            total_events += count_parquet_rows(output_path)
            continue

        try:
            events = fetch_match_events(match_id)
            _safe_to_parquet(events, output_path)
            created_count += 1
            total_events += len(events)
        except Exception as exc:  # noqa: BLE001
            failed_matches.append((match_id, f"{type(exc).__name__}: {exc}"))

    print("\n=== Résumé final (4 ligues 2015/16) ===")
    print(f"Nombre total de matchs dans all_matches.parquet : {len(all_matches)}")
    print(f"Nouveaux matchs téléchargés : {created_count}")
    print(f"Matchs déjà présents (ignorés) : {skipped_count}")
    print(f"Nombre total d'événements : {total_events}")
    print(f"Matchs en échec : {len(failed_matches)}")
    if failed_matches:
        for match_id, err in failed_matches:
            print(f"  - match_id={match_id} : {err}")


if __name__ == "__main__":
    main()
