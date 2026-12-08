"""Download all La Liga 2015/16 match events from StatsBomb Open Data to Parquet."""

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
MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "matches_laliga_1516.parquet"
RAW_EVENTS_DIR = PROJECT_ROOT / "data" / "raw" / "events"
MAX_RETRIES = 3
RETRY_BASE_SECONDS = 1.5


def fetch_match_events(match_id: int, max_retries: int = MAX_RETRIES) -> pd.DataFrame:
    """Download events for one match with exponential backoff retries."""
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with warnings.catch_warnings():
                # Open Data requires no login; hide warning so tqdm output stays clean.
                warnings.simplefilter("ignore", NoAuthWarning)
                return sb.events(match_id=match_id)
        except Exception as exc:  # noqa: BLE001 - network/HTTP errors vary by backend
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
            # Fallback if a match contains mixed scalar/nested types in an object column.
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
    """Download all match events with resume support and print final summary."""
    matches = pd.read_parquet(MATCHES_PATH, columns=["match_id"])
    match_ids = [int(mid) for mid in matches["match_id"].tolist()]

    RAW_EVENTS_DIR.mkdir(parents=True, exist_ok=True)

    created_count = 0
    skipped_count = 0
    failed_matches: list[tuple[int, str]] = []
    total_events = 0

    progress = tqdm(match_ids, desc="Téléchargement des événements", unit="match")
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

    print("\n=== Résumé du téléchargement des événements ===")
    print(f"Matchs prévus : {len(match_ids)}")
    print(f"Fichiers créés lors de cette exécution : {created_count}")
    if skipped_count:
        print(f"Fichiers déjà présents (ignorés) : {skipped_count}")
    print(f"Nombre total d'événements téléchargés : {total_events}")
    print(f"Nombre de matchs en échec : {len(failed_matches)}")
    if failed_matches:
        print("Détail des échecs :")
        for match_id, err in failed_matches:
            print(f"  - match_id={match_id} : {err}")


if __name__ == "__main__":
    main()
