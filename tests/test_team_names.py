"""Tests for team name normalization across Ligue 1 event files."""

from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.team_names import TEAM_NAME_MAP, normalize_team_names  # noqa: E402

ALL_MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "all_matches.parquet"
EVENTS_DIR = PROJECT_ROOT / "data" / "raw" / "events"


def test_normalize_team_names_toy() -> None:
    """Verify mapping applies to existing team columns without mutating input."""
    df = pd.DataFrame(
        {
            "team": ["Marseille", "Caen", "OGC Nice"],
            "possession_team": ["Caen", "Marseille", "OGC Nice"],
        }
    )
    res = normalize_team_names(df)

    assert res["team"].tolist() == [
        "Olympique de Marseille",
        "Stade Malherbe Caen",
        "OGC Nice",
    ]
    assert res["possession_team"].tolist() == [
        "Stade Malherbe Caen",
        "Olympique de Marseille",
        "OGC Nice",
    ]
    # Original DataFrame must remain untouched
    assert df["team"].tolist() == ["Marseille", "Caen", "OGC Nice"]


@pytest.mark.skipif(
    not ALL_MATCHES_PATH.exists() or not EVENTS_DIR.exists(),
    reason="données locales absentes",
)
def test_ligue1_team_names_aligned_after_normalization() -> None:
    """After normalization, all 377 Ligue 1 matches only contain canonical team names (20 unique)."""
    all_matches = pd.read_parquet(ALL_MATCHES_PATH)
    l1 = all_matches[all_matches["competition_id"] == 7]
    canonical_teams = set(l1["home_team"]).union(set(l1["away_team"]))
    assert len(canonical_teams) == 20

    seen_teams: set[str] = set()
    affected_matches = 0
    for mid in l1["match_id"]:
        ev_raw = pd.read_parquet(
            EVENTS_DIR / f"events_{int(mid)}.parquet",
            columns=["team", "possession_team"],
        )
        raw_names = set(ev_raw["team"].dropna().unique())
        if raw_names & set(TEAM_NAME_MAP.keys()):
            affected_matches += 1

        ev_norm = normalize_team_names(ev_raw)
        norm_names = set(ev_norm["team"].dropna().unique())
        assert norm_names.issubset(canonical_teams), f"Nom non normalisé dans match {mid}: {norm_names - canonical_teams}"
        norm_poss = set(ev_norm["possession_team"].dropna().unique())
        assert norm_poss.issubset(canonical_teams), f"possession_team non normalisé dans match {mid}: {norm_poss - canonical_teams}"
        seen_teams |= norm_names

    assert affected_matches == 20
    assert seen_teams == canonical_teams
    assert len(seen_teams) == 20
