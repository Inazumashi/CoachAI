"""Audit script: classic PPDA vs PPDA including Pressure events, per team (La Liga 2015/16).

Usage (from the repository root):
    python -m src.indicators.audit_ppda
"""

from pathlib import Path
import sys

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indicators.block1_pressing import compute_ppda  # noqa: E402

MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "matches_laliga_1516.parquet"
EVENTS_DIR = PROJECT_ROOT / "data" / "raw" / "events"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ppda_audit.csv"
FOCUS_TEAMS = ("Barcelona", "Real Madrid", "Atlético Madrid", "Rayo Vallecano")


def main() -> None:
    matches = pd.read_parquet(MATCHES_PATH)
    rows: list[dict[str, object]] = []
    for _, match in tqdm(matches.iterrows(), total=len(matches), desc="Audit PPDA"):
        events = pd.read_parquet(EVENTS_DIR / f"events_{int(match['match_id'])}.parquet")
        for team in (str(match["home_team"]), str(match["away_team"])):
            rows.append(
                {
                    "match_id": int(match["match_id"]),
                    "team": team,
                    "ppda_classic": compute_ppda(events, team),
                    "ppda_with_pressures": compute_ppda(events, team, include_pressures=True),
                }
            )

    audit = pd.DataFrame(rows)
    audit.to_csv(OUTPUT_PATH, index=False)

    per_team = audit.groupby("team")[["ppda_classic", "ppda_with_pressures"]].mean()
    per_team["rank_classic"] = per_team["ppda_classic"].rank().astype(int)
    per_team["rank_with_pressures"] = per_team["ppda_with_pressures"].rank().astype(int)
    per_team = per_team.sort_values("ppda_classic").round(2)

    print("\n=== PPDA moyen par équipe (rang 1 = pressing le plus intense) ===")
    print(per_team.to_string())
    print("\n=== Équipes de référence ===")
    print(per_team.loc[[t for t in FOCUS_TEAMS if t in per_team.index]].to_string())
    print(f"\nDétail enregistré : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
