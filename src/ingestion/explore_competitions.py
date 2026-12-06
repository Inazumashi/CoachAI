"""Explore StatsBomb Open Data competitions and highlight the 4 target 2015/2016 leagues."""

import warnings

import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

TARGET_COMPETITIONS = {
    "La Liga",
    "Premier League",
    "Serie A",
    "Ligue 1",
}
TARGET_SEASON = "2015/2016"
DISPLAY_COLUMNS = [
    "competition_name",
    "season_name",
    "competition_id",
    "season_id",
]


def load_competitions() -> pd.DataFrame:
    """Fetch available StatsBomb Open Data competitions without auth noise."""
    with warnings.catch_warnings():
        # Open Data requires no login; hide the informational warning.
        warnings.simplefilter("ignore", NoAuthWarning)
        competitions = sb.competitions()
    return (
        competitions[DISPLAY_COLUMNS]
        .sort_values(["competition_name", "season_name"])
        .reset_index(drop=True)
    )


def filter_target_competitions(competitions: pd.DataFrame) -> pd.DataFrame:
    """Return only the four target leagues for the 2015/2016 season."""
    mask = (
        competitions["competition_name"].isin(TARGET_COMPETITIONS)
        & (competitions["season_name"] == TARGET_SEASON)
    )
    return competitions.loc[mask].reset_index(drop=True)


def main() -> None:
    """Print all competitions and highlight the four 2015/2016 target leagues."""
    competitions = load_competitions()
    targets = filter_target_competitions(competitions)

    tagged = competitions.copy()
    is_target = (
        tagged["competition_name"].isin(TARGET_COMPETITIONS)
        & (tagged["season_name"] == TARGET_SEASON)
    )
    tagged["cible"] = is_target.map({True: "<-- CIBLE", False: ""})

    print(f"=== Toutes les compétitions StatsBomb Open Data ({len(tagged)} entrées) ===")
    print(tagged.to_string(index=False))

    print("\n=== Les 4 ligues cibles (saison 2015/2016) ===")
    print(targets.to_string(index=False))


if __name__ == "__main__":
    main()
