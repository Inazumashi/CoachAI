"""Hand-calculated tests for the indicators modified in spec v1.1 / v1.2."""

from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indicators.block1_pressing import compute_counterpress, compute_ppda  # noqa: E402
from src.indicators.block2_territory import (  # noqa: E402
    compute_loss_height,
    compute_recovery_height,
)
from src.indicators.block4_zones import compute_half_space_progression_pct  # noqa: E402

COLUMNS = [
    "team", "type", "period", "minute", "second", "location", "pass_end_location",
    "pass_outcome", "dribble_outcome", "ball_recovery_recovery_failure",
    "interception_outcome", "pass_type",
]


def _events(rows: list[dict]) -> pd.DataFrame:
    """Build an events table; missing columns are filled with None."""
    df = pd.DataFrame(rows)
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df


def _turnover_events() -> pd.DataFrame:
    """TeamA: 4 turnovers (x = 40, 60, 80, 100), 2 of them counter-pressed within 5 s."""
    return _events(
        [
            # 1. failed pass at t=10, Pressure at t=13 -> counter-pressed
            {"team": "TeamA", "type": "Pass", "period": 1, "minute": 0, "second": 10,
             "location": [40.0, 40.0], "pass_outcome": "Incomplete"},
            {"team": "TeamA", "type": "Pressure", "period": 1, "minute": 0, "second": 13,
             "location": [45.0, 40.0]},
            # 2. failed dribble at t=100, nothing afterwards -> not counter-pressed
            {"team": "TeamA", "type": "Dribble", "period": 1, "minute": 1, "second": 40,
             "location": [60.0, 40.0], "dribble_outcome": "Incomplete"},
            # 3. Dispossessed at t=200, Ball Recovery 6 s later (> 5 s) -> not counter-pressed
            {"team": "TeamA", "type": "Dispossessed", "period": 1, "minute": 3, "second": 20,
             "location": [80.0, 40.0]},
            {"team": "TeamA", "type": "Ball Recovery", "period": 1, "minute": 3, "second": 26,
             "location": [75.0, 40.0]},
            # 4. Miscontrol at t=300, Ball Recovery 4 s later -> counter-pressed
            {"team": "TeamA", "type": "Miscontrol", "period": 1, "minute": 5, "second": 0,
             "location": [100.0, 40.0]},
            {"team": "TeamA", "type": "Ball Recovery", "period": 1, "minute": 5, "second": 4,
             "location": [95.0, 40.0]},
            # Not turnovers: a completed pass, and an opponent Pressure right after a loss
            {"team": "TeamA", "type": "Pass", "period": 1, "minute": 7, "second": 0,
             "location": [10.0, 40.0], "pass_outcome": None},
            {"team": "TeamB", "type": "Pressure", "period": 1, "minute": 1, "second": 41,
             "location": [60.0, 40.0]},
        ]
    )


def test_counterpress_counts_failed_passes_and_dribbles() -> None:
    """4 turnovers, 2 reacted to within 5 s => 50 %."""
    assert compute_counterpress(_turnover_events(), "TeamA") == pytest.approx(50.0)


def test_loss_height_uses_all_turnover_types() -> None:
    """Turnover x = 40, 60, 80, 100 => mean 70. The completed pass at x=10 is ignored."""
    assert compute_loss_height(_turnover_events(), "TeamA") == pytest.approx(70.0)


def test_recovery_height_excludes_failed_recoveries_and_lost_interceptions() -> None:
    events = _events(
        [
            {"team": "TeamA", "type": "Ball Recovery", "location": [30.0, 40.0]},
            {"team": "TeamA", "type": "Ball Recovery", "location": [100.0, 40.0],
             "ball_recovery_recovery_failure": True},
            {"team": "TeamA", "type": "Interception", "location": [50.0, 40.0],
             "interception_outcome": "Success In Play"},
            {"team": "TeamA", "type": "Interception", "location": [110.0, 40.0],
             "interception_outcome": "Lost In Play"},
        ]
    )
    assert compute_recovery_height(events, "TeamA") == pytest.approx(40.0)


def test_half_space_progression_box_rule_and_distance_rule() -> None:
    """4 progressive passes, 2 ending in a half-space => 50 %.

    The pass from x=103 to x=116 is progressive by the distance rule (+13 >= 10),
    even though it starts inside the penalty area.
    """
    def _pass(start, end, outcome=None):
        return {"team": "TeamA", "type": "Pass", "location": list(start),
                "pass_end_location": list(end), "pass_outcome": outcome}

    events = _events(
        [
            _pass((40, 40), (75, 25)),    # +35 from own half -> progressive, end y=25 (half-space)
            _pass((70, 40), (80, 40)),    # +10 < 15 -> not progressive
            _pass((65, 10), (85, 35)),    # +20 >= 15 -> progressive, end y=35 (axis)
            _pass((95, 40), (110, 55)),   # enters the box from outside -> progressive, y=55 (half-space)
            _pass((105, 40), (112, 25)),  # inside the box, +7 < 10 -> not progressive
            _pass((103, 40), (116, 35)),  # inside the box, +13 >= 10 -> progressive, y=35 (axis)
            _pass((40, 40), (80, 25), outcome="Incomplete"),  # failed -> ignored
        ]
    )
    assert compute_half_space_progression_pct(events, "TeamA") == pytest.approx(50.0)


def test_ppda_variant_with_pressures() -> None:
    """2 opponent passes in the zone; 1 defensive action => 2.0; adding 1 Pressure => 1.0."""
    events = _events(
        [
            {"team": "TeamB", "type": "Pass", "location": [30.0, 40.0]},
            {"team": "TeamB", "type": "Pass", "location": [60.0, 40.0]},
            {"team": "TeamA", "type": "Interception", "location": [50.0, 40.0]},
            {"team": "TeamA", "type": "Pressure", "location": [60.0, 40.0]},
        ]
    )
    assert compute_ppda(events, "TeamA") == pytest.approx(2.0)
    assert compute_ppda(events, "TeamA", include_pressures=True) == pytest.approx(1.0)
