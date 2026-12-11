"""Unit tests for tactical indicators on a small synthetic dataset."""

from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indicators.block1_pressing import compute_ppda  # noqa: E402
from src.indicators.block2_territory import compute_field_tilt  # noqa: E402
from src.indicators.block3_construction import compute_vertical_speed  # noqa: E402


def _make_synthetic_events() -> pd.DataFrame:
    """Create a 6-event toy match between TeamA and TeamB with known hand-calculated metrics."""
    return pd.DataFrame(
        [
            {
                # TeamA possession 1 (t=0s -> 10s), forward pass: +15 X units, X_start=40 (not final third)
                "team": "TeamA",
                "possession_team": "TeamA",
                "possession": 1,
                "period": 1,
                "minute": 0,
                "second": 0,
                "type": "Pass",
                "location": [40.0, 40.0],
                "pass_end_location": [55.0, 40.0],
                "pass_outcome": None,
                "pass_type": None,
            },
            {
                # TeamA possession 1 (t=10s), backward pass: max(0, 75-85)=0 X units, X_start=85 (final third)
                "team": "TeamA",
                "possession_team": "TeamA",
                "possession": 1,
                "period": 1,
                "minute": 0,
                "second": 10,
                "type": "Pass",
                "location": [85.0, 30.0],
                "pass_end_location": [75.0, 30.0],
                "pass_outcome": None,
                "pass_type": None,
            },
            {
                # TeamB pass in TeamA high pressing zone (X_opp=30 <= 72), not final third
                "team": "TeamB",
                "possession_team": "TeamB",
                "possession": 2,
                "period": 1,
                "minute": 0,
                "second": 15,
                "type": "Pass",
                "location": [30.0, 40.0],
                "pass_end_location": [50.0, 40.0],
                "pass_outcome": None,
                "pass_type": None,
            },
            {
                # TeamB pass in TeamA high pressing zone (X_opp=60 <= 72), not final third
                "team": "TeamB",
                "possession_team": "TeamB",
                "possession": 2,
                "period": 1,
                "minute": 0,
                "second": 20,
                "type": "Pass",
                "location": [60.0, 20.0],
                "pass_end_location": [85.0, 25.0],
                "pass_outcome": None,
                "pass_type": None,
            },
            {
                # TeamB pass outside TeamA high pressing zone (X_opp=90 > 72), in TeamB final third (X=90 > 80)
                "team": "TeamB",
                "possession_team": "TeamB",
                "possession": 2,
                "period": 1,
                "minute": 0,
                "second": 25,
                "type": "Pass",
                "location": [90.0, 40.0],
                "pass_end_location": [100.0, 40.0],
                "pass_outcome": None,
                "pass_type": None,
            },
            {
                # TeamA defensive action in high pressing zone (X=50 >= 48)
                "team": "TeamA",
                "possession_team": "TeamB",
                "possession": 2,
                "period": 1,
                "minute": 0,
                "second": 26,
                "type": "Interception",
                "location": [50.0, 40.0],
                "pass_end_location": None,
                "pass_outcome": None,
                "pass_type": None,
            },
        ]
    )


def test_compute_ppda_hand_calculated() -> None:
    """TeamA allows 2 opponent passes (X<=72) for 1 defensive action (X>=48) => PPDA = 2.0."""
    events = _make_synthetic_events()
    assert compute_ppda(events, "TeamA") == pytest.approx(2.0)


def test_compute_field_tilt_hand_calculated() -> None:
    """1 final-third pass for TeamA and 1 for TeamB => Field Tilt = 50.0 %."""
    events = _make_synthetic_events()
    assert compute_field_tilt(events, "TeamA") == pytest.approx(50.0)


def test_compute_vertical_speed_hand_calculated() -> None:
    """TeamA gains max(0, 15) + max(0, -10) = 15.0 units over 10.0 s => 1.5 units/s."""
    events = _make_synthetic_events()
    assert compute_vertical_speed(events, "TeamA") == pytest.approx(1.5)
