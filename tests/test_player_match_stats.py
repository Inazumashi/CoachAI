"""Tests for the player x match table (Step 1.6): synthetic matches and real-data invariants."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion import build_player_match_stats as pms  # noqa: E402

A_IDS = list(range(1, 12))
B_IDS = list(range(101, 112))
INFO = {"match_id": 1, "competition_id": 11, "match_date": "2016-01-01", "split": "train"}


def _lineup(ids: list[int]) -> dict:
    return {
        "formation": 442.0,
        "lineup": [
            {"player": {"id": i, "name": f"P{i}"}, "position": {"id": 1, "name": "X"},
             "jersey_number": i}
            for i in ids
        ],
    }


def ev(minute: int, second: int, period: int, type_: str, team: str = "A",
       pid: int | None = None, **extra) -> dict:
    row = {"minute": minute, "second": second, "period": period, "type": type_, "team": team,
           "player_id": float(pid) if pid is not None else np.nan,
           "player": f"P{pid}" if pid is not None else None}
    row.update(extra)
    return row


def base_events(extra: list[dict] | None = None, end: tuple[int, int, int] = (90, 0, 2)) -> pd.DataFrame:
    rows = [
        ev(0, 0, 1, "Starting XI", "A", tactics=_lineup(A_IDS)),
        ev(0, 0, 1, "Starting XI", "B", tactics=_lineup(B_IDS)),
        ev(0, 1, 1, "Tactical Shift", "A", tactics=_lineup(list(range(50, 61)))),
        ev(end[0], end[1], end[2], "Pass", "A", pid=1, pass_outcome=np.nan),
    ]
    rows += extra or []
    return pd.DataFrame(rows)


def build(events: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    return pms.build_match_rows(events, INFO)


def row(table: pd.DataFrame, pid: int) -> pd.Series:
    return table[table["player_id"] == pid].iloc[0]


def test_starters_come_from_starting_xi_not_tactical_shift() -> None:
    table, _ = build(base_events())
    assert set(table["player_id"]) == set(A_IDS) | set(B_IDS)
    assert table["starter"].all()
    assert (table["minutes_played"] == 90.0).all()


def test_substitution_entry_and_exit_with_integer_ids() -> None:
    sub = ev(60, 0, 2, "Substitution", "A", pid=2, substitution_replacement="P20",
             substitution_replacement_id=20.0)
    table, _ = build(base_events([sub]))
    out, entering = row(table, 2), row(table, 20)
    assert out["minute_out"] == 60.0 and out["minutes_played"] == 60.0
    assert not entering["starter"] and entering["minute_in"] == 60.0
    assert entering["minutes_played"] == 30.0
    assert table["player_id"].dtype == "int64"


def test_sending_off_counts_second_yellow_and_red_only() -> None:
    cards = [
        ev(30, 0, 1, "Foul Committed", "A", pid=3, foul_committed_card="Yellow Card"),
        ev(70, 0, 2, "Foul Committed", "A", pid=4, foul_committed_card="Second Yellow"),
        ev(80, 0, 2, "Bad Behaviour", "B", pid=105, bad_behaviour_card="Red Card"),
    ]
    table, summary = build(base_events(cards))
    assert row(table, 3)["minutes_played"] == 90.0  # simple yellow: still on the pitch
    assert row(table, 4)["minute_out"] == 70.0
    assert row(table, 105)["minute_out"] == 80.0
    assert pms.minutes_invariant_gaps(table, [summary]).empty


def test_bench_card_is_ignored_and_bench_player_has_no_row() -> None:
    cards = [ev(50, 0, 2, "Bad Behaviour", "A", pid=99, bad_behaviour_card="Red Card")]
    table, summary = build(base_events(cards))
    assert 99 not in set(table["player_id"])
    assert summary["players_not_in_roster"] == []
    assert pms.minutes_invariant_gaps(table, [summary]).empty


def test_card_after_substitution_is_ignored() -> None:
    sub = ev(60, 0, 2, "Substitution", "A", pid=2, substitution_replacement="P20",
             substitution_replacement_id=20.0)
    card = ev(85, 0, 2, "Bad Behaviour", "A", pid=2, bad_behaviour_card="Red Card")
    table, summary = build(base_events([sub, card]))
    assert row(table, 2)["minute_out"] == 60.0
    assert pms.minutes_invariant_gaps(table, [summary]).empty


def test_substitute_expelled_after_entering() -> None:
    sub = ev(60, 0, 2, "Substitution", "A", pid=2, substitution_replacement="P20",
             substitution_replacement_id=20.0)
    card = ev(75, 0, 2, "Foul Committed", "A", pid=20, foul_committed_card="Red Card")
    table, summary = build(base_events([sub, card]))
    assert row(table, 20)["minutes_played"] == 15.0
    assert pms.minutes_invariant_gaps(table, [summary]).empty


def test_missing_card_columns_are_handled() -> None:
    events = base_events()
    assert "foul_committed_card" not in events.columns
    table, _ = build(events)
    assert len(table) == 22


def test_continuous_clock_with_first_half_stoppage() -> None:
    # period 1 lasts 46:30; period 2 clock restarts at 45:00 -> must be shifted by 90 s
    extra = [
        ev(46, 30, 1, "Pass", "A", pid=1, pass_outcome=np.nan),
        ev(45, 0, 2, "Substitution", "A", pid=2, substitution_replacement="P20",
           substitution_replacement_id=20.0),
    ]
    events = base_events(extra, end=(90, 0, 2))
    df, duree_p1, duree_match = pms.prepare_events(events)
    assert duree_p1 == 2790.0
    assert duree_match == 5400.0 + 90.0
    table, summary = build(events)
    assert row(table, 20)["minute_in"] == pytest.approx(46.5)  # half-time substitute
    assert row(table, 1)["minutes_played"] == pytest.approx(91.5)
    assert pms.minutes_invariant_gaps(table, [summary]).empty


def test_match_end_ignores_row_order() -> None:
    events = base_events([ev(95, 12, 2, "Pass", "B", pid=101, pass_outcome=np.nan)])
    shuffled = events.sample(frac=1.0, random_state=3).reset_index(drop=True)
    assert pms.prepare_events(events)[2] == pms.prepare_events(shuffled)[2] == 95 * 60 + 12.0


def test_player_entering_at_the_last_second_has_zero_minutes_not_negative() -> None:
    sub = ev(90, 0, 2, "Substitution", "A", pid=2, substitution_replacement="P20",
             substitution_replacement_id=20.0)
    table, _ = build(base_events([sub]))
    assert row(table, 20)["minutes_played"] == 0.0
    assert (table["minutes_played"] >= 0).all()


def test_receipts_shots_and_passes_counts() -> None:
    extra = [
        ev(10, 0, 1, "Ball Receipt*", "A", pid=5, location=[50.0, 25.0], ball_receipt_outcome=np.nan),
        ev(11, 0, 1, "Ball Receipt*", "A", pid=5, location=[50.0, 10.0],
           ball_receipt_outcome="Incomplete"),
        ev(12, 0, 1, "Shot", "A", pid=5, shot_type="Open Play", shot_statsbomb_xg=0.25),
        ev(13, 0, 1, "Shot", "A", pid=5, shot_type="Penalty", shot_statsbomb_xg=0.76),
        ev(14, 0, 1, "Pass", "A", pid=5, location=[40.0, 40.0], pass_end_location=[80.0, 25.0],
           pass_outcome=np.nan),
        ev(15, 0, 1, "Pass", "A", pid=5, location=[40.0, 40.0], pass_end_location=[45.0, 40.0],
           pass_outcome="Incomplete"),
        ev(16, 0, 1, "Pressure", "A", pid=5),
        ev(17, 0, 3, "Shot", "A", pid=5, shot_type="Open Play", shot_statsbomb_xg=0.5),  # period 3
    ]
    table, _ = build(base_events(extra))
    r = row(table, 5)
    assert r["ball_receipts"] == 1 and r["ball_receipts_halfspace"] == 1
    assert r["shots"] == 1 and r["ref_statsbomb_xg_sum"] == pytest.approx(0.25)
    assert r["passes"] == 2 and r["passes_completed"] == 1
    assert r["progressive_passes"] == 1 and r["progressive_passes_halfspace"] == 1  # gain 40, y=25
    assert r["pressures"] == 1
    assert r["ball_losses"] == 1  # the failed pass


def test_quick_losses_same_player_same_period_under_five_seconds() -> None:
    extra = [
        ev(20, 0, 1, "Ball Receipt*", "A", pid=6, location=[50.0, 40.0]),
        ev(20, 3, 1, "Dispossessed", "A", pid=6),  # 3 s -> quick
        ev(20, 9, 1, "Miscontrol", "A", pid=6),  # 9 s after the receipt -> not quick
        ev(44, 58, 1, "Ball Receipt*", "A", pid=6, location=[50.0, 40.0]),
        ev(45, 1, 2, "Dispossessed", "A", pid=6),  # other period -> not quick
        ev(30, 0, 1, "Dispossessed", "A", pid=7),  # no receipt -> not quick
        ev(50, 0, 2, "Ball Receipt*", "A", pid=8, location=[50.0, 40.0]),
        ev(50, 4, 2, "Pass", "A", pid=8, pass_outcome="Out"),  # failed pass 4 s later -> quick
        ev(60, 0, 2, "Ball Receipt*", "A", pid=8, location=[50.0, 40.0]),
        ev(60, 5, 2, "Dispossessed", "A", pid=8),  # exactly 5 s -> not quick
    ]
    table, _ = build(base_events(extra))
    assert row(table, 6)["ball_losses"] == 3 and row(table, 6)["quick_losses"] == 1
    assert row(table, 7)["quick_losses"] == 0
    assert row(table, 8)["ball_losses"] == 2 and row(table, 8)["quick_losses"] == 1


def test_minutes_invariant_detects_a_broken_table() -> None:
    table, summary = build(base_events())
    broken = table.copy()
    broken.loc[broken.index[0], "minutes_played"] -= 1.0
    gaps = pms.minutes_invariant_gaps(broken, [summary])
    assert len(gaps) == 1 and gaps.iloc[0]["gap"] == pytest.approx(-1.0)


# ---- real data (skipped when the generated files are absent) ------------------------------
PMS_PATH = PROJECT_ROOT / "data" / "processed" / "player_match_stats.parquet"
EVENTS_DIR = PROJECT_ROOT / "data" / "raw" / "events"
needs_data = pytest.mark.skipif(
    not (PMS_PATH.exists() and EVENTS_DIR.exists() and any(EVENTS_DIR.glob("events_*.parquet"))),
    reason="player_match_stats.parquet or raw events missing (run the pipeline first)",
)


@needs_data
def test_real_table_shape_and_integrity() -> None:
    table = pd.read_parquet(PMS_PATH)
    assert list(table.columns) == pms.OUTPUT_COLUMNS
    assert table["match_id"].nunique() == 1517
    assert table["team"].nunique() == 80
    assert table.groupby("competition_id")["team"].nunique().eq(20).all()
    assert (table["minutes_played"] >= 0).all()
    assert not table.duplicated(["match_id", "player_id"]).any()
    assert table.groupby(["match_id", "team"])["starter"].sum().eq(11).all()
    per_team = table.groupby(["match_id", "team"]).size()
    assert per_team.between(11, 14).all()
    assert (table["quick_losses"] <= table["ball_losses"]).all()
    assert (table["progressive_passes_halfspace"] <= table["progressive_passes"]).all()
    assert (table["ball_receipts_halfspace"] <= table["ball_receipts"]).all()
    assert (table["passes_completed"] <= table["passes"]).all()


@needs_data
def test_real_minutes_invariant_on_sample_with_sendings_off() -> None:
    table = pd.read_parquet(PMS_PATH)
    splits = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "match_splits.parquet")
    rng = np.random.default_rng(7)
    ids = list(rng.choice(splits["match_id"].to_numpy(), size=60, replace=False))
    ids += [267533, 3900519, 3825657]  # Clásico, late card after substitution, bench card
    summaries = []
    for match_id in dict.fromkeys(int(i) for i in ids):
        info = splits[splits["match_id"] == match_id].iloc[0]
        events = pd.read_parquet(EVENTS_DIR / f"events_{match_id}.parquet")
        match_info = {"match_id": match_id, "competition_id": int(info["competition_id"]),
                      "match_date": str(info["match_date"])[:10], "split": info["split"]}
        _, summary = pms.build_match_rows(events, match_info)
        summaries.append(summary)
    sample = table[table["match_id"].isin([s["match_id"] for s in summaries])]
    assert pms.minutes_invariant_gaps(sample, summaries).empty


@needs_data
def test_real_table_matches_indicator_and_shots_tables() -> None:
    table = pd.read_parquet(PMS_PATH)
    shots = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "shots.parquet")
    ref = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "shots_reference.parquet")
    assert int(table["shots"].sum()) == len(shots)
    xg = shots[["shot_id"]].merge(ref[["shot_id", "ref_statsbomb_xg"]], on="shot_id")
    assert abs(table["ref_statsbomb_xg_sum"].sum() - xg["ref_statsbomb_xg"].sum()) < 1e-6

    ind = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "team_match_indicators_4ligues.parquet")
    team = table.groupby(["match_id", "team"])[["progressive_passes_halfspace", "progressive_passes"]].sum()
    pct = (100.0 * team["progressive_passes_halfspace"] / team["progressive_passes"].replace(0, np.nan))
    merged = ind.set_index(["match_id", "team"])["half_space_progression_pct"].to_frame().join(
        pct.rename("from_players"))
    assert np.allclose(merged["half_space_progression_pct"], merged["from_players"],
                       atol=1e-9, equal_nan=True)
