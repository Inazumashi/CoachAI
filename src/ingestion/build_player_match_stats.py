"""Build the player x match table `player_match_stats.parquet` (CoachAI Step 1.6).

Output: `data/processed/player_match_stats.parquet`, one row per player and per match
(all splits, demo included; the `split` column tells them apart). Inputs are read-only:
`data/raw/events/*.parquet`, `match_splits.parquet`, `all_matches.parquet`. Team names are
normalised in memory with `normalize_team_names` (nothing is written back to `data/raw/`).

Columns: match_id, competition_id, match_date, split, team, player, player_id, starter,
minute_in, minute_out, minutes_played, passes, passes_completed, progressive_passes,
progressive_passes_halfspace, ball_receipts, ball_receipts_halfspace, pressures, ball_losses,
quick_losses, shots, ref_statsbomb_xg_sum.

Rules
-----
* Only periods 1 and 2 are used (same scope as `shots.parquet`). Penalties are excluded from
  `shots` and `ref_statsbomb_xg_sum`; `ref_statsbomb_xg_sum` is a REFERENCE column (StatsBomb xG),
  never a model input.
* Identifiers (`player_id`, `substitution_replacement_id`, lineup `player.id`) are cast to int.
* Starters come from `Starting XI` events only (never from `Tactical Shift`). A substitute enters
  at the time of the `Substitution` event (`substitution_replacement_id`); the player leaving is
  `player_id` of the event.
* Sending-offs: `Second Yellow` and `Red Card` found in `foul_committed_card` and
  `bad_behaviour_card` (each column handled only if present). A sending-off counts only if the
  player is really on the pitch: he has an entry time, `t_card >= entry`, and he was not already
  substituted off (`t_card < t_substitution`). A card shown to a bench player is ignored.
* `minute_out = min(t_substitution, t_sending_off, match_end)`; `minutes_played = max(0,
  minute_out - minute_in)`.
* Continuous clock: the StatsBomb clock restarts at 45:00 in period 2, so first-half stoppage time
  would be lost. `duree_p1 = max(2700, last second of period 1)` and period-2 times are shifted by
  `duree_p1 - 2700`. The match end is the largest shifted time of period 2 (NEVER the last row of
  the file: rows are not in chronological order).
* `ball_receipts*`: successful receipts only (`ball_receipt_outcome` is not "Incomplete"; NaN means
  success). `ball_receipts_halfspace`: receipt location with y in [18, 30) or [50, 62).
* `progressive_passes*`: completed passes, rule of `docs/indicateurs.md` v1.2 (function
  `progressive_pass_mask` of `src/indicators/block4_zones.py`); `_halfspace` = end y in a half-space.
* `ball_losses`: same turnover definition as indicators #2 and #6 (`Dispossessed`, `Miscontrol`,
  failed pass, failed dribble). `quick_losses`: loss by the same player in the same period with
  `0 <= t_loss - t_last_successful_receipt < 5` (t = minute * 60 + second within the period).

Known limits (not handled)
--------------------------
* `Player Off` / `Player On` (temporary absences, e.g. injury treatment: 1 505 / 1 489 events over
  the 1 517 matches, 16 `Player Off` without a matching `Player On`, median 40 s, max 712 s) are
  ignored: minutes of those players are slightly overestimated.
* Time has a one-second resolution (`minute` and `second`); stoppage time is part of the clock but
  the real referee time is unknown. A substitute entering after the last recorded event keeps
  `minutes_played = 0`.
* A sending-off in the same second as a substitution of that player is treated as a substitution.
* A player with events (other than `Bad Behaviour`) but absent from the lineup and the
  substitutions (data gap) gets a row with `starter = False`, entry at his first event, and is
  reported by the verification. A bench player whose only event is a card shown from the bench
  (`Bad Behaviour`, 10 team-matches in the data) did not play and has no row.
* Extra time and shoot-outs (periods 3 to 5) are not covered (none in this dataset).
* Receipts and the half-space indicator #10 differ: here only successful receipts are counted,
  the indicator keeps every `Ball Receipt*` event.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.team_names import normalize_team_names  # noqa: E402
from src.indicators.block1_pressing import _turnover_mask  # noqa: E402
from src.indicators.block4_zones import (  # noqa: E402
    _extract_x,
    _extract_y,
    _in_half_spaces,
    progressive_pass_mask,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EVENTS_DIR = PROJECT_ROOT / "data" / "raw" / "events"
ALL_MATCHES_PATH = PROCESSED_DIR / "all_matches.parquet"
MATCH_SPLITS_PATH = PROCESSED_DIR / "match_splits.parquet"
SHOTS_PATH = PROCESSED_DIR / "shots.parquet"
SHOTS_REF_PATH = PROCESSED_DIR / "shots_reference.parquet"
OUTPUT_PATH = PROCESSED_DIR / "player_match_stats.parquet"

FIRST_PERIOD_SECONDS = 2700.0
QUICK_LOSS_SECONDS = 5.0
SENDING_OFF_LABELS = ("Second Yellow", "Red Card")
CARD_COLUMNS = ("foul_committed_card", "bad_behaviour_card")
RECEIPT_TYPES = ("Ball Receipt*", "Ball Receipt")
TOL = 1e-6

OPTIONAL_EVENT_COLUMNS = (
    "player_id",
    "player",
    "location",
    "pass_outcome",
    "pass_end_location",
    "dribble_outcome",
    "ball_receipt_outcome",
    "shot_type",
    "shot_statsbomb_xg",
    "substitution_replacement",
    "substitution_replacement_id",
    "tactics",
    "foul_committed_card",
    "bad_behaviour_card",
)

OUTPUT_COLUMNS = [
    "match_id",
    "competition_id",
    "match_date",
    "split",
    "team",
    "player",
    "player_id",
    "starter",
    "minute_in",
    "minute_out",
    "minutes_played",
    "passes",
    "passes_completed",
    "progressive_passes",
    "progressive_passes_halfspace",
    "ball_receipts",
    "ball_receipts_halfspace",
    "pressures",
    "ball_losses",
    "quick_losses",
    "shots",
    "ref_statsbomb_xg_sum",
]
COUNT_COLUMNS = [
    "passes",
    "passes_completed",
    "progressive_passes",
    "progressive_passes_halfspace",
    "ball_receipts",
    "ball_receipts_halfspace",
    "pressures",
    "ball_losses",
    "quick_losses",
    "shots",
]


# --------------------------------------------------------------------------------------
# Preparation of the events and of the match clock
# --------------------------------------------------------------------------------------
def prepare_events(events: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Return clean events (periods 1-2) with clock columns, plus `(duree_p1, duree_match)`.

    Adds `t` (seconds as stored: minute * 60 + second) and `t_clock` (continuous clock in
    seconds: period 2 shifted by `duree_p1 - 2700`). Missing optional columns are created as NaN.
    """
    df = normalize_team_names(events)
    for col in OPTIONAL_EVENT_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[df["period"].isin((1, 2))].copy()
    df["t"] = df["minute"].astype(float) * 60.0 + df["second"].astype(float)
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce")

    p1 = df.loc[df["period"] == 1, "t"]
    duree_p1 = max(FIRST_PERIOD_SECONDS, float(p1.max())) if len(p1) else FIRST_PERIOD_SECONDS
    offset2 = duree_p1 - FIRST_PERIOD_SECONDS
    df["t_clock"] = np.where(df["period"] == 2, df["t"] + offset2, df["t"])

    p2 = df.loc[df["period"] == 2, "t_clock"]
    duree_match = float(p2.max()) if len(p2) else duree_p1
    return df, duree_p1, duree_match


def _int_or_none(value: object) -> int | None:
    """Cast a StatsBomb identifier (int, float or str) to int, or None when missing."""
    try:
        if value is None or pd.isna(value):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def extract_starters(df: pd.DataFrame) -> dict[int, dict]:
    """Players of the `Starting XI` events: `{player_id: {team, player}}` (never Tactical Shift)."""
    starters: dict[int, dict] = {}
    for _, row in df[df["type"] == "Starting XI"].iterrows():
        tactics = row["tactics"]
        if not isinstance(tactics, dict):
            continue
        for item in list(tactics.get("lineup", [])):
            pid = _int_or_none(item.get("player", {}).get("id"))
            if pid is not None:
                starters[pid] = {"team": row["team"], "player": item["player"].get("name")}
    return starters


def extract_substitutions(df: pd.DataFrame) -> list[dict]:
    """Substitution events: `{team, t, out_id, out_name, in_id, in_name}` sorted by clock."""
    subs = []
    for _, row in df[df["type"] == "Substitution"].sort_values("t_clock").iterrows():
        out_id = _int_or_none(row["player_id"])
        in_id = _int_or_none(row["substitution_replacement_id"])
        if out_id is None or in_id is None:
            continue
        subs.append(
            {
                "team": row["team"],
                "t": float(row["t_clock"]),
                "out_id": out_id,
                "out_name": row["player"],
                "in_id": in_id,
                "in_name": row["substitution_replacement"],
            }
        )
    return subs


def extract_sendings_off(df: pd.DataFrame) -> dict[int, float]:
    """Earliest sending-off time (`Second Yellow` or `Red Card`) per player, in clock seconds."""
    out: dict[int, float] = {}
    for col in CARD_COLUMNS:
        if col not in df.columns:
            continue
        cards = df[df[col].isin(SENDING_OFF_LABELS) & df["player_id"].notna()]
        for pid, t in zip(cards["player_id"].astype(int), cards["t_clock"]):
            out[pid] = min(out.get(pid, np.inf), float(t))
    return out


def compute_roster(df: pd.DataFrame, duree_match: float) -> pd.DataFrame:
    """One row per player of the match: team, name, starter, entry/exit seconds, sending-off.

    Columns: player_id, team, player, starter, t_in, t_out, t_sending_off (NaN if none counted).
    """
    starters = extract_starters(df)
    subs = extract_substitutions(df)
    cards = extract_sendings_off(df)

    roster: dict[int, dict] = {}
    for pid, info in starters.items():
        roster[pid] = {"team": info["team"], "player": info["player"], "starter": True, "t_in": 0.0}
    t_sub_out: dict[int, float] = {}
    for sub in subs:
        t_sub_out.setdefault(sub["out_id"], sub["t"])
        if sub["out_id"] not in roster:  # data gap: leaving player absent from the lineup
            roster[sub["out_id"]] = {
                "team": sub["team"], "player": sub["out_name"], "starter": False, "t_in": 0.0,
                "anomaly": True,
            }
        roster.setdefault(
            sub["in_id"],
            {"team": sub["team"], "player": sub["in_name"], "starter": False, "t_in": sub["t"]},
        )

    # players with events but absent from lineup and substitutions (reported by the checks)
    names = df.dropna(subset=["player_id"]).groupby("player_id")["player"].first()
    teams = df.dropna(subset=["player_id"]).groupby("player_id")["team"].first()
    first_t = df.dropna(subset=["player_id"]).groupby("player_id")["t_clock"].min()
    # a bench player who only appears in `Bad Behaviour` events (card shown from the bench) did
    # not play: no row for him; every other unlisted player is added and reported
    playing = df[df["type"] != "Bad Behaviour"]
    for pid in playing["player_id"].dropna().astype(int).unique():
        if pid not in roster:
            roster[pid] = {
                "team": teams[pid], "player": names[pid], "starter": False,
                "t_in": float(first_t[pid]), "anomaly": True,
            }

    rows = []
    for pid, info in roster.items():
        t_in = info["t_in"]
        t_sub = t_sub_out.get(pid, np.nan)
        t_card = cards.get(pid, np.nan)
        # guard: a sending-off only counts for a player really on the pitch
        if not np.isnan(t_card):
            on_pitch = t_card >= t_in and (np.isnan(t_sub) or t_card < t_sub)
            if not on_pitch:
                t_card = np.nan
        t_out = float(np.nanmin([t_sub, t_card, duree_match]))
        rows.append(
            {
                "player_id": pid,
                "team": info["team"],
                "player": info["player"],
                "starter": bool(info["starter"]),
                "t_in": float(t_in),
                "t_out": t_out,
                "t_sending_off": t_card,
                "anomaly": bool(info.get("anomaly", False)),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Counting statistics
# --------------------------------------------------------------------------------------
def compute_player_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per-player counts of the match, indexed by `player_id` (int)."""
    ev = df[df["player_id"].notna()].copy()
    ev["player_id"] = ev["player_id"].astype(int)
    idx = pd.Index(sorted(ev["player_id"].unique()), name="player_id")
    out = pd.DataFrame(index=idx, columns=COUNT_COLUMNS + ["ref_statsbomb_xg_sum"], dtype=float)

    def count(mask: pd.Series) -> pd.Series:
        return ev.loc[mask].groupby("player_id").size().reindex(idx, fill_value=0)

    is_pass = ev["type"] == "Pass"
    completed = is_pass & ev["pass_outcome"].isna()
    out["passes"] = count(is_pass)
    out["passes_completed"] = count(completed)

    comp = ev[completed]
    xs = _extract_x(comp["location"])
    xe = _extract_x(comp["pass_end_location"])
    ye = _extract_y(comp["pass_end_location"])
    valid = xs.notna() & xe.notna() & ye.notna()
    prog = pd.Series(False, index=ev.index)
    prog_hs = pd.Series(False, index=ev.index)
    if valid.any():
        is_prog = progressive_pass_mask(xs[valid], xe[valid], ye[valid])
        prog.loc[is_prog.index[is_prog]] = True
        in_hs = _in_half_spaces(ye[valid][is_prog])
        prog_hs.loc[in_hs.index[in_hs]] = True
    out["progressive_passes"] = count(prog)
    out["progressive_passes_halfspace"] = count(prog_hs)

    receipts = ev["type"].isin(RECEIPT_TYPES) & ~(ev["ball_receipt_outcome"] == "Incomplete")
    rec_y = _extract_y(ev["location"])
    out["ball_receipts"] = count(receipts)
    out["ball_receipts_halfspace"] = count(receipts & _in_half_spaces(rec_y.fillna(-1.0)))
    out["pressures"] = count(ev["type"] == "Pressure")

    loss = _turnover_mask(ev)
    out["ball_losses"] = count(loss)
    out["quick_losses"] = count_quick_losses(ev, receipts, loss, idx)

    shots = (ev["type"] == "Shot") & (ev["shot_type"] != "Penalty")
    out["shots"] = count(shots)
    xg = ev.loc[shots].groupby("player_id")["shot_statsbomb_xg"].sum(min_count=1)
    out["ref_statsbomb_xg_sum"] = xg.reindex(idx).fillna(0.0)
    return out


def count_quick_losses(
    ev: pd.DataFrame, receipts: pd.Series, loss: pd.Series, idx: pd.Index
) -> pd.Series:
    """Losses with `0 <= t_loss - t_last_successful_receipt < 5` (same player, same period)."""
    losses = ev.loc[loss, ["player_id", "period", "t"]].reset_index(drop=True)
    rec = ev.loc[receipts, ["player_id", "period", "t"]].rename(columns={"t": "t_rec"})
    if losses.empty or rec.empty:
        return pd.Series(0, index=idx)
    losses = losses.sort_values("t")
    rec = rec.sort_values("t_rec")
    merged = pd.merge_asof(
        losses, rec, left_on="t", right_on="t_rec", by=["player_id", "period"],
        direction="backward", allow_exact_matches=True,
    )
    gap = merged["t"] - merged["t_rec"]
    quick = merged[(gap >= 0.0) & (gap < QUICK_LOSS_SECONDS)]
    return quick.groupby("player_id").size().reindex(idx, fill_value=0)


# --------------------------------------------------------------------------------------
# One match, then the whole table
# --------------------------------------------------------------------------------------
def build_match_rows(events: pd.DataFrame, match_info: dict) -> tuple[pd.DataFrame, dict]:
    """Build the rows of one match and a small summary used by the verification."""
    df, duree_p1, duree_match = prepare_events(events)
    roster = compute_roster(df, duree_match)
    counts = compute_player_counts(df)

    table = roster.merge(counts, left_on="player_id", right_index=True, how="left")
    for col in COUNT_COLUMNS:
        table[col] = table[col].fillna(0).astype(int)
    table["ref_statsbomb_xg_sum"] = table["ref_statsbomb_xg_sum"].fillna(0.0)
    table["minute_in"] = table["t_in"] / 60.0
    table["minute_out"] = table["t_out"] / 60.0
    table["minutes_played"] = (table["minute_out"] - table["minute_in"]).clip(lower=0.0)
    for key in ("match_id", "competition_id", "match_date", "split"):
        table[key] = match_info[key]
    table["player_id"] = table["player_id"].astype("int64")

    missing = sorted(roster.loc[roster["anomaly"], "player_id"].astype(int).tolist())
    sendings_off = {
        team: sorted((g["t_sending_off"].dropna() / 60.0).tolist())
        for team, g in table.groupby("team")
    }
    summary = {
        "match_id": match_info["match_id"],
        "duree_p1_s": duree_p1,
        "duree_match_s": duree_match,
        "sendings_off_min": sendings_off,
        "players_not_in_roster": missing,
    }
    return table[OUTPUT_COLUMNS], summary


def build_player_match_stats() -> tuple[pd.DataFrame, list[dict]]:
    """Build the full table for the 1 517 matches and the per-match summaries."""
    splits = pd.read_parquet(MATCH_SPLITS_PATH)
    meta = splits[["match_id", "competition_id", "match_date", "split"]].copy()
    meta["match_date"] = pd.to_datetime(meta["match_date"]).dt.date.astype(str)
    frames: list[pd.DataFrame] = []
    summaries: list[dict] = []
    for info in tqdm(meta.sort_values("match_id").to_dict("records"), desc="player_match_stats"):
        path = EVENTS_DIR / f"events_{info['match_id']}.parquet"
        rows, summary = build_match_rows(pd.read_parquet(path), info)
        frames.append(rows)
        summaries.append(summary)
    table = pd.concat(frames, ignore_index=True)
    table["match_date"] = pd.to_datetime(table["match_date"])
    return table[OUTPUT_COLUMNS], summaries


# --------------------------------------------------------------------------------------
# Verifications
# --------------------------------------------------------------------------------------
def minutes_invariant_gaps(table: pd.DataFrame, summaries: list[dict]) -> pd.DataFrame:
    """Gaps of `sum(minutes_played) == 11 * duree - sum(duree - t_sending_off)` per match and team.

    Returns the rows where the absolute gap exceeds `TOL` minutes (empty when all hold).
    """
    durations = {s["match_id"]: s["duree_match_s"] / 60.0 for s in summaries}
    off = {s["match_id"]: s["sendings_off_min"] for s in summaries}
    played = table.groupby(["match_id", "team"])["minutes_played"].sum()
    rows = []
    for (match_id, team), total in played.items():
        duree = durations[match_id]
        expected = 11.0 * duree - sum(duree - t for t in off[match_id].get(team, []))
        if abs(total - expected) > TOL:
            rows.append(
                {"match_id": match_id, "team": team, "played": total, "expected": expected,
                 "gap": total - expected}
            )
    return pd.DataFrame(rows, columns=["match_id", "team", "played", "expected", "gap"])


def run_verifications(table: pd.DataFrame, summaries: list[dict]) -> bool:
    """Print the four verifications of Step 1.6 and return True if every hard check holds."""
    ok = True
    print("\n=== Vérifications player_match_stats ===")

    # (1) rows and teams per league
    teams = table.groupby("competition_id")["team"].nunique()
    print(f"(1) lignes : {len(table):,} ; matchs : {table['match_id'].nunique():,}")
    print(f"    équipes uniques par ligue : {teams.to_dict()} ; total : {table['team'].nunique()}")
    if not (teams == 20).all() or table["team"].nunique() != 80:
        ok = False
        print("    ECHEC : 20 équipes par ligue / 80 au total attendues")

    # (2) 11 to 14 players per team and match
    per_team = table.groupby(["match_id", "team"]).size()
    exceptions = per_team[(per_team < 11) | (per_team > 14)]
    print(f"(2) joueurs par équipe et par match : min {per_team.min()}, max {per_team.max()} ; "
          f"exceptions hors [11, 14] : {len(exceptions)}")
    for (match_id, team), n in exceptions.head(15).items():
        print(f"    match {match_id} {team}: {n} joueurs")
    not_in_roster = [(s["match_id"], s["players_not_in_roster"]) for s in summaries
                     if s["players_not_in_roster"]]
    print(f"    matchs avec joueurs hors composition/remplacements : {len(not_in_roster)}")

    # (3) minutes
    gaps = minutes_invariant_gaps(table, summaries)
    n_off = sum(len(v) for s in summaries for v in s["sendings_off_min"].values())
    print(f"(3) invariant des minutes (11 x durée - temps manquant des expulsés) : "
          f"{len(gaps)} écart(s) sur {table.groupby(['match_id', 'team']).ngroups} équipes-matchs ; "
          f"{n_off} expulsions prises en compte")
    if len(gaps):
        ok = False
        print(gaps.head(15).to_string(index=False))
    if (table["minutes_played"] < 0).any():
        ok = False
        print("    ECHEC : minutes_played négatif")

    # (4) shots and xG against shots tables
    shots = pd.read_parquet(SHOTS_PATH)[["shot_id", "match_id", "team"]]
    ref = pd.read_parquet(SHOTS_REF_PATH)[["shot_id", "ref_statsbomb_xg"]]
    ref_shots = shots.merge(ref, on="shot_id", how="left")
    exp = ref_shots.groupby(["match_id", "team"]).agg(
        shots=("shot_id", "size"), xg=("ref_statsbomb_xg", "sum")
    )
    got = table.groupby(["match_id", "team"]).agg(
        shots=("shots", "sum"), xg=("ref_statsbomb_xg_sum", "sum")
    )
    cmp = exp.join(got, how="outer", lsuffix="_ref", rsuffix="_pms").fillna(0.0)
    bad_shots = cmp[(cmp["shots_ref"] - cmp["shots_pms"]).abs() > TOL]
    bad_xg = cmp[(cmp["xg_ref"] - cmp["xg_pms"]).abs() > TOL]
    print(f"(4) tirs : {int(got['shots'].sum()):,} (shots.parquet : {len(shots):,}) ; "
          f"écarts tirs : {len(bad_shots)} ; écarts xG (> {TOL}) : {len(bad_xg)} ; "
          f"somme xG : {got['xg'].sum():.4f} vs {exp['xg'].sum():.4f}")
    if len(bad_shots) or len(bad_xg):
        ok = False
        print(cmp[(cmp["shots_ref"] != cmp["shots_pms"]) | ((cmp["xg_ref"] - cmp["xg_pms"]).abs() > TOL)]
              .head(10).to_string())
    print("Résultat :", "OK" if ok else "ECHEC")
    return ok


def main() -> None:
    table, summaries = build_player_match_stats()
    ok = run_verifications(table, summaries)
    if not ok:
        raise SystemExit("Vérifications en échec : le fichier n'est pas écrit.")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nÉcrit : {OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()} ({len(table):,} lignes)")


if __name__ == "__main__":
    main()
