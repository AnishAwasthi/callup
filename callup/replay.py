"""Historical replay preparation; count fields are the count BEFORE each pitch."""

import numpy as np
import pandas as pd

FAMILIES = {
    **dict.fromkeys(["FF", "FA", "SI", "FC"], "Fastball"),
    **dict.fromkeys(["SL", "ST", "CU", "KC", "SV", "CS"], "Breaking ball"),
    **dict.fromkeys(["CH", "FS", "FO", "SC"], "Offspeed"),
}
CHOICES = ("Fastball", "Breaking ball", "Offspeed")
KEY = ["game_pk", "at_bat_number", "pitch_number"]
CONTACT = {"hit_into_play", "foul", "foul_tip", "foul_bunt", "bunt_foul_tip", "foul_pitchout"}
TAKE = {"ball", "blocked_ball", "called_strike", "hit_by_pitch", "pitchout", "intent_ball"}
MISS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt", "swinging_pitchout"}


def outcome(description):
    if description in CONTACT:
        return "Made contact"
    if description in MISS:
        return "Missed"
    if description in {"automatic_ball", "automatic_strike"}:
        return "Automatic count change (no pitch)"
    if description in TAKE:
        return "Took the pitch"
    return "Other event"


def historical_mix(history, target, minimum=20):
    """Conservatively exclude the entire featured game and all later games.

    Dates alone cannot reliably order doubleheaders, so same-day pitches are excluded.
    Unknown pitch families remain in the denominator, explicitly labeled Other.
    """
    prior = history.loc[
        (history.game_date < target["game_date"])
        & (history.pitcher == target["pitcher"])
        & (history.stand == target["stand"])
        & (history.balls == target["balls"])
        & (history.strikes == target["strikes"])
        & ~history.description.isin(["automatic_ball", "automatic_strike"])
    ].drop_duplicates(KEY)
    n = len(prior)
    families = prior.pitch_type.map(FAMILIES).fillna("Other")
    return {
        "n": n,
        "counts": {c: int(families.eq(c).sum()) for c in (*CHOICES, "Other")},
        "start": str(prior.game_date.min()) if n else None,
        "end": str(prior.game_date.max()) if n else None,
        "percent": {c: round(100 * families.eq(c).sum() / n, 1) for c in (*CHOICES, "Other")}
        if n >= minimum
        else None,
    }


def complete_at_bat(frame):
    """Reject partial exports and sequences that cannot be offered as three choices."""
    frame = frame.sort_values("pitch_number")
    if frame.empty:
        return False
    locations = frame[["plate_x", "plate_z", "sz_bot", "sz_top"]]
    return (
        len(frame) >= 3
        and frame.pitch_number.tolist() == list(range(1, len(frame) + 1))
        and frame.iloc[0].balls == 0
        and frame.iloc[0].strikes == 0
        and pd.notna(frame.iloc[-1].events)
        and frame.pitch_type.isin(FAMILIES).all()
        and frame.balls.isin(range(4)).all()
        and frame.strikes.isin(range(3)).all()
        and frame.iloc[:-1].events.isna().all()
        and frame.description.isin(CONTACT | MISS | TAKE).all()
        and frame[["game_pk", "at_bat_number", "batter", "pitcher", "stand", "game_date"]]
        .nunique(dropna=False)
        .eq(1)
        .all()
        and frame.stand.isin(["L", "R"]).all()
        and np.isfinite(locations.to_numpy(dtype=float)).all()
        and frame.sz_top.gt(frame.sz_bot).all()
    )
