"""Build basic Triple-A hitting features from the approved shared snapshot."""

from pathlib import Path

import pandas as pd

KEYS = ["player_id", "season"]
PITCH_COLUMNS = [
    "season", "game_pk", "at_bat_number", "pitch_number", "batter",
    "description", "events", "in_cohort",
]
CONTACT = {"hit_into_play", "foul", "foul_tip", "foul_bunt", "bunt_foul_tip", "foul_pitchout"}
SWING = CONTACT | {"swinging_strike", "swinging_strike_blocked", "missed_bunt", "swinging_pitchout"}
NO_PITCH = {"automatic_ball", "automatic_strike"}
COUNT_COLUMNS = ["pa", "strikeouts", "walks", "n_pitches", "n_swings", "n_contacts"]
OUTPUT_COLUMNS = [
    *KEYS, "pa", "k_pct", "bb_pct", "swing_rate", "contact_rate",
    "n_pitches", "n_swings", "n_contacts", "strikeouts", "walks", "pa_gap",
]


def build_features(roster: pd.DataFrame, pitches: pd.DataFrame) -> pd.DataFrame:
    """Return one feature row per study player-season."""
    cohort = pitches.loc[pitches["in_cohort"]].rename(columns={"batter": "player_id"})
    descriptions = cohort["description"]
    pitch_counts = (
        cohort.assign(
            eligible=descriptions.notna() & ~descriptions.isin(NO_PITCH),
            swing=descriptions.isin(SWING),
            contact=descriptions.isin(CONTACT),
        )
        .groupby(KEYS)
        .agg(n_pitches=("eligible", "sum"), n_swings=("swing", "sum"), n_contacts=("contact", "sum"))
    )

    completed = (
        cohort.loc[cohort["events"].notna() & cohort["events"].ne("truncated_pa")]
        .sort_values("pitch_number", kind="stable")
        .drop_duplicates(["season", "game_pk", "at_bat_number"], keep="last")
    )
    pa_counts = (
        completed.assign(
            strikeout=completed["events"].isin({"strikeout", "strikeout_double_play"}),
            walk=completed["events"].isin({"walk", "intent_walk"}),
        )
        .groupby(KEYS)
        .agg(pa=("events", "size"), strikeouts=("strikeout", "sum"), walks=("walk", "sum"))
        .reindex(pitch_counts.index, fill_value=0)
    )
    counts = pitch_counts.join(pa_counts)

    features = roster[[*KEYS, "aaa_pa"]].merge(counts, on=KEYS, how="left", validate="one_to_one")
    features[COUNT_COLUMNS] = features[COUNT_COLUMNS].astype("Int64")
    features["pa_gap"] = features["pa"] - features["aaa_pa"]
    for rate, numerator, denominator in (
        ("k_pct", "strikeouts", "pa"),
        ("bb_pct", "walks", "pa"),
        ("swing_rate", "n_swings", "n_pitches"),
        ("contact_rate", "n_contacts", "n_swings"),
    ):
        features[rate] = features[numerator] / features[denominator].replace(0, pd.NA)
    return features[OUTPUT_COLUMNS]


def main() -> None:
    shared = Path("data/shared")
    roster = pd.read_csv(shared / "processed/hitter_seasons.csv", usecols=[*KEYS, "aaa_pa"])
    pitches = pd.concat(
        [
            pd.read_csv(shared / "pitches" / f"aaa_{season}.csv.gz", usecols=PITCH_COLUMNS)
            for season in sorted(roster["season"].unique())
        ],
        ignore_index=True,
    )
    features = build_features(roster, pitches)
    output = Path("data/processed/features_basic.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)
    print(f"Saved {len(features)} player-seasons to {output}")


if __name__ == "__main__":
    main()
