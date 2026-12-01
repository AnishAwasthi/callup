"""Run the frozen Issue #21 analysis and export forecasts, metrics and pitch mix."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from callup.ingest import derive_levels, game_dates
from callup.statsapi import StatsAPI
from callup.strikeout import (
    PITCH_COLUMNS,
    attach_outcome,
    classify_pitches,
    evaluate,
    exposure,
    forecast,
    make_predictors,
    pitch_features,
    pitch_mix,
    season_lines,
)

ROOT = Path(__file__).resolve().parents[1]


def load_aaa(season, shared, raw, api):
    archive = shared / f"aaa_{season}.csv.gz"
    if archive.is_file():
        return pd.read_csv(archive, usecols=PITCH_COLUMNS)
    dates = game_dates(api, season, "AAA")
    paths = [raw / "AAA" / f"{day}.csv.gz" for day in dates]
    missing = [path for path in paths if not path.is_file()]
    if not dates or missing:
        raise FileNotFoundError(
            f"Missing {season} AAA Statcast input: {archive} or complete daily Baseball Savant "
            f"archive ({len(missing)}/{len(dates)} dates missing: "
            f"{', '.join(path.stem for path in missing[:5])})"
        )
    levels = api.team_level_candidates(season)
    frames = []
    for path in paths:
        day = pd.read_csv(path, usecols=[*PITCH_COLUMNS, "home_team", "away_team"])
        frames.append(day.loc[derive_levels(day, levels).eq("AAA").fillna(False), PITCH_COLUMNS])
    data = pd.concat(frames, ignore_index=True)
    if data.empty:
        raise ValueError(f"No verified AAA pitches in the {season} daily archive")
    return data


def batting(api, level, season):
    return season_lines(api.season_stats(season, level, "hitting"), season)


def verify_closed_season(api, season):
    response = api.get(
        "schedule", sportId=1, startDate=f"{season}-01-01", endDate=f"{season}-12-31",
        gameType="R",
    )
    games = [game for day in response.get("dates", []) for game in day["games"]]
    scheduled = [
        g for g in games if g["status"]["detailedState"] not in {"Cancelled", "Canceled", "Postponed"}
    ]
    finals = [g for g in scheduled if g["status"]["abstractGameState"] == "Final"]
    if len(finals) != len(scheduled) or not any(g["officialDate"] >= f"{season}-09-20" for g in finals):
        raise ValueError(f"MLB regular season {season} has no complete schedule")
    return len(finals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preliminary", action="store_true", help="Use 2024 AAA → 2025 MLB as development evaluation")
    parser.add_argument("--offline", action="store_true", help="Require existing local Stats API cache")
    parser.add_argument("--shared", type=Path, default=ROOT / "data/shared/pitches")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    holdout = 2024 if args.preliminary else 2025
    out = args.output or ROOT / "data/processed" / f"strikeout-{holdout + 1}"
    out.mkdir(parents=True, exist_ok=True)
    api = StatsAPI(ROOT / "data/cache/strikeout", offline=args.offline)
    archive_api = StatsAPI(ROOT / "data/cache", offline=args.offline)
    pools, mix, pitch_coverage = {}, [], {}
    # Include the cutoff season as history, which is also the last training outcome.
    history = pd.concat([batting(api, "MLB", year) for year in range(1990, holdout + 1)])
    for season in range(2023, holdout + 1):
        aaa = batting(api, "AAA", season)
        tagged = classify_pitches(load_aaa(season, args.shared, args.raw, archive_api), season)
        pitch_coverage[season] = {
            "aaa_pitch_rows": len(tagged), "aaa_games_observed": int(tagged["game_pk"].nunique()),
            "aaa_dates_observed": int(tagged["game_date"].nunique()),
            "aaa_batters_observed": int(tagged["player_id"].nunique()),
        }
        pools[season] = make_predictors(aaa, pitch_features(tagged), history, season)
        mix.append(pitch_mix(tagged, "AAA"))
        mlb = pd.read_csv(args.shared / f"mlb_{season}.csv.gz", usecols=PITCH_COLUMNS)
        mix.append(pitch_mix(classify_pitches(mlb, season), "MLB"))
    pd.concat(mix, ignore_index=True).to_csv(out / "pitch_mix.csv", index=False)
    train = pd.concat([attach_outcome(pools[year], history) for year in range(2023, holdout)])
    train.to_csv(out / "training.csv", index=False)
    predictions, development = forecast(train, pools[holdout])
    predictions.to_csv(out / "forecasts_before_scoring.csv", index=False)
    (out / "development.json").write_text(json.dumps(development, indent=2) + "\n")

    # The holdout batting endpoint is opened only after all four forecasts are fixed.
    schedule_games = verify_closed_season(api, holdout + 1)
    scored = attach_outcome(predictions, batting(api, "MLB", holdout + 1))
    scored.to_csv(out / "holdout.csv", index=False)
    counts = {
        str(year): {
            "pool": len(frame), "positive_mlb_pa": int(frame["reached_mlb"].sum()),
            "unique_positive_mlb_pa": int(frame.loc[frame["reached_mlb"], "player_id"].nunique()),
            "exposure": exposure(frame),
        }
        for year, frame in [*train.groupby("season"), (holdout, scored)]
    }
    report = {
        "preliminary": args.preliminary, "holdout_season": holdout + 1,
        "final_schedule_games": schedule_games, "counts": counts, "development": development,
        "pitch_archive_coverage": pitch_coverage,
        "training_unique_players": int(train.loc[train["reached_mlb"], "player_id"].nunique()),
        **evaluate(scored, development["primary_pitch_model"]),
    }
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved analysis to {out}")


if __name__ == "__main__":
    main()
