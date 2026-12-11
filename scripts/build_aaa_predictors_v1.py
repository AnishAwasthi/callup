#!/usr/bin/env python3
"""Build and audit the pre-cutoff AAA feature release from shared inputs and cached API data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from callup.aaa_predictors_v1 import (
    DESCRIPTIONS,
    DISCIPLINE,
    KEYS,
    PARK_MIN,
    PARK_PRIOR,
    age_features,
    contact_quality,
    discipline,
    load_pitches,
    merge_blocks,
    offense,
    park_context,
    parse_birthdates,
    terminal_events,
    venue_audit,
)
from callup.contract import load
from callup.full_cohort_context_v3 import FIXED_WEIGHTS
from callup.ridge_ablation import BATTED_COLUMNS, join_features
from scripts import build_batted_features as azra
from scripts.audit_woba import digest
from scripts.fetch_aaa_context_v1 import CACHE, ROOT, read_sources
from scripts.ridge_batted_ablation import build_features

VERSION = "aaa_predictors_v1"
OUTPUT = ROOT / "data/processed" / VERSION
UNAVAILABLE = {
    "barrel_rate": "The shared extract omits launch_speed_angle. Official barrel classifications are unavailable.",
    "solid_contact_rate": "The shared extract omits launch_speed_angle. Official solid-contact classifications are unavailable.",
    "high_ev_contact_rate": "Reuse hard_hit_rate (EV >=95 mph / measured EV batted balls); no duplicate column.",
}


def run():
    shared = ROOT / "data/shared"
    source = shared / "processed/hitter_seasons.csv"
    team_path = shared / "teams.csv"
    cohort = load(source)
    cohort["prediction_date"] = pd.to_datetime(cohort.prediction_date)
    if len(cohort) != 926 or cohort.player_id.nunique() != 664:
        raise ValueError("Unexpected frozen cohort")
    years = sorted(cohort.season.unique())
    teams = pd.read_csv(team_path)
    responses, api_audit = read_sources(cohort.player_id, years)
    birthdates, birth_audit = parse_birthdates(cohort.player_id, responses, api_audit)

    archives, inputs = [], [source, team_path]
    for year, group in cohort.groupby("season"):
        path = shared / f"pitches/aaa_{year}.csv.gz"
        archives.append(load_pitches(path, year, teams.loc[teams.season.eq(year)], group))
        inputs.append(path)
    pitches = pd.concat(archives, ignore_index=True)
    if pitches.duplicated(azra.PITCH_KEY).any():
        raise ValueError("Repeated pitch keys across feature seasons")
    events = terminal_events(pitches)
    study_pitches = pitches.loc[pitches.in_cohort]
    discipline_features, description_audit, description_samples = discipline(study_pitches)
    games = venue_audit(pitches, teams, responses)
    parks, exposure, league, park_factors, hitter_parks = park_context(events, games)
    ages, league_ages = age_features(cohort, birthdates, exposure)
    offense_features = offense(events.loc[events.in_cohort], cohort)

    validated, _, points, _ = build_features(cohort)
    contact = join_features(cohort, validated)[[*KEYS, *BATTED_COLUMNS]].merge(
        contact_quality(azra.filter_batted_balls(study_pitches)), on=KEYS, how="left", validate="one_to_one"
    )
    if not contact.n_sweet_spot_la.fillna(0).eq(contact.n_la).all():
        raise ValueError("Sweet-spot measurements differ from validated LA counts")
    if not (parks.aaa_home_d + parks.aaa_away_d).eq(parks.aaa_park_exposure_d).all():
        raise ValueError("Home and away denominators do not reconcile")
    if not (parks.aaa_il_batting_d + parks.aaa_pcl_batting_d).eq(parks.aaa_park_exposure_d).all():
        raise ValueError("Batting league denominators do not reconcile")
    if not (discipline_features.n_zone_valid + discipline_features.n_location_incomplete
            + discipline_features.n_location_out_of_bounds).eq(discipline_features.n_decision_pitches).all():
        raise ValueError("Decision pitch and location quality counts do not reconcile")
    feature_age = ages.drop(columns=["prediction_date", "birth_date", "retrieved_at_utc", "source_url",
                                     "valid_distinct_dates"])
    integrated = merge_blocks(cohort, [feature_age, discipline_features, parks, contact, offense_features])
    if not integrated.player_id.nunique() == 664:
        raise ValueError("Integrated player coverage changed")

    bounded = [*DISCIPLINE, "sweet_spot_rate", "hard_hit_rate", "ev_coverage", "la_coverage",
               "verified_venue_coverage", "park_supported_coverage", "aaa_pcl_exposure_share",
               "aaa_xbh_rate", "aaa_ubb_rate",
               "aaa_hbp_rate", "aaa_sf_rate"]
    for column in bounded:
        if not integrated[column].dropna().between(0, 1).all():
            raise ValueError(f"Rate outside [0, 1]: {column}")
    coverage = []
    for season, group in [("all", integrated), *integrated.groupby("season")]:
        for column in integrated.columns.difference(KEYS):
            coverage.append({
                "season": season, "feature": column, "rows": len(group),
                "available": int(group[column].count()), "missing": int(group[column].isna().sum()),
            })
        for column in ["barrel_rate", "solid_contact_rate"]:
            coverage.append({"season": season, "feature": column, "rows": len(group),
                             "available": 0, "missing": len(group)})
    team_exposure = events.loc[events.in_cohort].groupby(
        ["batter", "season", "batting_team", "batting_league"]
    ).size().rename("archive_pa").reset_index().rename(columns={"batter": "player_id"})
    batted_records = azra.filter_batted_balls(study_pitches).loc[
        :, [*azra.PITCH_KEY, "season", "batter", "launch_speed", "launch_angle"]
    ].copy()
    batted_records["angle_band"] = pd.cut(batted_records.launch_angle, [-91, 8, 32, 91], right=False)
    batted_records["sweet_spot"] = batted_records.launch_angle.between(8, 32).where(
        batted_records.launch_angle.notna()
    )
    batted_examples = batted_records.groupby(["season", "angle_band"], observed=True).head(2)
    tables = {
        "birthdates.csv": birthdates, "birthdate_retrieval.csv": birth_audit, "api_retrieval.csv": api_audit,
        "age_features.csv": ages, "league_age_reference.csv": league_ages, "league_player_exposure.csv": exposure,
        "discipline_features.csv": discipline_features, "pitch_description_audit.csv": description_audit,
        "pitch_description_examples.csv": description_samples,
        "park_league_features.csv": parks, "game_venue_audit.csv": games,
        "park_factors.csv": park_factors, "player_venue_factors.csv": hitter_parks, "league_offense.csv": league,
        "team_season_mapping.csv": teams,
        "player_team_exposure.csv": team_exposure,
        "contact_quality_features.csv": contact, "validated_batted_spot_checks.csv": points,
        "contact_quality_examples.csv": batted_examples,
        "offensive_profile_features.csv": offense_features,
        "integrated_features.csv": integrated, "feature_coverage.csv": pd.DataFrame(coverage),
    }
    code = [
        "scripts/build_aaa_predictors_v1.py", "scripts/fetch_aaa_context_v1.py", "callup/aaa_predictors_v1.py",
        "callup/statsapi.py", "callup/woba_audit.py", "callup/full_cohort_context_v3.py",
        "scripts/build_batted_features.py", "scripts/ridge_batted_ablation.py",
        "callup/ridge_ablation.py", "callup/contract.py",
    ]
    manifest = {
        "version": VERSION, "rows": len(integrated), "players": integrated.player_id.nunique(),
        "features_only": True, "cutoff": "January 1 after AAA feature year",
        "pitch_descriptions": DESCRIPTIONS, "discipline_definitions": DISCIPLINE,
        "park_min_per_cell": PARK_MIN, "park_shrinkage_prior": PARK_PRIOR,
        "fixed_offense_weights": FIXED_WEIGHTS, "unavailable_or_reused": UNAVAILABLE,
        "input_sha256": {str(path.relative_to(ROOT)): digest(path) for path in
                         [*inputs, *sorted(CACHE.glob("*.json"))]},
        "code_sha256": {path: digest(ROOT / path) for path in code},
        "feature_dictionary": "docs/aaa-predictors-v1.md",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUTPUT / name, index=False)
    manifest["output_sha256"] = {name: digest(OUTPUT / name) for name in tables}
    (OUTPUT / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return integrated


if __name__ == "__main__":
    result = run()
    print(f"Preserved {len(result)} rows / {result.player_id.nunique()} players")
    print(result[["age_at_cutoff", "age_relative_to_league", "chase_rate", "sweet_spot_rate",
                  "aaa_park_context_factor", "aaa_xbh_rate"]].count().to_string())
