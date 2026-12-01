"""Reproduce Issue #21 offline from compact frozen inputs or the original caches."""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from callup.statsapi import PAGE_SIZE, StatsAPI
from callup.strikeout import KEYS, PITCH_COLUMNS, attach_outcome
from callup.strikeout_original import (
    EXACT_COUNTS,
    add_exact_rates,
    compare_pitch_types,
    exact_coverage,
    exact_forecast,
    exact_pitch_counts,
    pitch_type_summary,
    score_exact,
)
from callup.strikeout_review import attach_frozen_outcomes
from scripts.analyze_strikeout import ROOT, batting, load_aaa, verify_closed_season

DATA = ROOT / "data"
PROCESSED = DATA / "processed"
SPEC = ROOT / "validation/references/strikeout_original_spec_v1.json"
INPUT_MANIFEST = ROOT / "validation/references/strikeout_original_inputs_v1.json"
INPUTS = PROCESSED / "strikeout-original-inputs-v1"
ORIGINAL = PROCESSED / "strikeout-original-final-v1"
OUTPUT = PROCESSED / "strikeout-original-final-v1-review"
COHORT = [*KEYS, "outcome_year", "prediction_date", "aaa_pa", "aaa_k", "prior_pa", "prior_k", "mlb_pa", "mlb_k"]
OUTCOMES = [*KEYS, "outcome_year", "mlb_pa", "mlb_k"]
PITCH_TABLE = "pitch_type_comparison_2023_2025.csv"


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def export_inputs(output):
    """Extract minimal inputs from the verified completed run, without fitting."""
    rows = pd.read_csv(ORIGINAL / "aaa_hitter_pitch_splits.csv", usecols=[*COHORT, *EXACT_COUNTS])
    rows[[*COHORT, *EXACT_COUNTS]].to_csv(output / "hitter_inputs.csv", index=False)
    (output / PITCH_TABLE).write_bytes((ORIGINAL / PITCH_TABLE).read_bytes())
    outcomes = pd.read_csv(ORIGINAL / "retrospective_2026_player_scores.csv", usecols=OUTCOMES)
    outcomes[OUTCOMES].to_csv(output / "outcomes_2026.csv", index=False)


def verify_input(inputs, name, expected):
    path = inputs / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen input {path}; see docs/issue-21-submission.md")
    if sha256(path) != expected[name]:
        raise ValueError(f"Frozen input checksum mismatch: {path}")
    return path


def raw_verified(frame, name, expected):
    payload = frame.to_csv(index=False).encode()
    if hashlib.sha256(payload).hexdigest() != expected[name]:
        raise ValueError(f"Raw caches did not reproduce the frozen input {name}")
    return payload


def raw_predictors():
    """Build the same cohort and aggregates from cached official totals and pitches."""
    archive = StatsAPI(DATA / "cache", offline=True)
    api = StatsAPI(DATA / "cache/strikeout", offline=True)
    history = pd.concat([batting(api, "MLB", year) for year in range(1990, 2026)], ignore_index=True)
    rows, comparisons = [], []
    for season in (2023, 2024, 2025):
        shared = DATA / "shared/pitches"
        aaa = load_aaa(season, shared, DATA / "raw", archive)
        mlb = pd.read_csv(shared / f"mlb_{season}.csv.gz", usecols=PITCH_COLUMNS)
        comparisons.append(compare_pitch_types(
            pitch_type_summary(aaa, season), pitch_type_summary(mlb, season), season,
        ))
        cohort = batting(api, "AAA", season).rename(columns={"pa": "aaa_pa", "k": "aaa_k"})
        prior = history.loc[history["season"].le(season)].groupby("player_id")[["pa", "k"]].sum()
        cohort = cohort.loc[cohort["aaa_pa"].gt(0)].join(
            prior.rename(columns={"pa": "prior_pa", "k": "prior_k"}), on="player_id",
        )
        cohort[["prior_pa", "prior_k"]] = cohort[["prior_pa", "prior_k"]].fillna(0).astype(int)
        cohort = cohort.assign(outcome_year=season + 1, prediction_date=f"{season + 1}-01-01")
        if season < 2025:
            cohort = attach_outcome(cohort, history)
        else:
            cohort = cohort.assign(mlb_pa=float("nan"), mlb_k=float("nan"))
        rows.append(add_exact_rates(cohort, exact_pitch_counts(aaa, season))[[*COHORT, *EXACT_COUNTS]])
    pitch_table = pd.concat(comparisons, ignore_index=True).sort_values(["season", "pitch_code"])
    return pd.concat(rows, ignore_index=True), pitch_table


def prepare(rows):
    dates = pd.to_datetime(rows["prediction_date"])
    if not (dates.dt.year.eq(rows["season"] + 1) & dates.dt.month.eq(1) & dates.dt.day.eq(1)).all():
        raise ValueError("Unexpected forecast cutoff")
    if rows.duplicated(KEYS).any() or rows.groupby("season").size().to_dict() != {2023: 906, 2024: 865, 2025: 895}:
        raise ValueError("Unexpected frozen cohort")
    rows = rows.assign(
        aaa_k_pct=rows["aaa_k"] / rows["aaa_pa"],
        target=rows["mlb_k"] / rows["mlb_pa"].where(rows["mlb_pa"].gt(0)),
        reached_mlb=rows["mlb_pa"].gt(0),
    )
    return add_exact_rates(rows.drop(columns=EXACT_COUNTS), rows[[*KEYS, *EXACT_COUNTS]])


def raw_outcomes(forecasts):
    api = StatsAPI(DATA / "cache/strikeout", offline=True)
    finals = verify_closed_season(api, 2026)
    splits = api.season_stats(2026, "MLB", "hitting")
    metadata = api.get("stats", stats="season", group="hitting", season=2026, sportId=1,
                       limit=PAGE_SIZE, offset=0, playerPool="ALL")
    if finals != 2430 or metadata["stats"][0]["totalSplits"] != len(splits) or len(splits) != 751:
        raise ValueError("Cached 2026 regular-season schedule or batting split pagination is incomplete")
    return attach_outcome(forecasts, batting(api, "MLB", 2026))[OUTCOMES]


def run(args, output):
    manifest = json.loads(INPUT_MANIFEST.read_text())
    expected = manifest["sha256"]
    if sha256(SPEC) != manifest["historical_spec_sha256"]:
        raise ValueError("Historical pre-scoring manifest checksum mismatch")
    if args.raw:
        rows, table = raw_predictors()
        raw_verified(rows, "hitter_inputs.csv", expected)
        pitches = raw_verified(table, PITCH_TABLE, expected)
    else:
        rows = pd.read_csv(verify_input(args.inputs, "hitter_inputs.csv", expected))
        pitches = verify_input(args.inputs, PITCH_TABLE, expected).read_bytes()
    rows = prepare(rows)
    forecast, development = exact_forecast(rows.loc[rows["season"].lt(2025)], rows.loc[rows["season"].eq(2025)])
    if development["labeled_training_rows"] != 798:
        raise ValueError("Expected 798 labeled training rows")
    (output / PITCH_TABLE).write_bytes(pitches)
    table = csv.DictReader(io.StringIO(pitches.decode(), newline=""))
    with (output / "pitch_type_comparison_2025.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row for row in table if row["season"] == "2025")
    rows.to_csv(output / "aaa_hitter_pitch_splits.csv", index=False)
    saved = output / "forecasts_before_scoring.csv"
    forecast.to_csv(saved, index=False)
    (output / "pre_scoring_spec.json").write_bytes(SPEC.read_bytes())
    write_json(output / "development.json", {
        **development, "forecast_sha256": sha256(saved), "spec_sha256": sha256(SPEC),
        "population": {str(season): {"players": len(frame), "coverage": exact_coverage(frame)}
                       for season, frame in rows.groupby("season")},
    })
    if args.prepare_only:
        return
    forecast = pd.read_csv(saved)
    # Even the derived-outcome checksum is read only after predictions are saved.
    if args.raw:
        outcomes = raw_outcomes(forecast)
        raw_verified(outcomes, "outcomes_2026.csv", expected)
    else:
        outcomes = pd.read_csv(verify_input(args.inputs, "outcomes_2026.csv", expected))
    scored = attach_frozen_outcomes(forecast, outcomes)
    result = score_exact(scored, development["primary_pitch_model"])
    scored.to_csv(output / "retrospective_2026_player_scores.csv", index=False)
    write_json(output / "retrospective_2026_evaluation.json", {
        "chronology": manifest["chronology"], **manifest["original_completeness"],
        "forecast_population": len(scored), "zero_pa_rows": int(scored["mlb_pa"].eq(0).sum()),
        **result,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw", action="store_true", help="Rebuild from cached source observations")
    mode.add_argument("--export-inputs", action="store_true", help="Create the compact inputs without model fitting")
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = (args.output or (INPUTS if args.export_inputs else OUTPUT)).resolve()
    prefix = INPUTS.name if args.export_inputs else OUTPUT.name
    if output.parent != PROCESSED.resolve() or not output.name.startswith(prefix):
        parser.error(f"Choose a new {prefix} directory inside data/processed")
    try:
        output.mkdir(parents=True, exist_ok=False)
        if args.export_inputs:
            export_inputs(output)
        else:
            run(args, output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Saved Issue #21 artifacts to {output}")


if __name__ == "__main__":
    main()
