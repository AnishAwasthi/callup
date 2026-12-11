#!/usr/bin/env python3
"""Run the fixed Stage 3 historical and contextual Ridge ablations offline."""
from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from threadpoolctl import threadpool_limits

from callup.contract import load
from callup.full_cohort_context_v3 import (
    FEATURES,
    FIXED_WEIGHTS,
    PROTOCOLS,
    VERSION,
    archive_counts,
    build_context,
    evaluate,
    summarize,
)
from callup.full_cohort_performance_v2 import TARGET_VERSION, WEIGHT_K
from callup.modeling import RIDGE_ALPHAS
from callup.pooled_model_comparison import KEYS
from callup.ridge_ablation import BATTED_COLUMNS, join_features
from scripts.audit_woba import digest
from scripts.ridge_batted_ablation import build_features
from scripts.run_full_cohort_stage1_v1 import OUTPUT as STAGE1
from scripts.run_full_cohort_stage1_v1 import ROOT
from scripts.run_full_cohort_stage2_v2 import OUTPUT as STAGE2

OUTPUT = ROOT / "data/processed" / VERSION
FEATURE_DEFINITIONS = {
    "starter": "Official AAA PA, BB/PA including IBB, K/PA, HR/PA and H/AB from the shared feature season",
    "archived_pa": "Completed terminal batting events, excluding truncated PA",
    "standard_denominator": "AB + unintentional BB + HBP + SF",
    "fixed_woba": "Fixed event-weighted numerator divided by standard denominator in both levels",
    "archived_rates": "BB including IBB, K and HR divided by archived PA; batting average H/AB",
    "current_aaa_quality": "2B and 3B per archived PA, ISO=(2B+2*3B+3*HR)/AB, fixed wOBA proxy",
    "prior_mlb": "Pool event counts from available MLB archive years through AAA feature year",
    "prior_aaa": "Immediately previous calendar year's covered AAA archive, including subthreshold lines",
    "aaa_changes": "Current AAA archive rates minus previous AAA archive rates using identical definitions",
    "missingness": "History values blank without observed batting or a positive rate denominator; "
                   "observed and archive coverage fields are separate; no archive predating 2023",
    "batted": "Existing validated AAA EV and LA feature builder with measurement support fields",
}
EVENT_COLUMNS = ["season", "game_date", "batter", "events", "game_pk", "at_bat_number", "pitch_number"]


def verified_tables(root, names):
    manifest_path = root / "run.json"
    manifest = json.loads(manifest_path.read_text())
    paths = [root / name for name in names]
    for path in paths:
        if digest(path) != manifest["output_sha256"][path.name]:
            raise ValueError(f"Prior experiment artifact differs from its manifest: {path}")
    return [pd.read_csv(path) for path in paths], [manifest_path, *paths]


def run(output=OUTPUT):
    if any(output.resolve().is_relative_to(path) for path in [STAGE1, STAGE2]):
        raise ValueError("Stage 3 output must be separate from the prior experiments")
    (outer, inner, participation), stage1_inputs = verified_tables(
        STAGE1, ["outer_folds.csv", "inner_folds.csv", "participation_oof.csv"]
    )
    (targets, stage2_oof), stage2_inputs = verified_tables(
        STAGE2, ["conditional_target_ledger.csv", "conditional_oof.csv"]
    )
    stage2_manifest = json.loads(stage2_inputs[0].read_text())
    shared = ROOT / "data/shared"
    source = shared / "processed/hitter_seasons.csv"
    team_path = shared / "teams.csv"
    if digest(source) != stage2_manifest["input_sha256"][str(source.relative_to(ROOT))]:
        raise ValueError("Shared cohort differs from Stage 2")
    cohort = load(source)
    if (len(targets), int(targets.standard_woba_target.count()), int(targets.historical_239.sum()),
            int(targets.unresolved_event_attribution.sum())) != (926, 441, 239, 2):
        raise ValueError("Stage 2 target accounting changed")
    accepted = targets.any_mlb_pa & ~targets.unresolved_event_attribution
    if (not targets.target_version.eq(TARGET_VERSION).all()
            or not targets.standard_woba_target.notna().eq(accepted).all()):
        raise ValueError("Unexpected Stage 2 target definition")
    assignments = [*KEYS, "outer_fold"]
    for table in (targets, participation):
        pd.testing.assert_frame_equal(
            table[assignments].sort_values(KEYS).reset_index(drop=True),
            outer[assignments].sort_values(KEYS).reset_index(drop=True),
        )

    teams = pd.read_csv(team_path)
    years = sorted(cohort.season.unique())
    aaa, mlb = {}, {}
    inputs = [source, team_path, *stage1_inputs, *stage2_inputs]
    for year in years:
        codes = set(teams.loc[teams.season.eq(year), "pitch_codes"].dropna())
        if not codes:
            raise ValueError("Missing feature-year Triple-A team map")
        for level, destination in [("aaa", aaa), ("mlb", mlb)]:
            path = shared / f"pitches/{level}_{year}.csv.gz"
            aaa_codes = codes if level == "aaa" else None
            columns = [*EVENT_COLUMNS, "home_team", "away_team"] if aaa_codes else EVENT_COLUMNS
            pitches = pd.read_csv(path, usecols=columns)
            destination[year] = archive_counts(pitches, year, cohort.player_id, aaa_codes)
            inputs.append(path)
    features = build_context(cohort, aaa, mlb)
    batted, _, _, _ = build_features(cohort)
    batted = join_features(cohort, batted)[[*KEYS, *BATTED_COLUMNS]]
    features = features.merge(batted, on=KEYS, validate="one_to_one")
    rows = targets.merge(features, on=KEYS, validate="one_to_one")
    if len(rows) != len(cohort):
        raise ValueError("Incomplete feature coverage of player-season keys")
    with threadpool_limits(limits=1):
        oof, tuning = evaluate(rows, outer, inner, stage2_oof)
    metrics, paired = summarize(oof)

    coverage = []
    status = []
    for season, group in [("all", features), *features.groupby("season")]:
        for column in FEATURES["F"]:
            coverage.append({"season": season, "feature": column, "rows": len(group),
                             "available": int(group[column].count()), "missing": int(group[column].isna().sum())})
        for history in ["prior_mlb_status", "prior_aaa_status"]:
            status.extend({"season": season, "history": history, "status": label, "rows": int(count)}
                          for label, count in group[history].value_counts().items())

    tables = {
        "pre_cutoff_features.csv": features,
        "row_roles.csv": rows[[*assignments, "historical_239", "participation_role", "conditional_role",
                               "review_status", "unresolved_event_attribution"]],
        "outer_folds.csv": outer,
        "inner_folds.csv": inner,
        "feature_coverage.csv": pd.DataFrame(coverage),
        "history_coverage.csv": pd.DataFrame(status),
        "conditional_oof.csv": oof,
        "conditional_metrics.csv": metrics,
        "paired_differences.csv": paired,
        "inner_ridge_scores.csv": tuning,
    }
    code = [
        "scripts/run_full_cohort_stage3_v3.py", "callup/full_cohort_context_v3.py",
        "callup/full_cohort_performance_v2.py", "callup/full_cohort_v1.py", "callup/modeling.py",
        "callup/pooled_model_comparison.py", "callup/ridge_feature_study.py", "callup/ridge_ablation.py",
        "callup/woba_audit.py", "callup/contract.py", "scripts/ridge_batted_ablation.py",
        "scripts/build_batted_features.py", "scripts/audit_woba.py",
    ]
    manifest = {
        "version": VERSION, "target_version": TARGET_VERSION,
        "feature_definitions": FEATURE_DEFINITIONS, "configurations": FEATURES,
        "fixed_predictor_weights": FIXED_WEIGHTS, "protocols": PROTOCOLS,
        "alphas": RIDGE_ALPHAS, "weight_k": WEIGHT_K,
        "tuning": "Pooled inner MAE, same procedure as Stage 2",
        "transform": "Fit-only median imputation and standard scaling, no statistical shrinkage of feature rates",
        "dependencies": {package: version(package) for package in ("numpy", "pandas", "scikit-learn")},
        "input_sha256": {str(path.relative_to(ROOT)): digest(path) for path in inputs},
        "code_sha256": {path: digest(ROOT / path) for path in code},
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    manifest["output_sha256"] = {name: digest(output / name) for name in tables}
    (output / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return metrics


if __name__ == "__main__":
    print(run().query("scope in ['pooled', 'historical']").to_string(index=False))
