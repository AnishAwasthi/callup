#!/usr/bin/env python3
"""Run the frozen-fold Stage 6 baseball feature ablation."""
from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from threadpoolctl import threadpool_limits

from callup.aaa_feature_ablation_v6 import (
    FEATURES,
    SUPPORT,
    VERSION,
    evaluate,
    summarize,
    validate_features,
)
from callup.aaa_predictors_v1 import PARK_MIN, PARK_PRIOR
from callup.contract import load
from callup.full_cohort_performance_v2 import TARGET_VERSION, WEIGHT_K
from callup.full_cohort_v1 import ATTRIBUTION_CASES, TARGETS, aaa_features
from callup.modeling import RIDGE_ALPHAS
from callup.pooled_model_comparison import KEYS
from scripts.audit_woba import digest
from scripts.build_aaa_predictors_v1 import OUTPUT as AAA
from scripts.run_full_cohort_stage1_v1 import OUTPUT as STAGE1
from scripts.run_full_cohort_stage1_v1 import ROOT
from scripts.run_full_cohort_stage2_v2 import OUTPUT as STAGE2
from scripts.run_full_cohort_stage3_v3 import verified_tables

OUTPUT = ROOT / "data/processed" / VERSION


def denominator_diagnostics(features):
    c = {denom for _, denom in SUPPORT.values()} | {"aaa_pa", "aaa_home_d", "aaa_away_d",
                                                    "aaa_verified_venue_d", "age_reference_exposure_pa"}
    report = []
    for season, rows in [("all", features), *features.groupby("season")]:
        for name in sorted(c):
            d = rows[name]
            report.append({"season": season, "denominator": name, "rows": len(d),
                           "missing": int(d.isna().sum()), "zero": int(d.eq(0).sum()),
                           "min": d.min(), "p10": d.quantile(.1), "median": d.median(), "max": d.max()})
    return pd.DataFrame(report)


def run(output=OUTPUT):
    if output.resolve() != OUTPUT and output.exists() and any(output.iterdir()):
        raise ValueError("Use the Stage 6 directory or an empty output directory")
    (outer, inner, participation), stage1_inputs = verified_tables(
        STAGE1, ["outer_folds.csv", "inner_folds.csv", "participation_oof.csv"]
    )
    (targets, stage2), stage2_inputs = verified_tables(
        STAGE2, ["conditional_target_ledger.csv", "conditional_oof.csv"]
    )
    (features, exposure, hitter_venues, venue_totals, coverage), aaa_inputs = verified_tables(
        AAA, ["integrated_features.csv", "league_player_exposure.csv", "player_venue_factors.csv",
              "park_factors.csv", "feature_coverage.csv"]
    )
    source = ROOT / "data/shared/processed/hitter_seasons.csv"
    for manifest in (stage1_inputs[0], aaa_inputs[0]):
        if digest(source) != json.loads(manifest.read_text())["input_sha256"][str(source.relative_to(ROOT))]:
            raise ValueError("Shared hitter data differ from the frozen input")
    cohort = load(source)
    if (len(cohort), cohort.player_id.nunique()) != (926, 664):
        raise ValueError("Unexpected frozen cohort")
    validate_features(features, cohort)
    cols = [*KEYS, "outer_fold"]
    pd.testing.assert_frame_equal(targets[cols].sort_values(KEYS).reset_index(drop=True),
                                  outer[cols].sort_values(KEYS).reset_index(drop=True))
    pd.testing.assert_frame_equal(
        targets[[*cols, *TARGETS]].sort_values(KEYS).reset_index(drop=True),
        participation[[*cols, *TARGETS]].sort_values(KEYS).reset_index(drop=True),
    )
    reviewed = targets.standard_woba_target.notna()
    flagged = targets.loc[targets.unresolved_event_attribution, KEYS]
    if ((int(reviewed.sum()), int((reviewed & targets.historical_239).sum())) != (441, 238)
            or not reviewed.eq(targets.any_mlb_pa & ~targets.unresolved_event_attribution).all()
            or not targets.target_version.eq(TARGET_VERSION).all()
            or set(flagged.itertuples(index=False, name=None)) != set(ATTRIBUTION_CASES)):
        raise ValueError("Unexpected reviewed targets")
    fixed_features = sorted(set(FEATURES["G"]) - set(FEATURES["A"])
                            - {"age_relative_to_league", "aaa_park_context_factor"})
    rows = targets.merge(aaa_features(cohort).reset_index(), on=KEYS, validate="one_to_one")
    rows = rows.merge(features[[*KEYS, "age_at_aaa_midseason", "aaa_park_exposure_d", *fixed_features]],
                      on=KEYS, validate="one_to_one")
    if len(rows) != 926:
        raise ValueError("Feature join lost cohort rows")
    with threadpool_limits(limits=1):
        oof, tuning, refs, age_means = evaluate(rows, outer, inner, stage2, exposure, hitter_venues, venue_totals)
    metrics, paired = summarize(oof)
    ref_coverage = refs.groupby(["outer_fold", "inner_fold", "partition"]).agg(
        rows=("player_id", "size"), age_available=("age_relative_to_league", "count"),
        park_available=("aaa_park_context_factor", "count"),
        minimum_park_coverage=("park_reference_coverage", "min"),
    ).reset_index()
    tables = {
        "conditional_oof.csv": oof, "conditional_metrics.csv": metrics,
        "paired_differences.csv": paired, "inner_ridge_scores.csv": tuning,
        "partition_references.csv": refs, "partition_age_means.csv": age_means,
        "partition_reference_coverage.csv": ref_coverage,
        "feature_coverage.csv": coverage, "denominator_diagnostics.csv": denominator_diagnostics(features),
        "outer_folds.csv": outer, "inner_folds.csv": inner,
        "row_roles.csv": targets[[*cols, "historical_239", "participation_role", "conditional_role",
                                  "unresolved_event_attribution", "review_status"]],
    }
    inputs = [source, ROOT / "docs/aaa-predictors-v1.md", *stage1_inputs, *stage2_inputs, *aaa_inputs]
    code = ["scripts/run_aaa_feature_ablation_v6.py", "callup/aaa_feature_ablation_v6.py",
            "callup/aaa_predictors_v1.py", "callup/full_cohort_context_v3.py",
            "callup/full_cohort_performance_v2.py", "callup/full_cohort_v1.py", "callup/modeling.py",
            "callup/pooled_model_comparison.py", "callup/ridge_feature_study.py"]
    manifest = {
        "version": VERSION, "target_version": TARGET_VERSION, "features": FEATURES,
        "alphas": RIDGE_ALPHAS, "weight_grid_k": WEIGHT_K,
        "tuning": "Same pooled inner MAE and protocol-specific training subsets as Stage 3",
        "references": {
            "age": "PA-weighted league-season age from full fitting player groups, including unlabeled peers",
            "park": "Same-season noncohort AAA background plus fitting cohort events; remove each subject's events",
            "park_min_per_cell": PARK_MIN, "park_prior": PARK_PRIOR, "min_player_park_supported": .95,
        },
        "preprocessing": "Train-only median imputation and standardization. No extra positive-exposure cutoff.",
        "dependencies": {pkg: version(pkg) for pkg in ("numpy", "pandas", "scikit-learn")},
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
