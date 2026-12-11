#!/usr/bin/env python3
"""Run the fixed 2023-to-2024 AAA chronological age comparison."""
from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from threadpoolctl import threadpool_limits

from callup.aaa_feature_ablation_v6 import validate_features
from callup.chronological_age_v1 import (
    AGE,
    CONFIGS,
    VERSION,
    chronological_split,
    fit_models,
    summarize,
)
from callup.contract import load
from callup.full_cohort_performance_v2 import TARGET_VERSION, WEIGHT_K
from callup.full_cohort_v1 import ATTRIBUTION_CASES, TARGETS, aaa_features
from callup.modeling import RIDGE_ALPHAS
from callup.pooled_model_comparison import INNER_FOLDS, KEYS, SEED
from scripts.audit_woba import digest
from scripts.build_aaa_predictors_v1 import OUTPUT as FEATURES
from scripts.run_full_cohort_stage1_v1 import OUTPUT as STAGE1
from scripts.run_full_cohort_stage1_v1 import ROOT
from scripts.run_full_cohort_stage2_v2 import OUTPUT as STAGE2
from scripts.run_full_cohort_stage3_v3 import verified_tables

OUTPUT = ROOT / "data/processed" / VERSION


def age_diagnostics(train, test):
    groups = [
        ("train_all", train), ("train_reviewed", train.loc[train.standard_woba_target.notna()]),
        ("train_eligible", train.loc[train.standard_woba_target.notna() & train.historical_239]),
        ("test_all", test), ("test_reviewed", test.loc[test.standard_woba_target.notna()]),
        ("test_eligible", test.loc[test.standard_woba_target.notna() & test.historical_239]),
    ]
    output = []
    for name, rows in groups:
        for feature in [*AGE, "age_at_aaa_midseason", "league_age_reference"]:
            d = rows[feature]
            output.append({"group": name, "feature": feature, "rows": len(d), "missing": int(d.isna().sum()),
                           "min": d.min(), "q25": d.quantile(.25), "mean": d.mean(), "median": d.median(),
                           "q75": d.quantile(.75), "max": d.max(), "std": d.std()})
    return pd.DataFrame(output)


def run(output=OUTPUT):
    if output.resolve() != OUTPUT and output.exists() and any(output.iterdir()):
        raise ValueError("Use the chronological age directory or an empty output directory")
    (targets,), stage2_inputs = verified_tables(STAGE2, ["conditional_target_ledger.csv"])
    (participation,), stage1_inputs = verified_tables(STAGE1, ["participation_oof.csv"])
    (features, exposure), feature_inputs = verified_tables(
        FEATURES, ["integrated_features.csv", "league_player_exposure.csv"]
    )
    source = ROOT / "data/shared/processed/hitter_seasons.csv"
    for manifest in [*stage1_inputs[:1], *stage2_inputs[:1], *feature_inputs[:1]]:
        if digest(source) != json.loads(manifest.read_text())["input_sha256"][str(source.relative_to(ROOT))]:
            raise ValueError("Shared cohort differs from a frozen input")
    shared = load(source)
    validate_features(features, shared)
    roles = chronological_split(targets).sort_values(KEYS)
    check = [*KEYS, *TARGETS, "outer_fold"]
    pd.testing.assert_frame_equal(roles[check].reset_index(drop=True),
                                  participation[check].sort_values(KEYS).reset_index(drop=True))
    flagged = roles.loc[roles.unresolved_event_attribution, KEYS]
    if ((len(roles), roles.player_id.nunique(), int(roles.standard_woba_target.count()),
         int((roles.standard_woba_target.notna() & roles.historical_239).sum())) != (926, 664, 441, 238)
            or set(flagged.itertuples(index=False, name=None)) != set(ATTRIBUTION_CASES)
            or not roles.target_version.eq(TARGET_VERSION).all()
            or not roles.standard_woba_target.notna().eq(
                roles.any_mlb_pa & ~roles.unresolved_event_attribution
            ).all()):
        raise ValueError("Frozen outcome and attribution accounting changed")
    row_features = aaa_features(shared).reset_index().merge(
        features[[*KEYS, "age_at_cutoff", "age_at_aaa_midseason"]], on=KEYS, validate="one_to_one"
    )
    train = roles.loc[roles.chronological_role.eq("train")].merge(row_features, on=KEYS, validate="one_to_one")
    test = roles.loc[roles.chronological_role.eq("test")]
    test_features = test[KEYS].merge(row_features, on=KEYS, validate="one_to_one")
    cutoff = pd.to_datetime(shared.loc[shared.season.eq(2024), "prediction_date"]).unique()
    train_sources = shared.merge(train[KEYS], on=KEYS, validate="one_to_one")
    if len(cutoff) != 1 or not pd.to_datetime(train_sources.mlb_last_date.dropna()).lt(cutoff[0]).all():
        raise ValueError("Training outcome data run into the evaluation cutoff")
    if (len(train), len(test_features), int(train.standard_woba_target.count()),
            int(test.standard_woba_target.count())) != (208, 456, 71, 228):
        raise ValueError("Unexpected player-disjoint chronological counts")

    with threadpool_limits(limits=1):
        predictions, fit_rows, tuning, selected, means, inner = fit_models(train, test_features, exposure)
    evaluation = predictions.merge(test[[*KEYS, "outcome_year", "standard_woba_target", "historical_239",
                                         "official_mlb_pa", "pa_band", "review_status"]],
                                   on=KEYS, validate="one_to_one")
    metrics, paired = summarize(evaluation)
    counts = []
    for name, rows in [("before_overlap_removal_2023", roles.loc[roles.season.eq(2023)]),
                       *roles.groupby("chronological_role")]:
        valid = rows.standard_woba_target.notna()
        counts.append({"population": name, "rows": len(rows), "players": rows.player_id.nunique(),
                       "any_mlb_pa": int(rows.any_mlb_pa.sum()), "reviewed": int(valid.sum()),
                       "reviewed_75plus": int((valid & rows.historical_239).sum()),
                       "reviewed_1_74": int((valid & ~rows.historical_239).sum()),
                       "zero_mlb_pa": int((~rows.any_mlb_pa).sum()),
                       "unresolved": int(rows.unresolved_event_attribution.sum())})
    tables = {
        "chronological_row_roles.csv": roles[[*KEYS, "outcome_year", "chronological_role", *TARGETS,
                                              "historical_239", "conditional_role", "review_status"]],
        "population_counts.csv": pd.DataFrame(counts), "test_predictions.csv": evaluation,
        "inner_folds.csv": inner, "inner_ridge_scores.csv": tuning, "selected_settings.csv": selected,
        "league_age_references.csv": means, "age_distributions.csv": age_diagnostics(fit_rows, evaluation),
        "conditional_metrics.csv": metrics, "paired_differences.csv": paired,
    }
    code = ["scripts/run_chronological_age_v1.py", "callup/chronological_age_v1.py",
            "callup/aaa_predictors_v1.py", "callup/aaa_feature_ablation_v6.py",
            "callup/full_cohort_context_v3.py", "callup/full_cohort_performance_v2.py",
            "callup/full_cohort_v1.py", "callup/modeling.py", "callup/pooled_model_comparison.py",
            "callup/ridge_feature_study.py"]
    inputs = [source, *stage1_inputs, *stage2_inputs, *feature_inputs]
    manifest = {
        "version": VERSION, "target_version": TARGET_VERSION, "features": CONFIGS,
        "train_aaa_year": 2023, "test_aaa_year": 2024, "all_test_players_removed_from_training": True,
        "inner_folds": INNER_FOLDS, "seed": SEED, "ridge_alphas": RIDGE_ALPHAS, "weight_grid_k": WEIGHT_K,
        "age_reference": "Fit PA-weighted 2023 means by league using disjoint fitting groups, including "
                         "unlabeled fitting rows. Carry 2023 means forward to test.",
        "fixed_weight_sensitivity": "Use C's training-selected k for both arms, selecting alpha independently "
                                    "at the fixed k using their existing inner scores.",
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "input_sha256": {str(path.relative_to(ROOT)): digest(path) for path in inputs},
        "code_sha256": {path: digest(ROOT / path) for path in code},
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        table.to_csv(output / filename, index=False)
    manifest["output_sha256"] = {name: digest(output / name) for name in tables}
    (output / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return metrics


if __name__ == "__main__":
    print(run().query("scope in ['pooled', 'historical']").to_string(index=False))
