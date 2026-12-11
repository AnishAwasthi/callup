#!/usr/bin/env python3
"""Run the fixed Stage 2 conditional wOBA comparison using Stage 1 artifacts."""
from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from threadpoolctl import threadpool_limits

from callup.contract import load
from callup.full_cohort_performance_v2 import (
    TARGET_VERSION,
    VERSION,
    WEIGHT_K,
    evaluate,
    prepare_targets,
    summarize,
)
from callup.full_cohort_v1 import aaa_features
from callup.modeling import RIDGE_ALPHAS
from callup.pooled_model_comparison import KEYS
from callup.ridge_ablation import BATTED_PREDICTORS, join_features
from callup.ridge_feature_study import RATE_PREDICTORS
from scripts.audit_woba import digest
from scripts.ridge_batted_ablation import build_features
from scripts.run_full_cohort_stage1_v1 import OUTPUT as STAGE1
from scripts.run_full_cohort_stage1_v1 import ROOT

OUTPUT = ROOT / "data/processed" / VERSION


def run(output=OUTPUT, stage1_dir=STAGE1):
    if output.resolve().is_relative_to(stage1_dir.resolve()):
        raise ValueError("Stage 2 artifacts must be separate from Stage 1")
    source = ROOT / "data/shared/processed/hitter_seasons.csv"
    audit = ROOT / "validation/references/fangraphs_woba_audit.json"
    stage1_run = stage1_dir / "run.json"
    stage1 = json.loads(stage1_run.read_text())
    files = {name: stage1_dir / name for name in (
        "diagnostic_outcome_ledger.csv", "outer_folds.csv", "inner_folds.csv", "participation_oof.csv",
    )}
    for name, path in files.items():
        if digest(path) != stage1["output_sha256"][name]:
            raise ValueError(f"Stage 1 artifact differs from its manifest: {name}")
    for path in [source, audit]:
        if digest(path) != stage1["input_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError(f"Stage 1 input changed: {path.name}")
    cohort = load(source)
    ledger = pd.read_csv(files["diagnostic_outcome_ledger.csv"])
    outer = pd.read_csv(files["outer_folds.csv"])
    inner = pd.read_csv(files["inner_folds.csv"])
    participation = pd.read_csv(files["participation_oof.csv"])
    formula = json.loads(audit.read_text())["formulas"]["standard"]
    targets = prepare_targets(cohort, ledger, formula["weights"])
    if (len(targets), int(targets.standard_woba_target.count()),
            int(targets.eligible_control_training_pool.sum())) != (926, 441, 238):
        raise ValueError("Unexpected Stage 2 outcome counts")
    accounting = targets.merge(outer[[*KEYS, "outer_fold"]], on=KEYS, validate="one_to_one")
    participation_columns = ["any_mlb_pa", "at_least_75_mlb_pa"]
    joined = accounting.merge(
        participation[[*KEYS, "outer_fold", *participation_columns]],
        on=[*KEYS, "outer_fold", *participation_columns], validate="one_to_one", how="outer",
        indicator=True,
    )
    if not joined._merge.eq("both").all():
        raise ValueError("Stage 1 participation keys, folds or outcomes differ")

    features, _, _, _ = build_features(cohort)
    rows = targets.merge(aaa_features(cohort).reset_index(), on=KEYS, validate="one_to_one")
    batted = join_features(cohort, features)[[*KEYS, *BATTED_PREDICTORS]]
    rows = rows.merge(batted, on=KEYS, validate="one_to_one")
    with threadpool_limits(limits=1):
        oof, tuning, weights = evaluate(rows, outer, inner)
    metrics, paired = summarize(oof)

    tables = {
        "conditional_target_ledger.csv": accounting,
        "unresolved_attribution.csv": accounting.loc[accounting.unresolved_event_attribution],
        "conditional_oof.csv": oof,
        "conditional_metrics.csv": metrics,
        "paired_differences.csv": paired,
        "inner_ridge_scores.csv": tuning,
        "outer_training_weight_summary.csv": weights,
    }
    inputs = [source, audit, stage1_run, *files.values(), ROOT / "data/shared/teams.csv",
              *sorted((ROOT / "data/shared/pitches").glob("aaa_*.csv.gz"))]
    code = [
        "scripts/run_full_cohort_stage2_v2.py", "callup/full_cohort_performance_v2.py",
        "callup/full_cohort_v1.py", "callup/contract.py", "callup/modeling.py",
        "callup/pooled_model_comparison.py",
        "callup/ridge_feature_study.py", "callup/ridge_ablation.py", "scripts/ridge_batted_ablation.py",
        "scripts/build_batted_features.py", "scripts/audit_woba.py",
    ]
    manifest = {
        "version": VERSION,
        "target_version": TARGET_VERSION,
        "formula": formula,
        "exploratory_approval": "Archive reconstruction accepted for this experiment; unresolved cases omitted",
        "rate_features": RATE_PREDICTORS,
        "polynomial_additional_features": BATTED_PREDICTORS,
        "ridge_alphas": RIDGE_ALPHAS,
        "weight_grid_k": WEIGHT_K,
        "weight_rule": "D/(D+k), normalized to mean 1 on each fit, D = standard wOBA denominator",
        "tuning": "Pooled inner row-level MAE on arm's training population",
        "baseline_population": "All reviewed outer-training outcomes",
        "versions": {package: version(package) for package in ("numpy", "pandas", "scikit-learn")},
        "input_sha256": {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path):
                         digest(path) for path in inputs},
        "code_sha256": {path: digest(ROOT / path) for path in code},
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        table.to_csv(output / filename, index=False)
    manifest["output_sha256"] = {filename: digest(output / filename) for filename in tables}
    (output / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return metrics


if __name__ == "__main__":
    print(run().query("scope in ['pooled','historical']").to_string(index=False))
