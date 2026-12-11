#!/usr/bin/env python3
"""Reproduce the offline Issue #16 full-cohort Stage 1 run."""
from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from callup.contract import load
from callup.full_cohort_v1 import (
    ATTRIBUTION_CASES,
    CS,
    VERSION,
    aaa_features,
    build_outcome_ledger,
    evaluate_participation,
    make_folds,
    score_predictions,
)
from callup.pooled_model_comparison import (
    INNER_FOLDS,
    KEYS,
    OUTER_FOLDS,
    SEED,
    fold_manifests,
    pooled_cohort,
)
from callup.ridge_feature_study import RATE_PREDICTORS
from callup.woba_cohort import validate_references
from scripts.audit_woba import digest

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed" / VERSION


def historical_assignments(cohort, path):
    if path.is_file():
        return pd.read_csv(path)
    # A fresh checkout has no ignored Stage 1 artifacts. Replay the original splitter only.
    return fold_manifests(pooled_cohort(cohort))[0]


def run(root=ROOT, output=OUTPUT):
    source = root / "data/shared/processed/hitter_seasons.csv"
    historical_path = root / "data/processed/pooled_model_comparison_v1/outer_folds.csv"
    formula_path = root / "validation/references/fangraphs_woba_audit.json"
    reference_path = root / "validation/references/fangraphs_woba_cohort_v1.json"
    evidence_path = root / "validation/references/woba_sweeney_attribution_v1.json"
    cohort = load(source).sort_values(KEYS)
    if ((len(cohort), cohort.player_id.nunique(), int(cohort.label_available.sum())) != (926, 664, 239)
            or not cohort.data_kind.eq("real").all() or not cohort.label_provisional.all()):
        raise ValueError("Expected the frozen 926-row real cohort and its 239 provisional labels")
    formula = json.loads(formula_path.read_text())["formulas"]["standard"]
    reference = json.loads(reference_path.read_text())
    references = validate_references(reference, cohort.loc[cohort.label_available])
    if len(references) != 239:
        raise ValueError("Incomplete historical independent reference")
    archive_paths = {int(year): root / f"data/shared/pitches/mlb_{year}.csv.gz"
                     for year in sorted(cohort.outcome_year.unique())}
    columns = ["batter", "events", "game_date", "game_pk", "at_bat_number", "pitch_number"]
    archives = {year: pd.read_csv(path, usecols=columns) for year, path in archive_paths.items()}

    ledger = build_outcome_ledger(cohort, archives, formula["weights"], references)
    if (int(ledger.any_mlb_pa.sum()), int(ledger.diagnostic_outcome_available.sum())) != (443, 443):
        raise ValueError("Full cohort participation accounting changed")
    cases = ledger.loc[ledger.unresolved_event_attribution].set_index(KEYS)
    for key, (game, at_bat, pitch, initial, _) in ATTRIBUTION_CASES.items():
        cases.loc[key, ["game_pk", "at_bat_number", "terminal_pitch_number", "initial_batter_id"]] = [
            game, at_bat, pitch, initial,
        ]
    outer, inner = make_folds(cohort, historical_assignments(cohort, historical_path))
    oof, tuning = evaluate_participation(aaa_features(cohort), ledger, outer, inner)
    metrics, calibration = score_predictions(oof)

    tables = {
        "diagnostic_outcome_ledger.csv": ledger,
        "unresolved_attribution.csv": cases.reset_index(),
        "outer_folds.csv": outer,
        "inner_folds.csv": inner,
        "participation_oof.csv": oof,
        "inner_logistic_scores.csv": tuning,
        "participation_metrics.csv": metrics,
        "participation_calibration.csv": calibration,
    }
    inputs = [source, formula_path, reference_path, evidence_path, *archive_paths.values()]
    if historical_path.is_file():
        inputs.append(historical_path)
    code = [
        "scripts/run_full_cohort_stage1_v1.py", "callup/full_cohort_v1.py", "callup/contract.py",
        "callup/pooled_model_comparison.py", "callup/ridge_feature_study.py", "callup/woba_audit.py",
        "callup/woba_cohort.py", "scripts/audit_woba.py",
    ]
    manifest = {
        "version": VERSION,
        "diagnostic_only_performance_outcomes": True,
        "attribution_corrections_applied": False,
        "formula": formula,
        "features": RATE_PREDICTORS,
        "regularization_c": CS,
        "seed": SEED,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "historical_folds_source": ("saved_manifest" if historical_path.is_file()
                                    else "original_splitter_replay"),
        "versions": {package: version(package) for package in ("numpy", "pandas", "scikit-learn")},
        "input_sha256": {str(path.relative_to(root)): digest(path) for path in inputs},
        "code_sha256": {path: digest(root / path) for path in code},
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        table.to_csv(output / filename, index=False)
    manifest["output_sha256"] = {filename: digest(output / filename) for filename in tables}
    (output / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return metrics


if __name__ == "__main__":
    print(run().query("scope == 'pooled'").to_string(index=False))
