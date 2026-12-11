#!/usr/bin/env python3
"""Reproduce the complete Issue #16 regression comparison from local caches."""
from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from callup.aaa_feature_ablation_v6 import park_background, park_reference, validate_features
from callup.aaa_predictors_v1 import rate
from callup.contract import load
from callup.full_cohort_context_v3 import FIXED_WEIGHTS
from callup.full_cohort_performance_v2 import TARGET_VERSION
from callup.full_cohort_v1 import aaa_features
from callup.issue16_comparison_v1 import (
    ALTERNATIVES,
    CONSTANTS,
    ESTIMATOR_SETTINGS,
    FEATURES,
    GRIDS,
    RIDGES,
    aligned_features,
    predict_models,
    summarize,
    tune_models,
    validated_history,
)
from callup.modeling import labeled_partitions
from callup.pooled_model_comparison import KEYS, SEED
from scripts.audit_woba import digest
from scripts.build_aaa_predictors_v1 import OUTPUT as AAA
from scripts.run_chronological_overlap_v1 import check_timing
from scripts.run_full_cohort_stage2_v2 import OUTPUT as STAGE2
from scripts.run_full_cohort_stage3_v3 import OUTPUT as STAGE3
from scripts.run_full_cohort_stage3_v3 import ROOT, verified_tables
from scripts.run_full_data_regression_v1 import OUTPUT as FULL_DATA

OUTPUT = ROOT / "data/processed/issue16_comparison_v1"
SOURCE = ROOT / "data/shared/processed/hitter_seasons.csv"
INPUT_LOCK = ROOT / "validation/references/issue16_comparison_inputs_v1.json"
MODELS = (*RIDGES, *ALTERNATIVES)
EXPECTED_ORIGINAL_SHA = "5715a003e98e5c42c3eafab7bc32a36085da3fa5080f57c1a3db9a7a6c34cc36"


def expanded_builder(cohort, rates, integrated, exposure, venues, totals):
    """Prepare fold-specific references from the validated Stage 6 feature release."""
    validate_features(integrated, cohort)
    ref_columns = ["age_relative_to_league", "aaa_park_context_factor"]
    fixed = [c for c in FEATURES["expanded"] if c not in [*FEATURES["rates"], *ref_columns]]
    base = aligned_features(rates, integrated[[*KEYS, *fixed, "age_at_aaa_midseason", "aaa_park_exposure_d"]])
    age = exposure.merge(base[[*KEYS, "age_at_aaa_midseason"]], on=KEYS, validate="many_to_one")
    age["age_sum"] = age.pa * age.age_at_aaa_midseason
    park_data = {}
    for year, year_rows in base.groupby("season"):
        year_venues = venues.loc[venues.season.eq(year)]
        background = park_background(totals.loc[totals.season.eq(year)], year_venues)
        park_data[year] = (year_rows, year_venues, background)

    def materialize(train, score):
        if not train.season.eq(2023).all() or not score.season.isin([2023, 2024]).all():
            raise ValueError("Unexpected expanded-feature seasons")
        fit_age = age.merge(train[KEYS], on=KEYS, validate="many_to_one").dropna(subset="age_sum")
        league = fit_age.groupby("batting_league")[["pa", "age_sum"]].sum()
        reference = rate(league.age_sum, league.pa)
        matched = age.join(reference.rename("mean_age"), on="batting_league")
        matched["supported"] = matched.pa.where(matched.mean_age.notna(), 0)
        matched["reference_sum"] = matched.mean_age * matched.pa
        sums = matched.groupby(KEYS)[["pa", "supported", "reference_sum"]].sum()
        mean_age = rate(sums.reference_sum, sums.supported).where(sums.pa.eq(sums.supported))
        features = base.join(mean_age.rename("mean_age"), on=KEYS)
        features["age_relative_to_league"] = features.age_at_aaa_midseason - features.mean_age
        # Historical folds use fitting players only. The 2024 park reference uses
        # only the fixed noncohort AAA background, which predates the forecast.
        parks = pd.concat([
            park_reference(*park_data[year], set(train.player_id) if year == 2023 else set())
            for year in sorted(set(score.season) | {2023})
        ])
        ready = features.merge(parks, on=KEYS, validate="one_to_one")[[*KEYS, *FEATURES["expanded"]]]
        feature_train = train.drop(columns=FEATURES["rates"], errors="ignore")
        return aligned_features(feature_train, ready), aligned_features(score, ready)

    return materialize


def original_folds(train, archive):
    folds = np.zeros(len(train), dtype=int)
    for fold, (_, held) in enumerate(GroupKFold(n_splits=5).split(train, groups=train.player_id), 1):
        folds[held] = fold
    archived = archive.loc[
        archive.scope.eq("outer_and_final_tuning") & archive.role.eq("validation"),
        [*KEYS, "fold"],
    ].assign(inner_fold=lambda rows: rows.fold + 1).drop(columns="fold")
    def order(rows):
        return rows.sort_values(KEYS).reset_index(drop=True)

    pd.testing.assert_frame_equal(order(train[KEYS].assign(inner_fold=folds)), order(archived))
    return folds


def run_original(cohort, ledger, folds_path):
    train, test = labeled_partitions(cohort)
    train = aligned_features(train, ledger[[*KEYS, "woba_denominator"]])
    train = train.rename(columns={"mlb_woba": "standard_woba_target"})
    train["inner_fold"] = original_folds(train, pd.read_csv(folds_path))
    predictions = test[[*KEYS, "outcome_year", "mlb_woba"]].rename(columns={"mlb_woba": "standard_woba_target"})
    tuning, cv = [], []
    for rep, models in [("constants", CONSTANTS), ("raw", MODELS)]:
        settings, scores, oof = tune_models(train, rep, models, original=True)
        fitted = predict_models(train, test, rep, settings)
        predictions = aligned_features(predictions, fitted)
        tuning.append(scores)
        cv.append(oof.assign(representation=rep))
    all_scores = pd.concat(tuning, ignore_index=True)
    metrics, paired = summarize(predictions, all_scores, len(train), original=True)
    # The documented PR #13 outputs identify the exact original control fit.
    constants = metrics.set_index("model")
    np.testing.assert_allclose(constants.loc[["mean", "ridge"], "mae"],
                               [.0351065094, .0350101245], rtol=0, atol=1e-10)
    return {
        "metrics.csv": metrics,
        "predictions.csv": predictions.rename(columns={"standard_woba_target": "provisional_mlb_woba"}),
        "cv_predictions.csv": pd.concat(cv, ignore_index=True).rename(
            columns={"standard_woba_target": "provisional_mlb_woba"}
        ),
        "tuning.csv": all_scores,
        "paired_differences.csv": paired,
        "folds.csv": train[[*KEYS, "inner_fold"]],
    }


def verify_frozen_inputs():
    """Check the exact archived inputs without fitting or writing outputs."""
    inputs = json.loads(INPUT_LOCK.read_text())
    problems = []
    for name, expected in inputs.items():
        path = ROOT / name
        if not path.is_file():
            problems.append(f"Missing: {name}")
        elif digest(path) != expected:
            problems.append(f"Checksum mismatch: {name}")
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Verified {len(inputs)} frozen input files.")


def run():
    (ledger,), target_paths = verified_tables(STAGE2, ["conditional_target_ledger.csv"])
    (folds, archived), fold_paths = verified_tables(FULL_DATA, ["inner_folds.csv", "test_predictions.csv"])
    (history,), history_paths = verified_tables(STAGE3, ["pre_cutoff_features.csv"])
    (integrated, exposure, venues, totals), feature_paths = verified_tables(
        AAA, ["integrated_features.csv", "league_player_exposure.csv", "player_venue_factors.csv", "park_factors.csv"]
    )
    source_sha = digest(SOURCE)
    for manifest in (target_paths[0], feature_paths[0]):
        if source_sha != json.loads(manifest.read_text())["input_sha256"][str(SOURCE.relative_to(ROOT))]:
            raise ValueError("Shared cohort differs from a frozen input")
    cohort = load(SOURCE)
    latest = check_timing(cohort)
    rates = aaa_features(cohort).reset_index()
    for frame in (ledger, history, integrated):
        pd.testing.assert_frame_equal(
            cohort[KEYS].sort_values(KEYS).reset_index(drop=True),
            frame[KEYS].sort_values(KEYS).reset_index(drop=True),
        )
    if (len(ledger) != 926 or ledger.player_id.nunique() != 664
            or not ledger.target_version.eq(TARGET_VERSION).all()
            or not ledger.standard_woba_target.notna().eq(
                ledger.any_mlb_pa & ~ledger.unresolved_event_attribution
            ).all()):
        raise ValueError("Unexpected reviewed target population")
    rows = aligned_features(ledger.sort_values(KEYS), validated_history(history))
    rows = aligned_features(rows, cohort[[*KEYS, "prediction_date", *FEATURES["raw"]]])
    rows = aligned_features(rows, rates.drop(columns="aaa_pa"))
    observed = rows.loc[rows.standard_woba_target.notna()]
    train = aligned_features(observed.loc[observed.season.eq(2023)], folds)
    test = observed.loc[observed.season.eq(2024)]
    if (len(train), len(test)) != (213, 228) or not observed.woba_denominator.gt(0).all():
        raise ValueError("Unexpected chronological sample or target exposure")
    materialize = expanded_builder(cohort, rates, integrated, exposure, venues, totals)

    settings, tuning, cv = {}, [], []

    def tune(rep, models, prepare=None):
        settings[rep], scores, oof = tune_models(train, rep, models, materialize=prepare)
        tuning.append(scores)
        cv.append(oof.assign(representation=rep))

    original_path = ROOT / "data/processed/ridge_regularization_sensitivity_v1/fold_assignments.csv"
    original = None
    with threadpool_limits(limits=1):
        tune("constants", CONSTANTS)
        tune("history", ["prior_blend"])
        tune("raw", MODELS)
        tune("rates", MODELS)
        non_ridge = tuning[-1].loc[lambda df: df.selected & df.model.isin(ALTERNATIVES)]
        finalists = non_ridge.sort_values("selection_mae", kind="stable").model.head(2).tolist()
        tune("expanded", ["ridge", *finalists], materialize)
        predictions = test[[*KEYS, "outcome_year", "standard_woba_target", "woba_denominator",
                            "official_mlb_pa", "prior_mlb_observed", *FEATURES["history"]]].copy()
        for rep, selected in settings.items():
            fitted = predict_models(train, test[[*KEYS, *FEATURES[rep]]] if rep != "expanded" else test[KEYS],
                                    rep, selected, materialize if rep == "expanded" else None)
            predictions = aligned_features(predictions, fitted)
        if source_sha == EXPECTED_ORIGINAL_SHA and original_path.is_file():
            original = run_original(cohort, ledger, original_path)

    check = predictions.merge(archived, on=KEYS, suffixes=("", "_archived"), validate="one_to_one")
    if len(check) != len(predictions) or len(check) != archived.standard_woba_target.count():
        raise ValueError("Archived chronological evaluation differs")
    np.testing.assert_allclose(
        check[["rates__ridge", "rates__reliability_ridge", "constants__mean", "constants__median",
               "standard_woba_target"]],
        check[["unweighted", "weighted", "mean", "median", "standard_woba_target_archived"]],
        rtol=0, atol=1e-12,
    )

    all_scores = pd.concat(tuning, ignore_index=True)
    metrics, paired = summarize(predictions, all_scores, len(train))
    coverage = observed.groupby("season").agg(
        labels=("player_id", "size"), prior_batting=("prior_mlb_observed", "sum"),
        prior_rate=("prior_mlb_woba_fixed", "count"), min_d=("prior_mlb_d", "min"),
        p25_d=("prior_mlb_d", lambda d: d.quantile(.25)), median_d=("prior_mlb_d", "median"),
        p75_d=("prior_mlb_d", lambda d: d.quantile(.75)), max_d=("prior_mlb_d", "max"),
    ).reset_index()
    tables = {
        "metrics.csv": metrics, "paired_differences.csv": paired, "test_predictions.csv": predictions,
        "tuning.csv": all_scores, "cv_predictions.csv": pd.concat(cv, ignore_index=True),
        "folds.csv": folds, "history_coverage.csv": coverage,
        "row_roles.csv": rows[[*KEYS, "outcome_year", "prediction_date", "any_mlb_pa", "participation_role",
                               "conditional_role", "review_status", "prior_mlb_observed", *FEATURES["history"]]]
        .assign(chronological_role=np.where(rows.season.eq(2023), "train", "test")),
    }
    manifest = {
        "version": OUTPUT.name, "evaluation": "exploratory chronological evaluation",
        "target_version": TARGET_VERSION, "cutoffs": ["2024-01-01", "2025-01-01"],
        "last_training_outcome_date": latest, "seed": SEED,
        "chronological_player_overlap": len(set(train.player_id) & set(test.player_id)),
        "archive_ridge_controls_matched_atol": 1e-12,
        "validation": "Four archived grouped folds. Pooled CV MAE for selection, RMSE secondary.",
        "original_replication": (
            "Provisional labels, PR #13 frozen split and exact five folds, equal-fold CV MAE"
            if original is not None else "Skipped: original shared hash or saved folds unavailable"
        ),
        "features": FEATURES, "grids": GRIDS, "selected": settings, "expanded_finalists": finalists,
        "fixed_estimator_settings": ESTIMATOR_SETTINGS,
        "preprocessing": ("Fold-fit median imputation. StandardScaler for linear models and MLP. "
                          "MLP also scales training targets. Trees use unscaled inputs."),
        "prior_event_weights": FIXED_WEIGHTS,
        "prior_coverage": "2023 archive for training, 2023–2024 archives for test",
        "weights": "D = AB + uBB + HBP + SF. Exposure uses D/mean(D); reliability uses normalized D/(D+k).",
        "intervals": "Paired 2000-replicate percentile bootstrap over fixed test predictions",
        "dependencies": {pkg: version(pkg) for pkg in ("numpy", "pandas", "scikit-learn")},
        "input_and_code_sha256": {
            str(path.relative_to(ROOT)): digest(path)
            for path in [SOURCE, *target_paths, *fold_paths, *history_paths, *feature_paths,
                         Path(__file__).resolve(), ROOT / "callup/issue16_comparison_v1.py",
                         *([original_path] if original is not None else [])]
        },
    }
    if original is not None:
        tables.update({f"original_issue_replication/{name}": frame for name, frame in original.items()})
    for name, frame in tables.items():
        path = OUTPUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    manifest["output_sha256"] = {name: digest(OUTPUT / name) for name in tables}
    (OUTPUT / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-inputs-only", action="store_true",
                        help="Check the exact archived input hashes without fitting")
    if parser.parse_args().verify_inputs_only:
        verify_frozen_inputs()
    else:
        print(run().query("group == 'all'").to_string(index=False))
