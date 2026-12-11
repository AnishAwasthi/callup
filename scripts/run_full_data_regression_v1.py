#!/usr/bin/env python3
"""Compare weighted and unweighted Ridge on the frozen forward-time cohort."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from callup.contract import load
from callup.full_cohort_context_v3 import fit_grid
from callup.full_cohort_performance_v2 import TARGET_VERSION, WEIGHT_K
from callup.full_cohort_v1 import aaa_features
from callup.modeling import RIDGE_ALPHAS, regression_metrics
from callup.pooled_model_comparison import INNER_FOLDS, KEYS
from callup.ridge_feature_study import RATE_PREDICTORS
from scripts.audit_woba import digest
from scripts.run_chronological_overlap_v1 import CUTOFF, check_timing, fit_protocol
from scripts.run_chronological_overlap_v1 import OUTPUT as OVERLAP
from scripts.run_full_cohort_stage1_v1 import ROOT
from scripts.run_full_cohort_stage2_v2 import OUTPUT as STAGE2
from scripts.run_full_cohort_stage3_v3 import verified_tables

OUTPUT = ROOT / "data/processed/full_data_regression_v1"


def fit_unweighted(train, score, inner):
    if (not train.season.eq(2023).all() or not train.outcome_year.eq(2024).all()
            or not score.season.eq(2024).all() or set(score) != {*KEYS, *RATE_PREDICTORS}
            or score.duplicated(KEYS).any() or train.duplicated(KEYS).any()):
        raise ValueError("Expected cutoff-safe training and scoring rows")
    rows = train.merge(inner, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if (not rows._merge.eq("both").all() or rows.groupby("player_id").inner_fold.nunique().ne(1).any()):
        raise ValueError("Inner folds do not align with player groups")
    reviewed = rows.loc[rows.standard_woba_target.notna()].sort_values(KEYS)
    if set(reviewed.inner_fold) != set(range(1, INNER_FOLDS + 1)):
        raise ValueError("Missing reviewed labels in an inner fold")
    options = [(alpha, 0) for alpha in RIDGE_ALPHAS]
    losses = dict.fromkeys(options, 0.0)
    for fold, held in reviewed.groupby("inner_fold"):
        fitting = reviewed.loc[reviewed.inner_fold.ne(fold)]
        for setting, p in fit_grid(fitting, held, RATE_PREDICTORS, options):
            losses[setting] += np.abs(p - held.standard_woba_target.to_numpy()).sum()
    best = min(options, key=losses.get)
    tuning = pd.DataFrame([{"alpha": a, "k": None, "selected": (a, k) == best,
                            "inner_mae": loss / len(reviewed), "reviewed_rows": len(reviewed)}
                           for (a, k), loss in losses.items()])
    return next(fit_grid(reviewed, score, RATE_PREDICTORS, [best]))[1], tuning


def summarize(oof):
    reviewed = oof.loc[oof.standard_woba_target.notna()]
    groups = [("all", reviewed), ("1–74", reviewed.loc[reviewed.official_mlb_pa.between(1, 74)]),
              ("75+", reviewed.loc[reviewed.official_mlb_pa.ge(75)]),
              ("300+", reviewed.loc[reviewed.official_mlb_pa.ge(300)])]
    metrics, differences = [], []
    for name, group in groups:
        scores = {}
        y = group.standard_woba_target
        for model in ["unweighted", "weighted", "mean", "median"]:
            p = group[model]
            scores[model] = {**regression_metrics(y, p), "bias": (p - y).mean()}
            metrics.append({"group": name, "rows": len(group), "model": model,
                            "prediction_std": p.std(ddof=0) if p.nunique() > 1 else 0.0, **scores[model]})
        for model, against in [("unweighted", ["weighted", "mean", "median"]),
                               ("weighted", ["mean", "median"])]:
            for reference in against:
                differences.append({"group": name, "rows": len(group), "model": model, "reference": reference,
                                    **{f"delta_{key}": scores[model][key] - scores[reference][key]
                                       for key in ["mae", "rmse", "r2", "bias"]
                                       if scores[model][key] is not None and scores[reference][key] is not None}})
    return pd.DataFrame(metrics), pd.DataFrame(differences)


def run(output=OUTPUT):
    if output.resolve() != OUTPUT and output.exists() and any(output.iterdir()):
        raise ValueError("Use the full-data experiment directory or an empty output directory")
    (ledger,), ledger_inputs = verified_tables(STAGE2, ["conditional_target_ledger.csv"])
    (previous, archived_folds), overlap_inputs = verified_tables(OVERLAP, ["test_predictions.csv", "inner_folds.csv"])
    source = ROOT / "data/shared/processed/hitter_seasons.csv"
    versioned = json.loads(ledger_inputs[0].read_text())
    if digest(source) != versioned["input_sha256"][str(source.relative_to(ROOT))]:
        raise ValueError("Shared cohort differs from the reviewed target source")
    cohort = load(source)
    latest = check_timing(cohort)
    predictors = aaa_features(cohort).reset_index()
    targets = ledger.sort_values(KEYS)
    pd.testing.assert_frame_equal(targets[KEYS].reset_index(drop=True),
                                  predictors[KEYS].sort_values(KEYS).reset_index(drop=True))
    if ((len(targets), targets.player_id.nunique()) != (926, 664)
            or not targets.target_version.eq(TARGET_VERSION).all()
            or not targets.standard_woba_target.notna().eq(
                targets.any_mlb_pa & ~targets.unresolved_event_attribution
            ).all()):
        raise ValueError("Unexpected cohort or outcome definition")
    train = targets.loc[targets.season.eq(2023)].merge(predictors, on=KEYS, validate="one_to_one")
    test = targets.loc[targets.season.eq(2024)]
    if (len(train), len(test), int(train.standard_woba_target.count()),
            int(test.standard_woba_target.count())) != (470, 456, 213, 228):
        raise ValueError("Forward-time cohort differs from the previous comparison")
    score = test[KEYS].merge(predictors, on=KEYS, validate="one_to_one")
    inner = archived_folds.loc[archived_folds.protocol.eq("B")].drop(columns="protocol").reset_index(drop=True)
    with threadpool_limits(limits=1):
        weighted, weighted_grid, folds = fit_protocol(train, score)
        pd.testing.assert_frame_equal(folds.reset_index(drop=True), inner)
        unweighted, unweighted_grid = fit_unweighted(train, score, inner)
    oof = weighted.rename(columns={"ridge": "weighted"}).assign(unweighted=unweighted).merge(
        test[[*KEYS, "standard_woba_target", "official_mlb_pa", "historical_239", "review_status",
              "unresolved_event_attribution"]], on=KEYS, validate="one_to_one"
    )
    match = oof.merge(previous[[*KEYS, "B_ridge", "B_mean", "B_median", "standard_woba_target"]],
                      on=KEYS, validate="one_to_one", suffixes=("", "_archived"))
    if len(match) != len(oof) or len(match) != len(previous):
        raise ValueError("Test roster differs from the archived forward-time run")
    np.testing.assert_allclose(
        match[["weighted", "mean", "median", "standard_woba_target"]],
        match[["B_ridge", "B_mean", "B_median", "standard_woba_target_archived"]], rtol=0, atol=1e-12,
    )
    metrics, differences = summarize(oof)
    tables = {
        "test_predictions.csv": oof, "metrics.csv": metrics, "paired_differences.csv": differences,
        "inner_folds.csv": inner,
        "inner_scores.csv": pd.concat([unweighted_grid.assign(model="unweighted"),
                                      weighted_grid.assign(model="weighted")], ignore_index=True),
        "row_roles.csv": targets[[*KEYS, "outcome_year", "participation_role", "conditional_role",
                                  "review_status"]].assign(chronological_role=np.where(
                                      targets.season.eq(2023), "train", "test"
                                  )),
    }
    inputs = [source, *ledger_inputs, *overlap_inputs, Path(__file__).resolve(),
              ROOT / "scripts/run_chronological_overlap_v1.py", ROOT / "callup/full_cohort_context_v3.py",
              ROOT / "callup/full_cohort_performance_v2.py", ROOT / "callup/modeling.py"]
    manifest = {
        "version": OUTPUT.name, "cutoff": str(CUTOFF.date()), "latest_training_mlb_date": latest,
        "target_version": TARGET_VERSION, "predictors": RATE_PREDICTORS,
        "alphas": RIDGE_ALPHAS, "weighted_k": WEIGHT_K,
        "tuning": "Same archived four player-grouped training folds; pooled inner MAE",
        "weighting": "Weighted arm uses D/(D+k), normalized to fitting-row mean one",
        "prediction_std": "Population standard deviation over each evaluation group",
        "input_and_code_sha256": {str(path.relative_to(ROOT)): digest(path) for path in inputs},
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    manifest["output_sha256"] = {name: digest(output / name) for name in tables}
    (output / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return metrics


if __name__ == "__main__":
    print(run().to_string(index=False))
