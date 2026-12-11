#!/usr/bin/env python3
"""Compare player-disjoint and forward-time five-feature Ridge on identical outcomes."""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from callup.chronological_age_v1 import chronological_split
from callup.contract import load
from callup.full_cohort_context_v3 import fit_grid
from callup.full_cohort_performance_v2 import TARGET_VERSION, WEIGHT_K
from callup.full_cohort_v1 import ATTRIBUTION_CASES, aaa_features
from callup.modeling import RIDGE_ALPHAS, regression_metrics
from callup.pooled_model_comparison import INNER_FOLDS, KEYS, SEED, _assign_folds
from callup.ridge_feature_study import RATE_PREDICTORS
from scripts.audit_woba import digest
from scripts.run_chronological_age_v1 import OUTPUT as PREVIOUS
from scripts.run_full_cohort_stage1_v1 import ROOT
from scripts.run_full_cohort_stage2_v2 import OUTPUT as STAGE2
from scripts.run_full_cohort_stage3_v3 import verified_tables

OUTPUT = ROOT / "data/processed/chronological_overlap_v1"
CUTOFF = pd.Timestamp("2025-01-01")


def check_timing(cohort):
    """Validate the prior season's outcomes and cutoff-safe features for both cohorts."""
    if not cohort.prediction_date.eq((cohort.season + 1).astype(str) + "-01-01").all():
        raise ValueError("Unexpected AAA prediction cutoff")
    history = cohort.loc[cohort.season.eq(2023) & cohort.mlb_pa.gt(0)]
    first, last = (pd.to_datetime(history[c]) for c in ("mlb_first_date", "mlb_last_date"))
    if (not history.outcome_year.eq(2024).all() or first.isna().any() or last.isna().any()
            or not first.dt.year.eq(2024).all() or not last.dt.year.eq(2024).all()
            or first.gt(last).any() or not last.lt(CUTOFF).all()):
        raise ValueError("Historical MLB outcomes violate the forecast cutoff")
    return history.mlb_last_date.max()


def fit_protocol(train, score):
    """Use the archived 71-label arm's exact tuning and fit method on a supplied history."""
    if (train.duplicated(KEYS).any() or score.duplicated(KEYS).any()
            or not train.season.eq(2023).all() or not train.outcome_year.eq(2024).all()
            or not score.season.eq(2024).all() or set(score.columns) != {*KEYS, *RATE_PREDICTORS}):
        raise ValueError("Fit and score require distinct chronological keys and pre-cutoff scoring features")
    fold_rows = train[[*KEYS]].sort_values(KEYS).copy()
    fold_rows["inner_fold"] = _assign_folds(fold_rows, INNER_FOLDS, SEED)
    reviewed = train.merge(fold_rows, on=KEYS, validate="one_to_one").sort_values(KEYS)
    reviewed = reviewed.loc[reviewed.standard_woba_target.notna()]
    settings = list(product(RIDGE_ALPHAS, WEIGHT_K))
    losses = dict.fromkeys(settings, 0.0)
    if set(reviewed.inner_fold) != set(range(1, INNER_FOLDS + 1)):
        raise ValueError("Missing reviewed labels in an inner validation fold")
    for fold, held in reviewed.groupby("inner_fold"):
        learning = reviewed.loc[reviewed.inner_fold.ne(fold)]
        if set(learning.player_id) & set(held.player_id):
            raise ValueError("Player leakage inside tuning")
        for option, pred in fit_grid(learning, held, RATE_PREDICTORS, settings):
            losses[option] += np.abs(pred - held.standard_woba_target.to_numpy()).sum()
    best = min(settings, key=losses.get)
    prediction = score[KEYS].assign(
        ridge=next(fit_grid(reviewed, score, RATE_PREDICTORS, [best]))[1],
        mean=reviewed.standard_woba_target.mean(),
        median=reviewed.standard_woba_target.median(),
    )
    tuning = pd.DataFrame([{"alpha": a, "k": k, "selected": (a, k) == best,
                            "inner_mae": loss / len(reviewed), "reviewed_rows": len(reviewed)}
                           for (a, k), loss in losses.items()])
    return prediction, tuning, fold_rows


def summarize(predictions):
    reviewed = predictions.loc[predictions.standard_woba_target.notna()]
    groups = [("all", reviewed)]
    for col in ["returning_2023_aaa", "historical_239"]:
        groups.extend((name, reviewed.loc[reviewed[col].eq(flag)]) for name, flag in
                      zip(("returning", "new_to_2023_cohort") if col == "returning_2023_aaa"
                          else ("75+", "1–74"), (True, False), strict=True))
    metrics, differences = [], []
    for label, rows in groups:
        y = rows.standard_woba_target
        scores = {}
        for population in ["A", "B"]:
            for model in ["ridge", "mean", "median"]:
                key = f"{population}_{model}"
                scores[key] = {**regression_metrics(y, rows[key]), "bias": (rows[key] - y).mean()}
                metrics.append({"group": label, "rows": len(rows), "protocol": population,
                                "model": model, **scores[key]})
        pairs = [(f"B_{m}", f"A_{m}") for m in ["ridge", "mean", "median"]]
        pairs.extend((f"{p}_ridge", f"{p}_{m}") for p in ["A", "B"] for m in ["mean", "median"])
        for model, baseline in pairs:
            differences.append({"group": label, "rows": len(rows), "model": model, "reference": baseline,
                                **{f"delta_{key}": scores[model][key] - scores[baseline][key]
                                   for key in ["mae", "rmse", "r2", "bias"]
                                   if scores[model][key] is not None and scores[baseline][key] is not None}})
    return pd.DataFrame(metrics), pd.DataFrame(differences)


def run(output=OUTPUT):
    if output.resolve() != OUTPUT and output.exists() and any(output.iterdir()):
        raise ValueError("Use the overlap experiment directory or an empty output directory")
    (ledger,), ledger_inputs = verified_tables(STAGE2, ["conditional_target_ledger.csv"])
    (prior, prior_folds, prior_settings), prior_inputs = verified_tables(
        PREVIOUS, ["test_predictions.csv", "inner_folds.csv", "selected_settings.csv"]
    )
    source = ROOT / "data/shared/processed/hitter_seasons.csv"
    if digest(source) != json.loads(ledger_inputs[0].read_text())["input_sha256"][str(source.relative_to(ROOT))]:
        raise ValueError("Shared cohort differs from the approved target source")
    cohort = load(source)
    last_mlb = check_timing(cohort)
    features = aaa_features(cohort).reset_index()
    roles = chronological_split(ledger).sort_values(KEYS)
    pd.testing.assert_frame_equal(roles[KEYS].reset_index(drop=True),
                                  features[KEYS].sort_values(KEYS).reset_index(drop=True))
    observed = roles.standard_woba_target.notna()
    flagged = roles.loc[roles.unresolved_event_attribution, KEYS]
    if (not roles.target_version.eq(TARGET_VERSION).all()
            or not observed.eq(roles.any_mlb_pa & ~roles.unresolved_event_attribution).all()
            or set(flagged.itertuples(index=False, name=None)) != set(ATTRIBUTION_CASES)):
        raise ValueError("Reviewed target policy differs from established experiments")
    splits = {"A": roles.loc[roles.chronological_role.eq("train")],
              "B": roles.loc[roles.season.eq(2023)]}
    test = roles.loc[roles.chronological_role.eq("test")]
    if (len(roles), roles.player_id.nunique(), len(splits["A"]), len(splits["B"]), len(test),
            int(test.standard_woba_target.count())) != (926, 664, 208, 470, 456, 228):
        raise ValueError("Unexpected cohort or split sizes")
    if set(splits["A"].player_id) & set(test.player_id):
        raise ValueError("Original benchmark contains overlapping players")
    score = test[KEYS].merge(features, on=KEYS, validate="one_to_one")
    prediction = score[KEYS].copy()
    tuning, folds, counts = [], [], []
    for arm, train in splits.items():
        reviewed = train.standard_woba_target.notna()
        if int(reviewed.sum()) != {"A": 71, "B": 213}[arm]:
            raise ValueError("Unexpected number of reviewed training labels")
        with threadpool_limits(limits=1):
            fitted, scores, inner = fit_protocol(train.merge(features, on=KEYS, validate="one_to_one"), score)
        prediction = prediction.merge(fitted.rename(columns={c: f"{arm}_{c}" for c in ["ridge", "mean", "median"]}),
                                      on=KEYS, validate="one_to_one")
        if arm == "A":
            pd.testing.assert_frame_equal(inner.reset_index(drop=True), prior_folds.reset_index(drop=True))
            original = prior_settings.loc[prior_settings.model.eq("C"), ["alpha", "k"]].to_numpy()
            np.testing.assert_array_equal(scores.loc[scores.selected, ["alpha", "k"]].to_numpy(), original)
        tuning.append(scores.assign(protocol=arm))
        folds.append(inner.assign(protocol=arm))
        counts.append({"protocol": arm, "training_rows": len(train), "reviewed": int(reviewed.sum()),
                       "reviewed_1_74": int((reviewed & ~train.historical_239).sum()),
                       "reviewed_75plus": int((reviewed & train.historical_239).sum()),
                       "labeled_returning_players": int((reviewed & train.player_id.isin(test.player_id)).sum())})

    evaluation = prediction.merge(
        test[[*KEYS, "standard_woba_target", "historical_239", "official_mlb_pa",
              "unresolved_event_attribution", "review_status"]], on=KEYS, validate="one_to_one"
    )
    evaluation["returning_2023_aaa"] = evaluation.player_id.isin(splits["B"].player_id)
    evaluation["reviewed_2024_mlb_training_line"] = evaluation.player_id.isin(
        splits["B"].loc[splits["B"].standard_woba_target.notna(), "player_id"]
    )
    matched = evaluation.merge(prior[[*KEYS, "standard_woba_target", "C", "expanded_mean", "expanded_median"]],
                               on=KEYS, validate="one_to_one", suffixes=("", "_prior"))
    if len(matched) != len(evaluation) or len(matched) != len(prior):
        raise ValueError("Test roster differs from the original chronological benchmark")
    np.testing.assert_allclose(
        matched[["standard_woba_target", "A_ridge", "A_mean", "A_median"]],
        matched[["standard_woba_target_prior", "C", "expanded_mean", "expanded_median"]], atol=1e-12, rtol=0,
    )
    metrics, differences = summarize(evaluation)
    tables = {"test_predictions.csv": evaluation, "metrics.csv": metrics, "paired_differences.csv": differences,
              "inner_scores.csv": pd.concat(tuning), "inner_folds.csv": pd.concat(folds),
              "training_counts.csv": pd.DataFrame(counts)}
    paths = [source, *ledger_inputs, *prior_inputs, Path(__file__).resolve(), ROOT / "callup/full_cohort_context_v3.py",
             ROOT / "callup/modeling.py", ROOT / "callup/full_cohort_performance_v2.py",
             ROOT / "callup/pooled_model_comparison.py", ROOT / "callup/full_cohort_v1.py"]
    manifest = {
        "version": OUTPUT.name, "target_version": TARGET_VERSION, "cutoff": str(CUTOFF.date()),
        "last_reviewable_training_archive_event_date": last_mlb,
        "features": RATE_PREDICTORS, "ridge_alphas": RIDGE_ALPHAS, "weight_grid_k": WEIGHT_K,
        "tuning": "Four grouped inner folds, pooled MAE, D/(D+k) normalized on each fit",
        "seed": SEED, "group_definition": "Returning means any AAA line in the complete 2023 cohort",
        "input_and_code_sha256": {str(path.relative_to(ROOT)): digest(path) for path in paths},
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    manifest["output_sha256"] = {name: digest(output / name) for name in tables}
    (output / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return metrics


if __name__ == "__main__":
    print(run().to_string(index=False))
