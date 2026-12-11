"""Stage-one nested evaluation of the provisional pooled labeled cohort."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from callup.contract import FEATURE_INPUTS
from callup.modeling import (
    RIDGE_ALPHAS,
    labeled_partitions,
    regression_metrics,
    ridge_pipeline,
    select_features,
)

KEYS = ["player_id", "season"]
PROVENANCE = [*KEYS, "outcome_year", "split"]
SEED = 1601
OUTER_FOLDS = 5
INNER_FOLDS = 4
SCALING_ATOL = 1e-10


def pooled_cohort(frame):
    """Validate the frozen source contract, then include all available eligible labels."""
    labeled_partitions(frame)
    if not frame.label_provisional.all():
        raise ValueError("Pooled v1 requires the original provisional label definition")
    return (
        frame.loc[frame.outcome_eligible & frame.label_available]
        .sort_values(KEYS)
        .reset_index(drop=True)
    )


def _assign_folds(rows, n_folds, seed):
    """Shuffle IDs within season profiles and distribute them round-robin."""
    profiles = rows.groupby("player_id").season.agg(lambda seasons: tuple(sorted(seasons)))
    if len(profiles) < n_folds:
        raise ValueError("Too few player groups for cross-validation")
    rng = np.random.default_rng(seed)
    assignments = {}
    position = 0
    for _, group in profiles.groupby(profiles):
        players = group.index
        for player in rng.permutation(players):
            assignments[player] = position % n_folds + 1
            position += 1
    return rows.player_id.map(assignments)


def fold_manifests(cohort, seed=SEED):
    """Return one outer assignment per row and one inner assignment per outer-fit row."""
    outer = cohort[PROVENANCE].copy()
    outer["outer_fold"] = _assign_folds(outer, OUTER_FOLDS, seed)
    inner_parts = []
    for outer_fold in range(1, OUTER_FOLDS + 1):
        inner = outer.loc[outer.outer_fold.ne(outer_fold), PROVENANCE].copy()
        inner["outer_fold"] = outer_fold
        inner["inner_fold"] = _assign_folds(inner, INNER_FOLDS, seed + outer_fold)
        inner_parts.append(inner)
    return outer, pd.concat(inner_parts, ignore_index=True)


def _check_assignment(manifest, expected, column, n_folds):
    if manifest.duplicated(KEYS).any() or set(manifest[column]) != set(range(1, n_folds + 1)):
        raise ValueError(f"Invalid {column} coverage")
    actual = manifest[PROVENANCE].sort_values(KEYS).reset_index(drop=True)
    wanted = expected[PROVENANCE].sort_values(KEYS).reset_index(drop=True)
    if not actual.equals(wanted):
        raise ValueError(f"{column} observations differ from the expected cohort")
    if manifest.groupby("player_id")[column].nunique().ne(1).any():
        raise ValueError(f"Player crosses {column} assignments")


def validate_manifests(cohort, outer, inner):
    """Assert full observation coverage and player disjointness at both levels."""
    _check_assignment(outer, cohort, "outer_fold", OUTER_FOLDS)
    if set(inner.outer_fold) != set(outer.outer_fold):
        raise ValueError("Inner manifest must cover every outer fit")
    for outer_fold, assignments in inner.groupby("outer_fold"):
        expected = outer.loc[outer.outer_fold.ne(outer_fold)]
        _check_assignment(assignments, expected, "inner_fold", INNER_FOLDS)


def fit_checked_ridge(rows, alpha):
    """Fit only supplied rows and verify their transformed population moments."""
    features = select_features(rows)
    model = ridge_pipeline().set_params(ridge__alpha=alpha)
    model.fit(features, rows.mlb_woba)
    transformed = model[:-1].transform(features)
    nonconstant = model.named_steps["scaler"].var_ > 0
    means = transformed.mean(axis=0)
    deviations = transformed.std(axis=0, ddof=0)
    np.testing.assert_allclose(means, 0, atol=SCALING_ATOL, rtol=0)
    np.testing.assert_allclose(deviations, nonconstant.astype(float), atol=SCALING_ATOL, rtol=0)
    return model, {
        "standardized_mean": dict(zip(FEATURE_INPUTS, means.tolist(), strict=True)),
        "standardized_population_sd": dict(zip(FEATURE_INPUTS, deviations.tolist(), strict=True)),
        "constant_features": [name for name, varies in zip(FEATURE_INPUTS, nonconstant, strict=True) if not varies],
    }


def _tune(fitting, inner):
    checks = []
    scores = []
    for alpha in RIDGE_ALPHAS:
        absolute_error = 0.0
        for inner_fold in range(1, INNER_FOLDS + 1):
            is_validation = inner.eq(inner_fold)
            train = fitting.loc[~is_validation]
            validation = fitting.loc[is_validation]
            model, check = fit_checked_ridge(train, alpha)
            checks.append({"inner_fold": inner_fold, "alpha": alpha, **check})
            predictions = model.predict(select_features(validation))
            absolute_error += math.fsum(abs(validation.mlb_woba - predictions))
        scores.append({"alpha": alpha, "pooled_inner_mae": absolute_error / len(fitting)})
    best = min(scores, key=lambda row: (row["pooled_inner_mae"], -row["alpha"]))
    return best["alpha"], scores, checks


def _summarize(rows, prediction):
    return {
        **regression_metrics(rows.y_true, rows[prediction]),
        "prediction_population_sd": float(rows[prediction].std(ddof=0)) if rows[prediction].nunique() > 1 else 0.0,
        "prediction_min": float(rows[prediction].min()),
        "prediction_max": float(rows[prediction].max()),
    }


def evaluate(cohort, outer, inner):
    """Use saved assignments for both models and return paired outer predictions."""
    validate_manifests(cohort, outer, inner)
    rows = cohort.merge(outer, on=PROVENANCE, validate="one_to_one").sort_values(KEYS)
    folds = []
    predictions = []
    for outer_fold in range(1, OUTER_FOLDS + 1):
        is_validation = rows.outer_fold.eq(outer_fold)
        fitting, validation = rows.loc[~is_validation], rows.loc[is_validation]
        assignments = inner.loc[inner.outer_fold.eq(outer_fold), [*KEYS, "inner_fold"]]
        fitting = fitting.merge(assignments, on=KEYS, validate="one_to_one")
        alpha, scores, checks = _tune(fitting, fitting.inner_fold)
        model, check = fit_checked_ridge(fitting, alpha)
        scored = validation[[*PROVENANCE, "outer_fold"]].copy()
        scored["y_true"] = validation.mlb_woba
        scored["training_average"] = math.fsum(fitting.mlb_woba) / len(fitting)
        scored["ridge"] = model.predict(select_features(validation))
        predictions.append(scored)
        ridge = model.named_steps["ridge"]
        folds.append({
            "outer_fold": outer_fold,
            "fitting_rows": len(fitting),
            "fitting_players": fitting.player_id.nunique(),
            "validation_rows": len(validation),
            "validation_players": validation.player_id.nunique(),
            "observed_population_sd": float(scored.y_true.std(ddof=0)),
            "training_average": _summarize(scored, "training_average"),
            "ridge": _summarize(scored, "ridge"),
            "selected_alpha": alpha,
            "alpha_boundary": {min(RIDGE_ALPHAS): "low", max(RIDGE_ALPHAS): "high"}.get(alpha),
            "inner_scores": scores,
            "inner_scaling_checks": checks,
            "outer_scaling_check": check,
            "fitting_medians": dict(zip(FEATURE_INPUTS, model.named_steps["imputer"].statistics_.tolist(), strict=True)),
            "standardized_coefficients": dict(zip(FEATURE_INPUTS, ridge.coef_.tolist(), strict=True)),
            "intercept": float(ridge.intercept_),
        })
    paired = pd.concat(predictions, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    _check_assignment(paired, cohort, "outer_fold", OUTER_FOLDS)
    return {
        "pooled": {name: _summarize(paired, name) for name in ("training_average", "ridge")},
        "observed_population_sd": float(paired.y_true.std(ddof=0)),
        "folds": folds,
    }, paired
