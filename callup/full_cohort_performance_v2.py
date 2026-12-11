"""Matched conditional performance comparisons for Issue #16 Stage 2."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from callup.full_cohort_v1 import ATTRIBUTION_CASES
from callup.modeling import RIDGE_ALPHAS, regression_metrics, ridge_pipeline
from callup.pooled_model_comparison import INNER_FOLDS, KEYS, PROVENANCE, validate_manifests
from callup.ridge_ablation import BATTED_PREDICTORS
from callup.ridge_feature_study import RATE_PREDICTORS, select_features

VERSION = "full_cohort_stage2_v2"
TARGET_VERSION = "exploratory_standard_woba_v2"
WEIGHT_K = (25, 75, 150)
PA_BINS = ["1–74", "75–149", "150–299", "300+"]
BASELINES = ("training_mean", "training_median")
ELIGIBLE_BASELINES = ("eligible_training_mean", "eligible_training_median")
RIDGE_ARMS = ("eligible_ridge", "expanded_ridge", "weighted_ridge", "polynomial_ridge")
WEIGHT_COLUMNS = ["pa_band", "rows", "weight_sum", "mean_weight", "weight_share"]


def _transform(fitting, evaluation, predictors, polynomial):
    transform = ridge_pipeline()[:-1]
    if polynomial:
        transform.steps.extend([
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
            ("expanded_scaler", StandardScaler()),
        ])
    fitting_x = select_features(fitting, predictors)
    eval_x = select_features(evaluation, predictors)
    return transform.fit_transform(fitting_x), transform.transform(eval_x)


def prepare_targets(cohort, ledger, weights):
    """Use the approved archive definition, leaving unresolved and unobserved targets blank."""
    rows = cohort[[*PROVENANCE, "name", "mlb_pa", "label_available"]].merge(
        ledger.drop(columns="name"), on=[*KEYS, "outcome_year"], how="outer",
        validate="one_to_one", indicator=True,
    )
    if (not rows._merge.eq("both").all()
            or not rows.official_mlb_pa.eq(rows.mlb_pa).all()
            or not rows.historical_239.eq(rows.label_available).all()
            or not rows.any_mlb_pa.eq(rows.mlb_pa.gt(0)).all()
            or not rows.at_least_75_mlb_pa.eq(rows.mlb_pa.ge(75)).all()):
        raise ValueError("Stage 1 outcome ledger differs from the frozen cohort")
    rows = rows.drop(columns=["_merge", "mlb_pa", "label_available"])
    event_columns = {"walk": "ubb", "hit_by_pitch": "hbp", "single": "single",
                     "double": "double", "triple": "triple", "home_run": "home_run"}
    numerator = pd.Series(index=rows.index, dtype=float)
    for year, group in rows.groupby("outcome_year"):
        mapped = pd.Series({event_columns[event]: w for event, w in weights[str(year)].items()})
        numerator.loc[group.index] = group[list(mapped.index)] @ mapped
    d = rows.ab + rows.bb - rows.ibb + rows.hbp + rows.sf
    diagnostic = numerator.div(d.where(d.gt(0)))
    if (not d.eq(rows.woba_denominator).all()
            or not d.gt(0).eq(rows.diagnostic_outcome_available).all()
            or not d.gt(0).eq(rows.any_mlb_pa).all()
            or not np.allclose(numerator, rows.woba_numerator, rtol=0, atol=1e-12)
            or not np.allclose(diagnostic, rows.diagnostic_standard_woba,
                               rtol=0, atol=1e-14, equal_nan=True)):
        raise ValueError("Archived counts do not reproduce the Stage 1 diagnostic")
    flagged = rows.loc[rows.unresolved_event_attribution, KEYS]
    if set(flagged.itertuples(index=False, name=None)) != set(ATTRIBUTION_CASES):
        raise ValueError("Unexpected unresolved outcome roster")
    rows["target_version"] = TARGET_VERSION
    rows["standard_woba_target"] = diagnostic.mask(rows.unresolved_event_attribution)
    rows["participation_role"] = "stage1_train_and_oof"
    rows["conditional_role"] = "primary_train_and_oof"
    rows.loc[~rows.any_mlb_pa, "conditional_role"] = "no_batting_outcome"
    rows.loc[rows.unresolved_event_attribution, "conditional_role"] = "unresolved_attribution"
    rows["eligible_control_training_pool"] = rows.historical_239 & rows.standard_woba_target.notna()
    rows["pa_band"] = pd.cut(rows.official_mlb_pa, [-1, 0, 74, 149, 299, np.inf],
                             labels=["0", *PA_BINS])
    return rows.sort_values(KEYS)


def exposure_weights(fitting, k):
    """Normalize D/(D+k) to mean one on the supplied fit rows only."""
    d = fitting.woba_denominator.to_numpy(dtype=float)
    if not np.isfinite(d).all() or (d <= 0).any() or len(d) == 0 or k not in WEIGHT_K:
        raise ValueError("Reliability weights require positive exposures and a declared k")
    raw = d / (d + k)
    return raw / raw.mean()


def arm_fit(train, score, arm, settings):
    polynomial = arm == "polynomial_ridge"
    predictors = RATE_PREDICTORS + BATTED_PREDICTORS if polynomial else RATE_PREDICTORS
    x, x_score = _transform(train, score, predictors, polynomial)
    predictions = {}
    for alpha, k in settings:
        weight = exposure_weights(train, k) if k else None
        fit = Ridge(alpha=alpha, solver="svd").fit(x, train.standard_woba_target, sample_weight=weight)
        predictions[alpha, k] = fit.predict(x_score)
    return predictions


def evaluate(rows, outer, inner):
    """Tune within each fixed outer training set and score identical reviewable rows."""
    validate_manifests(rows, outer, inner)
    if rows.duplicated(KEYS).any():
        raise ValueError("Duplicate performance keys")
    observed = rows.loc[rows.standard_woba_target.notna()].merge(
        outer[[*KEYS, "outer_fold"]], on=KEYS, validate="one_to_one"
    )
    predictions, tuning, weights = [], [], []
    for fold, score in observed.groupby("outer_fold"):
        fitting = observed.loc[observed.outer_fold.ne(fold)].merge(
            inner.loc[inner.outer_fold.eq(fold), [*KEYS, "inner_fold"]],
            on=KEYS, validate="one_to_one",
        )
        oof = score[[*PROVENANCE, "outer_fold", "historical_239", "official_mlb_pa", "pa_band",
                     "standard_woba_target"]].copy()
        oof[BASELINES[0]] = fitting.standard_woba_target.mean()
        oof[BASELINES[1]] = fitting.standard_woba_target.median()

        eligible_train = fitting.loc[fitting.historical_239]
        oof[ELIGIBLE_BASELINES[0]] = eligible_train.standard_woba_target.mean()
        oof[ELIGIBLE_BASELINES[1]] = eligible_train.standard_woba_target.median()
        for arm in RIDGE_ARMS:
            train = eligible_train if arm == "eligible_ridge" else fitting
            if set(train.inner_fold) != set(range(1, INNER_FOLDS + 1)):
                raise ValueError(f"Missing labeled inner fold for {arm}")
            options = list(product(RIDGE_ALPHAS, WEIGHT_K if arm == "weighted_ridge" else [0]))
            errors = dict.fromkeys(options, 0.0)
            validation_rows = 0
            for inner_fold in sorted(train.inner_fold.unique()):
                hold = train.inner_fold.eq(inner_fold)
                valid = train.loc[hold]
                validation_rows += len(valid)
                for setting, pred in arm_fit(train.loc[~hold], valid, arm, options).items():
                    errors[setting] += np.abs(pred - valid.standard_woba_target.to_numpy()).sum()
            best = min(options, key=errors.get)
            tuning.extend(
                {"outer_fold": fold, "model": arm, "alpha": alpha, "k": k or None,
                 "inner_mae": errors[alpha, k] / validation_rows,
                 "inner_rows": validation_rows, "outer_train_rows": len(train),
                 "selected": (alpha, k) == best} for alpha, k in options
            )
            oof[arm] = arm_fit(train, score, arm, [best])[best]
            if arm == "weighted_ridge":
                distribution = train.assign(weight=exposure_weights(train, best[1]))
                summary = distribution.groupby("pa_band", observed=True).weight.agg(
                    rows="size", weight_sum="sum", mean_weight="mean"
                ).reset_index()
                summary["weight_share"] = summary.weight_sum / len(train)
                weights.append(summary[WEIGHT_COLUMNS].assign(outer_fold=fold, k=best[1]))
        predictions.append(oof)
    return (
        pd.concat(predictions, ignore_index=True).sort_values(KEYS),
        pd.DataFrame(tuning),
        pd.concat(weights, ignore_index=True),
    )


def summarize(oof):
    """Use the same rows for every metric and paired score difference."""
    groups = [("pooled", "all", oof), ("historical", "75+", oof.loc[oof.historical_239])]
    for col in ["pa_band", "outcome_year"]:
        groups.extend((col, group, rows) for group, rows in oof.groupby(col, observed=True))
    metrics, paired = [], []
    for scope, group, rows in groups:
        if rows.empty:
            continue
        actual = rows.standard_woba_target
        scores = {}
        baselines = [*BASELINES, *ELIGIBLE_BASELINES] if rows.historical_239.all() else BASELINES
        for model in [*baselines, *RIDGE_ARMS]:
            scores[model] = regression_metrics(actual, rows[model])
            metrics.append({"scope": scope, "group": group, "model": model, "rows": len(rows),
                            "players": rows.player_id.nunique(),
                            "mean_error": (rows[model] - actual).mean(), **scores[model]})
        for model in RIDGE_ARMS:
            for reference in [*baselines, "eligible_ridge", "expanded_ridge"]:
                if model == reference:
                    continue
                result = {}
                for metric in ["mae", "rmse", "r2"]:
                    a, b = scores[model][metric], scores[reference][metric]
                    result[f"delta_{metric}"] = a - b if a is not None and b is not None else None
                paired.append({"scope": scope, "group": group, "rows": len(rows),
                               "model": model, "reference": reference, **result})
    return pd.DataFrame(metrics), pd.DataFrame(paired)
