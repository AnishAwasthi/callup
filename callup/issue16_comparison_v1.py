"""Bounded Issue #16 model comparison on matched player-season rows."""
from __future__ import annotations

import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from callup.aaa_feature_ablation_v6 import FEATURES as STAGE6_FEATURES
from callup.contract import FEATURE_INPUTS
from callup.full_cohort_performance_v2 import WEIGHT_K, exposure_weights
from callup.modeling import RIDGE_ALPHAS, regression_metrics, ridge_pipeline
from callup.pooled_model_comparison import KEYS, SEED
from callup.ridge_feature_study import RATE_PREDICTORS

FEATURES = {
    "raw": list(FEATURE_INPUTS),
    "rates": RATE_PREDICTORS,
    "expanded": STAGE6_FEATURES["G"],
    "history": ["prior_mlb_d", "prior_mlb_woba_fixed"],
    "constants": [],
}
CONSTANTS = ("mean", "median", "exposure_mean")
RIDGES = ("ridge", "reliability_ridge", "exposure_ridge")
ALTERNATIVES = ("elastic_net", "boosting", "forest", "mlp")
ESTIMATOR_SETTINGS = {
    "elastic_net": {"max_iter": 10000},
    "boosting": {"learning_rate": .03, "min_samples_leaf": 12, "random_state": SEED},
    "forest": {"n_estimators": 200, "max_features": .7, "random_state": SEED, "n_jobs": 1},
    "mlp": {"solver": "lbfgs", "max_iter": 4000, "max_fun": 50000, "random_state": SEED},
}
GRIDS = {
    **{name: [{}] for name in CONSTANTS},
    **{name: [{"alpha": a} for a in RIDGE_ALPHAS] for name in ["ridge", "exposure_ridge"]},
    "reliability_ridge": [{"alpha": a, "k": k} for a, k in product(RIDGE_ALPHAS, WEIGHT_K)],
    "prior_blend": [{"k": k} for k in (25, 75, 200, 500, 1500, 5000)],
    "elastic_net": [{"alpha": a, "l1_ratio": r}
                    for a, r in product((.0005, .002, .008), (.2, .8))],
    "boosting": [{"max_depth": d, "n_estimators": n}
                 for d, n in product((1, 2), (40, 100))],
    "forest": [{"max_depth": d, "min_samples_leaf": n}
               for d, n in product((2, 4), (10, 25))],
    "mlp": [{"hidden_layer_sizes": (h,), "alpha": a}
            for h, a in product((4, 8), (1, 10))],
}


def validated_history(history):
    """Keep only archived, pre-cutoff batting data and never fill a missing rate with zero."""
    date = pd.to_datetime(history.prior_mlb_archive_max_date)
    cutoff = pd.to_datetime(history.prediction_date)
    expected_cutoff = pd.to_datetime((history.season + 1).astype(str) + "-01-01")
    d, rate = history.prior_mlb_d, history.prior_mlb_woba_fixed
    usable = d.gt(0)
    if (history.duplicated(KEYS).any() or date.isna().any()
            or not cutoff.eq(expected_cutoff).all()
            or not date.lt(cutoff).all()
            or not date.dt.year.eq(history.season).all()
            or not history.prior_mlb_last_archive_year.eq(history.season).all()
            or not history.prior_mlb_first_archive_year.eq(2023).all()
            or not history.prior_mlb_archive_years.eq(history.season - 2022).all()
            or not usable.eq(rate.notna()).all() or d.dropna().lt(0).any()
            or not np.isfinite(d.dropna()).all() or not np.isfinite(rate.dropna()).all()
            or (usable & history.prior_mlb_observed.ne(1)).any()):
        raise ValueError("Invalid prior MLB history or forecast timing")
    return history[[*KEYS, "prior_mlb_observed", *FEATURES["history"]]]


def denominator_weights(train):
    """Normalize exposure weights to a mean of one for Ridge's penalty scale."""
    d = train.woba_denominator.to_numpy(dtype=float)
    if not np.isfinite(d).all() or (d <= 0).any():
        raise ValueError("Exposure weighting requires positive training denominators")
    return d / d.mean()


def fit_predict(model, params, train, score, columns):
    """The scoring frame contains keys and eligible predictor columns only."""
    allowed = ([FEATURES["constants"]] if model in CONSTANTS else [FEATURES["history"]]
               if model == "prior_blend" else [FEATURES[rep] for rep in ("raw", "rates", "expanded")])
    if columns not in allowed or list(score.columns) != [*KEYS, *columns]:
        raise ValueError("Unexpected scoring columns")
    y = train.standard_woba_target.to_numpy()
    if model in CONSTANTS:
        center = {
            "mean": lambda: y.mean(),
            "median": lambda: np.median(y),
            "exposure_mean": lambda: np.average(y, weights=denominator_weights(train)),
        }[model]()
        return np.full(len(score), center)
    if model == "prior_blend":
        center = y.mean()
        d = score.prior_mlb_d.fillna(0).to_numpy()
        prior = score.prior_mlb_woba_fixed.fillna(center).to_numpy()
        k = params["k"]
        return np.where(d > 0, (d * prior + k * center) / (d + k), center)

    fit_kwargs = {}
    if model in RIDGES:
        estimator = ridge_pipeline().set_params(ridge__alpha=params["alpha"])
        if model == "exposure_ridge":
            fit_kwargs["ridge__sample_weight"] = denominator_weights(train)
        if model == "reliability_ridge":
            fit_kwargs["ridge__sample_weight"] = exposure_weights(train, params["k"])
    else:
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        options = {**ESTIMATOR_SETTINGS[model], **params}
        if model == "elastic_net":
            estimator = make_pipeline(imputer, StandardScaler(), ElasticNet(**options))
        elif model == "boosting":
            estimator = make_pipeline(imputer, GradientBoostingRegressor(**options))
        elif model == "forest":
            estimator = make_pipeline(imputer, RandomForestRegressor(**options))
        elif model == "mlp":
            estimator = make_pipeline(imputer, StandardScaler(), TransformedTargetRegressor(
                regressor=MLPRegressor(**options),
                transformer=StandardScaler(),
            ))
        else:
            raise ValueError(f"Unknown model: {model}")
    estimator.fit(train[columns], y, **fit_kwargs)
    return estimator.predict(score[columns])


def aligned_features(rows, features):
    """Require the same unique keys and preserve the caller's row order."""
    if set(rows.columns) & (set(features.columns) - set(KEYS)):
        raise ValueError("Feature join would shadow existing columns")
    out = rows.merge(features, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not out._merge.eq("both").all():
        raise ValueError("Missing feature keys")
    return out.drop(columns="_merge")


def tune_models(train, representation, models, *, original=False, materialize=None):
    """Select models on grouped OOF losses. Accept no chronological test data."""
    train = train.reset_index(drop=True)
    columns = FEATURES[representation]
    folds = train.inner_fold.to_numpy()
    if (train.duplicated(KEYS).any() or train.groupby("player_id").inner_fold.nunique().ne(1).any()
            or set(folds) != set(range(1, 6 if original else 5))):
        raise ValueError("Invalid player-grouped validation folds")
    partitions = []
    for fold in sorted(set(folds)):
        idx = np.flatnonzero(folds == fold)
        fitting, held = train.loc[folds != fold], train.iloc[idx][KEYS + (
            [] if materialize else columns
        )]
        if materialize:
            fitting, held = materialize(fitting, held)
        partitions.append((idx, fitting, held))
    selected, results, oof = {}, [], {}
    y = train.standard_woba_target.to_numpy()
    for model in models:
        candidates = []
        for params in GRIDS[model]:
            p = np.empty(len(train))
            for idx, fit, hold in partitions:
                p[idx] = fit_predict(model, params, fit, hold, columns)
            loss = regression_metrics(y, p)
            # PR #13 used equal fold MAE; the later chronological controls use pooled MAE.
            selection = loss["mae"]
            if original:
                selection = np.mean([np.abs(y[idx] - p[idx]).mean() for idx, _, _ in partitions])
            candidates.append((selection, loss, params, p))
        best = min(range(len(candidates)), key=lambda i: candidates[i][0])
        _, _, selected[model], oof[model] = candidates[best]
        for i, (selection, loss, params, _) in enumerate(candidates):
            results.append({
                "representation": representation, "model": model,
                "parameters": json.dumps(params, sort_keys=True), "cv_mae": loss["mae"],
                "cv_rmse": loss["rmse"], "selection_mae": selection, "selected": i == best,
            })
    return selected, pd.DataFrame(results), train[[*KEYS, "inner_fold", "standard_woba_target"]].assign(**oof)


def predict_models(train, score, representation, selected, materialize=None):
    columns = FEATURES[representation]
    if materialize:
        train, score = materialize(train, score[KEYS])
    score = score[[*KEYS, *columns]]
    return score[KEYS].assign(**{
        f"{representation}__{model}": fit_predict(model, params, train, score, columns)
        for model, params in selected.items()
    })


def summarize(rows, tuning, training_n, *, original=False):
    groups = {"all": rows}
    if not original:
        history = rows.prior_mlb_observed.eq(1)
        pa = rows.official_mlb_pa
        groups.update(no_observed_prior_mlb=rows.loc[~history], observed_prior_mlb=rows.loc[history])
        groups.update({"1–74": rows.loc[pa.between(1, 74)], "75+": rows.loc[pa.ge(75)],
                       "300+": rows.loc[pa.ge(300)]})
    models = {f"{r.representation}__{r.model}": r for r in tuning.loc[tuning.selected].itertuples()}
    references = ["constants__mean", "constants__exposure_mean"]
    metrics, paired = [], []
    for group, sample in groups.items():
        y = sample.standard_woba_target.to_numpy()
        bootstrap = np.random.default_rng(SEED).integers(len(y), size=(2000, len(y)))
        losses = {key: regression_metrics(y, sample[key]) for key in models}
        for key, config in models.items():
            p = sample[key].to_numpy()
            score = losses[key]
            metrics.append({
                "group": group, "representation": config.representation, "model": config.model,
                "training_n": training_n, "test_n": len(y),
                "feature_n": len(FEATURES[config.representation]), "parameters": config.parameters,
                "cv_mae": config.cv_mae, "cv_rmse": config.cv_rmse, **score,
                "bias": (p - y).mean(), "prediction_sd": p.std() if np.ptp(p) else 0.0, "observed_sd": y.std(),
                **{f"{metric}_gain_vs_{ref.split('__')[1]}": losses[ref][metric] - score[metric]
                   for ref in references for metric in ("mae", "rmse")},
            })
            own_ridge = f"{config.representation}__ridge"
            extra = [own_ridge, "rates__ridge", "rates__reliability_ridge", "history__prior_blend"]
            if config.representation == "rates":
                extra.append(f"raw__{config.model}")
            if config.representation == "expanded":
                extra.append(f"rates__{config.model}")
            for ref in dict.fromkeys([*references, *extra]):
                if ref == key or ref not in models:
                    continue
                a, b = p - y, sample[ref].to_numpy() - y
                for metric, draws in [
                    ("mae", (np.abs(a) - np.abs(b))[bootstrap].mean(axis=1)),
                    ("rmse", np.sqrt((a*a)[bootstrap].mean(axis=1)) - np.sqrt((b*b)[bootstrap].mean(axis=1))),
                ]:
                    low, high = np.quantile(draws, [.025, .975])
                    paired.append({
                        "group": group, "model": key, "reference": ref, "metric": metric,
                        "delta": score[metric] - losses[ref][metric], "low_95": low, "high_95": high,
                    })
    return pd.DataFrame(metrics), pd.DataFrame(paired)
