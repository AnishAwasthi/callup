"""Player-disjoint chronological comparison of the two prespecified age predictors."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from callup.aaa_predictors_v1 import rate
from callup.full_cohort_context_v3 import fit_grid
from callup.full_cohort_performance_v2 import WEIGHT_K
from callup.modeling import RIDGE_ALPHAS, regression_metrics
from callup.pooled_model_comparison import INNER_FOLDS, KEYS, SEED, _assign_folds
from callup.ridge_feature_study import RATE_PREDICTORS

VERSION = "chronological_age_v1"
AGE = ["age_at_cutoff", "age_relative_to_league"]
CONFIGS = {"A": RATE_PREDICTORS, "B": [*RATE_PREDICTORS, *AGE],
           "C": RATE_PREDICTORS, "D": [*RATE_PREDICTORS, *AGE]}
BASELINES = {"A": "eligible", "B": "eligible", "C": "expanded", "D": "expanded",
             "C_fixed": "expanded", "D_fixed": "expanded"}


def chronological_split(rows):
    """Retain full test membership and mark the excluded rows instead of dropping them."""
    if rows.duplicated(KEYS).any() or set(rows.season) != {2023, 2024}:
        raise ValueError("Expected unique keys from the two AAA feature years")
    if not rows.outcome_year.eq(rows.season + 1).all():
        raise ValueError("Outcome year does not follow feature year")
    test = rows.season.eq(2024)
    overlap = ~test & rows.player_id.isin(rows.loc[test, "player_id"])
    return rows.assign(chronological_role=np.select(
        [test, overlap], ["test", "excluded_overlap"], default="train"
    ))


def with_age_reference(fitting, scoring, exposure):
    """Fit 2023 league means only, then apply them to each row's own preseason inputs."""
    if (not fitting.season.eq(2023).all()
            or set(fitting.player_id) & set(scoring.player_id)
            or not scoring.season.isin([2023, 2024]).all()):
        raise ValueError("Age-reference fitting requires 2023 rows from disjoint players")
    source = exposure.merge(
        fitting[[*KEYS, "age_at_aaa_midseason"]], on=KEYS, validate="many_to_one"
    ).dropna(subset="age_at_aaa_midseason")
    source["age_sum"] = source.pa * source.age_at_aaa_midseason
    league = source.groupby("batting_league")[["pa", "age_sum"]].sum()
    league["mean_age"] = rate(league.age_sum, league.pa)
    league["reference_season"] = 2023
    combined = pd.concat([fitting[[*KEYS, "age_at_aaa_midseason"]],
                          scoring[[*KEYS, "age_at_aaa_midseason"]]])
    matched = exposure.merge(combined, on=KEYS, validate="many_to_one").merge(
        league[["mean_age"]], on="batting_league", how="left", validate="many_to_one"
    )
    matched["reference_sum"] = matched.pa * matched.mean_age
    matched["supported_pa"] = matched.pa.where(matched.mean_age.notna(), 0)
    summary = matched.groupby(KEYS).agg(pa=("pa", "sum"), supported_pa=("supported_pa", "sum"),
                                        reference_sum=("reference_sum", "sum"))
    reference = rate(summary.reference_sum, summary.supported_pa).where(summary.pa.eq(summary.supported_pa))
    ready = summary.assign(league_age_reference=reference).reset_index()

    def attach(rows):
        out = rows.merge(ready, on=KEYS, how="left", validate="one_to_one")
        return out.assign(age_relative_to_league=out.age_at_aaa_midseason - out.league_age_reference)

    return attach(fitting), attach(scoring), league.reset_index()


def fit_models(train, test_features, exposure):
    """The score frame contains only pre-cutoff features and no 2025 outcomes."""
    allowed = {*KEYS, *RATE_PREDICTORS, "age_at_cutoff", "age_at_aaa_midseason"}
    if set(test_features.columns) != allowed or not test_features.season.eq(2024).all():
        raise ValueError("Chronological score input must contain only pre-cutoff AAA features")
    if (not train.season.eq(2023).all() or not train.outcome_year.eq(2024).all()
            or set(train.player_id) & set(test_features.player_id)):
        raise ValueError("Chronological fitting has invalid dates or overlapping players")
    train = train.sort_values(KEYS).copy()
    train["inner_fold"] = _assign_folds(train, INNER_FOLDS, SEED)
    inner, means = [], []
    for fold, held in train.groupby("inner_fold"):
        fitting = train.loc[train.inner_fold.ne(fold)]
        fitting, held, league = with_age_reference(fitting, held, exposure)
        inner.append((fitting, held))
        means.append(league.assign(inner_fold=fold))
    fitting, score, league = with_age_reference(train, test_features, exposure)
    means.append(league.assign(inner_fold=0))

    oof = score[[*KEYS, *AGE, "age_at_aaa_midseason", "league_age_reference", "supported_pa"]].copy()
    tuning, selections = [], {}
    weighted_inner_losses = {}
    reviewed = fitting.loc[fitting.standard_woba_target.notna()]
    for name, predictors in CONFIGS.items():
        eligible = BASELINES[name] == "eligible"
        options = list(product(RIDGE_ALPHAS, [0] if eligible else WEIGHT_K))
        losses = dict.fromkeys(options, 0.0)
        n = 0
        for learning, held in inner:
            learning = learning.loc[learning.standard_woba_target.notna()]
            held = held.loc[held.standard_woba_target.notna()]
            if eligible:
                learning, held = learning.loc[learning.historical_239], held.loc[held.historical_239]
            n += len(held)
            for settings, pred in fit_grid(learning, held, predictors, options):
                losses[settings] += np.abs(pred - held.standard_woba_target.to_numpy()).sum()
        best = min(options, key=losses.get)
        selections[name] = best
        run_train = reviewed.loc[reviewed.historical_239] if eligible else reviewed
        oof[name] = next(fit_grid(run_train, score, predictors, [best]))[1]
        tuning.extend({"model": name, "alpha": a, "k": k or None, "inner_mae": loss / n,
                       "inner_rows": n, "selected": (a, k) == best}
                      for (a, k), loss in losses.items())
        if not eligible:
            weighted_inner_losses[name] = losses

    k = selections["C"][1]
    for name in ("C", "D"):
        candidates = weighted_inner_losses[name]
        settings = min((key for key in candidates if key[1] == k), key=candidates.get)
        selections[f"{name}_fixed"] = settings
        oof[f"{name}_fixed"] = next(fit_grid(reviewed, score, CONFIGS[name], [settings]))[1]
    for label, rows in [("eligible", reviewed.loc[reviewed.historical_239]), ("expanded", reviewed)]:
        oof[f"{label}_mean"] = rows.standard_woba_target.mean()
        oof[f"{label}_median"] = rows.standard_woba_target.median()
    selected = pd.DataFrame([{"model": name, "alpha": alpha, "k": k or None}
                             for name, (alpha, k) in selections.items()])
    return (oof, fitting, pd.DataFrame(tuning), selected, pd.concat(means, ignore_index=True),
            train[[*KEYS, "inner_fold"]])


def summarize(oof):
    reviewed = oof.loc[oof.standard_woba_target.notna()]
    groups = [("pooled", "all", reviewed), ("historical", "75+", reviewed.loc[reviewed.historical_239])]
    groups.extend(("pa_band", key, rows) for key, rows in reviewed.groupby("pa_band"))
    metrics, paired = [], []
    for scope, group, rows in groups:
        actual = rows.standard_woba_target
        common = {"scope": scope, "group": group, "rows": len(rows), "players": rows.player_id.nunique()}
        scores = {}
        for name in [*BASELINES, "eligible_mean", "eligible_median", "expanded_mean", "expanded_median"]:
            scores[name] = {**regression_metrics(actual, rows[name]), "bias": (rows[name] - actual).mean()}
            metrics.append({**common, "model": name, **scores[name]})
        for name, protocol in BASELINES.items():
            references = [f"{protocol}_mean", f"{protocol}_median"]
            if name in ("B", "D", "D_fixed"):
                references.append({"B": "A", "D": "C", "D_fixed": "C_fixed"}[name])
            for reference in references:
                paired.append({**common, "model": name, "reference": reference,
                               **{f"delta_{metric}": scores[name][metric] - scores[reference][metric]
                                  for metric in ["mae", "rmse", "r2", "bias"]
                                  if scores[name][metric] is not None and scores[reference][metric] is not None}})
    return pd.DataFrame(metrics), pd.DataFrame(paired)
