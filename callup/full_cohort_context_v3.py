"""Pre-cutoff feature construction and fixed Ridge ablations for Issue #16."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from callup.full_cohort_performance_v2 import WEIGHT_K, exposure_weights
from callup.full_cohort_v1 import aaa_features
from callup.modeling import RIDGE_ALPHAS, regression_metrics, ridge_pipeline
from callup.pooled_model_comparison import INNER_FOLDS, KEYS, validate_manifests
from callup.ridge_ablation import BATTED_PREDICTORS
from callup.ridge_feature_study import RATE_PREDICTORS
from callup.woba_audit import AB_EVENTS, HITS, KNOWN_EVENTS, SF_EVENTS

VERSION = "full_cohort_stage3_v3"
FIXED_WEIGHTS = {"walk": .7, "hit_by_pitch": .7, "single": .9,
                 "double": 1.25, "triple": 1.6, "home_run": 2.0}
RATE_NAMES = ["bb_rate", "k_rate", "hr_rate", "ba"]
MLB_BLOCK = ["prior_mlb_observed", "prior_mlb_archive_years", "prior_mlb_d",
             "prior_mlb_woba_fixed", *[f"prior_mlb_{rate}" for rate in RATE_NAMES]]
QUALITY_BLOCK = ["aaa_double_rate", "aaa_triple_rate", "aaa_iso", "aaa_woba_fixed"]
AAA_HISTORY_BLOCK = ["prior_aaa_observed", "prior_aaa_archive_available", "prior_aaa_pa",
                     *[f"prior_aaa_{rate}" for rate in RATE_NAMES],
                     *[f"aaa_change_{rate}" for rate in RATE_NAMES]]
BLOCKS = {
    "A": [],
    "B": MLB_BLOCK,
    "C": QUALITY_BLOCK,
    "D": AAA_HISTORY_BLOCK,
    "E": BATTED_PREDICTORS,
    "F": [*MLB_BLOCK, *QUALITY_BLOCK, *AAA_HISTORY_BLOCK, *BATTED_PREDICTORS],
}
FEATURES = {name: [*RATE_PREDICTORS, *block] for name, block in BLOCKS.items()}
PROTOCOLS = ["eligible", "expanded_weighted"]
CONSTANTS = ["training_mean", "training_median", "eligible_training_mean", "eligible_training_median"]


def archive_counts(pitches, year, player_ids, teams=None):
    """Validate the feature-year source and aggregate only completed batting events."""
    dates = pd.to_datetime(pitches.game_date, errors="raise")
    if not dates.dt.year.eq(year).all() or not pitches.season.eq(year).all():
        raise ValueError(f"Feature archive has dates or seasons outside {year}")
    rows = pitches.loc[pitches.batter.isin(player_ids)]
    if teams is not None:
        rows = rows.loc[rows.home_team.isin(teams) & rows.away_team.isin(teams)]
    pitch_key = ["game_pk", "at_bat_number", "pitch_number"]
    terminal = rows.loc[rows.events.notna()]
    if (rows[pitch_key].isna().any().any() or rows.duplicated(pitch_key).any()
            or terminal.duplicated(pitch_key[:2]).any()):
        raise ValueError("Invalid or repeated pitch/terminal event keys")
    if unknown := set(terminal.events) - KNOWN_EVENTS:
        raise ValueError(f"Unmapped historical events: {sorted(unknown)}")
    counts = pd.crosstab(terminal.batter, terminal.events).reindex(
        columns=sorted(KNOWN_EVENTS), fill_value=0
    )
    return counts, dates.max()


def event_features(counts):
    """Use common event definitions for both levels and a fixed pre-existing scale."""
    ab = counts[sorted(AB_EVENTS)].sum(axis=1)
    pa = counts.drop(columns="truncated_pa").sum(axis=1)
    d = ab + counts.walk + counts.hit_by_pitch + counts[sorted(SF_EVENTS)].sum(axis=1)
    denom_pa = pa.where(pa.gt(0))
    denom_ab = ab.where(ab.gt(0))
    return pd.DataFrame({
        "pa": pa,
        "d": d,
        "bb_rate": (counts.walk + counts.intent_walk) / denom_pa,
        "k_rate": (counts.strikeout + counts.strikeout_double_play) / denom_pa,
        "hr_rate": counts.home_run / denom_pa,
        "ba": counts[sorted(HITS)].sum(axis=1) / denom_ab,
        "double_rate": counts.double / denom_pa,
        "triple_rate": counts.triple / denom_pa,
        "iso": (counts.double + 2 * counts.triple + 3 * counts.home_run) / denom_ab,
        "woba_fixed": (counts[list(FIXED_WEIGHTS)] @ pd.Series(FIXED_WEIGHTS)) / d.where(d.gt(0)),
    })


def build_context(cohort, aaa, mlb):
    """Join the current AAA line, previous AAA year, and MLB archives through feature year."""
    base = aaa_features(cohort)
    if cohort.duplicated(KEYS).any():
        raise ValueError("Duplicate feature cohort keys")
    parts = []
    for year, group in cohort.groupby("season"):
        keys = group.set_index("player_id")
        cutoff = pd.to_datetime(keys.prediction_date)
        if not cutoff.eq(pd.Timestamp(year + 1, 1, 1)).all():
            raise ValueError("Unexpected feature cutoff")
        current, current_last = aaa[year]
        history_years = sorted(y for y in mlb if y <= year)
        relevant_dates = [current_last, *(mlb[y][1] for y in history_years)]
        if year - 1 in aaa:
            relevant_dates.append(aaa[year - 1][1])
        if any(pd.isna(date) or not cutoff.gt(date).all() for date in relevant_dates):
            raise ValueError("Historical archive reaches or exceeds feature cutoff")
        current = event_features(current.reindex(keys.index, fill_value=0))
        if not current.pa.gt(0).all():
            raise ValueError("Missing current-season AAA event line")
        out = keys[["season", "prediction_date"]].join(
            current[["double_rate", "triple_rate", "iso", "woba_fixed", "pa", "d"]].add_prefix("aaa_")
            .rename(columns={"aaa_pa": "aaa_archive_pa", "aaa_d": "aaa_archive_d"})
        )
        out["aaa_archive_max_date"] = current_last
        covered = year - 1 in aaa
        previous = (event_features(aaa[year - 1][0].reindex(keys.index, fill_value=0))
                    if covered else current.iloc[:0].reindex(keys.index))
        out["prior_aaa_archive_available"] = int(covered)
        out["prior_aaa_observed"] = previous.pa.gt(0).astype(int)
        out["prior_aaa_pa"] = previous.pa.where(previous.pa.gt(0))
        out["prior_aaa_source_year"] = year - 1 if covered else pd.NA
        out["prior_aaa_archive_max_date"] = aaa[year - 1][1] if covered else pd.NaT
        out["prior_aaa_status"] = np.where(
            out.prior_aaa_observed, "observed",
            "no_observed_in_archive" if covered else "archive_unavailable",
        )
        for rate in RATE_NAMES:
            out[f"prior_aaa_{rate}"] = previous[rate]
            out[f"aaa_change_{rate}"] = current[rate] - previous[rate]

        # Pool counts before taking rates so each event has the same fixed scale across years.
        history = pd.DataFrame(0, index=keys.index, columns=sorted(KNOWN_EVENTS))
        for y in history_years:
            history += mlb[y][0].reindex(keys.index, fill_value=0)
        mlb_features = event_features(history)
        observed = mlb_features.pa.gt(0)
        out["prior_mlb_observed"] = observed.astype(int)
        out["prior_mlb_archive_years"] = len(history_years)
        out["prior_mlb_first_archive_year"] = min(history_years, default=pd.NA)
        out["prior_mlb_last_archive_year"] = max(history_years, default=pd.NA)
        out["prior_mlb_archive_max_date"] = max((mlb[y][1] for y in history_years), default=pd.NaT)
        out["prior_mlb_status"] = np.where(
            observed, "observed", "no_observed_in_archive" if history_years else "archive_unavailable"
        )
        out = out.join(mlb_features[["pa", "d", "woba_fixed", *RATE_NAMES]].where(
            observed, axis=0
        ).add_prefix("prior_mlb_"))
        parts.append(out.reset_index())
    return pd.concat(parts, ignore_index=True).merge(
        base.reset_index(), on=KEYS, validate="one_to_one"
    ).sort_values(KEYS)


def fit_grid(train, score, predictors, options):
    """Learn imputation and scaling from fit rows and use exposure only as a fit weight."""
    model = ridge_pipeline()
    transform = model[:-1]
    x = transform.fit_transform(train[predictors])
    test = transform.transform(score[predictors])
    ridge = model.named_steps["ridge"]
    for alpha, k in options:
        weights = exposure_weights(train, k) if k else None
        ridge.set_params(alpha=alpha).fit(x, train.standard_woba_target, sample_weight=weights)
        yield (alpha, k), ridge.predict(test)


def evaluate(rows, outer, inner, stage2_oof):
    validate_manifests(rows, outer, inner)
    observed = rows.loc[rows.standard_woba_target.notna()]
    all_oof, tuned = [], []
    for fold, score in observed.groupby("outer_fold"):
        training = observed.loc[observed.outer_fold.ne(fold)].merge(
            inner.loc[inner.outer_fold.eq(fold), [*KEYS, "inner_fold"]],
            on=KEYS, validate="one_to_one",
        )
        prediction_rows = [*KEYS, "outer_fold", "outcome_year", "pa_band", "historical_239",
                           "standard_woba_target", "prior_mlb_observed"]
        oof = score[prediction_rows].copy()
        for protocol in PROTOCOLS:
            eligible = protocol == "eligible"
            train = training.loc[training.historical_239] if eligible else training
            if set(train.inner_fold) != set(range(1, INNER_FOLDS + 1)):
                raise ValueError("Missing inner validation fold")
            options = list(product(RIDGE_ALPHAS, [0] if eligible else WEIGHT_K))
            for config, predictors in FEATURES.items():
                errors = dict.fromkeys(options, 0.0)
                for inner_fold, held in train.groupby("inner_fold"):
                    fitting = train.loc[~train.inner_fold.eq(inner_fold)]
                    for settings, pred in fit_grid(fitting, held, predictors, options):
                        errors[settings] += np.abs(pred - held.standard_woba_target.to_numpy()).sum()
                best = min(options, key=errors.get)
                tuned.extend({
                    "outer_fold": fold, "protocol": protocol, "configuration": config,
                    "alpha": alpha, "k": k or None, "inner_mae": loss / len(train),
                    "training_rows": len(train), "selected": (alpha, k) == best,
                } for (alpha, k), loss in errors.items())
                oof[f"{protocol}_{config}"] = next(fit_grid(train, score, predictors, [best]))[1]
        all_oof.append(oof)
    result = pd.concat(all_oof, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    stage2 = stage2_oof.sort_values(KEYS).reset_index(drop=True)
    match = [*KEYS, "outer_fold", "standard_woba_target"]
    pd.testing.assert_frame_equal(result[match], stage2[match], check_exact=False, rtol=0, atol=1e-14)
    for model, old in [("eligible_A", "eligible_ridge"), ("expanded_weighted_A", "weighted_ridge")]:
        np.testing.assert_allclose(result[model], stage2[old], rtol=0, atol=1e-12)
    return result.join(stage2[CONSTANTS]), pd.DataFrame(tuned)


def summarize(oof):
    groups = [("pooled", "all", oof), ("historical", "75+", oof.loc[oof.historical_239])]
    for column in ["pa_band", "prior_mlb_observed", "outcome_year"]:
        groups.extend((column, group, rows) for group, rows in oof.groupby(column))
    models = [f"{protocol}_{config}" for protocol in PROTOCOLS for config in FEATURES]
    metrics, paired = [], []
    for scope, group, rows in groups:
        y = rows.standard_woba_target
        results = {m: regression_metrics(y, rows[m]) for m in [*CONSTANTS, *models]}
        for model, score in results.items():
            metrics.append({"scope": scope, "group": group, "model": model, "rows": len(rows),
                            "players": rows.player_id.nunique(), "bias": (rows[model] - y).mean(), **score})
        for model in models:
            protocol, _ = model.rsplit("_", 1)
            for reference in dict.fromkeys([*CONSTANTS, f"{protocol}_A", f"eligible_{model[-1]}"]):
                if model == reference:
                    continue
                deltas = {f"delta_{key}": results[model][key] - results[reference][key]
                          for key in ["mae", "rmse", "r2"]
                          if results[model][key] is not None and results[reference][key] is not None}
                paired.append({"scope": scope, "group": group, "model": model, "reference": reference,
                               "rows": len(rows), "delta_bias": (rows[model] - rows[reference]).mean(),
                               **deltas})
    return pd.DataFrame(metrics), pd.DataFrame(paired)
