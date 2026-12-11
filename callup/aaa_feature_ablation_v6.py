"""Prespecified baseball feature ablations with fold-local AAA references."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from callup.aaa_predictors_v1 import park_estimate, rate
from callup.full_cohort_context_v3 import CONSTANTS, PROTOCOLS, fit_grid
from callup.full_cohort_performance_v2 import WEIGHT_K
from callup.modeling import RIDGE_ALPHAS, regression_metrics
from callup.pooled_model_comparison import INNER_FOLDS, KEYS, validate_manifests
from callup.ridge_feature_study import RATE_PREDICTORS

VERSION = "full_cohort_stage6_v6"
BLOCKS = {
    "A": [],
    "B": ["age_at_cutoff", "age_relative_to_league"],
    "C": ["chase_rate", "zone_contact_rate", "swinging_strike_rate"],
    "D": ["aaa_pcl_exposure_share", "aaa_park_context_factor"],
    "E": ["sweet_spot_rate", "launch_angle_iqr"],
    "F": ["aaa_ubb_rate", "aaa_xbh_rate", "aaa_hbp_rate", "aaa_sf_rate"],
}
BLOCKS["G"] = [column for block in BLOCKS.values() for column in block]
FEATURES = {name: [*RATE_PREDICTORS, *block] for name, block in BLOCKS.items()}
LEAGUES = ["season", "park_league"]
VENUES = [*LEAGUES, "game_venue_id"]
CELLS = ["home_d", "away_d", "home_credit", "away_credit"]
SUPPORT = {
    "chase_rate": ("n_out_swings", "n_out_zone"),
    "zone_contact_rate": ("n_zone_contact", "n_zone_swings"),
    "swinging_strike_rate": ("n_miss", "n_decision_pitches"),
    "sweet_spot_rate": ("n_sweet_spot", "n_sweet_spot_la"),
    "aaa_pcl_exposure_share": ("aaa_pcl_batting_d", "aaa_park_exposure_d"),
    **{f"aaa_{event}_rate": (f"aaa_event_{event}", "aaa_event_woba_d")
       for event in ("ubb", "xbh", "hbp", "sf")},
}


def validate_features(features, starter):
    """Reject key drift, future cutoffs, and unsupported measurements."""
    cols = [*KEYS, "prediction_date"]
    if features.duplicated(KEYS).any() or starter.duplicated(KEYS).any():
        raise ValueError("Duplicate player-season feature keys")
    paired = features[cols + ["aaa_pa"]].merge(
        starter[cols + ["aaa_pa"]], on=cols, how="outer", indicator=True, validate="one_to_one"
    )
    if not paired._merge.eq("both").all() or not paired.aaa_pa_x.eq(paired.aaa_pa_y).all():
        raise ValueError("Expanded AAA features do not match the starter keys, cutoffs and PA")
    if not pd.to_datetime(features.prediction_date).eq(
        pd.to_datetime((features.season + 1).astype(str) + "-01-01")
    ).all():
        raise ValueError("Unexpected predictor date")
    for name, (num, denom) in SUPPORT.items():
        n, d = features[num], features[denom]
        if (n.dropna().lt(0).any() or d.dropna().lt(0).any() or n.gt(d).any()
                or not np.allclose(features[name], rate(n, d), equal_nan=True, atol=1e-12, rtol=0)):
            raise ValueError(f"Unsupported rate or denominator: {name}")
    if not features.launch_angle_iqr.notna().eq(features.n_sweet_spot_la.ge(2)).all():
        raise ValueError("IQR availability disagrees with its measurement count")


def age_reference(features, exposure, fit_players):
    """Use known-age hitters in fitting player groups, matched by season and batting league."""
    ages = exposure.merge(features[[*KEYS, "age_at_aaa_midseason"]], on=KEYS, validate="many_to_one")
    groups = ["season", "batting_league"]
    fit = ages.loc[ages.player_id.isin(fit_players) & ages.age_at_aaa_midseason.notna()].copy()
    fit["age_sum"] = fit.pa * fit.age_at_aaa_midseason
    means = fit.groupby(groups)[["age_sum", "pa"]].sum()
    means["mean_age"] = rate(means.age_sum, means.pa)
    matched = ages.merge(means[["mean_age"]], on=groups, how="left", validate="many_to_one")
    matched["age_sum"] = matched.pa * matched.mean_age
    matched["supported_pa"] = matched.pa.where(matched.mean_age.notna(), 0)
    by_player = matched.groupby(KEYS).agg(
        age_sum=("age_sum", "sum"), age_reference_d=("supported_pa", "sum"), expected_pa=("pa", "sum"),
        age=("age_at_aaa_midseason", "first"),
    )
    mean = rate(by_player.age_sum, by_player.age_reference_d).where(
        by_player.age_reference_d.eq(by_player.expected_pa)
    )
    return by_player.assign(age_relative_to_league=by_player.age - mean)[
        ["age_relative_to_league", "age_reference_d"]
    ].reset_index(), means.reset_index()


def park_background(venue_totals, hitter_venues):
    """Recover fixed pre-cutoff events from batters outside the modeling cohort."""
    own = own_counts(hitter_venues).groupby(VENUES)[CELLS].sum()
    total = venue_totals.set_index(VENUES)[[f"venue_{cell}" for cell in CELLS]].copy()
    total.columns = CELLS
    if not own.index.isin(total.index).all():
        raise ValueError("Cohort venue absent from the verified venue totals")
    background = total.subtract(own, fill_value=0)
    if background.lt(-1e-9).any().any():
        raise ValueError("Venue totals are smaller than cohort counts")
    return background.clip(lower=0)


def own_counts(hitter_venues):
    return hitter_venues[["player_id", *VENUES, *[f"own_{cell}" for cell in CELLS]]].rename(
        columns={f"own_{cell}": cell for cell in CELLS}
    )


def park_reference(features, hitter_venues, background, fit_players):
    """Use noncohort games plus fitting-player events and leave the scored hitter out."""
    own = own_counts(hitter_venues)
    fit = own.loc[own.player_id.isin(fit_players)]
    venue = background.add(fit.groupby(VENUES)[CELLS].sum(), fill_value=0)
    league = venue.groupby(LEAGUES)[CELLS].sum()
    ref = league.reindex(venue.index.droplevel("game_venue_id")).set_axis(venue.index) - venue
    scored = own.merge(venue.add_prefix("venue_"), on=VENUES, validate="many_to_one").merge(
        ref.add_prefix("ref_"), on=VENUES, validate="many_to_one"
    ).merge(fit.groupby(["player_id", *LEAGUES])[CELLS].sum().add_prefix("own_league_"),
            on=["player_id", *LEAGUES], how="left", validate="many_to_one")
    in_fit = scored.player_id.isin(fit_players)
    for cell in CELLS:
        own_venue = scored[cell].where(in_fit, 0)
        scored[f"venue_{cell}"] -= own_venue
        scored[f"ref_{cell}"] -= scored[f"own_league_{cell}"].fillna(0) - own_venue
    scored = park_estimate(scored)
    player_d = scored.home_d + scored.away_d
    scored["park_supported_d"] = player_d.where(scored.park_factor.notna(), 0)
    scored["weighted_factor"] = scored.park_factor * scored.park_supported_d
    summary = scored.groupby(KEYS)[["park_supported_d", "weighted_factor"]].sum()
    joined = features[[*KEYS, "aaa_park_exposure_d"]].merge(
        summary, on=KEYS, how="left", validate="one_to_one"
    )
    support = joined.park_supported_d.fillna(0)
    joined["park_reference_coverage"] = rate(support, joined.aaa_park_exposure_d)
    joined["aaa_park_context_factor"] = rate(joined.weighted_factor, support).where(
        joined.park_reference_coverage.ge(.95)
    )
    return joined[[*KEYS, "aaa_park_context_factor", "park_reference_coverage"]]


def evaluate(rows, outer, inner, stage2, exposure, hitter_venues, venue_totals):
    validate_manifests(rows, outer, inner)
    background = park_background(venue_totals, hitter_venues)
    observed = rows.loc[rows.standard_woba_target.notna()]
    oof, tuning, references, age_means = [], [], [], []

    def materialize(fitting, validation, outer_fold, inner_fold):
        fit_players = set(fitting.player_id)
        if fit_players & set(validation.player_id):
            raise ValueError("Reference partition shares held-out players")
        age, means = age_reference(rows, exposure, fit_players)
        park = park_reference(rows, hitter_venues, background, fit_players)
        refs = age.merge(park, on=KEYS, validate="one_to_one")
        membership = pd.concat([fitting[KEYS].assign(partition="fit"),
                                validation[KEYS].assign(partition="validation")])
        references.append(membership.merge(refs, on=KEYS, validate="one_to_one").assign(
            outer_fold=outer_fold, inner_fold=inner_fold
        ))
        age_means.append(means.assign(outer_fold=outer_fold, inner_fold=inner_fold))
        return observed.merge(refs, on=KEYS, validate="one_to_one")

    for fold, validation in outer.groupby("outer_fold"):
        fitting = inner.loc[inner.outer_fold.eq(fold)]
        partitions = {}
        for inner_fold, held in fitting.groupby("inner_fold"):
            train = fitting.loc[fitting.inner_fold.ne(inner_fold)]
            data = materialize(train, held, fold, inner_fold)
            partitions[inner_fold] = (data.merge(train[KEYS], on=KEYS, validate="one_to_one"),
                                      data.merge(held[KEYS], on=KEYS, validate="one_to_one"))
        if set(partitions) != set(range(1, INNER_FOLDS + 1)):
            raise ValueError("Incomplete nested fold coverage")
        data = materialize(fitting, validation, fold, 0)
        train = data.loc[data.outer_fold.ne(fold)]
        score = data.loc[data.outer_fold.eq(fold)]
        result = score[[*KEYS, "outer_fold", "outcome_year", "historical_239", "pa_band",
                        "standard_woba_target", "aaa_pcl_exposure_share"]].copy()
        for protocol in PROTOCOLS:
            eligible = protocol == "eligible"
            outer_train = train.loc[train.historical_239] if eligible else train
            options = list(product(RIDGE_ALPHAS, [0] if eligible else WEIGHT_K))
            for config, predictors in FEATURES.items():
                losses = dict.fromkeys(options, 0.0)
                n = 0
                for learning, held in partitions.values():
                    if eligible:
                        learning, held = learning.loc[learning.historical_239], held.loc[held.historical_239]
                    n += len(held)
                    for settings, pred in fit_grid(learning, held, predictors, options):
                        losses[settings] += np.abs(pred - held.standard_woba_target.to_numpy()).sum()
                best = min(options, key=losses.get)
                tuning.extend({"outer_fold": fold, "protocol": protocol, "configuration": config,
                               "alpha": alpha, "k": k or None, "inner_mae": loss / n,
                               "inner_rows": n, "selected": (alpha, k) == best}
                              for (alpha, k), loss in losses.items())
                result[f"{protocol}_{config}"] = next(fit_grid(outer_train, score, predictors, [best]))[1]
        oof.append(result)
    result = pd.concat(oof, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    past = stage2.sort_values(KEYS).reset_index(drop=True)
    match = [*KEYS, "outer_fold", "standard_woba_target"]
    pd.testing.assert_frame_equal(result[match], past[match], check_exact=False, atol=1e-14, rtol=0)
    for new, old in [("eligible_A", "eligible_ridge"), ("expanded_weighted_A", "weighted_ridge")]:
        np.testing.assert_allclose(result[new], past[old], atol=1e-12, rtol=0)
    return (result.join(past[CONSTANTS]), pd.DataFrame(tuning),
            pd.concat(references, ignore_index=True), pd.concat(age_means, ignore_index=True))


def summarize(oof):
    groups = [("pooled", "all", oof), ("historical", "75+", oof.loc[oof.historical_239])]
    for label, group in oof.groupby(
        np.select([oof.aaa_pcl_exposure_share.eq(0), oof.aaa_pcl_exposure_share.eq(1)],
                  ["IL only", "PCL only"], default="both leagues")
    ):
        groups.append(("aaa_league_exposure", label, group))
    for col in ["pa_band", "outcome_year"]:
        groups.extend((col, key, rows) for key, rows in oof.groupby(col))
    models = [f"{p}_{c}" for p in PROTOCOLS for c in FEATURES]
    metrics, paired = [], []
    for scope, key, rows in groups:
        meta = {"scope": scope, "group": key, "rows": len(rows), "players": rows.player_id.nunique()}
        actual = rows.standard_woba_target
        scores = {}
        for model in [*CONSTANTS, *models]:
            scores[model] = regression_metrics(actual, rows[model])
            scores[model]["bias"] = (rows[model] - actual).mean()
            metrics.append({**meta, "model": model, **scores[model]})
        for model in models:
            protocol = model.rsplit("_", 1)[0]
            for reference in [*CONSTANTS, f"{protocol}_A"]:
                if reference == model:
                    continue
                paired.append({**meta, "model": model, "reference": reference,
                               **{f"delta_{k}": scores[model][k] - scores[reference][k]
                                  for k in ["mae", "rmse", "r2", "bias"]
                                  if scores[model][k] is not None and scores[reference][k] is not None}})
    return pd.DataFrame(metrics), pd.DataFrame(paired)
