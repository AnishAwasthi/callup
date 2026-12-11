"""Issue #16 full-cohort diagnostics and nested participation evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from callup.pooled_model_comparison import (
    INNER_FOLDS,
    KEYS,
    OUTER_FOLDS,
    PROVENANCE,
    SEED,
    _assign_folds,
    validate_manifests,
)
from callup.ridge_feature_study import RATE_PREDICTORS, engineer_rates
from callup.woba_audit import AB_EVENTS, KNOWN_EVENTS, SF_EVENTS, SH_EVENTS
from callup.woba_cohort import COUNT_FIELDS

VERSION = "full_cohort_stage1_v1"
CS = (0.01, 0.1, 1.0, 10.0)
TARGETS = ("any_mlb_pa", "at_least_75_mlb_pa")
COMPONENTS = ("walk", "hit_by_pitch", "single", "double", "triple", "home_run")
ATTRIBUTION_CASES = {
    (700242, 2024): (776366, 11, 5, 595879, "official_charge_to_initial_batter_unapplied"),
    (669722, 2024): (777636, 53, 8, 669127, "suspected_inherited_strikeout_pending_official_review"),
}


def build_outcome_ledger(cohort, archives, weights, references):
    """Reconstruct from archive events; independent counts are comparison inputs only."""
    parts = []
    for year, group in cohort.groupby("outcome_year"):
        rows = group.set_index("player_id")
        archive = archives[year]
        pitches = archive.loc[archive.batter.isin(rows.index)]
        pitch_keys = ["game_pk", "at_bat_number", "pitch_number"]
        if pitches[pitch_keys].isna().any().any() or pitches.duplicated(pitch_keys).any():
            raise ValueError("Missing or duplicate cohort pitch keys")
        dates = pd.to_datetime(pitches.game_date, errors="raise")
        if not dates.dt.year.eq(year).all():
            raise ValueError("Pitch dates outside outcome year")
        terminal = pitches.loc[pitches.events.notna()]
        if terminal.duplicated(pitch_keys[:2]).any():
            raise ValueError("Multiple terminal events for a PA")
        if unknown := set(terminal.events) - KNOWN_EVENTS:
            raise ValueError(f"Unmapped batting events: {sorted(unknown)}")
        events = pd.crosstab(terminal.batter, terminal.events).reindex(
            index=rows.index, columns=sorted(KNOWN_EVENTS), fill_value=0
        )
        counts = events[list(COMPONENTS)].rename(
            columns={"walk": "ubb", "hit_by_pitch": "hbp"}
        )
        counts["ibb"] = events.intent_walk
        counts["bb"] = counts.ubb + counts.ibb
        counts["ab"] = events[sorted(AB_EVENTS)].sum(axis=1)
        counts["sf"] = events[sorted(SF_EVENTS)].sum(axis=1)
        counts["sh"] = events[sorted(SH_EVENTS)].sum(axis=1)
        counts["catcher_interference"] = events.catcher_interf
        counts["truncated_pa"] = events.truncated_pa
        counts["pa"] = events.sum(axis=1) - counts.truncated_pa
        if not events.sum(axis=1).eq(rows.mlb_observed_pa).all():
            raise ValueError("Archived terminal counts differ from the frozen source")
        weights_for_year = weights[str(year)]
        if set(weights_for_year) != set(COMPONENTS):
            raise ValueError("Unexpected seasonal wOBA components")
        counts["woba_numerator"] = events[list(COMPONENTS)] @ pd.Series(weights_for_year)
        counts["woba_denominator"] = counts.ab + counts.ubb + counts.hbp + counts.sf
        counts["diagnostic_standard_woba"] = counts.woba_numerator.div(
            counts.woba_denominator.where(counts.woba_denominator.gt(0))
        )
        ledger = rows[["season", "outcome_year", "name", "mlb_pa", "label_available"]].rename(
            columns={"mlb_pa": "official_mlb_pa", "label_available": "historical_239"}
        ).join(counts)
        ledger["any_mlb_pa"] = ledger.official_mlb_pa.gt(0)
        ledger["at_least_75_mlb_pa"] = ledger.official_mlb_pa.ge(75)
        ledger["diagnostic_outcome_available"] = ledger.woba_denominator.gt(0)
        ledger["approved_as_performance_target"] = False
        ledger["archive_completed_pa_gap"] = ledger.pa - ledger.official_mlb_pa
        if not ledger.diagnostic_outcome_available.eq(ledger.any_mlb_pa).all():
            raise ValueError("Official participation and diagnostic outcome availability disagree")

        ledger["review_status"] = "no_observed_mlb_batting_outcome"
        ledger.loc[ledger.any_mlb_pa, "review_status"] = "archive_only_components_unverified"
        ledger["unresolved_event_attribution"] = False
        for player, row in ledger.iterrows():
            key = (player, row.season)
            reference = references.get(key)
            if reference and all(row[field] == reference["counts"][field] for field in COUNT_FIELDS):
                ledger.at[player, "review_status"] = "independent_component_match"
            if key in ATTRIBUTION_CASES:
                game, ab, pitch, initial, status = ATTRIBUTION_CASES[key]
                # The initial batter may not be a cohort member.
                full_pa = archive.loc[archive.game_pk.eq(game) & archive.at_bat_number.eq(ab)]
                if (row.archive_completed_pa_gap != 1
                        or not (full_pa.batter.eq(initial) & full_pa.pitch_number.lt(pitch)).any()
                        or not (full_pa.batter.eq(player) & full_pa.pitch_number.eq(pitch)
                                & full_pa.events.eq("strikeout")).any()):
                    raise ValueError(f"Archived attribution evidence changed for {key}")
                ledger.at[player, "review_status"] = status
                ledger.at[player, "unresolved_event_attribution"] = True
            elif row.archive_completed_pa_gap or (reference and ledger.at[player, "review_status"]
                                                 != "independent_component_match"):
                ledger.at[player, "review_status"] = "unresolved_count_difference"
                ledger.at[player, "unresolved_event_attribution"] = True
        parts.append(ledger.reset_index())
    return pd.concat(parts, ignore_index=True).sort_values(KEYS).reset_index(drop=True).assign(
        outcome_version=VERSION
    )


def make_folds(cohort, historical):
    """Keep historical players locked. Distribute other IDs by feature-year profile."""
    eligible = cohort.loc[cohort.label_available, PROVENANCE]
    joined = eligible.merge(historical, on=PROVENANCE, how="outer", validate="one_to_one",
                            indicator=True)
    if (not joined._merge.eq("both").all()
            or not joined.outer_fold.isin(range(1, OUTER_FOLDS + 1)).all()
            or joined.groupby("player_id").outer_fold.nunique().ne(1).any()):
        raise ValueError("Invalid historical outer assignments")
    locked = joined.groupby("player_id").outer_fold.first()
    outer = cohort.sort_values(KEYS)[PROVENANCE].copy()
    outer["outer_fold"] = outer.player_id.map(locked)
    open_rows = outer.outer_fold.isna()
    outer.loc[open_rows, "outer_fold"] = _assign_folds(outer.loc[open_rows], OUTER_FOLDS, SEED)
    outer["outer_fold"] = outer.outer_fold.astype(int)
    outer["historical_239"] = outer.set_index(KEYS).index.isin(eligible.set_index(KEYS).index)

    inner_parts = []
    for fold in range(1, OUTER_FOLDS + 1):
        assignments = outer.loc[outer.outer_fold.ne(fold), PROVENANCE].copy()
        assignments["outer_fold"] = fold
        assignments["inner_fold"] = _assign_folds(assignments, INNER_FOLDS, SEED + fold)
        inner_parts.append(assignments)
    inner = pd.concat(inner_parts, ignore_index=True)
    validate_manifests(cohort, outer, inner)
    return outer, inner


def aaa_features(cohort):
    """Allow only validated AAA counts and check that their date range predates prediction."""
    dates = cohort[["aaa_first_date", "aaa_last_date", "prediction_date"]].apply(pd.to_datetime)
    if (dates.isna().any().any() or dates.aaa_first_date.gt(dates.aaa_last_date).any()
            or dates.aaa_last_date.ge(dates.prediction_date).any()
            or not dates.aaa_first_date.dt.year.eq(cohort.season).all()
            or not dates.aaa_last_date.dt.year.eq(cohort.season).all()):
        raise ValueError("AAA features have invalid dates or extend beyond prediction cutoff")
    counts = cohort.set_index(KEYS)[["aaa_pa", "aaa_bb", "aaa_k", "aaa_hr", "aaa_hits", "aaa_ab"]]
    features = engineer_rates(counts)[RATE_PREDICTORS]
    if not np.isfinite(features).all().all():
        raise ValueError("Nonfinite AAA predictor")
    return features


def fit_probability(features, labels, train, score, c):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, solver="lbfgs", l1_ratio=0, max_iter=1000),
    )
    if set(labels.loc[train]) != {False, True}:
        raise ValueError("Logistic training fold must contain both classes")
    model.fit(features.loc[train], labels.loc[train])
    return model.predict_proba(features.loc[score])[:, 1]


def evaluate_participation(features, ledger, outer, inner):
    """Tune participation and the unconditional threshold forecast by nested log loss."""
    validate_manifests(outer, outer, inner)
    labels = ledger.set_index(KEYS)[list(TARGETS)]
    if (list(features.columns) != RATE_PREDICTORS
            or not features.index.is_unique or not labels.index.is_unique
            or set(features.index) != set(labels.index)
            or set(labels.index) != set(outer.set_index(KEYS).index)
            or (labels[TARGETS[1]] & ~labels[TARGETS[0]]).any()):
        raise ValueError("Evaluation rows or nested participation targets are inconsistent")
    predictions, tuning = [], []
    for fold, held_out in outer.groupby("outer_fold"):
        inner_ids = inner.loc[inner.outer_fold.eq(fold)].set_index(KEYS).inner_fold
        validation = held_out.set_index(KEYS).index
        train = inner_ids.index
        any_pa, threshold = (labels[target] for target in TARGETS)
        # Cache each candidate's inner OOF probabilities from training players only.
        best = {}
        multiplier = 1.0
        for target, y in [(TARGETS[0], any_pa), (TARGETS[1], threshold)]:
            probabilities, losses = {}, {}
            for c in CS:
                oof = pd.Series(index=train, dtype=float)
                for inner_fold in sorted(inner_ids.unique()):
                    fitting = inner_ids.index[inner_ids.ne(inner_fold)]
                    score = inner_ids.index[inner_ids.eq(inner_fold)]
                    if target == TARGETS[1]:
                        fitting = fitting[any_pa.loc[fitting].to_numpy()]
                    oof.loc[score] = fit_probability(features, y, fitting, score, c)
                probabilities[c] = oof
                losses[c] = log_loss(y.loc[train], oof * multiplier, labels=[False, True])
            best[target] = min(CS, key=losses.get)
            multiplier = probabilities[best[target]]
            tuning.extend({"outer_fold": fold, "target": target, "c": c, "inner_log_loss": loss,
                           "selected": c == best[target]} for c, loss in losses.items())

        any_probability = fit_probability(features, any_pa, train, validation, best[TARGETS[0]])
        conditional_probability = fit_probability(
            features, threshold, train[any_pa.loc[train].to_numpy()], validation, best[TARGETS[1]]
        )
        result = held_out.set_index(KEYS).join(labels.loc[validation])
        result["p_75_given_any_mlb_pa"] = conditional_probability
        result[f"p_{TARGETS[0]}"] = any_probability
        result[f"p_{TARGETS[1]}"] = any_probability * conditional_probability
        for target in TARGETS:
            result[f"baseline_{target}"] = labels.loc[train, target].mean()
        predictions.append(result.reset_index())
    return pd.concat(predictions, ignore_index=True).sort_values(KEYS), pd.DataFrame(tuning)


def score_predictions(oof):
    """Report pooled/fold/year scores and fixed-bin out-of-fold reliability diagnostics."""
    metrics, calibration = [], []
    groups = [("pooled", "all", oof)]
    for column in ("outer_fold", "outcome_year"):
        groups.extend((column, value, rows) for value, rows in oof.groupby(column))
    for scope, group, rows in groups:
        for target in TARGETS:
            y = rows[target]
            for model, prefix in [("logistic", "p_"), ("training_prevalence", "baseline_")]:
                probability = rows[prefix + target]
                both_classes = y.nunique() == 2
                metrics.append({
                    "scope": scope, "group": group, "target": target, "model": model,
                    "n": len(y), "positives": int(y.sum()), "prevalence": y.mean(),
                    "mean_probability": probability.mean(),
                    "auroc": roc_auc_score(y, probability) if both_classes else None,
                    "average_precision": average_precision_score(y, probability) if both_classes else None,
                    "brier": brier_score_loss(y, probability),
                    "log_loss": log_loss(y, probability, labels=[False, True]),
                })
                if scope == "pooled":
                    bins = np.minimum((probability * 10).astype(int), 9)
                    for i in range(10):
                        mask = bins.eq(i)
                        calibration.append({
                            "target": target, "model": model, "bin_left": i / 10,
                            "bin_right": (i + 1) / 10, "n": int(mask.sum()),
                            "positives": int(y[mask].sum()), "mean_probability": probability[mask].mean(),
                            "observed_rate": y[mask].mean(),
                        })
    return pd.DataFrame(metrics), pd.DataFrame(calibration)
