"""Exact pitch splits and same-season pitch comparisons for the original Issue #21."""

import numpy as np
from sklearn.model_selection import GroupKFold

from callup.strikeout import (
    BREAKING,
    COUNTS,
    GRIDS,
    KEYS,
    PITCH_TRIALS,
    TAKE,
    Inputs,
    classify_pitches,
    estimator,
    evaluate,
    fit_baseline_b,
    predict_b,
)
from callup.strikeout_review import influence
from scripts.features_basic import CONTACT, SWING

EXACT_RATES = {
    "four_seam_whiff": ("four_seam_misses", "four_seam_swings"),
    "breaking_chase": ("exact_breaking_chases", "breaking_outside_pitches"),
}
EXACT_COUNTS = ["four_seam_pitches", "breaking_pitches", "breaking_located_pitches",
                *[field for pair in EXACT_RATES.values() for field in pair]]
MEASUREMENTS = {
    "velocity_mph": ("release_speed", 1),
    "horizontal_in": ("pfx_x", 12),
    "absolute_horizontal_in": ("pfx_x", 12),
    "vertical_pfx_in": ("pfx_z", 12),
}
PITCH_NAMES = {
    "FF": "Four-seam", "SI": "Sinker", "SL": "Slider", "ST": "Sweeper",
    "CU": "Curveball", "KC": "Knuckle curve", "SV": "Slurve", "CS": "Slow curve",
    "SC": "Screwball", "CH": "Changeup", "FS": "Splitter", "FC": "Cutter",
    "FA": "Fastball (generic)", "FT": "Two-seam", "EP": "Eephus", "KN": "Knuckleball",
    "FO": "Forkball", "PO": "Pitchout", "UNCLASSIFIED": "Unclassified",
}


def exact_pitch_counts(pitches, season):
    tagged = classify_pitches(pitches, season)
    eligible = tagged["description"].isin(SWING | TAKE)
    ff = eligible & tagged["pitch_type"].eq("FF")
    breaking = eligible & tagged["pitch_type"].isin(BREAKING)
    outside = breaking & tagged["outside_breaking"]
    coords = tagged[["plate_x", "plate_z", "sz_top", "sz_bot"]]
    located = np.isfinite(coords).all(axis=1) & tagged["sz_top"].gt(tagged["sz_bot"])
    return tagged.assign(
        four_seam_pitches=ff, four_seam_misses=ff & tagged["description"].isin(SWING - CONTACT),
        four_seam_swings=ff & tagged["swing"], breaking_pitches=breaking,
        breaking_located_pitches=breaking & located,
        breaking_outside_pitches=outside, exact_breaking_chases=outside & tagged["swing"],
    ).groupby(KEYS, as_index=False)[EXACT_COUNTS].sum()


def add_exact_rates(pool, counts):
    merged = pool.merge(counts, on=KEYS, how="left", validate="one_to_one")
    merged[EXACT_COUNTS] = merged[EXACT_COUNTS].fillna(0).astype(int)
    return merged.assign(**{
        name: merged[num] / merged[den].replace(0, np.nan)
        for name, (num, den) in EXACT_RATES.items()
    })


def pitch_type_summary(pitches, season):
    tagged = classify_pitches(pitches, season)
    data = tagged.loc[tagged["description"].isin(SWING | TAKE)].copy()
    code = data["pitch_type"].astype("string").str.strip().str.upper()
    data["pitch_code"] = code.mask(code.isna() | code.isin({"", "UN"}), "UNCLASSIFIED")
    classified = int(data["pitch_code"].ne("UNCLASSIFIED").sum())
    for label, (source, unit) in MEASUREMENTS.items():
        measure = data[source].where(np.isfinite(data[source])) * unit
        data[label] = measure.abs() if label == "absolute_horizontal_in" else measure
    grouped = data.groupby("pitch_code")
    result = grouped.size().to_frame("pitches")
    result["classified_denominator"] = classified
    result["classified_share_pct"] = (100 * result["pitches"] / classified
                                      if classified else np.nan)
    result.loc[result.index == "UNCLASSIFIED", "classified_share_pct"] = np.nan
    for label in MEASUREMENTS:
        result[label] = grouped[label].mean()
        result[f"{label}_n"] = grouped[label].count()
        result[f"{label}_missing"] = result["pitches"] - result[f"{label}_n"]
    return result


def compare_pitch_types(aaa, mlb, season):
    codes = aaa.index.union(mlb.index)
    sides = {}
    for level, frame in (("AAA", aaa), ("MLB", mlb)):
        side = frame.reindex(codes)
        side["classified_denominator"] = frame["classified_denominator"].iloc[0]
        counts = ["pitches", *[f"{label}_{suffix}" for label in MEASUREMENTS
                               for suffix in ("n", "missing")]]
        side[counts] = side[counts].fillna(0).astype(int)
        if side["classified_denominator"].iloc[0] > 0:
            side.loc[(side.index != "UNCLASSIFIED") & side["pitches"].eq(0),
                     "classified_share_pct"] = 0
        sides[level] = side
    compare = sides["AAA"].add_suffix("_AAA").join(sides["MLB"].add_suffix("_MLB"))
    for column in aaa.columns:
        compare[f"{column}_MLB_minus_AAA"] = sides["MLB"][column] - sides["AAA"][column]
    compare["pitch_name"] = [PITCH_NAMES.get(code, f"Other Savant code ({code})") for code in codes]
    compare["coverage"] = np.select(
        [sides["AAA"]["pitches"].eq(0), sides["MLB"]["pitches"].eq(0),
         sides["AAA"]["pitches"].lt(100) | sides["MLB"]["pitches"].lt(100)],
        ["unavailable in AAA", "unavailable in MLB", "rare at either level (<100 pitches)"],
        default="observed at both levels",
    )
    return compare.reset_index().assign(season=season)


def fit_inputs(fit, test):
    # The original input transformer reserves two columns for legacy pitch rates.
    # Supply placeholders and replace both columns with the exact splits below.
    fit = fit.assign(**dict.fromkeys(COUNTS, 0))
    test = test.assign(**dict.fromkeys(COUNTS, 0))
    baseline = Inputs.fit(fit)
    a_fit, x_fit = baseline.transform(fit)
    a_test, x_test = baseline.transform(test)
    for col, (num, den) in enumerate(EXACT_RATES.values(), start=3):
        trials = fit[den].sum()
        pooled = fit[num].sum() / trials if trials else .5
        for rows, matrix in ((fit, x_fit), (test, x_test)):
            matrix[:, col] = (rows[num] + PITCH_TRIALS * pooled) / (rows[den] + PITCH_TRIALS)
    return a_fit, x_fit, a_test, x_test


def exact_forecast(train, test):
    if (test["season"].ne(2025).any() or test["outcome_year"].ne(2026).any()
            or not train["season"].isin([2023, 2024]).all()
            or not train["outcome_year"].eq(train["season"] + 1).all()
            or test[["target", "mlb_pa", "mlb_k"]].notna().any().any()):
        raise ValueError("Expected a blinded 2025 AAA cohort and 2023/24 development cohorts")
    train = train.loc[train["target"].notna()]
    if not train["mlb_pa"].gt(0).all() or not np.allclose(train["target"], train["mlb_k"] / train["mlb_pa"]):
        raise ValueError("Expected positive-PA development K/PA")
    baseline = dict.fromkeys(("A", "B"), 0.0)
    scores = {model: dict.fromkeys(grid, 0.0) for model, grid in GRIDS.items()}
    for a, b in GroupKFold(5).split(train, groups=train["player_id"]):
        fit, val = train.iloc[a], train.iloc[b]
        a_fit, x_fit, a_val, x_val = fit_inputs(fit, val)
        y = val["target"]
        b_val = predict_b(a_val, x_val, fit_baseline_b(a_fit, x_fit, fit["target"]))
        for model, pred in (("A", a_val), ("B", b_val)):
            baseline[model] += np.abs(pred - y).sum()
        for model, grid in scores.items():
            for setting in grid:
                pred = estimator(model, setting).fit(x_fit, fit["target"]).predict(x_val).clip(0, 1)
                grid[setting] += np.abs(pred - y).sum()

    settings = {model: min(grid, key=grid.get) for model, grid in scores.items()}
    primary = min(settings, key=lambda model: scores[model][settings[model]])
    a_fit, x_fit, a_test, x_test = fit_inputs(train, test)
    weight = fit_baseline_b(a_fit, x_fit, train["target"])
    preds = {"A": a_test, "B": predict_b(a_test, x_test, weight)}
    for model, setting in settings.items():
        preds[model] = estimator(model, setting).fit(x_fit, train["target"]).predict(x_test).clip(0, 1)
    out = test.drop(columns=["target", "mlb_pa", "mlb_k", "reached_mlb"], errors="ignore")
    return out.assign(**preds), {
        "labeled_training_rows": len(train), "labeled_training_players": train["player_id"].nunique(),
        "cv_baseline_mae": {k: error / len(train) for k, error in baseline.items()},
        "cv_pitch_mae": {model: {k: error / len(train) for k, error in grid.items()}
                         for model, grid in scores.items()},
        "settings": settings, "primary_pitch_model": primary, "baseline_b_weight": weight,
    }


def exact_coverage(frame):
    return {
        rate: {"successes": int(frame[num].sum()), "trials": int(frame[den].sum()),
               "available": int(frame[den].gt(0).sum()), "unavailable": int(frame[den].eq(0).sum()),
               "trials_p10_p50_p90": frame[den].quantile([.1, .5, .9]).tolist()}
        for rate, (num, den) in EXACT_RATES.items()
    }


def score_exact(rows, primary):
    result = evaluate(rows.assign(**dict.fromkeys(COUNTS, 0)), primary)
    scored = rows.loc[rows["target"].notna()]
    no_history = scored["prior_pa"].eq(0)
    for stats in result["groups"].values():
        stats.pop("exposure", None)
    for name, group in (("all", scored), ("no_prior_mlb", scored.loc[no_history]),
                        ("returning", scored.loc[~no_history])):
        stats = result["groups"][name]
        stats["pitch_coverage"] = exact_coverage(group)
        stats["paired_influence"] = {
            model: influence(group, model, result["strongest_baseline"]) for model in "ABCD"
        }
    overall = result["groups"]["all"]
    spec_test = overall["models"][primary]
    gains = overall["paired_influence"][primary]
    result["supported_success"] = bool(
        result["meets_provisional_point_threshold"] and spec_test["mae_delta_ci"][1] < 0
        and gains["share_improved"] > .5 and gains["total_gain"] > 0
        and gains["top5_sum"] <= .5 * gains["total_gain"]
    )
    return result
