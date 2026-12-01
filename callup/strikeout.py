"""Issue #21 next-season MLB strikeout forecasting."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.features_basic import CONTACT, NO_PITCH, SWING

KEYS = ["player_id", "season"]
FASTBALL = {"FF", "SI"}
BREAKING = {"SL", "ST", "SV", "CU", "KC", "CS", "SC"}
TAKE = {"ball", "blocked_ball", "called_strike", "hit_by_pitch", "pitchout", "intent_ball"}
COUNTS = ["fast_pitches", "fast_swings", "fast_contact", "outside_breaking", "breaking_chases"]
PITCH_COLUMNS = [
    "game_date", "game_pk", "at_bat_number", "pitch_number", "batter", "pitch_type",
    "description", "release_speed", "plate_x", "plate_z", "sz_top", "sz_bot", "pfx_x", "pfx_z",
]
PRIOR_PA = 200
PITCH_TRIALS = 25
GRIDS = {"C": (1, 10, 100), "D": (3, 7)}
MIN_MAE_GAIN = 0.05
MAX_RMSE_LOSS = 0.25  # percentage points


def season_lines(splits: list[dict], season: int) -> pd.DataFrame:
    """Collapse organization/league splits by MLBAM ID, preferring a supplied total."""
    if not splits:
        raise ValueError(f"No official batting lines for {season}")
    rows = []
    for split in splits:
        if int(split["season"]) != season:
            raise ValueError(f"Unexpected batting season for {season}")
        stat = split["stat"]
        rows.append({
            "player_id": int(split["player"]["id"]),
            "pa": int(stat["plateAppearances"]),
            "k": int(stat["strikeOuts"]),
            "total": not split.get("team") and not split.get("league"),
        })
    lines = pd.DataFrame(rows)
    if (lines["k"].lt(0) | lines["pa"].lt(lines["k"])).any():
        raise ValueError("Invalid batting counts")
    use_total = lines.groupby("player_id")["total"].transform("any")
    if lines.loc[lines["total"], "player_id"].duplicated().any():
        raise ValueError("Multiple total lines for a player")
    return (
        lines.loc[~use_total | lines["total"]]
        .groupby("player_id", as_index=False)[["pa", "k"]].sum()
        .assign(season=season)
    )


def classify_pitches(pitches: pd.DataFrame, season: int) -> pd.DataFrame:
    """Use only season pitches known before January 1 of the forecast year."""
    dates = pd.to_datetime(pitches["game_date"], errors="raise")
    use = dates.dt.year.eq(season) & pitches["batter"].notna()
    data = pitches.loc[use].drop_duplicates(["game_pk", "at_bat_number", "pitch_number"]).copy()
    data["player_id"] = data["batter"].astype(int)
    description = data["description"]
    physical = description.notna() & ~description.isin(NO_PITCH)
    known = description.isin(TAKE | SWING)
    data["swing"] = description.isin(SWING)
    data["contact"] = description.isin(CONTACT)
    loc = data[["plate_x", "plate_z", "sz_bot", "sz_top"]]
    valid_zone = np.isfinite(loc).all(axis=1) & data["sz_top"].gt(data["sz_bot"])
    outside = valid_zone & (
        data["plate_x"].abs().gt(0.83) | data["plate_z"].lt(data["sz_bot"])
        | data["plate_z"].gt(data["sz_top"])
    )
    fast = physical & data["pitch_type"].isin(FASTBALL) & data["release_speed"].ge(95)
    chase = known & outside & data["pitch_type"].isin(BREAKING)
    return data.assign(
        physical=physical, season=season, fast_pitches=fast,
        fast_swings=fast & data["swing"], fast_contact=fast & data["contact"],
        outside_breaking=chase, breaking_chases=chase & data["swing"],
    )


def pitch_features(tagged: pd.DataFrame) -> pd.DataFrame:
    return tagged.groupby(KEYS, as_index=False)[COUNTS].sum()


def pitch_mix(tagged: pd.DataFrame, level: str) -> pd.DataFrame:
    """Aggregate exposure by type and velocity band, with measurement counts."""
    data = tagged.loc[tagged["physical"]].copy()
    data["pitch_type"] = data["pitch_type"].fillna("unclassified")
    band = pd.cut(data["release_speed"], [-np.inf, 85, 90, 95, 100, np.inf], right=False)
    data["band"] = band.astype(str).where(band.notna(), "missing")
    data["abs_horizontal_in"] = 12 * data["pfx_x"].abs()
    data["vertical_in"] = 12 * data["pfx_z"]
    group = data.groupby(["season", "pitch_type", "band"], observed=True)
    summary = group.agg(
        pitches=("physical", "size"), velocity_n=("release_speed", "count"),
        mph=("release_speed", "mean"), horizontal_n=("abs_horizontal_in", "count"),
        abs_horizontal_in=("abs_horizontal_in", "mean"), vertical_n=("vertical_in", "count"),
        vertical_in=("vertical_in", "mean"), swings=("swing", "sum"), contacts=("contact", "sum"),
        outside_breaking=("outside_breaking", "sum"), breaking_chases=("breaking_chases", "sum"),
    ).reset_index()
    summary["pitch_share"] = summary["pitches"] / len(data)
    summary["level"] = level
    return summary


def make_predictors(
    aaa: pd.DataFrame, features: pd.DataFrame, mlb: pd.DataFrame, season: int,
) -> pd.DataFrame:
    """Join AAA totals/counts and strictly pre-cutoff MLB history."""
    pool = aaa.loc[aaa["season"].eq(season) & aaa["pa"].gt(0)].rename(
        columns={"pa": "aaa_pa", "k": "aaa_k"},
    )
    pool = pool.merge(features, on=KEYS, how="left", validate="one_to_one")
    pool[COUNTS] = pool[COUNTS].fillna(0).astype(int)
    history = mlb.loc[mlb["season"].le(season)].groupby("player_id")[["pa", "k"]].sum()
    pool = pool.join(history.rename(columns={"pa": "prior_pa", "k": "prior_k"}), on="player_id")
    pool[["prior_pa", "prior_k"]] = pool[["prior_pa", "prior_k"]].fillna(0).astype(int)
    pool["prior_k_pct"] = pool["prior_k"] / pool["prior_pa"].replace(0, np.nan)
    pool["aaa_k_pct"] = pool["aaa_k"] / pool["aaa_pa"]
    pool["fast_contact_pct"] = pool["fast_contact"] / pool["fast_swings"].replace(0, np.nan)
    pool["breaking_chase_pct"] = pool["breaking_chases"] / pool["outside_breaking"].replace(0, np.nan)
    return pool.assign(outcome_year=season + 1, prediction_date=f"{season + 1}-01-01")


def attach_outcome(pool: pd.DataFrame, mlb: pd.DataFrame) -> pd.DataFrame:
    """Use official next-season K and PA. A completed season's unmatched ID has zero PA."""
    outcome = mlb.rename(columns={"season": "outcome_year", "pa": "mlb_pa", "k": "mlb_k"})
    if not set(pool["outcome_year"]).issubset(outcome["outcome_year"]):
        raise ValueError("Missing official next-season batting totals")
    result = pool.merge(outcome, on=["player_id", "outcome_year"], how="left", validate="one_to_one")
    result[["mlb_pa", "mlb_k"]] = result[["mlb_pa", "mlb_k"]].fillna(0).astype(int)
    result["reached_mlb"] = result["mlb_pa"].gt(0)
    result["target"] = result["mlb_k"] / result["mlb_pa"].replace(0, np.nan)
    return result


@dataclass
class Inputs:
    """Fold-local centers and AAA translation used by the MLB history adjustment."""

    translation: LinearRegression
    pitch_means: tuple[float, float]

    @classmethod
    def fit(cls, rows: pd.DataFrame):
        means = tuple(
            rows[num].sum() / max(1, rows[den].sum()) if rows[den].any() else 0.5
            for num, den in (("fast_contact", "fast_swings"), ("breaking_chases", "outside_breaking"))
        )
        return cls(LinearRegression().fit(rows[["aaa_k_pct"]], rows["target"]), means)

    def transform(self, rows: pd.DataFrame):
        a = self.translation.predict(rows[["aaa_k_pct"]]).clip(0, 1)
        prior = rows["prior_pa"].gt(0)
        # Center the shrunk MLB rate on A. No MLB PA implies zero adjustment.
        adjustment = (rows["prior_k"] - a * rows["prior_pa"]) / (rows["prior_pa"] + PRIOR_PA)
        contact = (rows["fast_contact"] + PITCH_TRIALS * self.pitch_means[0]) / (
            rows["fast_swings"] + PITCH_TRIALS
        )
        chase = (rows["breaking_chases"] + PITCH_TRIALS * self.pitch_means[1]) / (
            rows["outside_breaking"] + PITCH_TRIALS
        )
        return a, np.column_stack([a, adjustment, prior, contact, chase])


def fit_baseline_b(a, x, target):
    adjustment = x[:, 1]
    denominator = adjustment @ adjustment
    return float(np.clip(adjustment @ (target - a) / denominator, 0, 1)) if denominator else 0.0


def predict_b(a, x, weight):
    return (a + weight * x[:, 1]).clip(0, 1)


def estimator(model, setting):
    if model == "C":
        return make_pipeline(StandardScaler(), Ridge(alpha=setting))
    return HistGradientBoostingRegressor(
        max_depth=3, max_leaf_nodes=setting, min_samples_leaf=25,
        max_iter=100, learning_rate=0.05, l2_regularization=1, early_stopping=False,
        random_state=21,
    )


def forecast(train: pd.DataFrame, test: pd.DataFrame):
    if train["outcome_year"].max() >= test["outcome_year"].min():
        raise ValueError("Forecast training outcomes must precede the test outcome year")
    train = train.loc[train["target"].notna()]
    cv = GroupKFold(n_splits=5)
    errors = {model: {setting: [] for setting in grid} for model, grid in GRIDS.items()}
    baseline_errors = {"A": [], "B": []}
    for fit_idx, val_idx in cv.split(train, groups=train["player_id"]):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        inputs = Inputs.fit(fit)
        a_fit, x_fit = inputs.transform(fit)
        a_val, x_val = inputs.transform(val)
        b_val = predict_b(a_val, x_val, fit_baseline_b(a_fit, x_fit, fit["target"]))
        for name, pred in (("A", a_val), ("B", b_val)):
            baseline_errors[name].extend(abs(pred - val["target"]))
        for model, grid in GRIDS.items():
            for setting in grid:
                pred = estimator(model, setting).fit(x_fit, fit["target"]).predict(x_val).clip(0, 1)
                errors[model][setting].extend(abs(pred - val["target"]))

    cv_mae = {name: float(np.mean(err)) for name, err in baseline_errors.items()}
    tuning = {model: {setting: float(np.mean(err)) for setting, err in grid.items()}
              for model, grid in errors.items()}
    settings = {model: min(grid, key=grid.get) for model, grid in tuning.items()}
    inputs = Inputs.fit(train)
    a_fit, x_fit = inputs.transform(train)
    a_test, x_test = inputs.transform(test)
    weight = fit_baseline_b(a_fit, x_fit, train["target"])
    predictions = {"A": a_test, "B": predict_b(a_test, x_test, weight)}
    for model, setting in settings.items():
        predictions[model] = estimator(model, setting).fit(x_fit, train["target"]).predict(x_test).clip(0, 1)
    return test.assign(**predictions), {
        "cv_baseline_mae": cv_mae, "cv_pitch_mae": tuning, "settings": settings,
        "primary_pitch_model": min(settings, key=lambda key: tuning[key][settings[key]]),
        "baseline_b_weight": weight,
    }


def _rmse(errors, axis=None):
    return np.sqrt(np.mean(errors**2, axis=axis))


def _interval(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


def evaluate(rows: pd.DataFrame, primary: str) -> dict:
    """Score all models on the same players, with paired player bootstrap intervals."""
    scored = rows.loc[rows["target"].notna()]
    if scored["player_id"].duplicated().any() or scored.empty:
        raise ValueError("Expected one observed holdout outcome per player")
    baseline_mae = scored[["A", "B"]].sub(scored["target"], axis=0).abs().mean()
    baseline = baseline_mae.idxmin()
    groups = {
        "all": scored,
        "no_prior_mlb": scored.loc[scored["prior_pa"].eq(0)],
        "returning": scored.loc[scored["prior_pa"].gt(0)],
        "pa_1_49": scored.loc[scored["mlb_pa"].between(1, 49)],
        "pa_50_199": scored.loc[scored["mlb_pa"].between(50, 199)],
        "pa_200_plus": scored.loc[scored["mlb_pa"].ge(200)],
    }
    results = {}
    rng = np.random.default_rng(21)
    for group, frame in groups.items():
        n = len(frame)
        if n == 0:
            results[group] = {"n": 0}
            continue
        samples = rng.integers(n, size=(4000, n))
        y = frame["target"].to_numpy() * 100
        base = frame[baseline].to_numpy() * 100 - y
        base_abs_boot = np.abs(base[samples]).mean(axis=1)
        base_rmse_boot = _rmse(base[samples], axis=1)
        metrics = {}
        for name in ("A", "B", "C", "D"):
            p = frame[name].to_numpy() * 100
            err = p - y
            mae = np.abs(err).mean()
            deltas = np.abs(err[samples]).mean(axis=1) - base_abs_boot
            spread = p.std()
            slope = np.mean((p - p.mean()) * (y - y.mean())) / spread**2 if spread > 1e-12 else None
            metrics[name] = {
                "mae": mae, "rmse": _rmse(err), "bias": err.mean(),
                "r2": 1 - np.mean(err**2) / np.var(y) if np.var(y) > 0 else None,
                "mean_prediction": p.mean(), "prediction_sd": spread,
                "prediction_p10_p90": np.quantile(p, [0.1, 0.9]).tolist(),
                "calibration_slope": slope,
                "calibration_intercept": y.mean() - slope * p.mean() if slope is not None else None,
                "mae_delta": mae - np.abs(base).mean(), "mae_delta_ci": _interval(deltas),
                "rmse_delta": _rmse(err) - _rmse(base),
                "rmse_delta_ci": _interval(_rmse(err[samples], axis=1) - base_rmse_boot),
            }
        results[group] = {
            "n": n, "mean_actual": y.mean(), "actual_sd": y.std(), "models": metrics,
            "exposure": exposure(frame),
        }
    primary_result = results["all"]["models"][primary]
    baseline_points = baseline_mae[baseline] * 100
    improvement = -primary_result["mae_delta"] / baseline_points if baseline_points else None
    return {
        "strongest_baseline": baseline, "groups": results,
        "primary_mae_relative_gain": improvement,
        "meets_provisional_point_threshold": bool(
            improvement is not None and improvement >= MIN_MAE_GAIN
            and primary_result["rmse_delta"] <= MAX_RMSE_LOSS
        ),
    }


def exposure(frame: pd.DataFrame) -> dict:
    return {
        column: {
            "nonzero": int(frame[column].gt(0).sum()), "total": int(frame[column].sum()),
            "p10_median_p90": frame[column].quantile([0.1, 0.5, 0.9]).tolist(),
        }
        for column in COUNTS
    }
