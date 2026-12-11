import numpy as np
import pandas as pd
import pytest

from callup.full_cohort_context_v3 import FIXED_WEIGHTS, event_features
from callup.issue16_comparison_v1 import (
    FEATURES,
    aligned_features,
    denominator_weights,
    fit_predict,
    predict_models,
    tune_models,
    validated_history,
)
from callup.modeling import ridge_pipeline
from callup.pooled_model_comparison import KEYS
from callup.woba_audit import KNOWN_EVENTS


@pytest.fixture
def train():
    return pd.DataFrame({
        "player_id": range(1, 9), "season": 2023, "inner_fold": [1, 2, 3, 4] * 2,
        "standard_woba_target": [.2, .3, .1, .4] * 2, "woba_denominator": [1, 2, 3, 10] * 2,
    }).assign(**{c: np.arange(8) * (i + 1) for i, c in enumerate(FEATURES["rates"])})


def test_exposure_weights_match_constant_and_ridge(train):
    features = FEATURES["rates"]
    score = train[[*KEYS, *features]]
    d = train.woba_denominator
    y = train.standard_woba_target
    np.testing.assert_allclose(denominator_weights(train), d / d.mean())
    np.testing.assert_allclose(fit_predict("exposure_mean", {}, train, score[KEYS], []), np.average(y, weights=d))
    ridge = ridge_pipeline().fit(train[features], y, ridge__sample_weight=d / d.mean())
    np.testing.assert_allclose(fit_predict("exposure_ridge", {"alpha": 1}, train, score, features),
                               ridge.predict(score[features]))
    with pytest.raises(ValueError, match="positive training"):
        denominator_weights(train.assign(woba_denominator=0))


def test_rejects_leaking_scoring_inputs_and_mixed_player_folds(train):
    features = FEATURES["rates"]
    with pytest.raises(ValueError, match="Unexpected scoring"):
        fit_predict("ridge", {"alpha": 1}, train, train[[*KEYS, "woba_denominator"]],
                    ["woba_denominator"])
    with pytest.raises(ValueError, match="Unexpected scoring"):
        fit_predict("ridge", {"alpha": 1}, train, train[[*KEYS, *features, "standard_woba_target"]], features)
    extra = train.iloc[[0]].assign(season=2024, inner_fold=2)
    with pytest.raises(ValueError, match="player-grouped"):
        tune_models(pd.concat([train, extra]), "rates", ["ridge"])


def test_history_cutoff_and_missing_history_blend(train):
    features = FEATURES["history"]
    history = train[KEYS].iloc[:3].assign(
        prediction_date="2024-01-01", prior_mlb_archive_max_date="2023-10-01",
        prior_mlb_first_archive_year=2023, prior_mlb_last_archive_year=2023, prior_mlb_archive_years=1,
        prior_mlb_observed=[1, 0, 1], prior_mlb_d=[100, np.nan, 0],
        prior_mlb_woba_fixed=[.35, np.nan, np.nan],
    )
    score = validated_history(history)[[*KEYS, *features]]
    center = train.standard_woba_target.mean()
    p = fit_predict("prior_blend", {"k": 25}, train, score, features)
    assert p.tolist() == pytest.approx([(100 * .35 + 25 * center) / 125, center, center])
    with pytest.raises(ValueError, match="forecast timing"):
        validated_history(history.assign(prior_mlb_archive_max_date="2024-01-01"))
    with pytest.raises(ValueError, match="forecast timing"):
        validated_history(history.fillna({"prior_mlb_woba_fixed": 0}))


def test_history_pools_unintentional_walks_and_uses_common_event_credits():
    counts = pd.DataFrame(0, index=[2023, 2024], columns=sorted(KNOWN_EVENTS))
    counts.loc[2023, ["walk", "intent_walk"]] = [2, 3]
    counts.loc[2024, ["single", "strikeout"]] = [1, 4]
    pool = event_features(counts.sum().to_frame().T).iloc[0]
    assert pool.d == 7
    assert pool.woba_fixed == pytest.approx((2 * FIXED_WEIGHTS["walk"] + FIXED_WEIGHTS["single"]) / 7)


def test_alignment_preserves_order_and_rejects_missing_or_duplicate_keys(train):
    features = train[[*KEYS, "aaa_pa"]]
    pd.testing.assert_frame_equal(aligned_features(train[KEYS], features.iloc[::-1]), features)
    with pytest.raises(ValueError, match="Missing feature keys"):
        aligned_features(train[KEYS], features.iloc[1:])
    with pytest.raises(pd.errors.MergeError):
        aligned_features(train[KEYS], pd.concat([features, features.iloc[[0]]]))


def test_cv_and_predictions_reproduce_and_allow_later_season_player_overlap(train):
    first = tune_models(train, "rates", ["ridge", "boosting"])
    second = tune_models(train, "rates", ["ridge", "boosting"])
    assert first[0] == second[0]
    pd.testing.assert_frame_equal(first[1], second[1])
    pd.testing.assert_frame_equal(first[2], second[2])
    test = train[[*KEYS, *FEATURES["rates"]]].assign(season=2024)
    a = predict_models(train, test, "rates", first[0])
    b = predict_models(train, test, "rates", second[0])
    pd.testing.assert_frame_equal(a, b)
    assert a.player_id.tolist() == train.player_id.tolist()
