import numpy as np
import pandas as pd
import pytest

from callup.ridge_feature_study import RATE_PREDICTORS
from scripts.run_full_data_regression_v1 import fit_unweighted, summarize


def test_unweighted_uses_all_targets_and_ignores_training_exposure():
    train = pd.DataFrame({
        "player_id": np.arange(12), "season": 2023, "outcome_year": 2024,
        "standard_woba_target": np.linspace(.12, .38, 12),
        "woba_denominator": [1, 4, 8, 16] * 3,
        **{name: np.linspace(.1, .5, 12) for name in RATE_PREDICTORS},
    })
    folds = train[["player_id", "season"]].assign(inner_fold=[1, 2, 3, 4] * 3)
    score = train[["player_id", "season", *RATE_PREDICTORS]].iloc[:2].assign(season=2024)
    p, grid = fit_unweighted(train, score, folds)
    changed, _ = fit_unweighted(train.assign(woba_denominator=900), score, folds)
    np.testing.assert_array_equal(p, changed)
    assert grid.reviewed_rows.eq(12).all()
    assert grid.selected.sum() == 1
    with pytest.raises(ValueError, match="cutoff-safe"):
        fit_unweighted(train, score.assign(official_mlb_pa=25), folds)
    with pytest.raises(ValueError, match="align"):
        fit_unweighted(train, score, folds.iloc[:-1])


def test_scoring_omits_unreviewed_and_reports_population_spread():
    frame = pd.DataFrame({
        "official_mlb_pa": [1, 80, 301, 350, 0],
        "standard_woba_target": [.15, .3, .36, np.nan, np.nan],
        "weighted": [.2, .25, .3, .4, .4],
        "unweighted": [.2, .3, .4, .5, .5],
        "mean": .27, "median": .29,
    })
    metrics, paired = summarize(frame)
    pooled = metrics.query("group == 'all'").set_index("model")
    assert pooled.rows.eq(3).all()
    assert pooled.loc["mean", "prediction_std"] == 0
    assert pooled.loc["weighted", "prediction_std"] == pytest.approx(np.std([.2, .25, .3]))
    assert metrics.query("group == '300+'").r2.isna().all()
    assert paired.query("group == '300+'").delta_r2.isna().all()
