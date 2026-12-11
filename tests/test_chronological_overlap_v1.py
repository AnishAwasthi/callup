import numpy as np
import pandas as pd
import pytest

from callup.ridge_feature_study import RATE_PREDICTORS
from scripts.run_chronological_overlap_v1 import check_timing, fit_protocol


def test_cutoff_rejects_future_training_event():
    rows = pd.DataFrame({
        "season": [2023, 2024], "outcome_year": [2024, 2025], "mlb_pa": 50,
        "prediction_date": ["2024-01-01", "2025-01-01"],
        "mlb_first_date": ["2024-04-01", "2025-04-01"],
        "mlb_last_date": ["2024-09-30", "2025-09-30"],
    })
    assert check_timing(rows) == "2024-09-30"
    with pytest.raises(ValueError, match="forecast cutoff"):
        check_timing(rows.assign(mlb_last_date=["2025-01-01", "2025-09-30"]))


def test_forward_scoring_accepts_returning_ids_and_rejects_future_inputs():
    train = pd.DataFrame({
        "player_id": np.arange(20), "season": 2023, "outcome_year": 2024,
        "standard_woba_target": np.linspace(.15, .35, 20), "woba_denominator": np.arange(10, 30),
        **{name: np.linspace(.1, .4, 20) for name in RATE_PREDICTORS},
    })
    score = train[["player_id", "season", *RATE_PREDICTORS]].iloc[:2].assign(season=2024)
    pred, _, folds = fit_protocol(train, score)
    assert pred.player_id.tolist() == [0, 1]
    assert folds.groupby("player_id").inner_fold.nunique().eq(1).all()
    assert pred["mean"].iloc[0] == pytest.approx(train.standard_woba_target.mean())
    with pytest.raises(ValueError, match="chronological keys"):
        fit_protocol(train, score.assign(standard_woba_target=.99))
    with pytest.raises(ValueError, match="chronological keys"):
        fit_protocol(train.assign(outcome_year=2025), score)
    with pytest.raises(ValueError, match="chronological keys"):
        fit_protocol(pd.concat([train, train.iloc[:1]]), score)
