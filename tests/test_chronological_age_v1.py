from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from callup.chronological_age_v1 import chronological_split, fit_models, with_age_reference
from callup.pooled_model_comparison import KEYS
from callup.ridge_feature_study import RATE_PREDICTORS
from scripts.run_chronological_age_v1 import FEATURES, STAGE1, STAGE2, run


def test_split_preserves_test_and_excludes_overlap_in_training():
    rows = pd.DataFrame({
        "player_id": [2, 1, 2, 3], "season": [2023, 2023, 2024, 2024],
        "outcome_year": [2024, 2024, 2025, 2025],
        "standard_woba_target": [np.nan, .3, .8, np.nan],
    })
    split = chronological_split(rows)
    assert split.chronological_role.tolist() == ["excluded_overlap", "train", "test", "test"]
    changed = chronological_split(rows.assign(standard_woba_target=1))
    pd.testing.assert_series_equal(changed.chronological_role, split.chronological_role)
    with pytest.raises(ValueError, match="Outcome year"):
        chronological_split(rows.assign(outcome_year=2025))


def test_2023_league_reference_is_fitting_only_and_carries_forward():
    fitting = pd.DataFrame({"player_id": [1, 2], "season": 2023, "age_at_aaa_midseason": [25., 31.]})
    score = pd.DataFrame({"player_id": [3], "season": 2024, "age_at_aaa_midseason": [22.]})
    exposure = pd.DataFrame({
        "player_id": [1, 2, 3, 3], "season": [2023, 2023, 2024, 2024],
        "batting_league": ["IL", "PCL", "IL", "PCL"], "pa": [100, 100, 20, 80],
    })
    train, test, league = with_age_reference(fitting, score, exposure)
    assert league.reference_season.eq(2023).all()
    assert train.age_relative_to_league.eq(0).all()
    assert test.age_relative_to_league.item() == pytest.approx(22 - (.2 * 25 + .8 * 31))
    _, _, changed = with_age_reference(fitting, score.assign(age_at_aaa_midseason=60), exposure)
    pd.testing.assert_frame_equal(league, changed)
    with pytest.raises(ValueError, match="2023 rows"):
        with_age_reference(fitting.assign(season=2024), score, exposure)
    with pytest.raises(ValueError, match="disjoint"):
        with_age_reference(fitting, score.assign(player_id=2), exposure)


def test_fit_rejects_outcomes_in_score_frame_or_future_training():
    score = pd.DataFrame({"player_id": [3], "season": 2024, "age_at_cutoff": 23.0,
                          "age_at_aaa_midseason": 22.5, **dict.fromkeys(RATE_PREDICTORS, .2)})
    train = pd.DataFrame({"season": [2023], "outcome_year": [2024], "player_id": [1]})
    with pytest.raises(ValueError, match="only pre-cutoff"):
        fit_models(train, score.assign(standard_woba_target=.4), None)
    with pytest.raises(ValueError, match="invalid dates"):
        fit_models(train.assign(outcome_year=2025), score, None)
    with pytest.raises(ValueError, match="overlapping players"):
        fit_models(train.assign(player_id=3), score, None)


INPUTS = (
    *(STAGE1 / name for name in ('run.json', 'participation_oof.csv')),
    *(STAGE2 / name for name in ('run.json', 'conditional_target_ledger.csv')),
    *(FEATURES / name for name in ('run.json', 'integrated_features.csv', 'league_player_exposure.csv')),
)


@pytest.mark.skipif(any(not path.is_file() for path in INPUTS),
                    reason="requires complete saved prerequisite research artifacts")
def test_generated_alignment_and_deterministic_rerun(tmp_path: Path):
    run(tmp_path)
    first = {f.name: f.read_bytes() for f in tmp_path.glob("*.csv")}
    second = tmp_path / "second"
    run(second)
    assert first == {f.name: f.read_bytes() for f in second.glob("*.csv")}
    roles = pd.read_csv(tmp_path / "chronological_row_roles.csv")
    train = roles.query("chronological_role == 'train'")
    test = roles.query("chronological_role == 'test'")
    assert (len(roles), len(train), len(test)) == (926, 208, 456)
    assert not set(train.player_id) & set(test.player_id)
    prediction = pd.read_csv(tmp_path / "test_predictions.csv")
    ledger = pd.read_csv(STAGE2 / "conditional_target_ledger.csv")
    expected = ledger.query("season == 2024")[[*KEYS, "standard_woba_target"]]
    pd.testing.assert_frame_equal(prediction[expected.columns], expected.reset_index(drop=True))
    assert prediction.standard_woba_target.notna().sum() == 228
    settings = pd.read_csv(tmp_path / "selected_settings.csv").set_index("model")
    assert settings.loc["C", "k"] == settings.loc["C_fixed", "k"] == settings.loc["D_fixed", "k"]
