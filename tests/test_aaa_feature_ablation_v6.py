from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from callup.aaa_feature_ablation_v6 import (
    CELLS,
    FEATURES,
    SUPPORT,
    VENUES,
    age_reference,
    evaluate,
    park_background,
    park_reference,
    validate_features,
)
from callup.full_cohort_context_v3 import CONSTANTS, fit_grid
from callup.pooled_model_comparison import KEYS, PROVENANCE
from scripts.run_aaa_feature_ablation_v6 import AAA, STAGE1, STAGE2, run


def test_alignment_and_low_or_zero_exposure():
    starter = pd.DataFrame({"player_id": [1, 2], "season": 2023, "prediction_date": "2024-01-01",
                            "aaa_pa": 150})
    features = starter.copy()
    for name, (n, d) in SUPPORT.items():
        features[n], features[d] = [0, 1], [0, 1]
        features[name] = [np.nan, 1.0]
    features["launch_angle_iqr"] = np.nan
    validate_features(features, starter)
    bad = features.assign(chase_rate=[0.0, 1.0])
    with pytest.raises(ValueError, match="denominator"):
        validate_features(bad, starter)
    with pytest.raises(ValueError, match="starter keys"):
        validate_features(features.assign(player_id=[1, 999]), starter)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_features(pd.concat([features, features]), starter)


def test_age_reference_ignores_held_out_ages():
    features = pd.DataFrame({"player_id": [1, 2], "season": 2023,
                             "age_at_aaa_midseason": [23.0, 31.0]})
    exposure = pd.DataFrame({"player_id": [1, 2], "season": 2023, "batting_league": "IL", "pa": [99, 500]})
    a, means = age_reference(features, exposure, {1})
    changed = features.assign(age_at_aaa_midseason=[23.0, 60.0])
    b, changed_means = age_reference(changed, exposure, {1})
    pd.testing.assert_frame_equal(means, changed_means)
    assert a.age_relative_to_league.tolist() == [0.0, 8.0]
    assert b.age_relative_to_league.tolist() == [0.0, 37.0]
    assert age_reference(features, exposure, set())[0].age_relative_to_league.isna().all()


def test_park_reference_ignores_held_out_events_and_own_events():
    own = pd.DataFrame([
        {"player_id": p, "season": 2023, "park_league": "IL", "game_venue_id": v,
         "own_home_d": 10, "own_away_d": 10, "own_home_credit": float(p), "own_away_credit": 2.0}
        for p in [1, 2] for v in [100, 200]
    ])
    features = pd.DataFrame({"player_id": [1, 2], "season": 2023, "aaa_park_exposure_d": 40})
    background = pd.DataFrame({"season": 2023, "park_league": "IL", "game_venue_id": [100, 200],
                               "home_d": 500, "away_d": 600,
                               "home_credit": [150.0, 200.0], "away_credit": [180.0, 220.0]}).set_index(VENUES)

    def get_reference(records):
        contribution = records.groupby(VENUES)[[f"own_{cell}" for cell in CELLS]].sum()
        contribution.columns = CELLS
        total = background.add(contribution).add_prefix("venue_").reset_index()
        return park_reference(features, records, park_background(total, records), {1})

    a = get_reference(own)
    edited = own.copy()
    edited.loc[edited.player_id.eq(2), "own_home_credit"] = 80
    pd.testing.assert_frame_equal(get_reference(edited), a)
    edited.loc[edited.player_id.eq(1), "own_home_credit"] = 85
    assert get_reference(edited).aaa_park_context_factor.iloc[0] == pytest.approx(
        a.aaa_park_context_factor.iloc[0]
    )
    assert a.park_reference_coverage.eq(1).all()


def test_train_only_preprocessing_and_group_rejection():
    predictors = FEATURES["C"]
    train = pd.DataFrame({name: [0.0, .3, .7] for name in predictors})
    train["chase_rate"] = [np.nan, .4, .6]
    train["standard_woba_target"] = [.25, .30, .34]
    held = train.iloc[[0]].copy()
    altered = pd.concat([held, held.assign(**dict.fromkeys(predictors, 5000.0))])
    first = next(fit_grid(train, held, predictors, [(1, 0)]))[1]
    second = next(fit_grid(train, altered, predictors, [(1, 0)]))[1]
    np.testing.assert_allclose(first, second[:1], rtol=0, atol=1e-12)
    rows = pd.DataFrame({"player_id": [1, 1, 2, 3, 4], "season": [2023, 2024, 2024, 2024, 2024],
                         "outcome_year": [2024, 2025, 2025, 2025, 2025], "split": "test"})
    with pytest.raises(ValueError, match="Player crosses"):
        evaluate(rows, rows[PROVENANCE].assign(outer_fold=range(1, 6)), None, None, None, None, None)


INPUTS = (
    *(STAGE1 / name for name in ('run.json', 'outer_folds.csv', 'inner_folds.csv', 'participation_oof.csv')),
    *(STAGE2 / name for name in ('run.json', 'conditional_target_ledger.csv', 'conditional_oof.csv')),
    *(AAA / name for name in ('run.json', 'integrated_features.csv', 'league_player_exposure.csv', 'player_venue_factors.csv', 'park_factors.csv', 'feature_coverage.csv')),
)


@pytest.mark.skipif(any(not path.is_file() for path in INPUTS),
                    reason="requires complete saved prerequisite research artifacts")
def test_five_feature_control_and_held_out_evaluation_keys(tmp_path: Path):
    run(tmp_path)
    oof = pd.read_csv(tmp_path / "conditional_oof.csv").sort_values(KEYS).reset_index(drop=True)
    old = pd.read_csv(STAGE2 / "conditional_oof.csv").sort_values(KEYS).reset_index(drop=True)
    fields = [*KEYS, "outer_fold", "standard_woba_target", *CONSTANTS]
    pd.testing.assert_frame_equal(oof[fields], old[fields], atol=1e-14, rtol=0)
    for a, b in [("eligible_A", "eligible_ridge"), ("expanded_weighted_A", "weighted_ridge")]:
        np.testing.assert_allclose(oof[a], old[b], atol=1e-12, rtol=0)
    assert len(oof) == 441 and oof.historical_239.sum() == 238 and not oof.duplicated(KEYS).any()
    refs = pd.read_csv(tmp_path / "partition_references.csv")
    for _, partition in refs.groupby(["outer_fold", "inner_fold"]):
        assert not partition.duplicated(KEYS).any()
        assert partition.groupby("player_id").partition.nunique().eq(1).all()
