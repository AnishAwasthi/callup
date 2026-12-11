import numpy as np
import pandas as pd
import pytest

from callup.full_cohort_performance_v2 import (
    BASELINES,
    RIDGE_ARMS,
    arm_fit,
    exposure_weights,
)
from callup.pooled_model_comparison import KEYS, validate_manifests
from callup.ridge_feature_study import RATE_PREDICTORS
from scripts.run_full_cohort_stage1_v1 import run as run_stage1
from scripts.run_full_cohort_stage2_v2 import STAGE1, run


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    directory = tmp_path_factory.mktemp("stage2")
    stage1 = STAGE1
    if not (stage1 / "run.json").exists():
        stage1 = directory / "fixture_stage1"
        run_stage1(output=stage1)
    files = list(stage1.glob("*"))
    before = {path: path.read_bytes() for path in files}
    output = directory / "stage2"
    run(output=output, stage1_dir=stage1)
    assert before == {path: path.read_bytes() for path in files}
    return output, stage1


def test_target_availability_and_attribution(artifacts):
    output, _ = artifacts
    ledger = pd.read_csv(output / "conditional_target_ledger.csv")
    assert len(ledger) == 926 and not ledger.duplicated(KEYS).any()
    assert ledger.historical_239.sum() == 239
    assert ledger.eligible_control_training_pool.sum() == 238
    assert ledger.participation_role.eq("stage1_train_and_oof").all()
    assert ledger.conditional_role.value_counts().to_dict() == {
        "no_batting_outcome": 483, "primary_train_and_oof": 441, "unresolved_attribution": 2,
    }
    flagged = ledger.loc[ledger.unresolved_event_attribution]
    assert set(flagged.player_id) == {669722, 700242}
    assert flagged.diagnostic_standard_woba.notna().all()
    assert ledger.standard_woba_target.notna().eq(
        ledger.any_mlb_pa & ~ledger.unresolved_event_attribution
    ).all()
    assert ledger.standard_woba_target.eq(0).sum() == 16


def test_shared_grouping_and_exact_evaluation_pairs(artifacts):
    output, stage1 = artifacts
    ledger = pd.read_csv(output / "conditional_target_ledger.csv")
    outer = pd.read_csv(stage1 / "outer_folds.csv")
    inner = pd.read_csv(stage1 / "inner_folds.csv")
    validate_manifests(ledger, outer, inner)
    oof = pd.read_csv(output / "conditional_oof.csv")
    cols = [*KEYS, "outer_fold", "standard_woba_target"]
    pd.testing.assert_frame_equal(
        oof[cols], ledger.loc[ledger.standard_woba_target.notna(), cols].reset_index(drop=True)
    )
    assert oof[[*BASELINES, *RIDGE_ARMS]].notna().all().all()
    assert oof.groupby("pa_band").size().to_dict() == {"1–74": 203, "75–149": 79,
                                                       "150–299": 77, "300+": 82}
    tuning = pd.read_csv(output / "inner_ridge_scores.csv")
    for (fold, model), group in tuning.groupby(["outer_fold", "model"]):
        fitting = oof.loc[oof.outer_fold.ne(fold)]
        if model == "eligible_ridge":
            fitting = fitting.loc[fitting.historical_239]
        assert group.inner_rows.eq(len(fitting)).all()
        assert group.outer_train_rows.eq(len(fitting)).all()
        assert group.selected.sum() == 1
        assert not set(fitting.player_id) & set(oof.loc[oof.outer_fold.eq(fold), "player_id"])


def test_weights_use_fitting_exposure_only():
    train = pd.DataFrame({name: [float(i), 1.0, 2.0] for i, name in enumerate(RATE_PREDICTORS)})
    train["standard_woba_target"] = [.05, .35, .31]
    train["woba_denominator"] = [1, 40, 400]
    raw = np.array([1 / 76, 40 / 115, 400 / 475])
    np.testing.assert_allclose(exposure_weights(train, 75), raw / raw.mean())
    valid = train.iloc[[1]].copy()
    fitted = arm_fit(train, valid, "weighted_ridge", [(1.0, 75)])[1.0, 75]
    changed = arm_fit(
        train, valid.assign(woba_denominator=9999, standard_woba_target=.999),
        "weighted_ridge", [(1.0, 75)],
    )[1.0, 75]
    np.testing.assert_array_equal(fitted, changed)
    with pytest.raises(ValueError, match="positive"):
        exposure_weights(train.assign(woba_denominator=0), 75)


def test_paired_deltas_and_baselines(artifacts):
    output, _ = artifacts
    oof = pd.read_csv(output / "conditional_oof.csv")
    for fold, group in oof.groupby("outer_fold"):
        fitting = oof.loc[oof.outer_fold.ne(fold), "standard_woba_target"]
        assert group.training_mean.tolist() == pytest.approx([fitting.mean()] * len(group))
        assert group.training_median.tolist() == pytest.approx([fitting.median()] * len(group))
    historical = oof.loc[oof.historical_239]
    y = historical.standard_woba_target
    difference = (historical.expanded_ridge - y).abs().mean() - (historical.eligible_ridge - y).abs().mean()
    paired = pd.read_csv(output / "paired_differences.csv").query(
        "scope == 'historical' and model == 'expanded_ridge' and reference == 'eligible_ridge'"
    ).iloc[0]
    assert paired.rows == len(historical)
    assert paired.delta_mae == pytest.approx(difference)
