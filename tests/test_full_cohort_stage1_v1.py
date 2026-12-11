from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from callup.contract import load
from callup.full_cohort_v1 import (
    KEYS,
    TARGETS,
    aaa_features,
    build_outcome_ledger,
    evaluate_participation,
    make_folds,
)
from scripts.run_full_cohort_stage1_v1 import historical_assignments, run

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "data/shared/processed/hitter_seasons.csv"
HISTORICAL = ROOT / "data/processed/pooled_model_comparison_v1/outer_folds.csv"


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    output = tmp_path_factory.mktemp("full_cohort_stage1_v1")
    original = [path for path in (SHARED, HISTORICAL) if path.exists()]
    before = [path.read_bytes() for path in original]
    run(output=output)
    assert before == [path.read_bytes() for path in original]
    return {path.stem: pd.read_csv(path) for path in output.glob("*.csv")}


def test_full_ledger_accounting_and_review(outputs):
    ledger = outputs["diagnostic_outcome_ledger"]
    cohort = load(SHARED).sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(ledger[KEYS], cohort[KEYS])
    assert ledger.player_id.nunique() == 664
    assert ledger.any_mlb_pa.sum() == ledger.diagnostic_outcome_available.sum() == 443
    assert ledger.at_least_75_mlb_pa.sum() == ledger.historical_239.sum() == 239
    assert ledger.diagnostic_standard_woba.isna().sum() == 483
    assert ledger.diagnostic_standard_woba.eq(0).sum() == 16
    pd.testing.assert_series_equal(
        ledger.diagnostic_standard_woba.notna(), ledger.official_mlb_pa.gt(0), check_names=False
    )
    assert ledger.loc[ledger.official_mlb_pa.between(1, 74), "diagnostic_outcome_available"].sum() == 204
    assert ledger.review_status.eq("independent_component_match").sum() == 238
    assert not ledger.approved_as_performance_target.any()
    assert set(ledger.loc[ledger.unresolved_event_attribution, "player_id"]) == {669722, 700242}
    cases = outputs["unresolved_attribution"].set_index("player_id")
    assert cases.loc[669722, ["official_mlb_pa", "pa", "woba_denominator", "game_pk"]].tolist() == [
        47, 48, 46, 777636,
    ]
    assert cases.loc[700242, ["official_mlb_pa", "pa", "woba_denominator", "game_pk"]].tolist() == [
        326, 327, 327, 776366,
    ]


def test_event_categories_and_reject_invalid_pitch_data():
    events = ["single", "strikeout", "walk", "intent_walk", "hit_by_pitch", "sac_fly",
              "sac_bunt", "catcher_interf", "truncated_pa"]
    pitches = pd.DataFrame({
        "batter": 1, "events": events, "game_pk": 42, "at_bat_number": range(len(events)),
        "pitch_number": 1, "game_date": "2024-05-05",
    })
    cohort = pd.DataFrame({
        "player_id": [1, 2], "season": 2023, "outcome_year": 2024, "name": ["A", "B"],
        "mlb_pa": [8, 0], "label_available": False, "mlb_observed_pa": [9, 0],
    })
    weights = {"2024": dict(zip(
        ("walk", "hit_by_pitch", "single", "double", "triple", "home_run"),
        (.689, .720, .882, 1.254, 1.590, 2.050), strict=True,
    ))}
    ledger = build_outcome_ledger(cohort, {2024: pitches}, weights, {})
    row = ledger.iloc[0]
    assert (row.ab, row.ubb, row.ibb, row.sf, row.sh, row.truncated_pa, row.pa) == (2, 1, 1, 1, 1, 1, 8)
    assert row.woba_denominator == 5
    assert row.diagnostic_standard_woba == pytest.approx((.689 + .720 + .882) / 5)
    assert pd.isna(ledger.iloc[1].diagnostic_standard_woba)
    with pytest.raises(ValueError, match="duplicate"):
        build_outcome_ledger(cohort, {2024: pd.concat([pitches, pitches.iloc[:1]])}, weights, {})
    with pytest.raises(ValueError, match="Unmapped"):
        build_outcome_ledger(cohort, {2024: pitches.replace({"walk": "unmapped"})}, weights, {})
    with pytest.raises(ValueError, match="outside outcome year"):
        build_outcome_ledger(cohort, {2024: pitches.assign(game_date="2023-05-05")}, weights, {})


def test_fold_accounting_and_historical_lock(outputs, tmp_path):
    outer, inner = (outputs[name] for name in ("outer_folds", "inner_folds"))
    cohort = load(SHARED).sample(frac=1, random_state=37)
    historical = historical_assignments(cohort, HISTORICAL)
    pd.testing.assert_frame_equal(historical, historical_assignments(cohort, tmp_path / "absent.csv"))
    pd.testing.assert_frame_equal(
        outer.loc[outer.historical_239, list(historical.columns)].reset_index(drop=True),
        historical.sort_values(KEYS).reset_index(drop=True),
    )
    assert len(outer) == 926 and not outer.duplicated(KEYS).any()
    assert outer.groupby("player_id").outer_fold.nunique().eq(1).all()
    new_outer, new_inner = make_folds(cohort, historical)
    pd.testing.assert_frame_equal(new_outer.reset_index(drop=True), outer)
    pd.testing.assert_frame_equal(new_inner, inner)
    for fold, group in inner.groupby("outer_fold"):
        assert not set(group.player_id) & set(outer.loc[outer.outer_fold.eq(fold), "player_id"])
        assert len(group) + outer.outer_fold.eq(fold).sum() == len(outer)
        assert set(group.inner_fold) == {1, 2, 3, 4}
        assert group.groupby("player_id").inner_fold.nunique().eq(1).all()


def test_feature_allowlist_and_cutoff():
    cohort = load(SHARED)
    features = aaa_features(cohort)
    assert list(features) == ["aaa_pa", "aaa_bb_rate", "aaa_k_rate", "aaa_hr_rate", "aaa_ba"]
    pd.testing.assert_frame_equal(features, aaa_features(cohort.assign(mlb_pa=0, mlb_woba=999)))
    with pytest.raises(ValueError, match="cutoff"):
        aaa_features(cohort.assign(aaa_last_date=cohort.prediction_date))


def test_nested_predictions_baselines_and_held_out_target_isolation(outputs):
    oof, outer, inner, ledger = (outputs[name] for name in (
        "participation_oof", "outer_folds", "inner_folds", "diagnostic_outcome_ledger"
    ))
    assert len(oof) == 926 and not oof.duplicated(KEYS).any()
    np.testing.assert_allclose(
        oof.p_at_least_75_mlb_pa, oof.p_any_mlb_pa * oof.p_75_given_any_mlb_pa,
    )
    for target in TARGETS:
        for fold, group in oof.groupby("outer_fold"):
            assert group[f"baseline_{target}"].nunique() == 1
            assert group[f"baseline_{target}"].iloc[0] == pytest.approx(
                oof.loc[oof.outer_fold.ne(fold), target].mean()
            )
        pooled = outputs["participation_metrics"].query("scope == 'pooled' and target == @target")
        assert pooled.n.eq(926).all()
        assert pooled.brier.notna().all() and pooled.average_precision.notna().all()
        cal = outputs["participation_calibration"].query("target == @target")
        assert cal.groupby("model").n.sum().eq(926).all()

    # Changing fold 1 outcomes may influence other fits, but never predictions for fold 1.
    held_players = outer.loc[outer.outer_fold.eq(1), "player_id"]
    held_rows = ledger.player_id.isin(held_players)
    ledger.loc[held_rows, list(TARGETS)] = False
    features = aaa_features(load(SHARED))
    changed, tuning = evaluate_participation(features, ledger, outer, inner)
    cols = [f"p_{target}" for target in TARGETS]
    np.testing.assert_allclose(changed.query("outer_fold == 1")[cols], oof.query("outer_fold == 1")[cols])
    pd.testing.assert_frame_equal(
        tuning.query("outer_fold == 1").reset_index(drop=True),
        outputs["inner_logistic_scores"].query("outer_fold == 1").reset_index(drop=True),
    )
