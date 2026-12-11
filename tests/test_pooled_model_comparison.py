import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from callup.contract import FEATURE_INPUTS, load
from callup.modeling import RIDGE_ALPHAS, select_features
from callup.pooled_model_comparison import (
    KEYS,
    evaluate,
    fit_checked_ridge,
    fold_manifests,
    pooled_cohort,
    validate_manifests,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def source():
    return load(ROOT / "data/shared/processed/hitter_seasons.csv")


@pytest.fixture(scope="module")
def cohort(source):
    return pooled_cohort(source)


@pytest.fixture(scope="module")
def manifests(cohort):
    return fold_manifests(cohort)


def test_full_eligible_cohort_preserves_source_and_audit_keys(source, cohort):
    original = source.copy(deep=True)
    fixture = json.loads((ROOT / "validation/references/fangraphs_woba_cohort_v1.json").read_text())
    keys = [*KEYS, "outcome_year"]
    expected = {tuple(row[key] for key in keys) for row in fixture["references"]}
    assert set(cohort[keys].itertuples(index=False, name=None)) == expected
    assert len(cohort) == 239
    assert cohort.player_id.nunique() == 207
    assert cohort.groupby("player_id").size().eq(2).sum() == 32
    assert cohort.groupby("split").size().to_dict() == {"train": 62, "test": 125, "excluded_overlap": 52}
    assert cohort.outcome_eligible.all() and cohort.label_available.all()
    assert np.isfinite(cohort.mlb_woba).all()
    pd.testing.assert_frame_equal(cohort, original.loc[original.label_available].sort_values(KEYS).reset_index(drop=True))
    pd.testing.assert_frame_equal(pooled_cohort(source.sample(frac=1, random_state=9)), cohort)
    pd.testing.assert_frame_equal(source, original)


def test_manifest_reproducibility_and_nested_player_disjointness(cohort, manifests, tmp_path):
    outer, inner = manifests
    for name, actual, regenerated in zip(("outer", "inner"), manifests, fold_manifests(cohort), strict=True):
        pd.testing.assert_frame_equal(actual, regenerated)
        path = tmp_path / f"{name}.csv"
        actual.to_csv(path, index=False)
        pd.testing.assert_frame_equal(pd.read_csv(path), actual)
    validate_manifests(cohort, outer, inner)
    for fold, held_out in outer.groupby("outer_fold"):
        training = outer.loc[outer.outer_fold.ne(fold)]
        assert set(held_out.player_id).isdisjoint(training.player_id)
        assignments = inner.loc[inner.outer_fold.eq(fold)]
        pd.testing.assert_frame_equal(assignments[KEYS].reset_index(drop=True), training[KEYS].reset_index(drop=True))
        for inner_fold, validation in assignments.groupby("inner_fold"):
            assert set(validation.player_id).isdisjoint(assignments.loc[assignments.inner_fold.ne(inner_fold), "player_id"])


def test_invalid_manifests_fail_closed(cohort, manifests):
    outer, inner = manifests
    broken = outer.copy()
    repeated = broken.index[broken.player_id.duplicated()][0]
    broken.loc[repeated, "outer_fold"] = broken.loc[repeated, "outer_fold"] % 5 + 1
    with pytest.raises(ValueError, match="Player crosses outer_fold"):
        validate_manifests(cohort, broken, inner)
    broken_inner = inner.copy()
    repeated = broken_inner.index[broken_inner.duplicated(["outer_fold", "player_id"])][0]
    broken_inner.loc[repeated, "inner_fold"] = broken_inner.loc[repeated, "inner_fold"] % 4 + 1
    with pytest.raises(ValueError, match="Player crosses inner_fold"):
        validate_manifests(cohort, outer, broken_inner)
    with pytest.raises(ValueError, match="observations differ"):
        validate_manifests(cohort, outer, inner.iloc[1:])


def test_fitting_only_preprocessing_with_missing_and_constant_features(cohort):
    fitting = cohort.iloc[:4].copy().astype({name: float for name in FEATURE_INPUTS})
    fitting["aaa_hits"] = [0.0, 2.0, 8.0, np.nan]
    fitting["aaa_hr"] = np.nan
    fitting["aaa_bb"] = 5.0
    model, check = fit_checked_ridge(fitting, 100)
    assert model.named_steps["imputer"].statistics_[FEATURE_INPUTS.index("aaa_hits")] == 2
    assert {"aaa_hr", "aaa_bb"}.issubset(check["constant_features"])
    fitted_mean = (0 + 2 + 8 + 2) / 4
    fitted_sd = np.std([0, 2, 8, 2])
    held_out = fitting.iloc[:2].copy()
    held_out["aaa_hits"] = [10000, np.nan]
    transformed = model[:-1].transform(select_features(held_out))
    np.testing.assert_allclose(transformed[:, FEATURE_INPUTS.index("aaa_hits")],
                               (np.array([10000, 2]) - fitted_mean) / fitted_sd)


def test_exact_paired_validation_and_no_outer_leakage(cohort, manifests):
    outer, inner = manifests
    results, predictions = evaluate(cohort, outer, inner)
    pd.testing.assert_frame_equal(predictions[outer.columns], outer)
    np.testing.assert_array_equal(predictions.y_true, cohort.mlb_woba)
    assert predictions[["training_average", "ridge"]].notna().all().all()
    assert all(fold["selected_alpha"] in RIDGE_ALPHAS for fold in results["folds"])
    changed = cohort.copy()
    held_out = outer.outer_fold.eq(1)
    changed.loc[held_out, "mlb_woba"] += 10
    changed.loc[held_out, "aaa_pa"] *= 100
    other_results, other_predictions = evaluate(changed, outer, inner)
    first, other = results["folds"][0], other_results["folds"][0]
    for key in ("inner_scores", "inner_scaling_checks", "selected_alpha", "fitting_medians",
                "outer_scaling_check", "standardized_coefficients", "intercept"):
        assert first[key] == other[key]
    pd.testing.assert_series_equal(predictions.loc[held_out, "training_average"],
                                   other_predictions.loc[held_out, "training_average"])
