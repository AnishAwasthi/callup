import numpy as np
import pandas as pd
import pytest

from callup.full_cohort_context_v3 import (
    FEATURES,
    archive_counts,
    build_context,
    evaluate,
    event_features,
    fit_grid,
)
from callup.pooled_model_comparison import PROVENANCE


def cohort():
    return pd.DataFrame([
        {"player_id": player, "season": year, "prediction_date": f"{year + 1}-01-01",
         "aaa_first_date": f"{year}-04-01", "aaa_last_date": f"{year}-09-01",
         "aaa_pa": 150, "aaa_bb": 10, "aaa_k": 30, "aaa_hr": 5, "aaa_hits": 36, "aaa_ab": 130}
        for player, year in [(1, 2023), (2, 2023), (1, 2024), (3, 2024)]
    ])


def archive(year, events):
    return pd.DataFrame([
        {"batter": player, "season": year, "game_date": f"{year}-06-03",
         "game_pk": year, "at_bat_number": i, "pitch_number": 1,
         "home_team": "AAA", "away_team": team, "events": event}
        for i, (player, event, team) in enumerate(events)
    ])


def sources():
    aaa = {
        2023: archive_counts(archive(2023, [
            (1, "walk", "AAA"), (1, "double", "AAA"), (2, "single", "AAA"),
            (3, "home_run", "A"),
        ]), 2023, [1, 2, 3], {"AAA"}),
        2024: archive_counts(archive(2024, [
            (1, "strikeout", "AAA"), (3, "triple", "AAA"),
        ]), 2024, [1, 2, 3], {"AAA"}),
    }
    mlb = {
        2023: archive_counts(archive(2023, [(1, "single", "AAA")]), 2023, [1, 2, 3]),
        2024: archive_counts(archive(2024, [(1, "home_run", "AAA"), (2, "single", "AAA")]),
                             2024, [1, 2, 3]),
    }
    return aaa, mlb


def test_cutoff_routing_and_missingness():
    aaa, mlb = sources()
    result = build_context(cohort(), aaa, mlb).set_index(["player_id", "season"])
    assert len(result) == 4
    first, later = result.loc[(1, 2023)], result.loc[(1, 2024)]
    assert first.prior_aaa_status == "archive_unavailable"
    assert pd.isna(first.prior_aaa_pa)
    assert result.loc[(3, 2024), "prior_aaa_status"] == "no_observed_in_archive"
    assert later.prior_aaa_pa == 2
    assert later.aaa_change_bb_rate == -.5
    assert later.prior_aaa_archive_max_date < pd.Timestamp(later.prediction_date)
    assert first.prior_mlb_d == 1
    assert first.prior_mlb_woba_fixed == .9
    assert later.prior_mlb_d == 2
    assert later.prior_mlb_woba_fixed == pytest.approx(1.45)
    assert result.loc[(2, 2023), "prior_mlb_status"] == "no_observed_in_archive"
    assert pd.isna(result.loc[(2, 2023), "prior_mlb_d"])
    newer = {**mlb, 2025: mlb[2024]}
    pd.testing.assert_frame_equal(build_context(cohort(), aaa, mlb), build_context(cohort(), aaa, newer))
    assert build_context(cohort(), aaa, {}).prior_mlb_status.eq("archive_unavailable").all()
    with pytest.raises(ValueError, match="cutoff"):
        build_context(cohort(), aaa, {**mlb, 2023: (mlb[2023][0], pd.Timestamp("2024-01-01"))})


def test_archive_event_formula_and_wrong_date():
    pitches = archive(2023, [
        (1, "double", "AAA"), (1, "triple", "AAA"), (1, "home_run", "AAA"),
        (1, "intent_walk", "AAA"), (1, "strikeout_double_play", "AAA"),
        (1, "sac_fly", "AAA"), (1, "truncated_pa", "AAA"),
    ])
    counts, _ = archive_counts(pitches, 2023, [1])
    row = event_features(counts).loc[1]
    assert row.pa == 6 and row.d == 5
    assert row.bb_rate == row.k_rate == row.hr_rate == pytest.approx(1 / 6)
    assert row.ba == .75 and row.iso == 1.5
    assert row.woba_fixed == pytest.approx((1.25 + 1.6 + 2) / 5)
    with pytest.raises(ValueError, match="outside"):
        archive_counts(pitches.assign(game_date="2024-01-01"), 2023, [1])


def test_fit_only_preprocessing_and_exposure():
    cols = FEATURES["B"]
    training = pd.DataFrame({column: [1.0, np.nan, 4.0] for column in cols})
    training["standard_woba_target"] = [.08, .20, .35]
    training["woba_denominator"] = [4, 20, 300]
    held = training.iloc[[1]].copy()
    perturbed = pd.concat([held, training.iloc[[2]].assign(**dict.fromkeys(cols, 9999.0))])
    perturbed = perturbed.assign(woba_denominator=999, standard_woba_target=.999)
    options = [(1, 75)]
    a = dict(fit_grid(training, held, cols, options))[1, 75]
    b = dict(fit_grid(training, perturbed, cols, options))[1, 75]
    np.testing.assert_allclose(a, b[:1], rtol=0, atol=1e-12)
    assert all("outcome" not in c and not c.startswith("official_mlb") for c in FEATURES["F"])


def test_evaluation_rejects_split_player():
    rows = pd.DataFrame({
        "player_id": [1, 1, 2, 3, 4], "season": [2023, 2024, 2023, 2023, 2023],
        "outcome_year": [2024, 2025, 2024, 2024, 2024], "split": "test",
    })
    outer = rows[PROVENANCE].assign(outer_fold=[1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="Player crosses"):
        evaluate(rows, outer, pd.DataFrame(), pd.DataFrame())
