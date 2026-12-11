import hashlib

import numpy as np
import pandas as pd
import pytest

from callup.strikeout import COUNTS
from callup.strikeout_original import (
    EXACT_COUNTS,
    add_exact_rates,
    compare_pitch_types,
    exact_forecast,
    exact_pitch_counts,
    pitch_type_summary,
)
from callup.strikeout_review import attach_frozen_outcomes
from scripts.analyze_issue21_final import raw_verified, verify_input


def sample_pitches():
    return pd.DataFrame([
        ("FF", 92, "swinging_strike_blocked", 0, .5, 1),
        ("FF", 99, "foul_tip", 0, -.25, .5),
        ("SI", 98, "swinging_strike", 0, None, 0),
        ("SL", 83, "foul", .84, 1, 0),
        ("KC", 80, "ball", -.84, 1, 0),
        ("CU", 78, "swinging_strike", .83, 1, 0),
        ("ST", 84, "foul", None, 1, 0),
        ("SV", 85, "unknown_result", 1, 1, 0),
        ("SC", 74, "automatic_strike", 1, 1, 0),
        ("CS", 67, "missed_bunt", 1, 1, 0),
        ("UN", None, "ball", 1, None, None),
        ("FF", 98, "swinging_strike", 0, 0, 0),
    ], columns=["pitch_type", "release_speed", "description", "plate_x", "pfx_x", "pfx_z"]).assign(
        game_date=["2025-09-01"] * 11 + ["2026-01-01"], game_pk=1, at_bat_number=1,
        pitch_number=range(1, 13), batter=123, plate_z=2, sz_bot=1.5, sz_top=3.5,
    )


def test_exact_pitch_rates_and_cutoff():
    pitches = sample_pitches()
    counts = exact_pitch_counts(pd.concat([pitches, pitches.iloc[[0]]]), 2025)
    pool = pd.DataFrame({"player_id": [123, 456], "season": [2025, 2025]})
    result = add_exact_rates(pool, counts)
    assert result.loc[0, ["four_seam_pitches", "four_seam_misses", "four_seam_swings"]].tolist() == [2, 1, 2]
    assert result.loc[0, ["breaking_pitches", "breaking_located_pitches",
                          "breaking_outside_pitches", "exact_breaking_chases"]].tolist() == [5, 4, 3, 2]
    assert result.loc[0, "four_seam_whiff"] == .5
    assert result.loc[0, "breaking_chase"] == pytest.approx(2 / 3)
    assert result.loc[1, EXACT_COUNTS].eq(0).all()
    assert pd.isna(result.loc[1, "four_seam_whiff"])


def test_pitch_type_comparison_counts_movement_and_missingness():
    pitches = sample_pitches()
    aaa = pitch_type_summary(pitches, 2025)
    mlb = pitch_type_summary(pitches.loc[pitches["pitch_type"].ne("SI")], 2025)
    comparison = compare_pitch_types(aaa, mlb, 2025).set_index("pitch_code")
    ff = comparison.loc["FF"]
    assert ff["classified_denominator_AAA"] == 8
    assert ff["classified_share_pct_AAA"] == 25
    assert ff["velocity_mph_AAA"] == 95.5
    assert ff["horizontal_in_AAA"] == 1.5
    assert ff["absolute_horizontal_in_AAA"] == 4.5
    assert ff["vertical_pfx_in_AAA"] == 9
    assert ff["pitches_MLB_minus_AAA"] == 0
    si = comparison.loc["SI"]
    assert si["horizontal_in_missing_AAA"] == 1 and si["horizontal_in_n_AAA"] == 0
    assert si["pitches_MLB"] == 0 and pd.isna(si["velocity_mph_MLB"])
    assert si["coverage"] == "unavailable in MLB"
    assert pd.isna(comparison.loc["UNCLASSIFIED", "classified_share_pct_AAA"])


def test_forecast_uses_every_positive_pa_label_and_retains_participation():
    train = pd.DataFrame(0, index=range(12), columns=[*COUNTS, *EXACT_COUNTS]).assign(
        season=2024, outcome_year=2025, player_id=range(12), prior_pa=0, prior_k=0,
        aaa_k_pct=np.linspace(.1, .4, 12), mlb_pa=[5] * 10 + [1, 0],
        mlb_k=[1] * 10 + [1, 0], target=[.2] * 10 + [1., np.nan],
    )
    test = train.iloc[:2].assign(season=2025, outcome_year=2026,
                                 mlb_pa=np.nan, mlb_k=np.nan, target=np.nan)
    pred, development = exact_forecast(train, test)
    assert development["labeled_training_rows"] == 11
    assert pred[["A", "B", "C", "D"]].notna().all().all()
    assert pred["A"].equals(pred["B"])
    outcomes = test[["season", "outcome_year", "player_id"]].assign(mlb_pa=[0, 1], mlb_k=[0, 1])
    result = attach_frozen_outcomes(pred, outcomes)
    assert pd.isna(result["target"].iloc[0]) and result["target"].iloc[1] == 1
    with pytest.raises(ValueError, match="blinded"):
        exact_forecast(train, test.assign(target=.15))


def test_frozen_input_paths_and_raw_aggregate_checksums(tmp_path):
    payload = b"count\n3\n"
    expected = {"hitter_inputs.csv": hashlib.sha256(payload).hexdigest()}
    with pytest.raises(FileNotFoundError, match="Missing frozen input"):
        verify_input(tmp_path, "hitter_inputs.csv", expected)
    path = tmp_path / "hitter_inputs.csv"
    path.write_bytes(payload)
    assert verify_input(tmp_path, path.name, expected) == path
    assert raw_verified(pd.DataFrame({"count": [3]}), path.name, expected) == payload
    with pytest.raises(ValueError, match="did not reproduce"):
        raw_verified(pd.DataFrame({"count": [4]}), path.name, expected)
    path.write_bytes(b"count\n4\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_input(tmp_path, path.name, expected)
