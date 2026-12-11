from datetime import date

import numpy as np
import pandas as pd
import pytest

from callup.aaa_predictors_v1 import (
    age_features,
    age_on,
    contact_quality,
    discipline,
    load_pitches,
    merge_blocks,
    offense,
    park_context,
    park_estimate,
    parse_birthdates,
    venue_audit,
)


def test_birthdate_identity_conflicts_and_leap_day():
    params = {"personIds": "1,2,3"}
    payload = {"people": [{"id": 1, "birthDate": "2000-02-29"},
                          {"id": 2, "birthDate": "1999-07-01"},
                          {"id": 2, "birthDate": "1999-07-02"}]}
    audit = pd.DataFrame({"endpoint": ["people"]})
    result, _ = parse_birthdates([1, 2, 3, 4], [("people", params, payload, "capture", "url")], audit)
    assert result.birthdate_status.tolist() == [
        "resolved", "conflicting_birthdates", "missing_from_response", "source_unavailable",
    ]
    dob = result.birth_date.iloc[0]
    assert age_on(dob, date(2024, 2, 29)) == 24
    assert age_on(dob, date(2023, 3, 1)) == 23
    assert age_on(dob, date(2023, 2, 28)) < 23
    assert age_on(dob, date(2024, 1, 1)) == pytest.approx(23 + 306 / 365)
    with pytest.raises(ValueError, match="Unexpected MLBAM"):
        parse_birthdates([1], [("people", {"personIds": "1"}, {"people": [{"id": 2}]}, "",
                                "")], audit)


def test_age_reference_uses_same_year_and_cross_league_exposure():
    cohort = pd.DataFrame({"player_id": [1, 2, 3], "season": 2023,
                           "prediction_date": pd.Timestamp("2024-01-01")})
    birth = pd.DataFrame({"player_id": [1, 2, 3],
                          "birth_date": [date(2000, 7, 1), date(1996, 7, 1), date(1990, 7, 1)]})
    exposure = pd.DataFrame({"player_id": [1, 1, 2, 3], "season": 2023,
                             "batting_league": ["IL", "PCL", "IL", "PCL"], "pa": [1, 3, 1, 3]})
    result, league = age_features(cohort, birth, exposure)
    assert league.league_mean_age.tolist() == [25.0, 28.0]
    assert result.age_relative_to_league.iloc[0] == pytest.approx(23 - (25 + 3 * 28) / 4)


def test_pitch_description_and_location_boundaries():
    data = pd.DataFrame({
        "batter": 1, "season": 2023, "game_pk": 8, "at_bat_number": range(8),
        "pitch_number": [1, 1, 1, 2, 1, 1, 2, 1], "plate_x": [0, .82, .84, 1, 0, 20, 0, 0],
        "plate_z": 2.0, "sz_top": [3, 3, 3, 3, 3, 3, np.nan, 1], "sz_bot": 1.0,
        "description": ["called_strike", "foul_tip", "swinging_strike", "foul_bunt",
                        "automatic_strike", "missed_bunt", "hit_into_play", "ball"],
    })
    frame, audit, _ = discipline(data)
    r = frame.iloc[0]
    assert r.n_decision_pitches == 7 and r.n_zone_valid == 4
    assert r.n_location_incomplete == 1 and r.n_location_out_of_bounds == 2
    assert r.chase_rate == 1
    assert r.zone_swing_rate == .5 and r.zone_contact_rate == 1
    assert r.overall_contact_rate == pytest.approx(3 / 5)
    assert r.swinging_strike_rate == pytest.approx(2 / 7)
    assert r.first_pitch_swing_rate == pytest.approx(3 / 5)
    assert audit.set_index("description").classification["called_strike"] == "take"
    assert np.isnan(discipline(data.iloc[[4]])[0].chase_rate.item())
    with pytest.raises(ValueError, match="Unmapped"):
        discipline(data.assign(description="unknown"))


def fixture_game():
    teams = pd.DataFrame({"season": 2023, "pitch_codes": ["H", "V"], "team_id": [1, 2],
                          "league": ["IL", "IL"], "default_venue_id": [100, 200]})
    pitches = pd.DataFrame({
        "season": 2023, "game_date": "2023-06-01", "game_pk": 3, "at_bat_number": [1, 2],
        "pitch_number": 1, "batter": [10, 11], "home_team": "H", "away_team": "V",
        "inning_topbot": ["Top", "Bot"], "in_cohort": True, "description": "hit_into_play",
        "events": "single", "plate_x": 0.0, "plate_z": 2.0, "sz_top": 3.0, "sz_bot": 1.0,
        "launch_speed": 95.0, "launch_angle": 15.0,
    })
    cohort = pd.DataFrame({"player_id": [10, 11], "season": 2023,
                           "prediction_date": pd.Timestamp("2024-01-01")})
    return teams, pitches, cohort


def test_source_cutoff_batting_side_and_actual_venue(tmp_path):
    teams, pitches, cohort = fixture_game()
    path = tmp_path / "pitches.csv"
    pitches.to_csv(path, index=False)
    frame = load_pitches(path, 2023, teams, cohort)
    assert frame.batting_team.tolist() == ["V", "H"]
    game = {"gamePk": 3, "gameType": "R", "officialDate": "2023-06-01",
            "venue": {"id": 300, "name": "Alternate"},
            "teams": {"home": {"team": {"id": 1}}, "away": {"team": {"id": 2}}}}
    schedule = ("schedule", {"season": 2023}, {"dates": [{"games": [game]}]}, "capture", "url")
    mapped = venue_audit(frame, teams, [schedule]).iloc[0]
    assert mapped.game_venue_id == 300 and mapped.verified_nondefault
    assert pd.isna(venue_audit(frame, teams, []).game_venue_id.item())
    with pytest.raises(ValueError, match="cutoff"):
        load_pitches(path, 2023, teams, cohort.assign(prediction_date=pd.Timestamp("2023-06-01")))
    pitches.assign(game_date="2024-01-01").to_csv(path, index=False)
    with pytest.raises(ValueError, match="year"):
        load_pitches(path, 2023, teams, cohort)


def test_park_shrinkage_and_own_batting_exclusion():
    cells = ["venue_home", "venue_away", "ref_home", "ref_away"]
    frame = pd.DataFrame({**{f"{c}_d": [99, 100, 1000] for c in cells},
                          **{f"{c}_credit": np.array([99, 100, 1000]) * (.4 if "venue" in c else .3)
                             for c in cells}})
    out = park_estimate(frame)
    assert pd.isna(out.park_factor.iloc[0])
    assert 1 < out.park_factor.iloc[1] < out.park_factor.iloc[2] < 4 / 3
    events = pd.DataFrame([
        {"season": 2023, "game_pk": game, "events": event, "batter": batter,
         "in_cohort": batter == 10, "batting_home": home, "park_league": "IL",
         "batting_league": "International League", "batting_team": "H" if home else "V"}
        for game in [1, 2] for home in [True, False] for batter in [10, 20]
        for event in ["field_out"] * 100 + ["single"] * (20 if game == 1 else 10)
    ])
    games = pd.DataFrame({"season": 2023, "game_pk": [1, 2], "game_venue_id": [101, 102]})
    base = park_context(events, games)[-1].park_factor
    events.loc[events.in_cohort, "events"] = "home_run"
    pd.testing.assert_series_equal(base, park_context(events, games)[-1].park_factor, atol=1e-12)


def test_contact_thresholds_offense_and_join_integrity():
    balls = pd.DataFrame({"batter": 10, "season": 2023, "launch_angle": [7, 8, 32, 33, np.nan]})
    metrics = contact_quality(balls).iloc[0]
    assert metrics.n_sweet_spot == 2 and metrics.sweet_spot_rate == .5
    assert metrics.launch_angle_iqr == pytest.approx(24.5)
    events = pd.DataFrame({"batter": 10, "season": 2023,
                           "events": ["double", "strikeout", "walk", "intent_walk", "hit_by_pitch",
                                      "sac_bunt", "sac_fly"]})
    cohort = pd.DataFrame({"player_id": [10], "season": [2023], "aaa_pa": [8],
                           "aaa_ab": [2], "prediction_date": ["2024-01-01"]})
    profile = offense(events, cohort).iloc[0]
    assert profile.aaa_event_pa == 7 and profile.aaa_event_woba_d == 5
    assert profile.aaa_iso == .5 and profile.aaa_k_bb_ratio == .5
    assert profile.aaa_xbh_rate == profile.aaa_ubb_rate == profile.aaa_hbp_rate == profile.aaa_sf_rate == .2
    block = cohort[["player_id", "season"]].assign(chase_rate=.3)
    assert len(merge_blocks(cohort, [block])) == 1
    with pytest.raises(ValueError, match="exactly"):
        merge_blocks(cohort, [block.assign(player_id=11)])
    with pytest.raises(ValueError, match="outcome"):
        merge_blocks(cohort, [block.assign(mlb_woba=.31)])
    with pytest.raises(pd.errors.MergeError):
        merge_blocks(cohort, [pd.concat([block, block])])
