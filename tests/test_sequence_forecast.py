import numpy as np
import pandas as pd
import pytest

from callup.sequence_forecast import fit_sequence_model, forecast
from callup.team_simulation import location_zone, prepare_team_simulation


def history_fixture():
    rows = []
    for side in ["R", "L"]:
        for j, (code, description, event) in enumerate(
            [
                ("FF", "called_strike", None),
                ("FF", "foul", None),
                ("SL", "hit_into_play", "single"),
                ("FF", "swinging_strike", "strikeout"),
                ("SL", "hit_into_play", "field_out"),
            ]
        ):
            rows.append(
                {
                    "game_pk": 100 + (side == "L"),
                    "at_bat_number": j + 1,
                    "pitch_number": 1,
                    "game_date": "2026-08-01",
                    "game_type": "R",
                    "pitcher": 1,
                    "batter": 2,
                    "stand": side,
                    "p_throws": "R",
                    "balls": 0,
                    "strikes": 0,
                    "pitch_type": code,
                    "description": description,
                    "events": event,
                    "plate_x": 0.1,
                    "plate_z": 2.5,
                    "sz_bot": 1.5,
                    "sz_top": 3.5,
                    "release_speed": 95.0,
                }
            )
    return pd.DataFrame(rows)


def test_frozen_forecast_ignores_future_rows_and_actual_next_pitch():
    history = history_fixture()
    future = history.assign(game_date="2026-09-02", game_pk=999, pitch_type="CH")
    model = fit_sequence_model(pd.concat([history, future]), "2026-09-01")
    assert model["training_pitches"] == len(history)
    target = {
        "game_date": "2026-09-23",
        "pitcher": 1,
        "stand": "R",
        "balls": 0,
        "strikes": 0,
        "pitch_type": "FF",
    }
    a = forecast(model, target)
    b = forecast(model, {**target, "pitch_type": "SL"})
    assert a == b
    assert sum(a["probabilities"].values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="cutoff"):
        forecast(model, {**target, "game_date": "2026-08-31"})


def test_team_model_uses_only_observed_arsenal_and_normalized_swing_rates():
    frame = history_fixture()
    bundle = prepare_team_simulation(
        frame,
        [{"id": 2, "name": "Test hitter", "side": "R", "position": "DH"}],
        [{"id": 1, "name": "Test pitcher", "hand": "R"}],
    )
    for context in bundle["contexts"].values():
        assert context["probabilities"]["Offspeed"] == 0
        assert sum(context["probabilities"].values()) == pytest.approx(1)
    for matchup in bundle["matchups"].values():
        p = np.array(matchup["probabilities"])
        assert (p >= 0).all()
        assert p.sum() == pytest.approx(1)
    assert bundle["direct_matchups"]["1|2"]["pitches"] == 10
    assert bundle["locations"]["1|R|Fastball"]


@pytest.mark.parametrize(
    ("x", "z", "expected"),
    [(0, 0.5, "heart"), (0.65, 0.5, "edge"), (0.8, 0.5, "outside"), (0, 1.2, "outside")],
)
def test_generated_location_regions(x, z, expected):
    assert location_zone(x, z) == expected


def test_swing_behavior_denominators_smoothing_and_cutoff():
    frame = history_fixture()
    lineup = [{"id": 2, "name": "Hitter", "side": "R"}]
    pitchers = [{"id": 1, "name": "Pitcher", "hand": "R"}]
    bundle = prepare_team_simulation(frame, lineup, pitchers)
    behavior = bundle["swing_behavior"]
    assert behavior["summaries"]["2|R"]["first_pitch"] == {"pitches": 10, "swings": 8}
    assert behavior["summaries"]["2|L"]["all"]["pitches"] == 0
    cell = behavior["profiles"]["2|R|0|0|Fastball|heart"]
    assert cell["pitches"] == 6
    assert cell["swings"] == 4
    assert cell["probability"] == pytest.approx(2 / 3)
    sparse = behavior["profiles"]["2|R|3|2|Fastball|heart"]
    assert sparse["pitches"] == 0
    assert sparse["broader_pitches"] == 6
    assert sparse["probability"] == pytest.approx(2 / 3)
    future = frame.assign(game_date="2026-09-02", game_pk=999, description="ball")
    with_future = prepare_team_simulation(pd.concat([frame, future]), lineup, pitchers)
    assert with_future["swing_behavior"] == behavior
    assert all(0 <= c["probability"] <= 1 for c in behavior["profiles"].values())


def test_swing_behavior_excludes_non_decisions_and_counts_chases():
    from callup.team_simulation import prepare_swing_behavior

    rows = pd.DataFrame(
        {
            "description": [
                "ball",
                "called_strike",
                "swinging_strike",
                "hit_by_pitch",
                "intent_ball",
                "foul_bunt",
                "foul_pitchout",
            ],
            "result": [None, None, "miss", None, None, None, "foul"],
            "p_throws": ["R"] * 7,
            "batter": [2] * 7,
            "family": ["Fastball"] * 7,
            "zone": ["outside"] * 7,
            "balls": [0] * 7,
            "strikes": [0] * 7,
        }
    )
    b = prepare_swing_behavior(rows, [{"id": 2}])
    assert b["summaries"]["2|R"]["outside"] == {"pitches": 3, "swings": 1}
    assert b["eligible_pitches"] == 3


def test_called_strike_model_and_count_outcomes_ignore_future_rows():
    frame = history_fixture()
    outside = frame.iloc[[0]].assign(game_pk=555, plate_x=0.8, description="called_strike")
    frame = pd.concat([frame, outside], ignore_index=True)
    lineup = [{"id": 2, "name": "Hitter", "side": "R"}]
    pitchers = [{"id": 1, "name": "Pitcher", "hand": "R"}]
    a = prepare_team_simulation(frame, lineup, pitchers)
    future = outside.assign(game_date="2026-10-01", game_pk=666, description="ball")
    b = prepare_team_simulation(pd.concat([frame, future]), lineup, pitchers)
    assert a["called_strikes"] == b["called_strikes"]
    assert a["count_matchups"] == b["count_matchups"]
    assert a["called_strikes"]["1|R|0|0|fringe"]["probability"] > 0
    assert a["called_strikes"]["1|R|0|0|fringe"]["pitches"] == 1
    for cell in a["count_matchups"].values():
        assert sum(cell["probabilities"]) == pytest.approx(1)
        assert all(0 <= p <= 1 for p in cell["probabilities"])
