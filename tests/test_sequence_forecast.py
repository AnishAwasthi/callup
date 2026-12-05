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
