import json
from pathlib import Path

import pandas as pd
import pytest

from callup.replay import FAMILIES, complete_at_bat, historical_mix, outcome

BUNDLE = Path(__file__).resolve().parents[1] / "data" / "processed" / "pitch-replays.json"


def test_history_uses_only_earlier_dates_same_pitcher_side_and_pre_pitch_count():
    base = dict(
        game_date="2026-06-01",
        game_pk=1,
        at_bat_number=1,
        pitch_number=1,
        pitcher=10,
        stand="R",
        balls=2,
        strikes=0,
        pitch_type="FF",
        description="ball",
    )
    rows = [
        base,
        dict(base),
        dict(base, game_pk=2, pitch_type="SL"),
        dict(base, game_pk=3, pitch_type="UN"),
        dict(base, game_pk=4, game_date="2026-06-02"),
        dict(base, game_pk=5, game_date="2026-06-03"),
        dict(base, game_pk=6, stand="L"),
        dict(base, game_pk=7, pitcher=11),
        dict(base, game_pk=8, balls=1),
        dict(base, game_pk=9, strikes=1),
        dict(base, game_pk=10, description="automatic_ball"),
    ]
    target = dict(base, game_date="2026-06-02", game_pk=4)
    mix = historical_mix(pd.DataFrame(rows), target, minimum=3)
    assert mix["n"] == 3
    assert mix["percent"] == {
        "Fastball": 33.3,
        "Breaking ball": 33.3,
        "Offspeed": 0.0,
        "Other": 33.3,
    }
    assert mix["end"] == "2026-06-01"
    assert historical_mix(pd.DataFrame(rows), target, minimum=4)["percent"] is None


@pytest.mark.parametrize(
    ("description", "label"),
    [
        ("called_strike", "Took the pitch"),
        ("blocked_ball", "Took the pitch"),
        ("hit_into_play", "Made contact"),
        ("foul_tip", "Made contact"),
        ("swinging_strike_blocked", "Missed"),
        ("missed_bunt", "Missed"),
        ("automatic_ball", "Automatic count change (no pitch)"),
    ],
)
def test_outcomes(description, label):
    assert outcome(description) == label


def test_at_bats_are_complete_and_history_has_no_future_pitches(synthetic_replays):
    bundle = synthetic_replays
    assert len(bundle["replays"]) == 3
    assert len({r["id"] for r in bundle["replays"]}) == 3
    for replay in bundle["replays"]:
        frame = pd.DataFrame(replay["pitches"])
        assert complete_at_bat(frame)
        assert 0 < replay["pause"] < len(frame)
        assert all(p in FAMILIES for p in frame.pitch_type)
        for pitch in replay["pitches"]:
            history = pitch["history"]
            assert history["end"] < replay["date"] if history["n"] else history["end"] is None
            if history["percent"]:
                assert abs(sum(history["percent"].values()) - 100) <= 0.2
        partial = frame.iloc[1:]
        assert not complete_at_bat(partial)


@pytest.mark.skipif(not BUNDLE.exists(), reason="Prepare real exports with --download")
def test_prepared_real_demo_matches_the_three_selected_at_bats():
    bundle = json.loads(BUNDLE.read_text())
    selection = json.loads((BUNDLE.parents[2] / "docs" / "pitch-replay-selection.json").read_text())
    assert len(bundle["replays"]) == 3
    for replay, chosen in zip(bundle["replays"], selection, strict=True):
        assert complete_at_bat(pd.DataFrame(replay["pitches"]))
        target = replay["pitches"][replay["pause"]]
        assert target["game_pk"] == chosen["game_pk"]
        assert target["at_bat_number"] == chosen["at_bat_number"]
        assert target["pitch_number"] == chosen["pitch_number"]
        assert [target["balls"], target["strikes"]] == chosen["count"]
        assert target["history"]["n"] >= 20
        for pitch in replay["pitches"]:
            assert pitch["history"]["end"] < replay["date"]
            assert sum(pitch["history"]["counts"].values()) == pitch["history"]["n"]


def test_sequence_experiment_falls_back_when_no_previous_pitch_exists():
    import numpy as np

    from scripts.evaluate_pitch_replay_context import predictions

    training = pd.DataFrame(
        [
            {
                "pitcher": 1,
                "stand": "R",
                "balls": 0,
                "strikes": 0,
                "family": family,
                "previous": "First pitch",
            }
            for family in ["Fastball", "Fastball", "Fastball", "Breaking ball", "Offspeed"]
        ]
    )
    query = pd.DataFrame(
        [
            {"pitcher": 1, "stand": "R", "balls": 0, "strikes": 0, "previous": previous}
            for previous in ["First pitch", "Unknown previous"]
        ]
    )
    result, _ = predictions(training, query)
    np.testing.assert_array_equal(result["previous_family"], result["count_side"])
