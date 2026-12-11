"""Exercise the dashboard’s Play navigation and the simulator mode controls."""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_manager_button_opens_simulator_and_can_return():
    app = AppTest.from_string(
        "from team_game_prototype import show_team_game\nshow_team_game()"
    ).run(timeout=30)
    assert not app.exception
    app.button(key="open_manager_mode").click().run()
    assert not app.exception
    assert app.session_state["game_mode"] == "auto"
    assert app.button(key="return_pitch_mode").label == "Back to pitch-by-pitch"
    app.button(key="return_pitch_mode").click().run()
    assert not app.exception
    assert app.session_state["game_mode"] == "pitch"
    assert app.button(key="open_manager_mode").label == "Manager Mode / Sim"



def test_play_keeps_existing_navigation_and_opens_replay_without_simulator_data(
    monkeypatch, tmp_path, synthetic_replays
):
    replay_path = tmp_path / "replays.json"
    replay_path.write_text(json.dumps(synthetic_replays), encoding="utf-8")
    monkeypatch.setattr("guess_next_pitch.BUNDLE", replay_path)
    monkeypatch.setattr("team_game_prototype.ROOT", tmp_path)

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=30).run()
    assert not app.exception
    assert app.selectbox(key="selected_player").value
    assert not app.info or all("Prepare the matchup data" not in item.value for item in app.info)
    app.button(key="nav_Play").click().run()
    assert not app.exception
    assert app.radio(key="play_mode").value == "Historical replay"
    assert app.selectbox(key="replay_selection").value == "synthetic-0"
    assert not any("Prepare the matchup data" in item.value for item in app.info)
    assert app.button(key="nav_What Changed?")

    app.radio(key="play_mode").set_value("Dodgers–Padres simulator").run()
    assert not app.exception
    assert any("Prepare the matchup data" in item.value for item in app.info)
    assert app.button(key="open_manager_mode")
    app.button(key="nav_Players").click().run()
    assert not app.exception
    assert app.selectbox(key="selected_player").value
