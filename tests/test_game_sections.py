"""Exercise the front-screen manager button and its return navigation."""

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
