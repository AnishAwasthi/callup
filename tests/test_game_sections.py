"""Keep manual and automatic play as separate, reachable sections."""

from streamlit.testing.v1 import AppTest


def test_both_game_sections_are_reachable():
    app = AppTest.from_string(
        "from team_game_prototype import show_team_game\nshow_team_game()"
    ).run(timeout=30)
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Pitch-by-pitch", "Auto-sim"]
