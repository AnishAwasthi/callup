"""Playable team simulator prototype on the existing Guess the Pitch route.

Optional stadium/arcade/broadcast layout comparisons use ?prototype=1&variant=...
All gameplay state stays inside the iframe and is reset on page reload.
"""

import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent


def show_team_game():
    path = ROOT / "data" / "processed" / "team-simulator.json"
    if not path.exists():
        st.title("Face the Padres")
        st.info("Prepare the focused Dodgers–Padres simulator once, then refresh.")
        st.code(
            "python scripts/prepare_team_simulator.py\npython scripts/build_team_simulator.py",
            language="bash",
        )
        return
    data = json.loads(path.read_text())
    config = {
        "prototype": st.query_params.get("prototype") == "1",
        "variant": st.query_params.get("variant", "stadium"),
    }
    if config["variant"] not in {"stadium", "arcade", "broadcast"}:
        config["variant"] = "stadium"
    seed = st.query_params.get("seed")
    if seed is not None:
        try:
            config["seed"] = int(seed) & 0xFFFFFFFF
        except ValueError:
            pass
    template = (ROOT / "team_game_prototype.html").read_text()
    # Prevent source strings from terminating the script element.
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    template = template.replace("__SIM_LOGIC__", (ROOT / "hitter_simulation.js").read_text())
    template = template.replace("__REVIEW_LOGIC__", (ROOT / "hitter_review.js").read_text())
    template = template.replace("__TEAM_DATA__", payload).replace(
        "__TEAM_CONFIG__", json.dumps(config)
    )
    st.iframe(
        template,
        height="content",
        width="stretch",
        alt="Playable Dodgers against Padres at-bat simulator",
    )
