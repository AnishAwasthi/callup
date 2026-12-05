"""Two isolated game sections sharing frozen statistical data."""

import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent


def game_html(data, mode, *, seed=None):
    if mode not in {"pitch", "auto"}:
        raise ValueError("Unknown game section")
    config = {"prototype": False, "variant": "stadium"}
    if seed is not None:
        config["seed"] = int(seed) & 0xFFFFFFFF
    source = ROOT / ("pitch_game.html" if mode == "pitch" else "auto_sim.html")
    template = source.read_text()
    template = template.replace("__SIM_LOGIC__", (ROOT / "hitter_simulation.js").read_text())
    template = template.replace("__REVIEW_LOGIC__", (ROOT / "hitter_review.js").read_text())
    return template.replace(
        "__TEAM_DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    ).replace("__TEAM_CONFIG__", json.dumps(config))


def show_team_game():
    tabs = st.tabs(["Pitch-by-pitch", "Auto-sim"])
    path = ROOT / "data" / "processed" / "team-simulator.json"
    data = json.loads(path.read_text()) if path.exists() else None
    seed = st.query_params.get("seed")
    try:
        seed = int(seed) if seed is not None else None
    except ValueError:
        seed = None
    for tab, mode in zip(tabs, ["pitch", "auto"], strict=True):
        with tab:
            if data is None:
                st.info("Prepare the matchup data once, then refresh.")
                st.code(
                    "python scripts/prepare_team_simulator.py\npython scripts/build_team_simulator.py",
                    language="bash",
                )
            else:
                st.iframe(
                    game_html(data, mode, seed=seed),
                    height="content",
                    width="stretch",
                    alt=f"Dodgers–Padres {mode} game section",
                )
