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


def set_game_mode(mode):
    st.session_state.game_mode = mode


def show_team_game():
    mode = st.session_state.get("game_mode", "pitch")
    st.markdown(
        """<style>
        .st-key-game_navigation{max-width:1100px;margin:0 auto;padding:4px 12px 0}
        .st-key-game_navigation [data-testid=stButton] button{
          background:#bcf76b!important;color:#11210a!important;border:2px solid #bcf76b!important;
          border-radius:8px;padding:8px 14px;min-height:38px;height:auto;font-weight:800;
          white-space:normal;line-height:1.25;
        }
        .st-key-game_navigation [data-testid=stButton] button p{
          color:#11210a!important;font-size:14px!important;font-weight:800!important;
          opacity:1!important;visibility:visible!important;
        }
        .st-key-game_navigation [data-testid=stButton] button:focus-visible{
          outline:3px solid #87bdff;outline-offset:3px;
        }
        .st-key-game_navigation p{color:#eef4fc;margin:0;line-height:1.3}
        .st-key-game_navigation [data-testid=stHorizontalBlock]{align-items:center}
        </style>""",
        unsafe_allow_html=True,
    )
    with st.container(key="game_navigation"):
        label, action = st.columns([1, 1], vertical_alignment="center")
        with label:
            st.markdown(
                "**Manager mode · inning simulator**"
                if mode == "auto"
                else "**Pitch-by-pitch game**"
            )
        with action:
            st.button(
                "Back to pitch-by-pitch" if mode == "auto" else "Manager Mode / Sim",
                key="return_pitch_mode" if mode == "auto" else "open_manager_mode",
                on_click=set_game_mode,
                args=("pitch" if mode == "auto" else "auto",),
                width="stretch",
            )
    path = ROOT / "data" / "processed" / "team-simulator.json"
    data = json.loads(path.read_text()) if path.exists() else None
    seed = st.query_params.get("seed")
    try:
        seed = int(seed) if seed is not None else None
    except ValueError:
        seed = None
    if data is None:
        st.info("Prepare the matchup data once, then refresh.")
        st.code(
            "python scripts/prepare_team_simulator.py\npython scripts/build_team_simulator.py",
            language="bash",
        )
    elif mode == "auto" and "swing_behavior" not in data:
        st.info("Update the matchup data once to load hitter swing tendencies and presets.")
        st.code("python scripts/build_team_simulator.py", language="bash")
    else:
        st.iframe(
            game_html(data, mode, seed=seed),
            height="content",
            width="stretch",
            alt=f"Dodgers–Padres {mode} game section",
        )
