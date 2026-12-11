"""A three-stage, spoiler-free historical at-bat replay."""

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from callup.replay import CHOICES, FAMILIES, outcome
from pitch_intelligence import HALF

BUNDLE = Path(
    os.getenv(
        "CALLUP_REPLAY_PATH",
        str(Path(__file__).resolve().parent / "data" / "processed" / "pitch-replays.json"),
    )
)


def display_name(name):
    last, separator, first = name.partition(", ")
    return f"{first} {last}" if separator else name


def load_bundle():
    return json.loads(BUNDLE.read_text())


def new_attempt(replay):
    return {"index": replay["pause"], "phase": "guess", "guess": None}


def zone_chart(pitches, zone):
    """Only receive already revealed pitches; keep hidden rows off the client."""
    frame = pd.DataFrame(
        [
            {
                "x": p["plate_x"],
                "z": p["plate_z"],
                "number": p["pitch_number"],
                "pitch": p["pitch_name"],
                "result": outcome(p["description"]),
            }
            for p in pitches
        ],
        columns=["x", "z", "number", "pitch", "result"],
    )
    # A square plotting area with equal coordinate spans preserves physical
    # distances. Stretching only the width would turn the zone into a wide box.
    z_low = min(0, frame.z.min() - 0.2) if len(frame) else 0
    span = max(
        5,
        2 * (frame.x.abs().max() + 0.2) if len(frame) else 5,
        frame.z.max() + 0.2 - z_low if len(frame) else 5,
    )
    x_domain = [-span / 2, span / 2]
    z_domain = [z_low, z_low + span]
    scale_x = alt.Scale(domain=x_domain, nice=False)
    scale_z = alt.Scale(domain=z_domain, nice=False)
    box = (
        alt.Chart(
            pd.DataFrame(
                [{"left": -HALF, "right": HALF, "bottom": zone["sz_bot"], "top": zone["sz_top"]}]
            )
        )
        .mark_rect(fill="#eee8d8", fillOpacity=0.55, stroke="#18334f", strokeWidth=2)
        .encode(
            x=alt.X("left:Q", scale=scale_x, title="Horizontal position (ft)"),
            x2="right:Q",
            y=alt.Y("bottom:Q", scale=scale_z, title="Height (ft)"),
            y2="top:Q",
        )
    )
    base = alt.Chart(frame).encode(
        x=alt.X("x:Q", scale=scale_x, title="Horizontal position (ft)"),
        y=alt.Y("z:Q", scale=scale_z, title="Height (ft)"),
        tooltip=[
            "number:O",
            "pitch:N",
            "result:N",
            alt.Tooltip("x:Q", format=".2f"),
            alt.Tooltip("z:Q", format=".2f"),
        ],
    )
    takes = base.transform_filter(alt.datum.result == "Took the pitch").mark_point(
        shape="circle", filled=False, size=160, strokeWidth=2, color="#21568a"
    )
    misses = base.transform_filter(alt.datum.result == "Missed").mark_point(
        shape="cross", angle=45, filled=True, size=160, color="#a55039"
    )
    contacts = base.transform_filter(alt.datum.result == "Made contact").mark_point(
        shape="circle", filled=True, size=160, color="#46705d"
    )
    numbers = base.mark_text(dy=-14, fontSize=12, color="#18334f").encode(text="number:O")
    return (
        (box + takes + misses + contacts + numbers)
        .properties(width=330, height=330)
        .configure_view(stroke=None)
    )


def pitch_table(pitches):
    return pd.DataFrame(
        [
            {
                "Pitch": p["pitch_number"],
                "Count before": f"{p['balls']}–{p['strikes']}",
                "Thrown": p["pitch_name"],
                "Result": p["description"].replace("_", " "),
            }
            for p in pitches
        ]
    )


def show_history(pitch, pitcher):
    history = pitch["history"]
    side = "right" if pitch["stand"] == "R" else "left"
    st.subheader("What had this pitcher thrown before?")
    st.write(f"{pitcher} at {pitch['balls']}–{pitch['strikes']} against {side}-handed hitters.")
    if history["percent"] is None:
        st.info(
            f"Only {history['n']} earlier pitches match this count and batting side. "
            "The demo skips the mix below 20 pitches."
        )
        return
    mix = history["percent"]
    categories = [*CHOICES] + (["Other"] if history["counts"]["Other"] else [])
    st.dataframe(
        pd.DataFrame(
            {
                "Pitch family": categories,
                "Pitches": [history["counts"][c] for c in categories],
                "Earlier share": [f"{mix[c]:.1f}%" for c in categories],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    window = (
        f"{pitch['game_date'][:4]} season to date"
        if history["start"][:4] == pitch["game_date"][:4]
        else "Available earlier seasons"
    )
    st.caption(
        f"{history['n']} pitches · {history['start']} through {history['end']}. "
        f"{window}. Same-day and later pitches excluded. "
        "Matches pitcher, count and batting side; does not condition on the previous pitch. "
        "Historical frequencies, not a prediction."
    )
    if history["n"] < 50:
        st.caption("Small sample: a few pitches can change these shares substantially.")


def takeaway(pitch):
    history = pitch["history"]
    if history["percent"] is None:
        return (
            "This count has too little earlier history to favor a pitch family from the data alone."
        )
    mix = history["percent"]
    leading = max(mix, key=mix.get)
    if leading == "Other":
        return "Unclassified pitches dominate the earlier sample, so it cannot favor one of these three choices."
    return (
        f"At {pitch['balls']}–{pitch['strikes']}, {leading.lower()} was the most common family "
        f"in the earlier sample ({mix[leading]:.1f}% of {history['n']} pitches). "
        f"That offers a reason to look for it, but leaves room for another pitch. "
        "The actual pitch does not tell us what the hitter expected."
    )


def show_guess_next_pitch(bundle=None):
    st.title("Guess the Next Pitch")
    st.write(
        "Step into a real at-bat. Choose a pitch family, inspect the earlier evidence, "
        "then see what happened."
    )
    if bundle is None:
        try:
            bundle = load_bundle()
        except (OSError, ValueError) as error:
            st.info("Prepare the historical replay demo once, then refresh this page.")
            st.code("python scripts/build_pitch_replays.py --download", language="bash")
            st.caption(f"Replay data unavailable: {error}")
            return
    replays = bundle["replays"]
    replay_id = st.selectbox(
        "Choose an at-bat",
        [r["id"] for r in replays],
        format_func=lambda value: next(
            f"{display_name(r['batter'])} vs. {display_name(r['pitcher'])} · {r['date']}"
            for r in replays
            if r["id"] == value
        ),
        key="replay_selection",
    )
    replay = next(r for r in replays if r["id"] == replay_id)
    key = f"replay_attempt_{replay_id}"
    if key not in st.session_state:
        st.session_state[key] = new_attempt(replay)
    if st.button("Restart this at-bat"):
        st.session_state[key] = new_attempt(replay)
    attempt = st.session_state[key]
    index, phase = attempt["index"], attempt["phase"]
    pitches = replay["pitches"]
    target = pitches[min(index, len(pitches) - 1)]
    revealed_count = index + 1 if phase == "reveal" else index
    shown = pitches[:revealed_count]
    if phase == "complete":
        shown = pitches
    st.caption(
        f"{display_name(replay['batter'])} batting {'right' if target['stand'] == 'R' else 'left'}-handed "
        f"· {replay['date']} · Game {target['game_pk']}, at-bat {target['at_bat_number']}"
    )
    left, right = st.columns([1.2, 1])
    with left:
        if phase == "complete":
            st.subheader("At-bat complete")
            st.write(f"Result: {pitches[-1]['events'].replace('_', ' ')}.")
        else:
            st.subheader(
                f"Before pitch {target['pitch_number']} · Count {target['balls']}–{target['strikes']}"
            )
            st.caption(
                {
                    "guess": "1 · Make your choice",
                    "context": "2 · See the earlier mix",
                    "reveal": "3 · The actual pitch",
                }[phase]
            )
        if shown:
            st.dataframe(pitch_table(shown), hide_index=True, width="stretch")
        if phase == "guess":
            st.write("What would you look for?")
            for col, choice in zip(st.columns(3), CHOICES, strict=True):
                if col.button(choice, key=f"{key}_{index}_{choice}", width="stretch"):
                    attempt.update(guess=choice, phase="context")
                    st.rerun()
        elif phase == "context":
            st.write(f"You chose **{attempt['guess'].lower()}**.")
            show_history(target, display_name(replay["pitcher"]))
            if st.button("Reveal the pitch", type="primary"):
                attempt["phase"] = "reveal"
                st.rerun()
        elif phase == "reveal":
            st.write(
                f"You chose **{attempt['guess'].lower()}**. The pitcher threw "
                f"**{target['pitch_name']}** ({FAMILIES[target['pitch_type']].lower()})."
            )
            st.write(
                f"**{outcome(target['description'])}** · "
                f"{target['description'].replace('_', ' ')} · "
                + (
                    f"{target['release_speed']:.1f} mph"
                    if target["release_speed"] is not None
                    else "Speed unavailable"
                )
            )
            st.write(f"Crossed at x={target['plate_x']:.2f} ft, height={target['plate_z']:.2f} ft.")
            if index == replay["pause"]:
                st.info(replay["lesson"])
                st.caption(takeaway(target))
            if target["events"]:
                st.write(f"At-bat result: **{target['events'].replace('_', ' ')}**.")
            with st.expander("Review the earlier mix"):
                show_history(target, display_name(replay["pitcher"]))
            if st.button(
                "Finish at-bat" if index == len(pitches) - 1 else "Continue to next pitch",
                type="primary",
            ):
                if index == len(pitches) - 1:
                    attempt["phase"] = "complete"
                else:
                    attempt.update(index=index + 1, phase="guess", guess=None)
                st.rerun()
        else:
            st.info(replay["lesson"])
            st.caption(takeaway(pitches[replay["pause"]]))
            st.write("Try another at-bat using the selector above.")
    with right:
        st.subheader("Catcher’s view")
        st.altair_chart(zone_chart(shown, target), width="content")
        st.caption("○ Took the pitch · × Missed · ● Made contact. Numbers show pitch order.")
        st.caption(
            "The box uses this hitter’s recorded strike-zone height. Locations include "
            "pitches outside it; the recorded call is shown separately."
        )
    with st.expander("How this replay uses the data"):
        st.write(
            "Three curated historical MLB at-bats from full Statcast exports. Counts are "
            "recorded before each pitch. Fastball includes four-seamers, sinkers and cutters; "
            "breaking ball includes sliders, sweepers and curves; offspeed includes changeups "
            "and splitters. The comparison matches pitcher, count and batting side. It does "
            "not condition on the previous pitch, runners or location."
        )
        st.write(
            "For these 2026 games, Statcast records locations at the middle of the plate "
            "and ABS strike-zone heights. Earlier seasons use different definitions."
        )
        st.markdown(
            "[Statcast field definitions](https://baseballsavant.mlb.com/csv-docs) · "
            "[Replay issue](https://github.com/AnishAwasthi/callup/issues/20)"
        )
