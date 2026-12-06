"""Pitch location exploration using the approved shared pitch snapshot."""

from hashlib import sha256
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

PITCH_NAMES = {
    "FF": "Four-seam fastball",
    "SI": "Sinker",
    "FC": "Cutter",
    "SL": "Slider",
    "ST": "Sweeper",
    "CH": "Changeup",
    "CU": "Curveball",
    "KC": "Knuckle curve",
    "FS": "Splitter",
    "SV": "Slurve",
    "FA": "Fastball (unspecified)",
    "KN": "Knuckleball",
    "EP": "Eephus",
    "FO": "Forkball",
    "SC": "Screwball",
    "CS": "Slow curve",
    "PO": "Pitchout",
    "IN": "Intentional ball",
}


def pitch_name(code):
    return f"{PITCH_NAMES.get(code, 'Unclassified pitch')} ({code})"


CONTACT = {"hit_into_play", "foul", "foul_tip", "foul_bunt", "bunt_foul_tip", "foul_pitchout"}
SWING = CONTACT | {"swinging_strike", "swinging_strike_blocked", "missed_bunt", "swinging_pitchout"}
NO_PITCH = {"automatic_ball", "automatic_strike"}
COLUMNS = [
    "batter",
    "description",
    "events",
    "pitch_type",
    "release_speed",
    "release_spin_rate",
    "plate_x",
    "plate_z",
    "sz_top",
    "sz_bot",
    "stand",
    "p_throws",
    "launch_speed",
    "game_date",
    "game_pk",
    "at_bat_number",
    "pitch_number",
]
HALF = 17 / 24  # half the 17-inch plate, in feet
X_EDGES = [-np.inf, -HALF, -HALF / 3, HALF / 3, HALF, np.inf]
Y_EDGES = [-np.inf, 0, 1 / 3, 2 / 3, 1, np.inf]
X_NAMES = ["Far left", "Left", "Center", "Right", "Far right"]
Y_NAMES = ["Below", "Lower", "Middle", "Upper", "Above"]


@st.cache_data(show_spinner=False, max_entries=10)
def read_pitches(path, modified, ids, aaa):
    """Read only required columns in chunks; cache only selected cohort rows."""
    cols = COLUMNS + (["in_cohort"] if aaa else [])
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=150_000):
        keep = chunk.batter.isin(ids)
        if aaa:
            keep &= chunk.in_cohort.astype(str).str.lower().isin(["true", "1"])
        parts.append(chunk.loc[keep, COLUMNS])
    return pd.concat(parts, ignore_index=True)


def valid_pitch_locations(frame):
    """Return rows with finite coordinates and ordered recorded zone bounds."""
    df = frame.copy()
    coords = ["plate_x", "plate_z", "sz_top", "sz_bot"]
    for column in coords:
        df[column] = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = df[coords].notna().all(axis=1) & df.sz_top.gt(df.sz_bot)
    return df.loc[valid].copy()


def locate(frame):
    df = frame.loc[frame.description.notna() & ~frame.description.isin(NO_PITCH)]
    out = valid_pitch_locations(df)
    for column in ["release_speed", "release_spin_rate", "launch_speed"]:
        out[column] = pd.to_numeric(out[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    out["x"] = pd.cut(out.plate_x, X_EDGES, labels=False, include_lowest=True).astype(int)
    height = (out.plate_z - out.sz_bot) / (out.sz_top - out.sz_bot)
    out["y"] = pd.cut(height, Y_EDGES, labels=False, include_lowest=True).astype(int)
    out["cell"] = out.x + 5 * out.y
    out["swing"] = out.description.isin(SWING)
    out["whiff"] = out.swing & ~out.description.isin(CONTACT)
    return out, len(df)


def summarize(frame):
    cells = pd.DataFrame({"cell": range(25)})
    cells["x"] = cells.cell % 5
    cells["y"] = cells.cell // 5
    cells["location"] = [f"{Y_NAMES[y]} · {X_NAMES[x]}" for x, y in zip(cells.x, cells.y, strict=False)]
    agg = frame.groupby("cell").agg(
        count=("cell", "size"),
        velocity=("release_speed", "mean"),
        spin=("release_spin_rate", "mean"),
        swings=("swing", "sum"),
        whiffs=("whiff", "sum"),
    )
    cells = cells.join(agg, on="cell")
    cells["count"] = cells["count"].fillna(0).astype(int)
    cells["frequency"] = cells["count"] / len(frame) * 100 if len(frame) else np.nan
    cells["whiff_rate"] = 100 * cells.whiffs / cells.swings.where(cells.swings > 0)
    return cells


def chart(cells, metric, domain, level, selected):
    pick = alt.selection_point(
        name="location", fields=["cell"], on="click", clear=False, toggle=False
    )
    source = cells.assign(
        display=cells[metric].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
        selected=cells.cell.eq(selected),
    )
    base = alt.Chart(source).encode(
        x=alt.X("x:O", sort=list(range(5)), axis=None, title=None),
        y=alt.Y("y:O", sort=list(reversed(range(5))), axis=None, title=None),
    )
    heat = base.mark_rect(strokeWidth=1).encode(
        color=alt.Color(
            f"{metric}:Q",
            scale=alt.Scale(domain=domain, range=["#e9f1f3", "#21568a"]),
            title={"frequency": "Share (%)", "velocity": "mph", "whiff_rate": "Whiff (%)"}[metric],
        ),
        stroke=alt.condition("datum.selected", alt.value("#14283c"), alt.value("#ffffff")),
        tooltip=["location:N", "count:Q", alt.Tooltip(f"{metric}:Q", format=".2f")],
    )
    # Null measures still get a clickable cell via an invisible hit target.
    target = (
        base.mark_rect(opacity=0.001, color="#ffffff")
        .encode(tooltip=["location:N", "count:Q", alt.Tooltip(f"{metric}:Q", format=".2f")])
        .add_params(pick)
    )
    labels = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text="display:N",
        color=alt.condition(
            f"datum.{metric} > {(domain[0] + domain[1]) / 2}",
            alt.value("white"),
            alt.value("#14283c"),
        ),
    )
    border = base.transform_filter(
        "datum.x >= 1 && datum.x <= 3 && datum.y >= 1 && datum.y <= 3"
    ).mark_rect(fillOpacity=0, stroke="#14283c", strokeWidth=1)
    return (
        (heat + border + labels + target)
        .properties(height=250, title=level)
        .configure_view(stroke=None)
    )


def zone_detail(frame, cell, label):
    selected = frame.loc[frame.cell.eq(cell)]
    st.markdown(f"**{label}**")
    if selected.empty:
        st.caption("No recorded pitches in this location.")
        return
    n = len(selected)
    swings = int(selected.swing.sum())
    a, b, c = st.columns(3)
    a.metric("Pitches", f"{n:,}")
    b.metric(
        "Avg velocity",
        f"{selected.release_speed.mean():.1f} mph" if selected.release_speed.notna().any() else "—",
    )
    c.metric(
        "Avg spin",
        f"{selected.release_spin_rate.mean():,.0f}"
        if selected.release_spin_rate.notna().any()
        else "—",
    )
    if n < 20:
        st.warning(
            f"Only {n} pitches in this region. Rates and averages are descriptive and unstable with small samples."
        )
    st.caption(
        f"Swing rate {swings / n:.1%} · Whiff rate {selected.whiff.sum() / swings:.1%}"
        if swings
        else "Swing rate 0% · Whiff rate unavailable"
    )
    counts = (
        selected.description.value_counts().rename_axis("Pitch result").reset_index(name="Count")
    )
    counts["Pitch result"] = counts["Pitch result"].map(
        lambda v: {
            "hit_into_play": "Ball in play",
            "swinging_strike": "Swinging strike",
            "called_strike": "Called strike",
        }.get(v, str(v).replace("_", " ").capitalize())
    )
    st.altair_chart(
        alt.Chart(counts)
        .mark_bar(color="#21568a")
        .encode(
            y=alt.Y("Pitch result:N", sort="-x", title=None),
            x=alt.X("Count:Q", title="Pitches", axis=alt.Axis(tickMinStep=1)),
            tooltip=["Pitch result", "Count"],
        )
        .properties(height=max(95, 23 * len(counts))),
        width="stretch",
    )
    with st.expander("Pitch result counts"):
        st.dataframe(counts, hide_index=True, width="stretch")
    events = selected.events.dropna()
    events = events.loc[events.ne("truncated_pa")]
    if not events.empty:
        st.caption("Recorded terminal events on pitches in this cell (not all plate appearances).")
        event_table = events.value_counts().rename_axis("Event").reset_index(name="Count")
        event_table["Event"] = (
            event_table["Event"].str.replace("_", " ", regex=False).str.capitalize()
        )
        st.dataframe(event_table, hide_index=True, width="stretch")
    with st.expander("Pitch records"):
        st.dataframe(selected[COLUMNS].head(500), hide_index=True, width="stretch")
        st.download_button(
            "Export selected pitches",
            selected[COLUMNS].to_csv(index=False),
            f"{label.replace(' ', '_')}_zone_{cell}.csv",
            key=f"export_{label}",
        )


def show_pitch_intelligence(roster):
    st.title("Pitch intelligence")
    st.caption(
        "Location, pitch quality and batter response across levels. Catcher’s perspective; vertical location normalized to each recorded strike zone."
    )
    target = st.session_state.pop("pitch_target", None)
    if target:
        st.session_state.pitch_season = target[1]
        st.session_state.pop("pitch_player", None)
    a, b = st.columns([1, 2])
    season = a.selectbox(
        "Triple-A season", sorted(roster.season.unique(), reverse=True), key="pitch_season"
    )
    mode = b.radio("MLB comparison season", ["Following season", "Same season"], horizontal=True)
    year = int(season) + (mode == "Following season")
    cohort = roster.loc[roster.season.eq(season)].sort_values("name")
    options = {f"{r.name} ({r.player_id})": int(r.player_id) for r in cohort.itertuples()}
    names = ["All study hitters"] + list(options)
    if target:
        st.session_state.pitch_player = next(
            (k for k, v in options.items() if v == target[0]), names[0]
        )
    if st.session_state.get("pitch_player") not in names:
        st.session_state.pop("pitch_player", None)
    player = st.selectbox("Hitter", names, key="pitch_player")
    ids = (
        tuple(sorted(set(options.values())))
        if player == "All study hitters"
        else (options[player],)
    )
    root = Path("data/shared/pitches")
    paths = [root / f"aaa_{season}.csv.gz", root / f"mlb_{year}.csv.gz"]
    frames = []
    try:
        with st.spinner("Reading selected pitch records…"):
            for i, path in enumerate(paths):
                if not path.is_file():
                    st.warning(f"Missing pitch snapshot: {path}")
                    return
                frames.append(read_pitches(str(path), path.stat().st_mtime_ns, ids, i == 0))
    except (OSError, ValueError, pd.errors.ParserError) as e:
        st.error(f"Cannot read pitch snapshot: {e}")
        return
    types = sorted(set(pd.concat([f.pitch_type for f in frames]).dropna().astype(str)))
    a, b, c = st.columns(3)
    pitch_types = a.multiselect(
        "Pitch types",
        types,
        default=[],
        format_func=pitch_name,
        help="Leave empty to include all recorded pitch types.",
    )
    stance = b.selectbox("Batter stance", ["All", "L", "R"])
    hand = c.selectbox("Pitcher hand", ["All", "L", "R"])
    loc = []
    for f in frames:
        if pitch_types:
            f = f.loc[f.pitch_type.isin(pitch_types)]
        if stance != "All":
            f = f.loc[f.stand.eq(stance)]
        if hand != "All":
            f = f.loc[f.p_throws.eq(hand)]
        loc.append(locate(f))
    labels = [f"AAA {season}", f"MLB {year}"]
    for label, (f, n) in zip(labels, loc, strict=False):
        st.caption(
            f"{label}: {len(f):,} located eligible pitches / {n:,} eligible recorded pitches"
            + (" · no matching records" if not n else "")
        )
    st.caption(
        "Both levels use the selected Triple-A study hitters; the MLB sample includes only those with recorded MLB pitches. This is descriptive, not a matched causal comparison."
    )
    metric_label = st.radio(
        "Map measure", ["Pitch frequency", "Average velocity", "Whiff rate"], horizontal=True
    )
    metric = {
        "Pitch frequency": "frequency",
        "Average velocity": "velocity",
        "Whiff rate": "whiff_rate",
    }[metric_label]
    summaries = [summarize(f) for f, _ in loc]
    vals = pd.concat([s[metric] for s in summaries]).dropna()
    domain = (
        [0, max(1, float(vals.max()))]
        if metric != "velocity" and not vals.empty
        else (
            [float(vals.min()), max(float(vals.min()) + 1, float(vals.max()))]
            if not vals.empty
            else [0, 1]
        )
    )
    context = sha256(
        repr((season, year, player, pitch_types, stance, hand, metric)).encode()
    ).hexdigest()[:16]
    if st.session_state.get("zone_context") != context:
        st.session_state.zone_context = context
        st.session_state.zone_cell = 12
        st.session_state.zone_seen = {}
    selected = st.session_state.zone_cell
    cols = st.columns(2)
    for i, (col, summary, label) in enumerate(zip(cols, summaries, labels, strict=False)):
        with col:
            event = st.altair_chart(
                chart(summary, metric, domain, label, selected),
                width="stretch",
                on_select="rerun",
                selection_mode=["location"],
                key=f"zone_map_{i}_{context}",
            )
            points = event.selection.get("location", [])
            if points and points != st.session_state.zone_seen.get(i):
                st.session_state.zone_seen[i] = points
                st.session_state.zone_cell = int(points[-1]["cell"])
                st.rerun()
    st.caption(
        "Click a cell on either map. The inner 3 × 3 grid is the plate-width strike-zone reference; outer cells include all locations beyond its edges. Cell sizes are schematic, not physical distances. Frequency is share of located eligible pitches; whiff rate is misses per swing."
    )
    selected = st.selectbox(
        "Inspect location (keyboard accessible)",
        list(range(25)),
        index=st.session_state.zone_cell,
        format_func=lambda v: f"{Y_NAMES[v // 5]} · {X_NAMES[v % 5]}",
        key=f"zone_choice_{context}_{st.session_state.zone_cell}",
    )
    if selected != st.session_state.zone_cell:
        st.session_state.zone_cell = selected
        st.rerun()
    st.subheader(f"Location detail — {Y_NAMES[selected // 5]} / {X_NAMES[selected % 5]}")
    for col, (f, _), label in zip(st.columns(2), loc, labels, strict=False):
        with col:
            zone_detail(f, selected, label)
