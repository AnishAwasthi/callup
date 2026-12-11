"""Pitch location exploration using the approved shared pitch snapshot."""

from hashlib import sha256
from html import escape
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
    available = pd.read_csv(path, nrows=0).columns
    cols = (
        COLUMNS
        + [c for c in ["woba_value", "woba_denom"] if c in available]
        + (["in_cohort"] if aaa else [])
    )
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=150_000):
        keep = chunk.batter.isin(ids)
        if aaa:
            keep &= chunk.in_cohort.astype(str).str.lower().isin(["true", "1"])
        parts.append(chunk.loc[keep, cols].drop(columns=["in_cohort"], errors="ignore"))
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
    cells["location"] = [
        f"{Y_NAMES[y]} · {X_NAMES[x]}" for x, y in zip(cells.x, cells.y, strict=False)
    ]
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


def chart(cells, metric, domain, level, selected, size=210):
    pick = alt.selection_point(
        name="location", fields=["cell"], on="click", clear=False, toggle=False
    )
    source = cells.assign(selected=cells.cell.eq(selected), paint=cells[metric].fillna(domain[0]))
    source = source.assign(x0=source.x, x1=source.x + 1, y0=source.y, y1=source.y + 1)
    xaxis = alt.Axis(
        values=[0.5, 1.5, 2.5, 3.5, 4.5],
        labelExpr="['<−0.71','−0.47','0','0.47','>0.71'][floor(datum.value)]",
        labelAngle=0,
        labelFontSize=10,
        title="Plate x (ft)",
        titleFontSize=11,
        labelPadding=5,
    )
    yaxis = alt.Axis(
        values=[0.5, 1.5, 2.5, 3.5, 4.5],
        labelExpr="['<0','0–⅓','⅓–⅔','⅔–1','>1'][floor(datum.value)]",
        labelFontSize=10,
        title="Normalized zone height",
        titleFontSize=11,
        labelPadding=5,
    )
    base = alt.Chart(source).encode(
        x=alt.X("x0:Q", scale=alt.Scale(domain=[0, 5], nice=False, zero=False), axis=xaxis),
        x2="x1:Q",
        y=alt.Y("y0:Q", scale=alt.Scale(domain=[0, 5], nice=False, zero=False), axis=yaxis),
        y2="y1:Q",
    )
    scale = alt.Scale(
        domain=domain, range=["#08244c", "#377ad5", "#f1f3f7", "#f47878", "#c71631"], clamp=True
    )
    heat = base.mark_rect(stroke="#10263a", strokeWidth=0.4).encode(
        color=alt.condition(
            "isValid(datum." + metric + ")",
            alt.Color("paint:Q", scale=scale, legend=None),
            alt.value("#172738"),
        )
    )
    perimeter = (
        alt.Chart(pd.DataFrame({"x0": [1], "x1": [4], "y0": [1], "y1": [4]}))
        .mark_rect(fillOpacity=0, stroke="#ffffff", strokeWidth=1.8)
        .encode(x="x0:Q", x2="x1:Q", y="y0:Q", y2="y1:Q")
    )
    selected_layer = base.transform_filter("datum.selected").mark_rect(
        fillOpacity=0, stroke="#ffcf77", strokeWidth=2.6
    )
    target = (
        base.mark_rect(opacity=0.001, color="white")
        .encode(tooltip=["location:N", "count:Q", alt.Tooltip(f"{metric}:Q", format=".2f")])
        .add_params(pick)
    )
    return (
        (heat + perimeter + selected_layer + target)
        .properties(width=size, height=size, title=level)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor="#d9e3ee", titleColor="#d9e3ee", grid=False, domain=False, ticks=False
        )
        .configure_title(
            color="#ffffff", fontSize=14, anchor="middle", offset=13, font="Roboto", fontWeight=600
        )
        .configure(background="transparent")
    )


def zone_metrics(frame, cell):
    part = frame.loc[frame.cell.eq(cell)]
    swings = int(part.swing.sum())
    # BA is conditional on terminal at-bat events in this location.
    hits = {"single", "double", "triple", "home_run"}
    outs = {
        "field_out",
        "force_out",
        "grounded_into_double_play",
        "field_error",
        "fielders_choice",
        "fielders_choice_out",
        "strikeout",
        "strikeout_double_play",
        "double_play",
        "triple_play",
    }
    ab = part.events.isin(hits | outs).sum()
    ba = part.events.isin(hits).sum() / ab if ab else None
    woba = None
    if {"woba_value", "woba_denom"}.issubset(part):
        weights = pd.to_numeric(part.woba_value, errors="coerce")
        denom = pd.to_numeric(part.woba_denom, errors="coerce")
        valid = weights.notna() & denom.gt(0)
        if valid.any():
            woba = weights[valid].sum() / denom[valid].sum()

    def decimal(v):
        return f"{v:.3f}".lstrip("0") if v is not None else "—"

    return [
        str(len(part)),
        decimal(ba),
        decimal(woba),
        f"{part.whiff.sum() / swings:.1%}" if swings else "—",
    ]


def selected_panel(loc, labels, cell):
    x, y = cell % 5, cell // 5
    squares = "".join(
        f'<span class="{"active" if (i % 5, 4 - i // 5) == (x, y) else ""} {"inner" if 1 <= i % 5 <= 3 and 1 <= 4 - i // 5 <= 3 else "outer"}"></span>'
        for i in range(25)
    )
    metrics = [zone_metrics(f, cell) for f, _ in loc]
    rows = "".join(
        f"<tr><th>{k}</th><td>{escape(a)}</td><td>{escape(b)}</td></tr>"
        for k, a, b in zip(["Pitches", "BA", "wOBA", "Whiff%"], *metrics, strict=True)
    )
    st.markdown(
        f'<div class="cu-zone-panel"><div class="cu-zone-identity"><div class="cu-zone">{squares}</div><div><div class="cu-zone-title">Selected zone</div><div class="cu-zone-location">{Y_NAMES[y]} · {X_NAMES[x]}</div><div class="cu-map-caption">Same region in both levels</div></div></div><table class="cu-table cu-zone-table"><thead><tr><th>Outcome</th><th>{escape(labels[0])}</th><th>{escape(labels[1])}</th></tr></thead><tbody>{rows}</tbody></table></div>',
        unsafe_allow_html=True,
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
        st.caption(f"Small sample: {n} pitches. Rates and averages may be unstable.")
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
        .mark_bar(color="#69aaff")
        .encode(
            y=alt.Y("Pitch result:N", sort="-x", title=None),
            x=alt.X("Count:Q", title="Pitches", axis=alt.Axis(tickMinStep=1)),
            tooltip=["Pitch result", "Count"],
        )
        .properties(height=max(95, 23 * len(counts))),
        width="stretch",
    )
    with st.expander("Terminal events"):
        events = selected.events.dropna()
        events = events.loc[events.ne("truncated_pa")]
        if events.empty:
            st.caption("No terminal events recorded in this cell.")
        else:
            st.caption(
                "Recorded terminal events on pitches in this cell, not all plate appearances."
            )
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


def show_pitch_intelligence(roster, player_id=None, aaa_season=None, compact=False):
    st.markdown('<div class="cu-section">AAA vs. MLB pitch locations</div>', unsafe_allow_html=True)
    if player_id is None or aaa_season is None:
        season = st.selectbox(
            "Triple-A season", sorted(roster.season.unique(), reverse=True), key="pitch_season"
        )
        cohort = roster.loc[roster.season.eq(season)].sort_values("name")
        options = {f"{r.name} ({r.player_id})": int(r.player_id) for r in cohort.itertuples()}
        player = st.selectbox("Hitter", list(options), key="pitch_player")
        ids = (options[player],)
    else:
        season = int(aaa_season)
        player = int(player_id)
        ids = (player,)
    st.caption("Select a square on either map to compare outcomes in that region.")
    with st.expander("Season, measure & handedness"):
        controls = st.columns(2)
        mode = controls[0].selectbox("MLB season", ["Following season", "Same season"])
        metric_label = controls[1].selectbox(
            "Map measure", ["Pitch frequency", "Average velocity", "Whiff rate"]
        )
        stance = controls[0].selectbox("Batter stance", ["All", "L", "R"])
        hand = controls[1].selectbox("Pitcher hand", ["All", "L", "R"])
    year = int(season) + (mode == "Following season")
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
    pitch_types = st.multiselect(
        "Pitch types", types, default=[], format_func=pitch_name, placeholder="All pitch types"
    )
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
    if not loc[1][1]:
        st.caption("No matching MLB pitches for these filters.")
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
    with st.container(key="pitch_maps"):
        cols = st.columns(2, gap="medium")
        for i, (col, summary, label) in enumerate(zip(cols, summaries, labels, strict=True)):
            with col:
                event = st.altair_chart(
                    chart(summary, metric, domain, label, selected),
                    width="content",
                    on_select="rerun",
                    selection_mode=["location"],
                    key=f"zone_map_{i}_{context}",
                )
                points = event.selection.get("location", [])
                if points and points != st.session_state.zone_seen.get(i):
                    st.session_state.zone_seen[i] = points
                    st.session_state.zone_cell = int(points[-1]["cell"])
                    st.rerun()
    unit = {
        "frequency": "Pitch share (%)",
        "velocity": "Velocity (mph)",
        "whiff_rate": "Whiff (%)",
    }[metric]
    swatches = "".join(
        f'<i style="background:{c}"></i>'
        for c in ["#08244c", "#377ad5", "#f1f3f7", "#f47878", "#c71631"]
    )
    st.markdown(
        f'<div class="cu-legend"><b>{unit}</b><span>{domain[0]:.1f}</span><div class="cu-swatches">{swatches}</div><span>{domain[1]:.1f}</span><span class="cu-legend-na"><i></i> No data</span></div>',
        unsafe_allow_html=True,
    )
    selected_panel(loc, labels, selected)
    with st.expander("Inspect location & map definitions"):
        choice = st.selectbox(
            "Inspect location (keyboard accessible)",
            list(range(25)),
            index=selected,
            format_func=lambda v: f"{Y_NAMES[v // 5]} · {X_NAMES[v % 5]}",
            key=f"zone_choice_{context}_{selected}",
        )
        if choice != selected:
            st.session_state.zone_cell = choice
            st.rerun()
        for label, (f, n) in zip(labels, loc, strict=True):
            st.caption(
                f"{label}: {len(f):,} located eligible pitches / {n:,} eligible recorded pitches"
            )
        st.caption(
            "Catcher perspective. The inner 3 × 3 is the plate-width reference. Outer bins extend indefinitely; equal display cells are schematic. Vertical height is (plate_z − sz_bot)/(sz_top − sz_bot). BA uses recognized terminal at-bat events in the selected cell, excluding walks and sacrifices; wOBA uses recorded positive denominators and weights. Whiff% is misses per swing. These conditional zone results are not overall player rates. Small samples may be unstable."
        )
    with st.expander("Pitch outcomes and records"):
        for col, (f, _), label in zip(st.columns(2), loc, labels, strict=True):
            with col:
                zone_detail(f, selected, label)
