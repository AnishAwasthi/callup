"""CallUp: player-centered research dashboard."""

import os
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from callup.player_summary import (
    ReportLookup,
    facts_for_player,
    input_data_version,
    load_prediction_tables,
    load_report,
)
from callup.summary_panel import render_summary
from dashboard_analytics import (
    DEFAULT_FEATURES_PATH,
    SETTINGS,
    SHORT,
    data_paths,
    fmt,
    load_data,
)
from dashboard_predictions import prediction_data, show_predictions
from dashboard_theme import COLORS, WORKSPACES, compact_table, masthead, strip, theme
from dashboard_what_changed import show_what_changed
from guess_next_pitch import show_guess_next_pitch
from mlb_players import show_mlb_players
from pitch_intelligence import show_pitch_intelligence
from team_game_prototype import show_team_game

BASIC = ["aaa_pa", "aaa_ab", "aaa_hits", "batting_avg", "aaa_hr", "aaa_bb", "aaa_k"]
ADVANCED = [
    "k_pct",
    "bb_pct",
    "swing_rate",
    "contact_rate",
    "hard_hit_rate",
    "ev_mean",
    "ev_p90",
    "ev_max",
    "la_mean",
]


@st.cache_data(show_spinner=False)
def cached_data(signature):
    return load_data()


def data_signature():
    return file_signature(data_paths()) + (("override", "CALLUP_DATA_PATH" in os.environ),)


def file_signature(paths):
    return tuple((str(path), path.stat().st_mtime_ns if path.is_file() else None) for path in paths)


@st.cache_data(show_spinner=False)
def cached_summary_inputs(paths, predictions_path, metrics_path, signature):
    predictions, metrics = load_prediction_tables(predictions_path, metrics_path)
    return predictions, metrics, input_data_version(paths)


def player_summary(df, player_id, season):
    paths = data_paths()
    report_dir = Path(os.getenv("CALLUP_REPORTS_PATH", "data/processed/player_reports"))
    predictions_path = Path(os.getenv("CALLUP_PREDICTIONS_PATH", "data/processed/predictions.csv"))
    metrics_path = Path(os.getenv("CALLUP_METRICS_PATH", "data/processed/model_metrics.json"))
    try:
        signature = file_signature((*paths, predictions_path, metrics_path))
        predictions, metrics, data_version = cached_summary_inputs(
            paths, predictions_path, metrics_path, signature
        )
        facts = facts_for_player(
            df,
            player_id,
            season,
            predictions=predictions,
            metrics=metrics,
            data_version=data_version,
        )
        lookup = load_report(report_dir, player_id, season, facts)
    except (OSError, KeyError, TypeError, ValueError):
        lookup = ReportLookup("invalid")
    render_summary(st, lookup)


def stat_rows(record, keys):
    return pd.DataFrame(
        [
            {"Statistic": SETTINGS[k]["label"], "Value": fmt(record, k)}
            for k in keys
            if k in SETTINGS and k in record
        ]
    )


def player_options(df):
    roster = (
        df[["name", "player_id"]].drop_duplicates("player_id").sort_values(["name", "player_id"])
    )
    duplicates = roster.name.duplicated(keep=False)
    return {
        int(r.player_id): f"{r.name} ({r.player_id})" if duplicate else str(r.name)
        for r, duplicate in zip(roster.itertuples(index=False), duplicates, strict=True)
    }


def retain_choice(key, choices, default=None):
    if st.session_state.get(key) not in choices:
        st.session_state[key] = default if default in choices else choices[0]


def predictions_for(pred, player, season):
    if pred is None:
        return None
    return pred.loc[pred.player_id.eq(player) & pred.season.eq(season)].dropna(subset=["y_pred"])


def prediction_table(rows, include_name=False):
    cols = (["name"] if include_name else []) + ["model", "split", "y_pred"]
    st.dataframe(
        rows[cols],
        hide_index=True,
        width="stretch",
        column_config={
            "name": "Player",
            "model": "Model",
            "split": "Evaluation split",
            "y_pred": st.column_config.NumberColumn("Predicted MLB wOBA", format="%.3f"),
        },
    )


def profile(df, pred):
    options = player_options(df)
    ids = list(options)
    retain_choice("selected_player", ids, st.session_state.get("last_player"))
    a, b, _ = st.columns([2.6, 1.2, 2.2], gap="medium")
    player = a.selectbox(
        "Search player", ids, format_func=options.__getitem__, key="selected_player"
    )
    history = df.loc[df.player_id.eq(player)]
    seasons = sorted(history.season.unique(), reverse=True)
    retain_choice("selected_season", seasons, st.session_state.get("last_season"))
    season = b.selectbox("AAA season", seasons, key="selected_season")
    st.session_state.last_player = player
    st.session_state.last_season = season
    r = history.loc[history.season.eq(season)].iloc[0]
    position = str(r.get("position", "")) if pd.notna(r.get("position")) else ""
    subtitle = f"{position} · " if position else ""
    subtitle += f"Triple-A {int(season)}"
    if pd.notna(r.get("outcome_year")):
        subtitle += f"  /  MLB outcome season {int(r.outcome_year)}"
    st.markdown(
        f'<div class="cu-player"><div class="cu-player-kicker">PLAYER PROFILE</div><h1 class="cu-name">{escape(str(r["name"]))}</h1><span>{escape(subtitle)}</span></div>',
        unsafe_allow_html=True,
    )

    def section(label):
        st.markdown(f'<div class="cu-section">{escape(label)}</div>', unsafe_allow_html=True)

    with st.container(key="overview_stats"):
        section("Key hitting statistics")
        keys = [
            ("aaa_pa", "PA"),
            ("batting_avg", "AVG"),
            ("aaa_obp", "OBP"),
            ("aaa_slg", "SLG"),
            ("aaa_hr", "HR"),
            ("k_pct", "K%"),
            ("bb_pct", "BB%"),
            ("ev_mean", "AVG EV"),
        ]
        items = []
        for k, label in keys:
            # Optional columns absent from this dataset do not consume space.
            if k in ("aaa_obp", "aaa_slg") and k not in history:
                continue
            if k in SETTINGS and k in r:
                items.append((label, fmt(r, k)))
            elif k in r and pd.notna(r[k]):
                items.append((label, f"{float(r[k]):.3f}".lstrip("0")))
            else:
                items.append((label, "—"))
        strip(items)
    with st.container(key="player_dashboard"):
        left, right = st.columns([0.85, 1.15], gap="large")
        with left:
            player_summary(df, player, season)
            with st.container(border=True, key="hitting_panel"):
                section("Hitting profile")
                st.markdown(
                    '<div class="cu-subsection">Basic statistics</div>', unsafe_allow_html=True
                )
                compact_table(stat_rows(r, ["aaa_ab", "aaa_hits", "aaa_hr", "aaa_bb", "aaa_k"]))
                st.markdown(
                    '<div class="cu-subsection cu-supporting">Advanced hitting &amp; batted-ball</div>',
                    unsafe_allow_html=True,
                )
                compact_table(
                    stat_rows(
                        r,
                        [
                            "ev_mean",
                            "ev_max",
                            "ev_p90",
                            "la_mean",
                            "hard_hit_rate",
                            "swing_rate",
                            "contact_rate",
                            "k_pct",
                            "bb_pct",
                        ],
                    )
                )
            if len(history) > 1:
                with st.expander("Season history"):
                    keys = [
                        k
                        for k in ["aaa_pa", "batting_avg", "aaa_hr", "k_pct", "bb_pct", "ev_mean"]
                        if k in SETTINGS and k in history
                    ]
                    records = [
                        {"Season": int(row.season), **{SHORT.get(k, k): fmt(row, k) for k in keys}}
                        for _, row in history.sort_values("season").iterrows()
                    ]
                    st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")
        with right:
            with st.container(border=True, key="pitch_panel"):
                show_pitch_intelligence(df, player_id=player, aaa_season=season, compact=True)
            with st.container(border=True, key="prediction_panel"):
                section("Model prediction")
                rows = predictions_for(pred, player, season)
                ridge = (
                    rows.loc[rows.model.eq("ridge") & rows.split.eq("test")]
                    if rows is not None
                    else None
                )
                value = (
                    f"{float(ridge.iloc[0].y_pred):.3f}".lstrip("0")
                    if ridge is not None and len(ridge) == 1
                    else "—"
                )
                observed = fmt(r, "mlb_woba") if "mlb_woba" in SETTINGS else "—"

                def prediction_tile(label, number, note):
                    missing = number in ("—", "", "nan", "N/A")
                    return f'<div class="{"missing" if missing else "available"}"><small>{escape(label)}</small><strong>{escape("—" if missing else number)}</strong><em>{escape("Not available" if missing else note)}</em></div>'

                tiles = prediction_tile(
                    "Predicted MLB wOBA", value, "Ridge · held-out estimate"
                ) + prediction_tile("Actual MLB wOBA", observed, "Recorded outcome")
                st.markdown(f'<div class="cu-pred">{tiles}</div>', unsafe_allow_html=True)
                st.caption(
                    "Historical held-out estimate, not a promotion probability."
                    if value != "—"
                    else "No held-out ridge estimate for this player-season."
                )
                with st.expander("MLB outcomes & other model exports"):
                    compact_table(stat_rows(r, ["reached_mlb", "mlb_pa", "mlb_woba"]))
                    if rows is not None and not rows.empty:
                        prediction_table(rows)


def compare(df, pred):
    st.title("Compare players")
    st.caption("Choose two to four hitters from the same Triple-A season.")
    seasons = sorted(df.season.unique(), reverse=True)
    retain_choice("comparison_year", seasons, st.session_state.get("last_season"))
    season = st.selectbox("AAA season", seasons, key="comparison_year")
    peers = df.loc[df.season.eq(season)]
    options = player_options(peers)
    ids = list(options)
    existing = st.session_state.get("comparison_ids")
    if existing is None:
        first = st.session_state.get("last_player")
        existing = ([first] if first in ids else []) + [p for p in ids if p != first][
            : 2 if first not in ids else 1
        ]
    valid = [p for p in existing if p in ids][:4]
    if st.session_state.get("comparison_ids") != valid:
        st.session_state.comparison_ids = valid
    picked = st.multiselect(
        "Search and select players",
        ids,
        format_func=options.__getitem__,
        max_selections=4,
        key="comparison_ids",
    )
    if len(picked) < 2:
        st.info("Select at least two players to compare.")
        return
    data = peers.set_index("player_id").loc[picked]

    def comparison_table(keys):
        rows = [
            {"Statistic": SETTINGS[k]["label"], **{options[p]: fmt(data.loc[p], k) for p in picked}}
            for k in keys
            if k in SETTINGS and k in data
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Hitting statistics")
    comparison_table(BASIC + ["k_pct", "bb_pct", "ev_mean", "hard_hit_rate"])
    rates = ["k_pct", "bb_pct", "contact_rate", "hard_hit_rate"]
    chart_rows = [
        {"Player": options[p], "Metric": SHORT[k], "Rate": float(data.loc[p, k]) * 100}
        for p in picked
        for k in rates
        if k in data and pd.notna(data.loc[p, k])
    ]
    if chart_rows:
        st.subheader("Rate comparison")
        chart = (
            alt.Chart(pd.DataFrame(chart_rows))
            .mark_bar()
            .encode(
                x=alt.X("Metric:N", title=None, sort=[SHORT[k] for k in rates]),
                xOffset="Player:N",
                y=alt.Y("Rate:Q", title="Percent", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Player:N",
                    scale=alt.Scale(
                        domain=[options[p] for p in picked], range=COLORS[: len(picked)]
                    ),
                ),
                tooltip=["Player", "Metric", alt.Tooltip("Rate:Q", format=".1f")],
            )
            .properties(height=260)
        )
        st.altair_chart(chart, width="stretch")
    with st.expander("More advanced statistics"):
        comparison_table(
            [k for k in ADVANCED if k not in ["k_pct", "bb_pct", "ev_mean", "hard_hit_rate"]]
        )
    with st.expander("MLB outcomes & model estimates"):
        comparison_table(["reached_mlb", "mlb_pa", "mlb_woba"])
        rows = (
            None
            if pred is None
            else pred.loc[pred.player_id.isin(picked) & pred.season.eq(season)].dropna(
                subset=["y_pred"]
            )
        )
        if rows is not None and not rows.empty:
            prediction_table(rows, include_name=True)
            st.caption("Preliminary historical estimates; not promotion probabilities.")
        else:
            st.caption("No matching model estimates.")


def go_to(workspace):
    st.session_state.workspace = workspace


def show_game_screen():
    """The generated game keeps its own dark styling; other workspaces stay in the sidebar."""
    st.markdown(
        """<style>.stApp,[data-testid=stHeader]{background:#0b101b}
        [data-testid=stHeader]{height:2rem}
        .block-container{max-width:1140px;padding:2.25rem .4rem 0}
        [data-testid=stMainBlockContainer]>[data-testid=stVerticalBlock]{gap:.5rem}
        [data-testid=stSidebar]{background:#141e2c;color:#eef4fc}
        [data-testid=stSidebar] p,[data-testid=stSidebar] label,[data-testid=stSidebar] h1{color:#c8d5e6}
        [data-testid=stSidebar] button{background:#1d2b3e;color:#edf4ff;border-color:#3b5269}
        [data-testid=stSidebarCollapsedControl] button{color:#c8d5e6}
        [data-baseweb=tab-list]{gap:.5rem;background:#141e2c;border-radius:8px;padding:4px}
        [data-baseweb=tab]{color:#c8d5e6;padding:8px 14px;font-weight:700}
        [data-baseweb=tab][aria-selected=true]{color:#bcf76b;background:#263327;border-radius:6px}
        [data-baseweb=tab-highlight]{background:#bcf76b}</style>""",
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.title("CallUp")
        st.caption("The game is the main screen. Research pages are kept here.")
        for label in WORKSPACES:
            if label != "Guess the Next Pitch":
                st.button(label, key=f"info_{label}", on_click=go_to, args=(label,))
        st.button(
            "Historical replay", key="info_historical", on_click=go_to, args=("Historical replay",)
        )
    show_team_game()


def main():
    st.set_page_config(
        page_title="CallUp | Baseball analytics", layout="wide", initial_sidebar_state="collapsed"
    )
    if st.session_state.get("workspace") == "Guess the Next Pitch":
        show_game_screen()
        return
    theme()
    page = masthead(st.session_state.get("workspace", "Players"))
    if page == "Historical replay":
        show_guess_next_pitch()
        return
    if page == "MLB Lookup":
        show_mlb_players()
        return
    if page == "What Changed?":
        with st.container(key="what_changed_page"):
            show_what_changed()
        return
    try:
        df = cached_data(data_signature())
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Cannot load player data: {error}")
        st.stop()
    if df.empty:
        st.warning("No player records available.")
        st.stop()
    if not Path(os.getenv("CALLUP_FEATURES_PATH", str(DEFAULT_FEATURES_PATH))).is_file():
        st.warning(
            "Combined features unavailable. Run python scripts/combine_features.py --rebuild."
        )
    pred = prediction_data(df, show_upload=page == "Research")
    if page == "Players":
        profile(df, pred)
    elif page == "Compare":
        compare(df, pred)
    else:
        st.caption(
            "2023 training / 2024 testing; subsequent-season MLB wOBA. Independent outcome validation pending."
        )
        show_predictions(pred)
        with st.expander("Data and methodology"):
            st.write(
                "The approved study cohort links Triple-A player-seasons to subsequent MLB outcomes. Evaluation excludes overlapping training players and is conditional on available MLB outcomes. CallUp displays the existing team model exports; it does not train a model."
            )
            st.caption(f"{len(df):,} player-seasons · {df.player_id.nunique():,} hitters")
    st.markdown(
        '<div class="cu-footer">CallUp · Independent student research <span style="float:right">Interface revision 2026-12-10</span></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
