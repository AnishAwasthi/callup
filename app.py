
import os
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from player_display_settings import STAT_GROUPS


DEFAULT_DATA_PATH = Path("data/shared/processed/hitter_seasons.csv")
DEFAULT_FEATURES_PATH = Path("data/processed/features_basic.csv")


def load_data():
    """Load player seasons and optional hitting features."""
    data_path = Path(os.getenv("CALLUP_DATA_PATH", str(DEFAULT_DATA_PATH)))
    features_path = Path(
        os.getenv("CALLUP_FEATURES_PATH", str(DEFAULT_FEATURES_PATH))
    )

    df = pd.read_csv(data_path)

    required = {"player_id", "name", "season"}
    if not required.issubset(df.columns):
        raise ValueError("Player data must contain player_id, name, and season.")

    if df.duplicated(["player_id", "season"]).any():
        raise ValueError("Duplicate player ID and season combinations found.")

    if features_path.is_file() and features_path.resolve() != data_path.resolve():
        features = pd.read_csv(features_path)

        if {"player_id", "season"}.issubset(features.columns):
            if features.duplicated(["player_id", "season"]).any():
                raise ValueError("Duplicate player-season rows in features file.")

            new_columns = [
                column
                for column in features.columns
                if column not in df.columns
                and column not in {"player_id", "season"}
            ]

            df = df.merge(
                features[["player_id", "season"] + new_columns],
                on=["player_id", "season"],
                how="left",
                validate="one_to_one",
            )

    return df


def format_stat(value, settings):
    """Format a statistic without treating missing data as zero."""
    if pd.isna(value):
        return "Unavailable"

    unit = settings.get("unit", "count")
    decimals = settings.get("decimals", 0)

    if unit == "boolean":
        return "Yes" if bool(value) else "No"
    if unit == "percentage":
        return f"{float(value) * 100:.{decimals}f}%"
    if unit == "decimal":
        return f"{float(value):.{decimals}f}"
    if unit == "count":
        return f"{float(value):,.0f}"

    return str(value)


def apply_theme():
    st.markdown(
        """
        <style>
        :root {
            --navy: #102b4e;
            --text: #202a36;
            --muted: #687583;
            --border: #dce2e8;
        }

        html, body, [class*="css"] {
            font-family: Arial, Helvetica, sans-serif;
        }

        .stApp {
            background: #ffffff;
            color: var(--text);
        }

        [data-testid="stHeader"] {
            background: #ffffff;
        }

        [data-testid="stSidebar"] {
            background: #f6f8fa;
            border-right: 1px solid var(--border);
        }

        .block-container {
            max-width: 1320px;
            padding-top: 1.5rem;
        }

        h1, h2, h3 {
            color: var(--text) !important;
            font-family: Arial, Helvetica, sans-serif !important;
            letter-spacing: -0.02em;
        }

        h2 {
            font-size: 1.35rem !important;
            font-weight: 700 !important;
        }

        h3 {
            font-size: 1.1rem !important;
        }

        .site-nav {
            background: var(--navy);
            color: white;
            padding: 17px 24px;
            margin-bottom: 30px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .site-brand {
            font-size: 1.35rem;
            font-weight: 800;
            letter-spacing: 0.035em;
        }

        .site-nav-label {
            font-size: 0.78rem;
            letter-spacing: 0.06em;
            color: #dce6f2;
        }

        .breadcrumb {
            color: var(--muted);
            font-size: 0.78rem;
            margin-bottom: 14px;
        }

        .player-header {
            border-bottom: 1px solid var(--border);
            padding-bottom: 22px;
            margin-bottom: 22px;
        }

        .player-name {
            font-size: 2.35rem;
            font-weight: 750;
            letter-spacing: -0.035em;
            line-height: 1.2;
            color: var(--text);
            margin: 0 0 10px;
        }

        .player-meta {
            color: var(--muted);
            font-size: 0.9rem;
        }

        .section-intro {
            font-size: 0.88rem;
            color: var(--muted);
            margin-bottom: 18px;
        }

        [data-testid="stMetric"] {
            border: 1px solid var(--border);
            border-radius: 3px;
            padding: 15px 17px;
            background: #ffffff;
        }

        [data-testid="stMetricLabel"] {
            color: var(--muted);
            font-size: 0.83rem;
        }

        [data-testid="stMetricValue"] {
            color: var(--navy);
            font-size: 1.65rem;
            font-weight: 700;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 26px;
            border-bottom: 1px solid var(--border);
        }

        .stTabs [data-baseweb="tab"] {
            font-size: 0.88rem;
            font-weight: 600;
            padding: 12px 2px;
        }

        .stTabs [aria-selected="true"] {
            color: var(--navy) !important;
        }

        .data-note {
            font-size: 0.8rem;
            color: var(--muted);
            padding-top: 12px;
        }

        .site-footer {
            border-top: 1px solid var(--border);
            margin-top: 38px;
            padding-top: 18px;
            font-size: 0.78rem;
            color: var(--muted);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_metrics(stats, record, max_columns=4):
    available = [
        (column, settings)
        for column, settings in stats.items()
        if column in record.index
    ]

    if not available:
        st.info("No statistics are available in this category.")
        return

    for start in range(0, len(available), max_columns):
        row = available[start:start + max_columns]
        columns = st.columns(len(row))

        for container, (column, settings) in zip(columns, row):
            with container:
                st.metric(
                    settings["label"],
                    format_stat(record[column], settings),
                    help=settings.get("description", ""),
                )


def show_stats_table(player_data, group_name):
    """Display all available seasons in a compact statistics table."""
    stats = STAT_GROUPS[group_name]
    available = [
        column for column in stats if column in player_data.columns
    ]

    if not available:
        st.info("Statistics are not available for this table.")
        return

    table = player_data[["season"] + available].copy()
    table = table.sort_values("season", ascending=False)

    for column in available:
        table[column] = table[column].map(
            lambda value, settings=stats[column]: format_stat(value, settings)
        )

    table = table.rename(
        columns={
            "season": "Season",
            **{
                column: settings["label"]
                for column, settings in stats.items()
                if column in available
            },
        }
    )

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
    )


def show_season_trends(player_data):
    """Chart a selected statistic over available seasons."""
    if player_data["season"].nunique() < 2:
        st.info("Season trends require at least two recorded seasons.")
        return

    chart_options = {
        settings["label"]: (column, settings)
        for group_name, stats in STAT_GROUPS.items()
        if group_name != "Historical MLB Outcomes"
        for column, settings in stats.items()
        if column in player_data.columns
        and pd.api.types.is_numeric_dtype(player_data[column])
        and player_data[column].notna().any()
    }

    if not chart_options:
        st.info("No numeric statistics are available for charting.")
        return

    selected = st.selectbox(
        "Statistic",
        list(chart_options.keys()),
    )

    column, settings = chart_options[selected]

    chart = (
        player_data[["season", column]]
        .dropna()
        .sort_values("season")
        .copy()
    )

    if settings.get("unit") == "percentage":
        chart[column] = chart[column] * 100

    st.line_chart(
        chart.set_index("season"),
        y=column,
        x_label="Season",
        y_label=selected,
        color="#173c68",
    )

    st.caption(
        "Charts reflect available player-season records, "
        "not projected performance."
    )


def main():
    st.set_page_config(
        page_title="Callup | Player Statistics",
        page_icon="C",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_theme()

    try:
        df = load_data()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load player data: {error}")
        st.stop()

    if df.empty:
        st.warning("No player records are available.")
        st.stop()

    players = (
        df[["player_id", "name"]]
        .drop_duplicates()
        .sort_values(["name", "player_id"])
    )

    player_options = {
        f"{row['name']} ({row['player_id']})": row["player_id"]
        for _, row in players.iterrows()
    }

    with st.sidebar:
        st.markdown("### CALLUP")
        st.caption("PLAYER DATABASE")
        st.divider()

        st.markdown("**Player Search**")

        selected_player = st.selectbox(
            "Player",
            list(player_options.keys()),
        )

        player_id = player_options[selected_player]
        player_data = df[df["player_id"] == player_id]

        selected_season = st.selectbox(
            "Season",
            sorted(player_data["season"].unique(), reverse=True),
        )

        st.divider()
        st.caption("ABOUT THE DATA")
        st.write(
            "Triple-A hitting statistics and available "
            "historical MLB outcomes."
        )

    record = player_data.loc[
        player_data["season"] == selected_season
    ].iloc[0]

    st.markdown(
        """
        <div class="site-nav">
            <span class="site-brand">CALLUP</span>
            <span class="site-nav-label">BASEBALL PLAYER ANALYTICS</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="breadcrumb">PLAYERS / PLAYER PROFILE</div>',
        unsafe_allow_html=True,
    )

    safe_name = escape(str(record["name"]))
    safe_season = escape(str(selected_season))
    safe_id = escape(str(player_id))

    st.markdown(
        f"""
        <div class="player-header">
            <div class="player-name">{safe_name}</div>
            <div class="player-meta">
                Triple-A &nbsp; | &nbsp;
                {safe_season} Season &nbsp; | &nbsp;
                Player ID: {safe_id}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    overview, hitting, trends, mlb = st.tabs(
        [
            "Overview",
            "Hitting Statistics",
            "Season Trends",
            "MLB Outcomes",
        ]
    )

    with overview:
        st.subheader("Season Overview")
        st.markdown(
            '<div class="section-intro">Selected season batting totals</div>',
            unsafe_allow_html=True,
        )

        show_metrics(
            STAT_GROUPS["Triple-A Hitting Statistics"],
            record,
        )

        st.divider()
        st.subheader("Hitting Rates")

        show_metrics(
            STAT_GROUPS["Triple-A Hitting Rates"],
            record,
        )

        st.divider()
        st.subheader("Season Statistics")

        show_stats_table(
            player_data,
            "Triple-A Hitting Statistics",
        )

    with hitting:
        st.subheader("Triple-A Batting Statistics")
        show_stats_table(
            player_data,
            "Triple-A Hitting Statistics",
        )

        st.subheader("Hitting Rates")
        show_stats_table(
            player_data,
            "Triple-A Hitting Rates",
        )

        st.subheader("Observed Pitch Data")
        show_stats_table(
            player_data,
            "Triple-A Observed Data",
        )

    with trends:
        st.subheader("Season-by-Season Performance")
        st.markdown(
            '<div class="section-intro">'
            'Compare available statistics across recorded seasons.'
            '</div>',
            unsafe_allow_html=True,
        )
        show_season_trends(player_data)

    with mlb:
        st.subheader("Historical MLB Outcomes")
        show_metrics(
            STAT_GROUPS["Historical MLB Outcomes"],
            record,
        )

        st.subheader("MLB Outcome History")
        show_stats_table(
            player_data,
            "Historical MLB Outcomes",
        )

        st.divider()
        st.subheader("MLB Performance Projection")
        st.info(
            "Predictions are not yet available. "
            "This section will be connected to the future prediction model."
        )

        st.markdown(
            '<div class="data-note">'
            'Historical MLB outcomes are observed results, '
            'not model-generated predictions.'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="site-footer">'
        'CALLUP | Baseball Analytics Research Project'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
