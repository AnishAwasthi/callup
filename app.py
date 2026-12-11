"""CallUp scouting and pitch research dashboard."""

import os
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from callup.player_summary import (
    facts_for_player,
    input_data_version,
    load_prediction_tables,
    load_report,
)
from callup.summary_panel import UNAVAILABLE, render_summary
from dashboard_analytics import (
    DEFAULT_DATA_PATH,
    DEFAULT_FEATURES_PATH,
    SETTINGS,
    SHORT,
    STAT_GROUPS,
    data_paths,
    fmt,
    format_stat,
    load_data,
    numeric_options,
    percentiles,
    qualified,
    ranked,
)
from dashboard_predictions import prediction_data, show_predictions
from dashboard_theme import COLORS, TEAL, hero, masthead, strip, theme
from mlb_players import show_mlb_players
from pitch_intelligence import show_pitch_intelligence


@st.cache_data(show_spinner=False)
def cached_data(signature):
    return load_data()


def data_signature():
    paths = [
        Path(os.getenv("CALLUP_DATA_PATH", str(DEFAULT_DATA_PATH))),
        Path(os.getenv("CALLUP_FEATURES_PATH", str(DEFAULT_FEATURES_PATH))),
    ]
    return tuple((str(p), p.stat().st_mtime_ns if p.is_file() else None) for p in paths) + (
        ("override", "CALLUP_DATA_PATH" in os.environ),
    )


def summary_paths():
    """Saved summaries and #4's saved model run, as generate_player_reports.py writes them."""
    return (
        Path(os.getenv("CALLUP_REPORTS_PATH", "data/processed/player_reports")),
        Path(os.getenv("CALLUP_PREDICTIONS_PATH", "data/processed/predictions.csv")),
        Path(os.getenv("CALLUP_METRICS_PATH", "data/processed/model_metrics.json")),
    )


@st.cache_data(show_spinner=False)
def cached_summary_inputs(signature):
    _, predictions, metrics = summary_paths()
    return (*load_prediction_tables(predictions, metrics), input_data_version(data_paths()))


def player_summary(df, player_id, season):
    """Saved Hugging Face summary for this player-season; never runs a language model."""
    report_dir, predictions_path, metrics_path = summary_paths()
    files = [*data_paths(), predictions_path, metrics_path]
    signature = tuple((str(p), p.stat().st_mtime_ns if p.is_file() else None) for p in files)
    predictions, metrics, data_version = cached_summary_inputs(signature)
    try:
        facts = facts_for_player(
            df,
            player_id,
            season,
            predictions=predictions,
            metrics=metrics,
            data_version=data_version,
        )
    except (KeyError, ValueError) as error:
        with st.container(border=True):
            st.subheader("Player summary")
            st.info(UNAVAILABLE["invalid"])
            st.caption(str(error))
        return
    render_summary(st, load_report(report_dir, player_id, season, facts))


def table(frame, keys, names=None):
    keys = [k for k in keys if k in frame]
    out = frame[keys].copy()
    configs = {}
    for k in keys:
        if k in SETTINGS:
            meta = SETTINGS[k]
            unit = meta.get("unit")
            d = meta.get("decimals", 0)
            if unit == "boolean":
                out[k] = out[k].map(lambda v, meta=meta: format_stat(v, meta))
                configs[k] = st.column_config.TextColumn(meta["label"])
            else:
                if unit == "percentage":
                    out[k] = out[k] * 100
                pattern = f"%.{d}f%%" if unit == "percentage" else f"%.{d}f"
                configs[k] = st.column_config.NumberColumn(
                    SHORT.get(k, meta["label"]),
                    format=pattern,
                    help=meta.get("description") or meta["label"],
                )
        elif k == "y_pred":
            configs[k] = st.column_config.NumberColumn("Predicted MLB wOBA", format="%.3f")
        else:
            configs[k] = st.column_config.Column(
                (names or {}).get(
                    k,
                    {"name": "Player", "season": "AAA season", "outcome_year": "MLB year"}.get(
                        k, k
                    ),
                )
            )
    st.dataframe(out, column_config=configs, hide_index=True, width="stretch")


def stat_table(record, group):
    rows = [
        {"Statistic": m["label"], "Value": fmt(record, k), "Definition": m.get("description", "")}
        for k, m in STAT_GROUPS[group].items()
        if k in record
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows)[["Statistic", "Value"]], hide_index=True, width="stretch")
        definitions = [row for row in rows if row["Definition"]]
        if definitions:
            with st.expander("Statistic definitions"):
                for row in definitions:
                    st.markdown(f"**{row['Statistic']}** — {row['Definition']}")
    else:
        st.caption("No data for this category.")


def percentile_chart(record, peers):
    p = percentiles(record, peers)
    if p.empty:
        st.info("Not enough comparable observations.")
        return
    base = alt.Chart(p).encode(y=alt.Y("metric:N", sort=p.metric.tolist(), title=None))
    bar = base.mark_bar(size=16, cornerRadiusEnd=2).encode(
        x=alt.X("percentile:Q", scale=alt.Scale(domain=[0, 100]), title="Cohort percentile"),
        color=alt.condition("datum.percentile >= 50", alt.value(TEAL), alt.value("#a87969")),
        tooltip=["metric", "value", "median", "n", alt.Tooltip("percentile", format=".1f")],
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [50]}))
        .mark_rule(color="#8493a0", strokeDash=[3, 3])
        .encode(x="x:Q")
    )
    st.altair_chart((bar + rule).properties(height=30 * len(p) + 35), width="stretch")
    st.caption(
        "Midrank percentiles against qualifying same-season study hitters; lower K% is favorable. HR totals depend on playing time. Dashed line = 50th percentile."
    )


def profile(df, pred):
    st.title("Player Profiles")
    roster = df[["name", "player_id"]].drop_duplicates("player_id").sort_values("name")
    choices = {f"{r.name} · {r.player_id}": r.player_id for r in roster.itertuples()}
    a, b = st.columns([3, 1])
    preferred = st.session_state.get("active_player")
    labels = list(choices)
    default = next((i for i, k in enumerate(labels) if choices[k] == preferred), 0)
    name = a.selectbox("Find a hitter", labels, index=default, key="profile_player")
    st.session_state.active_player = choices[name]
    history = df.loc[df.player_id.eq(choices[name])]
    season = b.selectbox(
        "AAA season", sorted(history.season.unique(), reverse=True), key="profile_season"
    )
    r = history.loc[history.season.eq(season)].iloc[0]
    st.markdown(
        f'<div class="cu-player"><div class="cu-kicker">Triple-A scouting report / {escape(str(season))}</div><h1>{escape(str(r["name"]))}</h1><div>Player ID {escape(str(r.player_id))} · Subsequent MLB season {escape(str(r.get("outcome_year", "—")))}</div></div>',
        unsafe_allow_html=True,
    )
    strip(
        [
            (SHORT.get(k, k), fmt(r, k))
            for k in ["aaa_pa", "batting_avg", "aaa_hr", "bb_pct", "k_pct", "ev_mean"]
        ]
    )
    st.button(
        "Explore this hitter’s pitch locations",
        on_click=open_pitch,
        args=(r.player_id, season),
        key="profile_pitch",
    )
    tabs = st.tabs(["Scouting report", "Statistics", "Season history", "MLB outcomes"])
    with tabs[0]:
        player_summary(df, r.player_id, season)
        left, right = st.columns([1.2, 1])
        with left:
            st.subheader("Relative performance")
            minimum = st.number_input(
                "Benchmark minimum AAA PA", 0, value=100, step=25, key="profile_pa"
            )
            peers = qualified(df, season, minimum)
            st.caption(f"{len(peers):,} benchmark player-seasons")
            if pd.notna(r.get("aaa_pa")) and r.aaa_pa < minimum:
                st.caption("Selected hitter is below the benchmark qualification threshold.")
            percentile_chart(r, peers)
        with right:
            st.subheader("Plate discipline")
            stat_table(r, "Triple-A Hitting Rates")
            st.subheader("Contact quality")
            stat_table(r, "Triple-A Batted Balls")
    with tabs[1]:
        for g in STAT_GROUPS:
            if g != "Historical MLB Outcomes":
                st.subheader(g)
                stat_table(r, g)
    with tabs[2]:
        table(
            history.sort_values("season"),
            [
                "season",
                "aaa_pa",
                "batting_avg",
                "aaa_hr",
                "k_pct",
                "bb_pct",
                "contact_rate",
                "hard_hit_rate",
                "ev_mean",
            ],
        )
        opts = numeric_options(history)
        if len(history) > 1 and opts:
            metric = st.selectbox(
                "Trend statistic", list(opts), format_func=lambda k: opts[k]["label"]
            )
            trend = history[["season", metric]].dropna().copy()
            if opts[metric]["unit"] == "percentage":
                trend[metric] *= 100
            st.altair_chart(
                alt.Chart(trend)
                .mark_line(point=True, color=TEAL)
                .encode(
                    x=alt.X("season:O", title="AAA season"),
                    y=alt.Y(
                        f"{metric}:Q", title=opts[metric]["label"], scale=alt.Scale(zero=False)
                    ),
                    tooltip=["season", metric],
                )
                .properties(height=270),
                width="stretch",
            )
        else:
            st.caption("At least two recorded seasons are needed for a trend.")
    with tabs[3]:
        st.subheader("Observed MLB results")
        stat_table(r, "Historical MLB Outcomes")
        st.caption(
            f"Outcome status: {r.get('outcome_status', 'Unavailable')} · Missing wOBA is not zero performance."
        )
        table(history, ["season", "outcome_year", "reached_mlb", "mlb_pa", "mlb_woba"])
        st.subheader("Model outputs")
        if pred is not None:
            matched = pred.loc[pred.player_id.eq(r.player_id) & pred.season.eq(season)]
            if not matched.empty:
                st.dataframe(
                    matched[["model", "split", "y_pred"]], hide_index=True, width="stretch"
                )
            else:
                st.info("No exported prediction for this player-season.")
        else:
            st.info("No team model export connected.")


def leaderboard(df, pred):
    st.title("Player Rankings")
    st.caption("Rank observed Triple-A performance or separately inspect exported model results.")
    mode = st.radio(
        "Ranking source", ["Observed AAA statistics", "Exported MLB predictions"], horizontal=True
    )
    a, b, c = st.columns(3)
    season = a.selectbox("AAA season", sorted(df.season.unique(), reverse=True), key="rank_season")
    st.session_state.setdefault("rank_pa", 100)
    minpa = b.number_input("Minimum AAA PA", 0, step=25, key="rank_pa")
    cohort = qualified(df, season, minpa)
    if mode == "Exported MLB predictions":
        if pred is None:
            st.info("Connect a team model export to rank predictions.")
            return
        model = c.selectbox("Model", sorted(pred.model.unique()), key="rank_model")
        sub = pred.loc[
            pred.model.eq(model) & pred.season.eq(season) & pred.player_id.isin(cohort.player_id)
        ]
        if sub.empty:
            st.info(
                "No exported predictions match this season and minimum PA. Try 2024 or lower the PA threshold."
            )
            return
        split = st.selectbox("Split", sorted(sub.split.unique()), key="rank_split")
        sub = sub.loc[sub.split.eq(split)]
        ranking = ranked(sub, "y_pred")
        cols = ["Rank", "name", "season", "y_pred", "mlb_woba"]
        st.caption(
            "Retrospective model estimates for exported player-seasons only, not a ranking of all prospects or a promotion probability. The current team export covers eligible held-out outcomes; independent validation is pending."
        )
    else:
        opts = numeric_options(cohort)
        if not opts:
            st.info(
                "No qualifying records. Lower the minimum AAA plate appearances or select another season."
            )
            return
        metric = c.selectbox(
            "Rank by",
            list(opts),
            index=list(opts).index("hard_hit_rate") if "hard_hit_rate" in opts else 0,
            format_func=lambda k: opts[k]["label"],
        )
        direction = st.radio(
            "Sort direction",
            ["Highest first", "Lowest first"],
            index=1 if metric == "k_pct" else 0,
            horizontal=True,
        )
        ranking = ranked(cohort, metric, direction == "Lowest first")
        cols = list(
            dict.fromkeys(
                [
                    "Rank",
                    "name",
                    "season",
                    "aaa_pa",
                    metric,
                    "batting_avg",
                    "aaa_hr",
                    "k_pct",
                    "bb_pct",
                    "contact_rate",
                    "hard_hit_rate",
                    "ev_mean",
                ]
            )
        )
    query = st.text_input("Filter by player name or ID", placeholder="Search…")
    if query:
        ranking = ranking.loc[
            ranking.name.astype(str).str.contains(query, case=False, regex=False)
            | ranking.player_id.astype(str).str.contains(query, regex=False)
        ]
    st.caption(
        f"{len(ranking):,} matching rows; ranks retained from the qualified group before search."
    )
    if ranking.empty:
        st.info(
            "No matching players. Check the spelling, choose another season, or lower the minimum AAA plate appearances."
        )
        return
    table(ranking, cols, {"y_pred": "Predicted MLB wOBA"})
    st.download_button(
        "Export ranking CSV",
        ranking[[k for k in cols if k in ranking]].to_csv(index=False),
        f"callup_ranking_{season}.csv",
    )


def compare(df, pred):
    st.title("Compare Players")
    st.caption("Compare up to four hitters in a common Triple-A season.")
    season = st.selectbox(
        "AAA season", sorted(df.season.unique(), reverse=True), key="compare_season"
    )
    peers = df.loc[df.season.eq(season)].sort_values("name")
    opts = {f"{r.name} · {r.player_id}": r.player_id for r in peers.itertuples()}
    picked = st.multiselect(
        "Hitters", list(opts), default=list(opts)[:2], max_selections=4, key=f"compare_{season}"
    )
    if len(picked) < 2:
        st.info("Select at least two hitters.")
        return
    data = peers.set_index("player_id").loc[[opts[k] for k in picked]].reset_index()
    keys = [
        "aaa_pa",
        "batting_avg",
        "aaa_hr",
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
    rows = [
        {
            "Statistic": SETTINGS[k]["label"],
            **{label: fmt(r, k) for label, (_, r) in zip(picked, data.iterrows(), strict=False)},
        }
        for k in keys
        if k in data
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("Rate comparison")
    long = []
    for label, (_, r) in zip(picked, data.iterrows(), strict=False):
        for k in ["k_pct", "bb_pct", "swing_rate", "contact_rate", "hard_hit_rate"]:
            if pd.notna(r.get(k)):
                long.append({"Player": label, "Metric": SHORT[k], "Rate": r[k] * 100})
    if long:
        st.altair_chart(
            alt.Chart(pd.DataFrame(long))
            .mark_bar()
            .encode(
                x=alt.X("Metric:N", title=None),
                xOffset="Player:N",
                y=alt.Y("Rate:Q", title="Percent", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Player:N", scale=alt.Scale(domain=picked, range=COLORS[: len(picked)])
                ),
                tooltip=["Player", "Metric", alt.Tooltip("Rate", format=".1f")],
            )
            .properties(height=320),
            width="stretch",
        )
    st.subheader("Model comparison")
    if pred is not None:
        matched = pred.loc[pred.player_id.isin(data.player_id) & pred.season.eq(season)]
        if not matched.empty:
            st.dataframe(
                matched[["name", "model", "split", "y_pred"]], hide_index=True, width="stretch"
            )
        else:
            st.caption("No matching exported predictions.")
    else:
        st.caption("No team model export connected. See Model & Methodology.")


def research(df):
    st.title("Research & data")
    strip(
        [
            ("PLAYER-SEASONS", f"{len(df):,}"),
            ("UNIQUE HITTERS", f"{df.player_id.nunique():,}"),
            ("AAA SEASONS", str(df.season.nunique())),
        ]
    )
    st.subheader("Pitching environment · AAA vs MLB")
    path = Path("data/processed/aaa_mlb_pitch_comparison.csv")
    if path.is_file():
        p = pd.read_csv(path)
        if {
            "year",
            "pitch_type",
            "avg_speed_AAA",
            "avg_speed_MLB",
            "avg_spin_AAA",
            "avg_spin_MLB",
        }.issubset(p):
            year = st.selectbox("Research season", sorted(p.year.unique(), reverse=True))
            stat = st.radio(
                "Measure",
                ["avg_speed", "avg_spin"],
                format_func=lambda k: "Velocity (mph)" if k == "avg_speed" else "Spin (rpm)",
                horizontal=True,
            )
            sub = p.loc[p.year.eq(year)].dropna(subset=[f"{stat}_AAA", f"{stat}_MLB"]).copy()
            n = st.number_input("Minimum measured pitches per level", 0, value=100, step=50)
            count = "speed_count" if stat == "avg_speed" else "spin_count"
            if {f"{count}_AAA", f"{count}_MLB"}.issubset(sub):
                sub = sub.loc[sub[f"{count}_AAA"].ge(n) & sub[f"{count}_MLB"].ge(n)]
            else:
                st.caption("Measurement counts unavailable; threshold not applied.")
            sub["MLB minus AAA"] = sub[f"{stat}_MLB"] - sub[f"{stat}_AAA"]
            if not sub.empty:
                st.altair_chart(
                    alt.Chart(sub)
                    .mark_bar()
                    .encode(
                        y=alt.Y("pitch_type:N", sort="-x", title="Pitch type"),
                        x=alt.X("MLB minus AAA:Q", title="Difference in measured averages"),
                        color=alt.condition(
                            'datum["MLB minus AAA"] >= 0', alt.value(TEAL), alt.value("#ac5146")
                        ),
                        tooltip=["pitch_type", f"{stat}_AAA", f"{stat}_MLB", "MLB minus AAA"],
                    )
                    .properties(height=300),
                    width="stretch",
                )
                st.dataframe(
                    sub[["pitch_type", f"{stat}_AAA", f"{stat}_MLB", "MLB minus AAA"]],
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Descriptive differences from the existing pitch comparison analysis; not significance tests."
                )
            else:
                st.info("No pitch types qualify.")
        else:
            st.warning("Pitch comparison file has an unexpected schema.")
    else:
        st.info("Generate the team pitch comparison CSV using scripts/pitch_comparison.py.")
    st.subheader("Measurement coverage by season")
    rows = []
    for season, part in df.groupby("season"):
        row = {"Season": season, "Player-seasons": len(part)}
        for k, label in [("n_ev", "Exit velocity"), ("n_la", "Launch angle")]:
            if {k, "n_bbe"}.issubset(part):
                valid = part[[k, "n_bbe"]].dropna()
                total = valid.n_bbe.sum()
                row[label] = f"{valid[k].sum() / total:.1%}" if total > 0 else "—"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("Methodology")
    st.write(
        "The approved study cohort links AAA player-seasons to subsequent MLB outcomes. Rates and batted-ball statistics use the group’s combined feature definitions. Percentiles refer to the selected study cohort, not the entire league. MLB outcomes and exported model results are displayed separately."
    )
    with st.expander("Statistical definitions"):
        st.dataframe(
            pd.DataFrame(
                [
                    {"Statistic": v["label"], "Definition": v.get("description", "")}
                    for v in SETTINGS.values()
                ]
            ),
            hide_index=True,
            width="stretch",
        )


PAGES = [
    "Home",
    "Player Rankings",
    "Player Profiles",
    "MLB Players",
    "Compare Players",
    "Pitch Intelligence",
    "Model & Methodology",
]


def open_pitch(player, season):
    st.session_state.pitch_target = (int(player), int(season))
    navigate("Pitch Intelligence")


def navigate(page, player=None):
    st.session_state.site_page = page
    if player is not None:
        st.session_state.active_player = player
        st.session_state.pop("profile_player", None)
        st.session_state.pop("profile_season", None)
        for k in ("profile_player", "profile_season"):
            st.session_state.get("saved_filters", {}).pop(k, None)


def home(df, pred):
    hero()
    st.button("Look up an MLB player", on_click=navigate, args=("MLB Players",))
    roster = df[["name", "player_id"]].drop_duplicates("player_id").sort_values("name")
    options = {f"{r.name} · {r.player_id}": r.player_id for r in roster.itertuples()}
    a, b = st.columns([4, 1], vertical_alignment="bottom")
    choice = a.selectbox(
        "Search the player database",
        list(options),
        index=None,
        placeholder="Enter a player name or ID",
        key="home_search",
    )
    b.button(
        "View profile",
        disabled=choice is None,
        type="primary",
        width="stretch",
        on_click=navigate,
        args=("Player Profiles", options.get(choice)),
    )
    strip(
        [
            ("Player-seasons", f"{len(df):,}"),
            ("Unique hitters", f"{df.player_id.nunique():,}"),
            ("AAA seasons", str(df.season.nunique())),
            ("Model export", "Connected" if pred is not None else "Not connected"),
        ]
    )
    st.header("Around the study cohort")
    season = st.selectbox(
        "Featured season", sorted(df.season.unique(), reverse=True), key="home_season"
    )
    cohort = qualified(df, season, 100)
    st.caption("Observed Triple-A leaders · minimum 100 PA · study cohort only")
    for col, (key, label) in zip(
        st.columns(3),
        [
            ("batting_avg", "Batting average"),
            ("aaa_hr", "Home runs"),
            ("ev_mean", "Average exit velocity"),
        ],
        strict=False,
    ):
        with col:
            st.subheader(label)
            if key not in cohort or not cohort[key].notna().any():
                st.caption("No qualifying data")
                continue
            for r in ranked(cohort, key).head(3).itertuples(index=False):
                x, y = st.columns([3, 1])
                x.button(
                    str(r.name),
                    key=f"home_{key}_{r.player_id}",
                    width="stretch",
                    on_click=navigate,
                    args=("Player Profiles", r.player_id),
                )
                y.markdown(f"**{format_stat(getattr(r, key), SETTINGS[key])}**")
    st.divider()
    st.header("Explore the transition")
    for col, title, copy, page in zip(
        st.columns(3),
        ["Find standout hitters", "Study the strike zone", "Compare scouting profiles"],
        [
            "Sort and qualify players using actual Triple-A statistics.",
            "See how pitch locations and outcomes change between levels.",
            "Put up to four players side by side.",
        ],
        ["Player Rankings", "Pitch Intelligence", "Compare Players"],
        strict=False,
    ):
        with col:
            st.subheader(title)
            st.write(copy)
            st.button(
                "Explore " + page,
                key=f"home_link_{page}",
                on_click=navigate,
                args=(page,),
                width="stretch",
            )


def main():
    st.set_page_config(
        page_title="CallUp | Baseball development & analytics",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    theme()
    for key in st.session_state.get("saved_filters", {}):
        if key not in st.session_state:
            st.session_state[key] = st.session_state.saved_filters[key]
    if "site_page" not in st.session_state:
        st.session_state.site_page = "Home"
    page = st.session_state.site_page
    masthead(page)
    # Native buttons avoid hidden navigation, custom JS, and iframe routing.
    for col, label in zip(st.columns([0.8, 1.25, 1.25, 1.15, 1.25, 1.5, 1.65]), PAGES, strict=False):
        col.button(
            label,
            key=f"nav_{label}",
            type="primary" if page == label else "secondary",
            width="stretch",
            on_click=navigate,
            args=(label,),
        )
    if page == "MLB Players":
        show_mlb_players()
        st.button("Return to Home", key="footer_home", on_click=navigate, args=("Home",))
        return
    try:
        df = cached_data(data_signature())
    except (OSError, ValueError, pd.errors.ParserError) as e:
        st.error(f"Cannot load player data: {e}")
        st.stop()
    if df.empty:
        st.warning("No player records available.")
        st.stop()
    if not Path(os.getenv("CALLUP_FEATURES_PATH", str(DEFAULT_FEATURES_PATH))).is_file():
        st.warning(
            "Combined features unavailable. Run python scripts/combine_features.py --rebuild for advanced statistics."
        )
    pred = prediction_data(df, show_upload=page == "Model & Methodology")
    if page == "Home":
        home(df, pred)
    elif page == "Player Profiles":
        profile(df, pred)
    elif page == "Pitch Intelligence":
        show_pitch_intelligence(df)
    elif page == "Player Rankings":
        leaderboard(df, pred)
    elif page == "Compare Players":
        compare(df, pred)
    else:
        st.title("Model & Methodology")
        st.write(
            "CallUp studies subsequent-season MLB weighted on-base average (wOBA) using Triple-A hitter features. The team compares a training-average baseline with ridge regression. The dashboard reads exported results; it does not train or change the model."
        )
        st.caption(
            "The frozen research split uses 2023 training and 2024 testing seasons, excluding overlapping training players. Evaluation is conditional on available MLB outcomes; it is not a probability of promotion."
        )
        model_tab, research_tab = st.tabs(["Model results", "Pitch research & data"])
        with model_tab:
            show_predictions(pred)
        with research_tab:
            research(df)
    st.button("Return to Home", key="footer_home", on_click=navigate, args=("Home",))
    st.session_state.saved_filters = {
        k: st.session_state[k]
        for k in [
            "profile_player",
            "profile_season",
            "profile_pa",
            "rank_season",
            "rank_pa",
            "compare_season",
            "pitch_season",
            "pitch_player",
            "home_season",
        ]
        if k in st.session_state
    }
    st.markdown(
        '<div class="cu-footer"><strong>CALLUP</strong> · A baseball research project by the Pomona AI Club.<br>Independent student research. Not affiliated with or endorsed by MLB or Pomona College. Historical data and experimental model outputs.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
