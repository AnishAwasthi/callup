"""Browse regular-season MLB hitting and pitching statistics."""

import json
from collections import Counter
from datetime import date
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

from callup.statsapi import BASE, SPORT_IDS, USER_AGENT

MLB = SPORT_IDS["MLB"]
HITTING = [
    ("gamesPlayed", "Games", "count"),
    ("plateAppearances", "Plate appearances", "count"),
    ("homeRuns", "Home runs", "count"),
    ("avg", "Batting average", "rate"),
    ("obp", "On-base percentage", "rate"),
    ("slg", "Slugging percentage", "rate"),
    ("ops", "OPS", "rate"),
]
PITCHING = [
    ("gamesPlayed", "Appearances", "count"),
    ("gamesStarted", "Starts", "count"),
    ("inningsPitched", "Innings pitched", "innings"),
    ("strikeOuts", "Strikeouts", "count"),
    ("era", "ERA", "decimal"),
    ("whip", "WHIP", "decimal"),
]


@st.cache_data(ttl=3600, max_entries=512, show_spinner=False)
def mlb_data(path, **params):
    request = Request(f"{BASE}/{path}?{urlencode(params)}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=8) as response:
        return json.load(response)


def season_totals(payload):
    """Use MLB's combined line when a player splits a season across teams."""
    totals = {}
    for block in payload.get("stats", []):
        group = block["group"]["displayName"]
        by_year = {}
        for row in block.get("splits", []):
            if row.get("sport", {}).get("id") == MLB:
                by_year.setdefault(int(row["season"]), []).append(row)
        totals[group] = {
            year: rows[0]["stat"]
            if len(rows) == 1
            else next((row["stat"] for row in rows if row.get("numTeams", 0) > 1), {})
            for year, rows in by_year.items()
        }
    return totals


def display_stat(value, style):
    if value is None or value in ("", "-", "-.--", ".---"):
        return "—"
    if style == "count":
        return f"{int(value):,}"
    if style == "rate":
        return f"{float(value):.3f}".removeprefix("0")
    return str(value)


def show_stat_group(history, season, group):
    rules = HITTING if group == "hitting" else PITCHING
    current = history.get(season, {})
    if not current:
        st.info(f"No full-season MLB {group} line is available for {season}.")
        return

    key, metric = ("ops", "OPS") if group == "hitting" else ("era", "ERA")
    benchmark = history.get(season - 1, {}).get(key)
    focus = display_stat(current.get(key), "rate" if group == "hitting" else "decimal")
    previous = display_stat(benchmark, "rate" if group == "hitting" else "decimal")
    workload = "plateAppearances" if group == "hitting" else "inningsPitched"
    amount = display_stat(current.get(workload), "count" if group == "hitting" else "innings")
    unit = "plate appearances" if group == "hitting" else "innings pitched"
    if focus != "—":
        st.subheader(f"{focus} {metric} in {season}")
        comparison = f", compared with {previous} in {season - 1}" if previous != "—" else ""
        context = f" over {amount} {unit}" if amount != "—" else ""
        st.write(f"{metric} was {focus}{context}{comparison}.")
    if group == "hitting":
        st.caption("OPS adds on-base percentage and slugging percentage.")
    else:
        st.caption(
            "ERA is earned runs allowed per nine innings. Innings ending in .1 or .2 count one or two outs."
        )

    st.table(
        pd.DataFrame(
            [(label, display_stat(current.get(stat), style)) for stat, label, style in rules],
            columns=["Statistic", str(season)],
        ).set_index("Statistic")
    )
    trend = pd.DataFrame(
        [(year, row.get(key)) for year, row in sorted(history.items())],
        columns=["Season", metric],
    )
    trend[metric] = pd.to_numeric(trend[metric], errors="coerce")
    trend = trend.dropna(subset=[metric])
    if len(trend) > 1:
        with st.expander(f"{metric} by season"):
            st.line_chart(trend, x="Season", y=metric)


def select_mlb_player(names, *, key, default=None, placeholder=None):
    """Search MLB IDs by name, disambiguating identical display names."""
    name_counts = Counter(names.values())
    ids = sorted(names, key=lambda pid: (names[pid], pid))
    return st.selectbox(
        "Search by player name",
        ids,
        index=ids.index(default) if default in names else None,
        format_func=lambda pid: (
            f"{names[pid]} ({pid})" if name_counts[names[pid]] > 1 else names[pid]
        ),
        placeholder=placeholder,
        key=key,
    )


def show_mlb_players():
    st.title("MLB Players")
    season = date.today().year
    roster_years = (season, season - 1) if date.today().month < 4 else (season,)
    st.caption("Search names across MLB teams and explore regular-season hitting and pitching.")
    try:
        with st.spinner("Loading the MLB player list…"):
            players = {
                player["id"]: player
                for year in reversed(roster_years)
                for player in mlb_data(f"sports/{MLB}/players", season=year).get("people", [])
                if player.get("active") and player.get("fullName")
            }
            teams = {
                team["id"]: team["name"]
                for team in mlb_data("teams", sportId=MLB, season=season).get("teams", [])
            }
    except (URLError, TimeoutError, ValueError):
        st.error("The MLB player list could not be reached. Try again in a moment.")
        return
    if not players:
        st.info("The MLB feed returned no active players.")
        return

    names = {
        player_id: f"{player['fullName']} · {teams.get(player.get('currentTeam', {}).get('id'), 'MLB')}"
        for player_id, player in players.items()
    }
    player_id = select_mlb_player(
        names, key="mlb_player", placeholder="Try Aaron Judge, Shohei Ohtani, or Juan Soto"
    )
    if player_id is None:
        return
    st.header(names[player_id])
    try:
        with st.spinner("Loading regular-season stats…"):
            history = season_totals(
                mlb_data(
                    f"people/{player_id}/stats",
                    stats="yearByYear",
                    group="hitting,pitching",
                    sportIds=MLB,
                    gameType="R",
                )
            )
    except (URLError, TimeoutError, ValueError):
        st.error("This player’s MLB statistics could not be reached. Try again in a moment.")
        return

    groups = [group for group in ("hitting", "pitching") if history.get(group)]
    years = sorted({year for group in groups for year in history[group]}, reverse=True)
    if not years:
        st.info("No regular-season MLB hitting or pitching stats are available for this player.")
        return
    selected = st.selectbox("MLB season", years, key=f"mlb_season_{player_id}")
    if len(groups) == 2:
        for group, tab in zip(groups, st.tabs(["Hitting", "Pitching"]), strict=True):
            with tab:
                show_stat_group(history[group], selected, group)
    else:
        show_stat_group(history[groups[0]], selected, groups[0])
    st.caption("Team shown by the search reflects the MLB roster feed.")
    st.markdown("[Official MLB player statistics](https://www.mlb.com/stats/)")
