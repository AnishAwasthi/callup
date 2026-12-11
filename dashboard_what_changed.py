"""A same-level comparison of two observed 50-PA stretches."""

from fractions import Fraction
from pathlib import Path

import pandas as pd
import streamlit as st

from callup.woba_audit import AB_EVENTS, HITS, KNOWN_EVENTS
from mlb_players import select_mlb_player
from pitch_intelligence import (
    CONTACT,
    HALF,
    NO_PITCH,
    SWING,
    pitch_name,
    read_pitches,
    valid_pitch_locations,
)

DEMO_PLAYER = 592450
DEMO_DATE = "2024-04-26"
DEMO_PATH = Path("data/shared/pitches/mlb_2024.csv.gz")
GAME_ORDER = Path("validation/references/what_changed_mlb_game_order.csv")
HITTER_COVERAGE = Path("validation/references/what_changed_mlb_coverage.csv")
PA_KEY = ["game_pk", "at_bat_number"]
WINDOW = 50
MIN_SAMPLE = 20
STRIKEOUTS = {"strikeout", "strikeout_double_play"}
FAMILIES = {
    "Fastball": {"FF", "FA", "SI", "FC", "FT"},
    "Breaking ball": {"SL", "ST", "CU", "KC", "SV", "CS"},
    "Offspeed": {"CH", "FS", "FO", "SC", "KN", "EP"},
}
PITCH_FAMILY = {code: family for family, codes in FAMILIES.items() for code in codes}
OTHER = "Other / unclassified"


PITCH_KEY = [*PA_KEY, "pitch_number"]
COMPLETED_EVENTS = KNOWN_EVENTS - {"truncated_pa"}
TAKES = {"ball", "blocked_ball", "called_strike", "hit_by_pitch", "pitchout", "intent_ball"}


def game_dates(pitches):
    dates = pd.to_datetime(pitches.game_date, format="%Y-%m-%d", errors="coerce")
    return dates.where(dates.dt.strftime("%Y-%m-%d").eq(pitches.game_date))


def validated_pas(pitches, cutoff=None):
    """Validate recorded PA and pitch keys before using them for rates or review."""
    dates = game_dates(pitches)
    if dates.isna().any():
        raise ValueError(f"{dates.isna().sum()} pitch rows have missing or invalid game dates.")
    if dates.dt.year.nunique() > 1 or any(
        pitches[column].nunique(dropna=False) > 1
        for column in ("batter", "season", "level")
        if column in pitches
    ):
        raise ValueError("A comparison requires one hitter, season, and competitive level.")

    rows = pitches.copy()
    for column in PITCH_KEY:
        values = pd.to_numeric(rows[column], errors="coerce")
        rows[column] = values.where(values.ge(1) & values.mod(1).eq(0))
    if rows[PA_KEY].isna().any(axis=1).any():
        raise ValueError(
            f"{rows[PA_KEY].isna().any(axis=1).sum()} pitch rows have missing or invalid PA identifiers."
        )
    if rows[["game_pk", "game_date"]].drop_duplicates().game_pk.duplicated().any():
        raise ValueError("A game ID has conflicting dates in the pitch snapshot.")
    if cutoff is not None:
        rows = rows.loc[dates.le(pd.Timestamp(cutoff))]
    ordered = rows.drop_duplicates()
    duplicates = len(rows) - len(ordered)

    # Any gap, conflicting duplicate, or unsequenced row makes the PA unsafe to use.
    sequence = ordered.groupby(PA_KEY).pitch_number.agg(["size", "count", "nunique", "min", "max"])
    complete_sequence = (
        sequence["size"].eq(sequence["count"])
        & sequence["size"].eq(sequence["nunique"])
        & sequence["min"].eq(1)
        & sequence["max"].eq(sequence["size"])
    )
    ordered = ordered.merge(sequence.loc[complete_sequence].index.to_frame(index=False), on=PA_KEY)
    ordered = ordered.sort_values("pitch_number")
    terminals = ordered.drop_duplicates(PA_KEY, keep="last")
    event_counts = ordered.loc[ordered.events.notna()].groupby(PA_KEY).size()
    terminals = terminals.merge(event_counts.rename("event_count"), on=PA_KEY, how="left")
    terminal = terminals.loc[terminals.events.isin(COMPLETED_EVENTS) & terminals.event_count.eq(1)]

    coverage = {"excluded_pa": len(sequence) - len(terminal), "duplicate_rows": duplicates}
    return terminal, ordered, rows[["game_date", "game_pk"]].drop_duplicates(), coverage


def prepare_pas(pitches, cutoff=None):
    terminal, ordered, games, coverage = validated_pas(pitches, cutoff)
    game_key = ["game_date", "game_pk"]
    same_day = games.loc[games.duplicated("game_date", keep=False)]
    if not same_day.empty:
        schedule = pd.read_csv(GAME_ORDER, usecols=[*game_key, "game_number"])
        same_day = same_day.merge(schedule, on=game_key, how="left", validate="one_to_one")
        if (
            not same_day.game_number.isin([1, 2]).all()
            or same_day.duplicated(["game_date", "game_number"]).any()
        ):
            raise ValueError("The schedule is missing a verified order for games on the same date.")
        terminal = terminal.merge(same_day, on=game_key, how="left", validate="many_to_one")
        terminal["game_number"] = terminal.game_number.fillna(1).astype(int)
    else:
        terminal = terminal.assign(game_number=1)
    return terminal.sort_values(["game_date", "game_number", *PA_KEY]), ordered, coverage


def completed_pas(pitches):
    return prepare_pas(pitches)[0]


def compare_stretches(pitches, cutoff):
    eligible, ordered, coverage = prepare_pas(pitches, cutoff)
    if len(eligible) < 2 * WINDOW:
        return len(eligible), [], coverage
    recent = eligible.tail(2 * WINDOW)
    return (
        len(eligible),
        [
            (label, pas, pitch_stats(ordered.merge(pas[PA_KEY], on=PA_KEY, validate="many_to_one")))
            for label, pas in zip(
                ("Prior", "Recent"), (recent.head(WINDOW), recent.tail(WINDOW)), strict=True
            )
        ],
        coverage,
    )


def pitch_stats(rows):
    """Separate pitch evidence, swing classification, and tracked location."""
    pitches = rows.reset_index(drop=True).copy()
    pitches["family"] = pitches.pitch_type.map(PITCH_FAMILY).fillna(OTHER)
    pitches["swing"] = pitches.description.isin(SWING)
    pitches["miss"] = pitches.swing & ~pitches.description.isin(CONTACT)
    pitches["response_known"] = pitches.swing | pitches.description.isin(TAKES)
    pitches["actual"] = ~pitches.description.isin(NO_PITCH) & (
        pitches.response_known | pitches.pitch_type.notna()
    )
    located = valid_pitch_locations(pitches.loc[pitches.actual])
    # A pitch center exactly on any of the four edges is inside this rectangle.
    outside = located.plate_x.abs().gt(HALF) | ~located.plate_z.between(
        located.sz_bot, located.sz_top
    )
    pitches["located"] = pitches.index.isin(located.index)
    pitches["outside"] = pitches.index.isin(located.index[outside])
    return pitches


def family_rates(pitches, family):
    actual = pitches.loc[pitches.actual]
    group = actual.loc[actual.family.eq(family)]
    outside = group.loc[group.outside]
    chase_opportunities = outside.loc[outside.response_known]
    return {
        "Pitch share": (len(group), len(actual)),
        "Outside zone": (len(outside), int(group.located.sum())),
        "Chase rate": (int(chase_opportunities.swing.sum()), len(chase_opportunities)),
        "Miss rate": (int(group.miss.sum()), int(group.swing.sum())),
    }


def pitch_coverage(pitches):
    actual = pitches.loc[pitches.actual]
    return {
        "Identifiable pitch rows / non-automatic rows": (
            len(actual),
            int((~pitches.description.isin(NO_PITCH)).sum()),
        ),
        "Known pitch family / identifiable pitches": (
            int(actual.family.ne(OTHER).sum()),
            len(actual),
        ),
        "Known swing result / identifiable pitches": (
            int(actual.response_known.sum()),
            len(actual),
        ),
        "Valid location / identifiable pitches": (int(actual.located.sum()), len(actual)),
    }


def counted_rate(counts, decimals=1, *, flag_sparse=False):
    numerator, denominator = counts
    value = f"{numerator / denominator:.{decimals}%}" if denominator else "—"
    sparse = " · sparse" if flag_sparse and 0 < denominator < MIN_SAMPLE else ""
    return f"{value} ({numerator}/{denominator}){sparse}"


def batting_summary(label, pas):
    hits = int(pas.events.isin(HITS).sum())
    at_bats = int(pas.events.isin(AB_EVENTS).sum())
    return {
        "Stretch": label,
        "Dates": f"{pas.game_date.iloc[0]} to {pas.game_date.iloc[-1]}",
        "Completed PA": len(pas),
        "Batting average": f"{hits / at_bats:.3f} ({hits}/{at_bats})" if at_bats else "— (0 AB)",
        "Strikeout rate": counted_rate((int(pas.events.isin(STRIKEOUTS).sum()), len(pas))),
    }


def biggest_change(rates, metrics):
    changes = []
    for family in FAMILIES:
        for metric, threshold in metrics.items():
            (before, n_before), (after, n_after) = rates[family][metric]
            if min(n_before, n_after) >= MIN_SAMPLE:
                delta = Fraction(after, n_after) - Fraction(before, n_before)
                if abs(delta) >= Fraction(threshold, 100):
                    changes.append((abs(delta), family, metric))
    return max(changes, default=None)


def takeaway(rates, *, incomplete=False):
    mix = biggest_change(rates, {"Pitch share": 5})
    response = biggest_change(rates, {"Chase rate": 10, "Miss rate": 10})
    findings = []
    if response and not mix and not incomplete:
        findings.append(
            "Pitchers used a similar mix. The share of each tracked family shifted by less than five percentage points."
        )
    for change in (mix, response):
        if change:
            _, family, metric = change
            before, after = rates[family][metric]
            findings.append(
                f"{family} {metric.lower()} went from {counted_rate(before)} to {counted_rate(after)}."
            )
    if not findings:
        findings.append(
            "The recorded pitch mix and swing results give no clear explanation for this stretch."
        )
    if any(
        min(prior[1], recent[1]) < MIN_SAMPLE
        for family in FAMILIES
        for metric in ("Chase rate", "Miss rate")
        for prior, recent in [rates[family][metric]]
    ):
        findings.append("Some pitch families had too few chances for a stable response comparison.")
    if incomplete:
        findings.append(
            "Some records have missing pitch information. This comparison describes the available observations."
        )
    return " ".join(findings), (response or mix or (None, "Breaking ball", None))[1]


def show_review(stretches, family):
    st.subheader("Plate appearances to review")
    st.caption(
        f"One example per stretch with a {family.lower()} when available. "
        "The first two examples prioritize misses. A third shows a recent hit on that pitch family when available."
    )
    reviews = []
    for label, pas, pitches in stretches:
        focus = pitches.loc[pitches.actual & pitches.family.eq(family)]
        examples = pas.merge(
            focus.groupby(PA_KEY).miss.sum().rename("misses"), on=PA_KEY, how="left"
        )
        examples["strikeout"] = examples.events.isin(STRIKEOUTS)
        example = examples.sort_values(
            ["misses", "strikeout", "game_date", "game_number", *PA_KEY], ascending=False
        ).iloc[0]
        reviews.append((label, example, pitches))
    _, recent, recent_pitches = stretches[-1]
    recent_example = reviews[-1][1]
    hits = recent.loc[
        recent.events.isin(HITS)
        & recent.pitch_type.map(PITCH_FAMILY).eq(family)
        & ~(
            recent.game_pk.eq(recent_example.game_pk)
            & recent.at_bat_number.eq(recent_example.at_bat_number)
        )
    ]
    if not hits.empty:
        reviews.append(("Recent hit", hits.iloc[-1], recent_pitches))
    for label, example, pitches in reviews:
        sequence = pitches.loc[
            pitches.game_pk.eq(example.game_pk) & pitches.at_bat_number.eq(example.at_bat_number)
        ].sort_values("pitch_number")
        outcome = example.events.replace("_", " ").capitalize()
        with st.expander(
            f"{label} · {example.game_date} · {outcome} · Game {example.game_pk}, PA {example.at_bat_number}"
        ):
            st.table(
                pd.DataFrame(
                    {
                        "Pitch": sequence.pitch_number,
                        "Type": sequence.pitch_type.map(
                            lambda code: pitch_name(code) if pd.notna(code) else "—"
                        ),
                        "Result": sequence.description.astype("string")
                        .str.replace("_", " ")
                        .str.capitalize()
                        .fillna("—"),
                    }
                ),
                hide_index=True,
                width="stretch",
            )


def show_what_changed():
    st.markdown(
        """<style>
        @media (max-width: 640px) {
            .st-key-what_changed_page table { table-layout: fixed; width: 100%; }
            .st-key-what_changed_page th, .st-key-what_changed_page td {
                white-space: normal; overflow-wrap: anywhere; padding: 0.35rem;
            }
        }
        </style>""",
        unsafe_allow_html=True,
    )
    st.title("What Changed?")
    try:
        hitters = pd.read_csv(HITTER_COVERAGE)
    except (OSError, ValueError) as exc:
        st.error(f"Could not read the MLB hitter coverage catalog. {exc}")
        return
    if hitters.empty:
        st.info("No hitters have 100 completed plate appearances in a shared MLB season.")
        return
    names = hitters.drop_duplicates("batter").set_index("batter")["name"].to_dict()
    player = select_mlb_player(names, key="what_changed_player", default=DEMO_PLAYER)
    seasons = sorted(hitters.loc[hitters.batter.eq(player), "season"].tolist(), reverse=True)
    season = st.selectbox(
        "MLB season",
        seasons,
        index=seasons.index(2024) if player == DEMO_PLAYER and 2024 in seasons else 0,
        key=f"what_changed_season_{player}",
    )
    name = names[player]
    path = DEMO_PATH if season == 2024 else DEMO_PATH.with_name(f"mlb_{season}.csv.gz")
    results = st.empty()
    try:
        with st.spinner(f"Reading {name}’s pitch records…"):
            rows = read_pitches(str(path), path.stat().st_mtime_ns, (player,), False)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(f"Could not read the shared MLB pitch snapshot. {exc}")
        return
    with results.container():
        show_hitter_comparison(rows, player, season, name)


def show_hitter_comparison(rows, player, season, name):
    st.caption(f"{name} · MLB · {season} shared Statcast snapshot")
    if rows.empty:
        st.info("The shared snapshot has no pitch records for this hitter.")
        return

    dates = game_dates(rows)
    if dates.isna().any():
        st.error(
            f"The snapshot has {dates.isna().sum()} pitch rows with missing or invalid game dates."
        )
        return
    start, end = dates.min().date(), dates.max().date()
    default = (
        min(max(pd.Timestamp(DEMO_DATE).date(), start), end)
        if (player, season) == (DEMO_PLAYER, 2024)
        else end
    )
    cutoff = st.date_input(
        "Compare through",
        value=default,
        min_value=start,
        max_value=end,
        key=f"what_changed_cutoff_{player}_{season}",
    )
    try:
        available, stretches, coverage = compare_stretches(rows, cutoff.isoformat())
    except (OSError, ValueError) as exc:
        st.error(f"Could not order the plate appearances. {exc}")
        return
    if coverage["excluded_pa"] or coverage["duplicate_rows"]:
        st.warning(
            f"Excluded {coverage['excluded_pa']} incomplete or ambiguous PA through this date. "
            f"Removed {coverage['duplicate_rows']} identical pitch rows."
        )
    if not stretches:
        st.info(
            f"There are {available} completed plate appearances through this date. Choose a date with at least 100."
        )
        return

    st.subheader("Two stretches of 50 plate appearances")
    st.table(
        pd.DataFrame([batting_summary(label, pas) for label, pas, _ in stretches])
        .set_index("Stretch")
        .T.astype(str)
        .rename_axis("Measure")
        .reset_index(),
        hide_index=True,
        width="stretch",
    )
    st.caption("Dates can overlap when one stretch ends and the next starts on the same game day.")

    st.subheader(f"What pitchers threw and how {name} responded")
    rates = {
        family: [family_rates(pitches, family) for _, _, pitches in stretches]
        for family in (*FAMILIES, OTHER)
    }
    paired = {
        family: {metric: (before[metric], after[metric]) for metric in before}
        for family, (before, after) in rates.items()
    }
    st.table(
        pd.DataFrame(
            [
                {
                    "Pitch family": family,
                    "Measure": metric,
                    "Prior": counted_rate(before, flag_sparse=True),
                    "Recent": counted_rate(after, flag_sparse=True),
                }
                for family, metrics in paired.items()
                for metric, (before, after) in metrics.items()
                if metric != "Outside zone" and (family != OTHER or metric == "Pitch share")
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Pitch share uses identifiable recorded pitches, excluding automatic balls and strikes. "
        "Chase rate uses swings per located outside-zone pitch with a known swing result. "
        "Miss rate uses misses per swing, including swings without a recorded location. "
        "Rates with fewer than 20 chances are flagged as sparse. A dash indicates zero chances."
    )

    prior_coverage, recent_coverage = [pitch_coverage(pitches) for _, _, pitches in stretches]
    incomplete = coverage["excluded_pa"] > 0 or any(
        numerator < denominator or denominator == 0
        for counts in (prior_coverage, recent_coverage)
        for numerator, denominator in counts.values()
    )
    if incomplete:
        st.table(
            pd.DataFrame(
                [
                    {
                        "Pitch coverage": label,
                        "Prior": counted_rate(counts),
                        "Recent": counted_rate(recent_coverage[label]),
                    }
                    for label, counts in prior_coverage.items()
                ]
            ),
            hide_index=True,
        )
    summary, focus = takeaway(paired, incomplete=incomplete)
    st.subheader("Where pitchers worked")
    family = st.selectbox(
        "Pitch family for zone comparison",
        list(FAMILIES),
        index=list(FAMILIES).index(focus),
        key=f"what_changed_family_{player}_{season}_{cutoff}",
    )
    st.table(
        pd.DataFrame(
            [
                {
                    "Stretch": label,
                    "Outside zone / located": counted_rate(
                        paired[family]["Outside zone"][i], flag_sparse=True
                    ),
                    "Located / all in family": counted_rate(
                        (paired[family]["Outside zone"][i][1], paired[family]["Pitch share"][i][0])
                    ),
                }
                for i, (label, _, _) in enumerate(stretches)
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "The catcher-view rectangle uses the width of home plate and each pitch’s recorded top and bottom. The pitch center on an edge counts as inside."
    )

    st.subheader("What stands out")
    st.write(summary)
    st.caption(
        "The takeaway highlights differences of at least 5 percentage points in pitch share or "
        "10 in chase or miss rate with at least 20 chances per stretch. These are descriptive cutoffs. "
        "Timing, health, and other factors are outside what these records can establish."
    )
    show_review(stretches, focus)
