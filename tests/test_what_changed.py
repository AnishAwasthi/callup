from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard_what_changed import (
    DEMO_DATE,
    DEMO_PATH,
    FAMILIES,
    batting_summary,
    compare_stretches,
    completed_pas,
    counted_rate,
    family_rates,
    pitch_stats,
    takeaway,
)
from pitch_intelligence import COLUMNS


@pytest.fixture(scope="module")
def judge():
    return pd.concat(
        [
            chunk.loc[chunk.batter.eq(592450)]
            for chunk in pd.read_csv(DEMO_PATH, usecols=COLUMNS, chunksize=150_000)
        ],
        ignore_index=True,
    )


def test_default_windows_and_inclusive_cutoff(judge):
    available, stretches, coverage = compare_stretches(
        judge.sample(frac=1, random_state=23), DEMO_DATE
    )
    assert available == 123
    assert coverage == {"excluded_pa": 0, "duplicate_rows": 0}
    (prior_label, prior, _), (recent_label, recent, _) = stretches
    assert list(
        prior[["game_pk", "at_bat_number"]].iloc[[0, -1]].itertuples(index=False, name=None)
    ) == [
        (747218, 72),
        (746648, 39),
    ]
    assert list(
        recent[["game_pk", "at_bat_number"]].iloc[[0, -1]].itertuples(index=False, name=None)
    ) == [
        (746648, 59),
        (746000, 77),
    ]
    assert batting_summary(prior_label, prior) == {
        "Stretch": "Prior",
        "Dates": "2024-04-01 to 2024-04-14",
        "Completed PA": 50,
        "Batting average": "0.243 (9/37)",
        "Strikeout rate": "16.0% (8/50)",
    }
    assert batting_summary(recent_label, recent) == {
        "Stretch": "Recent",
        "Dates": "2024-04-14 to 2024-04-26",
        "Completed PA": 50,
        "Batting average": "0.136 (6/44)",
        "Strikeout rate": "42.0% (21/50)",
    }
    assert not pd.concat([prior, recent]).duplicated(["game_pk", "at_bat_number"]).any()
    assert compare_stretches(judge, "2024-03-28") == (
        5,
        [],
        {"excluded_pa": 0, "duplicate_rows": 0},
    )
    assert compare_stretches(judge, "2024-04-25")[1][-1][1].game_date.iloc[-1] == "2024-04-25"


def test_doubleheader_uses_official_order_even_with_descending_game_ids(judge):
    day = judge.loc[judge.game_date.eq("2024-08-10")]
    pas = completed_pas(day.sort_values("game_pk"))
    assert list(pas.game_pk.drop_duplicates()) == [745712, 745708]
    with pytest.raises(ValueError, match="verified order"):
        completed_pas(day.assign(game_pk=day.game_pk.replace(745708, 1)))


def test_rate_denominators_distinguish_missing_exposure_and_no_pitch():
    rows = pd.DataFrame(
        {
            "description": [
                "swinging_strike",
                "ball",
                "foul",
                "swinging_strike",
                "automatic_strike",
                "called_strike",
            ],
            "pitch_type": ["SL", "SL", "SL", "SL", "SL", "FF"],
            "plate_x": [1.0, 1.0, 0.0, None, 1.0, 0.0],
            "plate_z": 2.5,
            "sz_top": 3.5,
            "sz_bot": 1.5,
            "release_speed": 86,
            "release_spin_rate": 2400,
            "launch_speed": None,
        }
    )
    pitches = pitch_stats(rows)
    assert family_rates(pitches, "Breaking ball") == {
        "Pitch share": (4, 5),
        "Outside zone": (2, 3),
        "Chase rate": (1, 2),
        "Miss rate": (2, 3),
    }
    assert family_rates(pitches, "Fastball")["Outside zone"] == (0, 1)
    assert family_rates(pitches, "Fastball")["Miss rate"] == (0, 0)
    assert family_rates(pitches, "Offspeed")["Chase rate"] == (0, 0)
    assert counted_rate((0, 0), flag_sparse=True) == "— (0/0)"
    assert counted_rate((0, 1), flag_sparse=True) == "0.0% (0/1) · sparse"


def test_takeaway_declines_sparse_or_similar_changes_and_uses_inclusive_threshold():
    rates = {
        family: {
            "Pitch share": ((30, 100), (30, 100)),
            "Chase rate": ((2, 20), (2, 20)),
            "Miss rate": ((4, 20), (4, 20)),
        }
        for family in FAMILIES
    }
    assert "no clear explanation" in takeaway(rates)[0]
    rates["Breaking ball"]["Miss rate"] = ((0, 2), (2, 2))
    summary, _ = takeaway(rates)
    assert "no clear explanation" in summary and "too few chances" in summary
    rates["Breaking ball"]["Miss rate"] = ((4, 20), (6, 20))
    summary, focus = takeaway(rates)
    assert "similar mix" in summary and "20.0% (4/20) to 30.0% (6/20)" in summary
    assert focus == "Breaking ball"
    rates["Fastball"]["Pitch share"] = ((30, 100), (35, 100))
    summary, _ = takeaway(rates)
    assert "Fastball pitch share" in summary and "Breaking ball miss rate" in summary


def test_page_shows_comparisons_and_review_sequences():
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=30
    ).run()
    app.button(key="nav_What Changed?").click().run()
    assert not app.exception
    assert app.date_input[0].value == date(2024, 4, 26)
    batting = app.table[0].value.set_index("Measure")
    assert batting.loc["Batting average"].tolist() == ["0.243 (9/37)", "0.136 (6/44)"]
    comparison = app.table[1].value.set_index(["Pitch family", "Measure"])
    for family in FAMILIES:
        for measure in ("Pitch share", "Chase rate", "Miss rate"):
            assert "(" in comparison.loc[(family, measure), "Recent"]
    assert "sparse" in comparison.loc[("Offspeed", "Miss rate"), "Recent"]
    assert app.table[2].value["Outside zone / located"].tolist() == [
        "64.0% (57/89)",
        "69.4% (59/85)",
    ]
    assert "Walk · Game 745762, PA 51" in app.expander[0].label
    assert app.expander[0].table[0].value["Result"].tolist() == [
        "Swinging strike",
        "Swinging strike",
        "Ball",
        "Ball",
        "Foul",
        "Ball",
        "Ball",
    ]
    assert "Strikeout · Game 745760, PA 63" in app.expander[1].label
    assert app.expander[1].table[0].value["Type"].tolist() == [
        "Slider (SL)",
        "Slider (SL)",
        "Sweeper (ST)",
        "Slider (SL)",
    ]
    assert "Single · Game 745759, PA 24" in app.expander[2].label
    assert app.expander[2].table[0].value["Result"].tolist() == ["Hit into play"]
    app.selectbox(key="what_changed_family_592450_2024_2024-04-26").set_value("Fastball").run()
    assert not app.exception
    assert app.table[2].value["Outside zone / located"].tolist() == [
        "60.0% (63/105)",
        "50.4% (58/115)",
    ]
    pd.testing.assert_frame_equal(
        app.table[1].value.set_index(["Pitch family", "Measure"]), comparison
    )
    app.selectbox(key="what_changed_family_592450_2024_2024-04-26").set_value("Breaking ball").run()
    assert app.table[2].value["Outside zone / located"].tolist() == [
        "64.0% (57/89)",
        "69.4% (59/85)",
    ]
    app.date_input[0].set_value(date(2024, 7, 31)).run()
    assert not app.exception
    assert app.table[0].value.set_index("Measure").loc["Batting average"].tolist() == [
        "0.243 (9/37)",
        "0.405 (15/37)",
    ]
    assert any("no clear explanation" in element.value for element in app.markdown)
    assert any("too few chances" in element.value for element in app.markdown)
    app.date_input[0].set_value(date(2024, 3, 28)).run()
    assert not app.exception
    assert "at least 100" in app.info[0].value
    assert not app.table
    app.date_input[0].set_value(date(2024, 4, 26)).run()
    assert not app.exception and len(app.expander) == 3
    app.button(key="nav_Players").click().run()
    assert not app.exception
    assert app.selectbox(key="selected_player").value


def test_page_switches_hitters_and_limits_seasons_to_valid_coverage():
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=30
    ).run()
    app.button(key="nav_What Changed?").click().run()
    app.selectbox(key="what_changed_player").set_value(660271).run()
    assert not app.exception and not app.error
    assert app.selectbox(key="what_changed_season_660271").value == 2025
    assert app.date_input[0].value.year == 2025
    assert any("Shohei Ohtani" in heading.value for heading in app.subheader)
    assert app.table[0].value.set_index("Measure").loc["Completed PA"].tolist() == ["50", "50"]
    assert len(app.expander) >= 2

    app.selectbox(key="what_changed_season_660271").set_value(2023).run()
    assert not app.exception and not app.error
    assert app.date_input[0].value.year == 2023
    assert app.table[0].value.set_index("Measure").loc["Completed PA"].tolist() == ["50", "50"]

    # Agustín Ramírez has sufficient coverage in only one snapshot.
    app.selectbox(key="what_changed_player").set_value(682663).run()
    assert not app.exception and not app.error
    assert app.selectbox(key="what_changed_season_682663").options == ["2025"]
    assert app.date_input[0].value.year == 2025
    assert any("Agustín Ramírez" in heading.value for heading in app.subheader)
    assert app.table[0].value.set_index("Measure").loc["Completed PA"].tolist() == ["50", "50"]

    app.selectbox(key="what_changed_player").set_value(592450).run()
    assert not app.exception and not app.error
    assert app.date_input[0].value == date(2024, 4, 26)


def test_coverage_catalog_and_game_order_preserve_reference():
    from dashboard_what_changed import GAME_ORDER, HITTER_COVERAGE

    hitters = pd.read_csv(HITTER_COVERAGE)
    assert hitters.groupby("season").size().to_dict() == {2023: 461, 2024: 455, 2025: 461}
    assert hitters.batter.nunique() == 647
    assert not hitters.duplicated(["season", "batter"]).any()
    assert hitters.valid_pa.ge(100).all()
    schedule = pd.read_csv(GAME_ORDER)
    judge_schedule = pd.read_csv(
        GAME_ORDER.with_name("what_changed_judge_2024_game_order.csv")
    )
    assert len(schedule.merge(judge_schedule)) == len(judge_schedule)
