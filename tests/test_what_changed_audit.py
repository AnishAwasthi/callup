"""Contract fixtures and a raw-CSV reference independent of the dashboard pipeline."""

import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import dashboard_what_changed as dashboard
from pitch_intelligence import locate


def pitch(pa=1, game=100, day="2024-04-01", number=1, **overrides):
    return {
        "game_date": day,
        "game_pk": game,
        "at_bat_number": pa,
        "pitch_number": number,
        "batter": 592450,
        "season": 2024,
        "level": "MLB",
        "events": "single",
        "description": "hit_into_play",
        "pitch_type": "FF",
        "plate_x": 0,
        "plate_z": 2.5,
        "sz_bot": 1.5,
        "sz_top": 3.5,
        "release_speed": 95,
        "release_spin_rate": 2000,
        "launch_speed": None,
    } | overrides


@pytest.mark.parametrize("total", [0, 99, 100, 106])
def test_windows_cutoff_and_same_game_split(total):
    rows = [pitch(pa=i) for i in range(1, total + 1)]
    rows += [pitch(game=101, day="2024-04-02", events="strikeout")]
    available, stretches, coverage = dashboard.compare_stretches(
        pd.DataFrame(rows[::-1]), "2024-04-01"
    )
    assert available == total
    assert coverage == {"excluded_pa": 0, "duplicate_rows": 0}
    if total < 100:
        assert stretches == []
    else:
        assert [p.at_bat_number.tolist() for _, p, _ in stretches] == [
            list(range(total - 99, total - 49)),
            list(range(total - 49, total + 1)),
        ]
        assert all(p.events.eq("single").all() for _, p, _ in stretches)
        assert all(p.game_pk.eq(100).all() for _, p, _ in stretches)


def test_doubleheader_boundary_and_reused_at_bat_numbers():
    # Official August 10 game 1 has the larger ID. The windows meet between games.
    rows = [pitch(pa=i, game=g, day="2024-08-10") for g in (745708, 745712) for i in range(1, 51)]
    _, stretches, _ = dashboard.compare_stretches(pd.DataFrame(rows), "2024-08-10")
    assert [p.game_pk.unique().tolist() for _, p, _ in stretches] == [[745712], [745708]]
    assert all(p.at_bat_number.tolist() == list(range(1, 51)) for _, p, _ in stretches)


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        "game_date,game_pk,game_number\n2024-08-10,745712,1\n",
        "game_date,game_pk,game_number\n2024-08-10,745712,1\n2024-08-10,745708,1\n",
        "game_date,game_pk,game_number\n2024-08-10,745712,0\n2024-08-10,745708,2\n",
    ],
)
def test_doubleheader_requires_complete_valid_metadata(tmp_path, monkeypatch, metadata):
    path = tmp_path / "schedule.csv"
    monkeypatch.setattr(dashboard, "DEMO_GAME_ORDER", path)
    if metadata is not None:
        path.write_text(metadata)
    rows = [pitch(game=g, day="2024-08-10") for g in (745708, 745712)]
    with pytest.raises(OSError if metadata is None else ValueError):
        dashboard.completed_pas(pd.DataFrame(rows))


def test_duplicates_and_incomplete_sequences_do_not_enter_windows():
    rows = [
        pitch(pa=1, events=None),  # Leading unfinished PA.
        pitch(pa=2, number=2),  # Terminal present, first pitch absent.
        pitch(pa=3, events="walk"),
        pitch(pa=3, events="strikeout"),  # Conflicting pitch key.
        pitch(pa=4, events=None),
        pitch(pa=4, number=2, events="walk"),
        pitch(pa=4, number=2, events="walk"),  # Identical duplicate.
        pitch(pa=5, events="single"),
        pitch(pa=5, number=2, events="walk"),  # Multiple events.
        pitch(pa=6, events="truncated_pa"),
        pitch(pa=7, events="unknown_outcome"),
        pitch(pa=8, events="single"),
        pitch(pa=8, number=None, events=None),
        pitch(pa=9, events="single"),
        pitch(pa=9, number=2, events=None),
        pitch(pa=10, events="strikeout", description="automatic_strike"),
        pitch(pa=11, events=None),  # Trailing unfinished PA.
    ]
    terminal, _, coverage = dashboard.prepare_pas(pd.DataFrame(rows[::-1]))
    assert terminal.at_bat_number.tolist() == [4, 10]
    assert coverage == {"excluded_pa": 9, "duplicate_rows": 1}
    # Extend to exactly 100 and check exposure and drill-down retain both distinct pitches only.
    rows += [pitch(pa=i) for i in range(12, 110)]
    _, stretches, _ = dashboard.compare_stretches(pd.DataFrame(rows), "2024-04-01")
    _, _, prior = stretches[0]
    assert prior.loc[prior.at_bat_number.eq(4)].pitch_number.tolist() == [1, 2]
    assert prior.actual.sum() == 50
    assert prior.loc[prior.at_bat_number.eq(10), "actual"].tolist() == [False]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"at_bat_number": None}, "PA identifiers"),
        ({"game_pk": None}, "PA identifiers"),
        ({"at_bat_number": 1.5}, "PA identifiers"),
        ({"at_bat_number": 0}, "PA identifiers"),
        ({"game_date": None}, "game dates"),
        ({"game_date": "2024-02-30"}, "game dates"),
        ({"game_date": "2024-4-01"}, "game dates"),
        ({"game_date": "2024-04-02"}, "conflicting dates"),
        ({"level": "AAA"}, "competitive level"),
        ({"batter": 1}, "one hitter"),
        ({"season": 2025}, "season"),
        ({"game_date": "2025-04-01"}, "season"),
    ],
)
def test_ambiguous_identity_date_and_mixed_scope_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        dashboard.compare_stretches(pd.DataFrame([pitch(), pitch(pa=2, **change)]), "2024-04-01")


@pytest.mark.parametrize(
    ("event", "ab", "hit", "k"),
    [
        ("single", 1, 1, 0),
        ("double", 1, 1, 0),
        ("triple", 1, 1, 0),
        ("home_run", 1, 1, 0),
        ("walk", 0, 0, 0),
        ("intent_walk", 0, 0, 0),
        ("hit_by_pitch", 0, 0, 0),
        ("strikeout", 1, 0, 1),
        ("strikeout_double_play", 1, 0, 1),
        ("sac_fly", 0, 0, 0),
        ("sac_fly_double_play", 0, 0, 0),
        ("sac_bunt", 0, 0, 0),
        ("sac_bunt_double_play", 0, 0, 0),
        ("field_error", 1, 0, 0),
        ("fielders_choice", 1, 0, 0),
        ("fielders_choice_out", 1, 0, 0),
        ("catcher_interf", 0, 0, 0),
        ("field_out", 1, 0, 0),
        ("force_out", 1, 0, 0),
        ("grounded_into_double_play", 1, 0, 0),
        ("double_play", 1, 0, 0),
        ("triple_play", 1, 0, 0),
    ],
)
def test_official_outcome_denominators(event, ab, hit, k):
    # A blocked swinging third strike still has a strikeout event even if the batter reaches.
    row = pitch(events=event, description="swinging_strike_blocked" if k else "hit_into_play")
    pas = dashboard.completed_pas(pd.DataFrame([row]))
    summary = dashboard.batting_summary("Example", pas)
    assert summary["Completed PA"] == 1
    assert summary["Batting average"] == (f"{hit / ab:.3f} ({hit}/{ab})" if ab else "— (0 AB)")
    assert summary["Strikeout rate"] == f"{k * 100:.1f}% ({k}/1)"


@pytest.mark.parametrize(
    ("code", "family"),
    [
        ("FF", "Fastball"),
        ("SI", "Fastball"),
        ("FC", "Fastball"),
        ("FA", "Fastball"),
        ("FT", "Fastball"),
        ("SL", "Breaking ball"),
        ("ST", "Breaking ball"),
        ("CU", "Breaking ball"),
        ("KC", "Breaking ball"),
        ("SV", "Breaking ball"),
        ("CS", "Breaking ball"),
        ("CH", "Offspeed"),
        ("FS", "Offspeed"),
        ("FO", "Offspeed"),
        ("SC", "Offspeed"),
        ("KN", "Offspeed"),
        ("EP", "Offspeed"),
        ("XX", "Other / unclassified"),
        (None, "Other / unclassified"),
        ("PO", "Other / unclassified"),
    ],
)
def test_family_mapping(code, family):
    result = dashboard.pitch_stats(pd.DataFrame([pitch(pitch_type=code)]))
    assert result.family.iloc[0] == family


@pytest.mark.parametrize(
    ("description", "actual", "response", "swing", "miss"),
    [
        ("foul_tip", True, True, True, False),
        ("bunt_foul_tip", True, True, True, False),
        ("foul", True, True, True, False),
        ("foul_bunt", True, True, True, False),
        ("foul_pitchout", True, True, True, False),
        ("hit_into_play", True, True, True, False),
        ("swinging_strike", True, True, True, True),
        ("swinging_strike_blocked", True, True, True, True),
        ("missed_bunt", True, True, True, True),
        ("swinging_pitchout", True, True, True, True),
        ("hit_by_pitch", True, True, False, False),
        ("pitchout", True, True, False, False),
        ("ball", True, True, False, False),
        ("blocked_ball", True, True, False, False),
        ("called_strike", True, True, False, False),
        ("intent_ball", True, True, False, False),
        ("new_label", True, False, False, False),
        (None, True, False, False, False),
        ("automatic_ball", False, False, False, False),
        ("automatic_strike", False, False, False, False),
    ],
)
def test_pitch_result_classes(description, actual, response, swing, miss):
    rows = dashboard.pitch_stats(pd.DataFrame([pitch(description=description, plate_x=1)]))
    assert tuple(rows.iloc[0][["actual", "response_known", "swing", "miss"]]) == (
        actual,
        response,
        swing,
        miss,
    )
    assert dashboard.family_rates(rows, "Fastball")["Chase rate"] == (int(swing), int(response))


def test_unclassified_and_unlocated_pitches_use_separate_denominators():
    rows = dashboard.pitch_stats(
        pd.DataFrame(
            [
                pitch(plate_x=1, description="swinging_strike"),
                pitch(plate_x=1, description=None),
                pitch(plate_x=1, description="unknown", pitch_type=None),
                pitch(description="foul", plate_x=None),
                pitch(plate_x=1, description="ball", pitch_type=None),
                pitch(plate_x=1, description="swinging_strike", pitch_type="SL"),
                pitch(plate_x=1, description="automatic_ball", pitch_type=None),
            ],
            index=[0, 0, 1, 1, 2, 2, 2],
        )
    )
    assert dashboard.pitch_coverage(rows) == {
        "Identifiable pitch rows / non-automatic rows": (5, 6),
        "Known pitch family / identifiable pitches": (4, 5),
        "Known swing result / identifiable pitches": (4, 5),
        "Valid location / identifiable pitches": (4, 5),
    }
    assert dashboard.family_rates(rows, "Fastball") == {
        "Pitch share": (3, 5),
        "Outside zone": (2, 2),
        "Chase rate": (1, 1),
        "Miss rate": (1, 2),
    }
    assert dashboard.family_rates(rows, "Breaking ball")["Pitch share"] == (1, 5)
    assert dashboard.family_rates(rows, "Other / unclassified")["Pitch share"] == (1, 5)
    assert dashboard.family_rates(rows, "Offspeed")["Miss rate"] == (0, 0)


@pytest.mark.parametrize(
    ("x", "z", "bot", "top", "located", "outside"),
    [
        (-17 / 24, 2.5, 1.5, 3.5, True, False),
        (17 / 24, 2.5, 1.5, 3.5, True, False),
        (0, 1.5, 1.5, 3.5, True, False),
        (0, 3.5, 1.5, 3.5, True, False),
        (-0.709, 2.5, 1.5, 3.5, True, True),
        (0.709, 2.5, 1.5, 3.5, True, True),
        (0, 1.499, 1.5, 3.5, True, True),
        (0, 3.501, 1.5, 3.5, True, True),
        (0, 3.501, 2.0, 4.0, True, False),
        (99, -10, 1.5, 3.5, True, True),
        (None, 2.5, 1.5, 3.5, False, False),
        (0, float("inf"), 1.5, 3.5, False, False),
        (0, 2.5, 3.5, 1.5, False, False),
        (0, 2.5, None, 3.5, False, False),
        (0, 2.5, 2.5, 2.5, False, False),
        ("bad", 2.5, 1.5, 3.5, False, False),
    ],
)
def test_location_edges_and_invalid_tracking(x, z, bot, top, located, outside):
    rows = dashboard.pitch_stats(
        pd.DataFrame(
            [pitch(plate_x=x, plate_z=z, sz_top=top, sz_bot=bot, description="swinging_strike")]
        )
    )
    assert tuple(rows.iloc[0][["located", "outside", "miss"]]) == (located, outside, True)


def test_shared_catcher_view_orientation():
    out, _ = locate(
        pd.DataFrame([pitch(plate_x=-2), pitch(plate_x=2), pitch(plate_z=1), pitch(plate_z=4)])
    )
    assert out[["x", "y"]].values.tolist() == [[0, 2], [4, 2], [2, 0], [2, 4]]


@pytest.mark.parametrize(
    ("updates", "incomplete", "present", "absent"),
    [
        ([("Fastball", "Pitch share", (40, 100))], False, "Fastball pitch share", "miss rate went"),
        ([("Fastball", "Chase rate", (9, 20))], False, "Fastball chase rate", "pitch share went"),
        (
            [("Breaking ball", "Miss rate", (8, 20))],
            False,
            "Breaking ball miss rate",
            "pitch share went",
        ),
        (
            [("Fastball", "Pitch share", (40, 100)), ("Breaking ball", "Miss rate", (8, 20))],
            False,
            "Breaking ball miss rate",
            "similar mix",
        ),
        ([], False, "no clear explanation", "went from"),
        ([("Fastball", "Miss rate", (2, 2))], False, "too few chances", "went from"),
        ([("Fastball", "Chase rate", (0, 0))], False, "too few chances", "went from"),
        (
            [("Fastball", "Chase rate", (9, 20)), ("Offspeed", "Chase rate", (1, 20))],
            False,
            "Fastball chase rate",
            "all families",
        ),
        (
            [("Breaking ball", "Miss rate", (8, 20))],
            True,
            "missing pitch information",
            "similar mix",
        ),
        (
            [("Fastball", "Chase rate", (1, 20)), ("Offspeed", "Miss rate", (8, 20))],
            False,
            "Offspeed miss rate",
            "caused",
        ),
    ],
)
def test_takeaway_reports_observed_changes_only(updates, incomplete, present, absent):
    rates = {
        family: {
            "Pitch share": ((30, 100), (30, 100)),
            "Chase rate": ((4, 20), (4, 20)),
            "Miss rate": ((4, 20), (4, 20)),
        }
        for family in ("Fastball", "Breaking ball", "Offspeed")
    }
    for family, metric, value in updates:
        rates[family][metric] = (rates[family][metric][0], value)
    result, _ = dashboard.takeaway(rates, incomplete=incomplete)
    assert present in result and absent not in result
    assert "slump" not in result and "significant" not in result


def test_independent_csv_reference_matches_judge_ui():
    # Direct raw file read, independent event and pitch definitions and accumulation.
    folder = Path(__file__).resolve().parents[1]
    pa = defaultdict(list)
    with gzip.open(folder / "data/shared/pitches/mlb_2024.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["batter"] == "592450" and row["game_date"] <= "2024-04-26":
                key = row["game_date"], int(row["game_pk"]), int(row["at_bat_number"])
                pa[key].append(row)
    # April 13 officially played 746656 before 746658; other dates here contain one game.
    assert {key[1] for key in pa if key[0] == "2024-04-13"} == {746656, 746658}
    completed = []
    for key in sorted(pa):
        sequence = sorted(pa[key], key=lambda row: int(row["pitch_number"]))
        event = sequence[-1]["events"]
        if event and event != "truncated_pa":
            completed.append((key, sequence, event))
    assert len(completed) == 123
    app = AppTest.from_file(folder / "app.py", default_timeout=30)
    app.session_state["site_page"] = "What Changed?"
    app.run()
    assert not app.exception
    batting = app.table[0].value.set_index("Measure")
    table = app.table[1].value.set_index(["Pitch family", "Measure"])
    for label, window in zip(
        ("Prior", "Recent"), (completed[-100:-50], completed[-50:]), strict=True
    ):
        assert len(window) == 50
        outcomes = Counter(event for _, _, event in window)
        hits = sum(outcomes[event] for event in ("single", "double", "triple", "home_run"))
        ab = 50 - sum(outcomes[event] for event in ("walk", "intent_walk", "hit_by_pitch"))
        k = sum(outcomes[event] for event in ("strikeout", "strikeout_double_play"))
        assert batting.loc["Dates", label] == f"{window[0][0][0]} to {window[-1][0][0]}"
        assert batting.loc["Completed PA", label] == "50"
        assert batting.loc["Batting average", label] == f"{hits / ab:.3f} ({hits}/{ab})"
        assert batting.loc["Strikeout rate", label] == f"{k / 50:.1%} ({k}/50)"
        families = {
            "Fastball": {"FF", "SI", "FC"},
            "Breaking ball": {"SL", "ST", "CU", "KC", "SV"},
            "Offspeed": {"CH", "FS"},
        }
        all_pitches = [
            p
            for _, sequence, _ in window
            for p in sequence
            if not p["description"].startswith("automatic_")
        ]
        for family, codes in families.items():
            pitches = [p for p in all_pitches if p["pitch_type"] in codes]
            assert all(
                p["plate_x"] and p["plate_z"] and p["sz_bot"] and p["sz_top"] for p in pitches
            )
            misses = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
            swings = misses | {"foul", "foul_tip", "hit_into_play", "foul_bunt"}
            outside = [
                p
                for p in pitches
                if abs(float(p["plate_x"])) > 17 / 24
                or float(p["plate_z"]) < float(p["sz_bot"])
                or float(p["plate_z"]) > float(p["sz_top"])
            ]
            expected = {
                "Pitch share": (len(pitches), len(all_pitches)),
                "Chase rate": (sum(p["description"] in swings for p in outside), len(outside)),
                "Miss rate": (
                    sum(p["description"] in misses for p in pitches),
                    sum(p["description"] in swings for p in pitches),
                ),
            }
            for metric, (n, d) in expected.items():
                assert table.loc[(family, metric), label] == (
                    f"{n / d:.1%} ({n}/{d})" + (" · sparse" if d < 20 else "")
                )
            if family == "Breaking ball":
                zone = next(t.value for t in app.table if "Outside zone / located" in t.value)
                assert zone.set_index("Stretch").loc[label, "Outside zone / located"] == (
                    f"{len(outside) / len(pitches):.1%} ({len(outside)}/{len(pitches)})"
                )
    for example, key in zip(
        app.expander,
        (("2024-04-09", 745762, 51), ("2024-04-20", 745760, 63), ("2024-04-21", 745759, 24)),
        strict=True,
    ):
        sequence = sorted(pa[key], key=lambda p: int(p["pitch_number"]))
        view = example.table[0].value
        assert str(key[0]) in example.label and str(key[1]) in example.label
        assert sequence[-1]["events"].capitalize() in example.label
        assert view.Pitch.tolist() == [int(row["pitch_number"]) for row in sequence]
        assert view.Type.str.extract(r"\(([A-Z]+)\)$")[0].tolist() == [
            p["pitch_type"] for p in sequence
        ]
        assert view.Result.tolist() == [
            p["description"].replace("_", " ").capitalize() for p in sequence
        ]


@pytest.mark.parametrize(
    ("fixture", "message", "kind"),
    [
        ("missing", "Could not read the shared MLB pitch snapshot", "error"),
        ("empty", "no pitch records", "info"),
        ("invalid", "missing or invalid game dates", "error"),
        ("excluded", "Excluded 1 incomplete or ambiguous PA", "warning"),
        ("no_exposure", "missing pitch information", "markdown"),
        ("deterioration", "no clear explanation", "markdown"),
    ],
)
def test_page_handles_input_and_coverage_states(monkeypatch, fixture, message, kind):
    if fixture == "missing":
        monkeypatch.setattr(dashboard, "DEMO_PATH", Path("missing_snapshot.csv"))
    else:
        inputs = {
            "empty": pd.DataFrame(),
            "invalid": pd.DataFrame([pitch(day=None)]),
            "excluded": pd.DataFrame([pitch(events=None)]),
            "no_exposure": pd.DataFrame(
                [
                    pitch(pa=i, description="automatic_ball", pitch_type=None, events="intent_walk")
                    for i in range(1, 101)
                ]
            ),
            "deterioration": pd.DataFrame(
                [pitch(pa=i, events="single" if i <= 50 else "field_out") for i in range(1, 101)]
            ),
        }
        monkeypatch.setattr(dashboard, "read_pitches", lambda *args: inputs[fixture])
    # AppTest executes a tiny wrapper that imports the function and its module globals.
    app = AppTest.from_string(
        "from dashboard_what_changed import show_what_changed\nshow_what_changed()"
    ).run()
    assert not app.exception
    assert any(message in element.value for element in getattr(app, kind))
    if fixture == "no_exposure":
        assert any("no clear explanation" in element.value for element in app.markdown)
        for table in app.table:
            assert not table.value.astype(str).isin(["NaN", "nan", "inf", "-inf"]).any().any()
    if fixture == "deterioration":
        assert app.table[0].value.set_index("Measure").loc["Batting average"].tolist() == [
            "1.000 (50/50)",
            "0.000 (0/50)",
        ]
