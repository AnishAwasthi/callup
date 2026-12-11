import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from callup import player_summary as ps
from callup.summary_panel import UNAVAILABLE, panel_content, render_summary
from dashboard_analytics import load_data, percentiles, qualified
from scripts import generate_player_reports

SAMPLE = Path("data/sample/hitter_seasons.csv")
LLM = {"model_id": "fake/model", "revision": "abc123", "seed": 0, "generation": {"do_sample": False}}

GOOD = """Strengths
He walked in 8.0% of his 200 Triple-A plate appearances, the 62nd percentile among 2024 study hitters.

Concerns
He hit 5 home runs, in the 38th percentile.

MLB outlook
The statistical model estimates a 2025 MLB wOBA of .318, slightly below the training-average baseline of .322. This result is preliminary.
"""
GOOD_NO_PREDICTION = """**Strengths:** He walked in 8.5% of his plate appearances.
**Concerns:** He struck out in 17.0% of his plate appearances.
"""


@pytest.fixture
def table_path(tmp_path):
    """Invented sample rows plus the combined-feature columns the profile page shows."""
    frame = pd.read_csv(SAMPLE)
    frame["k_pct"] = [0.17, 0.165, 0.16, 0.155] * 2
    frame["bb_pct"] = [0.085, 0.08, 0.078, 0.075] * 2
    frame["contact_rate"] = [0.76, 0.78, 0.8, 0.82] * 2
    frame["hard_hit_rate"] = [0.35, 0.38, 0.4, 0.42] * 2
    frame["ev_mean"] = [88.1, 89.0, 89.5, 90.2] * 2
    path = tmp_path / "player_features.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture
def frame(table_path):
    return load_data(table_path, table_path)  # the dashboard's own loader and formatting


@pytest.fixture
def run():
    """Invented saved model run in #4's predictions.csv / model_metrics.json format."""
    common = {"split": "test", "outcome_year": 2025, "data_version": "sha256:data",
              "code_version": "abc", "code_dirty": False}
    predictions = pd.DataFrame([
        {"player_id": 9000011, "season": 2024, "model": "training_average", "y_true": 0.31,
         "y_pred": 0.322, **common},
        {"player_id": 9000012, "season": 2024, "model": "training_average", "y_true": 0.335,
         "y_pred": 0.322, **common},
        {"player_id": 9000011, "season": 2024, "model": "ridge", "y_true": 0.31,
         "y_pred": 0.329, **common},
        {"player_id": 9000012, "season": 2024, "model": "ridge", "y_true": 0.335,
         "y_pred": 0.318, **common},
    ])
    version = {"data_version": "sha256:data", "code_version": "abc"}
    metrics = {"models": {"ridge": version, "training_average": version}}
    return predictions, metrics


def facts(frame, run, player_id=9000012, season=2024, data_version="sha256:input"):
    predictions, metrics = run
    return ps.facts_for_player(frame, player_id, season, predictions=predictions,
                               metrics=metrics, data_version=data_version)


def write(tmp_path, report):
    path = ps.report_path(tmp_path, report["player_id"], report["season"])
    path.write_text(json.dumps(report))
    return path


def test_facts_use_saved_prediction_and_formatted_values(frame, run):
    f = facts(frame, run)
    assert f["player"] == {"player_id": 9000012, "name": "Synthetic Hitter 9000012",
                           "season": 2024, "outcome_year": 2025}
    assert f["plate_appearances"] == "200"
    stats = {s["key"]: s for s in f["stats"]}
    assert stats["bb_pct"]["value"] == "8.0%"
    assert stats["batting_avg"]["value"] == ".234"  # 41 / 175, as the profile shows it
    assert f["prediction"]["predicted_next_season_mlb_woba"] == ".318"
    assert f["prediction"]["training_average_baseline_woba"] == ".322"
    assert f["prediction"]["baseline_comparison"] == "slightly below"
    assert "observed_provisional_mlb_woba" not in f["prediction"]  # shown in the app, not fed
    assert [(s["key"], s["percentile"], s["group"]) for s in f["stats"]] == [
        ("batting_avg", 62, "strength"), ("aaa_hr", 38, "concern"), ("k_pct", 38, "concern"),
        ("bb_pct", 62, "strength"), ("contact_rate", 38, "concern"),
        ("hard_hit_rate", 38, "concern"), ("ev_mean", 38, "concern")]
    assert not f["below_benchmark"]


def test_statistics_match_profile_chart_and_strikeout_direction(frame, run):
    """Same percentiles as the profile's Relative performance chart; K% is flipped."""
    row = frame.loc[frame.player_id.eq(9000012) & frame.season.eq(2024)].iloc[0]
    chart = percentiles(row, qualified(frame, 2024, ps.COMPARISON_MIN_PA))
    f = facts(frame, run)
    assert [s["key"] for s in f["stats"]] == chart.key.tolist()
    for stat, percentile in zip(f["stats"], chart.percentile, strict=True):
        assert stat["percentile"] == round(percentile)
    k = next(s for s in f["stats"] if s["key"] == "k_pct")
    # 16.5% strikeouts is more than most of these hitters: a low (unfavorable) percentile.
    assert (k["percentile"], k["raw_side"], k["group"]) == (38, "higher", "concern")
    assert k["phrase"] == "strikes out more often than most study hitters"


@pytest.mark.parametrize("predicted, baseline, words", [
    (".318", ".322", "slightly below"), (".330", ".322", "above"),
    (".300", ".322", "below"), (".324", ".322", "slightly above"), (".322", ".322", "equal to"),
])
def test_baseline_comparison_is_worked_out_in_code(predicted, baseline, words):
    assert ps.baseline_comparison(predicted, baseline) == words


def test_prompt_lists_sorted_statistics_without_medians_or_limitations(frame, run):
    messages = ps.build_messages(facts(frame, run))
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    user = messages[-1]["content"]
    assert user.startswith("Player: Synthetic Hitter 9000012. Triple-A season 2024, "
                           "200 plate appearances.")
    strengths, concerns = user.split("Concerns:")
    assert "Walk rate 8.0%, walks more often than most study hitters (62nd percentile)." in strengths
    assert "Strikeout rate 16.5%, strikes out more often than most study hitters" in concerns
    assert "\n- " not in user  # prose, not a list the model would copy
    assert "MLB outlook: the statistical model predicts a 2025 MLB wOBA of .318" in user
    assert "slightly below the training-average baseline of .322" in user
    assert "median" not in user and "Limitation" not in user and "75" not in user


def test_below_benchmark_hitter_is_flagged(frame, run):
    frame.loc[frame.player_id.eq(9000012) & frame.season.eq(2024), "aaa_pa"] = 90
    f = facts(frame, run)
    assert f["below_benchmark"]
    assert "fewer than 100 Triple-A plate appearances" in ps.build_messages(f)[-1]["content"]


def test_valid_report_passes(frame, run):
    report = ps.make_report(facts(frame, run), GOOD, LLM, "2026-11-13T00:00:00+00:00")
    assert report["check_failures"] == []
    assert report["status"] == "ok"
    assert list(report["sections"]) == ["Strengths", "Concerns", "MLB outlook"]


@pytest.mark.parametrize("bad, reason", [
    ("8.0% of his 212 Triple-A", "number 212 is not a supplied value"),
    ("8.0% of his 200 Triple-A, despite a hamstring injury,", "injury or health"),
    ("8.0% of his 200 Triple-A, thanks to sound swing mechanics,", "mechanics or swing"),
    ("8.0% of his 200 Triple-A, which scouts praised,", "scouting opinion"),
])
def test_invented_numbers_and_topics_are_rejected(frame, run, bad, reason):
    text = GOOD.replace("8.0% of his 200 Triple-A", bad)
    report = ps.make_report(facts(frame, run), text, LLM, "t")
    assert report["status"] == "rejected"
    assert any(reason in failure for failure in report["check_failures"]), report["check_failures"]


def test_peer_comparison_rejected_without_comparison_facts(frame, run):
    f = facts(frame, run) | {"stats": []}
    text = GOOD.replace(", the 62nd percentile among 2024 study hitters", ", well above average")
    text = text.replace(", in the 38th percentile", "")
    failures = ps.check_report(ps.parse_sections(text, ps.headings_for(f)), f)
    assert "Strengths: comparison with other hitters, but none was supplied" in failures


# Each case reproduces, with invented data, an error the language model made on real players.
@pytest.mark.parametrize("old, new, reason", [
    ("He walked in 8.0%", "He walked in 16.5%",  # another statistic's value
     "Strengths: number 16.5 is not a supplied value"),
    ("He walked in 8.0% of his 200 Triple-A plate appearances",
     "His walk rate of 7.9% matched the group median",  # a number that was never supplied
     "Strengths: number 7.9 is not a supplied value"),
    ("He hit 5 home runs, in the 38th percentile.",
     "He has a low strikeout rate of 16.5%.",  # reversed direction
     "Concerns: calls strikeout rate 'low', but it is higher than most study hitters"),
    ("He hit 5 home runs, in the 38th percentile.",
     "He hit 5 home runs, and his strong contact rate of 78.0% stood out.",
     "Concerns: calls contact rate 'strong', but it is lower than most study hitters"),
    ("He hit 5 home runs, in the 38th percentile.",
     "His walk rate of 8.0% is a concern.",  # a strength placed under Concerns
     "Concerns: walk rate was listed as a strength"),
    ("He walked in 8.0%", "- He walked in 8.0%",  # bullet points
     "Strengths: uses bullet points or a list"),
    ("He hit 5 home runs, in the 38th percentile.",
     "He hit 5 home runs and 12 doubles.",  # a statistic that was not supplied
     "Concerns: unsupported claim about a statistic that was not supplied"),
])
def test_errors_seen_in_real_output_are_rejected(frame, run, old, new, reason):
    report = ps.make_report(facts(frame, run), GOOD.replace(old, new), LLM, "t")
    assert report["status"] == "rejected"
    assert any(f.startswith(reason) for f in report["check_failures"]), report["check_failures"]


def test_playing_time_only_as_the_copied_caveat(frame, run):
    """The model turned the home-run caveat into a cause for a player with 492 plate appearances."""
    f = facts(frame, run)
    causal = GOOD.replace("in the 38th percentile.", "in the 38th percentile, reflecting his playing time.")
    assert "Concerns: unsupported claim about playing time" in ps.make_report(
        f, causal, LLM, "t")["check_failures"]
    copied = GOOD.replace("in the 38th percentile.",
                          "in the 38th percentile; a season total that also reflects playing time.")
    assert ps.make_report(f, copied, LLM, "t")["check_failures"] == []


def test_worked_example_in_the_prompt_passes_the_checks():
    """The example answer shown to the model must itself be a report the checks accept."""
    def stat(key, value, percentile, group, side):
        return {"key": key, "name": ps.STATS[key][0], "value": value, "percentile": percentile,
                "group": group, "raw_side": side, "phrase": "", "note": ""}
    example = {
        "player": {"player_id": 1, "name": "Sample Hitter", "season": 2024, "outcome_year": 2025},
        "plate_appearances": "410", "below_benchmark": False, "limitations": [],
        "stats": [stat("bb_pct", "12.4%", 81, "strength", "higher"),
                  stat("contact_rate", "80.2%", 77, "strength", "higher"),
                  stat("aaa_hr", "4", 18, "concern", "lower")],
        "prediction": {"predicted_next_season_mlb_woba": ".301",
                       "training_average_baseline_woba": ".310", "baseline_comparison": "below",
                       "outcome_year": 2025},
    }
    with_outlook = ps.make_report(example, ps.EXAMPLE_ANSWER + ps.EXAMPLE_OUTLOOK_ANSWER, LLM, "t")
    assert with_outlook["check_failures"] == []
    without = ps.make_report(example | {"prediction": None}, ps.EXAMPLE_ANSWER, LLM, "t")
    assert without["check_failures"] == []


def test_unlisted_statistic_rejected_and_triple_a_allowed(frame, run):
    f = facts(frame, run)
    f["stats"] = [s for s in f["stats"] if s["key"] != "contact_rate"]
    text = GOOD.replace("in the 38th percentile.", "in the 38th percentile, with a contact rate.")
    assert "Concerns: mentions contact rate, which was not listed" in ps.make_report(
        f, text, LLM, "t")["check_failures"]
    assert "Triple-A" in GOOD and ps.make_report(facts(frame, run), GOOD, LLM, "t")["status"] == "ok"


def test_numbers_may_refer_back_to_the_previous_sentence(frame, run):
    text = GOOD.replace(", the 62nd percentile among 2024 study hitters.",
                        ". That ranks in the 62nd percentile among 2024 study hitters.")
    assert ps.make_report(facts(frame, run), text, LLM, "t")["check_failures"] == []


def test_wrong_baseline_direction_and_missing_prediction_rejected(frame, run):
    f = facts(frame, run)
    wrong = GOOD.replace("slightly below", "above")
    assert "wrong direction" in " ".join(ps.make_report(f, wrong, LLM, "t")["check_failures"])
    vague = GOOD.replace("a 2025 MLB wOBA of .318, ", "a modest 2025 MLB wOBA, ")
    assert "does not state the saved prediction" in " ".join(
        ps.make_report(f, vague, LLM, "t")["check_failures"])


def test_missing_heading_rejected(frame, run):
    report = ps.make_report(facts(frame, run), GOOD.replace("Concerns\n", ""), LLM, "t")
    assert report["status"] == "rejected"
    assert "Expected headings" in report["check_failures"][0]


def test_no_prediction_gets_fixed_outlook_without_numbers(frame, run):
    f = facts(frame, run, player_id=9000001, season=2023)
    assert f["prediction"] is None
    assert "MLB outlook" not in ps.build_messages(f)[0]["content"].split("headings")[1].split(".")[0]
    report = ps.make_report(f, GOOD_NO_PREDICTION, LLM, "t")
    assert report["status"] == "ok", report["check_failures"]
    assert report["sections"]["MLB outlook"] == ps.NO_PREDICTION_OUTLOOK
    # An LLM-written outlook is not accepted when there is no prediction.
    assert ps.make_report(f, GOOD_NO_PREDICTION + "MLB outlook\nA .330 wOBA.", LLM,
                          "t")["status"] == "rejected"


@pytest.mark.parametrize("change", ["data", "prediction", "prompt", "llm"])
def test_fingerprint_changes_with_inputs(frame, run, monkeypatch, change):
    f = facts(frame, run)
    before = ps.fingerprint(f, LLM)
    llm = LLM
    if change == "data":
        f = facts(frame, run, data_version="sha256:other")
    elif change == "prediction":
        run[0].loc[run[0].model.eq("ridge") & run[0].player_id.eq(9000012), "y_pred"] = 0.3
        f = facts(frame, run)
    elif change == "prompt":
        monkeypatch.setattr(ps, "PROMPT_VERSION", ps.PROMPT_VERSION + "-changed")
    else:
        llm = LLM | {"revision": "def456"}
    assert ps.fingerprint(f, llm) != before


def test_load_report_states(tmp_path, frame, run):
    f = facts(frame, run)
    assert ps.load_report(tmp_path, 9000012, 2024, f).status == "missing"
    write(tmp_path, ps.make_report(f, GOOD, LLM, "t"))
    assert ps.load_report(tmp_path, 9000012, 2024, f).status == "ok"
    assert ps.load_report(tmp_path, 9000012, 2024, facts(frame, run, data_version="x")).status == "stale"
    write(tmp_path, ps.make_report(f, GOOD.replace("200", "212"), LLM, "t"))
    assert ps.load_report(tmp_path, 9000012, 2024, f).status == "rejected"


def test_load_report_never_returns_another_players_file(tmp_path, frame, run):
    other = facts(frame, run, player_id=9000011)
    report = ps.make_report(other, GOOD, LLM, "t")
    ps.report_path(tmp_path, 9000012, 2024).write_text(json.dumps(report))  # renamed into place
    lookup = ps.load_report(tmp_path, 9000012, 2024, facts(frame, run))
    assert lookup.status == "invalid" and not lookup.available
    assert ps.load_report(tmp_path, 9000011, 2024, other).status == "missing"


def test_hand_edited_sections_fail_on_load(tmp_path, frame, run):
    f = facts(frame, run)
    report = ps.make_report(f, GOOD, LLM, "t")
    report["sections"]["Concerns"] = "He has a lingering injury."
    write(tmp_path, report)
    assert ps.load_report(tmp_path, 9000012, 2024, f).status == "rejected"


def test_mixed_model_runs_raise(frame, run):
    predictions, metrics = run
    metrics["models"]["ridge"]["code_version"] = "different"
    with pytest.raises(ValueError, match="different runs"):
        facts(frame, (predictions, metrics))


def test_panel_shows_sections_or_unavailable_message(tmp_path, frame, run):
    f = facts(frame, run)
    missing = panel_content(ps.load_report(tmp_path, 9000012, 2024, f))
    assert missing["message"] == UNAVAILABLE["missing"] and missing["sections"] == {}
    write(tmp_path, ps.make_report(f, GOOD, LLM, "t"))
    content = panel_content(ps.load_report(tmp_path, 9000012, 2024, f))
    assert list(content["sections"]) == ["Strengths", "Concerns", "MLB outlook"]
    assert "fake/model@abc123" in content["caption"]

    class FakeStreamlit:
        def __init__(self):
            self.calls = []

        def __getattr__(self, name):
            return lambda *args, **kwargs: self.calls.append((name, *args))

        def container(self, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    st = FakeStreamlit()
    render_summary(st, ps.load_report(tmp_path, 9000012, 2024, f))
    assert ("markdown", "**MLB outlook**") in st.calls


class FakeGenerator:
    config = LLM | {"device": "cpu"}

    def __init__(self):
        self.prompts = []

    def generate(self, messages):
        self.prompts.append(messages)
        return GOOD if ", 200 plate appearances" in messages[-1]["content"] else ""


def test_script_generates_saved_rows_and_skips_current(tmp_path, table_path, run):
    predictions, metrics = run
    predictions.to_csv(tmp_path / "predictions.csv", index=False)
    (tmp_path / "model_metrics.json").write_text(json.dumps(metrics))
    reports = tmp_path / "reports"
    argv = ["--input", str(table_path), "--predictions", str(tmp_path / "predictions.csv"),
            "--metrics", str(tmp_path / "model_metrics.json"), "--report-dir", str(reports)]
    generator = FakeGenerator()
    generate_player_reports.main(argv, generator=generator)
    assert sorted(p.name for p in reports.iterdir()) == [
        "9000011_2024.json", "9000012_2024.json", "manifest.json"]
    statuses = {p.stem: json.loads(p.read_text())["status"] for p in reports.glob("9*.json")}
    assert statuses == {"9000011_2024": "rejected", "9000012_2024": "ok"}
    manifest = json.loads((reports / "manifest.json").read_text())
    assert manifest["llm"] == LLM and manifest["prompt_version"] == ps.PROMPT_VERSION
    generate_player_reports.main(argv, generator=generator)
    assert len(generator.prompts) == 2  # unchanged inputs are not regenerated


@pytest.fixture
def profile_with_reports(monkeypatch, tmp_path, table_path, run):
    predictions, metrics = run
    predictions_path = tmp_path / "predictions.csv"
    metrics_path = tmp_path / "model_metrics.json"
    predictions.to_csv(predictions_path, index=False)
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    monkeypatch.setenv("CALLUP_DATA_PATH", str(table_path))
    monkeypatch.setenv("CALLUP_FEATURES_PATH", str(table_path))
    monkeypatch.setenv("CALLUP_REPORTS_PATH", str(tmp_path))
    monkeypatch.setenv("CALLUP_PREDICTIONS_PATH", str(predictions_path))
    monkeypatch.setenv("CALLUP_METRICS_PATH", str(metrics_path))
    monkeypatch.setattr("pitch_intelligence.show_pitch_intelligence", lambda *args, **kwargs: None)
    return metrics_path


def test_redesigned_profile_shows_the_selected_players_summary(
    profile_with_reports, tmp_path, table_path, frame, run
):
    data_version = ps.input_data_version((table_path,))
    report = ps.make_report(facts(frame, run, data_version=data_version), GOOD, LLM, "2026-12-10")
    write(tmp_path, report)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.selectbox(key="selected_player").set_value(9000012).run()
    assert not app.exception
    assert any("The statistical model estimates" in item.value for item in app.markdown)
    app.selectbox(key="selected_player").set_value(9000011).run()
    assert not app.exception
    assert any(item.value == UNAVAILABLE["missing"] for item in app.info)
    assert not any("The statistical model estimates" in item.value for item in app.markdown)


@pytest.mark.parametrize("broken_metrics", ["{", '{"models": []}'])
def test_invalid_summary_metrics_do_not_break_profile(profile_with_reports, broken_metrics):
    profile_with_reports.write_text(broken_metrics, encoding="utf-8")
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    assert not app.exception
    assert any(item.value == UNAVAILABLE["invalid"] for item in app.info)
    assert any("Hitting profile" in item.value for item in app.markdown)
    assert app.button(key="nav_What Changed?")
