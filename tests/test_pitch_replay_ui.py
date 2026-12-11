"""Exercise the real Streamlit script, including reruns and restart."""

from streamlit.testing.v1 import AppTest


def replay_app(bundle):
    script = (
        f"from guess_next_pitch import show_guess_next_pitch\nshow_guess_next_pitch({bundle!r})"
    )
    return AppTest.from_string(script).run()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_guess_context_reveal_continue_and_restart(synthetic_replays):
    app = replay_app(synthetic_replays)
    assert not app.exception
    assert not any(b.label == "Reveal the pitch" for b in app.button)
    assert not any("What had this pitcher" in s.value for s in app.subheader)
    # Charts and tables must receive only the pitches already thrown.
    before = app.dataframe[0].value
    button(app, "Fastball").click().run()
    assert not app.exception
    assert any("What had this pitcher" in s.value for s in app.subheader)
    assert len(app.dataframe[0].value) == len(before)
    button(app, "Reveal the pitch").click().run()
    assert not app.exception
    assert len(app.dataframe[0].value) == len(before) + 1
    button(app, "Continue to next pitch").click().run()
    assert not app.exception
    assert not any(b.label == "Reveal the pitch" for b in app.button)
    button(app, "Restart this at-bat").click().run()
    assert len(app.dataframe[0].value) == len(before)


def test_every_replay_can_finish_and_switch_without_leaking_state(synthetic_replays):
    app = replay_app(synthetic_replays)
    ids = app.selectbox[0].options
    for i in range(len(ids)):
        app.selectbox[0].select_index(i).run()
        for _ in range(20):
            if any(s.value == "At-bat complete" for s in app.subheader):
                break
            button(app, "Offspeed").click().run()
            button(app, "Reveal the pitch").click().run()
            label = (
                "Finish at-bat"
                if any(b.label == "Finish at-bat" for b in app.button)
                else "Continue to next pitch"
            )
            button(app, label).click().run()
            assert not app.exception
        else:
            raise AssertionError("Replay never completed")
        assert any(s.value == "At-bat complete" for s in app.subheader)
        button(app, "Restart this at-bat").click().run()
        assert any(b.label == "Fastball" for b in app.button)


def test_switching_keeps_each_attempt_independent(synthetic_replays):
    app = replay_app(synthetic_replays)
    button(app, "Breaking ball").click().run()
    app.selectbox[0].select_index(1).run()
    assert any(b.label == "Fastball" for b in app.button)
    assert not any(b.label == "Reveal the pitch" for b in app.button)
    app.selectbox[0].select_index(0).run()
    assert any(b.label == "Reveal the pitch" for b in app.button)
    assert any("breaking ball" in m.value for m in app.markdown)


def test_small_history_is_skipped_without_revealing_the_pitch(synthetic_replays):
    p = synthetic_replays["replays"][0]["pitches"][2]
    p["history"]["n"] = 5
    p["history"]["percent"] = None
    app = replay_app(synthetic_replays)
    button(app, "Fastball").click().run()
    assert any("Only 5 earlier pitches" in i.value for i in app.info)
    assert len(app.dataframe[0].value) == 2
    button(app, "Reveal the pitch").click().run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 3


def test_missing_real_data_gives_the_preparation_command(monkeypatch, tmp_path):
    import guess_next_pitch

    monkeypatch.setattr(guess_next_pitch, "BUNDLE", tmp_path / "absent.json")
    app = AppTest.from_string(
        "from guess_next_pitch import show_guess_next_pitch\nshow_guess_next_pitch()"
    ).run()
    assert not app.exception
    assert any("Prepare the historical replay demo" in info.value for info in app.info)
    assert app.code[0].value == "python scripts/build_pitch_replays.py --download"
