"""The demo preparation must remain safe to rerun and reject partial exports."""

import gzip
import hashlib
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from callup.replay_sources import REQUIRED, fetch_csv, queries
from scripts.build_pitch_replays import load


def test_queries_request_full_exports_and_only_the_selected_pitchers():
    replay, history = queries()
    assert parse_qs(urlparse(replay[1]).query)["team"] == ["MIL"]
    assert len(history) == 7
    for _, url in history:
        params = parse_qs(urlparse(url).query)
        assert params["pitchers_lookup[]"] == ["656849", "691725", "592332"]
        assert params["player_type"] == ["pitcher"]
        assert params["hfGT"] == ["R|"]


def test_good_cache_is_reused_and_invalid_response_preserves_it(tmp_path):
    path = tmp_path / "pitches.csv.gz"
    raw = pd.DataFrame([{c: 1 for c in REQUIRED}]).to_csv(index=False).encode()
    path.write_bytes(gzip.compress(raw))
    metadata = {"url": "test-url", "sha256_csv": hashlib.sha256(raw).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(metadata))

    def unexpected(*args, **kwargs):
        raise AssertionError("A validated cache should not hit the network")

    fetch_csv(path, "test-url", SimpleNamespace(get=unexpected))
    before = path.read_bytes()
    response = SimpleNamespace(content=b"game_pk\n1\n", raise_for_status=lambda: None)
    with pytest.raises(ValueError, match="full-export columns"):
        fetch_csv(path, "new-url", SimpleNamespace(get=lambda *a, **k: response))
    assert path.read_bytes() == before


def test_corrupt_cache_can_be_rebuilt(tmp_path):
    path = tmp_path / "pitches.csv.gz"
    path.write_bytes(b"not gzip")
    path.with_suffix(".json").write_text("{}")
    raw = pd.DataFrame([{c: 1 for c in REQUIRED}]).to_csv(index=False).encode()
    response = SimpleNamespace(content=raw, raise_for_status=lambda: None)
    fetch_csv(path, "test-url", SimpleNamespace(get=lambda *a, **k: response))
    assert gzip.decompress(path.read_bytes()) == raw


def test_identical_overlap_counts_once_but_conflicts_are_rejected(tmp_path):
    base = {
        "game_pk": 1,
        "at_bat_number": 1,
        "pitch_number": 1,
        "game_date": "2026-06-01",
        "pitch_type": "FF",
    }
    paths = [tmp_path / "a.csv", tmp_path / "b.csv"]
    for path in paths:
        pd.DataFrame([base]).to_csv(path, index=False)
    assert len(load(paths, list(base))) == 1
    pd.DataFrame([{**base, "pitch_type": "SL"}]).to_csv(paths[1], index=False)
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        load(paths, list(base))
