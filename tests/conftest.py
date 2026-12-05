"""Explicitly invented data for offline replay interaction tests."""

from copy import deepcopy

import pytest


@pytest.fixture
def synthetic_replays():
    cases = [
        [
            (0, 0, "FF", "ball"),
            (1, 0, "SI", "ball"),
            (2, 0, "SL", "ball"),
            (3, 0, "FF", "called_strike"),
            (3, 1, "CH", "hit_into_play"),
        ],
        [
            (0, 0, "FF", "called_strike"),
            (0, 1, "CH", "called_strike"),
            (0, 2, "SL", "foul"),
            (0, 2, "SI", "hit_into_play"),
        ],
        [
            (0, 0, "FF", "ball"),
            (1, 0, "CH", "swinging_strike"),
            (1, 1, "FF", "ball"),
            (2, 1, "CH", "swinging_strike"),
            (2, 2, "FF", "ball"),
            (3, 2, "CH", "swinging_strike"),
        ],
    ]
    history = {
        "n": 30,
        "counts": {"Fastball": 18, "Breaking ball": 9, "Offspeed": 3, "Other": 0},
        "percent": {"Fastball": 60.0, "Breaking ball": 30.0, "Offspeed": 10.0, "Other": 0.0},
        "start": "2026-04-01",
        "end": "2026-08-31",
    }
    replays = []
    for i, case in enumerate(cases):
        pitches = []
        for number, (balls, strikes, code, description) in enumerate(case, 1):
            pitches.append(
                {
                    "game_pk": 100 + i,
                    "at_bat_number": 1,
                    "pitch_number": number,
                    "game_date": "2026-09-01",
                    "game_type": "R",
                    "pitcher": 200 + i,
                    "batter": 300 + i,
                    "stand": "R",
                    "balls": balls,
                    "strikes": strikes,
                    "pitch_type": code,
                    "pitch_name": f"Synthetic {code}",
                    "description": description,
                    "events": None,
                    "plate_x": 0.2,
                    "plate_z": 2.4,
                    "sz_bot": 1.6,
                    "sz_top": 3.4,
                    "release_speed": 90.0,
                    "history": deepcopy(history),
                }
            )
        pitches[-1]["events"] = ["single", "field_out", "strikeout"][i]
        replays.append(
            {
                "id": f"synthetic-{i}",
                "batter": f"Synthetic hitter {i}",
                "pitcher": f"Synthetic pitcher {i}",
                "date": "2026-09-01",
                "pause": [2, 2, 5][i],
                "pitches": pitches,
                "lesson": "Invented test case; no baseball finding.",
            }
        )
    return {"replays": replays, "sources": [], "minimum_history": 20}
