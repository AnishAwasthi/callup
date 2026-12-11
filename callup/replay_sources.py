"""Small public Statcast queries for the historical replay demo.

Downloaded CSVs, retrieval metadata and replay outputs belong in ignored data/.
"""

import gzip
import hashlib
import io
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

# IDs are fixed by docs/pitch-replay-selection.json, not a future player lookup.
PITCHERS = [656849, 691725, 592332]
REQUIRED = {
    "game_date",
    "game_pk",
    "at_bat_number",
    "pitch_number",
    "pitcher",
    "batter",
    "balls",
    "strikes",
    "pitch_type",
    "description",
    "game_type",
    "player_name",
    "pitch_name",
    "stand",
    "events",
    "plate_x",
    "plate_z",
    "sz_bot",
    "sz_top",
    "release_speed",
}


def queries():
    common = {"all": "true", "hfGT": "R|", "type": "details"}
    base = "https://baseballsavant.mlb.com/statcast_search/csv?"
    replays = (
        "brewers_2026_09.csv.gz",
        base
        + urlencode(
            {
                **common,
                "player_type": "batter",
                "team": "MIL",
                "game_date_gt": "2026-09-01",
                "game_date_lt": "2026-09-30",
            }
        ),
    )
    history = []
    for month, end in [(3, 31), (4, 30), (5, 31), (6, 30), (7, 31), (8, 31), (9, 27)]:
        params = {
            **common,
            "player_type": "pitcher",
            "game_date_gt": f"2026-{month:02d}-{25 if month == 3 else 1:02d}",
            "game_date_lt": f"2026-{month:02d}-{end:02d}",
            "pitchers_lookup[]": PITCHERS,
        }
        history.append((f"pitchers_2026_{month:02d}.csv.gz", base + urlencode(params, doseq=True)))
    return replays, history


def fetch_csv(path, url, session):
    metadata_path = path.with_suffix(".json")
    if path.exists() and metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
            raw = gzip.decompress(path.read_bytes())
            if metadata.get("url") == url and hashlib.sha256(raw).hexdigest() == metadata.get(
                "sha256_csv"
            ):
                return
        except (OSError, ValueError, EOFError):
            pass  # An incomplete cache can be safely rebuilt from its public URL.
    response = session.get(url, timeout=(15, 90))
    response.raise_for_status()
    raw = response.content
    frame = pd.read_csv(io.BytesIO(raw))
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Statcast response lacks required full-export columns: {sorted(missing)}")
    metadata = {
        "url": url,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "sha256_csv": hashlib.sha256(raw).hexdigest(),
        "rows": len(frame),
    }
    # Only replace an existing good download after parsing and validating the new one.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(gzip.compress(raw, mtime=0))
    os.replace(temporary, path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


def download_demo(directory=Path("data/raw/pitch_replay")):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    replay_query, history_queries = queries()
    with requests.Session() as session:
        session.headers["User-Agent"] = "Callup historical replay demo"
        for name, url in [replay_query, *history_queries]:
            print(f"Preparing {name}", flush=True)
            fetch_csv(directory / name, url, session)
            time.sleep(0.25)
    return [directory / replay_query[0]], [directory / name for name, _ in history_queries]
