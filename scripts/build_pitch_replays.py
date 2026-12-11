"""Build a small, auditable replay bundle from full Statcast CSV exports."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from callup.replay import KEY, complete_at_bat, historical_mix
from callup.replay_sources import download_demo

BASE = [
    "game_date",
    "game_pk",
    "at_bat_number",
    "pitch_number",
    "pitcher",
    "batter",
    "player_name",
    "stand",
    "balls",
    "strikes",
    "pitch_type",
    "pitch_name",
    "description",
    "events",
    "game_type",
    "plate_x",
    "plate_z",
    "sz_bot",
    "sz_top",
    "release_speed",
]


def load(paths, columns):
    if not paths:
        raise ValueError("At least one full Statcast CSV is required.")
    frame = pd.concat([pd.read_csv(p, usecols=columns) for p in sorted(paths)], ignore_index=True)
    # Repeated downloads may overlap. Identical rows count once; conflicting
    # revisions need an explicit source choice rather than silent first-row wins.
    duplicates = frame.loc[frame.duplicated(KEY, keep=False)]
    if len(duplicates) and duplicates.groupby(KEY).nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting duplicate pitches; select one consistent source export.")
    if frame[KEY + ["game_date"]].isna().any().any():
        raise ValueError("Missing game date or pitch identity in full Statcast export.")
    frame["game_date"] = pd.to_datetime(
        frame.game_date, format="%Y-%m-%d", errors="raise"
    ).dt.strftime("%Y-%m-%d")
    return frame.drop_duplicates(KEY)


def build(replay_paths, history_paths, selection):
    candidates = load(replay_paths, BASE).sort_values(["game_date", *KEY])
    history = load(
        history_paths,
        [
            "game_date",
            *KEY,
            "pitcher",
            "stand",
            "balls",
            "strikes",
            "pitch_type",
            "description",
            "player_name",
            "game_type",
        ],
    )
    if len(selection) != 3:
        raise ValueError("Select exactly three different at-bats.")
    candidates = candidates.loc[candidates.game_type == "R"]
    history = history.loc[history.game_type == "R"]
    result = []
    for choice in selection:
        pitches = candidates.loc[
            (candidates.game_pk == choice["game_pk"])
            & (candidates.at_bat_number == choice["at_bat_number"])
        ]
        if not complete_at_bat(pitches):
            raise ValueError(f"Incomplete or unsupported at-bat: {choice}")
        pitches = pitches.sort_values("pitch_number")
        featured = pitches.loc[pitches.pitch_number == choice["pitch_number"]]
        if len(featured) != 1:
            raise ValueError(f"Featured pitch not found: {choice}")
        target = featured.iloc[0]
        if [int(target.balls), int(target.strikes)] != choice["count"]:
            raise ValueError(f"Featured count changed: {choice}")
        if historical_mix(history, target)["percent"] is None:
            raise ValueError(f"Insufficient earlier history: {choice}")
        pitcher_rows = history.loc[history.pitcher == target.pitcher, "player_name"].dropna()
        pitcher = pitcher_rows.iloc[0] if len(pitcher_rows) else str(target.pitcher)
        records = json.loads(pitches.to_json(orient="records"))
        for record in records:
            record["history"] = historical_mix(history, record)
        result.append(
            {
                "id": f"{choice['game_pk']}-{choice['at_bat_number']}",
                "batter": str(target.player_name),
                "pitcher": pitcher,
                "date": str(target.game_date),
                "pause": int(target.pitch_number) - 1,
                "lesson": choice["lesson"],
                "pitches": records,
            }
        )
    if len(result) != 3 or len({r["id"] for r in result}) != 3:
        raise ValueError("Select exactly three different at-bats.")
    sources = []
    for path in sorted(set(replay_paths + history_paths)):
        sidecar = path.with_suffix(".json")
        metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        sources.append(
            {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "url": metadata.get("url"),
                "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            }
        )
    return {
        "minimum_history": 20,
        "history_scope": {
            "games": "Regular season",
            "cutoff": "Strictly before each featured game date",
            "source_start": str(history.game_date.min()),
            "source_end": str(history.game_date.max()),
        },
        "sources": sources,
        "replays": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", nargs="+", type=Path)
    parser.add_argument("--history", nargs="+", type=Path)
    parser.add_argument(
        "--download", action="store_true", help="Download the small public demo inputs"
    )
    parser.add_argument("--selection", type=Path, default=Path("docs/pitch-replay-selection.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/pitch-replays.json"))
    args = parser.parse_args()
    if args.download:
        if args.replays or args.history:
            parser.error("Use either --download or explicit --replays and --history inputs.")
        args.replays, args.history = download_demo()
    if not args.replays or not args.history:
        parser.error("Supply --download, or both --replays and --history full CSV exports.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            build(args.replays, args.history, json.loads(args.selection.read_text())),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(payload)
    temporary.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
