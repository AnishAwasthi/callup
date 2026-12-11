"""Build the focused, generated Dodgers–Padres simulator from full Statcast data."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from callup.replay import KEY
from callup.team_simulation import prepare_team_simulation
from scripts.build_pitch_replays import load
from scripts.evaluate_pitch_replay_context import COLUMNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-broader-context",
        action="store_true",
        help="Also use the optional broader pitch-context export cache",
    )
    args = parser.parse_args()
    config = json.loads(Path("docs/team-simulator-lineup.json").read_text())
    root = Path("data/raw/team_sim")
    people = {p["id"]: p for p in json.loads((root / "people.json").read_text())["people"]}
    box = json.loads((root / f"boxscore_{config['lineup_game']}.json").read_text())
    team = next(t for t in box["teams"].values() if t["team"]["id"] == 119)
    lineup = [
        {
            "id": pid,
            "name": people[pid]["fullName"],
            "side": people[pid]["batSide"]["code"],
            "position": team["players"][f"ID{pid}"]["position"]["abbreviation"],
        }
        for pid in team["battingOrder"]
    ]
    pitchers = [
        {
            "id": pid,
            "name": people[pid]["fullName"],
            "hand": people[pid]["pitchHand"]["code"],
            "role": "bullpen" if pid in config.get("bullpen", []) else "starter",
        }
        for pid in config["pitchers"] + config.get("bullpen", [])
    ]
    columns = [
        *COLUMNS,
        "batter",
        "p_throws",
        "events",
        "plate_x",
        "plate_z",
        "sz_bot",
        "sz_top",
        "release_speed",
    ]
    hitter_paths = sorted(root.glob("lad_batting_*.csv.gz"))
    bullpen_tag = hashlib.sha256(json.dumps(config.get("bullpen", [])).encode()).hexdigest()[:10]
    pitcher_paths = sorted(root.glob("sd_pitching_*.csv.gz")) + sorted(
        root.glob(f"sd_bullpen_2026_*_{bullpen_tag}.csv.gz")
    )
    source_paths = [*pitcher_paths, *hitter_paths]
    hitters = load(hitter_paths, columns)
    padres = load(pitcher_paths, columns)
    # The fresh, complete Dodgers batting export is authoritative on overlap;
    # count those pitches once rather than double-counting two query views.
    inputs = [padres, hitters]
    if args.include_broader_context:
        broader_paths = sorted(Path("data/raw/pitch_context").glob("*.csv.gz"))
        source_paths = [*broader_paths, *source_paths]
        league = load(broader_paths, columns)
        inputs.insert(0, league)
    history = pd.concat(inputs, ignore_index=True).drop_duplicates(KEY, keep="last")
    bundle = prepare_team_simulation(history, lineup, pitchers, config["training_cutoff_exclusive"])
    bundle["data_scope"] = {
        "broader_context": args.include_broader_context,
        "description": "2026 Dodgers batting and selected Padres starters/relievers, before September",
    }
    bundle["lineup_source"] = {
        "game": config["lineup_game"],
        "date": config["lineup_date"],
        "url": config["lineup_url"],
    }
    bundle["sources"] = []
    for source in source_paths:
        sidecar = source.with_suffix(".json")
        metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        bundle["sources"].append(
            {
                "file": source.name,
                "url": metadata.get("url"),
                "retrieved_at_utc": metadata.get("retrieved_at_utc"),
                "sha256_csv": hashlib.sha256(gzip.decompress(source.read_bytes())).hexdigest(),
            }
        )
    path = Path("data/processed/team-simulator.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)
    print(
        f"Prepared {len(lineup)} Dodgers hitters and {len(pitchers)} Padres pitchers; {path.stat().st_size:,} bytes."
    )
    for pid in config["pitchers"] + config.get("bullpen", []):
        print(
            pid,
            [(b["name"], bundle["direct_matchups"][f"{pid}|{b['id']}"]["pitches"]) for b in lineup],
        )


if __name__ == "__main__":
    main()
