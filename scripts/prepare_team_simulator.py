"""Download real lineup metadata and full Dodgers batting exports for the simulator."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlencode

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from callup.replay_sources import fetch_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("docs/team-simulator-lineup.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path("data/raw/team_sim")
    root.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        game = config["lineup_game"]
        path = root / f"boxscore_{game}.json"
        if not path.exists():
            response = session.get(
                f"https://statsapi.mlb.com/api/v1/game/{game}/boxscore", timeout=30
            )
            response.raise_for_status()
            path.write_text(json.dumps(response.json(), indent=2))
        box = json.loads(path.read_text())
        team = next(t for t in box["teams"].values() if t["team"]["id"] == 119)
        ids = team["battingOrder"] + config["pitchers"] + config.get("bullpen", [])
        people_path = root / "people.json"
        if not people_path.exists() or not set(ids).issubset(
            {p["id"] for p in json.loads(people_path.read_text())["people"]}
        ):
            response = session.get(
                "https://statsapi.mlb.com/api/v1/people",
                params={"personIds": ",".join(map(str, ids))},
                timeout=30,
            )
            response.raise_for_status()
            people_path.write_text(json.dumps(response.json(), indent=2))
        for month, end in [(3, 31), (4, 30), (5, 31), (6, 30), (7, 31), (8, 31)]:
            url = "https://baseballsavant.mlb.com/statcast_search/csv?" + urlencode(
                {
                    "all": "true",
                    "hfGT": "R|",
                    "type": "details",
                    "player_type": "batter",
                    "team": "LAD",
                    "game_date_gt": f"2026-{month:02d}-01",
                    "game_date_lt": f"2026-{month:02d}-{end:02d}",
                }
            )
            print(f"Preparing Dodgers batting {month:02d}", flush=True)
            fetch_csv(root / f"lad_batting_2026_{month:02d}.csv.gz", url, session)
            pitcher_url = "https://baseballsavant.mlb.com/statcast_search/csv?" + urlencode(
                {
                    "all": "true",
                    "hfGT": "R|",
                    "type": "details",
                    "player_type": "pitcher",
                    "pitchers_lookup[]": config["pitchers"],
                    "game_date_gt": f"2026-{month:02d}-01",
                    "game_date_lt": f"2026-{month:02d}-{end:02d}",
                },
                doseq=True,
            )
            print(f"Preparing Padres starters {month:02d}", flush=True)
            fetch_csv(root / f"sd_pitching_2026_{month:02d}.csv.gz", pitcher_url, session)
        if config.get("bullpen"):
            bullpen_tag = hashlib.sha256(json.dumps(config["bullpen"]).encode()).hexdigest()[:10]
            for month, end in [(3, 31), (4, 30), (5, 31), (6, 30), (7, 31), (8, 31)]:
                url = "https://baseballsavant.mlb.com/statcast_search/csv?" + urlencode(
                    {
                        "all": "true",
                        "hfGT": "R|",
                        "type": "details",
                        "player_type": "pitcher",
                        "pitchers_lookup[]": config["bullpen"],
                        "game_date_gt": f"2026-{month:02d}-01",
                        "game_date_lt": f"2026-{month:02d}-{end:02d}",
                    },
                    doseq=True,
                )
                print(f"Preparing Padres bullpen {month:02d}", flush=True)
                fetch_csv(root / f"sd_bullpen_2026_{month:02d}_{bullpen_tag}.csv.gz", url, session)
    print("Official lineup and Dodgers batting history prepared.")


if __name__ == "__main__":
    main()
