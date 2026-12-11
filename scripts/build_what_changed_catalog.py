"""Build the offline What Changed? hitter catalog and MLB same-day order reference."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from callup.statsapi import StatsAPI
from dashboard_what_changed import GAME_ORDER, HITTER_COVERAGE, validated_pas
from pitch_intelligence import COLUMNS


def main():
    api = StatsAPI()
    catalog = []
    game_order = []
    for path in sorted(Path("data/shared/pitches").glob("mlb_*.csv.gz")):
        season = int(path.name[4:8])
        pitches = pd.read_csv(path, usecols=[*COLUMNS, "woba_value", "woba_denom"])
        people = api.get("sports/1/players", season=season)["people"]
        names = {person["id"]: person["fullName"] for person in people}
        schedule = api.get("schedule", sportId=1, season=season)
        doubleheaders = {
            (day["date"], game["gamePk"]): game["gameNumber"]
            for day in schedule["dates"]
            for game in day["games"]
            if game["doubleHeader"] in {"Y", "S"}
        }
        eligible = 0
        for batter, rows in pitches.groupby("batter"):
            terminal, _, games, _ = validated_pas(rows)
            if len(terminal) >= 100:
                catalog.append((season, batter, names[batter], len(terminal)))
                eligible += 1
            same_day = games.loc[games.duplicated("game_date", keep=False)]
            for date, group in same_day.groupby("game_date"):
                order = [(date, game, doubleheaders[date, game]) for game in group.game_pk]
                if sorted(number for _, _, number in order) != [1, 2]:
                    raise ValueError(f"Ambiguous game order for hitter {batter} on {date}")
                game_order.extend(order)
        print(f"{season}: {eligible}/{pitches.batter.nunique()} hitters with at least 100 valid PA")
    pd.DataFrame(catalog, columns=["season", "batter", "name", "valid_pa"]).to_csv(
        HITTER_COVERAGE, index=False
    )
    pd.DataFrame(sorted(set(game_order)), columns=["game_date", "game_pk", "game_number"]).to_csv(
        GAME_ORDER, index=False
    )


if __name__ == "__main__":
    main()
