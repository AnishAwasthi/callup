#!/usr/bin/env python3
"""Cache bounded MLB Stats API requests for the AAA feature engineering release."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from callup.statsapi import BASE, USER_AGENT, StatsAPI

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/processed/aaa_predictors_v1/api_cache"


class ContextAPI(StatsAPI):
    """Use the system trust store via curl, retaining StatsAPI's URL cache."""

    def _fetch(self, url):
        try:
            result = subprocess.run(
                ["curl", "--fail", "--silent", "--show-error", "--retry", "2",
                 "--retry-max-time", "30", "--connect-timeout", "8", "--max-time", "15",
                 "--user-agent", USER_AGENT, url],
                capture_output=True, text=True, check=True, timeout=50,
            )
            payload = json.loads(result.stdout)
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Stats API response unavailable: {url} ({exc})") from exc
        self.live_calls += 1
        time.sleep(self.delay_s)
        return payload


def requests(players, years):
    ids = sorted(set(players))
    for start in range(0, len(ids), 50):
        batch = ids[start:start + 50]
        yield "people", {"personIds": ",".join(map(str, batch)), "fields": "people,id,birthDate"}
    for year in sorted(set(years)):
        yield "schedule", {"sportId": 11, "season": year, "gameType": "R",
                           "fields": "dates,date,games,gamePk,gameType,officialDate,venue,id,name,teams,home,away,team"}


def read_sources(players, years, *, offline=True):
    api = ContextAPI(CACHE, offline=offline)
    responses, audit = [], []
    for path, params in requests(players, years):
        url = f"{BASE}/{path}?{urllib.parse.urlencode(params)}"
        cache = api._cache_path(url)
        record = {"endpoint": path, "source_url": url, "cache_file": cache.name}
        try:
            payload = api.get(path, **params)
        except (FileNotFoundError, RuntimeError) as exc:
            audit.append({**record, "status": "unavailable", "detail": str(exc)})
            continue
        retrieved = datetime.fromtimestamp(cache.stat().st_mtime, tz=UTC).isoformat()
        audit.append({**record, "status": "cached", "retrieved_at_utc": retrieved})
        responses.append((path, params, payload, retrieved, url))
    return responses, pd.DataFrame(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Allow live requests for cache misses")
    args = parser.parse_args()
    cohort = pd.read_csv(ROOT / "data/shared/processed/hitter_seasons.csv", usecols=["player_id", "season"])
    _, report = read_sources(cohort.player_id, cohort.season, offline=not args.fetch)
    print(report[["endpoint", "status"]].value_counts().to_string())
