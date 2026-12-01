"""Build the shared player-season table for the profile and analysis."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from callup.contract import load

KEYS = ["player_id", "season"]
PROCESSED = ROOT / "data/processed"
ROSTER = ROOT / "data/shared/processed/hitter_seasons.csv"


def player_season_keys(frame: pd.DataFrame, source: str) -> pd.MultiIndex:
    if missing := set(KEYS) - set(frame.columns):
        raise ValueError(f"{source} is missing key columns: {sorted(missing)}")
    for column in KEYS:
        if frame[column].isna().any() or not pd.api.types.is_integer_dtype(frame[column]):
            raise ValueError(f"{source} must contain nonmissing integer {column} values")
    keys = pd.MultiIndex.from_frame(frame[KEYS])
    if keys.has_duplicates:
        duplicates = keys[keys.duplicated()].unique().tolist()[:5]
        raise ValueError(f"{source} has duplicate player-season keys: {duplicates}")
    return keys


def combine_features(
    roster: pd.DataFrame, basic: pd.DataFrame, batted: pd.DataFrame
) -> pd.DataFrame:
    """Keep every roster row and attach features by player ID and season."""
    roster_keys = player_season_keys(roster, "hitter_seasons.csv")
    combined = roster
    for source, features in [("features_basic.csv", basic), ("features_batted.csv", batted)]:
        keys = player_season_keys(features, source)
        unexpected = keys.difference(roster_keys)
        if len(unexpected):
            examples = unexpected.tolist()[:5]
            raise ValueError(f"{source} has player-season keys outside the roster: {examples}")
        overlap = combined.columns.intersection(features.columns).difference(KEYS)
        if len(overlap):
            raise ValueError(f"{source} would overwrite existing columns: {overlap.tolist()}")
        combined = combined.merge(features, on=KEYS, how="left", validate="one_to_one")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="Regenerate both input feature tables before joining."
    )
    args = parser.parse_args()

    if args.rebuild:
        for script in ("features_basic.py", "build_batted_features.py"):
            subprocess.run([sys.executable, ROOT / "scripts" / script], cwd=ROOT, check=True)

    roster = load(ROSTER)
    basic = pd.read_csv(PROCESSED / "features_basic.csv", dtype_backend="numpy_nullable")
    batted = pd.read_csv(PROCESSED / "features_batted.csv", dtype_backend="numpy_nullable")
    combined = combine_features(roster, basic, batted)
    output = PROCESSED / "player_features.csv"
    with TemporaryDirectory(dir=PROCESSED) as staging:
        candidate = Path(staging) / output.name
        combined.to_csv(candidate, index=False)
        candidate.replace(output)
    print(f"Saved {len(combined)} player-seasons to {output}")


if __name__ == "__main__":
    main()
