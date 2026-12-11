"""Presentation-only calculations; no model fitting or outcome imputation."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from callup.player_feature_settings import FEATURE_STAT_GROUPS
from player_display_settings import STAT_GROUPS as BASE_GROUPS

STAT_GROUPS = {**BASE_GROUPS, **FEATURE_STAT_GROUPS}
SETTINGS = {key: meta for group in STAT_GROUPS.values() for key, meta in group.items()}
SETTINGS["batting_avg"] = {
    "label": "Batting average",
    "unit": "decimal",
    "decimals": 3,
    "description": "Hits divided by official at-bats.",
}
SETTINGS["batting_avg"]["baseball_decimal"] = True
if "mlb_woba" in SETTINGS:
    SETTINGS["mlb_woba"] = {**SETTINGS["mlb_woba"], "baseball_decimal": True}
SCOUT = [
    "batting_avg",
    "aaa_hr",
    "k_pct",
    "bb_pct",
    "contact_rate",
    "hard_hit_rate",
    "ev_mean",
    "ev_p90",
]
SHORT = {
    "batting_avg": "AVG",
    "aaa_pa": "PA",
    "aaa_hr": "HR",
    "aaa_hits": "H",
    "aaa_ab": "AB",
    "k_pct": "K%",
    "bb_pct": "BB%",
    "swing_rate": "Swing%",
    "contact_rate": "Contact%",
    "hard_hit_rate": "Hard-hit%",
    "ev_mean": "Avg EV",
    "ev_p90": "EV90",
    "ev_max": "Max EV",
    "la_mean": "Avg LA",
}
DEFAULT_DATA_PATH = Path("data/shared/processed/hitter_seasons.csv")
DEFAULT_FEATURES_PATH = Path("data/processed/player_features.csv")


def data_paths(base=None, features=None):
    """The roster and combined-feature paths, from arguments, environment or defaults."""
    base = Path(base or os.getenv("CALLUP_DATA_PATH", str(DEFAULT_DATA_PATH)))
    features = Path(features or os.getenv("CALLUP_FEATURES_PATH", str(DEFAULT_FEATURES_PATH)))
    return base, features


def load_data(base=None, features=None):
    base, features = data_paths(base, features)
    # Combined table is authoritative by default. Explicit base overrides retain
    # the original app's merge behavior for fixtures and custom deployments.
    combined = features.is_file() and {"player_id", "season", "name"}.issubset(
        pd.read_csv(features, nrows=0).columns
    )
    primary = features if combined and "CALLUP_DATA_PATH" not in os.environ else base
    df = pd.read_csv(primary)
    keys = ["player_id", "season"]
    if not set(keys + ["name"]).issubset(df):
        raise ValueError("Player data requires player_id, season and name.")
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError("Missing or duplicate player-season keys.")
    if primary == base and features.is_file() and features.resolve() != base.resolve():
        extra = pd.read_csv(features)
        if set(keys).issubset(extra):
            cols = [c for c in extra if c not in df]
            df = df.merge(extra[keys + cols], on=keys, how="left", validate="one_to_one")
    for old, new in [("K_rate", "k_pct"), ("BB_rate", "bb_pct")]:
        if new not in df and old in df:
            df[new] = df[old]
    for c, meta in SETTINGS.items():
        if c in df and meta.get("unit") != "boolean":
            df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if {"aaa_hits", "aaa_ab"}.issubset(df):
        df["batting_avg"] = df.aaa_hits / df.aaa_ab.where(df.aaa_ab > 0)
    return df


def format_stat(value, settings):
    if pd.isna(value):
        return "—"
    unit = settings.get("unit", "count")
    if unit == "boolean":
        return {"true": "Yes", "false": "No", "1": "Yes", "0": "No", "1.0": "Yes", "0.0": "No"}.get(
            str(value).lower(), "—"
        )
    try:
        v = float(value)
        if not np.isfinite(v):
            return "—"
    except (ValueError, TypeError):
        return str(value)
    d = settings.get("decimals", 0)
    if unit == "percentage":
        return f"{v:.{d}%}"
    if unit == "decimal":
        formatted = f"{v:.{d}f}"
        if settings.get("baseball_decimal") and 0 <= v < 1:
            return formatted.lstrip("0")
        return formatted
    return f"{v:,.0f}"


def fmt(record, key):
    return format_stat(record.get(key, np.nan), SETTINGS[key])


def numeric_options(df):
    historical = STAT_GROUPS["Historical MLB Outcomes"]
    return {
        k: v
        for k, v in SETTINGS.items()
        if k not in historical and k in df and v.get("unit") != "boolean" and df[k].notna().any()
    }


def qualified(df, season, minimum_pa):
    result = df.loc[df.season.eq(season)]
    if "aaa_pa" in result:
        result = result.loc[result.aaa_pa.ge(minimum_pa)]
    return result


def percentiles(record, peers):
    rows = []
    for key in SCOUT:
        if key not in peers or pd.isna(record.get(key)):
            continue
        values = peers[key].dropna()
        if len(values) < 2:
            continue
        v = record[key]
        lower = values.gt(v) if key == "k_pct" else values.lt(v)
        p = 100 * (lower.sum() + 0.5 * values.eq(v).sum()) / len(values)
        rows.append(
            {
                "key": key,
                "metric": SHORT.get(key, key),
                "percentile": p,
                "value": fmt(record, key),
                "median": format_stat(values.median(), SETTINGS[key]),
                "n": len(values),
            }
        )
    return pd.DataFrame(rows, columns=["key", "metric", "percentile", "value", "median", "n"])


def ranked(df, metric, ascending=False):
    out = (
        df.dropna(subset=[metric])
        .sort_values([metric, "name", "player_id"], ascending=[ascending, True, True])
        .copy()
    )
    out["Rank"] = out[metric].rank(method="min", ascending=ascending).astype(int)
    return out
