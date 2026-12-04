"""Exploratory temporal check of count/side and previous-family pitch frequencies.

This does not train or change the demo. July selects smoothing strength; August
is the holdout. September's curated surprise examples are excluded from both.
"""

import argparse
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from callup.replay import CHOICES, FAMILIES, KEY
from callup.replay_sources import fetch_csv
from scripts.build_pitch_replays import load

COLUMNS = [
    "game_date",
    *KEY,
    "pitcher",
    "stand",
    "balls",
    "strikes",
    "pitch_type",
    "description",
    "game_type",
]
COUNT_KEYS = ["pitcher", "stand", "balls", "strikes"]


def probabilities(training, query, keys, prior, strength):
    counts = training.groupby([*keys, "family"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=CHOICES, fill_value=0)
    counts = counts.reindex(pd.MultiIndex.from_frame(query[keys])).fillna(0).to_numpy()
    n = counts.sum(axis=1)
    return (counts + strength * prior) / (n[:, None] + strength), n


def predictions(training, query, count_strength=20, sequence_strength=80):
    global_mix = training.family.value_counts(normalize=True).reindex(CHOICES, fill_value=0)
    prior = np.tile(global_mix.to_numpy(), (len(query), 1))
    arsenal, _ = probabilities(training, query, ["pitcher", "stand"], prior, 20)
    count, n_count = probabilities(training, query, COUNT_KEYS, arsenal, count_strength)
    sequence, n_sequence = probabilities(
        training, query, [*COUNT_KEYS, "previous"], count, sequence_strength
    )
    # No previous pitch exists on the first pitch. Reapplying a second blend
    # there would change smoothing without adding sequence information.
    known_previous = query.previous.isin(CHOICES).to_numpy()
    sequence[~known_previous] = count[~known_previous]
    return {"arsenal": arsenal, "count_side": count, "previous_family": sequence}, {
        "count_side": n_count,
        "previous_family": n_sequence,
    }


def losses(query, predicted):
    truth = pd.Categorical(query.family, categories=CHOICES).codes
    return {
        "log_loss": -np.log(predicted[np.arange(len(query)), truth]),
        "brier": ((predicted - np.eye(3)[truth]) ** 2).sum(axis=1),
        "accuracy": (predicted.argmax(axis=1) == truth).astype(float),
    }


def bootstrap(query, difference, replicates=5000):
    result = {}
    for label in ["game_pk", "pitcher"]:
        frame = pd.DataFrame({"cluster": query[label].to_numpy(), "difference": difference})
        clusters = frame.groupby("cluster").difference.agg(["sum", "size"]).to_numpy()
        rng = np.random.default_rng(20)
        values = []
        for _ in range(replicates):
            sample = clusters[rng.integers(0, len(clusters), len(clusters))]
            values.append(sample[:, 0].sum() / sample[:, 1].sum())
        result[label] = {
            "clusters": len(clusters),
            "replicates": replicates,
            "mean_log_loss_difference": float(difference.mean()),
            "percentile_95_interval": np.quantile(values, [0.025, 0.975]).tolist(),
        }
    return result


def sensitivity(history, bundle):
    results = []
    for replay in bundle["replays"]:
        target = replay["pitches"][replay["pause"]]
        prior = history.loc[
            (history.game_date < replay["date"])
            & history.pitcher.eq(target["pitcher"])
            & history.stand.eq(target["stand"])
            & history.balls.eq(target["balls"])
            & history.strikes.eq(target["strikes"])
        ].copy()
        prior["family"] = prior.pitch_type.map(FAMILIES).fillna("Other")
        record = {"id": replay["id"], "windows": []}
        for days in [None, 90, 60, 30]:
            cutoff = (
                (pd.Timestamp(replay["date"]) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
                if days
                else "0000-00-00"
            )
            sample = prior.loc[prior.game_date >= cutoff]
            n = len(sample)
            counts = {str(k): int(v) for k, v in sample.family.value_counts().items()}
            leading = max(counts, key=counts.get) if n else None
            interval = None
            if n:
                p, z = counts[leading] / n, 1.96
                center = (p + z * z / (2 * n)) / (1 + z * z / n)
                width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
                interval = [100 * (center - width), 100 * (center + width)]
            record["windows"].append(
                {"days": days, "n": n, "counts": counts, "leading": leading, "wilson_95": interval}
            )
        results.append(record)
    return results


def evaluate(history, bundle):
    history = history.loc[
        history.game_type.eq("R")
        & history.game_date.between("2026-01-01", "2026-12-31")
        & ~history.description.isin(["automatic_ball", "automatic_strike"])
    ].copy()
    frame = history.assign(family=history.pitch_type.map(FAMILIES))
    frame = frame.loc[frame.family.notna()].sort_values(KEY)
    group = frame.groupby(["game_pk", "at_bat_number"])
    frame["previous"] = group.family.shift()
    consecutive = group.pitch_number.shift().add(1).eq(frame.pitch_number)
    frame.loc[~consecutive, "previous"] = "Unknown previous"
    frame.loc[frame.pitch_number.eq(1), "previous"] = "First pitch"
    training = frame.loc[frame.game_date.lt("2026-07-01")]
    validation = frame.loc[frame.game_date.between("2026-07-01", "2026-07-31")]
    refit = frame.loc[frame.game_date.lt("2026-08-01")]
    test = frame.loc[frame.game_date.between("2026-08-01", "2026-08-31")]
    if any(part.empty for part in [training, validation, test]):
        raise ValueError("This exploratory check needs 2026 training, July, and August exports.")
    count_grid, sequence_grid = {}, {}
    for strength in [5, 10, 20, 40, 80]:
        predicted, _ = predictions(training, validation, count_strength=strength)
        count_grid[strength] = float(losses(validation, predicted["count_side"])["log_loss"].mean())
    count_strength = min(count_grid, key=count_grid.get)
    for strength in [5, 10, 20, 40, 80, 160, 320]:
        predicted, _ = predictions(training, validation, count_strength, strength)
        sequence_grid[strength] = float(
            losses(validation, predicted["previous_family"])["log_loss"].mean()
        )
    sequence_strength = min(sequence_grid, key=sequence_grid.get)
    predicted, samples = predictions(refit, test, count_strength, sequence_strength)
    metrics = {
        name: {key: float(values.mean()) for key, values in losses(test, p).items()}
        for name, p in predicted.items()
    }
    for name, n in samples.items():
        metrics[name]["median_sample"] = float(np.median(n))
        metrics[name]["coverage"] = {
            cutoff: float((n >= cutoff).mean()) for cutoff in [10, 20, 30, 50]
        }
    difference = (
        losses(test, predicted["previous_family"])["log_loss"]
        - losses(test, predicted["count_side"])["log_loss"]
    )
    window_experiment = []
    for days in [None, 90, 60, 30]:
        start = (
            (pd.Timestamp("2026-08-01") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
            if days
            else "2026-01-01"
        )
        window_training = frame.loc[frame.game_date.between(start, "2026-07-31")]
        window_predictions, window_samples = predictions(
            window_training, test, count_strength, sequence_strength
        )
        metrics_window = {
            key: float(values.mean())
            for key, values in losses(test, window_predictions["count_side"]).items()
        }
        window_experiment.append(
            {
                "days": days,
                "train_start": start,
                "train_pitches": len(window_training),
                **metrics_window,
                "coverage20": float((window_samples["count_side"] >= 20).mean()),
            }
        )
    return {
        "scope": "Available 2026 regular-season opposing-pitcher exports; supported pitch families only",
        "training_pitches": len(training),
        "validation_pitches": len(validation),
        "refit_pitches": len(refit),
        "test_pitches": len(test),
        "training_pitchers": int(training.pitcher.nunique()),
        "test_pitchers": int(test.pitcher.nunique()),
        "count_strength": count_strength,
        "sequence_strength": sequence_strength,
        "validation_log_loss": {"count": count_grid, "sequence": sequence_grid},
        "test": metrics,
        "paired_bootstrap": bootstrap(test, difference),
        "fixed_training_window_experiment": window_experiment,
        "replay_window_sensitivity": sensitivity(history, bundle),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", nargs="+", type=Path)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch the broader research inputs (about 100 MB compressed)",
    )
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("docs/pitch-context-sources.json")
    )
    parser.add_argument("--bundle", type=Path, default=Path("data/processed/pitch-replays.json"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/replay-context-evaluation.json")
    )
    args = parser.parse_args()
    if args.download:
        if args.history:
            parser.error("Use --download or explicit --history inputs.")
        directory = Path("data/raw/pitch_context")
        directory.mkdir(parents=True, exist_ok=True)
        sources = json.loads(args.source_manifest.read_text())
        with requests.Session() as session:
            for source in sources:
                print(f"Preparing {source['file']}", flush=True)
                fetch_csv(directory / source["file"], source["url"], session)
        args.history = [directory / source["file"] for source in sources]
    if not args.history:
        parser.error("Supply --download or --history full Statcast exports.")
    report = evaluate(load(args.history, COLUMNS), json.loads(args.bundle.read_text()))
    report["inputs"] = [
        {
            "file": path.name,
            "sha256_csv": hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()
            if path.suffix == ".gz"
            else hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(args.history)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)
    print(
        json.dumps(
            {
                "count_strength": report["count_strength"],
                "sequence_strength": report["sequence_strength"],
                "test": report["test"],
                "paired_bootstrap": report["paired_bootstrap"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
