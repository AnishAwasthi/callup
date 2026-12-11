"""Experimental pitch-family forecast with a frozen, auditable training cutoff."""

import numpy as np

from callup.replay import CHOICES, FAMILIES, KEY

HITS = {"single", "double", "triple", "home_run"}


def _key(values):
    return "|".join(
        str(int(v)) if isinstance(v, (int, float, np.number)) else str(v) for v in values
    )


def _counts(frame, keys):
    groups = {}
    for values, part in frame.groupby(keys, sort=True):
        if not isinstance(values, tuple):
            values = (values,)
        groups[_key(values)] = [int(part.family.eq(c).sum()) for c in CHOICES]
    return groups


def fit_sequence_model(history, cutoff="2026-09-01"):
    frame = (
        history.loc[
            history.game_date.lt(cutoff)
            & history.game_type.eq("R")
            & ~history.description.isin(["automatic_ball", "automatic_strike"])
        ]
        .drop_duplicates(KEY)
        .copy()
    )
    frame["family"] = frame.pitch_type.map(FAMILIES)
    frame = frame.loc[frame.family.notna()].sort_values(KEY)
    if frame.empty:
        raise ValueError("No earlier pitches available to fit the sequence forecast.")
    group = frame.groupby(["game_pk", "at_bat_number"])
    frame["previous"] = group.family.shift()
    consecutive = group.pitch_number.shift().add(1).eq(frame.pitch_number)
    frame.loc[~consecutive, "previous"] = "Unknown previous"
    frame.loc[frame.pitch_number.eq(1), "previous"] = "First pitch"
    keys = ["pitcher", "stand", "balls", "strikes"]
    usage = {}
    benchmarks = {}
    for values, part in frame.groupby(["pitcher", "stand"]):
        usage[_key(values)] = {
            "n": len(part),
            "types": [
                {"code": str(code), "n": int(n)}
                for code, n in part.pitch_type.value_counts().items()
            ],
        }
    for values, part in frame.groupby([*keys, "family"]):
        benchmarks[_key(values)] = {"n": len(part), "hits": int(part.events.isin(HITS).sum())}
    return {
        "cutoff_exclusive": cutoff,
        "start": str(frame.game_date.min()),
        "last_game": str(frame.game_date.max()),
        "training_pitches": len(frame),
        "families": list(CHOICES),
        "global": [int(frame.family.eq(c).sum()) for c in CHOICES],
        "arsenal": _counts(frame, ["pitcher", "stand"]),
        "counts": _counts(frame, keys),
        "sequence": _counts(frame, [*keys, "previous"]),
        "usage": usage,
        "hit_benchmarks": benchmarks,
        "strengths": {"arsenal": 20, "count": 20, "sequence": 40},
        "status": "Experimental; family probabilities, not a validated hit model",
    }


def forecast(model, pitch, previous=None):
    if pitch["game_date"] < model["cutoff_exclusive"]:
        raise ValueError("The forecast cutoff must be before the replay.")
    global_counts = np.array(model["global"], dtype=float)
    prior = global_counts / global_counts.sum()
    arsenal_key = _key([pitch["pitcher"], pitch["stand"]])
    count_key = _key([pitch["pitcher"], pitch["stand"], pitch["balls"], pitch["strikes"]])
    n_count = n_sequence = 0
    for name, key, strength in [
        ("arsenal", arsenal_key, model["strengths"]["arsenal"]),
        ("counts", count_key, model["strengths"]["count"]),
    ]:
        counts = np.array(model[name].get(key, [0, 0, 0]), dtype=float)
        prior = (counts + strength * prior) / (counts.sum() + strength)
        if name == "counts":
            n_count = int(counts.sum())
    if previous in CHOICES:
        counts = np.array(model["sequence"].get(count_key + "|" + previous, [0, 0, 0]), dtype=float)
        strength = model["strengths"]["sequence"]
        prior = (counts + strength * prior) / (counts.sum() + strength)
        n_sequence = int(counts.sum())
    return {
        "probabilities": {c: float(p) for c, p in zip(CHOICES, prior, strict=True)},
        "count_sample": n_count,
        "sequence_sample": n_sequence,
        "previous": previous,
        "cutoff": model["cutoff_exclusive"],
    }
