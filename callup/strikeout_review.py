"""Shared retrospective scoring utilities, with no experimental model imports."""

import numpy as np

from callup.strikeout import KEYS


def attach_frozen_outcomes(predictions, outcomes):
    """Join only the assembled next-season counts and retain zero-PA participation."""
    outcome_keys = [*KEYS, "outcome_year"]
    if (not outcomes["season"].eq(2025).all() or not outcomes["outcome_year"].eq(2026).all()
            or len(predictions) != len(outcomes)):
        raise ValueError("Expected the complete assembled 2025 AAA to 2026 MLB cohort")
    out = predictions.merge(outcomes, on=outcome_keys, how="left", validate="one_to_one")
    pa, k = out["mlb_pa"], out["mlb_k"]
    if pa.isna().any() or k.isna().any() or (k.lt(0) | pa.lt(k)).any():
        raise ValueError("Outcome keys or K/PA counts differ from the frozen cohort")
    return out.assign(reached_mlb=pa.gt(0), target=k / pa.replace(0, np.nan))


def cluster_weights(ids, seed=21):
    players, inverse = np.unique(ids, return_inverse=True)
    if len(players) == 0:
        raise ValueError("Cannot resample an empty group")
    p = np.full(len(players), 1 / len(players))
    weights = np.random.default_rng(seed).multinomial(len(players), p, size=2000)
    return weights[:, inverse].astype(float)


def interval(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else None


def uncertainty(rows):
    w = cluster_weights(rows["player_id"])
    return w / w.sum(axis=1, keepdims=True)


def influence(rows, model, ref):
    y = rows["target"]
    gain = 100 * ((rows[ref] - y).abs() - (rows[model] - y).abs())
    improved, worsened = gain.gt(1e-9), gain.lt(-1e-9)
    top = gain[gain.gt(1e-9)].nlargest(5)
    remaining = gain.drop(index=top.index)
    crosses = (rows[ref] - y) * (rows[model] - y) < 0
    return {
        "improved": int(improved.sum()), "worsened": int(worsened.sum()),
        "tied": int((~improved & ~worsened).sum()), "share_improved": improved.mean(),
        "share_improved_ci": interval(uncertainty(rows) @ improved.to_numpy(dtype=float)),
        "median_gain": gain.median(), "total_gain": gain.sum(), "top5_sum": top.sum(),
        "gain_without_top5": remaining.mean() if len(remaining) else None,
        "crossed_actual": int(crosses.sum()), "crossed_and_worsened": int((crosses & worsened).sum()),
    }
