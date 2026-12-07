"""Temporal component audit: train before August, evaluate August observations.

This checks factual forecasts under historical behavior, not causal preset effects
or game-level run calibration. All learned inputs obey the earlier cutoff.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from callup.replay import FAMILIES, KEY
from callup.team_simulation import (
    OUTCOMES,
    call_region,
    location_zone,
    prepare_team_simulation,
    swing_result,
)
from scripts.build_pitch_replays import load
from scripts.evaluate_pitch_replay_context import COLUMNS


def binary_metrics(y, probabilities):
    y, p = np.asarray(y), np.clip(np.asarray(probabilities), 1e-9, 1 - 1e-9)
    return (
        {
            "n": len(y),
            "actual_rate": float(y.mean()),
            "predicted_rate": float(p.mean()),
            "brier": float(np.mean((y - p) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        }
        if len(y)
        else {"n": 0}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed/manager-audit.json"))
    parser.add_argument("--train-cutoff", default="2026-08-01")
    parser.add_argument("--evaluation-end", default="2026-09-01")
    args = parser.parse_args()
    prepared = json.loads(Path("data/processed/team-simulator.json").read_text())
    root = Path("data/raw/team_sim")
    paths = [
        root / source["file"]
        for source in prepared["sources"]
        if source["file"].endswith(".csv.gz")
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
    history = load(paths, columns).drop_duplicates(KEY, keep="last")
    bundle = prepare_team_simulation(
        history, prepared["lineup"], prepared["pitchers"], args.train_cutoff
    )
    test = history.loc[
        history.game_date.ge(args.train_cutoff)
        & history.game_date.lt(args.evaluation_end)
        & history.game_type.eq("R")
    ].copy()
    test["family"] = test.pitch_type.map(FAMILIES)
    valid = (
        np.isfinite(test[["plate_x", "plate_z", "sz_bot", "sz_top"]].to_numpy(dtype=float)).all(
            axis=1
        )
        & test.sz_top.gt(test.sz_bot)
        & test.family.notna()
    )
    test = test.loc[valid].copy()
    test["z"] = (test.plate_z - test.sz_bot) / (test.sz_top - test.sz_bot)
    test["zone"] = [location_zone(x, z) for x, z in zip(test.plate_x, test.z, strict=True)]
    test["result"] = test.apply(swing_result, axis=1)
    eligible = {
        "ball",
        "blocked_ball",
        "called_strike",
        "swinging_strike",
        "swinging_strike_blocked",
        "foul",
        "foul_tip",
        "hit_into_play",
    }
    hitters = {h["id"] for h in bundle["lineup"]}
    pitchers = {p["id"] for p in bundle["pitchers"]}
    swing = test.loc[test.batter.isin(hitters) & test.description.isin(eligible)]
    y, cellp, flatp = [], [], []
    for r in swing.itertuples():
        cell = bundle["swing_behavior"]["profiles"][
            f"{r.batter}|{r.p_throws}|{r.balls}|{r.strikes}|{r.family}|{r.zone}"
        ]
        total = bundle["swing_behavior"]["summaries"][f"{r.batter}|{r.p_throws}"]["all"]
        y.append(
            r.description
            in {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play"}
        )
        cellp.append(cell["probability"])
        flatp.append((total["swings"] + 0.5) / (total["pitches"] + 1))
    takes = test.loc[
        test.pitcher.isin(pitchers)
        & test.description.isin({"ball", "blocked_ball", "called_strike"})
    ]
    calls, geometric, empirical = [], [], []
    for r in takes.itertuples():
        region = call_region(r.plate_x, r.z)
        cell = bundle["called_strikes"][f"{r.pitcher}|{r.stand}|{r.balls}|{r.strikes}|{region}"]
        calls.append(r.description == "called_strike")
        geometric.append(r.zone != "outside")
        empirical.append(cell["probability"])
    swings = test.loc[test.batter.isin(hitters) & test.pitcher.isin(pitchers) & test.result.notna()]
    oldloss, newloss = [], []
    for r in swings.itertuples():
        index = OUTCOMES.index(r.result)
        key = f"{r.pitcher}|{r.batter}|{r.family}|{r.zone}"
        old = bundle["matchups"][key]["probabilities"][index]
        new = bundle["count_matchups"][f"{key}|{r.balls}|{r.strikes}"]["probabilities"][index]
        oldloss.append(-np.log(max(old, 1e-9)))
        newloss.append(-np.log(max(new, 1e-9)))
    # Validate pitcher-only outcome components on a broader held-out cohort.
    from callup.team_simulation import _groups

    train = history.loc[history.game_date.lt(args.train_cutoff) & history.game_type.eq("R")].copy()
    train["family"] = train.pitch_type.map(FAMILIES)
    valid_train = (
        np.isfinite(train[["plate_x", "plate_z", "sz_bot", "sz_top"]].to_numpy(dtype=float)).all(
            axis=1
        )
        & train.sz_top.gt(train.sz_bot)
        & train.family.notna()
    )
    train = train.loc[valid_train].copy()
    train["z"] = (train.plate_z - train.sz_bot) / (train.sz_top - train.sz_bot)
    train["zone"] = [location_zone(x, z) for x, z in zip(train.plate_x, train.z, strict=True)]
    train["result"] = train.apply(swing_result, axis=1)
    train = train.loc[train.result.notna()]
    gg = _groups(train, ["family", "zone"])
    pg = _groups(train, ["pitcher", "stand", "family", "zone"])
    cg = _groups(train, ["pitcher", "stand", "family", "zone", "balls", "strikes"])
    all_prior = np.array([train.result.eq(o).sum() for o in OUTCOMES], dtype=float)
    all_prior /= all_prior.sum()
    component_old, component_count = [], []
    for r in test.loc[test.pitcher.isin(pitchers) & test.result.notna()].itertuples():
        prior = gg.get(f"{r.family}|{r.zone}", all_prior)
        prior = prior / prior.sum()
        key = f"{r.pitcher}|{r.stand}|{r.family}|{r.zone}"
        pc = pg.get(key, np.zeros(len(OUTCOMES)))
        base = (pc + 30 * prior) / (pc.sum() + 30)
        cc = cg.get(f"{key}|{r.balls}|{r.strikes}", np.zeros(len(OUTCOMES)))
        count = (cc + 40 * base) / (cc.sum() + 40)
        i = OUTCOMES.index(r.result)
        component_old.append(-np.log(max(base[i], 1e-9)))
        component_count.append(-np.log(max(count[i], 1e-9)))
    result = {
        "training_cutoff_exclusive": args.train_cutoff,
        "evaluation_window": [args.train_cutoff, args.evaluation_end],
        "swing_probabilities": {
            "count_family_location": binary_metrics(y, cellp),
            "hitter_hand_constant": binary_metrics(y, flatp),
        },
        "taken_calls": {
            "old_geometric": binary_metrics(calls, geometric),
            "observed_call_model": binary_metrics(calls, empirical),
        },
        "swing_outcomes": {
            "n": len(oldloss),
            "old_log_loss": float(np.mean(oldloss)) if oldloss else None,
            "count_log_loss": float(np.mean(newloss)) if newloss else None,
        },
        "pitcher_outcome_component": {
            "n": len(component_old),
            "broad_log_loss": float(np.mean(component_old)),
            "count_log_loss": float(np.mean(component_count)),
            "scope": "Pitcher-only component against all batters, not the complete hitter/pitcher blend",
        },
        "limits": [
            "Only one temporal split; not causal validation of presets.",
            "Outcome overlap may be small: report n.",
            "No game-level run forecast calibration; focused pool is not the full league.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
