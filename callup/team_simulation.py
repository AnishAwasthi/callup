"""Data preparation for a generated Dodgers–Padres at-bat prototype.

Approach selection is a disclosed game rule. Outcome probabilities are estimates
from observed swings, not measurements of a hitter's anticipation or the user.
"""

import numpy as np

from callup.replay import CHOICES, FAMILIES, KEY
from callup.sequence_forecast import fit_sequence_model, forecast

OUTCOMES = [
    "miss",
    "foul",
    "foul_tip",
    "single",
    "double",
    "triple",
    "home_run",
    "in_play_out",
    "other_in_play",
]
HALF_PLATE = 17 / 24


def location_zone(x, z):
    if abs(x) > HALF_PLATE or z < 0 or z > 1:
        return "outside"
    if abs(x) <= HALF_PLATE * 2 / 3 and 0.2 <= z <= 0.8:
        return "heart"
    return "edge"


def swing_result(row):
    if row.description in {"swinging_strike", "swinging_strike_blocked"}:
        return "miss"
    if row.description == "foul_tip":
        return "foul_tip"
    if row.description in {"foul", "foul_pitchout"}:
        return "foul"
    if row.description == "hit_into_play":
        if row.events in {"single", "double", "triple", "home_run"}:
            return row.events
        if row.events in {
            "field_out",
            "grounded_into_double_play",
            "double_play",
            "triple_play",
            "sac_fly",
            "sac_fly_double_play",
        }:
            return "in_play_out"
        return "other_in_play"
    return None


def _groups(frame, keys):
    result = {}
    for values, part in frame.groupby(keys):
        result[
            "|".join(
                str(int(x)) if isinstance(x, (int, float, np.number)) else str(x) for x in values
            )
        ] = np.array([part.result.eq(c).sum() for c in OUTCOMES], dtype=float)
    return result


def call_region(x, z):
    zone = location_zone(x, z)
    if zone != "outside":
        return zone
    return "fringe" if abs(x) <= HALF_PLATE + 0.15 and -0.1 <= z <= 1.1 else "waste"


def prepare_called_strikes(located, pitchers):
    takes = located.loc[located.description.isin({"ball", "blocked_ball", "called_strike"})].copy()
    takes["region"] = [call_region(x, z) for x, z in zip(takes.plate_x, takes.z, strict=True)]
    takes["called"] = takes.description.eq("called_strike").astype(int)
    pooled = takes.groupby("region").called.agg(["sum", "count"])
    broad = takes.groupby(["pitcher", "stand", "region"]).called.agg(["sum", "count"])
    cells = takes.groupby(["pitcher", "stand", "balls", "strikes", "region"]).called.agg(
        ["sum", "count"]
    )
    result = {}
    for pitcher in pitchers:
        pid = pitcher["id"]
        for side in ["R", "L"]:
            for region in ["heart", "edge", "fringe", "waste"]:
                g = pooled.loc[region] if region in pooled.index else None
                prior = (
                    (float(g["sum"]) + 0.5) / (float(g["count"]) + 1)
                    if g is not None
                    else (0.99 if region in {"heart", "edge"} else 0.01)
                )
                b = broad.loc[(pid, side, region)] if (pid, side, region) in broad.index else None
                n, k = (int(b["count"]), int(b["sum"])) if b is not None else (0, 0)
                base = (k + 30 * prior) / (n + 30)
                for balls in range(4):
                    for strikes in range(3):
                        key = (pid, side, balls, strikes, region)
                        c = cells.loc[key] if key in cells.index else None
                        cn, ck = (int(c["count"]), int(c["sum"])) if c is not None else (0, 0)
                        result["|".join(map(str, key))] = {
                            "probability": (ck + 20 * base) / (cn + 20),
                            "pitches": cn,
                            "called_strikes": ck,
                            "broader_pitches": n,
                        }
    return result


def prepare_swing_behavior(located, lineup):
    """Earlier observed offers, with count cells shrunk toward each hitter's history.

    Preset interventions are separate from these measurements. Exclude intentional
    balls, pitchouts, coded bunts, HBP and automatic calls from the denominator.
    """
    eligible = located.loc[
        located.description.isin(
            {
                "ball",
                "blocked_ball",
                "called_strike",
                "swinging_strike",
                "swinging_strike_blocked",
                "foul",
                "foul_tip",
                "hit_into_play",
            }
        )
    ].copy()
    eligible["offered"] = eligible.result.notna().astype(int)
    global_groups = eligible.groupby(["p_throws", "family", "zone"]).offered.agg(["sum", "count"])
    broad = eligible.groupby(["batter", "p_throws", "family", "zone"]).offered.agg(["sum", "count"])
    cells = eligible.groupby(
        ["batter", "p_throws", "balls", "strikes", "family", "zone"]
    ).offered.agg(["sum", "count"])
    global_zone = eligible.groupby("zone").offered.mean()
    profiles, summaries = {}, {}
    for hitter in lineup:
        bid = hitter["id"]
        for hand in ["R", "L"]:
            sample = eligible.loc[eligible.batter.eq(bid) & eligible.p_throws.eq(hand)]

            def counts(part):
                return {"pitches": len(part), "swings": int(part.offered.sum())}

            summaries[f"{bid}|{hand}"] = {
                "all": counts(sample),
                "first_pitch": counts(sample.loc[sample.balls.eq(0) & sample.strikes.eq(0)]),
                "in_zone": counts(sample.loc[sample.zone.ne("outside")]),
                "outside": counts(sample.loc[sample.zone.eq("outside")]),
            }
            for family in CHOICES:
                for zone in ["heart", "edge", "outside"]:
                    g = (
                        global_groups.loc[(hand, family, zone)]
                        if (hand, family, zone) in global_groups.index
                        else None
                    )
                    prior = (
                        float(g["sum"] / g["count"])
                        if g is not None
                        else float(global_zone.get(zone, eligible.offered.mean()))
                    )
                    b = (
                        broad.loc[(bid, hand, family, zone)]
                        if (bid, hand, family, zone) in broad.index
                        else None
                    )
                    n, offers = (int(b["count"]), int(b["sum"])) if b is not None else (0, 0)
                    base_rate = (offers + 30 * prior) / (n + 30)
                    for balls in range(4):
                        for strikes in range(3):
                            key = (bid, hand, balls, strikes, family, zone)
                            c = cells.loc[key] if key in cells.index else None
                            cn, co = (int(c["count"]), int(c["sum"])) if c is not None else (0, 0)
                            profiles["|".join(map(str, key))] = {
                                "probability": (co + 20 * base_rate) / (cn + 20),
                                "pitches": cn,
                                "swings": co,
                                "broader_pitches": n,
                            }
    return {
        "profiles": profiles,
        "summaries": summaries,
        "method": "Hitter/throwing-hand/family/zone prior (30 pitches), then count-cell shrinkage (20 pitches)",
        "eligible_pitches": len(eligible),
    }


def prepare_team_simulation(history, lineup, pitchers, cutoff="2026-09-01"):
    frame = (
        history.loc[history.game_type.eq("R") & history.game_date.lt(cutoff)]
        .drop_duplicates(KEY)
        .copy()
    )
    frame["family"] = frame.pitch_type.map(FAMILIES)
    frame = frame.loc[frame.family.notna()]
    sequence_model = fit_sequence_model(frame, cutoff)
    valid = np.isfinite(
        frame[["plate_x", "plate_z", "sz_bot", "sz_top"]].to_numpy(dtype=float)
    ).all(axis=1) & frame.sz_top.gt(frame.sz_bot)
    located = frame.loc[valid].copy()
    located["z"] = (located.plate_z - located.sz_bot) / (located.sz_top - located.sz_bot)
    located["zone"] = [location_zone(x, z) for x, z in zip(located.plate_x, located.z, strict=True)]
    located["result"] = located.apply(swing_result, axis=1)
    swings = located.loc[located.result.notna()]
    global_groups = _groups(swings, ["family", "zone"])
    pitcher_groups = _groups(swings, ["pitcher", "stand", "family", "zone"])
    hitter_groups = _groups(swings, ["batter", "p_throws", "family", "zone"])
    direct_groups = _groups(swings, ["pitcher", "batter", "family", "zone"])
    pcells = _groups(swings, ["pitcher", "stand", "family", "zone", "balls", "strikes"])
    hcells = _groups(swings, ["batter", "p_throws", "family", "zone", "balls", "strikes"])
    count_matchups = {}
    fallback = np.array([swings.result.eq(c).sum() for c in OUTCOMES], dtype=float)
    fallback /= fallback.sum()
    contexts, locations, matchup_models, usage, matchup_totals = {}, {}, {}, {}, {}
    for pitcher in pitchers:
        pid = pitcher["id"]
        for side in ["R", "L"]:
            arsenal = located.loc[located.pitcher.eq(pid) & located.stand.eq(side)]
            family_counts = arsenal.family.value_counts()
            usage[f"{pid}|{side}"] = {
                "n": len(arsenal),
                "types": [
                    {"code": str(c), "n": int(n)}
                    for c, n in arsenal.pitch_type.value_counts().items()
                ],
            }
            for family in CHOICES:
                pool = arsenal.loc[arsenal.family.eq(family)]
                locations[f"{pid}|{side}|{family}"] = [
                    [
                        round(float(r.plate_x), 4),
                        round(float(r.z), 4),
                        round(float(r.release_speed), 1) if np.isfinite(r.release_speed) else None,
                        str(r.pitch_type),
                        str(r.zone),
                    ]
                    for r in pool.itertuples()
                ]
                for balls in range(4):
                    for strikes in range(3):
                        part = pool.loc[pool.balls.eq(balls) & pool.strikes.eq(strikes)]
                        locations[f"{pid}|{side}|{balls}|{strikes}|{family}"] = [
                            [
                                round(float(r.plate_x), 4),
                                round(float(r.z), 4),
                                round(float(r.release_speed), 1)
                                if np.isfinite(r.release_speed)
                                else None,
                                str(r.pitch_type),
                                str(r.zone),
                            ]
                            for r in part.itertuples()
                        ]
            for balls in range(4):
                for strikes in range(3):
                    for previous in [None, *CHOICES]:
                        p = forecast(
                            sequence_model,
                            {
                                "pitcher": pid,
                                "stand": side,
                                "balls": balls,
                                "strikes": strikes,
                                "game_date": cutoff,
                            },
                            previous,
                        )
                        values = np.array(
                            [
                                p["probabilities"][c] if family_counts.get(c, 0) else 0
                                for c in CHOICES
                            ]
                        )
                        if values.sum() == 0:
                            raise ValueError(
                                f"No located arsenal for {pitcher['name']} against side {side}."
                            )
                        p["probabilities"] = dict(
                            zip(CHOICES, (values / values.sum()).tolist(), strict=True)
                        )
                        contexts[f"{pid}|{side}|{balls}|{strikes}|{previous or 'none'}"] = p
        for batter in lineup:
            bid = batter["id"]
            side = (
                batter["side"]
                if batter["side"] != "S"
                else ("L" if pitcher["hand"] == "R" else "R")
            )
            direct = frame.loc[frame.pitcher.eq(pid) & frame.batter.eq(bid)]
            matchup_totals[f"{pid}|{bid}"] = {
                "pitches": len(direct),
                "swings": int(
                    direct.description.isin(
                        {
                            "swinging_strike",
                            "swinging_strike_blocked",
                            "foul",
                            "foul_tip",
                            "hit_into_play",
                        }
                    ).sum()
                ),
            }
            matchup_totals[f"{pid}|{bid}"]["hitter_history_swings"] = int(
                (swings.batter.eq(bid) & swings.p_throws.eq(pitcher["hand"])).sum()
            )
            matchup_totals[f"{pid}|{bid}"]["pitcher_history_swings"] = int(
                (swings.pitcher.eq(pid) & swings.stand.eq(side)).sum()
            )
            for family in CHOICES:
                for zone in ["heart", "edge", "outside"]:
                    global_counts = global_groups.get(f"{family}|{zone}", fallback)
                    prior = global_counts / global_counts.sum()
                    pc = pitcher_groups.get(
                        f"{pid}|{side}|{family}|{zone}", np.zeros(len(OUTCOMES))
                    )
                    hc = hitter_groups.get(
                        f"{bid}|{pitcher['hand']}|{family}|{zone}", np.zeros(len(OUTCOMES))
                    )
                    dc = direct_groups.get(f"{pid}|{bid}|{family}|{zone}", np.zeros(len(OUTCOMES)))
                    pp = (pc + 30 * prior) / (pc.sum() + 30)
                    hp = (hc + 30 * prior) / (hc.sum() + 30)
                    combined = (pp + hp) / 2
                    matchup_models[f"{pid}|{bid}|{family}|{zone}"] = {
                        "probabilities": combined.tolist(),
                        "pitcher_swings": int(pc.sum()),
                        "hitter_swings": int(hc.sum()),
                        "direct_swings": int(dc.sum()),
                        "pitcher_hits": int(pc[3:7].sum()),
                        "hitter_hits": int(hc[3:7].sum()),
                    }
                    for balls in range(4):
                        for strikes in range(3):
                            cp = pcells.get(
                                f"{pid}|{side}|{family}|{zone}|{balls}|{strikes}",
                                np.zeros(len(OUTCOMES)),
                            )
                            ch = hcells.get(
                                f"{bid}|{pitcher['hand']}|{family}|{zone}|{balls}|{strikes}",
                                np.zeros(len(OUTCOMES)),
                            )
                            count_matchups[f"{pid}|{bid}|{family}|{zone}|{balls}|{strikes}"] = {
                                "probabilities": (
                                    (
                                        (cp + 40 * pp) / (cp.sum() + 40)
                                        + (ch + 40 * hp) / (ch.sum() + 40)
                                    )
                                    / 2
                                ).tolist(),
                                "pitcher_swings": int(cp.sum()),
                                "hitter_swings": int(ch.sum()),
                            }
    return {
        "title": "Dodgers vs. Padres",
        "lineup": lineup,
        "pitchers": pitchers,
        "families": list(CHOICES),
        "outcomes": OUTCOMES,
        "contexts": contexts,
        "locations": locations,
        "matchups": matchup_models,
        "count_matchups": count_matchups,
        "called_strikes": prepare_called_strikes(located, pitchers),
        "usage": usage,
        "direct_matchups": matchup_totals,
        "swing_behavior": prepare_swing_behavior(located, lineup),
        "model": {
            "cutoff": cutoff,
            "last_game": sequence_model["last_game"],
            "pitches": sequence_model["training_pitches"],
            "swings": len(swings),
            "status": "Experimental estimates; observed swing outcomes with broader fallback",
        },
    }
