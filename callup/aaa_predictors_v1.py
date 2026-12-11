"""Outcome-free AAA predictor engineering for the frozen hitter-season keys."""
from __future__ import annotations

from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd

from callup.full_cohort_context_v3 import FIXED_WEIGHTS, event_features
from callup.woba_audit import AB_EVENTS, KNOWN_EVENTS, SF_EVENTS

KEYS = ["player_id", "season"]
CONTACT = {"foul", "foul_tip", "hit_into_play", "foul_bunt", "bunt_foul_tip", "foul_pitchout"}
MISS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
TAKE = {"ball", "called_strike", "blocked_ball", "hit_by_pitch", "pitchout", "intent_ball"}
NO_PITCH = {"automatic_ball", "automatic_strike"}
DESCRIPTIONS = {**dict.fromkeys(CONTACT, "contact"), **dict.fromkeys(MISS, "miss"),
                **dict.fromkeys(TAKE, "take"), **dict.fromkeys(NO_PITCH, "no_pitch")}
DISCIPLINE = {
    "chase_rate": ("n_out_swings", "n_out_zone"),
    "zone_swing_rate": ("n_zone_swings", "n_in_zone"),
    "zone_contact_rate": ("n_zone_contact", "n_zone_swings"),
    "overall_contact_rate": ("n_contact", "n_swings"),
    "swinging_strike_rate": ("n_miss", "n_decision_pitches"),
    "first_pitch_swing_rate": ("n_first_pitch_swings", "n_first_pitches"),
    "zone_pitch_rate": ("n_in_zone", "n_zone_valid"),
    "zone_measurement_coverage": ("n_zone_valid", "n_decision_pitches"),
}
PARK_PRIOR = 2000
PARK_MIN = 100
ELIGIBLE_EVENTS = AB_EVENTS | SF_EVENTS | {"walk", "hit_by_pitch"}


def rate(numerator, denominator):
    return numerator / denominator.where(denominator.gt(0))


def age_on(dob, when):
    """Fractional calendar years. Feb 29 anniversaries fall on Mar 1 in non-leap years."""
    def anniversary(year):
        if dob.month == 2 and dob.day == 29 and not pd.Timestamp(year, 1, 1).is_leap_year:
            return date(year, 3, 1)
        return dob.replace(year=year)

    if when < dob:
        raise ValueError("Age reference predates birth")
    year = when.year - int(when < anniversary(when.year))
    previous, upcoming = anniversary(year), anniversary(year + 1)
    return year - dob.year + (when - previous).days / (upcoming - previous).days


def parse_birthdates(players, responses, audit):
    seen, requested, invalid = defaultdict(list), set(), set()
    for path, params, payload, captured, url in responses:
        if path != "people":
            continue
        batch = {int(person) for person in params["personIds"].split(",")}
        requested.update(batch)
        for person in payload.get("people", []):
            pid = person.get("id")
            if pid not in batch:
                raise ValueError(f"Unexpected MLBAM ID in people response: {pid}")
            raw = person.get("birthDate")
            if not raw:
                continue
            try:
                dob = date.fromisoformat(raw)
                if not date(1900, 1, 1) <= dob <= date(2010, 1, 1):
                    raise ValueError("Date outside archival cohort sanity bounds")
            except (TypeError, ValueError):
                invalid.add(pid)
                continue
            seen[pid].append((dob, captured, url))
    output = []
    for pid in sorted(set(players)):
        values = seen[pid]
        distinct = {value[0] for value in values}
        dob = None
        if len(distinct) > 1:
            status = "conflicting_birthdates"
        elif pid in invalid:
            status = "invalid_birthdate"
        elif len(distinct) == 1:
            dob, _, _ = values[0]
            status = "resolved"
        else:
            status = "missing_from_response" if pid in requested else "source_unavailable"
        output.append({"player_id": pid, "birth_date": dob, "birthdate_status": status,
                       "valid_distinct_dates": len(distinct),
                       "retrieved_at_utc": values[0][1] if values else None,
                       "source_url": values[0][2] if values else None})
    return pd.DataFrame(output), audit.loc[audit.endpoint.eq("people")]


def load_pitches(path, year, teams, cohort):
    columns = ["season", "game_date", "game_pk", "at_bat_number", "pitch_number", "batter",
               "home_team", "away_team", "inning_topbot", "description", "events",
               "plate_x", "plate_z", "sz_top", "sz_bot", "launch_speed", "launch_angle", "in_cohort"]
    frame = pd.read_csv(path, usecols=columns)
    frame["game_date"] = pd.to_datetime(frame.game_date, errors="raise")
    if not frame.season.eq(year).all() or not frame.game_date.dt.year.eq(year).all():
        raise ValueError("Archive year differs from feature year")
    if not cohort.prediction_date.eq(pd.Timestamp(year + 1, 1, 1)).all():
        raise ValueError("Prediction cutoff differs from January 1 of next year")
    cutoff = cohort.prediction_date.iloc[0]
    if not frame.game_date.lt(cutoff).all():
        raise ValueError("Pitch archive reaches prediction cutoff")
    team_map = teams.set_index("pitch_codes")
    if not team_map.index.is_unique or team_map[["team_id", "league"]].isna().any().any():
        raise ValueError("Ambiguous AAA team mapping")
    frame = frame.loc[frame.home_team.isin(team_map.index) & frame.away_team.isin(team_map.index)].copy()
    key = ["game_pk", "at_bat_number", "pitch_number"]
    if (frame[key].isna().any().any() or frame.duplicated(key).any()
            or not frame.inning_topbot.isin(["Top", "Bot"]).all()):
        raise ValueError("Invalid pitch keys or batting side")
    if not frame.in_cohort.eq(frame.batter.isin(cohort.player_id)).all():
        raise ValueError("Archive cohort flag differs from supplied feature cohort")
    frame["batting_home"] = frame.inning_topbot.eq("Bot")
    frame["batting_team"] = np.where(frame.batting_home, frame.home_team, frame.away_team)
    frame["batting_league"] = frame.batting_team.map(team_map.league)
    frame["park_league"] = frame.home_team.map(team_map.league)
    return frame


def terminal_events(pitches):
    events = pitches.loc[pitches.events.notna() & pitches.events.ne("truncated_pa")].copy()
    if events.duplicated(["game_pk", "at_bat_number"]).any() or set(events.events) - KNOWN_EVENTS:
        raise ValueError("Unmapped or duplicate completed batting events")
    return events


def discipline(pitches):
    label = pitches.description.map(DESCRIPTIONS)
    if label.isna().any():
        raise ValueError(f"Unmapped pitch descriptions: {pitches.loc[label.isna(), 'description'].unique()}")
    decision = label.ne("no_pitch")
    swings = label.isin(["contact", "miss"])
    x, z, top, bottom = (pd.to_numeric(pitches[c], errors="raise") for c in
                         ["plate_x", "plate_z", "sz_top", "sz_bot"])
    complete = np.isfinite(x) & np.isfinite(z) & np.isfinite(top) & np.isfinite(bottom)
    plausible = x.abs().le(4) & z.between(-2, 8) & bottom.gt(0) & top.gt(bottom) & top.le(7)
    valid = decision & complete & plausible
    # 17-inch plate plus one approximate baseball radius on either lateral edge.
    inside = valid & x.abs().le((8.5 + 1.45) / 12) & z.ge(bottom) & z.le(top)
    outside = valid & ~inside
    first = decision & pitches.pitch_number.eq(1)
    contact = label.eq("contact")
    flags = pd.DataFrame({
        "n_archive_pitch_rows": True, "n_decision_pitches": decision,
        "n_location_incomplete": decision & ~complete,
        "n_location_out_of_bounds": decision & complete & ~plausible,
        "n_zone_valid": valid, "n_in_zone": inside, "n_out_zone": outside, "n_swings": swings,
        "n_out_swings": outside & swings, "n_zone_swings": inside & swings,
        "n_zone_contact": inside & contact, "n_contact": contact, "n_miss": label.eq("miss"),
        "n_first_pitches": first, "n_first_pitch_swings": first & swings,
    }, index=pitches.index)
    totals = flags.groupby([pitches.batter, pitches.season]).sum()
    for name, (n, d) in DISCIPLINE.items():
        totals[name] = rate(totals[n], totals[d])
    audit = pitches[["season", "description", "game_pk", "at_bat_number", "pitch_number",
                     "plate_x", "plate_z", "sz_top", "sz_bot"]].assign(
        classification=label, zone_valid=valid, inside_zone=inside,
        denominator_pitch=decision, first_pitch_eligible=first, location_complete=complete,
        location_plausible=plausible,
    )
    summary = audit.groupby(["season", "description", "classification"]).agg(
        rows=("game_pk", "size"), zone_valid=("zone_valid", "sum"),
        inside_zone=("inside_zone", "sum"), first_pitch_eligible=("first_pitch_eligible", "sum"),
        denominator_pitch=("denominator_pitch", "sum"),
    ).reset_index()
    sample = audit.groupby(["season", "description"], sort=False).head(2)
    return totals.rename_axis(KEYS).reset_index(), summary, sample


def offense(events, cohort):
    counts = pd.crosstab([events.batter, events.season], events.events).reindex(
        columns=sorted(KNOWN_EVENTS), fill_value=0
    ).rename_axis(KEYS)
    derived = event_features(counts)
    d = derived.d
    output = pd.DataFrame({
        "aaa_event_pa": derived.pa, "aaa_event_woba_d": d, "aaa_event_ab": counts[sorted(AB_EVENTS)].sum(axis=1),
        "aaa_event_ubb": counts.walk, "aaa_event_ibb": counts.intent_walk,
        "aaa_event_hbp": counts.hit_by_pitch, "aaa_event_sf": counts[sorted(SF_EVENTS)].sum(axis=1),
        "aaa_event_k": counts.strikeout + counts.strikeout_double_play,
        "aaa_event_xbh": counts.double + counts.triple + counts.home_run,
        "aaa_iso": derived.iso, "aaa_woba_fixed": derived.woba_fixed,
    })
    output["aaa_xbh_rate"] = rate(output.aaa_event_xbh, d)
    output["aaa_ubb_rate"] = rate(output.aaa_event_ubb, d)
    output["aaa_k_bb_ratio"] = rate(output.aaa_event_k, output.aaa_event_ubb + output.aaa_event_ibb)
    output["aaa_hbp_rate"] = rate(output.aaa_event_hbp, d)
    output["aaa_sf_rate"] = rate(output.aaa_event_sf, d)
    result = cohort[[*KEYS, "aaa_pa", "aaa_ab"]].merge(output.reset_index(), on=KEYS, validate="one_to_one")
    return result.assign(aaa_event_pa_minus_official=result.aaa_event_pa - result.aaa_pa)


def contact_quality(batted):
    valid = batted.loc[batted.launch_angle.notna()]
    angles = valid.groupby(["batter", "season"]).launch_angle
    stats = angles.agg(n_sweet_spot_la="size", la_q25=lambda la: la.quantile(.25),
                      la_q75=lambda la: la.quantile(.75))
    stats["n_sweet_spot"] = valid.launch_angle.between(8, 32).groupby(
        [valid.batter, valid.season]
    ).sum()
    stats["sweet_spot_rate"] = rate(stats.n_sweet_spot, stats.n_sweet_spot_la)
    stats["launch_angle_iqr"] = (stats.la_q75 - stats.la_q25).where(stats.n_sweet_spot_la.ge(2))
    return stats.rename_axis(KEYS).reset_index()


def age_features(cohort, birthdates, exposure):
    rows = cohort[[*KEYS, "prediction_date"]].merge(birthdates, on="player_id", validate="many_to_one")
    rows["age_known"] = rows.birth_date.notna()
    rows["age_at_cutoff"] = [
        age_on(dob, cutoff.date()) if pd.notna(dob) else np.nan
        for dob, cutoff in zip(rows.birth_date, rows.prediction_date, strict=True)
    ]
    rows["aaa_midseason_date"] = pd.to_datetime(rows.season.astype(str) + "-07-01")
    rows["age_at_aaa_midseason"] = [
        age_on(dob, when.date()) if pd.notna(dob) else np.nan
        for dob, when in zip(rows.birth_date, rows.aaa_midseason_date, strict=True)
    ]
    exposure = exposure.merge(rows[[*KEYS, "age_at_aaa_midseason"]], on=KEYS, validate="many_to_one")
    known = exposure.loc[exposure.age_at_aaa_midseason.notna()].copy()
    known["weighted_age"] = known.age_at_aaa_midseason * known.pa
    league_keys = ["season", "batting_league"]
    reference = exposure.groupby(league_keys).pa.sum().rename("all_cohort_pa").to_frame().join(
        known.groupby(league_keys).agg(known_age_pa=("pa", "sum"), hitters=("player_id", "nunique"),
                                      age_sum=("weighted_age", "sum"))
    )
    reference["league_mean_age"] = rate(reference.age_sum, reference.known_age_pa)
    exposure = exposure.merge(reference[["league_mean_age"]].reset_index(), on=league_keys, validate="many_to_one")
    exposure["weighted_reference"] = exposure.pa * exposure.league_mean_age
    exposure["reference_pa"] = exposure.pa.where(exposure.league_mean_age.notna(), 0)
    player = exposure.groupby(KEYS).agg(
        age_reference_exposure_pa=("pa", "sum"), age_reference_supported_pa=("reference_pa", "sum"),
        reference_sum=("weighted_reference", "sum"),
    )
    value = rate(player.reference_sum, player.age_reference_supported_pa)
    player["age_league_reference"] = value.where(
        player.age_reference_exposure_pa.eq(player.age_reference_supported_pa)
    )
    rows = rows.merge(player.drop(columns="reference_sum"), on=KEYS, validate="one_to_one", how="left")
    rows["age_relative_to_league"] = rows.age_at_aaa_midseason - rows.age_league_reference
    return rows, reference.reset_index()


def venue_audit(pitches, teams, responses):
    """Attach venue only after game ID, teams, date and regular-season scope agree."""
    cols = ["season", "game_pk", "game_date", "home_team", "away_team", "park_league"]
    games = pitches[cols].drop_duplicates()
    if games.duplicated(["season", "game_pk"]).any():
        raise ValueError("Inconsistent archive game metadata")
    source = defaultdict(set)
    for path, params, payload, timestamp, url in responses:
        if path != "schedule":
            continue
        for day in payload.get("dates", []):
            for game in day.get("games", []):
                matchup = game.get("teams", {})
                venue = game.get("venue", {})
                source[params["season"], game["gamePk"]].add((
                    game.get("gameType"), game.get("officialDate"),
                    matchup.get("home", {}).get("team", {}).get("id"),
                    matchup.get("away", {}).get("team", {}).get("id"),
                    venue.get("id"), venue.get("name"), timestamp, url,
                ))
    team = teams.set_index(["season", "pitch_codes"])
    records = []
    for g in games.itertuples(index=False):
        candidates = source[g.season, g.game_pk]
        status = "schedule_missing"
        venue_id, venue_name, captured, url = None, None, None, None
        default = team.loc[(g.season, g.home_team), "default_venue_id"]
        if len(candidates) > 1:
            status = "schedule_conflicting"
        elif candidates:
            game_type, day, home, away, matched_id, name, captured, url = next(iter(candidates))
            if (game_type != "R" or day != g.game_date.date().isoformat()
                    or home != team.loc[(g.season, g.home_team), "team_id"]
                    or away != team.loc[(g.season, g.away_team), "team_id"]):
                status = "schedule_scope_or_identity_mismatch"
            elif not isinstance(matched_id, int) or matched_id <= 0:
                status = "schedule_venue_missing"
            else:
                status, venue_id, venue_name = "verified", matched_id, name
        records.append({**g._asdict(), "game_venue_id": venue_id, "venue_name": venue_name,
                        "default_venue_id": default, "venue_status": status,
                        "verified_nondefault": venue_id is not None and venue_id != default,
                        "schedule_retrieved_at_utc": captured, "schedule_source_url": url,
                        "schedule_candidate_count": len(candidates),
                        "schedule_candidate_dates": "|".join(sorted({str(row[1]) for row in candidates})),
                        "schedule_candidate_venues": "|".join(sorted({str(row[4]) for row in candidates}))})
    frame = pd.DataFrame(records)
    frame["game_venue_id"] = frame.game_venue_id.astype("Int64")
    return frame


def park_estimate(frame):
    """Role-balanced offense ratio, shrunk toward a league-neutral multiplier of 1."""
    cells = ["venue_home", "venue_away", "ref_home", "ref_away"]
    n = frame[[f"{cell}_d" for cell in cells]].to_numpy(dtype=float)
    credit = frame[[f"{cell}_credit" for cell in cells]].to_numpy(dtype=float)
    valid = np.isfinite(n).all(axis=1) & (n >= PARK_MIN).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = credit / n
        raw = (rates[:, 0] + rates[:, 1]) / (rates[:, 2] + rates[:, 3])
        effective = 4 / (1 / n).sum(axis=1)
    valid &= np.isfinite(raw)
    weight = effective / (effective + PARK_PRIOR)
    return frame.assign(
        raw_factor=np.where(valid, raw, np.nan),
        effective_opportunities=np.where(valid, effective, np.nan),
        shrinkage_weight=np.where(valid, weight, np.nan),
        park_factor=np.where(valid, 1 + weight * (raw - 1), np.nan),
    )


def park_context(events, games):
    """Estimate factors from verified venues, subtracting all of a hitter's own events."""
    context = events.merge(games[["season", "game_pk", "game_venue_id"]],
                           on=["season", "game_pk"], validate="many_to_one")
    context["eligible"] = context.events.isin(ELIGIBLE_EVENTS).astype(int)
    context["credit"] = context.events.map(FIXED_WEIGHTS).fillna(0.0)
    context["hr"] = context.events.eq("home_run").astype(int)
    counts = ["eligible", "credit", "hr"]
    league = context.groupby(["season", "batting_league", "batting_home"])[counts].sum().reset_index()
    league["woba_scale_proxy"] = rate(league.credit, league.eligible)
    league["hr_per_eligible"] = rate(league.hr, league.eligible)
    hitters = context.loc[context.in_cohort]
    league_pa = hitters.groupby(["batter", "season", "batting_league"]).size().rename(
        "pa"
    ).reset_index().rename(columns={"batter": "player_id"})
    profiles = hitters.groupby(["batter", "season"]).agg(
        aaa_batting_teams=("batting_team", "nunique"), aaa_batting_leagues=("batting_league", "nunique"),
        aaa_park_exposure_d=("eligible", "sum"),
    ).rename_axis(KEYS).reset_index()
    for name, group in [
        ("aaa_home_d", hitters.loc[hitters.batting_home]), ("aaa_away_d", hitters.loc[~hitters.batting_home]),
        ("aaa_verified_venue_d", hitters.loc[hitters.game_venue_id.notna()]),
        ("aaa_il_batting_d", hitters.loc[hitters.batting_league.eq("International League")]),
        ("aaa_pcl_batting_d", hitters.loc[hitters.batting_league.eq("Pacific Coast League")]),
    ]:
        value = group.groupby(["batter", "season"]).eligible.sum().rename(name).rename_axis(KEYS)
        profiles = profiles.merge(value.reset_index(), on=KEYS, how="left", validate="one_to_one")
        profiles[name] = profiles[name].fillna(0).astype(int)
    profiles["verified_venue_coverage"] = rate(profiles.aaa_verified_venue_d, profiles.aaa_park_exposure_d)
    profiles["aaa_pcl_exposure_share"] = rate(profiles.aaa_pcl_batting_d, profiles.aaa_park_exposure_d)
    profiles["aaa_park_supported_d"] = 0
    profiles["park_supported_coverage"] = 0.0
    profiles["aaa_park_context_factor"] = np.nan

    venue_keys = ["season", "park_league", "game_venue_id"]
    league_keys = venue_keys[:2]
    verified = context.loc[context.game_venue_id.notna() & context.eligible.eq(1)]
    if verified.empty:
        return (profiles, league_pa, league, pd.DataFrame(columns=[*venue_keys, "park_factor"]),
                pd.DataFrame(columns=["player_id", *venue_keys, "park_factor"]))
    aliases = {"eligible": "d"}

    def totals(frame, keys):
        blocks = frame.groupby([*keys, "batting_home"])[["eligible", "credit"]].sum()
        wide = blocks.unstack(fill_value=0).reindex(
            columns=pd.MultiIndex.from_product([["eligible", "credit"], [True, False]]), fill_value=0
        )
        wide.columns = [f"{'home' if side else 'away'}_{aliases.get(metric, metric)}"
                        for metric, side in wide.columns]
        return wide

    venue = totals(verified, venue_keys)
    overall = totals(verified, league_keys)
    base = venue.add_prefix("venue_").join(
        (overall.reindex(venue.index.droplevel("game_venue_id")).set_axis(venue.index) - venue).add_prefix("ref_")
    )
    venues = park_estimate(base.reset_index())

    own_venue = totals(verified.loc[verified.in_cohort], ["batter", *venue_keys])
    own_league = totals(verified.loc[verified.in_cohort], ["batter", *league_keys])
    player = own_venue.add_prefix("own_").reset_index().merge(
        base.reset_index(), on=venue_keys, validate="many_to_one"
    ).merge(own_league.add_prefix("own_league_").reset_index(), on=["batter", *league_keys],
            validate="many_to_one")
    for cell in venue.columns:
        player[f"venue_{cell}"] -= player[f"own_{cell}"]
        player[f"ref_{cell}"] -= player[f"own_league_{cell}"] - player[f"own_{cell}"]
    player["player_venue_d"] = player.own_home_d + player.own_away_d
    player = park_estimate(player).rename(columns={"batter": "player_id"})
    player["supported_d"] = player.player_venue_d.where(player.park_factor.notna(), 0)
    player["weighted_factor"] = player.park_factor * player.supported_d
    summary = player.groupby(KEYS).agg(aaa_park_supported_d=("supported_d", "sum"),
                                       park_sum=("weighted_factor", "sum"))
    profiles = profiles.drop(columns=["aaa_park_supported_d", "aaa_park_context_factor",
                                      "park_supported_coverage"]).merge(
        summary.reset_index(), on=KEYS, how="left", validate="one_to_one"
    )
    profiles["aaa_park_supported_d"] = profiles.aaa_park_supported_d.fillna(0).astype(int)
    coverage = rate(profiles.aaa_park_supported_d, profiles.aaa_park_exposure_d)
    profiles["park_supported_coverage"] = coverage
    profiles["aaa_park_context_factor"] = rate(profiles.park_sum, profiles.aaa_park_supported_d).where(
        coverage.ge(.95)
    )
    return profiles.drop(columns="park_sum"), league_pa, league, venues, player


def merge_blocks(cohort, blocks):
    keys = cohort[[*KEYS, "prediction_date"]].copy()
    for block in blocks:
        if any(name.startswith(("mlb_", "outcome_", "standard_woba_target", "conditional_"))
               or name in {"reached_mlb", "label_available", "label_provisional", "split", "outer_fold"}
               for name in block.columns):
            raise ValueError("Feature block contains outcome or split information")
        if set(block.columns) & set(keys.columns) != set(KEYS):
            raise ValueError("Unexpected overlapping feature columns")
        merged = keys.merge(block, on=KEYS, how="outer", validate="one_to_one", indicator=True)
        if not merged._merge.eq("both").all():
            raise ValueError("Feature block does not cover exactly the shared cohort")
        keys = merged.drop(columns="_merge")
    return keys.sort_values(KEYS).reset_index(drop=True)
