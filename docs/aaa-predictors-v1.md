# AAA predictor engineering v1

The release uses the shared 926-row, 664-player cohort and the January 1
prediction cutoff after each AAA season. It reads only shared hitter keys,
official AAA exposure fields, AAA pitch archives, the season-specific AAA team
map, and cached MLB Stats API birthdates and historical schedules. No
participation or wOBA models are fitted. Outcome columns and split fields are
absent from the integrated feature table.

## Reproduction

```sh
python scripts/fetch_aaa_context_v1.py --fetch
python scripts/build_aaa_predictors_v1.py
pytest tests/test_aaa_predictors_v1.py tests/test_full_cohort_stage3_v3.py tests/test_ridge_ablation.py tests/test_shared_data.py
ruff check .
```

The first command is optional when the cache is populated. It uses 50-ID
batches, one regular-season schedule request per feature year, HTTPS with the
system trust store, bounded request times and retries, and the existing
URL-keyed Stats API cache. The build itself is offline. The cache modification
timestamp records when a response was stored. The API retrieval tables retain
URLs and timestamps, and the run manifest fingerprints inputs, source code
and outputs. Unavailable API data produce missing age or park fields and
coverage diagnostics. Name matching and default-stadium substitution are
excluded from the build.

Outputs live under `data/processed/aaa_predictors_v1/`. Player-season tables
use `(player_id, season)`. Separate audit tables preserve pitch samples,
team/league exposures, verified venues, and the components of each park
estimate. The birthdate table has one row per MLBAM ID.

## Feature dictionary

All features below are available by cutoff in terms of the underlying seasons,
games or birthdate. The API captures are later historical lookups. They document
the source as retrieved and cannot certify historical response revisions.

| Field | Definition, denominator and range | Source |
|---|---|---|
| `age_known` | Boolean indicating one valid, unconflicted birthdate | MLB Stats API people by exact MLBAM ID |
| `age_at_cutoff`, `age_at_aaa_midseason` | Age in fractional calendar years on January 1 after the feature year or July 1 of the feature year. Fraction is elapsed days over days between consecutive birthday anniversaries. Non-leap-year anniversaries for February 29 fall on March 1. Nonnegative. | Cached birthdate and calendar |
| `age_relative_to_league` | July 1 age minus same-year reference, in signed years. The reference is the archived completed-PA-weighted mean of known-age **cohort hitters** by batting team league. For two-league hitters, weight league means by the player's archived completed PA shares. | `league_age_reference.csv`, `league_player_exposure.csv` |
| `chase_rate` | Outside-zone swings / usable outside-zone pitches | Classified AAA pitches |
| `zone_swing_rate` | In-zone swings / usable in-zone pitches | Classified AAA pitches |
| `zone_contact_rate` | Contacts on in-zone swings / in-zone swings | Classified AAA pitches |
| `overall_contact_rate` | Contacts / swings, including pitches without a usable location | Classified AAA pitches |
| `swinging_strike_rate` | Misses, including missed bunts, / eligible delivered pitches, regardless of location availability | Classified AAA pitches |
| `first_pitch_swing_rate` | Swings / eligible delivered pitches recorded at pitch number 1. An automatic call at pitch 1 adds no opportunity. A later pitch is not relabeled. | Classified AAA pitches |
| `zone_pitch_rate` | In-zone pitches / eligible pitches with usable positions and bounds | Classified AAA pitches |
| `zone_measurement_coverage` | Usable positions and bounds / eligible delivered pitches. Incomplete and implausible measurements have separate counts. | Classified AAA pitches |
| `aaa_park_context_factor` | Eligible-opportunity-weighted mean of supported venue factors. Unitless multiplier with 1 neutral. Requires at least 95% supported exposure. The player's own events are removed. See methodology below. | Verified schedules and all archived AAA events |
| `verified_venue_coverage`, `park_supported_coverage` | Verified or supported eligible opportunities / all player eligible opportunities | Verified schedule IDs and sample-size checks |
| `aaa_pcl_exposure_share` | PCL batting-team eligible opportunities / all player eligible opportunities | Seasonal team map and batting side |
| `aaa_batting_teams`, `aaa_batting_leagues` | Distinct batting teams and leagues among observed completed PA. Home / away and league eligible counts are provided. | Seasonal team map and batting side |
| `sweet_spot_rate` | Launch angles in the inclusive 8–32° interval / measured in-play launch angles | Validated batted-ball definition and Statcast launch angle |
| `launch_angle_iqr` | 75th minus 25th percentile of measured angles, in degrees, using linear interpolation. At least two measurements required. Range 0–180°. | Validated batted-ball definition and Statcast launch angle |
| `ev_mean`, `ev_p90`, `ev_max`, `hard_hit_rate`, `la_mean`, `la_median`, `la_std` | Existing EV in mph, LA in degrees, and EV ≥95 mph / EV-measured in-play balls. EV and LA counts and coverage are retained. `hard_hit_rate` already supplies the requested high-EV rate. | Existing validated batted-ball builder and checks |
| `barrel_rate`, `solid_contact_rate` | Unavailable as official Statcast measures. The archive contains EV and LA and lacks `launch_speed_angle` classification codes 6 and 5. No approximation is included. | Shared Savant extract field audit |
| `aaa_iso` | SLG minus BA, equivalent to (2B + 2×3B + 3×HR) / archive AB. Range 0–3. Reuses Stage 3 event calculation. | Completed AAA terminal events |
| `aaa_woba_fixed` | Existing Stage 3 wOBA-scale proxy on one fixed historical event-credit scale. Range 0–2. | Completed AAA terminal events |
| `aaa_xbh_rate`, `aaa_ubb_rate`, `aaa_hbp_rate`, `aaa_sf_rate` | XBH (2B+3B+HR), uBB, HBP, and SF (including SF double plays), each / standard eligible opportunities. | Completed AAA terminal events |
| `aaa_k_bb_ratio` | Strikeouts, including strikeout double plays, / total walks including IBB. Nonnegative. Blank at zero walks. | Completed AAA terminal events |
| `aaa_pa`, `aaa_ab`, `aaa_event_pa`, `aaa_event_ab`, `aaa_event_woba_d` | Official AAA PA and AB are shared-table totals. Archive PA counts completed batting events. Archive AB uses the shared event taxonomy. Eligible opportunities are AB + uBB + HBP + SF and exclude IBB, sacrifice bunts and catcher interference. Truncated PAs are not completed. The PA difference is retained for audit. | Shared hitter table and completed AAA terminal events |

Rates and coverage fractions range from 0 to 1. Count columns are nonnegative
integers, with signed gaps explicitly labeled. Rates with zero denominators
are blank. Archive numerators are paired with archive denominators. The
completed archive PA comparison differs from the earlier terminal-row audit
because truncated records are removed before counting.

## Pitch decisions and location

The delivered-pitch denominator includes swing attempts and takes. Takes are
`ball`, `called_strike`, `blocked_ball`, `hit_by_pitch`, `pitchout`,
and `intent_ball`. Contact descriptions are `foul`, `foul_tip`,
`hit_into_play`, `foul_bunt`, `bunt_foul_tip`, and `foul_pitchout`.
Miss descriptions are `swinging_strike`, `swinging_strike_blocked`, and
`missed_bunt`. Automatic ball and strike rows count only in the archive-row
audit. An unfamiliar description requires review. A foul tip counts as contact
even when the scoring event is a strike.

For the 2023–24 front-of-plate coordinates, the location screen requires
finite `plate_x`, `plate_z`, `sz_bot`, and `sz_top`, horizontal position
within ±4 feet, vertical position from −2 to 8 feet, and ordered zone bounds
with `0 < sz_bot < sz_top ≤ 7` feet. The wide screen excludes clearly
extreme or unreliable measurements from location-dependent rates. The zone
uses inclusive vertical bounds and horizontal half-width
(8.5 + 1.45) / 12 feet, the plate half-width plus approximate ball radius.
This is a reproducible geometric zone proxy. Its classification can differ
from the umpire's call or a Savant zone code. The audit tables include
representative recorded takes, tips, fouls, misses, bunt events and automatic
calls. [Statcast pitch fields, coverage and contact classifications](https://baseballsavant.mlb.com/csv-docs)

## Venue verification and park context

The archive mixes minor league levels. Filtering both team codes against the
season-specific AAA map reproduces the audited AAA subset. Match game ID,
feature year, regular-season status, official date and both verified team IDs
before using a schedule venue. Preserve conflicting schedule candidates for
review and omit their games from park estimation. The recorded default venue is
audit metadata. Top-half batting belongs to the visiting team and bottom-half
batting to the home team.

For each league/season, compare fixed-credit standard-denominator offense at a
verified venue with offense at the season's other verified venues in the same
host league. Average home and away batting rates with equal role weights on
each side of the ratio. The fixed numerator weights (uBB/HBP/1B/2B/3B/HR) are
0.7, 0.7, 0.9, 1.25, 1.6 and 2.0, as in Stage 3. Require at least 100
eligible opportunities in each of four cells: venue home, venue away,
reference home, reference away. The effective sample is the harmonic mean of
the four counts. For raw ratio `r` and effective count `n`, the reported
factor is `1 + (n / (n + 2000)) × (r − 1)`. Raw counts, credits,
ratios and weights are available by venue. The player-level calculation
subtracts the hitter's own counts and credits from both sides before estimating
each factor, and weights supported factors by that player's eligible
opportunities at each venue.

This is a descriptive venue context proxy. Team talent, opponents, weather and
schedule imbalance can affect it. The shrinkage weight is a sample-size
diagnostic. It does not quantify causal uncertainty. League offense and HR
rates are saved by batting league and home/away role. A separate HR park
correction was omitted to keep the release focused on one unvalidated park
estimate.

Age references and park factors use contemporaneous, pre-cutoff AAA reference
populations. They are reusable when the historical archives are available for
all AAA games at prediction time. They use peer AAA events, including some
peers who may be in another modeling fold. An evaluation design that withholds
all held-out peers' AAA inputs should recompute references within folds.
Any later empirically tuned adjustment or shrinkage constant requires
training-fold estimation.
