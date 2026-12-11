# Issue #21 · Original requirements and final results

**Keep the pitch-enhanced forecasts out of player profiles.** On the retrospective 2025 AAA → 2026 MLB test, exact four-seam whiff and breaking-ball chase features increased MAE versus the history-aware baseline. The development-selected ridge increased MAE by **2.97%** overall and by **1.139 K-percentage points** for players with no recorded MLB history.

The original work tested high-velocity FF/SI contact. This correction uses the requested four-seam misses per swing and the original breaking-ball chase definition. The modeling protocol and baseline calculations carry over from the original run. The [freeze manifest](../validation/references/strikeout_original_spec_v1.json) was written at 2026-12-01 06:32:24 UTC before opening the scoring data in this run. Earlier Issue #21 experiments had already used these 2026 outcomes.

## Same-season pitching comparison

The 2025 comparison contains 666,446 classified AAA pitches and 709,895 classified MLB pitches. The source assigns pitch codes through Statcast. Each level's share denominator includes recognized observed codes, with recorded pitchouts identified separately by code. Blank or `UN` types are pooled as unclassified and excluded from shares. Automatic calls and unrecognized pitch results are excluded from the pool of eligible pitches. The tables preserve every observed code, including rare codes and codes missing from one level.

Velocity is Savant's out-of-hand `release_speed` in mph. Horizontal movement is signed catcher's-view `pfx_x × 12` inches. Its average can change with pitcher handedness and direction mixing. The CSV also reports mean absolute horizontal movement. Vertical movement is signed catcher's-view `pfx_z × 12` inches, as documented in the CSV schema. It is distinct from `plate_z`, total trajectory drop and the gravity-included break field. The report labels the measured export field explicitly. MLB's separate IVB definition removes gravity. Each CSV measurement has its own nonmissing denominator and missing count on both sides, with differences. An absent cohort has zero observed pitches and unavailable means. The 2025 file has 512/178 missing velocity measurements, 512/312 missing horizontal measurements and 512/179 missing vertical measurements in AAA/MLB, including unclassified pitches. [Savant CSV schema](https://baseballsavant.mlb.com/csv-docs) · [Savant pitch filters](https://baseballsavant.mlb.com/statcast_search) · [MLB IVB glossary](https://www.mlb.com/glossary/statcast/induced-vertical-break) · [MLB.com AAA/MLB comparison](https://www.mlb.com/news/minor-league-statcast-data-compared-to-mlb)

Pairs below are AAA / MLB. Parentheses give MLB minus AAA. Shares and share differences are percentages and percentage points, respectively. † indicates fewer than 100 pitches in either level.

| Code | Pitches (Δ) | Share % (Δ) | mph (Δ) | Horizontal in. (Δ) | Vertical pfx in. (Δ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CH | 69,927 / 73,260 (+3,333) | 10.49 / 10.32 (-0.17) | 84.57 / 85.85 (+1.28) | -6.84 / -4.55 (+2.28) | 4.53 / 4.47 (-0.06) |
| CS † | 66 / 450 (+384) | 0.01 / 0.06 (+0.05) | 63.63 / 66.99 (+3.36) | -6.25 / 5.51 (+11.77) | -9.22 / 0.35 (+9.56) |
| CU | 42,869 / 47,414 (+4,545) | 6.43 / 6.68 (+0.25) | 79.01 / 79.63 (+0.62) | 4.13 / 3.91 (-0.22) | -9.08 / -10.25 (-1.17) |
| EP | 333 / 935 (+602) | 0.05 / 0.13 (+0.08) | 51.68 / 49.23 (-2.45) | -4.83 / -2.02 (+2.82) | 15.37 / 17.23 (+1.86) |
| FA | 506 / 901 (+395) | 0.08 / 0.13 (+0.05) | 68.92 / 68.39 (-0.53) | -5.95 / -7.23 (-1.28) | 14.83 / 14.44 (-0.38) |
| FC | 58,367 / 53,614 (-4,753) | 8.76 / 7.55 (-1.21) | 88.31 / 89.68 (+1.37) | 1.48 / 1.19 (-0.28) | 7.18 / 8.20 (+1.02) |
| FF | 216,776 / 226,416 (+9,640) | 32.53 / 31.89 (-0.63) | 93.42 / 94.50 (+1.08) | -4.12 / -3.42 (+0.71) | 14.97 / 15.82 (+0.85) |
| FO | 184 / 750 (+566) | 0.03 / 0.11 (+0.08) | 84.54 / 83.17 (-1.36) | -1.72 / -7.48 (-5.76) | -1.61 / -0.58 (+1.03) |
| FS | 13,074 / 23,212 (+10,138) | 1.96 / 3.27 (+1.31) | 84.67 / 86.46 (+1.79) | -6.77 / -9.18 (-2.41) | 3.26 / 3.39 (+0.13) |
| KC | 4,067 / 12,693 (+8,626) | 0.61 / 1.79 (+1.18) | 81.97 / 82.69 (+0.72) | 4.28 / 5.35 (+1.07) | -8.18 / -9.78 (-1.60) |
| KN | 1,341 / 137 (-1,204) | 0.20 / 0.02 (-0.18) | 80.43 / 72.66 (-7.77) | -0.60 / -1.00 (-0.41) | 0.04 / 1.29 (+1.25) |
| PO † | 25 / 54 (+29) | 0.00 / 0.01 (+0.00) | 90.76 / 91.11 (+0.35) | -7.90 / -6.75 (+1.15) | 14.58 / 14.44 (-0.14) |
| SC † | 56 / 7 (-49) | 0.01 / 0.00 (-0.01) | 85.92 / 85.81 (-0.11) | -11.52 / -11.90 (-0.38) | 0.68 / 2.66 (+1.98) |
| SI | 95,691 / 110,083 (+14,392) | 14.36 / 15.51 (+1.15) | 92.60 / 93.80 (+1.19) | -7.81 / -6.31 (+1.50) | 7.22 / 7.43 (+0.21) |
| SL | 113,674 / 101,962 (-11,712) | 17.06 / 14.36 (-2.69) | 84.64 / 86.23 (+1.60) | 2.44 / 1.99 (-0.46) | 1.65 / 1.90 (+0.25) |
| ST | 48,132 / 54,467 (+6,335) | 7.22 / 7.67 (+0.45) | 81.49 / 82.54 (+1.06) | 7.38 / 7.08 (-0.30) | 1.20 / 0.93 (-0.27) |
| SV | 1,358 / 3,540 (+2,182) | 0.20 / 0.50 (+0.29) | 80.39 / 81.80 (+1.41) | 4.11 / 5.21 (+1.10) | -4.50 / -5.04 (-0.54) |
| UNCLASSIFIED | 3,327 / 189 (-3,138) | Unavailable | 88.13 / 69.61 (-18.52) | -1.32 / -2.38 (-1.06) | 7.35 / 8.01 (+0.66) |

Among common pitches, MLB splitters and sliders were 1.79 and 1.60 mph faster. MLB had more splitters (+1.31 pp), sinkers (+1.15 pp) and knuckle curves (+1.18 pp), while AAA had more sliders (MLB minus AAA −2.69 pp) and cutters (−1.21 pp). MLB curveballs and knuckle curves had more negative mean vertical `pfx_z` by 1.17 and 1.60 inches, while four-seamers averaged 0.85 inches more positive movement. MLB splitters averaged 1.91 inches more absolute horizontal movement. Rare-type differences can reflect a handful of pitchers, classification and tracking coverage. These tables describe pitch exposure and do not attribute league differences to batters.

## Exact hitter features

- **Four-seam whiff** uses all `FF` pitches at any velocity. The numerator is swinging strikes, blocked swinging strikes, missed bunts and swinging pitchouts. The denominator adds contact swings, including balls in play, fouls, foul tips, foul bunts, bunt foul tips and foul pitchouts. Called strikes and other takes supply no swing trials. Earlier high-velocity contact against FF/SI is a different feature.
- **Breaking-ball chase** uses `SL`, `ST`, `SV`, `CU`, `KC`, `CS` and `SC` (the study also includes screwballs). The numerator counts swings as defined above. The denominator counts all eligible pitches in those types outside the geometric zone. The horizontal zone includes ±0.83 feet, and the vertical zone includes the recorded `sz_bot` and `sz_top` endpoints. The location fields for these seasons refer to the front of the plate. Missing or invalid coordinates contribute no chase trials. Automatic calls contribute to neither feature.

The hitter-season export contains both numerators, both denominators, raw rates, total FF exposure, breaking pitch counts and located breaking pitches. A zero denominator yields a blank raw rate. Model inputs shrink toward development-only pooled pitch rates with 25 pseudo-trials. Zero exposure receives the pooled rate. No minimum exposure or MLB PA filter was imposed on positive-PA labels.

| AAA cohort | Eligible AAA hitters | Positive next-year MLB PA | Four-seam misses / swings (hitters covered) | Breaking chases / outside pitches (hitters covered) |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 906 | 396 | 22,525 / 110,489 (897) | 43,427 / 133,629 (901) |
| 2024 | 865 | 402 | 21,526 / 105,851 (852) | 41,549 / 127,671 (856) |
| 2025 | 895 | 406 | 20,064 / 102,088 (883) | 42,017 / 129,363 (884) |
| 2025 with 2026 MLB PA | 406 | 406 | 8,980 / 47,968 (404) | 19,789 / 61,482 (404) |

The 60 scored hitters without recorded MLB history contributed 1,753 misses on 9,133 four-seam swings (60 covered) and 4,158 chases on 12,408 out-of-zone breakers (59 covered). Median exposures were 130.5 swings and 169.5 pitches, respectively.

## Chronology and forecast results

Fit on 2023 AAA → 2024 MLB and 2024 AAA → 2025 MLB. The 798 positive-PA training rows span 577 players. Preserve 973 development and 489 test participation rows with zero MLB PA and blank K%. The final 2025 AAA predictor cutoff was January 1, 2026. Pitch rows had to be within the declared AAA season. Historical MLB K and PA use 1990 through the last season before each cutoff, and baseline inputs and forecasts match the earlier pre-scoring export. Zero recorded prior PA falls back to AAA translation for B. MLB pitch-mix data end in 2025 and serve only the descriptive comparison.

A fits the historical OLS AAA K% translation. B adds a fitted blend toward prior MLB K% with 200 prior pseudo-PA and shares A for hitters with no recorded MLB history. C and D both use the A prediction, shrunk prior MLB deviation and a history indicator, plus the two smoothed pitch features. C is standardized ridge and D is one depth-3 histogram boosted tree. Five player-grouped development folds chose ridge alpha 10 and three leaves for D. Development MAE was 6.948 / 6.081 / 6.077 / 6.191 pp for A/B/C/D. Development selected C as the primary pitch model. The shared test forecast file and fitted settings were saved before any 2026 scoring.

**2026 completeness.** The offline schedule contained 2,430 finalized regular-season games and the official cached MLB hitting endpoint returned all 751 reported player splits. The assembled labels agreed with official cached strikeout and PA counts for all 895 forecast keys. The 406 scored players include 60 with no recorded prior MLB PA and 346 returning hitters. The 2026 outcomes were used for scoring and this completeness check. This is a retrospective out-of-time evaluation.

Errors are K-percentage points. Differences below are model minus B. The 95% intervals use 4,000 paired player bootstrap draws conditional on the forecasts. B had the lower baseline MAE. The improved fraction counts strictly lower player-level absolute error versus B.

| Group | Model | MAE | RMSE | R² | ΔMAE [95% CI] | ΔRMSE [95% CI] | Improved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All (406) | A | 7.096 | 10.234 | 0.109 | +1.188 [+0.885, +1.488] | +0.909 [+0.640, +1.226] | 124/406 (30.5%) |
| All (406) | B | 5.908 | 9.325 | 0.260 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0/406 (0.0%) |
| All (406) | C | 6.083 | 9.345 | 0.257 | +0.175 [+0.030, +0.317] | +0.021 [-0.177, +0.222] | 197/406 (48.5%) |
| All (406) | D | 6.300 | 9.486 | 0.234 | +0.392 [+0.184, +0.597] | +0.161 [-0.069, +0.421] | 164/406 (40.4%) |
| No recorded prior PA (60) | A | 7.522 | 13.098 | 0.111 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0/60 (0.0%) |
| No recorded prior PA (60) | B | 7.522 | 13.098 | 0.111 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0/60 (0.0%) |
| No recorded prior PA (60) | C | 8.661 | 13.134 | 0.106 | +1.139 [+0.354, +1.892] | +0.036 [-0.684, +1.253] | 20/60 (33.3%) |
| No recorded prior PA (60) | D | 8.198 | 13.117 | 0.108 | +0.676 [-0.099, +1.448] | +0.020 [-0.585, +1.014] | 20/60 (33.3%) |
| Returning (346) | A | 7.022 | 9.651 | 0.099 | +1.394 [+1.059, +1.737] | +1.149 [+0.830, +1.541] | 124/346 (35.8%) |
| Returning (346) | B | 5.628 | 8.502 | 0.301 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0/346 (0.0%) |
| Returning (346) | C | 5.636 | 8.518 | 0.298 | +0.008 [-0.089, +0.109] | +0.017 [-0.087, +0.133] | 177/346 (51.2%) |
| Returning (346) | D | 5.971 | 8.703 | 0.268 | +0.343 [+0.149, +0.548] | +0.202 [-0.015, +0.454] | 144/346 (41.6%) |

**Verdict.** The prespecified criterion was at least 5% relative MAE improvement over the strongest non-pitch baseline, at most 0.25 pp of RMSE deterioration, and paired and broadly distributed evidence. C instead increased overall MAE by 0.175 pp, with a 95% interval from +0.030 to +0.317. D also had worse overall MAE. C improved 197 of 406 scored players and 20 of 60 without recorded MLB history. After removing C's five best individual corrections, its overall MAE disadvantage increased to 0.232 pp. The success criterion failed.

Four-seam whiff rate measures a meaningful batter-pitcher interaction, but the all-velocity split pools different pitch challenges. Breaking-ball chase groups different shapes and locations, and measures swing selection independently of whether the hitter can make contact on chases. AAA K% already reflects several pathways to a strikeout. The two pitch splits showed near-parity with B in development and failed to improve the later-season forecast, including where no MLB track record was available. In that subgroup, ridge changed mean bias from −1.43 to +2.15 pp. The feature counts support broad coverage, with noisy individual exposure at the lower end. These comparisons do not identify causal effects or measure promotion probability.

## Reproduce offline

The offline runner can use three checksum-pinned compact files totaling about 227 KiB, or rebuild those inputs from the cached source observations with `--raw`. A fresh clone needs one of these two local input sets. See the [submission manifest](issue-21-submission.md) for the exact paths, dependency versions and handoff instructions.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/analyze_issue21_final.py
```

The default creates `data/processed/strikeout-original-final-v1-review/`. Pass an unused output path with the same prefix for another run. Use `--prepare-only` to fit the prespecified models and produce the pitch tables and forecasts without opening 2026 batting outcomes. The checklist below points to the preserved historical output directory. Seasonal rates remain conditional on subsequent MLB PA. The available history supports the label “no recorded prior MLB PA.” Savant tracking and measurement coverage vary by level, and the retrospective test is subject to earlier project exposure to the same outcomes.

## Requirement checklist

1. **AAA/MLB pitches** · [2025 side-by-side](../data/processed/strikeout-original-final-v1/pitch_type_comparison_2025.csv) and [2023–25 side-by-side](../data/processed/strikeout-original-final-v1/pitch_type_comparison_2023_2025.csv), with differences, measurement denominators, missing counts and rare codes.
2. **Exact hitter rates** · [AAA hitter-season counts and rates](../data/processed/strikeout-original-final-v1/aaa_hitter_pitch_splits.csv).
3. **Four forecast approaches** · [development settings and scores](../data/processed/strikeout-original-final-v1/development.json) and [matched test predictions](../data/processed/strikeout-original-final-v1/retrospective_2026_player_scores.csv).
4. **Chronological test and cutoff** · [pre-scoring specification](../validation/references/strikeout_original_spec_v1.json) and [saved pre-scoring predictions](../data/processed/strikeout-original-final-v1/forecasts_before_scoring.csv).
5. **Decision and subgroups** · [complete evaluation and exposure diagnostics](../data/processed/strikeout-original-final-v1/retrospective_2026_evaluation.json).
6. **Reproduction and tests** · [offline command](../scripts/analyze_issue21_final.py) and [focused tests](../tests/test_strikeout_original.py).
