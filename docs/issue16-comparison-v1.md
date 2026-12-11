# Issue #16 model comparison v1

Expanded Ridge had the lowest overall 2025 MAE (.06219) and RMSE (.08620).
Its gains over the ordinary training mean were .00068 MAE and .00104
RMSE. The paired 95% intervals include zero. The ordinary mean remains
the reference for future work. Expanded Ridge and a simple prior-MLB blend
are the most useful candidates to carry forward. [Issue #16](https://github.com/AnishAwasthi/callup/issues/16)

## Reproduce offline

Use Python 3.13 and the dependencies in `requirements-lock.txt`. From the
repository root of a fresh worktree:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt -r requirements.txt
```

For an exact replay, place the team's saved research inputs at the repository-relative
paths in [the frozen input manifest](../validation/references/issue16_comparison_inputs_v1.json).
The shared cohort is included in the checkout. The remaining inputs are generated
research artifacts totaling about 3.4 MB and are kept in the team's research cache.
The manifest lists every required CSV and its accompanying run manifest by SHA-256.
The Ridge sensitivity fold CSV is required for replaying the provisional PR #13 arm.

```sh
python scripts/run_issue16_comparison_v1.py --verify-inputs-only
python scripts/run_issue16_comparison_v1.py
pytest
ruff check .
```

For a rebuild from the shared pitch archives, use the historical MLB Stats API birthdate
and schedule cache under `data/processed/aaa_predictors_v1/api_cache/`.
See [AAA predictor inputs](aaa-predictors-v1.md) for cache recovery. Live cache
recovery can reflect source revisions. The exact hash check above is for archived
inputs. A rebuild creates new run manifests and verifies their recorded output hashes
when consuming them.

```sh
python scripts/run_full_cohort_stage1_v1.py
python scripts/run_full_cohort_stage2_v2.py
python scripts/run_full_cohort_stage3_v3.py
python scripts/build_aaa_predictors_v1.py
python scripts/run_chronological_age_v1.py
python scripts/run_chronological_overlap_v1.py
python scripts/run_full_data_regression_v1.py
python scripts/ridge_regularization_sensitivity.py  # Original PR #13 fold archive
python scripts/run_issue16_comparison_v1.py
```

The comparison writes `data/processed/issue16_comparison_v1/`. Inspect
`metrics.csv` for overall and subgroup scores, `paired_differences.csv` for
uncertainty, `test_predictions.csv` for the 228 matched predictions, and `run.json`
for settings and checksums. The directory also records training folds, candidate
scores, validation predictions, history coverage, and all 926 row roles.
Provisional results are in `original_issue_replication/` when the original
cohort and folds are available.

## Population and protocol

This is an **exploratory chronological evaluation** on previously inspected
outcomes. It fits on 213 reviewed 2024 MLB outcomes from 470 2023 AAA rows
and scores 228 reviewed 2025 MLB outcomes from 456 2024 AAA rows. The cutoffs
are January 1, 2024 and January 1, 2025, respectively. The population retains
93 reviewed players in both years and every reviewed low-PA outcome. All 926 rows retain
their participation roles and missing outcomes remain blank. The reviewed
version is `exploratory_standard_woba_v2`.

Four archived player-grouped training folds determine all settings. The
chronological protocol retains the established primary criterion of pooled
validation MAE and reports RMSE as a secondary metric. Selection uses no
2025 outcomes or PA bands. Five-feature unweighted and reliability-weighted
Ridge, mean, and median reproduce the archived forward-time predictions
within 1e-12. Original PR #13 replication uses its original eligible
player-disjoint 62/125 labeled split and exact five grouped folds, with
equal-fold MAE for selection. [Forward-time protocol](../scripts/run_full_data_regression_v1.py)
[PR #13](https://github.com/AnishAwasthi/callup/pull/13)

Raw AAA columns are PA, H, AB, BB, K, and HR. The rate representation uses
PA, BB/PA, K/PA, HR/PA, and BA. The 18-feature representation adds the
prespecified Stage 6 age, discipline, park/league, contact-quality, and
offensive-profile block. Age references use only the fitting 2023 hitters
and apply by league to both years. The 2023 park references use noncohort
AAA events plus fitting players' events, leaving out the scored hitter.
The 2024 park references use noncohort 2024 AAA events available before the
forecast. All preprocessing fits inside each training fold. Trees receive
unscaled inputs. The small MLP uses deterministic, regularized L-BFGS
optimization and fold-local target scaling. [AAA feature definitions](aaa-predictors-v1.md)

The exposure mean and exposure Ridge use the historical wOBA denominator
(D = AB + unintentional BB + HBP + SF). Both use proportional weights
D / mean(D). Reliability Ridge uses normalized D / (D + k), matching the
archived fit. Test MLB exposure is used only for diagnostic splits and
scoring records. Prediction SD is the population SD. Bias is prediction
minus outcome. Intervals use 2,000 paired resamples of test hitters with
the already fitted predictions held fixed. They describe sampling
uncertainty on this test set and do not account for prior exploration or
multiple comparisons.

## Reviewed outcomes

Every row below uses 213 training and 228 test observations. Positive gains
indicate lower error than the named baseline. The CSV also contains gains for
each subgroup and both error measures.

| Representation | Model | Features | Selected settings | CV MAE | CV RMSE | Test MAE | Test RMSE | R² | Bias | Pred. SD | MAE / RMSE gain vs mean | MAE / RMSE gain vs exposure mean |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| constants | mean | 0 | — | 0.06574 | 0.09099 | 0.06287 | 0.08724 | -0.01596 | 0.01094 | 0.00000 | +0.00000 / +0.00000 | +0.00481 / +0.00992 |
| constants | median | 0 | — | 0.06328 | 0.09139 | 0.06296 | 0.09056 | -0.09464 | 0.02663 | 0.00000 | -0.00009 / -0.00332 | +0.00473 / +0.00661 |
| constants | exposure_mean | 0 | — | 0.06570 | 0.09590 | 0.06768 | 0.09716 | -0.26021 | 0.04415 | 0.00000 | -0.00481 / -0.00992 | +0.00000 / +0.00000 |
| history | prior_blend | 2 | `{"k": 1500}` | 0.06502 | 0.09063 | 0.06227 | 0.08682 | -0.00616 | 0.01272 | 0.00520 | +0.00059 / +0.00042 | +0.00541 / +0.01034 |
| raw | ridge | 6 | `{"alpha": 1000.0}` | 0.06604 | 0.09125 | 0.06284 | 0.08717 | -0.01421 | 0.01106 | 0.00178 | +0.00003 / +0.00008 | +0.00484 / +0.01000 |
| raw | reliability_ridge | 6 | `{"alpha": 1000.0, "k": 25}` | 0.06355 | 0.09140 | 0.06262 | 0.08988 | -0.07835 | 0.02464 | 0.00113 | +0.00025 / -0.00264 | +0.00506 / +0.00728 |
| raw | exposure_ridge | 6 | `{"alpha": 0.1}` | 0.06545 | 0.09474 | 0.06587 | 0.09391 | -0.17729 | 0.03850 | 0.00980 | -0.00300 / -0.00667 | +0.00181 / +0.00325 |
| raw | elastic_net | 6 | `{"alpha": 0.008, "l1_ratio": 0.8}` | 0.06626 | 0.09137 | 0.06282 | 0.08717 | -0.01424 | 0.01094 | 0.00052 | +0.00004 / +0.00007 | +0.00486 / +0.01000 |
| raw | boosting | 6 | `{"max_depth": 1, "n_estimators": 40}` | 0.06738 | 0.09218 | 0.06328 | 0.08704 | -0.01134 | 0.01091 | 0.00614 | -0.00041 / +0.00020 | +0.00440 / +0.01012 |
| raw | forest | 6 | `{"max_depth": 2, "min_samples_leaf": 10}` | 0.06821 | 0.09296 | 0.06395 | 0.08715 | -0.01381 | 0.01001 | 0.01314 | -0.00108 / +0.00009 | +0.00373 / +0.01002 |
| raw | mlp | 6 | `{"alpha": 10, "hidden_layer_sizes": [4]}` | 0.06711 | 0.09267 | 0.06303 | 0.08717 | -0.01432 | 0.01073 | 0.00562 | -0.00016 / +0.00007 | +0.00465 / +0.00999 |
| rates | ridge | 5 | `{"alpha": 1000.0}` | 0.06588 | 0.09103 | 0.06277 | 0.08685 | -0.00679 | 0.01047 | 0.00279 | +0.00010 / +0.00039 | +0.00492 / +0.01032 |
| rates | reliability_ridge | 5 | `{"alpha": 1000.0, "k": 25}` | 0.06347 | 0.09126 | 0.06256 | 0.08960 | -0.07161 | 0.02414 | 0.00184 | +0.00031 / -0.00236 | +0.00512 / +0.00757 |
| rates | exposure_ridge | 5 | `{"alpha": 100.0}` | 0.06545 | 0.09534 | 0.06660 | 0.09530 | -0.21227 | 0.04135 | 0.00552 | -0.00373 / -0.00806 | +0.00108 / +0.00187 |
| rates | elastic_net | 5 | `{"alpha": 0.008, "l1_ratio": 0.8}` | 0.06589 | 0.09095 | 0.06288 | 0.08656 | -0.00022 | 0.00978 | 0.00715 | -0.00001 / +0.00068 | +0.00480 / +0.01060 |
| rates | boosting | 5 | `{"max_depth": 1, "n_estimators": 40}` | 0.06706 | 0.09214 | 0.06292 | 0.08657 | -0.00048 | 0.00980 | 0.00845 | -0.00005 / +0.00067 | +0.00476 / +0.01059 |
| rates | forest | 5 | `{"max_depth": 2, "min_samples_leaf": 10}` | 0.06754 | 0.09293 | 0.06349 | 0.08665 | -0.00227 | 0.00903 | 0.01208 | -0.00062 / +0.00059 | +0.00419 / +0.01051 |
| rates | mlp | 5 | `{"alpha": 10, "hidden_layer_sizes": [4]}` | 0.06682 | 0.09202 | 0.06329 | 0.08649 | 0.00150 | 0.00904 | 0.01063 | -0.00042 / +0.00075 | +0.00439 / +0.01068 |
| expanded | ridge | 18 | `{"alpha": 1000.0}` | 0.06528 | 0.09017 | 0.06219 | 0.08620 | 0.00811 | 0.00983 | 0.00900 | +0.00068 / +0.00104 | +0.00550 / +0.01096 |
| expanded | elastic_net | 18 | `{"alpha": 0.008, "l1_ratio": 0.8}` | 0.06450 | 0.08982 | 0.06229 | 0.08625 | 0.00700 | 0.00846 | 0.01862 | +0.00057 / +0.00099 | +0.00539 / +0.01091 |
| expanded | mlp | 18 | `{"alpha": 10, "hidden_layer_sizes": [4]}` | 0.06957 | 0.09579 | 0.06902 | 0.09215 | -0.13351 | 0.00594 | 0.03897 | -0.00616 / -0.00491 | -0.00134 / +0.00501 |

## Architecture and feature findings

- **Elastic Net** was effectively tied with raw Ridge. On the five rates it
  lowered RMSE by .00028 and raised MAE by .00011. Expanded Elastic Net
  improved both point estimates over its five-feature fit (.00058 MAE and
  .00031 RMSE), with intervals spanning zero.
- **Shallow boosting and Random Forest** lowered RMSE by .00027 and .00020
  versus five-feature Ridge, respectively, while raising MAE. On the raw
  inputs they also raised MAE and lowered RMSE by at most .00013.
- **Small MLP** lowered five-feature Ridge RMSE by .00036 and raised MAE
  by .00052. Its training CV was worse on both measures, and expansion
  raised its test MAE to .06902. There is no credible gain.
- **Changing representation** from counts to rates improved both point
  estimates for unweighted Ridge and Random Forest, among other fits.
  Elastic Net and boosting gave up some MAE for lower RMSE. **Adding cached
  AAA measurements** improved the Ridge and Elastic Net point estimates.
  The expanded comparison carried forward Elastic Net and MLP because
  they had the lowest five-feature CV MAE among non-Ridge models. No new
  source data was downloaded.
- **Prediction spread** increased with the nonlinear five-feature fits
  (.00845–.01208 SD) relative to unweighted Ridge (.00279) and reliability
  Ridge (.00184). Observed wOBA SD was .08655. The extra spread yielded
  small RMSE gains alongside worse MAE. Expanded MLP had the largest
  spread (.03897) and the worst overall MAE.
- **Playing-time weighting** raised both errors overall for the constant.
  Exposure Ridge improved on the exposure mean in both representations,
  with both errors above the ordinary mean. Exposure Ridge led the 75+
  and 300+ PA diagnostic groups (124 and 39 hitters). There were 104
  hitters at 1–74 PA. A handful of events can dominate a low-PA season's observed
  wOBA, and thin archive reconstructions have less independent verification than
  the historical 75+ PA subgroup. The results measure error against realized
  wOBA conditional on a reviewed outcome. These bands were used only after
  predictions.

Expanded Ridge beat the exposure mean by .00550 MAE and .01096 RMSE.
Its paired differences against the stronger ordinary mean were −.00068
MAE (95% interval −.00185 to +.00042) and −.00104 RMSE (−.00259 to
+.00050). No model demonstrated a practically meaningful overall gain
against that reference. Expanded Ridge also had a .00009 MAE and .00062
RMSE edge over the prior-MLB blend, with both intervals spanning zero.

## Prior-MLB blend and hitters without observed history

The Stage 3 cache has a full 2023 archive for training history and full
2023–2024 archives for testing history. The cache pools batting event counts
using the reviewed target's denominator definition and one fixed coefficient
vector across prior seasons (uBB .70, HBP .70, 1B .90, 2B 1.25, 3B 1.60,
HR 2.00). This gives comparable prior rates across years. The historical
rate approximates the scale of the reviewed target, which uses year-specific
event weights. Zero-denominator and missing history use the ordinary
training mean. Four-fold training CV selected **k = 1,500**. [Cached history method](../callup/full_cohort_context_v3.py)

| AAA feature year | Reviewed | Prior batting / usable rate | Prior D min | P25 | Median | P75 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 213 | 142 / 142 | 1 | 37 | 84 | 146 | 423 |
| 2024 | 228 | 176 / 176 | 1 | 47 | 112.5 | 239 | 1,063 |

For 176 hitters with observed history, the blend had the lowest MAE (.06061)
and an RMSE of .08524. It improved on the ordinary mean by .00077 MAE
and .00056 RMSE, and on five-feature unweighted Ridge by .00077 MAE
and .00020 RMSE. All four paired intervals include zero. Against the
exposure mean (.06577 MAE and .09531 RMSE), the blend gained about .00515
MAE and .01007 RMSE on this subgroup.

For the 52 hitters without observed history, the blend exactly equaled
the ordinary mean. Five-feature boosting led by MAE (.06676) and
five-feature Random Forest by RMSE (.09018). These are exploratory subgroup
rankings. Careers before 2023 are outside the cache, so some players in this
group may have earlier batting experience. The comparison cannot certify
a career-first subgroup from these archives.

| Representation | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| rates | boosting | 0.06676 | 0.09040 | 0.00154 |
| expanded | ridge | 0.06693 | 0.09053 | -0.00140 |
| raw | mlp | 0.06707 | 0.09154 | -0.02378 |
| rates | forest | 0.06734 | 0.09018 | 0.00634 |
| rates | mlp | 0.06737 | 0.09050 | -0.00059 |
| rates | ridge | 0.06745 | 0.09144 | -0.02148 |
| raw | ridge | 0.06746 | 0.09153 | -0.02358 |
| expanded | elastic_net | 0.06753 | 0.09045 | 0.00032 |
| rates | elastic_net | 0.06759 | 0.09130 | -0.01839 |
| raw | elastic_net | 0.06774 | 0.09179 | -0.02945 |
| raw | boosting | 0.06779 | 0.09131 | -0.01874 |
| constants | mean | 0.06790 | 0.09195 | -0.03309 |
| history | prior_blend | 0.06790 | 0.09195 | -0.03309 |
| raw | forest | 0.06828 | 0.09165 | -0.02633 |
| rates | reliability_ridge | 0.06843 | 0.09479 | -0.09774 |
| raw | reliability_ridge | 0.06858 | 0.09497 | -0.10198 |
| constants | median | 0.06922 | 0.09601 | -0.12627 |
| expanded | mlp | 0.07018 | 0.09119 | -0.01606 |
| raw | exposure_ridge | 0.07201 | 0.09931 | -0.20487 |
| rates | exposure_ridge | 0.07322 | 0.10141 | -0.25642 |
| constants | exposure_mean | 0.07415 | 0.10321 | -0.30145 |

## Original-issue replication

The archived provisional training mean (.03511 MAE, .04668 RMSE) and
six-count Ridge (.03501 MAE, .04673 RMSE, R² −.08018) reproduce the original
results. Elastic Net, boosting, Random Forest, and MLP each trailed original
Ridge on both metrics. Reliability Ridge was slightly better (.03495 MAE,
.04644 RMSE). The original metrics, folds, and predictions are under
`original_issue_replication/`. [Original baseline settings](modeling-ridge.md)

The required bounded architecture comparison, matched chronological evaluation,
and original replication are complete. The career-first subgroup remains
unverified because the permitted cache starts in 2023. Continue with the
ordinary mean, expanded Ridge, and prior-MLB shrinkage as the next comparison
on a previously uninspected season.
